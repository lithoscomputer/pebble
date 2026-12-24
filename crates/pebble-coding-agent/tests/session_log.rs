//! Taking over an unfinished prompt from the session log, through the public
//! API.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, UNIX_EPOCH};

use async_trait::async_trait;
use lithos_llm::Client;
use lithos_llm::types::{
    ContentPart, ErrorKind as LlmErrorKind, FinishReason, ToolCall, ToolChoice, ToolResult,
};
use pebble_agent::{
    AgentError, PromptLimit, SessionId, SessionScope, ToolCallRequest, ToolScheduling,
    ToolSystemError,
};
use pebble_coding_agent::environment::Environment;
use pebble_coding_agent::events::{
    CodingAgentEvent, CodingEvent, EventSink, EventSinkError, Usage,
};
use pebble_coding_agent::state::{
    InputContent, SessionCommit, SessionLog, SessionLogEntry, SessionRecord, StoredMessage,
};
use pebble_coding_agent::test_support::{
    FixedPermission, MockEnvironment, ScriptedCall, ScriptedCompletion, ScriptedFailure,
    ScriptedProvider, client_from, multi_tool_call_response, scripted_client, text_response,
    tool_call_response, with_finish_reason,
};
use pebble_coding_agent::tools::{
    ApprovalDecision, PermissionMiddleware, RegisteredTool, ToolApprovalService, ToolPermission,
};
use pebble_coding_agent::{
    CodingAgent, CodingAgentBuilder, CodingAgentOptions, CompactionOptions, Error, InterruptReason,
    ResumeMode, ShutdownReason,
};
use serde_json::json;
use tokio::sync::Notify;
use tokio::time::{Instant, sleep};

fn environment() -> Arc<dyn Environment> {
    Arc::new(MockEnvironment::linux())
}

/// One thing that happened, in the order it happened.
#[derive(Clone, Debug)]
enum Happened {
    /// The log took an entry, kept as an application would store it.
    Logged(String),
    /// The named call took effect.
    Effect(String),
    /// The event sink took the named call's start.
    StartPublished(String),
    /// The event sink took the named call's completion.
    EndPublished(String),
    /// The event sink took the outcome of an approval.
    DecisionPublished,
}

/// A log, an event sink and the tool effects around them, on one timeline.
#[derive(Clone, Default)]
struct Timeline(Arc<Mutex<Vec<Happened>>>);

impl Timeline {
    fn push(&self, happened: Happened) {
        self.0
            .lock()
            .expect("the timeline lock is healthy")
            .push(happened);
    }

    fn all(&self) -> Vec<Happened> {
        self.0.lock().expect("the timeline lock is healthy").clone()
    }

    /// A tool whose only effect is to be on this timeline. It runs in call
    /// order, so a round can stop between two calls.
    fn effect_tool(&self) -> RegisteredTool {
        let timeline = self.clone();
        RegisteredTool::function(
            "effect",
            "Takes effect",
            json!({"type": "object"}),
            move |context, _arguments| {
                let call_id = context.tool_call_id().unwrap_or_default().to_owned();
                timeline.push(Happened::Effect(call_id.clone()));
                async move { Ok(format!("{call_id} done")) }
            },
        )
        .with_scheduling(ToolScheduling::Sequential)
    }
}

#[async_trait]
impl SessionLog for Timeline {
    async fn append(&self, entry: &SessionLogEntry) -> Result<(), EventSinkError> {
        let line = serde_json::to_string(entry).map_err(|error| {
            EventSinkError::new("the entry did not serialize").with_source(error)
        })?;
        self.push(Happened::Logged(line));
        Ok(())
    }
}

#[async_trait]
impl EventSink for Timeline {
    async fn record(&self, event: &CodingAgentEvent) -> Result<(), EventSinkError> {
        match &event.event {
            CodingEvent::ToolCallStarted { tool_call_id, .. } => {
                self.push(Happened::StartPublished(tool_call_id.clone()));
            }
            CodingEvent::ToolCallCompleted { tool_call_id, .. } => {
                self.push(Happened::EndPublished(tool_call_id.clone()));
            }
            CodingEvent::ToolApprovalResolved { .. } => {
                self.push(Happened::DecisionPublished);
            }
            _ => {}
        }
        Ok(())
    }
}

fn entries(timeline: &[Happened]) -> Vec<SessionLogEntry> {
    timeline
        .iter()
        .filter_map(|happened| match happened {
            Happened::Logged(line) => {
                Some(serde_json::from_str(line).expect("the stored entry parses"))
            }
            _ => None,
        })
        .collect()
}

fn effects(timeline: &[Happened], call_id: &str) -> usize {
    timeline
        .iter()
        .filter(|happened| matches!(happened, Happened::Effect(id) if id == call_id))
        .count()
}

/// The results the conversation holds, as `(call id, text, is error)`.
fn results(record: &SessionRecord) -> Vec<(String, String, bool)> {
    record
        .messages
        .iter()
        .filter_map(|message| match message {
            StoredMessage::ToolResults { results, .. } => Some(results),
            _ => None,
        })
        .flatten()
        .map(|result| {
            let text = InputContent::from(result.content.as_slice())
                .text_content()
                .to_owned();
            (result.tool_call_id.clone(), text, result.is_error)
        })
        .collect()
}

async fn build(client: Client, timeline: &Timeline) -> CodingAgent {
    CodingAgent::builder(client, environment())
        .model("test/model")
        .tools([timeline.effect_tool()])
        .session_log(Arc::new(timeline.clone()))
        .build()
        .await
        .expect("the agent builds")
}

fn resume(client: Client, record: SessionRecord) -> CodingAgentBuilder {
    CodingAgent::resume(client, environment(), record, ResumeMode::RecordedModel)
}

/// A session whose prompt was committed and never answered.
fn unanswered(session_id: &str) -> SessionRecord {
    let mut record = SessionRecord::new(SessionScope::root(SessionId::new(session_id)));
    record.provider = Some("test".into());
    record.model = Some("model".into());
    record.messages = vec![StoredMessage::User {
        content:   "go".into(),
        timestamp: UNIX_EPOCH,
    }];
    record
}

async fn shut_down(mut agent: CodingAgent) {
    agent
        .shutdown(ShutdownReason::Completed)
        .await
        .expect("the agent shuts down");
}

/// Decides every call the same way and counts how often it was asked.
#[derive(Clone)]
struct Approver {
    decision: ApprovalDecision,
    asked:    Arc<AtomicUsize>,
}

#[async_trait]
impl ToolApprovalService for Approver {
    async fn approve(
        &self,
        _request: &ToolCallRequest,
    ) -> Result<ApprovalDecision, ToolSystemError> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        Ok(self.decision.clone())
    }
}

impl Approver {
    fn new(decision: ApprovalDecision) -> Self {
        Self {
            decision,
            asked: Arc::default(),
        }
    }

    fn asked(&self) -> usize {
        self.asked.load(Ordering::SeqCst)
    }

    /// Requires this approval for every call.
    fn middleware(&self) -> Arc<PermissionMiddleware> {
        Arc::new(
            PermissionMiddleware::new(Arc::new(FixedPermission(ToolPermission::RequireApproval)))
                .with_approval(Arc::new(self.clone())),
        )
    }
}

/// How often the two processes together published the start and the end of
/// the named call.
fn published(before: &[Happened], after: &[Happened], call_id: &str) -> (usize, usize) {
    let (mut starts, mut ends) = (0, 0);
    for happened in before.iter().chain(after) {
        match happened {
            Happened::StartPublished(id) if id == call_id => starts += 1,
            Happened::EndPublished(id) if id == call_id => ends += 1,
            _ => {}
        }
    }
    (starts, ends)
}

/// Stops a process at every point of a call that needs approval. The person
/// allows the call whenever the process that takes over asks.
#[tokio::test]
async fn a_takeover_asks_again_only_for_an_approval_that_was_open() {
    for decision in [ApprovalDecision::Allow, ApprovalDecision::Deny {
        reason: "no".into(),
    }] {
        take_over_around_an_approval(decision).await;
    }
}

async fn take_over_around_an_approval(decision: ApprovalDecision) {
    let first = Timeline::default();
    let (client, _) = scripted_client(vec![
        ScriptedCall::response(tool_call_response("effect", "call_1", json!({}))),
        ScriptedCall::response(text_response("done")),
    ]);
    let mut agent = CodingAgent::builder(client, environment())
        .model("test/model")
        .tools([first.effect_tool()])
        .tool_middleware(Approver::new(decision).middleware())
        .session_log(Arc::new(first.clone()))
        .event_sink(Arc::new(first.clone()))
        .build()
        .await
        .expect("the agent builds");
    let session_id = agent.session().session_id().clone();
    agent
        .prompt("go")
        .await
        .result
        .expect("the prompt succeeds");
    shut_down(agent).await;
    let whole = first.all();

    let mut was_open = 0;
    for stop in 1..=whole.len() {
        let held = &whole[..stop];
        let record = SessionRecord::from_log(&session_id, entries(held))
            .expect("the log opened the session");
        let Some(progress) = record.round_progress.clone() else {
            continue;
        };
        let is_open = progress.awaiting_approval == ["call_1"];
        let was_decided = held
            .iter()
            .any(|happened| matches!(happened, Happened::DecisionPublished));
        assert!(!(is_open && was_decided), "still open at {stop}");
        for new_input in [false, true] {
            let second = Timeline::default();
            let approver = Approver::new(ApprovalDecision::Allow);
            let (client, _) =
                scripted_client(vec![ScriptedCall::response(text_response("taken over"))]);
            let mut successor = resume(client, record.clone())
                .tools([second.effect_tool()])
                .tool_middleware(approver.middleware())
                .session_log(Arc::new(second.clone()))
                .event_sink(Arc::new(second.clone()))
                .build()
                .await
                .expect("the record resumes");
            let report = if new_input {
                successor.prompt("never mind").await
            } else {
                successor.continue_prompt().await
            };
            report.result.expect("the prompt succeeds");
            let after = second.all();

            let total = effects(held, "call_1") + effects(&after, "call_1");
            assert!(total <= 1, "repeated when stopped at {stop}");
            let (starts, ends) = published(held, &after, "call_1");
            assert!(
                starts <= 1 && starts <= ends,
                "stopped at {stop}, new input: {new_input}: {starts} starts, {ends} ends"
            );
            if was_decided {
                assert_eq!((approver.asked(), effects(&after, "call_1")), (0, 0));
            }
            if is_open {
                let runs = usize::from(!new_input);
                assert_eq!((approver.asked(), total), (runs, runs));
                assert_eq!((starts, ends), (1, 1));
                let answers = results(&successor.to_record());
                assert_eq!(
                    answers[0].1,
                    if new_input {
                        "Cancelled"
                    } else {
                        "call_1 done"
                    }
                );
            }
        }
        was_open += usize::from(is_open);
    }
    assert!(was_open > 0, "a stop found the approval open");
}

/// Stops a process at every point of a two-call round and lets another take
/// over from what the log held at that point.
#[tokio::test]
async fn a_takeover_at_any_point_finishes_the_prompt_and_repeats_no_effect() {
    let first = Timeline::default();
    let (client, _) = scripted_client(vec![
        ScriptedCall::response(multi_tool_call_response(vec![
            ("effect", "call_1", json!({})),
            ("effect", "call_2", json!({})),
        ])),
        ScriptedCall::response(text_response("done")),
    ]);
    let mut agent = CodingAgent::builder(client, environment())
        .model("test/model")
        .tools([first.effect_tool()])
        .session_log(Arc::new(first.clone()))
        .event_sink(Arc::new(first.clone()))
        .build()
        .await
        .expect("the agent builds");
    let session_id = agent.session().session_id().clone();
    let before_prompt = first.all().len();
    agent
        .prompt("go")
        .await
        .result
        .expect("the prompt succeeds");
    shut_down(agent).await;
    let whole = first.all();

    let mut lost = 0;
    let mut finished = 0;
    for stop in before_prompt + 1..=whole.len() {
        let held = &whole[..stop];
        let record = SessionRecord::from_log(&session_id, entries(held))
            .expect("the log opened the session");
        let second = Timeline::default();
        let (client, provider) =
            scripted_client(vec![ScriptedCall::response(text_response("taken over"))]);
        let was_asked = record
            .messages
            .iter()
            .any(|message| matches!(message, StoredMessage::Assistant { .. }));
        let mut successor = resume(client, record)
            .tools([second.effect_tool()])
            .session_log(Arc::new(second.clone()))
            .event_sink(Arc::new(second.clone()))
            .build()
            .await
            .expect("the record resumes");
        let outcome = successor.continue_prompt().await.result;

        if let Err(error) = &outcome {
            assert!(
                matches!(error, Error::Agent(AgentError::NothingToContinue)),
                "stopped at {stop}: {error:?}"
            );
            assert_eq!(provider.call_count(), 0);
            finished += 1;
        }
        for call_id in ["call_1", "call_2"] {
            let total = effects(held, call_id) + effects(&second.all(), call_id);
            assert!(total <= 1, "{call_id} repeated when stopped at {stop}");
            let (starts, ends) = published(held, &second.all(), call_id);
            assert!(
                ends > 0 || starts == 0,
                "{call_id} is still running to a view when stopped at {stop}"
            );
            if !was_asked {
                continue;
            }
            let record = successor.to_record();
            let answers: Vec<_> = results(&record)
                .into_iter()
                .filter(|(id, ..)| id == call_id)
                .collect();
            let [(_, text, is_error)] = answers.as_slice() else {
                panic!("{call_id} has one answer when stopped at {stop}: {answers:?}");
            };
            if *is_error {
                assert!(text.contains("its result was lost"), "{text}");
                lost += 1;
            } else {
                assert_eq!(*text, format!("{call_id} done"));
                assert_eq!(total, 1, "{call_id} ran when stopped at {stop}");
            }
        }

        // The successor's own log is enough for a third process.
        let live = successor.to_record();
        let third = SessionRecord::from_log(&session_id, entries(&second.all()))
            .expect("the successor opened the session again");
        assert_eq!(third.messages, stored(&live));
        assert_eq!(third.round_progress, None);
        shut_down(successor).await;
    }
    // Each call is lost at four stops: once its start is logged, its start is
    // published, it takes effect, and its completion is published.
    assert_eq!(lost, 8);
    assert_eq!(finished, 1, "only the whole log leaves nothing to continue");
}

/// A provider can send one identifier for two calls. A takeover between them
/// must not answer the second with the first one's result.
#[tokio::test]
async fn calls_sent_with_one_identifier_are_recovered_apart() {
    let first = Timeline::default();
    let (client, _) = scripted_client(vec![
        ScriptedCall::response(multi_tool_call_response(vec![
            ("effect", "call_1", json!({})),
            ("effect", "call_1", json!({})),
        ])),
        ScriptedCall::response(text_response("done")),
    ]);
    let mut agent = build(client, &first).await;
    let session_id = agent.session().session_id().clone();
    agent
        .prompt("go")
        .await
        .result
        .expect("the prompt succeeds");
    shut_down(agent).await;
    let mut held = entries(&first.all());
    let completed = held
        .iter()
        .position(|entry| matches!(entry.commit, SessionCommit::ToolCompleted { .. }))
        .expect("a call completed");
    held.truncate(completed + 1);

    let second = Timeline::default();
    let (client, _) = scripted_client(vec![ScriptedCall::response(text_response("done"))]);
    let record = SessionRecord::from_log(&session_id, held).expect("the log opened the session");
    let mut successor = resume(client, record)
        .tools([second.effect_tool()])
        .event_sink(Arc::new(second.clone()))
        .build()
        .await
        .expect("the record resumes");
    successor
        .continue_prompt()
        .await
        .result
        .expect("the continuation succeeds");

    let answers = results(&successor.to_record());
    let [
        (first_id, first_text, false),
        (second_id, second_text, false),
    ] = answers.as_slice()
    else {
        panic!("each call has its own result: {answers:?}");
    };
    assert_ne!(first_id, second_id);
    assert_eq!(*first_text, format!("{first_id} done"));
    assert_eq!(*second_text, format!("{second_id} done"));
    assert_eq!(effects(&second.all(), first_id), 0);
    assert_eq!(effects(&second.all(), second_id), 1);
    shut_down(successor).await;
}

/// Runs a prompt that is out of tool rounds after `call_1`, and whose model
/// then asks for `call_2` instead of answering, each after 30 seconds. Returns
/// the session and its log.
async fn log_of_a_missed_wrap_up() -> (SessionId, Vec<SessionLogEntry>) {
    let first = Timeline::default();
    let (client, _) = client_from(
        ScriptedProvider::new(vec![
            ScriptedCall::response(tool_call_response("effect", "call_1", json!({}))),
            ScriptedCall::response(tool_call_response("effect", "call_2", json!({}))),
        ])
        .delayed(Duration::from_secs(30)),
    );
    let mut agent = CodingAgent::builder(client, environment())
        .model("test/model")
        .options(CodingAgentOptions::default().with_max_tool_rounds(1))
        .tools([first.effect_tool()])
        .session_log(Arc::new(first.clone()))
        .build()
        .await
        .expect("the agent builds");
    let session_id = agent.session().session_id().clone();
    let report = agent.prompt("go").await;
    assert!(matches!(
        report.result,
        Err(Error::ToolRoundsExhausted { limit: 1 })
    ));
    shut_down(agent).await;
    (session_id, entries(&first.all()))
}

/// How many turns of the record ask for a wrap-up answer.
fn wrap_up_requests(record: &SessionRecord) -> usize {
    record
        .messages
        .iter()
        .filter(|message| {
            matches!(message, StoredMessage::User { content, .. }
                if content.text_content().contains("limit of 1 tool rounds"))
        })
        .count()
}

/// Stops a process at every point after its prompt reached a limit. The
/// successor configures no limit of its own.
#[tokio::test(start_paused = true)]
async fn a_takeover_after_a_limit_asks_only_for_the_wrap_up() {
    let (session_id, whole) = log_of_a_missed_wrap_up().await;
    let limit = PromptLimit::ToolRounds { max: 1 };

    let mut wrapping_up = 0;
    for stop in 1..=whole.len() {
        let record = SessionRecord::from_log(&session_id, whole[..stop].to_vec())
            .expect("the log opened the session");
        assert_eq!(record.wrap_up.is_some(), wrap_up_requests(&record) == 1);
        let Some(wrap_up) = record.wrap_up else {
            continue;
        };
        wrapping_up += 1;
        assert_eq!(wrap_up, limit);

        let second = Timeline::default();
        let (client, provider) = scripted_client(vec![
            ScriptedCall::response(text_response("wrapped up")),
            ScriptedCall::response(text_response("next")),
        ]);
        let mut successor = resume(client, record)
            .tools([second.effect_tool()])
            .session_log(Arc::new(second.clone()))
            .build()
            .await
            .expect("the record resumes");
        let mut events = successor.subscribe();

        let report = successor.continue_prompt().await;

        assert_eq!(report.limit, Some(limit), "stopped at {stop}");
        assert_eq!(
            report.result.expect("the wrap-up answers").text.as_deref(),
            Some("wrapped up")
        );
        while let Ok(event) = events.try_recv() {
            assert!(!matches!(event.event, CodingEvent::LimitReached { .. }));
        }
        let record = successor.to_record();
        assert_eq!(wrap_up_requests(&record), 1);
        assert_eq!(record.wrap_up, None, "the answer is in");
        for (id, text, is_error) in results(&record) {
            if id == "call_2" {
                assert!(is_error && text == "Cancelled", "{text}");
            }
        }

        // The limit was the last prompt's, not the next one's.
        let report = successor.prompt("go on").await;
        assert_eq!(report.limit, None);
        assert!(report.result.is_ok());
        let choices: Vec<_> = provider
            .requests()
            .iter()
            .map(|request| request.tool_choice().cloned())
            .collect();
        assert_eq!(choices, [Some(ToolChoice::None), Some(ToolChoice::Auto)]);
        assert_eq!(effects(&second.all(), "call_2"), 0);
        let held = entries(&second.all());
        for stop in 1..=held.len() {
            let record = SessionRecord::from_log(&session_id, held[..stop].to_vec())
                .expect("the successor opened the session again");
            let answered = record.messages.iter().any(|message| {
                matches!(message, StoredMessage::Assistant { content, .. } if content == "wrapped up")
            });
            assert_eq!(record.wrap_up.is_none(), answered, "third at {stop}");
        }
        shut_down(successor).await;
    }
    // After the request, after the model asked for a tool, and after that call
    // got its result.
    assert_eq!(wrapping_up, 3);
}

/// The record a process leaves when it stops right after its first tool round.
fn after_a_round(session_id: &SessionId, log: &[SessionLogEntry]) -> SessionRecord {
    let round_ended = log
        .iter()
        .position(|entry| {
            matches!(&entry.commit, SessionCommit::Messages { messages, .. }
                if matches!(messages.as_slice(), [StoredMessage::ToolResults { .. }]))
        })
        .expect("the round was logged");
    SessionRecord::from_log(session_id, log[..=round_ended].to_vec())
        .expect("the log opened the session")
}

/// The model turns that ask for tools.
fn rounds(record: &SessionRecord) -> usize {
    record
        .messages
        .iter()
        .filter(|message| {
            matches!(message, StoredMessage::Assistant { tool_calls, .. } if !tool_calls.is_empty())
        })
        .count()
}

/// Continues `record` with a model that asks for a tool as long as it may.
/// Checks that the prompt ran two rounds in all and then wrapped up, and
/// returns the log of this process.
async fn finish_two_rounds(
    record: SessionRecord,
    options: CodingAgentOptions,
    limit: PromptLimit,
) -> Vec<SessionLogEntry> {
    let used = rounds(&record);
    let mut script: Vec<_> = (used..2)
        .map(|round| {
            let id = format!("later_{round}");
            ScriptedCall::response(tool_call_response("effect", &id, json!({})))
        })
        .collect();
    script.push(ScriptedCall::response(text_response("wrapped up")));
    let requests = script.len();
    let timeline = Timeline::default();
    let (client, provider) = scripted_client(script);
    let mut agent = resume(client, record)
        .options(options)
        .tools([timeline.effect_tool()])
        .session_log(Arc::new(timeline.clone()))
        .build()
        .await
        .expect("the record resumes");

    let report = agent.continue_prompt().await;

    assert_eq!(report.limit, Some(limit), "{used} rounds were used");
    assert_eq!(
        report.result.expect("the wrap-up answers").text.as_deref(),
        Some("wrapped up")
    );
    let choices: Vec<_> = provider
        .requests()
        .iter()
        .map(|request| request.tool_choice().cloned())
        .collect();
    let mut expected = vec![Some(ToolChoice::Auto); requests - 1];
    expected.push(Some(ToolChoice::None));
    assert_eq!(choices, expected, "{used} rounds were used");
    let record = agent.to_record();
    assert_eq!(rounds(&record), 2);
    assert_eq!(record.prompt_progress, None, "the answer is in");
    shut_down(agent).await;
    entries(&timeline.all())
}

/// Stops a process at every point, and the one that takes over from it too.
#[tokio::test]
async fn processes_that_keep_stopping_share_one_budget() {
    for (options, limit) in [
        (
            CodingAgentOptions::default().with_max_tool_rounds(2),
            PromptLimit::ToolRounds { max: 2 },
        ),
        (
            CodingAgentOptions::default().with_max_turns(2),
            PromptLimit::ModelTurns { max: 2 },
        ),
    ] {
        let record = unanswered("ses_budget");
        let session_id = record.scope.session_id().clone();

        let first = finish_two_rounds(record, options.clone(), limit).await;
        // The last entry is the answer.
        for stop in 1..first.len() {
            let record = SessionRecord::from_log(&session_id, first[..stop].to_vec())
                .expect("the log opened the session");
            let second = finish_two_rounds(record, options.clone(), limit).await;
            for stop in 1..second.len() {
                let record = SessionRecord::from_log(&session_id, second[..stop].to_vec())
                    .expect("the successor opened the session again");
                finish_two_rounds(record, options.clone(), limit).await;
            }
        }
    }
}

/// Continuing after a failed model call goes on with the same budget, and new
/// input starts another.
#[tokio::test]
async fn a_prompt_continued_in_the_same_process_keeps_its_budget() {
    let ask = |id: &str| ScriptedCall::response(tool_call_response("effect", id, json!({})));
    let timeline = Timeline::default();
    let (client, provider) = scripted_client(vec![
        ask("call_1"),
        ScriptedCall::Failure(ScriptedFailure::terminal(
            LlmErrorKind::InvalidRequest,
            "refused",
        )),
        ask("call_2"),
        ScriptedCall::response(text_response("wrapped up")),
        ask("call_3"),
        ScriptedCall::response(text_response("done")),
    ]);
    let mut agent = CodingAgent::builder(client, environment())
        .model("test/model")
        .options(CodingAgentOptions::default().with_max_tool_rounds(2))
        .tools([timeline.effect_tool()])
        .build()
        .await
        .expect("the agent builds");
    assert!(agent.prompt("go").await.result.is_err());

    let report = agent.continue_prompt().await;
    assert_eq!(report.limit, Some(PromptLimit::ToolRounds { max: 2 }));
    assert!(report.result.is_ok());

    let report = agent.prompt("go on").await;
    assert_eq!(report.limit, None);
    assert_eq!(
        report.result.expect("the model answers").text.as_deref(),
        Some("done")
    );
    assert_eq!(provider.call_count(), 6);
    shut_down(agent).await;
}

/// A cut answer earns one continuation in a prompt, however many processes run
/// it and however often the request after it fails.
#[tokio::test]
async fn a_cut_answer_is_continued_once_across_processes() {
    let cut = |text| {
        ScriptedCall::response(with_finish_reason(
            text_response(text),
            FinishReason::Length,
        ))
    };
    let first = Timeline::default();
    let (client, _) = scripted_client(vec![
        cut("part one"),
        ScriptedCall::Failure(ScriptedFailure::terminal(
            LlmErrorKind::InvalidRequest,
            "refused",
        )),
        cut("part two"),
        ScriptedCall::response(text_response("the short of it")),
    ]);
    let mut agent = build(client, &first).await;
    let session_id = agent.session().session_id().clone();
    assert!(agent.prompt("go").await.result.is_err());
    let held = entries(&first.all());

    let limit = Some(PromptLimit::OutputTokens);
    assert_eq!(agent.continue_prompt().await.limit, limit, "same process");
    shut_down(agent).await;

    let record = SessionRecord::from_log(&session_id, held).expect("the log opened the session");
    let (client, provider) = scripted_client(vec![
        cut("part two"),
        ScriptedCall::response(text_response("the short of it")),
    ]);
    let mut successor = resume(client, record)
        .build()
        .await
        .expect("the record resumes");
    let report = successor.continue_prompt().await;
    assert_eq!(report.limit, limit, "next process");
    assert_eq!(
        provider.requests()[1].tool_choice(),
        Some(&ToolChoice::None)
    );
    shut_down(successor).await;
}

/// The clock is paused, so the time a prompt takes is the time it is allowed.
/// A time limit is 100 seconds here, and 60 more for the wrap-up.
#[tokio::test(start_paused = true)]
async fn a_takeover_has_the_time_the_prompt_had_left() {
    let (session_id, whole) = log_of_a_missed_wrap_up().await;
    let after_a_round = after_a_round(&session_id, &whole);
    let wrapping_up =
        SessionRecord::from_log(&session_id, whole).expect("the log opened the session");
    assert_eq!(after_a_round.time_used_ms, Some(30_000));
    assert_eq!(after_a_round.wrap_up, None);
    assert_eq!(wrapping_up.time_used_ms, Some(60_000));
    assert!(wrapping_up.wrap_up.is_some());
    let mut out_of_time = wrapping_up.clone();
    out_of_time.time_used_ms = Some(160_000);

    // One request of 45 seconds fits in the 70 that are left. The second is cut
    // short, and the third is the wrap-up.
    let (client, _) = client_from(
        ScriptedProvider::new(vec![
            ScriptedCall::response(tool_call_response("effect", "call_3", json!({}))),
            ScriptedCall::response(text_response("wrapped up")),
        ])
        .delayed(Duration::from_secs(45)),
    );
    let mut successor = resume(client, after_a_round.clone())
        .options(CodingAgentOptions::default().with_wall_clock_timeout(Duration::from_secs(100)))
        .build()
        .await
        .expect("the record resumes");
    let started = Instant::now();
    let report = successor.continue_prompt().await;
    assert_eq!(report.limit, Some(PromptLimit::WallClock));
    assert_eq!(started.elapsed().as_secs(), 115);
    shut_down(successor).await;

    for (record, allowed) in [(after_a_round, 130), (wrapping_up, 100), (out_of_time, 0)] {
        // The time between the processes.
        sleep(Duration::from_secs(1_000)).await;
        let (client, _) = client_from(
            ScriptedProvider::new(vec![ScriptedCall::response(text_response("too late")); 2])
                .delayed(Duration::from_secs(150)),
        );
        let mut successor = resume(client, record)
            .options(
                CodingAgentOptions::default().with_wall_clock_timeout(Duration::from_secs(100)),
            )
            .build()
            .await
            .expect("the record resumes");
        let started = Instant::now();

        let report = successor.continue_prompt().await;

        assert!(
            matches!(
                report.result,
                Err(Error::Interrupted(InterruptReason::WallClockTimeout))
            ),
            "{report:?}"
        );
        assert_eq!(started.elapsed().as_secs(), allowed);
        // Time while the prompt is stopped does not count here either.
        let used = successor.to_record().time_used_ms;
        assert!(used.is_some_and(|used| (160_000..161_000).contains(&used)));
        sleep(Duration::from_secs(1_000)).await;
        assert_eq!(successor.to_record().time_used_ms, used);
        shut_down(successor).await;
    }
}

/// A process can stop between running out of time and asking for the wrap-up.
#[tokio::test]
async fn a_takeover_without_time_left_asks_for_the_wrap_up_at_once() {
    let mut record = unanswered("ses_late");
    record.time_used_ms = Some(100_000);
    let (client, provider) =
        scripted_client(vec![ScriptedCall::response(text_response("wrapped up"))]);
    let mut agent = resume(client, record)
        .options(CodingAgentOptions::default().with_wall_clock_timeout(Duration::from_secs(100)))
        .build()
        .await
        .expect("the record resumes");

    let report = agent.continue_prompt().await;

    assert_eq!(report.limit, Some(PromptLimit::WallClock));
    assert_eq!(
        report.result.expect("the wrap-up answers").text.as_deref(),
        Some("wrapped up")
    );
    assert_eq!(
        provider.requests()[0].tool_choice(),
        Some(&ToolChoice::None)
    );
    assert_eq!(agent.to_record().time_used_ms, None, "the answer is in");
    shut_down(agent).await;
}

/// A closed session refuses to go on, and its record still says where the
/// prompt stopped.
#[tokio::test(start_paused = true)]
async fn a_closed_session_keeps_what_its_prompt_used() {
    let (session_id, whole) = log_of_a_missed_wrap_up().await;
    let record = SessionRecord::from_log(&session_id, whole).expect("the log opened the session");
    let (client, _) = scripted_client(Vec::new());
    let mut agent = resume(client, record)
        .build()
        .await
        .expect("the record resumes");
    agent
        .shutdown(ShutdownReason::Completed)
        .await
        .expect("the agent shuts down");
    let before = agent.to_record();
    assert_eq!(before.time_used_ms, Some(60_000));

    let continued = agent.continue_prompt().await;
    sleep(Duration::from_secs(1_000)).await;
    let after_continuing = agent.to_record();
    let prompted = agent.prompt("go on").await;
    sleep(Duration::from_secs(1_000)).await;
    let after_prompting = agent.to_record();

    for report in [continued, prompted] {
        assert!(matches!(report.result, Err(Error::SessionClosed)));
        assert_eq!(report.limit, None, "a refused prompt reaches no limit");
    }
    for after in [after_continuing, after_prompting] {
        assert_eq!(after.time_used_ms, before.time_used_ms);
        assert_eq!(after.wrap_up, before.wrap_up);
    }
}

/// New input ends a limited prompt only once it is part of the conversation.
#[tokio::test(start_paused = true)]
async fn input_that_is_not_committed_leaves_the_limit_in_place() {
    let (session_id, whole) = log_of_a_missed_wrap_up().await;
    let limit = Some(PromptLimit::ToolRounds { max: 1 });

    // Refused input.
    let record =
        SessionRecord::from_log(&session_id, whole.clone()).expect("the log opened the session");
    let (client, provider) =
        scripted_client(vec![ScriptedCall::response(text_response("wrapped up"))]);
    let mut agent = resume(client, record)
        .build()
        .await
        .expect("the record resumes");
    for _ in 0..2 {
        let refused = agent.prompt(Vec::<ContentPart>::new()).await;
        assert!(matches!(
            refused.result,
            Err(Error::Agent(AgentError::EmptyInput))
        ));
        assert_eq!(refused.limit, None);
        let record = agent.to_record();
        assert_eq!((record.wrap_up, record.time_used_ms), (limit, Some(60_000)));
    }
    let report = agent.continue_prompt().await;
    assert_eq!(report.limit, limit);
    assert_eq!(
        provider.requests()[0].tool_choice(),
        Some(&ToolChoice::None)
    );
    shut_down(agent).await;

    // The rounds the prompt used stand as well, before it has been asked to
    // wrap up. This agent has run nothing when it refuses the input.
    let record = after_a_round(&session_id, &whole);
    assert_eq!(record.wrap_up, None);
    let used = record.prompt_progress;
    assert_eq!(
        used.map(|used| (used.turns, used.tool_rounds)),
        Some((1, 1))
    );
    let (client, _) = scripted_client(vec![ScriptedCall::response(text_response("wrapped up"))]);
    let mut agent = resume(client, record)
        .options(CodingAgentOptions::default().with_max_tool_rounds(1))
        .build()
        .await
        .expect("the record resumes");
    for _ in 0..2 {
        let refused = agent.prompt(Vec::<ContentPart>::new()).await;
        assert!(refused.result.is_err());
        assert_eq!(agent.to_record().prompt_progress, used);
    }
    assert_eq!(agent.continue_prompt().await.limit, limit);
    shut_down(agent).await;

    // A process that stops anywhere around the commit of the input. The round
    // it starts from is open, so that is closed first.
    let asked = whole
        .iter()
        .rposition(|entry| {
            matches!(&entry.commit, SessionCommit::Messages { messages }
                if matches!(messages.as_slice(), [StoredMessage::Assistant { .. }]))
        })
        .expect("the model asked for a tool");
    let record = SessionRecord::from_log(&session_id, whole[..=asked].to_vec())
        .expect("the log opened the session");
    assert!(record.round_progress.is_some());
    let second = Timeline::default();
    let (client, _) = scripted_client(vec![ScriptedCall::response(text_response("ok"))]);
    let mut agent = resume(client, record)
        .session_log(Arc::new(second.clone()))
        .build()
        .await
        .expect("the record resumes");
    let report = agent.prompt("go on").await;
    assert_eq!(report.limit, None);
    shut_down(agent).await;
    let held = entries(&second.all());
    let mut closed_round = false;
    for stop in 1..=held.len() {
        let record = SessionRecord::from_log(&session_id, held[..stop].to_vec())
            .expect("the successor opened the session again");
        let replaced = record.messages.iter().any(|message| {
            matches!(message, StoredMessage::User { content, .. }
                if content.text_content() == "go on")
        });
        closed_round |= !replaced && record.round_progress.is_none();
        assert_eq!(
            record.wrap_up,
            limit.filter(|_| !replaced),
            "stopped at {stop}"
        );
        if let Some(used) = record.prompt_progress {
            assert_eq!(
                used.turns,
                if replaced { 0 } else { 2 },
                "stopped at {stop}"
            );
        }
    }
    assert!(closed_round, "a stop between the round and the input");
}

/// The record's messages at the precision they are stored with.
fn stored(record: &SessionRecord) -> Vec<StoredMessage> {
    let json = serde_json::to_string(&record.messages).expect("the messages serialize");
    serde_json::from_str(&json).expect("the messages parse")
}

#[tokio::test]
async fn new_input_after_a_takeover_closes_the_open_round_without_running_it() {
    let mut record = SessionRecord::new(SessionScope::root(SessionId::new("ses_open")));
    record.provider = Some("test".into());
    record.model = Some("model".into());
    let mut open = entry("ses_open", SessionCommit::Opened {
        record: Box::new(record),
    });
    open.event_seq = 7;
    let calls = StoredMessage::Assistant {
        content:        String::new(),
        tool_calls:     ["call_1", "call_2"]
            .map(|id| ToolCall::function(id, "effect", json!({})))
            .into(),
        provider_parts: Vec::new(),
        usage:          Usage::default(),
        response_id:    String::new(),
        timestamp:      UNIX_EPOCH,
    };
    let record = SessionRecord::from_log(&SessionId::new("ses_open"), [
        open,
        entry("ses_open", SessionCommit::Messages {
            messages: vec![calls],
        }),
        entry("ses_child", SessionCommit::ToolStarted {
            tool_call_id: "call_2".into(),
        }),
        entry("ses_open", SessionCommit::ToolStarted {
            tool_call_id: "call_1".into(),
        }),
        entry("ses_open", SessionCommit::ToolCompleted {
            result: ToolResult {
                tool_call_id: "call_1".into(),
                name:         Some("effect".into()),
                content:      vec![ContentPart::Text {
                    text: "call_1 done".into(),
                }],
                is_error:     false,
            },
        }),
    ])
    .expect("the log opened the session");
    assert_eq!(record.last_event_seq, 7);

    let timeline = Timeline::default();
    let (client, _) = scripted_client(vec![ScriptedCall::response(text_response("ok"))]);
    let mut agent = resume(client, record)
        .tools([timeline.effect_tool()])
        .build()
        .await
        .expect("the record resumes");

    agent
        .prompt("do something else")
        .await
        .result
        .expect("the prompt succeeds");

    assert_eq!(results(&agent.to_record()), [
        ("call_1".to_owned(), "call_1 done".to_owned(), false),
        ("call_2".to_owned(), "Cancelled".to_owned(), true),
    ]);
    assert!(timeline.all().is_empty(), "no call ran");
    shut_down(agent).await;
}

#[tokio::test]
async fn compaction_reaches_the_log() {
    let timeline = Timeline::default();
    let (client, _) = client_from(
        ScriptedProvider::new(vec![
            ScriptedCall::response(text_response("one")),
            ScriptedCall::response(text_response("two")),
        ])
        .completing(vec![ScriptedCompletion::response(text_response(
            "a summary of the work so far",
        ))]),
    );
    let mut agent = build(client, &timeline).await;
    for input in ["first", "second"] {
        agent
            .prompt(input)
            .await
            .result
            .expect("the prompt succeeds");
    }
    agent
        .compact(CompactionOptions::new().preserve_turns(1))
        .await
        .expect("the compaction succeeds");
    let live = agent.to_record();
    shut_down(agent).await;

    let record = SessionRecord::from_log(live.scope.session_id(), entries(&timeline.all()))
        .expect("the log opened the session");

    assert!(
        record
            .messages
            .iter()
            .any(|message| matches!(message, StoredMessage::Compaction { .. })),
        "{:?}",
        record.messages
    );
    assert_eq!(record.messages, stored(&live));
}

/// A log that refuses the first tool start it is given.
struct RefusesStarts;

#[async_trait]
impl SessionLog for RefusesStarts {
    async fn append(&self, entry: &SessionLogEntry) -> Result<(), EventSinkError> {
        match entry.commit {
            SessionCommit::ToolStarted { .. } => Err(EventSinkError::new("the disk is full")),
            _ => Ok(()),
        }
    }
}

#[tokio::test]
async fn a_call_the_log_could_not_record_does_not_run() {
    let timeline = Timeline::default();
    let (client, _) = scripted_client(vec![ScriptedCall::response(tool_call_response(
        "effect",
        "call_1",
        json!({}),
    ))]);
    let mut agent = CodingAgent::builder(client, environment())
        .model("test/model")
        .tools([timeline.effect_tool()])
        .session_log(Arc::new(RefusesStarts))
        .build()
        .await
        .expect("the agent builds");

    let report = agent.prompt("go").await;

    assert!(
        matches!(&report.result, Err(Error::EventSink(error)) if error.message() == "the disk is full"),
        "{:?}",
        report.result
    );
    assert!(timeline.all().is_empty(), "the call did not run");
    assert!(matches!(
        agent.prompt("again").await.result,
        Err(Error::SessionClosed)
    ));
}

/// A log that says when it is given a tool start, and then waits.
struct HoldsStarts {
    reached: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl SessionLog for HoldsStarts {
    async fn append(&self, entry: &SessionLogEntry) -> Result<(), EventSinkError> {
        if matches!(entry.commit, SessionCommit::ToolStarted { .. }) {
            self.reached.notify_one();
            self.release.notified().await;
        }
        Ok(())
    }
}

#[tokio::test]
async fn a_call_cancelled_while_its_start_is_logged_does_not_run() {
    let timeline = Timeline::default();
    let reached = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (client, _) = scripted_client(vec![ScriptedCall::response(tool_call_response(
        "effect",
        "call_1",
        json!({}),
    ))]);
    let mut agent = CodingAgent::builder(client, environment())
        .model("test/model")
        .tools([timeline.effect_tool()])
        .session_log(Arc::new(HoldsStarts {
            reached: Arc::clone(&reached),
            release: Arc::clone(&release),
        }))
        .build()
        .await
        .expect("the agent builds");
    let control = agent.control_handle();

    let (report, ()) = tokio::join!(agent.prompt("go"), async {
        reached.notified().await;
        assert!(control.abort());
        release.notify_one();
    });

    assert!(
        matches!(report.result, Err(Error::Interrupted(_))),
        "{:?}",
        report.result
    );
    assert!(timeline.all().is_empty(), "the call did not run");
    assert_eq!(results(&agent.to_record()), [(
        "call_1".to_owned(),
        "Cancelled".to_owned(),
        true
    )]);
    shut_down(agent).await;
}

/// Pebble adds a reminder to the conversation after ten turns without a task
/// tool, together with the answer to the request that carried it.
#[tokio::test]
async fn a_log_that_stops_near_a_task_reminder_can_be_continued() {
    let timeline = Timeline::default();
    let (client, _) = scripted_client(vec![ScriptedCall::response(text_response("ok")); 11]);
    let mut agent = build(client, &timeline).await;
    for _ in 0..11 {
        agent
            .prompt("go")
            .await
            .result
            .expect("the prompt succeeds");
    }
    let session_id = agent.session().session_id().clone();
    shut_down(agent).await;

    let whole = entries(&timeline.all());
    let mut reminded = false;
    for stop in 1..=whole.len() {
        let record = SessionRecord::from_log(&session_id, whole[..stop].to_vec())
            .expect("the log opened the session");
        reminded |= record
            .messages
            .iter()
            .any(|message| matches!(message, StoredMessage::System { .. }));
        let answered = matches!(
            record.messages.last(),
            None | Some(StoredMessage::Assistant { .. })
        );
        let (client, _) = scripted_client(vec![ScriptedCall::response(text_response("ok"))]);
        let mut successor = resume(client, record)
            .build()
            .await
            .expect("the record resumes");

        let outcome = successor.continue_prompt().await.result;

        assert_eq!(outcome.is_err(), answered, "stopped at {stop}: {outcome:?}");
        shut_down(successor).await;
    }
    assert!(reminded, "the conversation got its reminder");
}

fn entry(session_id: &str, commit: SessionCommit) -> SessionLogEntry {
    let mut entry: SessionLogEntry = serde_json::from_value(json!({
        "stream_id": "ses_open",
        "session_id": session_id,
        "event_seq": 0,
        "timestamp": "2026-01-01T00:00:00.500Z",
        "commit": {"kind": "tool_started", "tool_call_id": ""},
    }))
    .expect("the entry parses");
    entry.commit = commit;
    entry
}

#[test]
fn an_entry_keeps_its_serialized_shape() {
    let entry = entry("ses_open", SessionCommit::ToolStarted {
        tool_call_id: "call_1".into(),
    });
    assert_eq!(
        entry.timestamp,
        UNIX_EPOCH + Duration::from_millis(1_767_225_600_500)
    );
    assert_eq!(
        serde_json::to_value(&entry).expect("the entry serializes"),
        json!({
            "stream_id": "ses_open",
            "session_id": "ses_open",
            "event_seq": 0,
            "timestamp": "2026-01-01T00:00:00.500Z",
            "commit": {"kind": "tool_started", "tool_call_id": "call_1"},
        })
    );
}
