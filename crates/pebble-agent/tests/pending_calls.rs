//! Prompts that return while a tool call is held outside the process.

use std::collections::{HashSet, VecDeque};
use std::future::pending;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures_util::stream;
use lithos_llm::catalog::{ModelId, ProviderId};
use lithos_llm::middleware::CallContext;
use lithos_llm::types::{
    ContentPart, Error as LlmError, Message, Request, Response, ResponseStream, Role, StreamEvent,
    ToolCall, ToolChoice, ToolResult,
};
use pebble_agent::{
    Agent, AgentBuilder, AgentConfig, AgentControlHandle, AgentError, AgentEvent, AgentState,
    ConversationProjection, ModelService, PromptLimit, PromptProgress, RoundProgress, Tool,
    ToolAnswer, ToolCallNext, ToolCallRequest, ToolCatalog, ToolDiscoveryNext, ToolErrorKind,
    ToolMiddleware, ToolOutcome, ToolOutputMetadata, ToolScheduling, ToolSystemError, TurnContext,
};
use serde_json::json;
use tokio::sync::broadcast;
use tokio::task::yield_now;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

/// How long a test waits for a prompt that must not hang.
const PATIENCE: Duration = Duration::from_secs(5);

type Requests = Arc<Mutex<Vec<Request>>>;

/// Answers from a script and refuses a request whose calls lack results, as a
/// provider does.
struct ScriptedModel {
    responses: Mutex<VecDeque<Response>>,
    requests:  Requests,
}

#[async_trait]
impl ModelService for ScriptedModel {
    async fn stream(
        &self,
        request: Request,
        _context: CallContext,
    ) -> Result<ResponseStream, LlmError> {
        assert_paired(request.messages());
        self.requests.lock().expect("healthy lock").push(request);
        let response = self
            .responses
            .lock()
            .expect("healthy lock")
            .pop_front()
            .expect("the script has another response");
        Ok(ResponseStream::new(stream::iter([Ok(
            StreamEvent::Ended {
                response: Box::new(response),
            },
        )])))
    }
}

/// Checks that every call has exactly one result before the next turn.
fn assert_paired(messages: &[Message]) {
    let mut open = HashSet::new();
    for message in messages {
        assert!(
            open.is_empty() || message.role() == Role::Tool,
            "calls {open:?} have no result: {messages:?}"
        );
        for part in message.content() {
            match part {
                ContentPart::ToolCall(call) => assert!(open.insert(call.id.clone())),
                ContentPart::ToolResult(result) => {
                    assert!(open.remove(&result.tool_call_id), "{result:?}");
                }
                _ => {}
            }
        }
    }
    assert!(open.is_empty(), "calls {open:?} have no result");
}

fn response(content: Vec<ContentPart>) -> Response {
    Response::new(ProviderId::new("test"), ModelId::new("model"), content)
}

fn answer(text: &str) -> Response {
    response(vec![ContentPart::Text {
        text: text.to_owned(),
    }])
}

/// A turn that calls the named tools with the ids `call_0`, `call_1`, ...
fn asks_for(names: &[&str]) -> Response {
    response(
        names
            .iter()
            .enumerate()
            .map(|(index, name)| {
                ContentPart::ToolCall(ToolCall::function(
                    format!("call_{index}"),
                    *name,
                    json!({}),
                ))
            })
            .collect(),
    )
}

/// Leaves every call to `device` pending until `open` is set.
struct Gate {
    open: Arc<AtomicBool>,
}

#[async_trait]
impl ToolMiddleware for Gate {
    async fn call(
        &self,
        request: ToolCallRequest,
        next: ToolCallNext<'_>,
    ) -> Result<ToolOutcome, ToolSystemError> {
        if request.call().name == "device" && !self.open.load(Ordering::SeqCst) {
            return Ok(ToolOutcome::pending().with_metadata(ToolOutputMetadata {
                details:   Some(json!({"ask": "Use the device?"})),
                artifacts: Vec::new(),
            }));
        }
        next.run(request).await
    }
}

/// A tool that counts its runs.
fn counting(name: &str, runs: &Arc<AtomicUsize>) -> Tool {
    let runs = Arc::clone(runs);
    Tool::function(name, name, json!({}), move |context, _arguments| {
        runs.fetch_add(1, Ordering::SeqCst);
        let output = format!("{} ran", context.tool_name());
        async move {
            // Lets a call that wrongly runs beside this one start before it ends.
            yield_now().await;
            Ok(output.into())
        }
    })
    .expect("the tool is valid")
}

/// What one test drives: the script's requests, the gate, and the tool runs.
struct Fixture {
    requests: Requests,
    open:     Arc<AtomicBool>,
    device:   Arc<AtomicUsize>,
    local:    Arc<AtomicUsize>,
}

impl Fixture {
    fn new() -> Self {
        Self {
            requests: Requests::default(),
            open:     Arc::default(),
            device:   Arc::default(),
            local:    Arc::default(),
        }
    }

    fn builder(&self, script: impl IntoIterator<Item = Response>) -> AgentBuilder {
        let model = ScriptedModel {
            responses: Mutex::new(script.into_iter().collect()),
            requests:  Arc::clone(&self.requests),
        };
        Agent::builder(model, "test/model")
            .tools([
                counting("device", &self.device),
                counting("local", &self.local),
            ])
            .tool_middleware(Arc::new(Gate {
                open: Arc::clone(&self.open),
            }))
    }

    fn agent(&self, script: impl IntoIterator<Item = Response>) -> Agent {
        self.builder(script).build().expect("the agent builds")
    }

    fn request_count(&self) -> usize {
        self.requests.lock().expect("healthy lock").len()
    }

    fn last_tool_choice(&self) -> Option<ToolChoice> {
        let requests = self.requests.lock().expect("healthy lock");
        requests.last()?.tool_choice().cloned()
    }
}

fn ids(calls: &[ToolCall]) -> Vec<&str> {
    calls.iter().map(|call| call.id.as_str()).collect()
}

/// Each committed result as `(call id, text, is_error)`, in history order.
fn results(messages: &[Message]) -> Vec<(String, String, bool)> {
    messages
        .iter()
        .flat_map(Message::content)
        .filter_map(|part| match part {
            ContentPart::ToolResult(result) => {
                let text = result
                    .content
                    .iter()
                    .filter_map(|part| match part {
                        ContentPart::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect();
                Some((result.tool_call_id.clone(), text, result.is_error))
            }
            _ => None,
        })
        .collect()
}

fn result(id: &str, text: &str, is_error: bool) -> (String, String, bool) {
    (id.to_owned(), text.to_owned(), is_error)
}

fn supplied(id: &str, text: &str) -> ToolAnswer {
    ToolAnswer::outcome(id, ToolOutcome::success(text.into()))
}

fn drained(receiver: &mut broadcast::Receiver<AgentEvent>) -> Vec<AgentEvent> {
    let mut events = Vec::new();
    while let Ok(event) = receiver.try_recv() {
        events.push(event);
    }
    events
}

#[tokio::test]
async fn a_prompt_returns_with_a_pending_call_and_another_agent_resumes_it() {
    let fixture = Fixture::new();
    let mut first = fixture.agent([asks_for(&["device", "local"])]);
    let mut events = first.subscribe();

    let outcome = first.prompt("work").await.expect("the prompt returns");

    assert_eq!(ids(outcome.pending_calls()), ["call_0"]);
    assert_eq!(outcome.response(), None);
    assert_eq!((outcome.turn_count(), outcome.tool_call_count()), (1, 2));
    assert_eq!(first.state(), AgentState::Idle);
    assert_eq!(results(first.messages()), [result(
        "call_1",
        "local ran",
        false
    )]);
    let events = drained(&mut events);
    assert!(events.iter().any(|event| matches!(
        event,
        AgentEvent::ToolPending { call, metadata }
            if call.id == "call_0" && metadata.details == Some(json!({"ask": "Use the device?"}))
    )));
    assert!(matches!(
        events.last(),
        Some(AgentEvent::PromptPending { calls }) if ids(calls) == ["call_0"]
    ));

    // Only the messages cross to the second agent.
    let mut second = fixture
        .builder([answer("done")])
        .messages(first.messages().to_vec())
        .build()
        .expect("the agent builds");
    assert_eq!(ids(&second.pending_calls()), ["call_0"]);
    for refused in [second.prompt("more").await, second.continue_prompt().await] {
        assert!(
            matches!(
                &refused,
                Err(AgentError::ToolCallsPending { tool_call_ids }) if *tool_call_ids == ["call_0"]
            ),
            "{refused:?}"
        );
    }
    assert_eq!(second.messages(), first.messages(), "nothing was committed");

    let outcome = second
        .resume_prompt([supplied("call_0", "photo")])
        .await
        .expect("the prompt resumes");

    assert_eq!(outcome.text(), "done");
    assert!(outcome.pending_calls().is_empty());
    assert!(second.pending_calls().is_empty());
    assert_eq!(results(second.messages()), [
        result("call_1", "local ran", false),
        result("call_0", "photo", false),
    ]);
    assert_eq!(
        fixture.local.load(Ordering::SeqCst),
        1,
        "it is not run again"
    );
    assert_eq!(fixture.device.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.request_count(), 2);

    let repeated = second.resume_prompt([supplied("call_0", "photo")]).await;
    assert!(
        matches!(&repeated, Err(AgentError::ToolCallNotPending { tool_call_id }) if tool_call_id == "call_0"),
        "{repeated:?}"
    );
}

#[tokio::test]
async fn the_model_is_not_asked_until_every_pending_call_is_answered() {
    let fixture = Fixture::new();
    let mut agent = fixture.agent([asks_for(&["device", "device"]), answer("done")]);

    let outcome = agent.prompt("work").await.expect("the prompt returns");
    assert_eq!(ids(outcome.pending_calls()), ["call_0", "call_1"]);
    assert_eq!(
        agent.messages().len(),
        2,
        "a round without results adds no message"
    );

    // One wrong answer refuses the good one beside it.
    let mixed = agent
        .resume_prompt([supplied("call_1", "second"), ToolAnswer::run("call_9")])
        .await;
    assert!(matches!(mixed, Err(AgentError::ToolCallNotPending { .. })));
    assert_eq!(agent.messages().len(), 2);

    let outcome = agent
        .resume_prompt([supplied("call_1", "second")])
        .await
        .expect("a partial answer is accepted");
    assert_eq!(ids(outcome.pending_calls()), ["call_0"]);
    assert_eq!(fixture.request_count(), 1);

    let outcome = agent
        .resume_prompt([ToolAnswer::outcome(
            "call_0",
            ToolOutcome::failure(ToolErrorKind::Denied, "no"),
        )])
        .await
        .expect("the prompt resumes");
    assert_eq!(outcome.text(), "done");
    assert_eq!(results(agent.messages()), [
        result("call_1", "second", false),
        result("call_0", "no", true),
    ]);
}

#[tokio::test]
async fn an_allowed_call_runs_through_middleware_on_resume() {
    let fixture = Fixture::new();
    let mut agent = fixture.agent([asks_for(&["device", "local"]), answer("done")]);
    agent.prompt("work").await.expect("the prompt returns");

    let outcome = agent
        .resume_prompt([ToolAnswer::run("call_0")])
        .await
        .expect("the prompt returns");
    assert_eq!(
        ids(outcome.pending_calls()),
        ["call_0"],
        "the gate still holds it"
    );
    assert_eq!(fixture.device.load(Ordering::SeqCst), 0);

    fixture.open.store(true, Ordering::SeqCst);
    let outcome = agent
        .resume_prompt([ToolAnswer::run("call_0")])
        .await
        .expect("the prompt resumes");

    assert_eq!(outcome.text(), "done");
    assert_eq!(fixture.device.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.local.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn steering_queued_while_a_call_is_pending_follows_its_result() {
    let fixture = Fixture::new();
    let mut agent = fixture.agent([asks_for(&["device"]), answer("steered")]);
    agent.prompt("work").await.expect("the prompt returns");

    assert!(agent.steer("never mind"));
    agent
        .resume_prompt([ToolAnswer::outcome(
            "call_0",
            ToolOutcome::failure(ToolErrorKind::Cancelled, "skipped"),
        )])
        .await
        .expect("the prompt resumes");

    let roles: Vec<Role> = agent.messages().iter().map(Message::role).collect();
    assert_eq!(roles, [
        Role::User,
        Role::Assistant,
        Role::Tool,
        Role::User,
        Role::Assistant
    ]);
}

/// Ends the round from inside a tool that runs beside the pending call.
fn agent_that_ends_its_round(
    fixture: &Fixture,
    script: impl IntoIterator<Item = Response>,
    end: impl Fn(&AgentControlHandle) + Send + Sync + 'static,
) -> Agent {
    let control = AgentControlHandle::detached();
    let handle = control.clone();
    let ending = Tool::function(
        "ending",
        "ending",
        json!({}),
        move |_context, _arguments| {
            end(&handle);
            async { Ok("ended".into()) }
        },
    )
    .expect("the tool is valid");
    fixture
        .builder(script)
        .tools([ending])
        .control_handle(control)
        .build()
        .expect("the agent builds")
}

#[tokio::test]
async fn a_steer_during_the_round_cancels_its_pending_calls() {
    let fixture = Fixture::new();
    let mut agent = agent_that_ends_its_round(
        &fixture,
        [asks_for(&["device", "ending"]), answer("steered")],
        |control| assert!(control.steer("instead")),
    );
    let mut events = agent.subscribe();

    let outcome = agent.prompt("work").await.expect("the prompt completes");

    assert_eq!(outcome.text(), "steered");
    assert_eq!(
        results(agent.messages())[0],
        result("call_0", "Cancelled", true)
    );
    assert!(drained(&mut events).iter().any(|event| matches!(
        event,
        AgentEvent::ToolCompleted { result, error_kind: Some(ToolErrorKind::Cancelled), .. }
            if result.tool_call_id == "call_0"
    )));
}

#[tokio::test]
async fn an_abort_leaves_no_call_pending() {
    let fixture = Fixture::new();
    let mut agent = agent_that_ends_its_round(
        &fixture,
        [asks_for(&["device", "ending"]), answer("next")],
        |control| assert!(control.abort()),
    );

    let aborted = agent.prompt("work").await;

    assert!(matches!(aborted, Err(AgentError::Aborted)), "{aborted:?}");
    assert_paired(agent.messages());
    agent
        .prompt("again")
        .await
        .expect("the agent stays reusable");
}

#[tokio::test]
async fn a_cancelled_resume_keeps_the_answers_it_was_given() {
    let fixture = Fixture::new();
    let mut agent = fixture.agent([asks_for(&["device", "device", "device"])]);
    agent.prompt("work").await.expect("the prompt returns");
    fixture.open.store(true, Ordering::SeqCst);
    let cancel = CancellationToken::new();
    cancel.cancel();

    let aborted = agent
        .resume_prompt_with_cancellation(
            [supplied("call_1", "arrived"), ToolAnswer::run("call_2")],
            &cancel,
        )
        .await;

    assert!(matches!(aborted, Err(AgentError::Aborted)), "{aborted:?}");
    assert_eq!(results(agent.messages()), [
        result("call_0", "Cancelled", true),
        result("call_1", "arrived", false),
        result("call_2", "Cancelled", true),
    ]);
    assert_eq!(fixture.device.load(Ordering::SeqCst), 0);
}

/// Fails one part of the tool system once it is armed.
struct Failing {
    discovery: Arc<AtomicBool>,
}

#[async_trait]
impl ToolMiddleware for Failing {
    async fn discover(
        &self,
        context: TurnContext<'_>,
        next: ToolDiscoveryNext<'_>,
    ) -> Result<ToolCatalog, ToolSystemError> {
        if self.discovery.load(Ordering::SeqCst) {
            return Err(ToolSystemError::new("discovery is down"));
        }
        next.run(context).await
    }

    async fn call(
        &self,
        request: ToolCallRequest,
        next: ToolCallNext<'_>,
    ) -> Result<ToolOutcome, ToolSystemError> {
        if request.call().name == "local" {
            return Err(ToolSystemError::new("policy is down"));
        }
        next.run(request).await
    }
}

#[tokio::test]
async fn a_tool_system_failure_strands_no_call() {
    let fixture = Fixture::new();
    let discovery = Arc::new(AtomicBool::new(false));
    let mut agent = fixture
        .builder([asks_for(&["device"]), asks_for(&["device", "local"])])
        .tool_middleware(Arc::new(Failing {
            discovery: Arc::clone(&discovery),
        }))
        .build()
        .expect("the agent builds");
    agent.prompt("work").await.expect("the prompt returns");

    // Nothing ran, so the call can still be answered.
    discovery.store(true, Ordering::SeqCst);
    let failed = agent.resume_prompt([ToolAnswer::run("call_0")]).await;
    assert!(matches!(failed, Err(AgentError::ToolSystem { .. })));
    assert_eq!(ids(&agent.pending_calls()), ["call_0"]);

    // A failure in a round that ran ends the prompt with every call answered.
    discovery.store(false, Ordering::SeqCst);
    let failed = agent.resume_prompt([supplied("call_0", "photo")]).await;
    assert!(matches!(failed, Err(AgentError::ToolSystem { .. })));
    assert!(agent.pending_calls().is_empty());
    assert_paired(agent.messages());
}

#[tokio::test]
async fn a_resumed_prompt_keeps_the_budget_it_has_left() {
    for (config, limit) in [
        (
            AgentConfig {
                max_tool_rounds: Some(1),
                ..AgentConfig::default()
            },
            PromptLimit::ToolRounds { max: 1 },
        ),
        (
            AgentConfig {
                max_turns: Some(1),
                ..AgentConfig::default()
            },
            PromptLimit::ModelTurns { max: 1 },
        ),
    ] {
        let fixture = Fixture::new();
        let mut agent = fixture
            .builder([asks_for(&["device"]), answer("what I have")])
            .config(config)
            .build()
            .expect("the agent builds");
        let outcome = agent.prompt("work").await.expect("the prompt returns");
        assert_eq!((outcome.turn_count(), outcome.tool_round_count()), (1, 1));

        let outcome = agent
            .resume_prompt([supplied("call_0", "photo")])
            .await
            .expect("the prompt wraps up");

        assert_eq!(outcome.limit(), Some(limit));
        assert_eq!(outcome.text(), "what I have");
        assert_eq!(fixture.last_tool_choice(), Some(ToolChoice::None));
    }

    // One more round fits, and the counts cover the prompt from its start.
    let fixture = Fixture::new();
    let mut agent = fixture.agent([
        asks_for(&["device"]),
        asks_for(&["local"]),
        answer("done"),
        answer("next"),
    ]);
    agent.prompt("work").await.expect("the prompt returns");
    let outcome = agent
        .resume_prompt([supplied("call_0", "photo")])
        .await
        .expect("the prompt resumes");
    assert_eq!(
        (
            outcome.turn_count(),
            outcome.tool_call_count(),
            outcome.tool_round_count()
        ),
        (3, 2, 2)
    );
    let next = agent.prompt("next").await.expect("the prompt completes");
    assert_eq!((next.turn_count(), next.tool_round_count()), (1, 0));
}

#[tokio::test]
async fn resumed_calls_keep_the_order_their_whole_round_needs() {
    let fixture = Fixture::new();
    let mut agent = fixture
        .builder([asks_for(&["ordered", "device", "device"]), answer("done")])
        .tools([ordered(&Arc::default())])
        .build()
        .expect("the agent builds");
    agent.prompt("work").await.expect("the prompt returns");
    fixture.open.store(true, Ordering::SeqCst);
    let mut events = agent.subscribe();

    agent
        .resume_prompt([ToolAnswer::run("call_1"), ToolAnswer::run("call_2")])
        .await
        .expect("the prompt resumes");

    let order: Vec<_> = drained(&mut events)
        .into_iter()
        .filter_map(|event| match event {
            AgentEvent::ToolStarted { call } => Some(("start", call.id)),
            AgentEvent::ToolCompleted { result, .. } => Some(("end", result.tool_call_id)),
            _ => None,
        })
        .collect();
    assert_eq!(
        order,
        [
            ("start", "call_1"),
            ("end", "call_1"),
            ("start", "call_2"),
            ("end", "call_2")
        ]
        .map(|(step, id)| (step, id.to_owned()))
    );
}

/// A call that must run in order does not overtake a pending one, on either
/// side of it.
#[tokio::test]
async fn a_pending_call_keeps_the_order_its_round_needs() {
    // Whether the call to `device` is itself the one that must keep its place.
    for is_device_ordered in [false, true] {
        let fixture = Fixture::new();
        let runs = Arc::default();
        let other = if is_device_ordered {
            counting("later", &runs)
        } else {
            counting("later", &runs).with_scheduling(ToolScheduling::Sequential)
        };
        let model = ScriptedModel {
            responses: Mutex::new([asks_for(&["device", "later"]), answer("done")].into()),
            requests:  Arc::clone(&fixture.requests),
        };
        let device = counting("device", &fixture.device);
        let device = if is_device_ordered {
            device.with_scheduling(ToolScheduling::Sequential)
        } else {
            device
        };
        let mut agent = Agent::builder(model, "test/model")
            .tools([device, other])
            .tool_middleware(Arc::new(Gate {
                open: Arc::clone(&fixture.open),
            }))
            .build()
            .expect("the agent builds");

        let outcome = agent.prompt("work").await.expect("the prompt returns");
        assert_eq!(ids(outcome.pending_calls()), ["call_0"]);
        let outcome = agent
            .resume_prompt([supplied("call_0", "photo")])
            .await
            .expect("the prompt resumes");

        assert_eq!(outcome.text(), "done");
        assert_eq!(runs.load(Ordering::SeqCst), 0, "the later call never ran");
        let results = results(agent.messages());
        assert!(
            matches!(&results[0], (id, text, true) if id == "call_1" && text.contains("in order")),
            "{results:?}"
        );
        assert_eq!(results[1].0, "call_0");
    }
}

/// Cancels the prompt from inside discovery, which then fails or never ends.
struct CancellingDiscovery {
    armed:  Arc<AtomicBool>,
    cancel: CancellationToken,
    hangs:  bool,
}

#[async_trait]
impl ToolMiddleware for CancellingDiscovery {
    async fn discover(
        &self,
        context: TurnContext<'_>,
        next: ToolDiscoveryNext<'_>,
    ) -> Result<ToolCatalog, ToolSystemError> {
        if !self.armed.load(Ordering::SeqCst) {
            return next.run(context).await;
        }
        self.cancel.cancel();
        if self.hangs {
            pending::<()>().await;
        }
        Err(ToolSystemError::new("discovery is down"))
    }
}

#[tokio::test]
async fn cancelling_a_resume_during_discovery_keeps_the_answers_it_was_given() {
    for hangs in [false, true] {
        let fixture = Fixture::new();
        let armed = Arc::new(AtomicBool::new(false));
        let cancel = CancellationToken::new();
        let mut agent = fixture
            .builder([asks_for(&["device", "device"])])
            .tool_middleware(Arc::new(CancellingDiscovery {
                armed: Arc::clone(&armed),
                cancel: cancel.clone(),
                hangs,
            }))
            .build()
            .expect("the agent builds");
        agent.prompt("work").await.expect("the prompt returns");
        armed.store(true, Ordering::SeqCst);

        let aborted = timeout(
            PATIENCE,
            agent.resume_prompt_with_cancellation(
                [supplied("call_0", "arrived"), ToolAnswer::run("call_1")],
                &cancel,
            ),
        )
        .await
        .expect("the cancellation ends the prompt");

        assert!(matches!(aborted, Err(AgentError::Aborted)), "{aborted:?}");
        assert_eq!(results(agent.messages()), [
            result("call_0", "arrived", false),
            result("call_1", "Cancelled", true),
        ]);
    }
}

#[tokio::test]
async fn an_interrupt_during_a_resume_is_announced_before_the_prompt_parks() {
    let fixture = Fixture::new();
    let control = AgentControlHandle::detached();
    let handle = control.clone();
    let mut agent = fixture
        .builder([asks_for(&["device"]), answer("steered")])
        .control_handle(control)
        .event_projection(Arc::new(move |event: &AgentEvent| match event {
            AgentEvent::ToolCompleted { .. } => assert!(handle.interrupt()),
            // Steers only once it hears that the interrupt took effect.
            AgentEvent::TurnInterrupted { .. } => assert!(handle.enqueue_steering("instead")),
            _ => {}
        }))
        .build()
        .expect("the agent builds");
    agent.prompt("work").await.expect("the prompt returns");

    let outcome = timeout(PATIENCE, agent.resume_prompt([supplied("call_0", "photo")]))
        .await
        .expect("the prompt does not hang")
        .expect("the prompt completes");

    assert_eq!(outcome.text(), "steered");
}

struct RecordingCommits(Arc<Mutex<Vec<Vec<String>>>>);

impl ConversationProjection for RecordingCommits {
    fn tool_results_committed(&self, calls: &[ToolCall], results: &[ToolResult], _cancelled: bool) {
        assert_eq!(
            ids(calls),
            results
                .iter()
                .map(|result| result.tool_call_id.as_str())
                .collect::<Vec<_>>()
        );
        self.0
            .lock()
            .expect("healthy lock")
            .push(calls.iter().map(|call| call.id.clone()).collect());
    }
}

#[tokio::test]
async fn a_projection_sees_each_part_of_the_round_with_its_own_calls() {
    let fixture = Fixture::new();
    let commits = Arc::new(Mutex::new(Vec::new()));
    let mut agent = fixture
        .builder([asks_for(&["device", "local", "device"]), answer("done")])
        .conversation_projection(Arc::new(RecordingCommits(Arc::clone(&commits))))
        .build()
        .expect("the agent builds");

    agent.prompt("work").await.expect("the prompt returns");
    agent
        .resume_prompt([supplied("call_2", "two"), supplied("call_0", "zero")])
        .await
        .expect("the prompt resumes");

    assert_eq!(*commits.lock().expect("healthy lock"), [
        vec!["call_1".to_owned()],
        vec!["call_0".to_owned(), "call_2".to_owned()],
    ]);
}

#[tokio::test]
async fn an_answer_sent_again_does_not_reach_a_later_call() {
    let ask = || {
        response(vec![ContentPart::ToolCall(ToolCall::function(
            "tool-0",
            "device",
            json!({}),
        ))])
    };
    let photo = |id: &str| ToolAnswer::outcome(id, ToolOutcome::success("photo 1".into()));
    let fixture = Fixture::new();
    let mut agent = fixture.agent([ask(), ask()]);
    let first = agent.prompt("work").await.expect("the prompt returns");
    let first = first.pending_calls()[0].id.clone();
    agent
        .resume_prompt([photo(&first)])
        .await
        .expect("the prompt returns");

    let mut later = fixture
        .builder([answer("done")])
        .messages(agent.messages().to_vec())
        .build()
        .expect("the agent builds");
    let repeated = later.resume_prompt([photo(&first)]).await;

    assert!(
        matches!(repeated, Err(AgentError::ToolCallNotPending { .. })),
        "{repeated:?}"
    );
    assert_eq!(later.pending_calls().len(), 1);
}

/// Runs out of time once, as soon as the first results are committed.
struct OutOfTime {
    control: AgentControlHandle,
    fired:   AtomicBool,
}

impl ConversationProjection for OutOfTime {
    fn tool_results_committed(&self, _: &[ToolCall], _: &[ToolResult], _: bool) {
        if !self.fired.swap(true, Ordering::SeqCst) {
            assert!(self.control.wrap_up(PromptLimit::WallClock));
        }
    }
}

#[tokio::test]
async fn a_limit_reached_as_the_prompt_returns_still_stands_on_resume() {
    let fixture = Fixture::new();
    let control = AgentControlHandle::detached();
    let mut agent = fixture
        .builder([
            asks_for(&["local", "device"]),
            answer("what I have"),
            answer("next"),
        ])
        .control_handle(control.clone())
        .conversation_projection(Arc::new(OutOfTime {
            control,
            fired: AtomicBool::new(false),
        }))
        .build()
        .expect("the agent builds");
    let mut events = agent.subscribe();
    let outcome = agent.prompt("work").await.expect("the prompt returns");
    assert_eq!(ids(outcome.pending_calls()), ["call_1"]);

    let outcome = agent
        .resume_prompt([supplied("call_1", "photo")])
        .await
        .expect("the prompt wraps up");

    assert_eq!(outcome.limit(), Some(PromptLimit::WallClock));
    assert_eq!(fixture.last_tool_choice(), Some(ToolChoice::None));
    let announced = drained(&mut events)
        .iter()
        .filter(|event| matches!(event, AgentEvent::LimitReached { .. }))
        .count();
    assert_eq!(announced, 1);
    let user_turns = agent
        .messages()
        .iter()
        .filter(|message| message.role() == Role::User)
        .count();
    assert_eq!(user_turns, 2, "the input and one request to wrap up");

    // The limit belonged to that prompt.
    let next = agent.prompt("next").await.expect("the prompt completes");
    assert_eq!(next.limit(), None);
}

/// Keeps the progress of the last round as an application stores it.
#[derive(Clone, Default)]
struct StoredProgress(Arc<Mutex<RoundProgress>>);

impl StoredProgress {
    fn get(&self) -> RoundProgress {
        self.0.lock().expect("healthy lock").clone()
    }
}

impl ConversationProjection for StoredProgress {
    fn assistant_message_committed(&self, _: &Response) {
        *self.0.lock().expect("healthy lock") = RoundProgress::default();
    }

    fn tool_call_started(&self, call: &ToolCall) {
        let mut progress = self.0.lock().expect("healthy lock");
        progress.pending.retain(|id| *id != call.id);
        progress.started.push(call.id.clone());
    }

    fn tool_call_pending(&self, call: &ToolCall) {
        let mut progress = self.0.lock().expect("healthy lock");
        progress.started.retain(|id| *id != call.id);
        progress.pending.push(call.id.clone());
    }

    fn tool_call_completed(&self, result: &ToolResult) {
        self.0
            .lock()
            .expect("healthy lock")
            .results
            .push(result.clone());
    }
}

/// Polls `prompt` until it waits on a tool that never ends, then drops it, as
/// a process that dies does.
async fn dies_during<T>(prompt: impl Future<Output = T>) {
    assert!(
        timeout(Duration::from_millis(50), prompt).await.is_err(),
        "the prompt waits for the stuck tool"
    );
}

/// The messages and the stored progress of a process that died while the third
/// of four calls ran. The first had completed, the second was pending, and the
/// fourth had not started.
async fn a_round_cut_short(fixture: &Fixture) -> (Vec<Message>, RoundProgress) {
    let stored = StoredProgress::default();
    let mut agent = fixture
        .builder([asks_for(&["ordered", "device", "stuck", "local"])])
        .tools([ordered(&fixture.local), stuck()])
        .conversation_projection(Arc::new(stored.clone()))
        .build()
        .expect("the agent builds");
    dies_during(agent.prompt("work")).await;
    (agent.messages().to_vec(), stored.get())
}

/// A tool that never ends.
fn stuck() -> Tool {
    Tool::function("stuck", "stuck", json!({}), |_context, _arguments| {
        pending()
    })
    .expect("the tool is valid")
}

/// A tool that makes its round run in order.
fn ordered(runs: &Arc<AtomicUsize>) -> Tool {
    counting("ordered", runs).with_scheduling(ToolScheduling::Sequential)
}

/// Each result as `(call id, what became of the call)`.
fn fates(messages: &[Message]) -> Vec<(String, &'static str)> {
    results(messages)
        .into_iter()
        .map(|(id, text, _)| {
            let fate = match text.as_str() {
                "local ran" | "ordered ran" => "ran",
                "photo" => "answered",
                "Cancelled" => "cancelled",
                text if text.contains("its result was lost") => "lost",
                text => panic!("unexpected result {text}"),
            };
            (id, fate)
        })
        .collect()
}

fn fate(id: &str, fate: &'static str) -> (String, &'static str) {
    (id.to_owned(), fate)
}

#[tokio::test]
async fn a_restart_recovers_the_round_and_keeps_its_pending_call_open() {
    let fixture = Fixture::new();
    let (messages, progress) = a_round_cut_short(&fixture).await;
    let stored = StoredProgress(Arc::new(Mutex::new(progress.clone())));
    let mut second = fixture
        .builder([])
        .tools([ordered(&fixture.local), stuck()])
        .messages(messages)
        .round_progress(progress)
        .conversation_projection(Arc::new(stored.clone()))
        .build()
        .expect("the agent builds");
    assert_eq!(ids(&second.pending_calls()), ["call_1"]);
    let refused = second.prompt("more").await;
    assert!(
        matches!(
            &refused,
            Err(AgentError::ToolCallsPending { tool_call_ids }) if *tool_call_ids == ["call_1"]
        ),
        "{refused:?}"
    );

    let outcome = second.continue_prompt().await.expect("the round recovers");

    assert_eq!(ids(outcome.pending_calls()), ["call_1"]);
    assert_eq!(
        (outcome.tool_call_count(), outcome.tool_round_count()),
        (1, 1)
    );
    let recovered = [
        fate("call_0", "ran"),
        fate("call_2", "lost"),
        fate("call_3", "ran"),
    ];
    assert_eq!(fates(second.messages()), recovered);
    assert_eq!(fixture.local.load(Ordering::SeqCst), 2, "none ran twice");
    assert_eq!(fixture.request_count(), 1, "the model is not asked");

    // A third process finds the round partly answered.
    let mut third = fixture
        .builder([answer("done")])
        .messages(second.messages().to_vec())
        .round_progress(stored.get())
        .build()
        .expect("the agent builds");
    let outcome = third.continue_prompt().await.expect("nothing to recover");
    assert_eq!(ids(outcome.pending_calls()), ["call_1"]);
    assert_eq!(fates(third.messages()), recovered);

    let outcome = third
        .resume_prompt([supplied("call_1", "photo")])
        .await
        .expect("the prompt resumes");

    assert_eq!(outcome.text(), "done");
    assert_eq!(fates(third.messages())[3], fate("call_1", "answered"));
    assert_eq!(fixture.device.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn an_answer_can_come_before_the_round_is_recovered() {
    let fixture = Fixture::new();
    let (messages, progress) = a_round_cut_short(&fixture).await;
    let restarted = |script: Vec<Response>| {
        fixture
            .builder(script)
            .tools([ordered(&fixture.local), stuck()])
            .messages(messages.clone())
            .round_progress(progress.clone())
            .build()
            .expect("the agent builds")
    };

    let mut agent = restarted(vec![answer("done")]);
    let early = agent.resume_prompt([supplied("call_2", "photo")]).await;
    assert!(matches!(early, Err(AgentError::ToolCallNotPending { .. })));
    let outcome = agent
        .resume_prompt([supplied("call_1", "photo")])
        .await
        .expect("the prompt resumes");
    assert_eq!(outcome.text(), "done");
    assert_eq!(fates(agent.messages()), [
        fate("call_0", "ran"),
        fate("call_2", "lost"),
        fate("call_3", "ran"),
        fate("call_1", "answered"),
    ]);

    // A cancelled one runs nothing more, and keeps what is known.
    let cancel = CancellationToken::new();
    cancel.cancel();
    let mut agent = restarted(Vec::new());
    let aborted = agent
        .resume_prompt_with_cancellation([supplied("call_1", "photo")], &cancel)
        .await;
    assert!(matches!(aborted, Err(AgentError::Aborted)), "{aborted:?}");
    assert_eq!(fates(agent.messages()), [
        fate("call_0", "ran"),
        fate("call_2", "lost"),
        fate("call_3", "cancelled"),
        fate("call_1", "answered"),
    ]);
}

/// The round that is open when a process dies was paid for by that process. The
/// next one finishes it without paying again, and a call may have been pending
/// in it all along.
#[tokio::test]
async fn a_restart_has_the_turns_and_rounds_that_were_left() {
    let limits = |max_turns, max_tool_rounds| AgentConfig {
        max_turns,
        max_tool_rounds,
        ..AgentConfig::default()
    };
    // The prompt ran two rounds, the open one included.
    for (config, limit, rounds, last_call) in [
        (
            limits(Some(2), None),
            Some(PromptLimit::ModelTurns { max: 2 }),
            2,
            "ran",
        ),
        (
            limits(None, Some(2)),
            Some(PromptLimit::ToolRounds { max: 2 }),
            2,
            "ran",
        ),
        (
            limits(None, Some(3)),
            Some(PromptLimit::ToolRounds { max: 3 }),
            3,
            "ran",
        ),
        (limits(None, Some(4)), None, 3, "ran"),
        // A new process may allow less. Then the open round is over the limit.
        (
            limits(None, Some(1)),
            Some(PromptLimit::ToolRounds { max: 1 }),
            2,
            "cancelled",
        ),
    ] {
        let fixture = Fixture::new();
        let (messages, open_round) = a_round_cut_short(&fixture).await;
        let mut used = PromptProgress::default();
        used.add_response(&asks_for(&["local"]));
        used.add_response(&asks_for(&["local", "device", "stuck", "local"]));
        let mut script = vec![answer("done")];
        if rounds == 3 {
            script.insert(0, asks_for(&["local"]));
        }
        let mut second = fixture
            .builder([])
            .tools([stuck()])
            .config(config.clone())
            .messages(messages)
            .round_progress(open_round)
            .prompt_progress(used)
            .build()
            .expect("the agent builds");
        let outcome = second.continue_prompt().await.expect("the round recovers");
        assert_eq!(outcome.progress(), used, "the round counts once");
        assert_eq!(fates(second.messages())[2], fate("call_3", last_call));

        // Then a third process gets the answer to the pending call.
        let mut third = fixture
            .builder(script)
            .config(config)
            .messages(second.messages().to_vec())
            .prompt_progress(outcome.progress())
            .build()
            .expect("the agent builds");
        let outcome = third
            .resume_prompt([supplied("call_1", "photo")])
            .await
            .expect("the prompt resumes");

        assert_eq!(outcome.limit(), limit);
        assert_eq!(outcome.text(), "done");
        assert_eq!(
            (outcome.turn_count(), outcome.tool_round_count()),
            (rounds + 1, rounds)
        );
    }
}

#[tokio::test]
async fn an_aborted_prompt_continues_with_the_rounds_it_had_left() {
    let fixture = Fixture::new();
    let mut agent = agent_that_ends_its_round(
        &fixture,
        [
            asks_for(&["ending"]),
            answer("continued"),
            asks_for(&["local"]),
            answer("next"),
        ],
        |control| assert!(control.abort()),
    );
    let aborted = agent.prompt("work").await;
    assert!(matches!(aborted, Err(AgentError::Aborted)), "{aborted:?}");

    let outcome = agent.continue_prompt().await.expect("the prompt continues");
    assert_eq!((outcome.turn_count(), outcome.tool_round_count()), (2, 1));

    let outcome = agent.prompt("again").await.expect("the prompt completes");
    assert_eq!((outcome.turn_count(), outcome.tool_round_count()), (2, 1));
}

/// A call that was pending and then allowed to run is lost like any other when
/// the process dies while it runs.
#[tokio::test]
async fn a_pending_call_that_started_again_can_be_lost() {
    let fixture = Fixture::new();
    let stored = StoredProgress::default();
    let device = Tool::function("device", "device", json!({}), |_context, _arguments| {
        pending()
    })
    .expect("the tool is valid");
    let model = ScriptedModel {
        responses: Mutex::new([asks_for(&["device"])].into()),
        requests:  Arc::clone(&fixture.requests),
    };
    let mut agent = Agent::builder(model, "test/model")
        .tools([device])
        .tool_middleware(Arc::new(Gate {
            open: Arc::clone(&fixture.open),
        }))
        .conversation_projection(Arc::new(stored.clone()))
        .build()
        .expect("the agent builds");
    agent.prompt("work").await.expect("the prompt returns");
    fixture.open.store(true, Ordering::SeqCst);
    dies_during(agent.resume_prompt([ToolAnswer::run("call_0")])).await;

    let mut successor = fixture
        .builder([answer("done")])
        .messages(agent.messages().to_vec())
        .round_progress(stored.get())
        .build()
        .expect("the agent builds");
    assert!(successor.pending_calls().is_empty());
    let outcome = successor
        .continue_prompt()
        .await
        .expect("the prompt continues");

    assert_eq!(outcome.text(), "done");
    assert_eq!(fates(successor.messages()), [fate("call_0", "lost")]);
}

#[tokio::test]
async fn an_answered_exclusive_call_still_keeps_its_peers_from_running() {
    let fixture = Fixture::new();
    let ask = counting("ask", &Arc::default()).with_scheduling(ToolScheduling::ExclusiveRound);
    let calls = ["ask", "local"]
        .map(|name| ContentPart::ToolCall(ToolCall::function(name, name, json!({}))));
    let answered = ToolResult {
        tool_call_id: "ask".to_owned(),
        name:         Some("ask".to_owned()),
        content:      vec![ContentPart::Text {
            text: "yes".to_owned(),
        }],
        is_error:     false,
    };
    let mut agent = fixture
        .builder([answer("done")])
        .tools([ask])
        .messages([
            Message::text(Role::User, "work"),
            Message::new(Role::Assistant, calls),
            Message::new(Role::Tool, [ContentPart::ToolResult(answered)]),
        ])
        .round_progress(RoundProgress::default())
        .build()
        .expect("the agent builds");

    let outcome = agent.continue_prompt().await.expect("the prompt continues");

    assert_eq!(outcome.text(), "done");
    assert_eq!(fixture.local.load(Ordering::SeqCst), 0);
    let results = results(agent.messages());
    assert!(
        matches!(&results[1], (id, _, true) if id == "local"),
        "{results:?}"
    );
}
