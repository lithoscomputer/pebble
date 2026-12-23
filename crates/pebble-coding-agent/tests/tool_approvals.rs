//! Tool approvals on the event stream.
//!
//! A permission layer that asks the application to approve a call records the
//! request before it asks and the outcome before the call can run, so the
//! stream alone says what was asked, what was decided, and what was still
//! open when it stopped.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use lithos_llm::types::ToolCall;
use pebble_agent::{ToolCallRequest, ToolSystemError};
use pebble_coding_agent::events::{
    CodingAgentEvent, CodingEvent, EventSink, EventSinkError, ToolApprovalOutcome, ToolCategory,
};
use pebble_coding_agent::extensions::Redactor;
use pebble_coding_agent::test_support::{
    FixedPermission, MockEnvironment, ScriptedCall, ScriptedProvider, client_from, text_response,
    tool_call_response,
};
use pebble_coding_agent::tools::{
    ApprovalDecision, CodingToolSet, PermissionMiddleware, RegisteredTool, ToolApprovalService,
    ToolPermission, ToolRunner,
};
use pebble_coding_agent::{CodingAgent, Error, SessionId, SessionScope};
use serde_json::json;
use tokio::sync::Notify;
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;

/// What the sink, the approval service, and the tool did, in one order.
#[derive(Clone, Default)]
struct Journal(Arc<Mutex<Vec<String>>>);

impl Journal {
    fn push(&self, entry: impl Into<String>) {
        self.0.lock().expect("journal lock").push(entry.into());
    }

    fn entries(&self) -> Vec<String> {
        self.0.lock().expect("journal lock").clone()
    }
}

/// How one event reads in the journal, for the events these tests are about.
fn describe(event: &CodingEvent) -> Option<String> {
    match event {
        CodingEvent::ToolCallStarted { .. } => Some("started".to_owned()),
        CodingEvent::ToolApprovalRequested { .. } => Some("requested".to_owned()),
        CodingEvent::ToolApprovalResolved { outcome, .. } => Some(outcome.as_str().to_owned()),
        CodingEvent::ToolCallCompleted { .. } => Some("completed".to_owned()),
        _ => None,
    }
}

/// A sink slow enough that work which does not wait for it overtakes it.
struct SlowSink {
    journal: Journal,
    refuses: Option<&'static str>,
}

#[async_trait]
impl EventSink for SlowSink {
    async fn record(&self, event: &CodingAgentEvent) -> Result<(), EventSinkError> {
        let Some(entry) = describe(&event.event) else {
            return Ok(());
        };
        sleep(Duration::from_millis(20)).await;
        if self.refuses == Some(entry.as_str()) {
            return Err(EventSinkError::new("disk is full"));
        }
        self.journal.push(entry);
        Ok(())
    }
}

/// What the approval service does with the call it is given.
enum Answer {
    Give(ApprovalDecision),
    Fail,
    /// Waits for the call to be cancelled, then allows it.
    AllowOnceCancelled(Arc<Notify>),
    /// Waits for the call to be cancelled, then fails.
    FailOnceCancelled(Arc<Notify>),
}

struct Service {
    journal: Journal,
    answer:  Answer,
}

#[async_trait]
impl ToolApprovalService for Service {
    async fn approve(
        &self,
        request: &ToolCallRequest,
    ) -> Result<ApprovalDecision, ToolSystemError> {
        self.journal.push("asked");
        match &self.answer {
            Answer::Give(decision) => Ok(decision.clone()),
            Answer::Fail => Err(ToolSystemError::new("the approval channel closed")),
            Answer::AllowOnceCancelled(asked) => {
                asked.notify_one();
                request.cancellation().cancelled().await;
                Ok(ApprovalDecision::Allow)
            }
            Answer::FailOnceCancelled(asked) => {
                asked.notify_one();
                request.cancellation().cancelled().await;
                Err(ToolSystemError::new("the approval channel closed"))
            }
        }
    }
}

struct MaskSecret;

impl Redactor for MaskSecret {
    fn redact<'a>(&self, text: &'a str) -> Cow<'a, str> {
        Cow::Owned(text.replace("hunter2", "***"))
    }
}

/// Runs one prompt whose model calls one tool, and returns how it ended.
async fn run(
    journal: &Journal,
    permission: ToolPermission,
    answer: Answer,
    refuses: Option<&'static str>,
    cancel: &CancellationToken,
) -> Result<(), Error> {
    let (client, _provider) = client_from(ScriptedProvider::new(vec![
        ScriptedCall::response(tool_call_response("work", "call_1", json!({}))),
        ScriptedCall::response(text_response("done")),
    ]));
    let ran = journal.clone();
    let tool = RegisteredTool::function(
        "work",
        "Does the work",
        json!({"type": "object"}),
        move |_context, _arguments| {
            let ran = ran.clone();
            async move {
                ran.push("ran");
                Ok("worked".to_owned())
            }
        },
    );
    let mut agent = CodingAgent::builder(client, Arc::new(MockEnvironment::linux()))
        .model("test/model")
        .tools([tool])
        .event_sink(Arc::new(SlowSink {
            journal: journal.clone(),
            refuses,
        }))
        .tool_middleware(Arc::new(
            PermissionMiddleware::new(Arc::new(FixedPermission(permission))).with_approval(
                Arc::new(Service {
                    journal: journal.clone(),
                    answer,
                }),
            ),
        ))
        .build()
        .await
        .expect("the coding agent builds");
    agent
        .prompt_with_cancellation("work", cancel)
        .await
        .result
        .map(|_| ())
}

#[tokio::test]
async fn an_approval_is_recorded_before_it_is_asked_and_before_the_call_runs() {
    let journal = Journal::default();

    run(
        &journal,
        ToolPermission::RequireApproval,
        Answer::Give(ApprovalDecision::Allow),
        None,
        &CancellationToken::new(),
    )
    .await
    .expect("the prompt succeeds");

    assert_eq!(journal.entries(), [
        "started",
        "requested",
        "asked",
        "allowed",
        "ran",
        "completed"
    ]);
}

#[tokio::test]
async fn a_policy_that_decides_alone_records_no_approval() {
    for permission in [ToolPermission::Allow, ToolPermission::Deny {
        reason: "never".to_owned(),
    }] {
        let journal = Journal::default();
        run(
            &journal,
            permission.clone(),
            Answer::Give(ApprovalDecision::Allow),
            None,
            &CancellationToken::new(),
        )
        .await
        .expect("the prompt succeeds");
        // An ungated call does not wait for its own start to be recorded, so
        // where "ran" falls is not fixed.
        let mut entries = journal.entries();
        entries.retain(|entry| entry != "ran");
        assert_eq!(entries, ["started", "completed"], "{permission:?}");
    }
}

#[tokio::test]
async fn nobody_is_asked_and_nothing_runs_when_the_stream_refuses_the_approval() {
    for (refuses, expected) in [
        ("requested", vec!["started"]),
        ("allowed", vec!["started", "requested", "asked"]),
    ] {
        let journal = Journal::default();
        let error = run(
            &journal,
            ToolPermission::RequireApproval,
            Answer::Give(ApprovalDecision::Allow),
            Some(refuses),
            &CancellationToken::new(),
        )
        .await
        .expect_err("the prompt cannot outlive its stream");
        assert!(matches!(error, Error::EventSink(_)), "{error:?}");
        assert_eq!(journal.entries(), expected, "refused {refuses}");
    }
}

#[tokio::test]
async fn an_answer_that_arrives_after_a_cancel_is_not_a_decision() {
    for late_answer in [Answer::AllowOnceCancelled, Answer::FailOnceCancelled] {
        let journal = Journal::default();
        let asked = Arc::new(Notify::new());
        let cancel = CancellationToken::new();

        let (result, ()) = tokio::join!(
            run(
                &journal,
                ToolPermission::RequireApproval,
                late_answer(Arc::clone(&asked)),
                None,
                &cancel,
            ),
            async {
                asked.notified().await;
                cancel.cancel();
            }
        );

        assert!(matches!(result, Err(Error::Interrupted(_))), "{result:?}");
        assert_eq!(journal.entries(), [
            "started",
            "requested",
            "asked",
            "cancelled",
            "completed"
        ]);
    }
}

#[tokio::test]
async fn a_failed_approval_service_is_recorded_and_ends_the_prompt() {
    let journal = Journal::default();

    let error = run(
        &journal,
        ToolPermission::RequireApproval,
        Answer::Fail,
        None,
        &CancellationToken::new(),
    )
    .await
    .expect_err("a failed service ends the prompt");

    assert!(matches!(error, Error::Agent(_)), "{error:?}");
    assert_eq!(journal.entries(), [
        "started",
        "requested",
        "asked",
        "failed",
        "completed"
    ]);
}

/// The runner here acts for a subagent, so the envelope has to name it.
#[tokio::test]
async fn an_approval_names_its_session_and_call_and_hides_secrets() {
    let root = SessionScope::root(SessionId::new("root"));
    let child = root.child(SessionId::new("child"));
    let events = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&events);
    let runner = ToolRunner::new(CodingToolSet::core(), Arc::new(MockEnvironment::linux()))
        .session(child)
        .redactor(Arc::new(MaskSecret))
        .on_event(move |event| recorded.lock().expect("event lock").push(event))
        .tool_middleware(Arc::new(
            PermissionMiddleware::new(Arc::new(FixedPermission(ToolPermission::RequireApproval)))
                .with_approval(Arc::new(Service {
                    journal: Journal::default(),
                    answer:  Answer::Give(ApprovalDecision::Deny {
                        reason: "hunter2 is a password".to_owned(),
                    }),
                })),
        ));

    runner
        .run(
            &ToolCall::function(
                "call_1",
                "write_file",
                json!({"file_path": "/work/a", "content": "a"}),
            ),
            CancellationToken::new(),
        )
        .await
        .expect("the runner completes");

    let approvals: Vec<CodingAgentEvent> = events
        .lock()
        .expect("event lock")
        .iter()
        .filter(|event| {
            matches!(
                event.event,
                CodingEvent::ToolApprovalRequested { .. }
                    | CodingEvent::ToolApprovalResolved { .. }
            )
        })
        .cloned()
        .collect();
    for event in &approvals {
        assert_eq!(event.stream_id(), "root");
        assert_eq!(event.session_id, "child");
        assert_eq!(event.parent_session_id.as_deref(), Some("root"));
        assert_eq!(event.tool_call_id.as_deref(), Some("call_1"));
    }
    let approvals: Vec<CodingEvent> = approvals.into_iter().map(|event| event.event).collect();
    assert_eq!(approvals, [
        CodingEvent::ToolApprovalRequested {
            tool_name:    "write_file".to_owned(),
            tool_call_id: "call_1".to_owned(),
            category:     ToolCategory::Write,
        },
        CodingEvent::ToolApprovalResolved {
            tool_name:    "write_file".to_owned(),
            tool_call_id: "call_1".to_owned(),
            outcome:      ToolApprovalOutcome::Denied {
                reason: "*** is a password".to_owned(),
            },
        },
    ]);
}
