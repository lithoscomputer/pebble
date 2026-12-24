//! Explicit projection of committed conversation changes.

use lithos_llm::types::{Message, Response, ToolCall, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// How far the calls of a conversation's last tool round got.
///
/// An embedding layer that stores a conversation as it is committed keeps this
/// beside it, so a tool round that a process left open can be finished by
/// another through [`AgentBuilder::round_progress`]. Calls are named by their
/// [`ToolCall::id`]. A call in no list never started, and calls that already
/// have their result in the conversation are ignored.
///
/// [`AgentBuilder::round_progress`]: crate::AgentBuilder::round_progress
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RoundProgress {
    /// The calls that started, whether or not they have a result.
    #[serde(default)]
    pub started:           Vec<String>,
    /// The calls that were left [pending](crate::ToolOutcome::Pending).
    ///
    /// A call moves here from [`started`](Self::started) when it is left
    /// pending, and back when it starts again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending:           Vec<String>,
    /// The calls that wait for approval, so their tools have not run.
    ///
    /// Continuing the round runs such a call from the beginning, which asks
    /// for the approval again. A call moves here from
    /// [`started`](Self::started) when its approval is requested, and back
    /// when it is approved.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub awaiting_approval: Vec<String>,
    /// The results of the calls that completed.
    #[serde(default)]
    pub results:           Vec<ToolResult>,
}

impl RoundProgress {
    /// Records that the call named `call_id` is about to run.
    pub fn start(&mut self, call_id: &str) {
        self.withdraw(call_id);
        self.started.push(call_id.to_owned());
    }

    /// Records that the call named `call_id` waits for approval.
    pub fn await_approval(&mut self, call_id: &str) {
        self.withdraw(call_id);
        self.awaiting_approval.push(call_id.to_owned());
    }

    fn withdraw(&mut self, call_id: &str) {
        for calls in [
            &mut self.started,
            &mut self.pending,
            &mut self.awaiting_approval,
        ] {
            calls.retain(|call| call != call_id);
        }
    }

    /// The result of the call named `call_id`, if it completed.
    pub(crate) fn result(&self, call_id: &str) -> Option<&ToolResult> {
        self.results
            .iter()
            .find(|result| result.tool_call_id == call_id)
    }

    /// Whether the call named `call_id` started.
    pub(crate) fn has_started(&self, call_id: &str) -> bool {
        self.started.iter().any(|started| started == call_id)
    }

    /// Whether the call named `call_id` was left pending and has no result.
    pub(crate) fn is_pending(&self, call_id: &str) -> bool {
        self.result(call_id).is_none() && self.pending.iter().any(|pending| pending == call_id)
    }

    /// Whether the call named `call_id` waits for approval and has no result.
    pub(crate) fn is_awaiting_approval(&self, call_id: &str) -> bool {
        self.result(call_id).is_none() && self.awaiting_approval.iter().any(|call| call == call_id)
    }

    /// Whether the tool of the call named `call_id` has not run, and the call
    /// has no result.
    pub(crate) fn is_unstarted(&self, call_id: &str) -> bool {
        self.result(call_id).is_none() && !self.has_started(call_id) && !self.is_pending(call_id)
    }
}

/// Projects canonical conversation commits into an embedding layer.
///
/// These callbacks run synchronously immediately after the generic agent
/// commits the same change. They are separate from lifecycle events so event
/// subscribers cannot become an accidental source of conversation state.
pub trait ConversationProjection: Send + Sync {
    /// A prompt, follow-up, or lifecycle-produced user message was committed,
    /// with the application attribution it carried, if any.
    fn user_message_committed(&self, _message: &Message, _attribution: Option<&Value>) {}

    /// A queued steering message was committed.
    fn steering_message_committed(&self, _message: &Message, _attribution: Option<&Value>) {}

    /// A complete assistant response was committed.
    fn assistant_message_committed(&self, _response: &Response) {}

    /// A tool call of the last assistant response is about to run.
    fn tool_call_started(&self, _call: &ToolCall) {}

    /// A tool call was left [pending](crate::ToolOutcome::Pending). It may
    /// start again if it is answered with
    /// [`ToolAnswer::run`](crate::ToolAnswer::run).
    fn tool_call_pending(&self, _call: &ToolCall) {}

    /// A tool call has its result, and its
    /// [`ToolCompleted`](crate::AgentEvent::ToolCompleted) was published. The
    /// result is committed later, with those of the calls beside it.
    fn tool_call_completed(&self, _result: &ToolResult) {}

    /// Results of one tool round were committed, in the order of `calls`.
    ///
    /// `calls` and `results` have the same length. A round with
    /// [pending](crate::ToolOutcome::Pending) calls is committed in parts:
    /// each part holds the calls answered by then, and a part with none is not
    /// reported.
    fn tool_results_committed(
        &self,
        _calls: &[ToolCall],
        _results: &[ToolResult],
        _cancelled: bool,
    ) {
    }

    /// A lifecycle stage replaced the canonical conversation.
    fn conversation_replaced(&self, _messages: &[Message]) {}
}
