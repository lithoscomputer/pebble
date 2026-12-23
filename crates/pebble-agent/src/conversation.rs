//! Explicit projection of committed conversation changes.

use lithos_llm::types::{Message, Response, ToolCall, ToolResult};
use serde_json::Value;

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
