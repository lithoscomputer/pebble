//! Errors returned by the agent boundary.

use std::result::Result as StdResult;

use lithos_llm::types::{Error as LlmError, RequestBuildError};
use thiserror::Error;

use crate::limit::PromptLimit;
use crate::tool::{ToolId, ToolSystemError};
use crate::turn::LifecycleError;

/// A result returned while an agent processes a prompt.
pub type Result<T> = StdResult<T, AgentError>;

/// Why an agent could not be built.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum AgentBuildError {
    /// The model selector was blank.
    #[error("the model selector must not be blank")]
    EmptyModel,
    /// The model output budget cannot be zero.
    #[error("max_output_tokens must be greater than zero")]
    ZeroOutputTokens,
    /// The event buffer cannot hold an event.
    #[error("the event capacity must be greater than zero")]
    ZeroEventCapacity,
    /// Static tools and a dynamic terminal service were both configured.
    #[error("static tools cannot be combined with a custom tool service")]
    ConflictingToolSources,
    /// Two tools use the same model-visible name.
    #[error("tool `{name}` was registered more than once")]
    DuplicateTool {
        /// The duplicated name.
        name: String,
    },
    /// Two tools use the same stable identity.
    #[error("tool identity `{id}` was registered more than once")]
    DuplicateToolId {
        /// The duplicated identity.
        id: ToolId,
    },
}

/// Why an agent operation failed.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum AgentError {
    /// The agent has been shut down.
    #[error("the agent is closed")]
    Closed,
    /// The input carried no content.
    #[error("the user message must contain at least one content part")]
    EmptyInput,
    /// The conversation has no unfinished prompt to continue: it is empty, or
    /// its last message is the model's own and names no open tool round.
    #[error("the conversation ends with the model's answer, so there is no prompt to continue")]
    NothingToContinue,
    /// The last tool round has calls with no result, so the model cannot be
    /// asked. [`Agent::resume_prompt`](crate::Agent::resume_prompt) takes
    /// their answers.
    #[error("tool calls are still pending: {}", .tool_call_ids.join(", "))]
    ToolCallsPending {
        /// The provider's identifiers of the pending calls.
        tool_call_ids: Vec<String>,
    },
    /// An answer named a call that is not pending. The call is unknown, it
    /// already has its result, or the same answer was given twice.
    #[error("tool call `{tool_call_id}` is not pending")]
    ToolCallNotPending {
        /// The identifier the answer named.
        tool_call_id: String,
    },
    /// Two tools resolved to the same model-visible name for one turn.
    #[error("tool `{name}` was resolved more than once for one turn")]
    DuplicateTool {
        /// The duplicated name.
        name: String,
    },
    /// Two tools resolved to the same stable identity for one turn.
    #[error("tool identity `{id}` was resolved more than once for one turn")]
    DuplicateToolId {
        /// The duplicated identity.
        id: ToolId,
    },
    /// The current prompt was aborted.
    #[error("the agent prompt was aborted")]
    Aborted,
    /// The prompt reached a limit, and the model gave no wrap-up answer: it
    /// asked for tools, or its response had no text.
    ///
    /// Any calls of that turn were answered as `Cancelled` without running,
    /// and the conversation is left paired.
    #[error("the prompt reached its {limit}, and the model gave no answer")]
    NoWrapUpAnswer {
        /// The limit the prompt reached.
        limit: PromptLimit,
    },
    /// The request could not be built from the current conversation.
    #[error("building the model request")]
    Request {
        /// The request validation failure.
        #[source]
        source: RequestBuildError,
    },
    /// The model call failed.
    #[error("calling the model")]
    Model {
        /// The model-layer failure.
        #[source]
        source: LlmError,
    },
    /// Tool discovery or middleware failed.
    #[error("running the tool system")]
    ToolSystem {
        /// The tool-system failure.
        #[source]
        source: ToolSystemError,
    },
    /// A configured lifecycle stage failed.
    #[error("running an agent lifecycle stage")]
    Lifecycle {
        /// The lifecycle failure.
        #[source]
        source: LifecycleError,
    },
}
