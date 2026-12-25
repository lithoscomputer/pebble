//! The limits one prompt runs under.

use std::fmt;

use serde::{Deserialize, Serialize};

/// A limit a prompt reached before the model had answered.
///
/// Reaching one does not end the prompt by itself. The model is asked once
/// more, with every tool call ruled out, and that wrap-up answer is what the
/// prompt ends with.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptLimit {
    /// The prompt took every model turn it was allowed.
    ModelTurns {
        /// The configured limit.
        max: usize,
    },
    /// The prompt ran every tool round it was allowed.
    ToolRounds {
        /// The configured limit.
        max: usize,
    },
    /// The prompt ran out of time.
    WallClock,
    /// The model's answers kept stopping at its output limit.
    OutputTokens,
    /// The prompt has spent what it may spend. Pebble counts no money: the
    /// application decides when, and reports it with
    /// [`AgentControlHandle::wrap_up`](crate::AgentControlHandle::wrap_up).
    Budget,
}

impl PromptLimit {
    /// The user turn that asks the model for its wrap-up answer.
    ///
    /// Model-visible API: the model reads it, and it stays in the conversation.
    /// An application that stores the conversation itself can store the same
    /// words.
    #[must_use]
    pub fn wrap_up_message(self) -> String {
        let length = match self {
            Self::OutputTokens => " Keep it short enough to fit in one answer.",
            Self::ModelTurns { .. } | Self::ToolRounds { .. } | Self::WallClock | Self::Budget => {
                ""
            }
        };
        format!(
            "You have reached the {self} for this prompt, so you cannot call any more tools. \
             Answer now with what you already have: say what you finished, what you found, and \
             what is still undone.{length}"
        )
    }
}

impl fmt::Display for PromptLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModelTurns { max } => write!(formatter, "limit of {max} model turns"),
            Self::ToolRounds { max } => write!(formatter, "limit of {max} tool rounds"),
            Self::WallClock => formatter.write_str("time limit"),
            Self::OutputTokens => formatter.write_str("output limit"),
            Self::Budget => formatter.write_str("spending limit"),
        }
    }
}
