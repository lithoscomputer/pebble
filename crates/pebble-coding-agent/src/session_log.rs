//! The conversation written down as it happens: one entry for each commit.
//!
//! A [`SessionRecord`] is taken between prompts, so a process that stops in
//! the middle of one loses the prompt under way. A [`SessionLog`] receives
//! every change to the conversation when it is committed, and
//! [`SessionRecord::from_log`] folds what it kept back into a record that
//! another process can resume and continue, in the middle of a tool round
//! too.
//!
//! # Stability
//!
//! The serialized form of [`SessionLogEntry`] is public API and evolves by
//! addition: new kinds of commit and new optional members.

use std::time::SystemTime;

use async_trait::async_trait;
use lithos_llm::types::ToolResult;
use serde::{Deserialize, Serialize};

use crate::SessionId;
use crate::event::EventSinkError;
use crate::record::{SessionRecord, StoredMessage};
use crate::types::rfc3339_millis;

/// A durable, append-only log of one session tree's conversations.
///
/// Entries arrive in commit order, one call at a time, from the same writer
/// that feeds the [`EventSink`](crate::events::EventSink), and each call is
/// bound by the same timeout. When a call returns an error or times out, the
/// session tree closes, as it does for a sink.
///
/// Return once the entry is durable. Pebble waits for that at each point where
/// losing the entry would matter: before it asks the model, before a tool call
/// takes effect, and before a prompt returns.
///
/// An entry carries what a [`SessionRecord`] carries, tool output and
/// provider reasoning included, without the redaction events get. Store the
/// two with the same care.
#[async_trait]
pub trait SessionLog: Send + Sync {
    /// Appends one entry durably.
    async fn append(&self, entry: &SessionLogEntry) -> Result<(), EventSinkError>;
}

/// One committed change to one session of a tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionLogEntry {
    /// The event stream of the session's tree, as
    /// [`CodingAgentEvent::stream_id`](crate::events::CodingAgentEvent::stream_id)
    /// names it.
    pub stream_id:  String,
    /// The session whose conversation changed: the root or a subagent.
    pub session_id: SessionId,
    /// The last event committed to the stream before this entry.
    pub event_seq:  u64,
    /// When the change was committed.
    #[serde(with = "rfc3339_millis")]
    pub timestamp:  SystemTime,
    /// What changed.
    pub commit:     SessionCommit,
}

/// What one [`SessionLogEntry`] changed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum SessionCommit {
    /// A process started or resumed the session from this record.
    ///
    /// The session's earlier entries are no longer needed.
    Opened {
        /// The whole session as it stood.
        record: Box<SessionRecord>,
    },
    /// The conversation gained a turn.
    Message {
        /// The new last turn.
        message: StoredMessage,
    },
    /// Compaction replaced the conversation.
    HistoryReplaced {
        /// The whole conversation, oldest turn first.
        messages: Vec<StoredMessage>,
    },
    /// A tool call of the last assistant turn is about to run.
    ToolStarted {
        /// The call's identifier.
        tool_call_id: String,
    },
    /// A tool call of the last assistant turn completed.
    ///
    /// The results reach the conversation together, as one
    /// [`StoredMessage::ToolResults`], once every call of the round has one.
    ToolCompleted {
        /// The result the model will be given.
        result: ToolResult,
    },
}

impl SessionRecord {
    /// Folds the log of `session_id` into the record of the session as of its
    /// last entry, ready for [`CodingAgent::resume`].
    ///
    /// `entries` must be in the order they were appended. Entries of other
    /// sessions are skipped, so the log of a whole tree, or of many, can be
    /// passed as it is. Returns `None` when the log never opened the session.
    ///
    /// When the process stopped in the middle of a tool round, the record says
    /// how far the round got in [`round_progress`](Self::round_progress), and
    /// [`CodingAgent::continue_prompt`] carries on from there. Be sure that
    /// the process that wrote the log has stopped first: nothing here keeps
    /// two from running the same session.
    ///
    /// An application that also keeps an event log passes the head of that log
    /// to [`resume_after`](Self::resume_after), since events can follow the
    /// last entry.
    ///
    /// [`CodingAgent::resume`]: crate::CodingAgent::resume
    /// [`CodingAgent::continue_prompt`]: crate::CodingAgent::continue_prompt
    #[must_use]
    pub fn from_log(
        session_id: &SessionId,
        entries: impl IntoIterator<Item = SessionLogEntry>,
    ) -> Option<Self> {
        let mut folded: Option<Self> = None;
        for entry in entries {
            if entry.session_id != *session_id {
                continue;
            }
            if let SessionCommit::Opened { record } = entry.commit {
                folded = Some(*record);
            } else if let Some(record) = &mut folded {
                record.apply(entry.commit);
                record.updated_at = entry.timestamp;
            }
            if let Some(record) = &mut folded {
                record.resume_after(entry.event_seq);
            }
        }
        folded
    }

    fn apply(&mut self, commit: SessionCommit) {
        match commit {
            SessionCommit::Opened { record } => *self = *record,
            SessionCommit::Message { message } => {
                match &message {
                    StoredMessage::Assistant { tool_calls, .. } => {
                        self.round_progress = (!tool_calls.is_empty()).then(Default::default);
                    }
                    StoredMessage::ToolResults { .. } => self.round_progress = None,
                    _ => {}
                }
                self.messages.push(message);
            }
            SessionCommit::HistoryReplaced { messages } => self.messages = messages,
            SessionCommit::ToolStarted { tool_call_id } => {
                if let Some(progress) = &mut self.round_progress {
                    progress.started.push(tool_call_id);
                }
            }
            SessionCommit::ToolCompleted { result } => {
                if let Some(progress) = &mut self.round_progress {
                    progress.results.push(result);
                }
            }
        }
    }
}
