//! The agent facade and turn loop.

use std::collections::{HashMap, HashSet};
use std::result::Result as StdResult;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use lithos_llm::middleware::{CallContext, RetryPolicy};
use lithos_llm::types::{
    ContentPart, Error as LlmError, Message, ReasoningEffort, Request, Response, Role, Speed,
    ToolCall, ToolChoice, ToolResult,
};
use serde_json::Value;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::SessionScope;
use crate::control::{AgentControlHandle, CompletionReadiness, Control};
use crate::conversation::{ConversationProjection, PromptProgress, RoundProgress};
use crate::error::{AgentBuildError, AgentError, Result};
use crate::event::{AgentEvent, EventHub, EventProjection, FirstOutputKind};
use crate::integration::{StreamObserver, StreamOutcome, stream_response};
use crate::limit::PromptLimit;
use crate::model::ModelService;
#[cfg(test)]
use crate::tool::ToolCallRequest;
use crate::tool::{
    CANCELLED, StaticToolService, Tool, ToolAnswer, ToolAnswerKind, ToolCatalog, ToolErrorKind,
    ToolMiddleware, ToolOutcome, ToolScheduling, ToolService, ToolSystem,
};
use crate::turn::{
    AfterAnswerAction, AgentLifecycle, ConversationUpdate, LifecycleError, TurnContext,
};
use crate::validation::validate_context;

/// The default number of lifecycle events held for each subscriber.
const DEFAULT_EVENT_CAPACITY: usize = 256;

/// How many attempts the default [`AgentConfig::turn_replay`] allows: one
/// opening attempt plus the three replays of the default
/// [`AgentConfig::max_turn_replays`].
const DEFAULT_REPLAY_ATTEMPTS: u32 = 4;

/// The wait before the first replay under the default
/// [`AgentConfig::turn_replay`]. Each later wait doubles the one before.
const DEFAULT_REPLAY_INITIAL_DELAY: Duration = Duration::from_secs(1);

/// The longest computed wait between replays under the default
/// [`AgentConfig::turn_replay`].
const DEFAULT_REPLAY_MAX_DELAY: Duration = Duration::from_secs(60);

/// What the model is told about a call that started and whose result was lost
/// with the process that ran it.
///
/// Model-visible API: the wording is frozen.
const RESULT_LOST: &str = "The agent restarted while this call was running, so its result was \
                           lost. The call may or may not have taken effect.";

/// The result of a call that shares its round with an exclusive one.
const EXCLUSIVE_PEER: &str =
    "this tool did not run because an exclusive tool must run alone in its round";

/// The result of a call that may not run ahead of a pending one.
const AFTER_PENDING: &str = "this tool did not run because an earlier call of its round had no result yet and the two must \
     run in order; call it again if it is still needed";

/// A user message accepted by [`Agent::prompt`], steering, or follow-up.
///
/// A message may carry an attribution: an opaque value the layer that queued
/// it reads back when the message is committed, which this crate never
/// interprets and never sends to the model. A coding layer uses it to say who
/// wrote a steering message.
#[derive(Clone, Debug, PartialEq)]
pub struct UserMessage {
    content:     Vec<ContentPart>,
    attribution: Option<Value>,
}

impl UserMessage {
    /// Creates a message from provider-neutral content parts.
    #[must_use]
    pub fn new(content: impl IntoIterator<Item = ContentPart>) -> Self {
        Self {
            content:     content.into_iter().collect(),
            attribution: None,
        }
    }

    /// Creates a text message.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::new([ContentPart::Text { text: text.into() }])
    }

    /// Attaches an opaque attribution, reported back on the message's
    /// [`SteeringMessage`](AgentEvent::SteeringMessage) event.
    #[must_use]
    pub fn with_attribution(mut self, attribution: Value) -> Self {
        self.attribution = Some(attribution);
        self
    }

    /// The message content.
    #[must_use]
    pub fn content(&self) -> &[ContentPart] {
        &self.content
    }

    /// The attribution attached to the message, if any.
    #[must_use]
    pub const fn attribution(&self) -> Option<&Value> {
        self.attribution.as_ref()
    }

    /// The readable text in the message.
    #[must_use]
    pub fn text_content(&self) -> String {
        self.content
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn into_message(self) -> Message {
        Message::new(Role::User, self.content)
    }
}

impl From<String> for UserMessage {
    fn from(text: String) -> Self {
        Self::text(text)
    }
}

impl From<&str> for UserMessage {
    fn from(text: &str) -> Self {
        Self::text(text)
    }
}

/// Where one run of the loop starts.
enum PromptStart {
    /// New input to commit first.
    Message(UserMessage),
    /// The conversation as it stands.
    Continue,
    /// A conversation that already asks for the wrap-up answer at this limit.
    WrapUp(PromptLimit),
    /// The pending calls of the last tool round, with their answers.
    Resume(Vec<ToolAnswer>),
}

/// Closes an abandoned prompt instead of exposing incomplete history as
/// reusable.
struct PromptRun {
    control:  Arc<Control>,
    events:   EventHub,
    finished: bool,
}

impl Drop for PromptRun {
    fn drop(&mut self) {
        if !self.finished {
            self.control.close();
            self.control.finish_prompt();
            self.events.emit(AgentEvent::PromptAborted);
            self.events.emit(AgentEvent::AgentClosed);
        }
    }
}

/// Turn-loop policy for an [`Agent`].
#[derive(Clone, Debug)]
pub struct AgentConfig {
    /// The most tokens one model turn may produce.
    pub max_output_tokens: Option<u32>,
    /// The requested reasoning effort.
    pub reasoning_effort:  Option<ReasoningEffort>,
    /// The requested latency or cost tier.
    pub speed:             Option<Speed>,
    /// Replay policy for a response stream that fails after it opens.
    ///
    /// The default waits one second before the first replay, doubles the wait
    /// for each replay after that, and caps a wait at sixty seconds. Each wait
    /// is jittered: it lands between half of the computed wait and the whole
    /// of it, so the three replays together take between about 3.5 and 7
    /// seconds. That outlasts a provider blip of a few seconds, which the 100
    /// millisecond schedule of [`RetryPolicy::exponential`] does not. A
    /// `Retry-After` from the provider replaces the computed wait; one longer
    /// than sixty seconds ends the replays instead.
    pub turn_replay:       RetryPolicy,
    /// Hard limit on replays after the first response stream opens.
    pub max_turn_replays:  u32,
    /// The most tool rounds one prompt may run. `None` sets no limit.
    ///
    /// A tool round is one model turn that asks for tools, followed by the
    /// execution of those calls; it is not a count of individual calls. The
    /// budget covers one call to [`Agent::prompt`], queued follow-up input
    /// included, and starts over with the next one. [`Agent::resume_prompt`]
    /// and [`Agent::continue_prompt`] go on with what the prompt has left. A
    /// new agent does not know what an earlier one used, so tell it with
    /// [`AgentBuilder::prompt_progress`].
    ///
    /// Once the limit is reached the prompt wraps up:
    /// [`AgentEvent::LimitReached`] is emitted, a user turn tells the model
    /// why, and the model is asked one last time under [`ToolChoice::None`].
    /// Its answer completes the prompt, and [`PromptOutcome::limit`] names the
    /// limit. Steering and follow-ups that arrive too late for that request
    /// stay queued for the next prompt. A model that answers without text, or
    /// asks for tools anyway, ends the prompt with
    /// [`AgentError::NoWrapUpAnswer`]; those calls are answered as
    /// `Cancelled` without running, so history stays paired. With
    /// `Some(0)`, the wrap-up is the prompt's only request.
    pub max_tool_rounds:   Option<usize>,
    /// The most model turns one prompt may take. `None` sets no limit.
    ///
    /// A model turn is one model response, whether or not it asks for tools.
    /// A prompt that would need another one wraps up as it does under
    /// [`max_tool_rounds`](Self::max_tool_rounds), and carries on across a
    /// resume the same way. The wrap-up request comes on top of this limit.
    pub max_turns:         Option<usize>,
    /// Events held for each live subscriber.
    pub event_capacity:    usize,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_output_tokens: None,
            reasoning_effort:  None,
            speed:             None,
            turn_replay:       RetryPolicy::exponential()
                .initial_delay(DEFAULT_REPLAY_INITIAL_DELAY)
                .max_delay(DEFAULT_REPLAY_MAX_DELAY)
                .jitter(true)
                .max_attempts(DEFAULT_REPLAY_ATTEMPTS),
            max_turn_replays:  3,
            max_tool_rounds:   None,
            max_turns:         None,
            event_capacity:    DEFAULT_EVENT_CAPACITY,
        }
    }
}

/// Collects the required model service and optional agent behavior.
#[must_use = "a builder does nothing until `build` is called"]
pub struct AgentBuilder {
    session:          SessionScope,
    model_service:    Arc<dyn ModelService>,
    model:            String,
    system_prompt:    String,
    messages:         Vec<Message>,
    round_progress:   Option<RoundProgress>,
    prompt_progress:  PromptProgress,
    tools:            Vec<Tool>,
    tool_service:     Option<Arc<dyn ToolService>>,
    tool_middleware:  Vec<Arc<dyn ToolMiddleware>>,
    lifecycle:        Option<Arc<dyn AgentLifecycle>>,
    conversation:     Option<Arc<dyn ConversationProjection>>,
    event_projection: Option<Arc<dyn EventProjection>>,
    config:           AgentConfig,
    control:          Option<AgentControlHandle>,
}

impl AgentBuilder {
    fn new(service: impl ModelService + 'static, model: impl Into<String>) -> Self {
        Self {
            session:          SessionScope::default(),
            model_service:    Arc::new(service),
            model:            model.into(),
            system_prompt:    String::new(),
            messages:         Vec::new(),
            round_progress:   None,
            prompt_progress:  PromptProgress::default(),
            tools:            Vec::new(),
            tool_service:     None,
            tool_middleware:  Vec::new(),
            lifecycle:        None,
            conversation:     None,
            event_projection: None,
            config:           AgentConfig::default(),
            control:          None,
        }
    }

    /// Sets the identity shared by this agent's lifecycle and tool calls.
    pub fn session(mut self, session: SessionScope) -> Self {
        self.session = session;
        self
    }

    /// Binds the agent to a control handle created before it, with
    /// [`AgentControlHandle::detached`].
    ///
    /// Steering already queued on the handle is applied by the agent's first
    /// prompt. Without this, the agent creates its own control.
    pub fn control_handle(mut self, handle: AgentControlHandle) -> Self {
        self.control = Some(handle);
        self
    }

    /// Sets the system prompt sent before conversation history.
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = prompt.into();
        self
    }

    /// Starts with existing provider-neutral conversation history.
    pub fn messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.messages.extend(messages);
        self
    }

    /// Says how far the calls of the last tool round got, when not all of them
    /// have a result in the history given to [`messages`](Self::messages).
    ///
    /// The first prompt finishes that round before anything else.
    /// [`Agent::continue_prompt`] runs the calls that never started;
    /// [`Agent::prompt`], which brings new input instead, answers them as
    /// `Cancelled`. Either way a call that completed keeps its result, and a
    /// call that started without completing is not run again: the model is
    /// told that its result was lost. An application that knows better edits
    /// the progress first, by adding the call's result or by dropping it from
    /// [`started`](RoundProgress::started) so that it runs.
    ///
    /// A call named in [`pending`](RoundProgress::pending) stays pending. Then
    /// `continue_prompt` finishes the rest of the round and returns with the
    /// pending calls, without asking the model, [`Agent::resume_prompt`] does
    /// the same before it takes the answers, and `prompt` is refused.
    /// Without this progress, every call that has no result counts as pending.
    ///
    /// Ignored when the history does not end with an unfinished tool round.
    pub fn round_progress(mut self, progress: RoundProgress) -> Self {
        self.round_progress = Some(progress);
        self
    }

    /// Says what the unfinished prompt in the history given to
    /// [`messages`](Self::messages) has already used of its limits.
    ///
    /// [`Agent::continue_prompt`] and [`Agent::resume_prompt`] count on from
    /// here, so the prompt has the model turns and tool rounds it had left. A
    /// round the history leaves open is one of those counted, and finishing it
    /// does not count it again. [`Agent::prompt`] starts a new prompt, which
    /// has used nothing.
    ///
    /// Without this, only an open round whose calls this agent runs counts.
    pub fn prompt_progress(mut self, progress: PromptProgress) -> Self {
        self.prompt_progress = progress;
        self
    }

    /// Adds model-visible tools.
    pub fn tools(mut self, tools: impl IntoIterator<Item = Tool>) -> Self {
        self.tools.extend(tools);
        self
    }

    /// Sets the terminal service for dynamic tool discovery and invocation.
    ///
    /// A custom service cannot be combined with tools added through
    /// [`tools`](Self::tools).
    pub fn tool_service(mut self, service: Arc<dyn ToolService>) -> Self {
        self.tool_service = Some(service);
        self
    }

    /// Adds one tool middleware inside every middleware already installed.
    ///
    /// The first installed middleware is outermost.
    pub fn tool_middleware(mut self, middleware: Arc<dyn ToolMiddleware>) -> Self {
        self.tool_middleware.push(middleware);
        self
    }

    /// Sets the lifecycle stages around model turns and natural answers.
    pub fn lifecycle(mut self, lifecycle: Arc<dyn AgentLifecycle>) -> Self {
        self.lifecycle = Some(lifecycle);
        self
    }

    /// Projects explicit canonical-conversation commits into another model.
    pub fn conversation_projection(mut self, projection: Arc<dyn ConversationProjection>) -> Self {
        self.conversation = Some(projection);
        self
    }

    /// Projects lifecycle events into an embedding layer's event model.
    pub fn event_projection(mut self, projection: Arc<dyn EventProjection>) -> Self {
        self.event_projection = Some(projection);
        self
    }

    /// Replaces the turn-loop policy.
    pub fn config(mut self, config: AgentConfig) -> Self {
        self.config = config;
        self
    }

    /// Builds the agent.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid configuration or duplicate static tools.
    pub fn build(self) -> StdResult<Agent, AgentBuildError> {
        if self.model.trim().is_empty() {
            return Err(AgentBuildError::EmptyModel);
        }
        if self.config.max_output_tokens == Some(0) {
            return Err(AgentBuildError::ZeroOutputTokens);
        }
        if self.config.event_capacity == 0 {
            return Err(AgentBuildError::ZeroEventCapacity);
        }
        if self.tool_service.is_some() && !self.tools.is_empty() {
            return Err(AgentBuildError::ConflictingToolSources);
        }
        let mut names = HashSet::new();
        let mut ids = HashSet::new();
        for tool in &self.tools {
            let name = tool.definition().name.clone();
            if !names.insert(name.clone()) {
                return Err(AgentBuildError::DuplicateTool { name });
            }
            let id = tool.descriptor().id().clone();
            if !ids.insert(id.clone()) {
                return Err(AgentBuildError::DuplicateToolId { id });
            }
        }

        let events = EventHub::new(self.config.event_capacity, self.event_projection);
        let terminal = self.tool_service.unwrap_or_else(|| {
            Arc::new(StaticToolService::new(self.tools)) as Arc<dyn ToolService>
        });
        let mut tool_system = ToolSystem::new(terminal);
        for middleware in self.tool_middleware {
            tool_system = tool_system.middleware(middleware);
        }
        let is_open = !pending_calls(&self.messages).is_empty();
        let call_ids = self
            .messages
            .iter()
            .flat_map(Message::content)
            .filter_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call.id.clone()),
                _ => None,
            })
            .collect();
        Ok(Agent {
            call_ids,
            session: self.session,
            model_service: self.model_service,
            model: self.model,
            system_prompt: self.system_prompt,
            messages: self.messages,
            round_progress: self.round_progress.filter(|_| is_open),
            tool_system,
            lifecycle: self.lifecycle,
            conversation: self.conversation,
            config: self.config,
            events,
            control: self
                .control
                .map_or_else(Control::new, |handle| handle.control()),
            progress: self.prompt_progress,
        })
    }
}

/// What an agent is doing now.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum AgentState {
    /// Waiting for input.
    Idle,
    /// Processing a prompt.
    Running,
    /// Shut down.
    Closed,
}

/// An owned, immutable view of an agent's current state.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentSnapshot {
    session:  SessionScope,
    state:    AgentState,
    model:    String,
    messages: Vec<Message>,
}

impl AgentSnapshot {
    /// The identity and ancestry captured by this snapshot.
    #[must_use]
    pub const fn session(&self) -> &SessionScope {
        &self.session
    }

    /// The lifecycle state captured by this snapshot.
    #[must_use]
    pub const fn state(&self) -> AgentState {
        self.state
    }

    /// The configured model selector.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The conversation history captured by this snapshot.
    #[must_use]
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }
}

/// The result of a prompt and any queued follow-up input.
///
/// A prompt returns with the model's answer, or with
/// [pending calls](Self::pending_calls) and no answer yet.
#[derive(Clone, Debug, PartialEq)]
pub struct PromptOutcome {
    response:      Option<Response>,
    pending_calls: Vec<ToolCall>,
    progress:      PromptProgress,
    limit:         Option<PromptLimit>,
}

impl PromptOutcome {
    /// The final complete model response, or `None` while calls are pending.
    #[must_use]
    pub const fn response(&self) -> Option<&Response> {
        self.response.as_ref()
    }

    /// Consumes the outcome and returns the final response, if there is one.
    #[must_use]
    pub fn into_response(self) -> Option<Response> {
        self.response
    }

    /// The calls that wait for a result from outside this process, in the
    /// order the model made them.
    ///
    /// Empty when the prompt is complete. Otherwise
    /// [`Agent::resume_prompt`] continues the prompt with their answers.
    #[must_use]
    pub fn pending_calls(&self) -> &[ToolCall] {
        &self.pending_calls
    }

    /// The readable text in the final response, empty while calls are pending.
    #[must_use]
    pub fn text(&self) -> String {
        self.response
            .as_ref()
            .map(Response::text)
            .unwrap_or_default()
    }

    /// What the prompt has used, for the agent that continues it when that is
    /// not this one.
    #[must_use]
    pub const fn progress(&self) -> PromptProgress {
        self.progress
    }

    /// The number of model turns completed for this prompt.
    ///
    /// Like the other counts, this goes on when the prompt is resumed or
    /// continued.
    #[must_use]
    pub const fn turn_count(&self) -> usize {
        self.progress.turns
    }

    /// The total number of tool calls executed for this prompt, pending ones
    /// included.
    #[must_use]
    pub const fn tool_call_count(&self) -> usize {
        self.progress.tool_calls
    }

    /// The number of tool rounds run for this prompt, which
    /// [`AgentConfig::max_tool_rounds`] limits.
    #[must_use]
    pub const fn tool_round_count(&self) -> usize {
        self.progress.tool_rounds
    }

    /// The limit that made the final response a wrap-up answer, when one did.
    #[must_use]
    pub const fn limit(&self) -> Option<PromptLimit> {
        self.limit
    }
}

/// One provider-neutral active conversation.
pub struct Agent {
    session:        SessionScope,
    model_service:  Arc<dyn ModelService>,
    model:          String,
    system_prompt:  String,
    messages:       Vec<Message>,
    /// Every call identifier this agent has seen, including those a lifecycle
    /// stage has since removed from `messages`.
    call_ids:       HashSet<String>,
    /// How far the round a previous process left open got, until the first
    /// prompt finishes it. Set only while the last message has open calls.
    round_progress: Option<RoundProgress>,
    tool_system:    ToolSystem,
    lifecycle:      Option<Arc<dyn AgentLifecycle>>,
    conversation:   Option<Arc<dyn ConversationProjection>>,
    config:         AgentConfig,
    events:         EventHub,
    control:        Arc<Control>,
    /// What the last prompt has used, for the call that resumes or continues
    /// it.
    progress:       PromptProgress,
}

impl Agent {
    /// The identity and ancestry of this agent.
    #[must_use]
    pub const fn session(&self) -> &SessionScope {
        &self.session
    }

    /// Starts a builder with an injected model service and model selector.
    pub fn builder(service: impl ModelService + 'static, model: impl Into<String>) -> AgentBuilder {
        AgentBuilder::new(service, model)
    }

    /// Subscribes to lifecycle events.
    ///
    /// The stream is bounded and lossy for a receiver that falls behind.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    /// Returns a handle that can steer, follow up, or abort an active prompt.
    #[must_use]
    pub fn control_handle(&self) -> AgentControlHandle {
        AgentControlHandle::new(Arc::clone(&self.control))
    }

    /// Queues steering for the next turn and interrupts the current turn.
    pub fn steer(&self, message: impl Into<UserMessage>) -> bool {
        self.control_handle().steer(message)
    }

    /// Queues input to process after the current answer.
    pub fn follow_up(&self, message: impl Into<UserMessage>) -> bool {
        self.control_handle().follow_up(message)
    }

    /// Aborts the active prompt.
    pub fn abort(&self) -> bool {
        self.control_handle().abort()
    }

    /// Interrupts the current turn and waits for steering before another.
    pub fn interrupt(&self) -> bool {
        self.control_handle().interrupt()
    }

    /// Claims the next turn boundary for steering without interrupting now.
    pub fn park_for_steer(&self) -> bool {
        self.control_handle().park_for_steer()
    }

    /// Waits until no prompt is running.
    pub async fn wait_for_idle(&self) {
        self.control_handle().wait_for_idle().await;
    }

    /// The current lifecycle state.
    #[must_use]
    pub fn state(&self) -> AgentState {
        if self.control.is_closed() {
            AgentState::Closed
        } else if self.control.is_running() {
            AgentState::Running
        } else {
            AgentState::Idle
        }
    }

    /// The current conversation history.
    #[must_use]
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Captures an owned view of the current state and history.
    #[must_use]
    pub fn snapshot(&self) -> AgentSnapshot {
        AgentSnapshot {
            session:  self.session.clone(),
            state:    self.state(),
            model:    self.model.clone(),
            messages: self.messages.clone(),
        }
    }

    /// Changes the reasoning effort used by later model turns.
    pub fn set_reasoning_effort(&mut self, effort: Option<ReasoningEffort>) {
        self.config.reasoning_effort = effort;
    }

    /// Changes the latency or cost tier used by later model turns.
    pub fn set_speed(&mut self, speed: Option<Speed>) {
        self.config.speed = speed;
    }

    /// Clears conversation history and queued input while the agent is idle.
    ///
    /// Returns `false` while a prompt is active or after shutdown.
    pub fn reset(&mut self) -> bool {
        if self.state() != AgentState::Idle {
            return false;
        }
        self.messages.clear();
        self.round_progress = None;
        self.progress = PromptProgress::default();
        self.control.clear_queues();
        true
    }

    /// The calls of the last tool round that have no result yet, in the order
    /// the model made them.
    ///
    /// This reads the conversation, so an agent built from
    /// [`messages`](AgentBuilder::messages) another agent left behind reports
    /// the same calls. While there are any, only
    /// [`resume_prompt`](Self::resume_prompt) can go on. An agent built with
    /// [`round_progress`](AgentBuilder::round_progress) reports the calls that
    /// are pending according to it.
    #[must_use]
    pub fn pending_calls(&self) -> Vec<ToolCall> {
        let mut calls = pending_calls(&self.messages);
        if let Some(progress) = &self.round_progress {
            calls.retain(|call| progress.is_pending(&call.id));
        }
        calls
    }

    /// Processes one input and every queued follow-up until the model answers
    /// or a tool call is left pending.
    ///
    /// With a [`Pending`](ToolOutcome::Pending) tool outcome, the other calls
    /// of the round finish and are committed, and the prompt returns with
    /// [`PromptOutcome::pending_calls`]. The agent is then idle, and
    /// [`resume_prompt`](Self::resume_prompt) takes the answers. Steering and
    /// follow-up input queued meanwhile stays queued for that call.
    ///
    /// Dropping this future after work starts permanently closes the agent.
    /// Use [`prompt_with_cancellation`](Self::prompt_with_cancellation) to
    /// cancel cooperatively and keep the agent reusable.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is empty, the agent is closed, the
    /// prompt is aborted, context preparation fails, or the model call
    /// fails. Returns [`AgentError::ToolCallsPending`], without committing the
    /// input, while the last round has pending calls.
    pub async fn prompt(&mut self, message: impl Into<UserMessage>) -> Result<PromptOutcome> {
        self.prompt_inner(PromptStart::Message(message.into()), None)
            .await
    }

    /// Processes one input until it completes or `cancel` is cancelled.
    ///
    /// The external signal is combined with cancellation from this agent's
    /// control handle. A cancellation that is already set still commits the
    /// input before the prompt aborts.
    ///
    /// The conversation stays paired however the prompt ends, short of the
    /// caller dropping the future. A cancellation observed after the model
    /// asked for tools answers every pending call with a `Cancelled` error
    /// result, without running it, and records those results before the
    /// prompt returns [`AgentError::Aborted`]; an `after_model` stage that
    /// fails is answered the same way before its error is returned. A call
    /// that was already running is cancelled through its own token and keeps
    /// the result it returns. A call left pending in the same round is answered
    /// as `Cancelled` too, although what holds it may still be running it.
    /// Dropping this future permanently closes the agent because incomplete
    /// history cannot safely be reused.
    pub async fn prompt_with_cancellation(
        &mut self,
        message: impl Into<UserMessage>,
        cancel: &CancellationToken,
    ) -> Result<PromptOutcome> {
        self.prompt_inner(PromptStart::Message(message.into()), Some(cancel))
            .await
    }

    /// Continues the prompt the conversation left unfinished, without new
    /// input.
    ///
    /// A prompt is unfinished when the conversation ends with something the
    /// model has not answered: a user message, or the results of the tool
    /// calls the model asked for. That is what a conversation looks like after
    /// a model call failed for good, or after it was restored from a record
    /// taken at that point. The model is asked again on the conversation as it
    /// stands, nothing is committed before that call, and the prompt then runs
    /// to completion exactly as [`prompt`](Self::prompt) would, follow-ups
    /// included. Tool calls that already have their results are not run again.
    ///
    /// The prompt has the model turns and tool rounds it had left, on the agent
    /// that ran it before or on one built with
    /// [`AgentBuilder::prompt_progress`]. With none left, it is asked to wrap
    /// up. If it was asked before and the request failed, use
    /// [`continue_wrap_up_with_cancellation`] instead, which does not ask
    /// twice.
    ///
    /// A conversation built with [`AgentBuilder::round_progress`] may also end
    /// in the middle of a tool round. The round is finished first, and it
    /// counts toward [`AgentConfig::max_tool_rounds`]. If some of its calls are
    /// pending, the prompt returns with them.
    ///
    /// Dropping the future after work starts permanently closes the agent, as
    /// with `prompt`.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::NothingToContinue`] when the conversation is
    /// empty or ends with the model's own message and no open round, and
    /// otherwise fails as `prompt` does.
    ///
    /// [`continue_wrap_up_with_cancellation`]: Self::continue_wrap_up_with_cancellation
    pub async fn continue_prompt(&mut self) -> Result<PromptOutcome> {
        self.prompt_inner(PromptStart::Continue, None).await
    }

    /// Continues the unfinished prompt until it completes or `cancel` is
    /// cancelled.
    ///
    /// # Errors
    ///
    /// As [`continue_prompt`](Self::continue_prompt), with the cancellation
    /// contract of
    /// [`prompt_with_cancellation`](Self::prompt_with_cancellation).
    pub async fn continue_prompt_with_cancellation(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<PromptOutcome> {
        self.prompt_inner(PromptStart::Continue, Some(cancel)).await
    }

    /// Continues a prompt that returned with pending calls, given their
    /// answers.
    ///
    /// Each [`ToolAnswer`] names one call from
    /// [`pending_calls`](Self::pending_calls) and either supplies its outcome
    /// or asks for the call to run now. Once every pending call has a result
    /// the model is asked again and the prompt goes on as
    /// [`prompt`](Self::prompt) would. When some calls have no answer yet, or
    /// a call that ran is pending again, the results at hand are committed and
    /// this returns with the rest still pending, without asking the model.
    ///
    /// The agent need not be the one that left the calls pending. One built
    /// from the same [`messages`](AgentBuilder::messages), in another process,
    /// resumes the same way.
    ///
    /// To send new input instead of waiting, queue it with
    /// [`steer`](Self::steer) and answer the pending calls with a
    /// [`ToolOutcome::failure`]. The model then sees both.
    ///
    /// Turn numbers and the limits go on from where this agent left them, and a
    /// limit the prompt has already reached still stands: once the calls have
    /// their results, the model is asked only for its wrap-up answer.
    /// A new agent learns them from [`AgentBuilder::prompt_progress`].
    /// Dropping the future after work starts permanently closes the agent, as
    /// with `prompt`.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::ToolCallNotPending`], without using any answer,
    /// when an answer names a call that is not pending. When tool discovery
    /// fails before a call runs, the pending calls stay pending. Otherwise
    /// fails as `prompt` does.
    pub async fn resume_prompt(
        &mut self,
        answers: impl IntoIterator<Item = ToolAnswer>,
    ) -> Result<PromptOutcome> {
        self.prompt_inner(PromptStart::Resume(answers.into_iter().collect()), None)
            .await
    }

    /// Resumes a prompt with pending calls until it completes, leaves a call
    /// pending, or `cancel` is cancelled.
    ///
    /// # Errors
    ///
    /// As [`resume_prompt`](Self::resume_prompt), with the cancellation
    /// contract of
    /// [`prompt_with_cancellation`](Self::prompt_with_cancellation): answers
    /// that carry an outcome are committed, and every other pending call is
    /// answered as `Cancelled`.
    pub async fn resume_prompt_with_cancellation(
        &mut self,
        answers: impl IntoIterator<Item = ToolAnswer>,
        cancel: &CancellationToken,
    ) -> Result<PromptOutcome> {
        self.prompt_inner(
            PromptStart::Resume(answers.into_iter().collect()),
            Some(cancel),
        )
        .await
    }

    /// Asks again for the wrap-up answer of a prompt that reached `limit`,
    /// until it completes or `cancel` is cancelled.
    ///
    /// This is [`continue_prompt`](Self::continue_prompt) for a prompt whose
    /// wrap-up request failed. The conversation already ends with the turn
    /// that asks for the answer, so nothing is added to it, no tool can be
    /// called, and [`AgentEvent::LimitReached`] is not repeated. In a round
    /// left open, the calls that never started are answered as `Cancelled`.
    ///
    /// # Errors
    ///
    /// As [`continue_prompt`](Self::continue_prompt), and
    /// [`AgentError::NoWrapUpAnswer`] when the model gives no answer in text.
    pub async fn continue_wrap_up_with_cancellation(
        &mut self,
        limit: PromptLimit,
        cancel: &CancellationToken,
    ) -> Result<PromptOutcome> {
        self.prompt_inner(PromptStart::WrapUp(limit), Some(cancel))
            .await
    }

    /// Whether the conversation ends with input the model has not answered.
    fn has_unfinished_prompt(&self) -> bool {
        self.messages
            .last()
            .is_some_and(|message| matches!(message.role(), Role::User | Role::Tool))
            || self.round_progress.is_some()
    }

    /// Checks that the conversation is in the state `start` begins from.
    fn check_start(&self, start: &PromptStart) -> Result<()> {
        let pending = self.pending_calls();
        match start {
            PromptStart::Message(message) if message.content.is_empty() => {
                return Err(AgentError::EmptyInput);
            }
            // Continuing first recovers the round a previous process left open.
            PromptStart::Continue if self.round_progress.is_some() => {}
            PromptStart::Message(_) | PromptStart::Continue | PromptStart::WrapUp(_)
                if !pending.is_empty() =>
            {
                return Err(AgentError::ToolCallsPending {
                    tool_call_ids: pending.into_iter().map(|call| call.id).collect(),
                });
            }
            PromptStart::Message(_) => return Ok(()),
            PromptStart::Continue | PromptStart::WrapUp(_) => {}
            PromptStart::Resume(answers) => {
                let mut unanswered: HashSet<&str> =
                    pending.iter().map(|call| call.id.as_str()).collect();
                for answer in answers {
                    if !unanswered.remove(answer.tool_call_id()) {
                        return Err(AgentError::ToolCallNotPending {
                            tool_call_id: answer.tool_call_id().to_owned(),
                        });
                    }
                }
            }
        }
        if pending.is_empty() && !self.has_unfinished_prompt() {
            return Err(AgentError::NothingToContinue);
        }
        Ok(())
    }

    #[tracing::instrument(
        name = "agent_prompt",
        skip_all,
        fields(
            model = %self.model,
            input_part_count = match &start {
                PromptStart::Message(message) => message.content.len(),
                PromptStart::Continue | PromptStart::WrapUp(_) | PromptStart::Resume(_) => 0,
            },
            continued = !matches!(start, PromptStart::Message(_)),
        )
    )]
    async fn prompt_inner(
        &mut self,
        start: PromptStart,
        parent_cancel: Option<&CancellationToken>,
    ) -> Result<PromptOutcome> {
        self.check_start(&start)?;
        // A limit the prompt reached while it was pausing still stands when it
        // is resumed.
        let limit = match &start {
            PromptStart::WrapUp(limit) => Some(*limit),
            PromptStart::Resume(_) if !self.pending_calls().is_empty() => {
                self.control.reach_limit(None)
            }
            PromptStart::Message(_) | PromptStart::Continue | PromptStart::Resume(_) => None,
        };
        let Some(prompt_cancel) = self.control.begin_prompt(parent_cancel, limit) else {
            return Err(AgentError::Closed);
        };

        let mut run = PromptRun {
            control:  Arc::clone(&self.control),
            events:   self.events.clone(),
            finished: false,
        };
        self.emit(AgentEvent::PromptStarted);
        let result = self.process_prompt(start, &prompt_cancel).await;
        match &result {
            Ok(PromptOutcome {
                response: Some(response),
                ..
            }) => self.emit(AgentEvent::PromptCompleted {
                response: response.clone(),
            }),
            Ok(outcome) => self.emit(AgentEvent::PromptPending {
                calls: outcome.pending_calls.clone(),
            }),
            Err(AgentError::Aborted) => self.emit(AgentEvent::PromptAborted),
            Err(_) => {}
        }
        self.control.finish_prompt();
        run.finished = true;
        result
    }

    /// Closes an idle agent.
    ///
    /// Returns whether this call performed the transition.
    pub fn shutdown(&mut self) -> bool {
        if !self.control.close() {
            return false;
        }
        self.emit(AgentEvent::AgentClosed);
        true
    }

    /// Runs the loop from `start` until the model answers or a call is left
    /// pending.
    async fn process_prompt(
        &mut self,
        start: PromptStart,
        prompt_cancel: &CancellationToken,
    ) -> Result<PromptOutcome> {
        if self.round_progress.is_some() {
            let run_unstarted = matches!(start, PromptStart::Continue | PromptStart::Resume(_));
            self.recover_round(run_unstarted, prompt_cancel).await?;
        }
        // Set once the conversation asks for the wrap-up.
        let mut wrap_up = None;
        let mut next_message = None;
        let mut answers = Vec::new();
        match start {
            PromptStart::Message(message) => {
                self.progress = PromptProgress::default();
                next_message = Some(message);
            }
            PromptStart::Continue => {}
            PromptStart::WrapUp(limit) => wrap_up = Some(limit),
            PromptStart::Resume(given) => answers = given,
        }
        let calls = self.pending_calls();
        if !calls.is_empty() {
            let turn = self.progress.turns.saturating_sub(1);
            let pending_calls = self
                .resume_round(turn, calls, answers, prompt_cancel)
                .await?;
            if !pending_calls.is_empty() {
                return Ok(self.pause(pending_calls));
            }
        }

        'prompt: loop {
            if let Some(message) = next_message.take() {
                self.commit_user_message(message);
            }

            let final_response = loop {
                if prompt_cancel.is_cancelled() {
                    return Err(AgentError::Aborted);
                }

                // A controller may steer only once it hears of the interrupt.
                self.emit_pending_interrupts();
                while self.control.is_paused() {
                    self.emit(AgentEvent::PromptParked);
                    let resumed = self.control.wait_until_resumed(prompt_cancel).await;
                    self.emit(AgentEvent::PromptResumed);
                    if !resumed {
                        return Err(AgentError::Aborted);
                    }
                }
                self.emit_pending_interrupts();

                let (round_cancel, steering) = self.control.begin_round();
                for steering in steering {
                    let attribution = steering.attribution().cloned();
                    let message = steering.into_message();
                    self.commit_steering_message(message, attribution);
                }
                // Read after the round opened, so a limit reached from outside
                // either shows here or cancels this round.
                let reached = self.limit_reached();
                if let Some(limit) = self.control.reach_limit(reached)
                    && wrap_up.is_none()
                {
                    wrap_up = Some(limit);
                    self.emit(AgentEvent::LimitReached { limit });
                    self.commit_user_message(UserMessage::text(limit.wrap_up_message()));
                }
                if let Some(lifecycle) = self.lifecycle.clone() {
                    let context = TurnContext::new(
                        &self.session,
                        &self.model,
                        self.progress.turns,
                        &self.messages,
                    );
                    let prepared = lifecycle.before_model(context, &round_cancel).await;
                    // Nothing is open here: the last turn's tool calls were
                    // answered before the loop came back around, so aborting
                    // leaves the conversation paired.
                    if prompt_cancel.is_cancelled() {
                        return Err(AgentError::Aborted);
                    }
                    if round_cancel.is_cancelled() {
                        self.emit_pending_interrupts();
                        continue;
                    }
                    let update = prepared.map_err(|source| AgentError::Lifecycle { source })?;
                    self.apply_conversation_update(update)
                        .map_err(|source| AgentError::Lifecycle { source })?;
                }

                let tools = self.discover_tools(self.progress.turns).await?;
                if let Some(lifecycle) = self.lifecycle.clone() {
                    let context = TurnContext::new(
                        &self.session,
                        &self.model,
                        self.progress.turns,
                        &self.messages,
                    );
                    let prepared = lifecycle
                        .after_tool_discovery(context, &tools, &round_cancel)
                        .await;
                    if prompt_cancel.is_cancelled() {
                        return Err(AgentError::Aborted);
                    }
                    if round_cancel.is_cancelled() {
                        self.emit_pending_interrupts();
                        continue;
                    }
                    let update = prepared.map_err(|source| AgentError::Lifecycle { source })?;
                    self.apply_conversation_update(update)
                        .map_err(|source| AgentError::Lifecycle { source })?;
                }
                let prepared = if let Some(lifecycle) = self.lifecycle.as_ref() {
                    let context = TurnContext::new(
                        &self.session,
                        &self.model,
                        self.progress.turns,
                        &self.messages,
                    );
                    tokio::select! {
                        biased;
                        () = prompt_cancel.cancelled() => return Err(AgentError::Aborted),
                        () = round_cancel.cancelled() => continue,
                        result = lifecycle.prepare_context(context, &tools, &round_cancel) => {
                            result.map_err(|source| AgentError::Lifecycle { source })?
                        }
                    }
                } else {
                    None
                };
                if let Some(messages) = &prepared {
                    validate_context(messages)
                        .map_err(|source| AgentError::Lifecycle { source })?;
                }
                let request = self.build_request_with_messages(
                    &tools,
                    prepared.as_deref().unwrap_or(&self.messages),
                    wrap_up.is_some(),
                )?;
                self.emit(AgentEvent::TurnStarted {
                    turn: self.progress.turns,
                });
                self.emit(AgentEvent::ModelRequestStarted {
                    model:   self.model.clone(),
                    request: request.clone(),
                });

                let mut response = match self
                    .stream_response(request, prompt_cancel, &round_cancel)
                    .await?
                {
                    StreamResult::Completed(response) => *response,
                    StreamResult::Interrupted => {
                        self.emit_pending_interrupts();
                        continue;
                    }
                };
                let turn = self.progress.turns;
                self.progress.add_response(&response);

                self.make_call_ids_unique(&mut response);
                self.commit_assistant_message(&response);

                // The assistant turn is committed, and the lifecycle can take a
                // while (the coding layer compacts here). A prompt cancelled
                // by now is not honored until the turn's tool calls have their
                // results: `execute_tools` sees the fired token and answers
                // every call as `Cancelled` without running it, so the
                // conversation the abort leaves behind stays paired. A stage
                // that fails is held to the same rule: the calls are answered
                // as `Cancelled` before its error ends the prompt.
                if let Some(lifecycle) = self.lifecycle.clone() {
                    let context =
                        TurnContext::new(&self.session, &self.model, turn, &self.messages);
                    match lifecycle
                        .after_model(context, &response, &round_cancel)
                        .await
                        .and_then(|update| self.apply_conversation_update(update))
                    {
                        Ok(()) => {}
                        Err(source) => {
                            let calls = tool_calls(&response.content);
                            if !calls.is_empty() {
                                let results =
                                    self.answer_calls_as_cancelled(turn, &calls, &tools).await;
                                self.commit_tool_results(&calls, &results, true);
                            }
                            return Err(AgentError::Lifecycle { source });
                        }
                    }
                }

                let calls = tool_calls(&response.content);
                if calls.is_empty() {
                    // An answer opens nothing, so the abort can land here.
                    if prompt_cancel.is_cancelled() {
                        return Err(AgentError::Aborted);
                    }
                    // Nothing follows a wrap-up, so one without text leaves the
                    // prompt without an answer.
                    if let Some(limit) = wrap_up {
                        if response.text().trim().is_empty() {
                            return Err(AgentError::NoWrapUpAnswer { limit });
                        }
                        break response;
                    }
                    // An answer that was in before the time ran out needs no
                    // wrap-up after it.
                    if self.control.ends_at_answer() {
                        break response;
                    }
                    if round_cancel.is_cancelled() || self.control.is_paused() {
                        if round_cancel.is_cancelled() {
                            self.emit_pending_interrupts();
                        }
                        continue;
                    }

                    if matches!(
                        self.control.wait_for_completion(prompt_cancel).await,
                        CompletionReadiness::SteeringQueued
                    ) {
                        self.emit_pending_interrupts();
                        continue;
                    }
                    if prompt_cancel.is_cancelled() {
                        return Err(AgentError::Aborted);
                    }
                    if self.control.ends_at_answer() {
                        break response;
                    }
                    if round_cancel.is_cancelled() {
                        self.emit_pending_interrupts();
                        continue;
                    }
                    if let Some(follow_up) = self.control.pop_follow_up() {
                        next_message = Some(
                            self.prepare_follow_up(follow_up, turn, prompt_cancel)
                                .await?,
                        );
                        continue 'prompt;
                    }
                    if let Some(lifecycle) = self.lifecycle.clone() {
                        let context =
                            TurnContext::new(&self.session, &self.model, turn, &self.messages);
                        let boundary_action = tokio::select! {
                            biased;
                            action = lifecycle.after_answer(context, &response, prompt_cancel) => {
                                action.map_err(|source| AgentError::Lifecycle { source })?
                            }
                            // The stage may wait on background work for as long
                            // as that takes.
                            () = self.control.limit_reached() => AfterAnswerAction::Complete,
                        };
                        // Still nothing open: the answer had no tool calls.
                        if prompt_cancel.is_cancelled() {
                            return Err(AgentError::Aborted);
                        }
                        match boundary_action {
                            AfterAnswerAction::WrapUp(limit) => {
                                self.control.reach_limit(Some(limit));
                                continue;
                            }
                            // A message the stage handed over before the time
                            // ran out is input the wrap-up still answers.
                            AfterAnswerAction::ContinueWith(message)
                                if self.control.has_reached_limit() =>
                            {
                                self.commit_user_message(message);
                                continue;
                            }
                            AfterAnswerAction::Complete | AfterAnswerAction::Continue
                                if self.control.ends_at_answer() =>
                            {
                                break response;
                            }
                            _ if round_cancel.is_cancelled() => {
                                self.emit_pending_interrupts();
                                continue;
                            }
                            AfterAnswerAction::Complete => {}
                            AfterAnswerAction::Continue => continue,
                            AfterAnswerAction::ContinueWith(message) => {
                                self.commit_user_message(message);
                                continue;
                            }
                        }
                    }
                    break response;
                }

                // Not every provider can enforce `ToolChoice::None`. A wrap-up
                // that asks for tools is committed, like any other turn, but
                // its calls are answered as `Cancelled` without running, so
                // the history the prompt leaves behind stays paired.
                if let Some(limit) = wrap_up {
                    let results = self.answer_calls_as_cancelled(turn, &calls, &tools).await;
                    self.commit_tool_results(&calls, &results, true);
                    if prompt_cancel.is_cancelled() {
                        return Err(AgentError::Aborted);
                    }
                    return Err(AgentError::NoWrapUpAnswer { limit });
                }

                let execution = self
                    .execute_tools(turn, &calls, &calls, &tools, prompt_cancel, &round_cancel)
                    .await;
                let cancelled = prompt_cancel.is_cancelled() || round_cancel.is_cancelled();
                let pending_calls = self.commit_round(calls, execution, cancelled)?;
                // A steer or an abort that lands from here on finds the round
                // over. Steering stays queued for the call that resumes it.
                if !pending_calls.is_empty() {
                    return Ok(self.pause(pending_calls));
                }

                if prompt_cancel.is_cancelled() {
                    return Err(AgentError::Aborted);
                }
                if round_cancel.is_cancelled() {
                    self.emit_pending_interrupts();
                }
            };

            if !self.control.has_reached_limit()
                && let Some(follow_up) = self.control.pop_follow_up()
            {
                next_message = Some(
                    self.prepare_follow_up(
                        follow_up,
                        self.progress.turns.saturating_sub(1),
                        prompt_cancel,
                    )
                    .await?,
                );
                continue 'prompt;
            }

            return Ok(PromptOutcome {
                response:      Some(final_response),
                pending_calls: Vec::new(),
                progress:      self.progress,
                limit:         wrap_up,
            });
        }
    }

    /// Finishes the tool round a previous process left open, except for its
    /// pending calls, which stay open for [`resume_round`](Self::resume_round).
    ///
    /// Without `run_unstarted`, or when the round is over the budget, the calls
    /// that never started are answered as `Cancelled`.
    async fn recover_round(
        &mut self,
        run_unstarted: bool,
        prompt_cancel: &CancellationToken,
    ) -> Result<()> {
        let calls = pending_calls(&self.messages);
        // The round is in the count already, unless nobody kept one.
        let rounds = self.progress.tool_rounds.max(1);
        let run = run_unstarted && self.config.max_tool_rounds.is_none_or(|max| rounds <= max);
        let round_cancel = self.control.round_cancel().child_token();
        if !run {
            round_cancel.cancel();
        }
        let progress = self.round_progress.as_ref();
        let ran = calls
            .iter()
            .filter(|call| run && progress.is_some_and(|progress| progress.is_unstarted(&call.id)))
            .count();
        let turn = self.progress.turns.saturating_sub(1);
        let tools = if ran == 0 {
            ToolCatalog::default()
        } else {
            self.discover_unless_cancelled(turn, &round_cancel)
                .await?
                .unwrap_or_default()
        };
        let round = last_round(&self.messages).0;
        let execution = self
            .execute_tools(turn, &calls, &round, &tools, prompt_cancel, &round_cancel)
            .await;
        self.round_progress = None;
        if ran > 0 && self.progress.tool_rounds == 0 {
            self.progress.tool_rounds = 1;
            self.progress.tool_calls = ran;
        }
        let cancelled = prompt_cancel.is_cancelled() || round_cancel.is_cancelled();
        self.commit_answered(calls, execution, cancelled).map(drop)
    }

    /// The configured limit the prompt has reached.
    fn limit_reached(&self) -> Option<PromptLimit> {
        let model_turns = self
            .config
            .max_turns
            .filter(|max| self.progress.turns >= *max)
            .map(|max| PromptLimit::ModelTurns { max });
        let tool_rounds = self
            .config
            .max_tool_rounds
            .filter(|max| self.progress.tool_rounds >= *max)
            .map(|max| PromptLimit::ToolRounds { max });
        model_turns.or(tool_rounds)
    }

    /// The tools for calls that `cancel` may still stop, or `None` once it has.
    async fn discover_unless_cancelled(
        &self,
        turn: usize,
        cancel: &CancellationToken,
    ) -> Result<Option<ToolCatalog>> {
        tokio::select! {
            biased;
            () = cancel.cancelled() => Ok(None),
            tools = self.discover_tools(turn) => match tools {
                Ok(tools) => Ok(Some(tools)),
                Err(_) if cancel.is_cancelled() => Ok(None),
                Err(error) => Err(error),
            },
        }
    }

    async fn discover_tools(&self, turn: usize) -> Result<ToolCatalog> {
        let tools = self
            .tool_system
            .discover(TurnContext::new(
                &self.session,
                &self.model,
                turn,
                &self.messages,
            ))
            .await
            .map_err(|source| AgentError::ToolSystem { source })?;
        let mut names = HashSet::new();
        let mut ids = HashSet::new();
        for tool in tools.tools() {
            let name = tool.definition().name.clone();
            if !names.insert(name.clone()) {
                return Err(AgentError::DuplicateTool { name });
            }
            let id = tool.id().clone();
            if !ids.insert(id.clone()) {
                return Err(AgentError::DuplicateToolId { id });
            }
        }
        Ok(tools)
    }

    async fn prepare_follow_up(
        &self,
        message: UserMessage,
        turn: usize,
        cancel: &CancellationToken,
    ) -> Result<UserMessage> {
        let Some(lifecycle) = self.lifecycle.clone() else {
            return Ok(message);
        };
        let context = TurnContext::new(&self.session, &self.model, turn, &self.messages);
        lifecycle
            .prepare_follow_up(context, message, cancel)
            .await
            .map_err(|source| AgentError::Lifecycle { source })
    }

    /// Builds the next model request.
    ///
    /// A wrap-up rules out tool calls with `ToolChoice::None` and leaves the
    /// definitions to the protocol. Bedrock Converse rejects a history that
    /// holds tool calls when the request defines no tools, and the unchanged
    /// definitions keep the provider's prompt cache usable.
    fn build_request_with_messages(
        &self,
        tools: &ToolCatalog,
        messages: &[Message],
        wrapping_up: bool,
    ) -> Result<Request> {
        let mut builder = Request::builder().model(self.model.clone());
        if !self.system_prompt.trim().is_empty() {
            builder = builder.system(self.system_prompt.clone());
        }
        for message in messages {
            builder = builder.message(message.clone());
        }
        for tool in tools.visible_tools() {
            builder = builder.tool(tool.definition().clone());
        }
        if tools.visible_tools().next().is_some() {
            builder = builder.tool_choice(if wrapping_up {
                ToolChoice::None
            } else {
                ToolChoice::Auto
            });
        }
        if let Some(tokens) = self.config.max_output_tokens {
            builder = builder.max_output_tokens(tokens);
        }
        if let Some(effort) = self.config.reasoning_effort {
            builder = builder.reasoning_effort(effort);
        }
        if let Some(speed) = self.config.speed {
            builder = builder.speed(speed);
        }
        builder
            .build()
            .map_err(|source| AgentError::Request { source })
    }

    async fn stream_response(
        &self,
        request: Request,
        prompt_cancel: &CancellationToken,
        round_cancel: &CancellationToken,
    ) -> Result<StreamResult> {
        let observer = AgentStreamObserver {
            events: &self.events,
        };
        match stream_response(
            self.model_service.as_ref(),
            request,
            prompt_cancel,
            round_cancel,
            self.config.turn_replay,
            self.config.max_turn_replays,
            CallContext::new,
            &observer,
        )
        .await
        {
            StreamOutcome::Completed(response) => Ok(StreamResult::Completed(response)),
            StreamOutcome::Aborted => Err(AgentError::Aborted),
            StreamOutcome::Interrupted => Ok(StreamResult::Interrupted),
            StreamOutcome::Failed(source) => Err(AgentError::Model { source: *source }),
        }
    }

    /// Answers every call as `Cancelled` without running one.
    async fn answer_calls_as_cancelled(
        &self,
        turn: usize,
        calls: &[ToolCall],
        tools: &ToolCatalog,
    ) -> Vec<ToolResult> {
        let fired = CancellationToken::new();
        fired.cancel();
        self.execute_tools(turn, calls, calls, tools, &fired, &fired)
            .await
            .results
            .into_iter()
            .flatten()
            .collect()
    }

    /// Ends this run of the loop with calls pending.
    const fn pause(&self, pending_calls: Vec<ToolCall>) -> PromptOutcome {
        PromptOutcome {
            response: None,
            pending_calls,
            progress: self.progress,
            limit: None,
        }
    }

    /// Applies `answers` to the pending `calls` of the last round, which
    /// `turn` asked for, and returns the calls that are pending after them.
    async fn resume_round(
        &mut self,
        turn: usize,
        calls: Vec<ToolCall>,
        answers: Vec<ToolAnswer>,
        prompt_cancel: &CancellationToken,
    ) -> Result<Vec<ToolCall>> {
        let round_cancel = self.control.round_cancel();
        let mut answers: HashMap<String, ToolAnswerKind> =
            answers.into_iter().map(ToolAnswer::into_parts).collect();
        let to_run: Vec<ToolCall> = calls
            .iter()
            .filter(|call| matches!(answers.get(&call.id), Some(ToolAnswerKind::Run)))
            .cloned()
            .collect();
        // Discovery comes before any answer is used, so its failure leaves the
        // round as it was and the caller can resume again. A cancellation wins
        // over it: the answers at hand are committed and no call runs.
        let tools = if to_run.is_empty() {
            None
        } else {
            self.discover_unless_cancelled(turn, &round_cancel).await?
        };
        let executed = match tools {
            Some(tools) => {
                // The calls that already have results still decide whether the
                // rest of their round may run side by side.
                let round = last_round(&self.messages).0;
                self.execute_tools(turn, &to_run, &round, &tools, prompt_cancel, &round_cancel)
                    .await
            }
            None => ToolRoundExecution::from_calls(Vec::new()),
        };
        let mut ran = executed.results.into_iter();
        let results = calls
            .iter()
            .map(|call| match answers.remove(&call.id) {
                Some(ToolAnswerKind::Outcome(outcome)) => {
                    self.complete_tool(call, outcome, None).result
                }
                Some(ToolAnswerKind::Run) => ran.next().flatten(),
                None => None,
            })
            .collect();
        let execution = ToolRoundExecution {
            results,
            system_error: executed.system_error,
        };
        let cancelled = prompt_cancel.is_cancelled() || round_cancel.is_cancelled();
        self.commit_round(calls, execution, cancelled)
    }

    fn commit_user_message(&mut self, message: UserMessage) {
        let attribution = message.attribution().cloned();
        let message = message.into_message();
        self.messages.push(message.clone());
        if let Some(projection) = &self.conversation {
            projection.user_message_committed(&message, attribution.as_ref());
        }
        self.emit(AgentEvent::UserMessage { message });
    }

    fn emit_pending_interrupts(&self) {
        if let Some(generations) = self.control.settle_interrupts() {
            for generation in generations {
                self.emit(AgentEvent::TurnInterrupted { generation });
            }
        }
    }

    fn apply_conversation_update(
        &mut self,
        update: ConversationUpdate,
    ) -> StdResult<(), LifecycleError> {
        if update.apply(&mut self.messages)?
            && let Some(projection) = &self.conversation
        {
            projection.conversation_replaced(&self.messages);
        }
        Ok(())
    }

    fn commit_steering_message(&mut self, message: Message, attribution: Option<Value>) {
        self.messages.push(message.clone());
        if let Some(projection) = &self.conversation {
            projection.steering_message_committed(&message, attribution.as_ref());
        }
        self.emit(AgentEvent::SteeringMessage {
            message,
            attribution,
        });
    }

    /// Gives a new identifier to each call whose own is empty or was used
    /// before.
    ///
    /// Some providers send no identifier, or send the same ones in every turn.
    /// Results, events, and approvals name a call by its identifier alone, so
    /// two calls must not share one. The history that goes back to the provider
    /// carries the new identifier on both the call and its result.
    fn make_call_ids_unique(&mut self, response: &mut Response) {
        for part in &mut response.content {
            if let ContentPart::ToolCall(call) = part
                && (call.id.is_empty() || !self.call_ids.insert(call.id.clone()))
            {
                call.id = format!("call_{}", Uuid::new_v4().simple());
                self.call_ids.insert(call.id.clone());
            }
        }
    }

    fn commit_assistant_message(&mut self, response: &Response) {
        self.messages.push(response_message(response));
        if let Some(projection) = &self.conversation {
            projection.assistant_message_committed(response);
        }
        self.emit(AgentEvent::AssistantMessage {
            response: response.clone(),
        });
    }

    fn commit_tool_results(&mut self, calls: &[ToolCall], results: &[ToolResult], cancelled: bool) {
        self.messages.push(tool_results_message(results));
        if let Some(projection) = &self.conversation {
            projection.tool_results_committed(calls, results, cancelled);
        }
    }

    /// Commits the results a round has and returns the calls still pending.
    ///
    /// A round that was cancelled, or that a tool-system error ends, leaves
    /// nothing pending: the prompt either goes on without those results or is
    /// over, so its pending calls are answered as `Cancelled`.
    fn commit_round(
        &mut self,
        calls: Vec<ToolCall>,
        mut execution: ToolRoundExecution,
        cancelled: bool,
    ) -> Result<Vec<ToolCall>> {
        if cancelled || execution.system_error.is_some() {
            for (call, result) in calls.iter().zip(&mut execution.results) {
                if result.is_none() {
                    let outcome = ToolOutcome::failure(ToolErrorKind::Cancelled, CANCELLED);
                    *result = self.complete_tool(call, outcome, None).result;
                }
            }
        }
        self.commit_answered(calls, execution, cancelled)
    }

    /// Commits the results a round has and returns the calls without one.
    fn commit_answered(
        &mut self,
        calls: Vec<ToolCall>,
        execution: ToolRoundExecution,
        cancelled: bool,
    ) -> Result<Vec<ToolCall>> {
        let mut answered = Vec::with_capacity(calls.len());
        let mut results = Vec::with_capacity(calls.len());
        let mut pending = Vec::new();
        for (call, result) in calls.into_iter().zip(execution.results) {
            match result {
                Some(result) => {
                    answered.push(call);
                    results.push(result);
                }
                None => pending.push(call),
            }
        }
        if !results.is_empty() {
            self.commit_tool_results(&answered, &results, cancelled);
        }
        match execution.system_error {
            Some(source) => Err(AgentError::ToolSystem { source }),
            None => Ok(pending),
        }
    }

    /// Runs `calls`, which are all or some of the calls of one `round`.
    async fn execute_tools(
        &self,
        turn: usize,
        calls: &[ToolCall],
        round: &[ToolCall],
        tools: &ToolCatalog,
        prompt_cancel: &CancellationToken,
        round_cancel: &CancellationToken,
    ) -> ToolRoundExecution {
        // A round that opens after either token fired runs already cancelled:
        // each call is answered as `Cancelled`, and every call stays paired.
        let cancel = CancellationToken::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        if prompt_cancel.is_cancelled() || round_cancel.is_cancelled() {
            cancel.cancel();
        }
        let running = self.schedule_tools(turn, calls, round, tools, &cancel);
        tokio::pin!(running);

        let mut prompt_cancelled = false;
        let mut round_cancelled = false;
        loop {
            tokio::select! {
                biased;
                () = prompt_cancel.cancelled(), if !prompt_cancelled => {
                    prompt_cancelled = true;
                    cancel.cancel();
                }
                () = round_cancel.cancelled(), if !round_cancelled => {
                    round_cancelled = true;
                    cancel.cancel();
                }
                results = &mut running => return ToolRoundExecution::from_calls(results),
            }
        }
    }

    async fn schedule_tools(
        &self,
        turn: usize,
        calls: &[ToolCall],
        round: &[ToolCall],
        tools: &ToolCatalog,
        cancel: &CancellationToken,
    ) -> Vec<ExecutedCall> {
        // A call that has its result still decides whether the rest may run.
        let exclusive = round.iter().find(|call| {
            tools
                .find_by_name(&call.name)
                .is_some_and(|tool| tool.scheduling() == ToolScheduling::ExclusiveRound)
        });
        if let Some(exclusive) = exclusive {
            // The other calls get their answers first. If the process stops
            // while the exclusive call runs, none is left for a successor to
            // run.
            let mut results: Vec<_> = calls
                .iter()
                .filter(|call| call.id != exclusive.id)
                .map(|call| self.answer_or_refuse(call, cancel, EXCLUSIVE_PEER))
                .collect();
            if let Some(index) = calls.iter().position(|call| call.id == exclusive.id) {
                let call = &calls[index];
                results.insert(index, self.execute_tool(turn, call, tools, cancel).await);
            }
            return results;
        }

        let is_ordered = |call: &ToolCall| {
            tools
                .find_by_name(&call.name)
                .is_some_and(|tool| tool.scheduling() == ToolScheduling::Sequential)
        };
        if round.iter().any(is_ordered) {
            let mut results = Vec::with_capacity(calls.len());
            let mut is_pending = false;
            let mut is_ordered_pending = false;
            for call in calls {
                let is_ordered = is_ordered(call);
                let executed = if is_ordered_pending || (is_ordered && is_pending) {
                    self.answer_or_refuse(call, cancel, AFTER_PENDING)
                } else {
                    self.execute_tool(turn, call, tools, cancel).await
                };
                if executed.result.is_none() {
                    is_pending = true;
                    is_ordered_pending |= is_ordered;
                }
                results.push(executed);
            }
            results
        } else {
            join_all(
                calls
                    .iter()
                    .map(|call| self.execute_tool(turn, call, tools, cancel)),
            )
            .await
        }
    }

    #[tracing::instrument(
        name = "tool_call",
        skip_all,
        fields(turn, tool = %call.name, tool_call_id = %call.id)
    )]
    async fn execute_tool(
        &self,
        turn: usize,
        call: &ToolCall,
        tools: &ToolCatalog,
        cancel: &CancellationToken,
    ) -> ExecutedCall {
        if let Some(answered) = self.answer_without_running(call, cancel) {
            return answered;
        }
        self.start_tool(call);
        let called = self
            .tool_system
            .execute_with(
                tools,
                TurnContext::new(&self.session, &self.model, turn, &self.messages),
                call.clone(),
                cancel.child_token(),
                Some(self.events.clone()),
            )
            .await;
        match called {
            Ok(outcome) => self.complete_tool(call, outcome, None),
            Err(error) => {
                let message = error.message().to_owned();
                self.complete_tool(
                    call,
                    ToolOutcome::failure(ToolErrorKind::Execution, message),
                    Some(error),
                )
            }
        }
    }

    /// Settles a call that must not start: one a previous process already
    /// started, or one that finds its round cancelled. The latter publishes
    /// nothing, because there was no execution to report, unless a previous
    /// process published its start.
    fn answer_without_running(
        &self,
        call: &ToolCall,
        cancel: &CancellationToken,
    ) -> Option<ExecutedCall> {
        self.answer_from_progress(call).or_else(|| {
            cancel.is_cancelled().then(|| {
                if self.is_awaiting_approval(call) {
                    let outcome = ToolOutcome::failure(ToolErrorKind::Cancelled, CANCELLED);
                    self.complete_tool(call, outcome, None)
                } else {
                    ExecutedCall::completed(cancelled_tool_result(call))
                }
            })
        })
    }

    /// Whether a previous process stopped while `call` waited for approval.
    /// Its start was published, although its tool did not run.
    fn is_awaiting_approval(&self, call: &ToolCall) -> bool {
        self.round_progress
            .as_ref()
            .is_some_and(|progress| progress.is_awaiting_approval(&call.id))
    }

    /// Settles a call that a previous process already started, without running
    /// it again. A call that never started has no answer here.
    ///
    /// A result that survived was published before it was committed. A lost
    /// one may not have been, so its end is published now.
    fn answer_from_progress(&self, call: &ToolCall) -> Option<ExecutedCall> {
        let progress = self.round_progress.as_ref()?;
        if let Some(result) = progress.result(&call.id) {
            return Some(ExecutedCall::completed(result.clone()));
        }
        if progress.is_pending(&call.id) {
            return Some(ExecutedCall {
                result:       None,
                system_error: None,
            });
        }
        progress.has_started(&call.id).then(|| {
            self.complete_tool(
                call,
                ToolOutcome::failure(ToolErrorKind::Cancelled, RESULT_LOST),
                None,
            )
        })
    }

    /// Settles a call that may not run beside the others of its round.
    fn answer_or_refuse(
        &self,
        call: &ToolCall,
        cancel: &CancellationToken,
        reason: &str,
    ) -> ExecutedCall {
        self.answer_without_running(call, cancel)
            .unwrap_or_else(|| {
                self.start_tool(call);
                let outcome = ToolOutcome::failure(ToolErrorKind::Denied, reason);
                self.complete_tool(call, outcome, None)
            })
    }

    fn start_tool(&self, call: &ToolCall) {
        if let Some(projection) = &self.conversation {
            projection.tool_call_started(call);
        }
        if !self.is_awaiting_approval(call) {
            self.emit(AgentEvent::ToolStarted { call: call.clone() });
        }
    }

    fn complete_tool(
        &self,
        call: &ToolCall,
        outcome: ToolOutcome,
        system_error: Option<crate::ToolSystemError>,
    ) -> ExecutedCall {
        if let ToolOutcome::Pending { metadata } = outcome {
            if let Some(projection) = &self.conversation {
                projection.tool_call_pending(call);
            }
            self.emit(AgentEvent::ToolPending {
                call:     call.clone(),
                metadata: *metadata,
            });
            return ExecutedCall {
                result: None,
                system_error,
            };
        }
        let error_kind = outcome.error_kind();
        let output_stats = outcome.output_stats();
        let metadata = outcome.metadata().clone();
        let result = outcome.into_result(call);
        // Published before it is committed: a successor does not publish the
        // end of a call whose result it holds.
        self.emit(AgentEvent::ToolCompleted {
            result: result.clone(),
            error_kind,
            output_stats,
            metadata,
        });
        if let Some(projection) = &self.conversation {
            projection.tool_call_completed(&result);
        }
        ExecutedCall {
            result: Some(result),
            system_error,
        }
    }

    fn emit(&self, event: AgentEvent) {
        self.events.emit(event);
    }
}

struct ExecutedCall {
    /// `None` while the call is pending.
    result:       Option<ToolResult>,
    system_error: Option<crate::ToolSystemError>,
}

impl ExecutedCall {
    const fn completed(result: ToolResult) -> Self {
        Self {
            result:       Some(result),
            system_error: None,
        }
    }
}

struct ToolRoundExecution {
    /// One entry for each call, `None` while that call is pending.
    results:      Vec<Option<ToolResult>>,
    system_error: Option<crate::ToolSystemError>,
}

impl ToolRoundExecution {
    fn from_calls(calls: Vec<ExecutedCall>) -> Self {
        let mut results = Vec::with_capacity(calls.len());
        let mut system_error = None;
        for call in calls {
            results.push(call.result);
            if system_error.is_none() {
                system_error = call.system_error;
            }
        }
        Self {
            results,
            system_error,
        }
    }
}

enum StreamResult {
    Completed(Box<Response>),
    Interrupted,
}

struct AgentStreamObserver<'a> {
    events: &'a EventHub,
}

impl StreamObserver for AgentStreamObserver<'_> {
    fn first_output(&self, kind: FirstOutputKind) {
        self.emit(AgentEvent::FirstOutput { kind });
    }

    fn text_delta(&self, delta: &str) {
        self.emit(AgentEvent::TextDelta {
            delta: delta.to_owned(),
        });
    }

    fn reasoning_delta(&self, delta: &str) {
        self.emit(AgentEvent::ReasoningDelta {
            delta: delta.to_owned(),
        });
    }

    fn output_replaced(&self) {
        self.emit(AgentEvent::OutputReplaced);
    }

    fn replay(&self, failed_attempt: u32, delay: Duration, error: &LlmError) {
        self.emit(AgentEvent::TurnReplay {
            failed_attempt,
            delay_seconds: delay.as_secs_f64(),
            error: error.data(),
        });
    }
}

impl AgentStreamObserver<'_> {
    fn emit(&self, event: AgentEvent) {
        self.events.emit(event);
    }
}

fn response_message(response: &Response) -> Message {
    Message::new(Role::Assistant, nonempty_content(response.content.clone()))
}

fn tool_results_message(results: &[ToolResult]) -> Message {
    let message = Message::new(
        Role::Tool,
        results.iter().cloned().map(ContentPart::ToolResult),
    );
    match results.first() {
        Some(result) => message.with_tool_call_id(result.tool_call_id.clone()),
        None => message,
    }
}

fn nonempty_content(mut content: Vec<ContentPart>) -> Vec<ContentPart> {
    if content.is_empty() {
        content.push(ContentPart::Text {
            text: String::new(),
        });
    }
    content
}

/// The result of a call that was cancelled before it started.
fn cancelled_tool_result(call: &ToolCall) -> ToolResult {
    ToolOutcome::failure(ToolErrorKind::Cancelled, CANCELLED).into_result(call)
}

/// The calls of the tool round that ends the conversation, and the messages
/// that hold their results.
fn last_round(messages: &[Message]) -> (Vec<ToolCall>, &[Message]) {
    messages
        .iter()
        .rposition(|message| message.role() != Role::Tool)
        .filter(|index| messages[*index].role() == Role::Assistant)
        .map_or((Vec::new(), &[]), |asked| {
            (
                tool_calls(messages[asked].content()),
                &messages[asked + 1..],
            )
        })
}

/// The calls that end the conversation without a result.
fn pending_calls(messages: &[Message]) -> Vec<ToolCall> {
    let (mut calls, results) = last_round(messages);
    let mut answered = HashSet::new();
    for message in results {
        // A result can also be plain text on a message that names its call.
        answered.extend(message.tool_call_id());
        answered.extend(message.content().iter().filter_map(|part| match part {
            ContentPart::ToolResult(result) => Some(result.tool_call_id.as_str()),
            _ => None,
        }));
    }
    calls.retain(|call| !answered.contains(call.id.as_str()));
    calls
}

fn tool_calls(content: &[ContentPart]) -> Vec<ToolCall> {
    content
        .iter()
        .filter_map(|part| match part {
            ContentPart::ToolCall(call) => Some(call.clone()),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::future::pending;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use futures_util::stream;
    use lithos_llm::catalog::{ModelId, ProviderId};
    use lithos_llm::middleware::CallContext;
    use lithos_llm::types::{
        ErrorKind, ResponseStream, RetryClassification, StreamEvent, ToolDefinition,
    };
    use serde_json::json;
    use tokio::sync::Notify;
    use tokio::time::timeout;

    use super::*;
    use crate::tool::ToolError;
    use crate::{ToolDescriptor, ToolId};

    /// How long a test waits for a prompt another task has to unblock.
    const PATIENCE: Duration = Duration::from_secs(5);

    /// A dropped connection, which the client may repeat.
    fn dropped_stream() -> LlmError {
        LlmError::new(ErrorKind::Network, "connection reset").with_retry(RetryClassification::Safe)
    }

    struct ScriptedModel {
        responses: Mutex<VecDeque<Response>>,
        requests:  Option<Arc<Mutex<Vec<Request>>>>,
    }

    impl ScriptedModel {
        fn new(responses: impl IntoIterator<Item = Response>) -> Self {
            Self {
                responses: Mutex::new(responses.into_iter().collect()),
                requests:  None,
            }
        }

        fn recording(
            responses: impl IntoIterator<Item = Response>,
        ) -> (Self, Arc<Mutex<Vec<Request>>>) {
            let requests = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    responses: Mutex::new(responses.into_iter().collect()),
                    requests:  Some(Arc::clone(&requests)),
                },
                requests,
            )
        }
    }

    #[async_trait]
    impl ModelService for ScriptedModel {
        async fn stream(
            &self,
            request: Request,
            _context: CallContext,
        ) -> StdResult<ResponseStream, LlmError> {
            if let Some(requests) = &self.requests {
                requests
                    .lock()
                    .expect("the request lock is healthy")
                    .push(request);
            }
            let response = self
                .responses
                .lock()
                .expect("the script lock is healthy")
                .pop_front()
                .expect("the script has another response");
            Ok(ResponseStream::new(stream::iter([Ok(
                StreamEvent::Ended {
                    response: Box::new(response),
                },
            )])))
        }
    }

    fn response(content: impl IntoIterator<Item = ContentPart>) -> Response {
        Response::new(
            ProviderId::new("test"),
            ModelId::new("model"),
            content.into_iter().collect(),
        )
    }

    fn text_response(text: &str) -> Response {
        response([ContentPart::Text {
            text: text.to_owned(),
        }])
    }

    /// A tool that says when it starts and then waits for the test to release
    /// it or for its round to be cancelled.
    fn parking_tool(reached: Arc<Notify>, release: Arc<Notify>) -> Tool {
        Tool::function(
            "park",
            "Waits for the test",
            json!({"type": "object"}),
            move |context, _arguments| {
                let reached = Arc::clone(&reached);
                let release = Arc::clone(&release);
                async move {
                    reached.notify_one();
                    tokio::select! {
                        () = release.notified() => Ok("released".into()),
                        () = context.cancellation().cancelled() => {
                            Err(ToolError::new("cancelled"))
                        }
                    }
                }
            },
        )
        .expect("the parking tool is valid")
    }

    /// An agent whose first turn calls the parking tool and whose second
    /// answers `steered`, with the notifiers the test drives the tool through.
    fn parking_agent() -> (Agent, Arc<Notify>, Arc<Notify>) {
        let calls_tool = response([ContentPart::ToolCall(ToolCall::function(
            "call_1",
            "park",
            json!({}),
        ))]);
        let reached = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let agent = Agent::builder(
            ScriptedModel::new([calls_tool, text_response("steered")]),
            "test/model",
        )
        .tools([parking_tool(Arc::clone(&reached), Arc::clone(&release))])
        .build()
        .expect("the agent builds");
        (agent, reached, release)
    }

    /// Everything the receiver already holds.
    fn drained(receiver: &mut broadcast::Receiver<AgentEvent>) -> Vec<AgentEvent> {
        let mut events = Vec::new();
        while let Ok(event) = receiver.try_recv() {
            events.push(event);
        }
        events
    }

    /// Where the first event matching `matcher` was published.
    fn position(events: &[AgentEvent], matcher: impl Fn(&AgentEvent) -> bool) -> Option<usize> {
        events.iter().position(matcher)
    }

    struct DynamicTools {
        hidden_executions: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl ToolService for DynamicTools {
        async fn discover(
            &self,
            context: TurnContext<'_>,
        ) -> StdResult<ToolCatalog, crate::ToolSystemError> {
            let names = if context.turn() == 0 {
                ["allowed", "hidden"].as_slice()
            } else {
                ["later"].as_slice()
            };
            Ok(ToolCatalog::new(names.iter().map(|name| {
                ToolDescriptor::new(
                    ToolId::try_new(*name).expect("the test identity is valid"),
                    ToolDefinition::function(*name, *name, json!({})),
                )
            })))
        }

        async fn call(
            &self,
            request: ToolCallRequest,
        ) -> StdResult<ToolOutcome, crate::ToolSystemError> {
            if request.descriptor().id().as_str() == "hidden" {
                self.hidden_executions.fetch_add(1, Ordering::SeqCst);
            }
            Ok(ToolOutcome::success(request.call().name.clone().into()))
        }
    }

    struct HideTool;

    #[async_trait]
    impl ToolMiddleware for HideTool {
        async fn discover(
            &self,
            context: TurnContext<'_>,
            next: crate::ToolDiscoveryNext<'_>,
        ) -> StdResult<ToolCatalog, crate::ToolSystemError> {
            let mut catalog = next.run(context).await?;
            catalog.retain(|tool| tool.id().as_str() != "hidden");
            Ok(catalog)
        }

        async fn call(
            &self,
            request: ToolCallRequest,
            next: crate::ToolCallNext<'_>,
        ) -> StdResult<ToolOutcome, crate::ToolSystemError> {
            if request.descriptor().id().as_str() == "hidden" {
                Ok(ToolOutcome::failure(
                    ToolErrorKind::Denied,
                    "hidden for this turn",
                ))
            } else {
                next.run(request).await
            }
        }
    }

    struct RecordingToolMiddleware {
        trace: Arc<Mutex<Vec<&'static str>>>,
    }

    #[async_trait]
    impl ToolMiddleware for RecordingToolMiddleware {
        async fn call(
            &self,
            request: ToolCallRequest,
            next: crate::ToolCallNext<'_>,
        ) -> StdResult<ToolOutcome, crate::ToolSystemError> {
            self.trace
                .lock()
                .expect("the trace lock is healthy")
                .push("middleware:before");
            let outcome = next.run(request).await;
            self.trace
                .lock()
                .expect("the trace lock is healthy")
                .push("middleware:after");
            outcome
        }
    }

    struct BackgroundBoundary {
        trace: Arc<Mutex<Vec<String>>>,
    }

    struct PreparingLifecycle {
        prepared: AtomicBool,
    }

    #[async_trait]
    impl AgentLifecycle for PreparingLifecycle {
        async fn before_model(
            &self,
            _context: TurnContext<'_>,
            _cancel: &CancellationToken,
        ) -> StdResult<ConversationUpdate, crate::LifecycleError> {
            if self.prepared.swap(true, Ordering::SeqCst) {
                return Ok(ConversationUpdate::unchanged());
            }
            Ok(ConversationUpdate::replace(vec![Message::new(
                Role::User,
                [ContentPart::Text {
                    text: "prepared".to_owned(),
                }],
            )]))
        }
    }

    struct RecordingConversation {
        commits: Arc<Mutex<Vec<String>>>,
    }

    impl ConversationProjection for RecordingConversation {
        fn user_message_committed(&self, message: &Message, _attribution: Option<&Value>) {
            self.commits
                .lock()
                .expect("the commit lock is healthy")
                .push(format!("user:{}", message_text_content(message)));
        }

        fn assistant_message_committed(&self, response: &Response) {
            self.commits
                .lock()
                .expect("the commit lock is healthy")
                .push(format!("assistant:{}", response.text()));
        }

        fn tool_results_committed(
            &self,
            calls: &[ToolCall],
            results: &[ToolResult],
            cancelled: bool,
        ) {
            self.commits
                .lock()
                .expect("the commit lock is healthy")
                .push(format!(
                    "tools:{}:{}:{cancelled}",
                    calls.len(),
                    results.len()
                ));
        }

        fn conversation_replaced(&self, messages: &[Message]) {
            self.commits
                .lock()
                .expect("the commit lock is healthy")
                .push(format!("replace:{}", messages.len()));
        }
    }

    fn message_text_content(message: &Message) -> String {
        message
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    #[async_trait]
    impl AgentLifecycle for BackgroundBoundary {
        async fn before_model(
            &self,
            context: TurnContext<'_>,
            _cancel: &CancellationToken,
        ) -> StdResult<crate::ConversationUpdate, crate::LifecycleError> {
            self.trace
                .lock()
                .expect("the trace lock is healthy")
                .push(format!("before:{}", context.turn()));
            Ok(crate::ConversationUpdate::unchanged())
        }

        async fn after_model(
            &self,
            context: TurnContext<'_>,
            _response: &Response,
            _cancel: &CancellationToken,
        ) -> StdResult<crate::ConversationUpdate, crate::LifecycleError> {
            self.trace
                .lock()
                .expect("the trace lock is healthy")
                .push(format!("after:{}", context.turn()));
            Ok(crate::ConversationUpdate::unchanged())
        }

        async fn after_answer(
            &self,
            context: TurnContext<'_>,
            _response: &Response,
            _cancel: &CancellationToken,
        ) -> StdResult<AfterAnswerAction, crate::LifecycleError> {
            self.trace
                .lock()
                .expect("the trace lock is healthy")
                .push(format!("answer:{}", context.turn()));
            Ok(if context.turn() == 0 {
                AfterAnswerAction::ContinueWith(UserMessage::text("background result"))
            } else {
                AfterAnswerAction::Complete
            })
        }
    }

    #[tokio::test]
    async fn prompt_returns_the_final_response() {
        let mut agent = Agent::builder(ScriptedModel::new([text_response("done")]), "test/model")
            .build()
            .expect("the agent builds");

        let outcome = agent.prompt("work").await.expect("the prompt succeeds");

        assert_eq!(outcome.text(), "done");
        assert_eq!(outcome.turn_count(), 1);
        assert_eq!(outcome.tool_call_count(), 0);
        assert_eq!(agent.messages().len(), 2);
        assert_eq!(agent.state(), AgentState::Idle);
    }

    /// A conversation as a failed model call leaves it: the model asked for a
    /// tool, the tool answered, and the next call never came back.
    fn conversation_paused_on_a_tool_result() -> Vec<Message> {
        vec![
            Message::text(Role::User, "work"),
            Message::new(Role::Assistant, [ContentPart::ToolCall(
                ToolCall::function("call_1", "inspect", json!({})),
            )]),
            Message::new(Role::Tool, [ContentPart::ToolResult(ToolResult {
                tool_call_id: "call_1".to_owned(),
                name:         Some("inspect".to_owned()),
                content:      vec![ContentPart::Text {
                    text: "inspected".to_owned(),
                }],
                is_error:     false,
            })])
            .with_tool_call_id("call_1"),
        ]
    }

    #[tokio::test]
    async fn an_unfinished_prompt_continues_from_its_committed_tool_results() {
        let ran = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&ran);
        let tool = Tool::function(
            "inspect",
            "Inspect",
            json!({"type": "object"}),
            move |_context, _arguments| {
                counted.fetch_add(1, Ordering::SeqCst);
                async { Ok("inspected".into()) }
            },
        )
        .expect("the inspect tool is valid");
        let (model, requests) = ScriptedModel::recording([text_response("finished")]);
        let mut agent = Agent::builder(model, "test/model")
            .tools([tool])
            .messages(conversation_paused_on_a_tool_result())
            .build()
            .expect("the agent builds");
        let mut events = agent.subscribe();

        let outcome = agent
            .continue_prompt()
            .await
            .expect("the continuation succeeds");

        assert_eq!(outcome.text(), "finished");
        assert_eq!(outcome.turn_count(), 1);
        assert_eq!(outcome.tool_call_count(), 0);
        assert_eq!(
            ran.load(Ordering::SeqCst),
            0,
            "the answered call is not run again"
        );
        let requests = requests.lock().expect("the request lock is healthy");
        assert_eq!(requests.len(), 1);
        let roles: Vec<Role> = requests[0].messages().iter().map(Message::role).collect();
        assert_eq!(roles, [Role::User, Role::Assistant, Role::Tool]);
        assert_eq!(agent.messages().len(), 4, "only the answer was committed");
        assert_eq!(agent.messages()[3].role(), Role::Assistant);
        assert_eq!(agent.state(), AgentState::Idle);
        let events = drained(&mut events);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::UserMessage { .. })),
            "no user message was committed: {events:?}"
        );
        assert!(matches!(events.first(), Some(AgentEvent::PromptStarted)));
    }

    /// An agent whose history ends with three calls to `inspect`, the first
    /// completed and the second only started, and the ids of the calls it
    /// runs itself.
    fn agent_with_an_open_round(
        scheduling: ToolScheduling,
        model: ScriptedModel,
    ) -> (Agent, Arc<Mutex<Vec<String>>>) {
        let ran = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&ran);
        let tool = Tool::function(
            "inspect",
            "Inspect",
            json!({"type": "object"}),
            move |context, _arguments| {
                log.lock()
                    .expect("the run lock is healthy")
                    .push(context.tool_call_id().to_owned());
                async { Ok("ran here".into()) }
            },
        )
        .expect("the inspect tool is valid")
        .with_scheduling(scheduling);
        let calls = ["done", "lost", "unstarted"]
            .map(|id| ContentPart::ToolCall(ToolCall::function(id, "inspect", json!({}))));
        let progress = RoundProgress {
            started:           vec!["done".to_owned(), "lost".to_owned()],
            pending:           Vec::new(),
            awaiting_approval: Vec::new(),
            results:           vec![ToolResult {
                tool_call_id: "done".to_owned(),
                name:         Some("inspect".to_owned()),
                content:      vec![ContentPart::Text {
                    text: "ran before".to_owned(),
                }],
                is_error:     false,
            }],
        };
        let agent = Agent::builder(model, "test/model")
            .tools([tool])
            .messages([
                Message::text(Role::User, "work"),
                Message::new(Role::Assistant, calls),
            ])
            .round_progress(progress)
            .build()
            .expect("the agent builds");
        (agent, ran)
    }

    /// The tool results in `message`, as `(call id, text)`.
    fn answers(message: &Message) -> Vec<(&str, &str)> {
        message
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolResult(result) => match result.content.as_slice() {
                    [ContentPart::Text { text }] => {
                        Some((result.tool_call_id.as_str(), text.as_str()))
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn an_open_round_is_finished_before_the_model_is_asked_again() {
        for (scheduling, unstarted) in [
            (ToolScheduling::Concurrent, "ran here"),
            (ToolScheduling::Sequential, "ran here"),
            // The first call holds the round for itself, so its peers are
            // refused here as they were when the round began.
            (
                ToolScheduling::ExclusiveRound,
                "this tool did not run because an exclusive tool must run alone in its round",
            ),
        ] {
            let (model, requests) = ScriptedModel::recording([text_response("finished")]);
            let (mut agent, ran) = agent_with_an_open_round(scheduling, model);
            let mut events = agent.subscribe();

            let outcome = agent
                .continue_prompt()
                .await
                .expect("the continuation succeeds");

            assert_eq!(outcome.text(), "finished");
            let requests = requests.lock().expect("the request lock is healthy");
            let results = requests[0].messages().last().expect("a tool message");
            assert_eq!(
                answers(results),
                [
                    ("done", "ran before"),
                    ("lost", RESULT_LOST),
                    ("unstarted", unstarted)
                ],
                "{scheduling:?}"
            );
            let ran = ran.lock().expect("the run lock is healthy").clone();
            assert!(
                ran.iter().all(|id| id == "unstarted"),
                "{scheduling:?} ran {ran:?}"
            );
            let completed: Vec<_> = drained(&mut events)
                .into_iter()
                .filter_map(|event| match event {
                    AgentEvent::ToolCompleted { result, .. } => Some(result.tool_call_id),
                    _ => None,
                })
                .collect();
            assert_eq!(
                completed,
                ["lost", "unstarted"],
                "the surviving result was published when its call completed"
            );
        }
    }

    #[tokio::test]
    async fn interrupting_an_open_round_is_announced_before_the_prompt_parks() {
        let reached = Arc::new(Notify::new());
        let call = ToolCall::function("call_1", "park", json!({}));
        let mut agent =
            Agent::builder(ScriptedModel::new([text_response("steered")]), "test/model")
                .tools([parking_tool(Arc::clone(&reached), Arc::new(Notify::new()))])
                .messages([
                    Message::text(Role::User, "work"),
                    Message::new(Role::Assistant, [ContentPart::ToolCall(call)]),
                ])
                .round_progress(RoundProgress::default())
                .build()
                .expect("the agent builds");
        let control = agent.control_handle();
        let mut events = agent.subscribe();

        let controller = async {
            reached.notified().await;
            assert!(control.interrupt());
            // Steers only once it is told that the round ended.
            while !matches!(
                events.recv().await.expect("the agent is alive"),
                AgentEvent::TurnInterrupted { .. }
            ) {}
            control.steer("go on");
        };
        let (outcome, ()) = timeout(PATIENCE, async {
            tokio::join!(agent.continue_prompt(), controller)
        })
        .await
        .expect("the interrupt is announced while the prompt is parked");

        assert_eq!(outcome.expect("the prompt succeeds").text(), "steered");
    }

    #[tokio::test]
    async fn cancelling_an_open_round_keeps_the_results_it_had() {
        let (mut agent, ran) =
            agent_with_an_open_round(ToolScheduling::Concurrent, ScriptedModel::new([]));
        let cancel = CancellationToken::new();
        cancel.cancel();

        let outcome = agent.continue_prompt_with_cancellation(&cancel).await;

        assert!(matches!(outcome, Err(AgentError::Aborted)), "{outcome:?}");
        assert_eq!(answers(agent.messages().last().expect("a tool message")), [
            ("done", "ran before"),
            ("lost", RESULT_LOST),
            ("unstarted", CANCELLED)
        ]);
        assert!(ran.lock().expect("the run lock is healthy").is_empty());
    }

    #[tokio::test]
    async fn a_finished_conversation_has_nothing_to_continue() {
        let mut agent = Agent::builder(ScriptedModel::new([text_response("done")]), "test/model")
            .build()
            .expect("the agent builds");
        let empty = agent.continue_prompt().await;
        assert!(
            matches!(empty, Err(AgentError::NothingToContinue)),
            "{empty:?}"
        );

        agent.prompt("work").await.expect("the prompt succeeds");
        let mut events = agent.subscribe();

        let answered = agent.continue_prompt().await;

        assert!(
            matches!(answered, Err(AgentError::NothingToContinue)),
            "{answered:?}"
        );
        assert_eq!(agent.messages().len(), 2, "nothing was committed");
        assert_eq!(agent.state(), AgentState::Idle);
        assert!(drained(&mut events).is_empty(), "no prompt was started");
    }

    #[tokio::test]
    async fn lifecycle_updates_and_conversation_commits_are_explicit() {
        let calls_tool = response([ContentPart::ToolCall(ToolCall::function(
            "call_1",
            "inspect",
            json!({}),
        ))]);
        let (model, requests) = ScriptedModel::recording([calls_tool, text_response("finished")]);
        let tool = Tool::function(
            "inspect",
            "Inspect",
            json!({}),
            |_context, _arguments| async { Ok("done".into()) },
        )
        .expect("the inspect tool is valid");
        let commits = Arc::new(Mutex::new(Vec::new()));
        let mut agent = Agent::builder(model, "test/model")
            .tools([tool])
            .lifecycle(Arc::new(PreparingLifecycle {
                prepared: AtomicBool::new(false),
            }))
            .conversation_projection(Arc::new(RecordingConversation {
                commits: Arc::clone(&commits),
            }))
            .build()
            .expect("the agent builds");

        agent.prompt("original").await.expect("the prompt succeeds");

        let requests = requests.lock().expect("the request lock is healthy");
        assert_eq!(message_text_content(&requests[0].messages()[0]), "prepared");
        assert_eq!(agent.messages().len(), 4);
        assert_eq!(*commits.lock().expect("the commit lock is healthy"), [
            "user:original",
            "replace:1",
            "assistant:",
            "tools:1:1:false",
            "assistant:finished",
        ]);
    }

    #[tokio::test]
    async fn tools_run_until_the_model_answers() {
        let calls_tool = response([ContentPart::ToolCall(ToolCall::function(
            "call_1",
            "inspect",
            json!({"name": "parser"}),
        ))]);
        let tool =
            Tool::function(
                "inspect",
                "Inspect a value",
                json!({"type": "object"}),
                |_context, arguments| async move {
                    Ok(format!("inspected {}", arguments["name"]).into())
                },
            )
            .expect("the inspect tool is valid");
        let mut agent = Agent::builder(
            ScriptedModel::new([calls_tool, text_response("finished")]),
            "test/model",
        )
        .tools([tool])
        .build()
        .expect("the agent builds");

        let outcome = agent.prompt("work").await.expect("the prompt succeeds");

        assert_eq!(outcome.text(), "finished");
        assert_eq!(outcome.turn_count(), 2);
        assert_eq!(outcome.tool_call_count(), 1);
        assert_eq!(agent.messages().len(), 4);
        let tool_message = &agent.messages()[2];
        assert_eq!(tool_message.role(), Role::Tool);
        assert!(matches!(
            &tool_message.content()[0],
            ContentPart::ToolResult(result) if !result.is_error
        ));
    }

    /// A response that asks for the counting tool once.
    fn counting_call(id: &str) -> Response {
        response([ContentPart::ToolCall(ToolCall::function(
            id,
            "count",
            json!({}),
        ))])
    }

    /// A tool that records how many times it ran.
    fn counting_tool(executions: Arc<AtomicUsize>) -> Tool {
        Tool::function(
            "count",
            "Counts its executions",
            json!({"type": "object"}),
            move |_context, _arguments| {
                let executions = Arc::clone(&executions);
                async move {
                    executions.fetch_add(1, Ordering::SeqCst);
                    Ok("counted".into())
                }
            },
        )
        .expect("the counting tool is valid")
    }

    /// The limits `events` report, in order.
    fn limits_reached(events: &[AgentEvent]) -> Vec<PromptLimit> {
        events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::LimitReached { limit } => Some(*limit),
                _ => None,
            })
            .collect()
    }

    /// An agent under `config` that follows `script` on the counting tool,
    /// with the requests it sends and the tool's counter.
    fn recorded_agent(
        config: AgentConfig,
        script: impl IntoIterator<Item = Response>,
    ) -> (Agent, Arc<Mutex<Vec<Request>>>, Arc<AtomicUsize>) {
        let (model, requests) = ScriptedModel::recording(script);
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder(model, "test/model")
            .tools([counting_tool(Arc::clone(&executions))])
            .config(config)
            .build()
            .expect("the agent builds");
        (agent, requests, executions)
    }

    /// The tool choice of every request, in order.
    fn tool_choices(requests: &Mutex<Vec<Request>>) -> Vec<Option<ToolChoice>> {
        requests
            .lock()
            .expect("the request lock is healthy")
            .iter()
            .map(|request| request.tool_choice().cloned())
            .collect()
    }

    /// Checks a prompt that reaches `limit` after `rounds` tool rounds under
    /// `config`: every request but the last may call tools, the last rules them
    /// out and ends with the turn that says why, and its answer completes the
    /// prompt.
    async fn assert_wraps_up(config: AgentConfig, rounds: usize, limit: PromptLimit) {
        let script = (0..rounds)
            .map(|index| counting_call(&format!("call_{index}")))
            .chain([text_response("wrapped up")]);
        let (mut agent, requests, executions) = recorded_agent(config, script);
        let mut events = agent.subscribe();

        let outcome = agent.prompt("work").await.expect("the wrap-up answers");

        assert_eq!(outcome.text(), "wrapped up");
        assert_eq!(outcome.limit(), Some(limit));
        assert_eq!(outcome.turn_count(), rounds + 1);
        assert_eq!(executions.load(Ordering::SeqCst), rounds);
        let mut choices = vec![Some(ToolChoice::Auto); rounds];
        choices.push(Some(ToolChoice::None));
        assert_eq!(tool_choices(&requests), choices);
        let asked = requests
            .lock()
            .expect("the request lock is healthy")
            .last()
            .and_then(|request| request.messages().last().cloned())
            .expect("the wrap-up request carries the conversation");
        assert_eq!(asked.role(), Role::User);
        assert!(
            message_text_content(&asked).contains(&limit.to_string()),
            "the model is told which limit it reached: {asked:?}"
        );
        assert_eq!(limits_reached(&drained(&mut events)), [limit]);
        assert_eq!(agent.state(), AgentState::Idle);
    }

    #[tokio::test]
    async fn a_prompt_out_of_tool_rounds_wraps_up() {
        for max in [0, 1, 3] {
            let config = AgentConfig {
                max_tool_rounds: Some(max),
                ..AgentConfig::default()
            };
            assert_wraps_up(config, max, PromptLimit::ToolRounds { max }).await;
        }
    }

    #[tokio::test]
    async fn a_prompt_out_of_model_turns_wraps_up() {
        for max in [1, 3] {
            let config = AgentConfig {
                max_turns: Some(max),
                ..AgentConfig::default()
            };
            assert_wraps_up(config, max, PromptLimit::ModelTurns { max }).await;
        }
    }

    #[tokio::test]
    async fn an_answer_on_the_last_allowed_turn_is_not_a_wrap_up() {
        let config = AgentConfig {
            max_turns: Some(2),
            max_tool_rounds: Some(2),
            ..AgentConfig::default()
        };
        let (mut agent, requests, _executions) =
            recorded_agent(config, [counting_call("call"), text_response("done")]);

        let outcome = agent.prompt("work").await.expect("the prompt succeeds");

        assert_eq!(outcome.text(), "done");
        assert_eq!(outcome.limit(), None);
        assert_eq!(tool_choices(&requests), [
            Some(ToolChoice::Auto),
            Some(ToolChoice::Auto)
        ]);
    }

    /// A provider may ignore the tool choice. The calls are still answered, so
    /// the next prompt starts from a paired conversation.
    #[tokio::test]
    async fn a_wrap_up_that_asks_for_tools_fails_the_prompt_without_running_them() {
        let config = AgentConfig {
            max_tool_rounds: Some(1),
            ..AgentConfig::default()
        };
        let (mut agent, _requests, executions) = recorded_agent(config, [
            counting_call("call_0"),
            counting_call("call_1"),
            text_response("next"),
        ]);

        let error = agent
            .prompt("work")
            .await
            .expect_err("the model gave no answer");

        assert!(
            matches!(error, AgentError::NoWrapUpAnswer {
                limit: PromptLimit::ToolRounds { max: 1 },
            }),
            "{error:?}"
        );
        assert_eq!(executions.load(Ordering::SeqCst), 1);
        let refused = agent
            .messages()
            .last()
            .expect("the refused turn's results are committed");
        assert!(matches!(
            &refused.content()[0],
            ContentPart::ToolResult(result) if result.is_error && result.tool_call_id == "call_1"
        ));
        agent.prompt("again").await.expect("the agent is reusable");
    }

    #[tokio::test]
    async fn a_wrap_up_without_text_fails_the_prompt() {
        let config = AgentConfig {
            max_turns: Some(1),
            ..AgentConfig::default()
        };
        let (mut agent, _requests, _executions) =
            recorded_agent(config, [counting_call("call"), text_response(" \n")]);

        let error = agent
            .prompt("work")
            .await
            .expect_err("the model gave no answer");

        assert!(
            matches!(error, AgentError::NoWrapUpAnswer {
                limit: PromptLimit::ModelTurns { max: 1 },
            }),
            "{error:?}"
        );
        assert_eq!(agent.state(), AgentState::Idle);
    }

    #[tokio::test]
    async fn input_that_missed_the_wrap_up_waits_for_the_next_prompt() {
        let config = AgentConfig {
            max_turns: Some(1),
            ..AgentConfig::default()
        };
        let (mut agent, _requests, _executions) = recorded_agent(config, [
            counting_call("call"),
            text_response("wrapped up"),
            text_response("second prompt"),
            text_response("the follow-up, on a wrap-up"),
        ]);
        assert!(agent.follow_up("later"));

        let first = agent.prompt("work").await.expect("the wrap-up answers");
        assert_eq!(first.text(), "wrapped up");
        assert_eq!(agent.control_handle().pending_follow_ups(), 1);

        let second = agent.prompt("more").await.expect("the prompt succeeds");
        assert_eq!(second.text(), "the follow-up, on a wrap-up");
        assert_eq!(agent.control_handle().pending_follow_ups(), 0);
    }

    #[tokio::test]
    async fn running_out_of_time_cancels_the_round_and_wraps_up() {
        let (mut agent, reached, _release) = parking_agent();
        let control = agent.control_handle();
        assert!(!control.wrap_up(PromptLimit::WallClock), "nothing runs yet");
        let controller = tokio::spawn(async move {
            reached.notified().await;
            assert!(control.wrap_up(PromptLimit::WallClock));
        });

        let outcome = timeout(PATIENCE, agent.prompt("start"))
            .await
            .expect("the round is cancelled")
            .expect("the wrap-up answers");
        controller.await.expect("the controller finishes");

        assert_eq!(outcome.text(), "steered");
        assert_eq!(outcome.limit(), Some(PromptLimit::WallClock));
        let roles: Vec<_> = agent.messages().iter().map(Message::role).collect();
        assert_eq!(roles, [
            Role::User,
            Role::Assistant,
            Role::Tool,
            Role::User,
            Role::Assistant
        ]);
    }

    #[tokio::test]
    async fn a_limit_leaves_a_parked_prompt_stopped_until_it_is_steered() {
        let (mut agent, reached, _release) = parking_agent();
        let control = agent.control_handle();
        let mut events = agent.subscribe();
        let mut published = agent.subscribe();
        let controller = tokio::spawn(async move {
            reached.notified().await;
            assert!(control.interrupt());
            while !matches!(events.recv().await, Ok(AgentEvent::PromptParked)) {}
            assert!(control.wrap_up(PromptLimit::WallClock));
            assert!(
                timeout(Duration::from_millis(50), events.recv())
                    .await
                    .is_err(),
                "nothing happens until the person says more"
            );
            assert!(control.is_paused());
            assert!(control.steer("be brief"));
        });

        let outcome = timeout(PATIENCE, agent.prompt("start"))
            .await
            .expect("the steer releases the prompt")
            .expect("the wrap-up answers");
        controller.await.expect("the controller finishes");

        assert_eq!(outcome.limit(), Some(PromptLimit::WallClock));
        let published = drained(&mut published);
        let resumed = position(&published, |event| {
            matches!(event, AgentEvent::PromptResumed)
        });
        assert!(resumed.is_some());
        assert!(
            resumed
                < position(&published, |event| matches!(
                    event,
                    AgentEvent::LimitReached { .. }
                ))
        );
        let texts: Vec<_> = agent.messages().iter().map(message_text_content).collect();
        assert_eq!(texts[3], "be brief");
    }

    /// The model has answered and nothing new arrived, so asking it again would
    /// only pay for the same answer twice.
    #[tokio::test]
    async fn running_out_of_time_after_the_answer_keeps_that_answer() {
        let (mut agent, requests, _executions) =
            recorded_agent(AgentConfig::default(), [text_response("done")]);
        let control = agent.control_handle();
        let _lease = control.hold_completion();
        let mut events = agent.subscribe();
        let controller = tokio::spawn(async move {
            while !matches!(events.recv().await, Ok(AgentEvent::AssistantMessage { .. })) {}
            assert!(control.wrap_up(PromptLimit::WallClock));
        });

        let outcome = timeout(PATIENCE, agent.prompt("start"))
            .await
            .expect("the hold does not outlast the time limit")
            .expect("the answer stands");
        controller.await.expect("the controller finishes");

        assert_eq!(outcome.text(), "done");
        assert_eq!(outcome.limit(), None);
        assert_eq!(tool_choices(&requests).len(), 1);
    }

    /// A lifecycle whose `after_answer` stage waits on work that never ends.
    struct EndlessBoundary {
        waiting: Arc<Notify>,
    }

    #[async_trait]
    impl AgentLifecycle for EndlessBoundary {
        async fn after_answer(
            &self,
            _context: TurnContext<'_>,
            _response: &Response,
            _cancel: &CancellationToken,
        ) -> StdResult<AfterAnswerAction, LifecycleError> {
            self.waiting.notify_one();
            pending().await
        }
    }

    #[tokio::test]
    async fn running_out_of_time_ends_the_wait_after_an_answer() {
        let waiting = Arc::new(Notify::new());
        let (model, requests) =
            ScriptedModel::recording([text_response("done"), text_response("steered")]);
        let mut agent = Agent::builder(model, "test/model")
            .lifecycle(Arc::new(EndlessBoundary {
                waiting: Arc::clone(&waiting),
            }))
            .build()
            .expect("the agent builds");
        let control = agent.control_handle();
        let controller = tokio::spawn({
            let waiting = Arc::clone(&waiting);
            let control = control.clone();
            async move {
                waiting.notified().await;
                assert!(control.wrap_up(PromptLimit::WallClock));
            }
        });

        let outcome = timeout(PATIENCE, agent.prompt("start"))
            .await
            .expect("the stage does not outlast the time limit")
            .expect("the answer stands");
        controller.await.expect("the controller finishes");
        assert_eq!(outcome.text(), "done");
        assert_eq!(outcome.limit(), None);
        assert_eq!(tool_choices(&requests).len(), 1);
    }

    /// Steering during the wrap-up request does not cut it short, or each
    /// message would add a request after the limit.
    #[tokio::test]
    async fn steering_during_the_wrap_up_waits_for_the_next_prompt() {
        let (model, requests) = ScriptedModel::recording([
            counting_call("call"),
            text_response("wrapped up"),
            text_response("brief"),
        ]);
        // Projection runs inside the loop, so the steer lands before the
        // wrap-up request opens its stream.
        let control = AgentControlHandle::detached();
        let steering = control.clone();
        let steered = AtomicBool::new(false);
        let mut agent = Agent::builder(model, "test/model")
            .tools([counting_tool(Arc::new(AtomicUsize::new(0)))])
            .config(AgentConfig {
                max_turns: Some(1),
                ..AgentConfig::default()
            })
            .control_handle(control)
            .event_projection(Arc::new(move |event: &AgentEvent| {
                if let AgentEvent::ModelRequestStarted { request, .. } = event
                    && request.tool_choice() == Some(&ToolChoice::None)
                    && !steered.swap(true, Ordering::SeqCst)
                {
                    assert!(steering.steer("be brief"));
                }
            }))
            .build()
            .expect("the agent builds");
        let mut events = agent.subscribe();

        let outcome = timeout(PATIENCE, agent.prompt("work"))
            .await
            .expect("the prompt ends")
            .expect("the wrap-up answers");

        assert_eq!(outcome.text(), "wrapped up");
        assert_eq!(outcome.limit(), Some(PromptLimit::ModelTurns { max: 1 }));
        assert_eq!(limits_reached(&drained(&mut events)).len(), 1);
        assert_eq!(tool_choices(&requests), [
            Some(ToolChoice::Auto),
            Some(ToolChoice::None)
        ]);
        assert_eq!(agent.control_handle().pending_steering(), 1);

        let next = agent.prompt("more").await.expect("the prompt succeeds");
        assert_eq!(next.text(), "brief");
        let texts: Vec<_> = agent.messages().iter().map(message_text_content).collect();
        assert_eq!(texts[texts.len() - 3..], ["more", "be brief", "brief"]);
    }

    #[tokio::test]
    async fn the_budget_starts_over_with_each_prompt() {
        let executions = Arc::new(AtomicUsize::new(0));
        let mut agent = Agent::builder(
            ScriptedModel::new([
                counting_call("call_a"),
                text_response("first"),
                counting_call("call_b"),
                text_response("second"),
            ]),
            "test/model",
        )
        .tools([counting_tool(Arc::clone(&executions))])
        .config(AgentConfig {
            max_tool_rounds: Some(1),
            ..AgentConfig::default()
        })
        .build()
        .expect("the agent builds");

        let first = agent.prompt("one").await.expect("the first prompt fits");
        let second = agent.prompt("two").await.expect("the second prompt fits");

        assert_eq!(first.text(), "first");
        assert_eq!(second.text(), "second");
        assert_eq!(executions.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn without_a_budget_tool_rounds_are_unlimited() {
        let script = (0..12)
            .map(|index| counting_call(&format!("call_{index}")))
            .chain([text_response("done")]);
        let (mut agent, _requests, executions) = recorded_agent(AgentConfig::default(), script);

        let outcome = agent.prompt("work").await.expect("the prompt succeeds");

        assert_eq!(outcome.text(), "done");
        assert_eq!(outcome.tool_call_count(), 12);
        assert_eq!(executions.load(Ordering::SeqCst), 12);
        assert_eq!(outcome.limit(), None);
    }

    #[tokio::test]
    async fn tool_discovery_and_policy_run_for_each_turn() {
        let calls_hidden = response([ContentPart::ToolCall(ToolCall::function(
            "call_1",
            "hidden",
            json!({}),
        ))]);
        let (model, requests) = ScriptedModel::recording([calls_hidden, text_response("finished")]);
        let hidden_executions = Arc::new(AtomicUsize::new(0));
        let mut agent = Agent::builder(model, "test/model")
            .tool_service(Arc::new(DynamicTools {
                hidden_executions: Arc::clone(&hidden_executions),
            }))
            .tool_middleware(Arc::new(HideTool))
            .build()
            .expect("the agent builds");

        agent.prompt("work").await.expect("the prompt succeeds");

        assert_eq!(hidden_executions.load(Ordering::SeqCst), 0);
        let requests = requests.lock().expect("the request lock is healthy");
        let names = |request: &Request| {
            request
                .tools()
                .iter()
                .map(|tool| tool.name.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&requests[0]), ["allowed".to_owned()]);
        assert_eq!(names(&requests[1]), ["later".to_owned()]);
        let ContentPart::ToolResult(result) = &agent.messages()[2].content()[0] else {
            panic!("the denied tool call has a result");
        };
        assert!(result.is_error);
        assert!(matches!(
            &result.content[0],
            ContentPart::Text { text } if text == "hidden for this turn"
        ));
    }

    #[tokio::test]
    async fn tool_middleware_is_inside_kernel_events() {
        let calls_tool = response([ContentPart::ToolCall(ToolCall::function(
            "call_1",
            "inspect",
            json!({}),
        ))]);
        let trace = Arc::new(Mutex::new(Vec::new()));
        let projected = Arc::clone(&trace);
        let projection = Arc::new(move |event: &AgentEvent| {
            let item = match event {
                AgentEvent::ToolStarted { .. } => Some("event:start"),
                AgentEvent::ToolCompleted { .. } => Some("event:complete"),
                _ => None,
            };
            if let Some(item) = item {
                projected
                    .lock()
                    .expect("the trace lock is healthy")
                    .push(item);
            }
        });
        let executed = Arc::clone(&trace);
        let tool = Tool::function(
            "inspect",
            "inspect",
            json!({}),
            move |_context, _arguments| {
                executed
                    .lock()
                    .expect("the trace lock is healthy")
                    .push("tool");
                async { Ok("done".into()) }
            },
        )
        .expect("the test tool is valid");
        let mut agent = Agent::builder(
            ScriptedModel::new([calls_tool, text_response("finished")]),
            "test/model",
        )
        .tools([tool])
        .tool_middleware(Arc::new(RecordingToolMiddleware {
            trace: Arc::clone(&trace),
        }))
        .event_projection(projection)
        .build()
        .expect("the agent builds");

        agent.prompt("work").await.expect("the prompt succeeds");

        assert_eq!(*trace.lock().expect("the trace lock is healthy"), [
            "event:start",
            "middleware:before",
            "tool",
            "middleware:after",
            "event:complete",
        ]);
    }

    /// Clears the history between turns, as compaction does.
    struct Forgetting;

    #[async_trait]
    impl AgentLifecycle for Forgetting {
        async fn before_model(
            &self,
            context: TurnContext<'_>,
            _cancel: &CancellationToken,
        ) -> StdResult<ConversationUpdate, LifecycleError> {
            Ok(if context.turn() == 2 {
                ConversationUpdate::replace(vec![Message::text(Role::User, "summary")])
            } else {
                ConversationUpdate::unchanged()
            })
        }
    }

    #[tokio::test]
    async fn a_repeated_call_identifier_is_replaced_before_anyone_sees_it() {
        let calls = |ids: &[&str]| {
            response(ids.iter().map(|id| {
                ContentPart::ToolCall(ToolCall::function(*id, "count", json!({"from": id})))
            }))
        };
        // `call_1` is taken by the history the agent starts from.
        let (model, requests) = ScriptedModel::recording([
            calls(&["tool-0", "tool-0", "", "call_1"]),
            calls(&["tool-0", "fresh"]),
            calls(&["fresh"]),
            text_response("done"),
        ]);
        let mut agent = Agent::builder(model, "test/model")
            .tools([counting_tool(Arc::default())])
            .messages(conversation_paused_on_a_tool_result())
            .lifecycle(Arc::new(Forgetting))
            .build()
            .expect("the agent builds");
        let mut events = agent.subscribe();

        agent.prompt("work").await.expect("the prompt succeeds");

        let mut committed = Vec::new();
        let mut started = Vec::new();
        let mut completed = Vec::new();
        for event in drained(&mut events) {
            match event {
                AgentEvent::AssistantMessage { response } => {
                    committed.extend(response.content.into_iter().filter_map(|part| match part {
                        ContentPart::ToolCall(call) => Some(call.id),
                        _ => None,
                    }));
                }
                AgentEvent::ToolStarted { call } => started.push(call.id),
                AgentEvent::ToolCompleted { result, .. } => completed.push(result.tool_call_id),
                _ => {}
            }
        }
        assert_eq!(committed.len(), 7);
        assert_eq!(committed[0], "tool-0", "an identifier is kept at first use");
        assert_eq!(committed[5], "fresh");
        let distinct: HashSet<&str> = committed
            .iter()
            .map(String::as_str)
            .chain(["call_1", ""])
            .collect();
        assert_eq!(distinct.len(), 9, "{committed:?}");
        assert_eq!(started, committed);
        assert_eq!(completed, committed);
        for request in requests.lock().expect("the request lock is healthy").iter() {
            validate_context(request.messages()).expect("every call is paired with its result");
        }
    }

    #[tokio::test]
    async fn an_exclusive_tool_runs_alone() {
        let calls_tool = response([
            ContentPart::ToolCall(ToolCall::function("call_1", "question", json!({}))),
            ContentPart::ToolCall(ToolCall::function("call_2", "peer", json!({}))),
        ]);
        let executions = Arc::new(Mutex::new(Vec::new()));
        let question_executions = Arc::clone(&executions);
        let question = Tool::function(
            "question",
            "question",
            json!({}),
            move |_context, _arguments| {
                question_executions
                    .lock()
                    .expect("the execution lock is healthy")
                    .push("question");
                async { Ok("answered".into()) }
            },
        )
        .expect("the question tool is valid")
        .with_scheduling(ToolScheduling::ExclusiveRound);
        let peer_executions = Arc::clone(&executions);
        let peer = Tool::function("peer", "peer", json!({}), move |_context, _arguments| {
            peer_executions
                .lock()
                .expect("the execution lock is healthy")
                .push("peer");
            async { Ok("unexpected".into()) }
        })
        .expect("the peer tool is valid");
        let mut agent = Agent::builder(
            ScriptedModel::new([calls_tool, text_response("finished")]),
            "test/model",
        )
        .tools([question, peer])
        .build()
        .expect("the agent builds");

        let mut events = agent.subscribe();

        agent.prompt("work").await.expect("the prompt succeeds");

        assert_eq!(
            *executions.lock().expect("the execution lock is healthy"),
            ["question"]
        );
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
                ("start", "call_2"),
                ("end", "call_2"),
                ("start", "call_1"),
                ("end", "call_1")
            ]
            .map(|(step, id)| (step, id.to_owned())),
            "the peer is answered before the question runs"
        );
        let ContentPart::ToolResult(result) = &agent.messages()[2].content()[1] else {
            panic!("the peer call has a result");
        };
        assert!(result.is_error);
        assert!(matches!(
            &result.content[0],
            ContentPart::Text { text } if text.contains("exclusive tool")
        ));
    }

    #[tokio::test]
    async fn lifecycle_can_continue_with_a_background_result() {
        let trace = Arc::new(Mutex::new(Vec::new()));
        let mut agent = Agent::builder(
            ScriptedModel::new([text_response("first"), text_response("second")]),
            "test/model",
        )
        .lifecycle(Arc::new(BackgroundBoundary {
            trace: Arc::clone(&trace),
        }))
        .build()
        .expect("the agent builds");

        let outcome = agent.prompt("work").await.expect("the prompt succeeds");

        assert_eq!(outcome.text(), "second");
        assert_eq!(agent.messages().len(), 4);
        assert_eq!(*trace.lock().expect("the trace lock is healthy"), [
            "before:0", "after:0", "answer:0", "before:1", "after:1", "answer:1"
        ]);
    }

    /// Aborts the prompt once, from the stage that runs after the assistant
    /// turn is committed and before its tool calls are answered.
    struct AbortingBoundary {
        control: AgentControlHandle,
        fired:   AtomicBool,
    }

    #[async_trait]
    impl AgentLifecycle for AbortingBoundary {
        async fn after_model(
            &self,
            _context: TurnContext<'_>,
            _response: &Response,
            _cancel: &CancellationToken,
        ) -> StdResult<crate::ConversationUpdate, crate::LifecycleError> {
            if !self.fired.swap(true, Ordering::SeqCst) {
                assert!(self.control.abort(), "a prompt is running to abort");
            }
            Ok(crate::ConversationUpdate::unchanged())
        }
    }

    #[tokio::test]
    async fn an_abort_during_after_model_answers_the_tool_call_as_cancelled() {
        let calls_tool = response([ContentPart::ToolCall(ToolCall::function(
            "call_1",
            "count",
            json!({}),
        ))]);
        let (model, requests) = ScriptedModel::recording([calls_tool, text_response("done")]);
        let executions = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&executions);
        let counting_tool = Tool::function(
            "count",
            "Counts its runs",
            json!({"type": "object"}),
            move |_context, _arguments| {
                let counted = Arc::clone(&counted);
                async move {
                    counted.fetch_add(1, Ordering::SeqCst);
                    Ok("ran".into())
                }
            },
        )
        .expect("the count tool is valid");
        let control = AgentControlHandle::detached();
        let mut agent = Agent::builder(model, "test/model")
            .control_handle(control.clone())
            .tools([counting_tool])
            .lifecycle(Arc::new(AbortingBoundary {
                control,
                fired: AtomicBool::new(false),
            }))
            .build()
            .expect("the agent builds");
        let mut events = agent.subscribe();

        let error = agent
            .prompt("work")
            .await
            .expect_err("the prompt was aborted");

        assert!(matches!(error, AgentError::Aborted), "{error:?}");
        assert_eq!(
            executions.load(Ordering::SeqCst),
            0,
            "a tool the caller stopped before never runs"
        );
        // The abort waits for the turn's calls to be answered, so what it
        // leaves behind is a conversation the next request can carry.
        let messages = agent.messages();
        assert_eq!(messages.len(), 3, "input, tool call, cancelled result");
        assert_eq!(messages[1].role(), Role::Assistant);
        assert_eq!(messages[2].role(), Role::Tool);
        let ContentPart::ToolResult(result) = &messages[2].content()[0] else {
            panic!("the cancelled call has a result");
        };
        assert_eq!(result.tool_call_id, "call_1");
        assert!(result.is_error);
        assert!(matches!(
            &result.content[0],
            ContentPart::Text { text } if text == "Cancelled"
        ));
        let events = drained(&mut events);
        assert!(
            position(&events, |event| matches!(
                event,
                AgentEvent::ToolStarted { .. }
            ))
            .is_none(),
            "a call that never started publishes nothing"
        );
        assert!(
            position(&events, |event| matches!(
                event,
                AgentEvent::TurnInterrupted { .. }
            ))
            .is_none(),
            "an abort is not a round interrupt"
        );
        assert!(position(&events, |event| matches!(event, AgentEvent::PromptAborted)).is_some());
        assert_eq!(agent.state(), AgentState::Idle);

        let outcome = agent
            .prompt("again")
            .await
            .expect("the next prompt succeeds");

        assert_eq!(outcome.text(), "done");
        let requests = requests.lock().expect("the request lock is healthy");
        let roles = requests[1]
            .messages()
            .iter()
            .map(Message::role)
            .collect::<Vec<_>>();
        assert_eq!(
            roles,
            [Role::User, Role::Assistant, Role::Tool, Role::User],
            "the next request carries the paired conversation"
        );
    }

    /// Fails the boundary that runs after the assistant turn is committed.
    struct FailingBoundary;

    #[async_trait]
    impl AgentLifecycle for FailingBoundary {
        async fn after_model(
            &self,
            _context: TurnContext<'_>,
            _response: &Response,
            _cancel: &CancellationToken,
        ) -> StdResult<crate::ConversationUpdate, crate::LifecycleError> {
            Err(crate::LifecycleError::new("the lifecycle failed"))
        }
    }

    #[tokio::test]
    async fn a_failing_after_model_stage_answers_the_tool_call_before_failing_the_prompt() {
        let calls_tool = response([ContentPart::ToolCall(ToolCall::function(
            "call_1",
            "count",
            json!({}),
        ))]);
        let executions = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&executions);
        let counting_tool = Tool::function(
            "count",
            "Counts its runs",
            json!({"type": "object"}),
            move |_context, _arguments| {
                let counted = Arc::clone(&counted);
                async move {
                    counted.fetch_add(1, Ordering::SeqCst);
                    Ok("ran".into())
                }
            },
        )
        .expect("the count tool is valid");
        let mut agent = Agent::builder(ScriptedModel::new([calls_tool]), "test/model")
            .tools([counting_tool])
            .lifecycle(Arc::new(FailingBoundary))
            .build()
            .expect("the agent builds");
        let mut events = agent.subscribe();

        let error = agent
            .prompt("work")
            .await
            .expect_err("the boundary failed the prompt");

        assert!(matches!(error, AgentError::Lifecycle { .. }), "{error:?}");
        assert_eq!(
            executions.load(Ordering::SeqCst),
            0,
            "a failed boundary runs no tool"
        );
        // The failure is reported only after the turn's calls are answered, so
        // the conversation it leaves is one the next request can carry.
        let messages = agent.messages();
        assert_eq!(messages.len(), 3, "input, tool call, cancelled result");
        assert_eq!(messages[1].role(), Role::Assistant);
        assert_eq!(messages[2].role(), Role::Tool);
        let ContentPart::ToolResult(result) = &messages[2].content()[0] else {
            panic!("the cancelled call has a result");
        };
        assert_eq!(result.tool_call_id, "call_1");
        assert!(result.is_error);
        assert!(matches!(
            &result.content[0],
            ContentPart::Text { text } if text == "Cancelled"
        ));
        let events = drained(&mut events);
        assert!(
            position(&events, |event| matches!(
                event,
                AgentEvent::ToolStarted { .. } | AgentEvent::TurnInterrupted { .. }
            ))
            .is_none(),
            "nothing started and nothing was interrupted"
        );
        assert_eq!(agent.state(), AgentState::Idle);
    }

    #[tokio::test]
    async fn invalid_tool_arguments_are_answered_without_running_the_tool() {
        let calls_tool = response([ContentPart::ToolCall(ToolCall::function(
            "call_1",
            "inspect",
            json!({}),
        ))]);
        let executions = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&executions);
        let tool = Tool::function(
            "inspect",
            "Inspect a value",
            json!({
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"]
            }),
            move |_context, _arguments| {
                observed.fetch_add(1, Ordering::SeqCst);
                async { Ok("unexpected".into()) }
            },
        )
        .expect("the inspect tool is valid");
        let mut agent = Agent::builder(
            ScriptedModel::new([calls_tool, text_response("corrected")]),
            "test/model",
        )
        .tools([tool])
        .build()
        .expect("the agent builds");

        agent.prompt("work").await.expect("the prompt succeeds");

        assert_eq!(executions.load(Ordering::SeqCst), 0);
        let ContentPart::ToolResult(result) = &agent.messages()[2].content()[0] else {
            panic!("the tool call has a result");
        };
        let ContentPart::Text { text } = &result.content[0] else {
            panic!("the validation result is text");
        };
        assert!(result.is_error);
        assert!(text.contains("missing required property"));
    }

    #[test]
    fn the_default_turn_replay_waits_seconds_not_milliseconds() {
        // One second, doubling, jittered. Jitter lands each wait between half
        // of the computed delay and the whole of it, so the three replays
        // together outlast a provider blip of a few seconds.
        let config = AgentConfig::default();
        let error = dropped_stream();
        let expected = [
            (1, Duration::from_millis(500), Duration::from_secs(1)),
            (2, Duration::from_secs(1), Duration::from_secs(2)),
            (3, Duration::from_secs(2), Duration::from_secs(4)),
        ];

        for (attempt, floor, ceiling) in expected {
            let delay = config
                .turn_replay
                .next_delay(attempt, &error)
                .unwrap_or_else(|| panic!("attempt {attempt} is replayed"));
            assert!(
                (floor..=ceiling).contains(&delay),
                "attempt {attempt} waited {delay:?}, outside {floor:?}..={ceiling:?}"
            );
        }
        assert!(
            config.turn_replay.next_delay(4, &error).is_none(),
            "the fourth failure spends the budget"
        );
    }

    #[test]
    fn the_default_turn_replay_caps_its_wait_at_a_minute() {
        // The default budget is spent long before the doubling reaches the
        // cap, so a wider budget on the same schedule shows it.
        let policy = AgentConfig::default().turn_replay.max_attempts(u32::MAX);

        let delay = policy
            .next_delay(20, &dropped_stream())
            .expect("a replay is still allowed");
        assert!(
            (Duration::from_secs(30)..=Duration::from_secs(60)).contains(&delay),
            "attempt 20 waited {delay:?}, outside the jittered sixty second cap"
        );
    }

    #[test]
    fn duplicate_tool_names_are_rejected() {
        let make_tool = || {
            Tool::function("same", "same", json!({}), |_context, _arguments| async {
                Ok("ok".into())
            })
            .expect("the test tool is valid")
        };
        let result = Agent::builder(ScriptedModel::new([]), "test/model")
            .tools([make_tool(), make_tool()])
            .build();
        let Err(error) = result else {
            panic!("duplicate names are ambiguous");
        };

        assert!(matches!(
            error,
            AgentBuildError::DuplicateTool { ref name } if name == "same"
        ));
    }

    #[tokio::test]
    async fn an_interrupt_with_steering_queued_delivers_the_steer_without_parking() {
        let (mut agent, reached, _release) = parking_agent();
        let control = agent.control_handle();
        let mut events = agent.subscribe();

        let controller = tokio::spawn(async move {
            reached.notified().await;
            assert!(control.enqueue_steering("change course"));
            assert!(control.interrupt(), "a prompt was running to interrupt");
            assert!(
                !control.is_paused(),
                "queued steering keeps the prompt from parking"
            );
            assert_eq!(control.pending_steering(), 1);
        });

        let outcome = timeout(PATIENCE, agent.prompt("start"))
            .await
            .expect("the queued steer resumes the prompt without a second gesture")
            .expect("the prompt succeeds");
        controller.await.expect("the controller finishes");

        assert_eq!(outcome.text(), "steered");
        assert_eq!(outcome.turn_count(), 2);
        let events = drained(&mut events);
        let interrupted = position(&events, |event| {
            matches!(event, AgentEvent::TurnInterrupted { .. })
        })
        .expect("the round was interrupted");
        let steered = position(&events, |event| {
            matches!(event, AgentEvent::SteeringMessage { .. })
        })
        .expect("the steer was delivered");
        assert!(
            interrupted < steered,
            "the steer opens the turn after the interrupted one"
        );
        assert_eq!(agent.messages().len(), 5);
        assert_eq!(agent.messages()[3].role(), Role::User);
        assert!(!agent.control_handle().is_paused());
    }

    #[tokio::test]
    async fn parking_for_steer_with_steering_queued_does_not_hang_the_prompt() {
        let (mut agent, reached, release) = parking_agent();
        let control = agent.control_handle();
        let mut events = agent.subscribe();

        let controller = tokio::spawn(async move {
            reached.notified().await;
            assert!(control.enqueue_steering("change course"));
            assert!(control.park_for_steer(), "a prompt was running to park");
            assert!(
                !control.is_paused(),
                "queued steering is what a park waits for"
            );
            assert_eq!(control.pending_steering(), 1);
            release.notify_one();
        });

        let outcome = timeout(PATIENCE, agent.prompt("start"))
            .await
            .expect("the queued steer resumes the prompt without a second gesture")
            .expect("the prompt succeeds");
        controller.await.expect("the controller finishes");

        assert_eq!(outcome.text(), "steered");
        assert_eq!(outcome.turn_count(), 2);
        let events = drained(&mut events);
        assert!(
            position(&events, |event| matches!(
                event,
                AgentEvent::TurnInterrupted { .. }
            ))
            .is_none(),
            "a park interrupts nothing"
        );
        assert!(
            position(&events, |event| matches!(
                event,
                AgentEvent::SteeringMessage { .. }
            ))
            .is_some(),
            "the steer was delivered"
        );
        assert_eq!(agent.messages().len(), 5);
        assert!(matches!(
            &agent.messages()[2].content()[0],
            ContentPart::ToolResult(result) if !result.is_error
        ));
        assert!(!agent.control_handle().is_paused());
    }

    #[tokio::test]
    async fn a_bare_interrupt_parks_until_steering_arrives() {
        let (mut agent, reached, _release) = parking_agent();
        let control = agent.control_handle();
        let mut events = agent.subscribe();

        let controller = tokio::spawn(async move {
            reached.notified().await;
            assert!(control.interrupt(), "a prompt was running to interrupt");
            assert!(control.is_paused(), "a bare interrupt parks");
            assert!(control.enqueue_steering("change course"));
            assert!(!control.is_paused(), "the steer releases the park");
        });

        let outcome = timeout(PATIENCE, agent.prompt("start"))
            .await
            .expect("the later steer resumes the parked prompt")
            .expect("the prompt succeeds");
        controller.await.expect("the controller finishes");

        assert_eq!(outcome.text(), "steered");
        let events = drained(&mut events);
        let interrupted = position(&events, |event| {
            matches!(event, AgentEvent::TurnInterrupted { .. })
        })
        .expect("the round was interrupted");
        let steered = position(&events, |event| {
            matches!(event, AgentEvent::SteeringMessage { .. })
        })
        .expect("the steer was delivered");
        assert!(interrupted < steered);
        assert!(!agent.control_handle().is_paused());
    }

    #[tokio::test]
    async fn steer_interrupts_and_delivers_in_one_gesture() {
        let (mut agent, reached, _release) = parking_agent();
        let control = agent.control_handle();
        let mut events = agent.subscribe();

        let controller = tokio::spawn(async move {
            reached.notified().await;
            assert!(control.steer("change course"));
            assert!(!control.is_paused(), "an atomic steer never parks");
            assert_eq!(control.pending_steering(), 1);
        });

        let outcome = timeout(PATIENCE, agent.prompt("start"))
            .await
            .expect("the steer resumes the prompt")
            .expect("the prompt succeeds");
        controller.await.expect("the controller finishes");

        assert_eq!(outcome.text(), "steered");
        assert_eq!(outcome.turn_count(), 2);
        let events = drained(&mut events);
        let interrupted = position(&events, |event| {
            matches!(event, AgentEvent::TurnInterrupted { .. })
        })
        .expect("the round was interrupted");
        let steered = position(&events, |event| {
            matches!(event, AgentEvent::SteeringMessage { .. })
        })
        .expect("the steer was delivered");
        assert!(interrupted < steered);
        assert_eq!(agent.messages().len(), 5);
        assert!(!agent.control_handle().is_paused());
    }

    #[tokio::test]
    async fn follow_up_is_processed_before_the_agent_becomes_idle() {
        let mut agent = Agent::builder(
            ScriptedModel::new([text_response("first"), text_response("second")]),
            "test/model",
        )
        .build()
        .expect("the agent builds");
        assert!(agent.follow_up("next"));

        let outcome = agent.prompt("start").await.expect("the prompt succeeds");

        assert_eq!(outcome.text(), "second");
        assert_eq!(outcome.turn_count(), 2);
        assert_eq!(agent.messages().len(), 4);
    }

    #[tokio::test]
    async fn reset_clears_history_and_queued_input() {
        let mut agent = Agent::builder(ScriptedModel::new([text_response("done")]), "test/model")
            .build()
            .expect("the agent builds");
        assert!(agent.follow_up("later"));
        assert!(agent.steer("change course"));

        assert!(agent.reset());
        let outcome = agent.prompt("start").await.expect("the prompt succeeds");

        assert_eq!(outcome.turn_count(), 1);
        assert_eq!(agent.messages().len(), 2);
    }

    #[tokio::test]
    async fn shutdown_refuses_new_prompts() {
        let mut agent = Agent::builder(ScriptedModel::new([]), "test/model")
            .build()
            .expect("the agent builds");

        assert!(agent.shutdown());
        assert!(!agent.shutdown());
        assert!(matches!(
            agent.prompt("work").await,
            Err(AgentError::Closed)
        ));
    }
}
