//! PHP's agent step middleware: `PendingStep`, `StepResult`, `HasMiddleware` and `Stop`.
//!
//! A middleware wraps each step of an agent's run. It receives the [`PendingStep`] about to
//! be sent and `next`, and returns the [`StepResult`] of `next` (perhaps with a changed step,
//! or a `then` callback), a [`StepResponse`] of its own to short-circuit the step, or
//! [`StepResult::stop()`] to end the run.
//!
//! ```ignore
//! agent.with_middleware([middleware(|step: PendingStep, next: Next| async move {
//!     next(step.with_model("other-model")).await
//! })])
//! ```

use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, TryStreamExt};
use serde_json::{Map, Value};

use crate::gateway::{SchemaProperties, StepResponse, TextGenerationOptions};
use crate::messages::Message;
use crate::responses::data::{Step, TextUsage};
use crate::streaming::{StepItem, StreamEvent};
use crate::tool::Tool;
use crate::tool_choice::ToolChoice;
use crate::Error;

/// PHP's `PendingStep`: the step a middleware may inspect or change before it is sent.
#[derive(Clone)]
pub struct PendingStep {
    pub number: usize,
    pub is_final_step: bool,
    pub provider: String,
    pub model: String,
    pub instructions: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<Arc<dyn Tool>>,
    pub schema: Option<SchemaProperties>,
    pub options: Option<TextGenerationOptions>,
    /// The steps completed so far in this run.
    pub steps: Vec<Step>,
    /// The usage of the steps completed so far.
    pub usage: TextUsage,
    pub timeout: Option<u64>,
    pub invocation_id: Option<String>,
}

impl std::fmt::Debug for PendingStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingStep")
            .field("number", &self.number)
            .field("is_final_step", &self.is_final_step)
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("messages", &self.messages.len())
            .field("tools", &self.tools.iter().map(|t| t.name()).collect::<Vec<_>>())
            .finish()
    }
}

impl PendingStep {
    pub fn is_first_step(&self) -> bool {
        self.number == 0
    }

    pub fn with_model(self, model: impl Into<String>) -> Self {
        Self { model: model.into(), ..self }
    }

    pub fn with_instructions(self, instructions: Option<String>) -> Self {
        Self { instructions, ..self }
    }

    pub fn with_messages(self, messages: impl IntoIterator<Item = Message>) -> Self {
        Self { messages: messages.into_iter().collect(), ..self }
    }

    pub fn with_tools(self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        Self { tools: tools.into_iter().collect(), ..self }
    }

    /// Keep only the tools with these names.
    pub fn only_tools(self, names: &[&str]) -> Self {
        let tools = self.tools.iter().filter(|t| names.contains(&t.name().as_str())).cloned().collect::<Vec<_>>();
        self.with_tools(tools)
    }

    /// Drop the tools with these names.
    pub fn without_tools(self, names: &[&str]) -> Self {
        let tools = self.tools.iter().filter(|t| !names.contains(&t.name().as_str())).cloned().collect::<Vec<_>>();
        self.with_tools(tools)
    }

    pub fn with_tool_choice(self, tool_choice: Option<ToolChoice>) -> Self {
        let options = self.resolved_options().with_tool_choice(tool_choice);
        Self { options: Some(options), ..self }
    }

    pub fn with_max_tokens(self, max_tokens: Option<u32>) -> Self {
        let options = self.resolved_options().with_max_tokens(max_tokens);
        Self { options: Some(options), ..self }
    }

    /// Merge provider options over the step's own, which in turn override the agent's.
    pub fn with_provider_options(self, provider_options: Map<String, Value>) -> Self {
        let mut merged = self.options.as_ref().and_then(|o| o.provider_options.clone()).unwrap_or_default();
        merged.extend(provider_options);
        let options = self.resolved_options().with_provider_options(Some(merged));
        Self { options: Some(options), ..self }
    }

    fn resolved_options(&self) -> TextGenerationOptions {
        self.options.clone().unwrap_or_default()
    }
}

type ThenCallback = Box<dyn FnOnce(&StepResponse) + Send>;

#[allow(clippy::large_enum_variant)]
enum Source {
    Stopped,
    Response(StepResponse),
    Streamed(BoxStream<'static, Result<StepItem, Error>>),
}

/// PHP's `StepResult`: what `next` returns, whether the step streamed, short-circuited or
/// stopped the run.
pub struct StepResult {
    source: Source,
    buffered: VecDeque<StepItem>,
    response: Option<StepResponse>,
    resolved: bool,
    callbacks: Vec<ThenCallback>,
}

impl std::fmt::Debug for StepResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepResult").field("stopped", &self.stopped()).field("response", &self.response).finish()
    }
}

impl From<StepResponse> for StepResult {
    fn from(response: StepResponse) -> Self {
        Self::new(Source::Response(response))
    }
}

impl StepResult {
    fn new(source: Source) -> Self {
        Self { source, buffered: VecDeque::new(), response: None, resolved: false, callbacks: Vec::new() }
    }

    /// End the run before this step is sent.
    pub fn stop() -> Self {
        Self::new(Source::Stopped)
    }

    pub(crate) fn streamed(items: BoxStream<'static, Result<StepItem, Error>>) -> Self {
        Self::new(Source::Streamed(items))
    }

    pub fn stopped(&self) -> bool {
        matches!(self.source, Source::Stopped)
    }

    pub fn is_streamed(&self) -> bool {
        matches!(self.source, Source::Streamed(_))
    }

    /// Run `callback` with the step's response once it is known: right away for a resolved
    /// step, or after a streamed step has drained. A stopped step never calls it.
    pub fn then(mut self, callback: impl FnOnce(&StepResponse) + Send + 'static) -> Self {
        if !self.resolved {
            self.callbacks.push(Box::new(callback));
        } else if let Some(response) = &self.response {
            callback(response);
        }
        self
    }

    /// The step's response, draining a streamed step (its events are kept and still yielded).
    pub async fn response(&mut self) -> Result<Option<&StepResponse>, Error> {
        self.drain().await?;
        Ok(self.response.as_ref())
    }

    /// The events a streamed step yields, draining it. A step that did not stream has none.
    pub async fn events(&mut self) -> Result<Vec<StreamEvent>, Error> {
        self.drain().await?;
        Ok(self
            .buffered
            .iter()
            .filter_map(|item| match item {
                StepItem::Event(event) => Some(event.clone()),
                _ => None,
            })
            .collect())
    }

    async fn drain(&mut self) -> Result<(), Error> {
        if self.resolved {
            return Ok(());
        }
        let mut response = None;
        match &mut self.source {
            Source::Stopped => {}
            Source::Response(r) => response = Some(r.clone()),
            Source::Streamed(items) => {
                while let Some(item) = items.try_next().await? {
                    match &item {
                        StepItem::Finished(r) => response = r.clone(),
                        StepItem::Unstreamed(r) => response = Some(r.clone()),
                        StepItem::Event(_) => {}
                    }
                    self.buffered.push_back(item);
                }
            }
        }
        self.resolve(response);
        Ok(())
    }

    /// Record the response and run the `then` callbacks.
    pub(crate) fn resolve(&mut self, response: Option<StepResponse>) {
        self.resolved = true;
        self.response = response;
        if let Some(response) = &self.response {
            for callback in self.callbacks.drain(..) {
                callback(response);
            }
        }
    }

    /// The step's items for the streaming loop: buffered ones first, then the rest. A step
    /// answered without streaming becomes one unstreamed item, which the loop narrates.
    pub(crate) fn into_items(mut self) -> (BoxStream<'static, Result<StepItem, Error>>, Self) {
        let buffered: Vec<Result<StepItem, Error>> = self.buffered.drain(..).map(Ok).collect();
        let rest = match std::mem::replace(&mut self.source, Source::Stopped) {
            Source::Streamed(items) if !self.resolved => items,
            Source::Response(response) if !self.resolved => laravel::stream::iter(vec![Ok(StepItem::Unstreamed(response))]).boxed(),
            Source::Response(_) | Source::Streamed(_) => match (&self.response, buffered.is_empty()) {
                // A resolved response with nothing buffered was answered without streaming.
                (Some(response), true) => laravel::stream::iter(vec![Ok(StepItem::Unstreamed(response.clone()))]).boxed(),
                _ => laravel::stream::empty().boxed(),
            },
            Source::Stopped => laravel::stream::empty().boxed(),
        };
        (laravel::stream::iter(buffered).chain(rest).boxed(), self)
    }

    pub(crate) fn is_resolved(&self) -> bool {
        self.resolved
    }

    /// The resolved response, for the generating loop.
    pub(crate) async fn into_response(mut self) -> Result<Option<StepResponse>, Error> {
        self.drain().await?;
        Ok(self.response)
    }
}

/// `next` in a middleware: sends the step on to the inner layers.
pub type Next = Arc<dyn Fn(PendingStep) -> futures_boxed::BoxFuture<Result<StepResult, Error>> + Send + Sync>;

pub(crate) mod futures_boxed {
    pub type BoxFuture<T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send>>;
}

/// PHP's middleware contract: a class with `handle(PendingStep $step, Closure $next)`.
pub trait StepMiddleware: Send + Sync + 'static {
    fn handle(&self, step: PendingStep, next: Next) -> futures_boxed::BoxFuture<Result<StepResult, Error>>;
}

/// A middleware from an async closure taking the step and `next`, returning a
/// [`StepResult`] or a [`StepResponse`].
pub fn middleware<F, Fut, R>(handle: F) -> Arc<dyn StepMiddleware>
where
    F: Fn(PendingStep, Next) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<R, Error>> + Send + 'static,
    R: Into<StepResult>,
{
    struct ClosureMiddleware<F>(F);

    impl<F, Fut, R> StepMiddleware for ClosureMiddleware<F>
    where
        F: Fn(PendingStep, Next) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<R, Error>> + Send + 'static,
        R: Into<StepResult>,
    {
        fn handle(&self, step: PendingStep, next: Next) -> futures_boxed::BoxFuture<Result<StepResult, Error>> {
            let future = (self.0)(step, next);
            Box::pin(async move { future.await.map(Into::into) })
        }
    }

    Arc::new(ClosureMiddleware(handle))
}

/// Wrap `run` in the middleware, outermost first.
pub(crate) fn pipeline(middleware: &[Arc<dyn StepMiddleware>], run: Next) -> Next {
    let mut next = run;
    for pipe in middleware.iter().rev() {
        let pipe = pipe.clone();
        let inner = next.clone();
        next = Arc::new(move |step: PendingStep| pipe.handle(step, inner.clone()));
    }
    next
}

/// When [`Stop`] ends the run: always, never, or by a check of the step.
pub enum StopCondition {
    Fixed(bool),
    Check(Arc<dyn Fn(&PendingStep) -> bool + Send + Sync>),
}

impl From<bool> for StopCondition {
    fn from(stop: bool) -> Self {
        StopCondition::Fixed(stop)
    }
}

impl<F: Fn(&PendingStep) -> bool + Send + Sync + 'static> From<F> for StopCondition {
    fn from(check: F) -> Self {
        StopCondition::Check(Arc::new(check))
    }
}

impl StopCondition {
    fn holds(&self, step: &PendingStep) -> bool {
        match self {
            StopCondition::Fixed(stop) => *stop,
            StopCondition::Check(check) => check(step),
        }
    }
}

/// PHP's `Laravel\Ai\Middleware\Stop`: end the run before a step is sent.
pub struct Stop {
    condition: StopCondition,
    negate: bool,
}

impl Stop {
    pub fn when(condition: impl Into<StopCondition>) -> Arc<dyn StepMiddleware> {
        Arc::new(Stop { condition: condition.into(), negate: false })
    }

    pub fn unless(condition: impl Into<StopCondition>) -> Arc<dyn StepMiddleware> {
        Arc::new(Stop { condition: condition.into(), negate: true })
    }
}

impl StepMiddleware for Stop {
    fn handle(&self, step: PendingStep, next: Next) -> futures_boxed::BoxFuture<Result<StepResult, Error>> {
        if self.condition.holds(&step) != self.negate {
            return Box::pin(async { Ok(StepResult::stop()) });
        }
        next(step)
    }
}
