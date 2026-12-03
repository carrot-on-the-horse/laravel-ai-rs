//! Queued embeddings, image, audio and transcription generations: PHP's `queue()` on each
//! pending generation, the `GenerateEmbeddings`, `GenerateImage`, `GenerateAudio` and
//! `GenerateTranscription` jobs, and the `Queued*Response` each `queue()` returns.
//!
//! A job stores what the generation needs to run again: its inputs, options and the provider
//! options and headers that were given as values. Options resolved per provider by a closure
//! can't be queued, as in PHP. As with queued agents, `then()` and `catch()` callbacks stay in
//! this process under an id the job stores: they run when the job runs in the process that
//! queued it, such as on the `sync` connection, and not on a worker elsewhere.

use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::sync::Mutex;

use crate::Error;

type ThenCallback<R> = Box<dyn FnOnce(&R) + Send>;
type CatchCallback = Box<dyn FnOnce(&laravel::Error) + Send>;
/// A job id with its `then()` and `catch()` callbacks.
type JobCallbacks<R> = (String, Vec<ThenCallback<R>>, Vec<CatchCallback>);

/// The `then()` and `catch()` callbacks of the jobs queued in this process, by job.
#[doc(hidden)]
pub struct Callbacks<R>(Mutex<Vec<JobCallbacks<R>>>);

impl<R> Callbacks<R> {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    fn with(&self, id: &str, add: impl FnOnce(&mut Vec<ThenCallback<R>>, &mut Vec<CatchCallback>)) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let index = match all.iter().position(|(key, _, _)| key == id) {
            Some(index) => index,
            None => {
                all.push((id.to_string(), Vec::new(), Vec::new()));
                all.len() - 1
            }
        };
        let (_, then, catch) = &mut all[index];
        add(then, catch);
    }

    fn take(&self, id: &str) -> (Vec<ThenCallback<R>>, Vec<CatchCallback>) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match all.iter().position(|(key, _, _)| key == id) {
            Some(index) => {
                let (_, then, catch) = all.swap_remove(index);
                (then, catch)
            }
            None => (Vec::new(), Vec::new()),
        }
    }

    /// PHP's `withCallbacks()`: run the `then` callbacks with the response.
    pub(crate) fn then(&self, id: &str, response: &R) {
        for callback in self.take(id).0 {
            callback(response);
        }
    }

    /// PHP's `failed()`: run the `catch` callbacks with the error.
    pub(crate) fn catch(&self, id: &str, error: &laravel::Error) {
        for callback in self.take(id).1 {
            callback(error);
        }
    }
}

/// A job a [`QueuedGenerationResponse`] dispatches.
pub trait QueuedGenerationJob: Sized + Send + 'static {
    /// What the job's `then()` callbacks receive.
    type Response: 'static;

    #[doc(hidden)]
    fn callbacks() -> &'static Callbacks<Self::Response>;

    #[doc(hidden)]
    fn callback_id(&self) -> &str;

    #[doc(hidden)]
    fn push(self, connection: Option<String>, queue: Option<String>) -> Pin<Box<dyn Future<Output = Result<(), Error>> + Send>>;
}

/// What `queue()` returns (PHP's `QueuedEmbeddingsResponse`, `QueuedImageResponse`, ...): add
/// callbacks and pick the queue, then await it to record the prompt on a fake and dispatch the
/// job.
#[must_use = "a queued generation is dispatched only when awaited"]
pub struct QueuedGenerationResponse<J> {
    job: Result<J, Error>,
    connection: Option<String>,
    queue: Option<String>,
}

impl<J: QueuedGenerationJob> QueuedGenerationResponse<J> {
    pub(crate) fn new(job: Result<J, Error>) -> Self {
        Self { job, connection: None, queue: None }
    }

    /// Run `callback` with the response once the job has run.
    pub fn then(self, callback: impl FnOnce(&J::Response) + Send + 'static) -> Self {
        if let Ok(job) = &self.job {
            J::callbacks().with(job.callback_id(), |then, _| then.push(Box::new(callback)));
        }
        self
    }

    /// Run `callback` with the error when the job fails.
    pub fn catch(self, callback: impl FnOnce(&laravel::Error) + Send + 'static) -> Self {
        if let Ok(job) = &self.job {
            J::callbacks().with(job.callback_id(), |_, catch| catch.push(Box::new(callback)));
        }
        self
    }

    /// Push the job to this queue connection.
    pub fn on_connection(mut self, connection: impl Into<String>) -> Self {
        self.connection = Some(connection.into());
        self
    }

    /// Push the job to this queue.
    pub fn on_queue(mut self, queue: impl Into<String>) -> Self {
        self.queue = Some(queue.into());
        self
    }
}

impl<J: QueuedGenerationJob> IntoFuture for QueuedGenerationResponse<J> {
    type Output = Result<(), Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move { self.job?.push(self.connection, self.queue).await })
    }
}

/// A job that runs a stored generation request, then its callbacks. The request type has
/// `async fn generate(self) -> Result<$response, Error>` and `fn record_if_faked(&self)`.
macro_rules! generation_job {
    ($(#[$doc:meta])* $job:ident, $request:ty, $response:ty, $name:literal) => {
        $(#[$doc])*
        #[derive(laravel::queue::Queueable)]
        pub struct $job {
            request: $request,
            callbacks: String,
        }

        #[laravel::queue::job(name = $name)]
        impl $job {
            /// Run the generation, then the `then` callbacks with its response.
            pub async fn handle(self) -> laravel::Result<()> {
                let response = self.request.generate().await?;
                <$job as $crate::queued_generation::QueuedGenerationJob>::callbacks().then(&self.callbacks, &response);
                Ok(())
            }

            /// Run the `catch` callbacks.
            pub async fn failed(self, error: &laravel::Error) {
                <$job as $crate::queued_generation::QueuedGenerationJob>::callbacks().catch(&self.callbacks, error);
            }
        }

        impl $job {
            pub(crate) fn new(request: $request) -> Self {
                Self { request, callbacks: $crate::support::uuid() }
            }
        }

        impl $crate::queued_generation::QueuedGenerationJob for $job {
            type Response = $response;

            fn callbacks() -> &'static $crate::queued_generation::Callbacks<$response> {
                static CALLBACKS: $crate::queued_generation::Callbacks<$response> = $crate::queued_generation::Callbacks::new();
                &CALLBACKS
            }

            fn callback_id(&self) -> &str {
                &self.callbacks
            }

            fn push(
                self,
                connection: Option<String>,
                queue: Option<String>,
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), $crate::Error>> + Send>> {
                Box::pin(async move {
                    self.request.record_if_faked();
                    let mut dispatch = self.dispatch();
                    if let Some(connection) = connection {
                        dispatch = dispatch.on_connection(connection);
                    }
                    if let Some(queue) = queue {
                        dispatch = dispatch.on_queue(queue);
                    }
                    dispatch.await?;
                    Ok(())
                })
            }
        }
    };
}

pub(crate) use generation_job;
