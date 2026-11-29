//! Chat on this process's own runtime. The request type, request
//! validation, the stream plumbing and the remote (worker) path live in
//! izwi-gateway, which both roles share.

use futures::FutureExt;
use izwi_core::{
    ChatGeneration, ChatGenerationControls, GenerationParams, ModelVariant, WorkloadClass,
};
use tokio::sync::mpsc;

pub use izwi_gateway::app::chat::*;

use crate::api::request_context::{InferenceUsage, UsageCell, UsageOutcome};
use crate::error::ApiError;
use crate::state::AppState;

/// Where a local chat request reports what it used: its request's usage
/// cell, as `route_class`, which the request middleware commits once the
/// response body ends.
#[derive(Clone)]
pub(crate) struct ChatUsage {
    cell: UsageCell,
    route_class: &'static str,
    variant: ModelVariant,
    estimated_units: u64,
}

impl ChatUsage {
    pub(crate) fn new(
        cell: UsageCell,
        route_class: &'static str,
        request: &ChatExecutionRequest,
    ) -> Self {
        Self {
            cell,
            route_class,
            variant: request.variant,
            estimated_units: request.resolved_max_new_tokens() as u64,
        }
    }

    fn record(&self, input: u64, output: u64, outcome: UsageOutcome) {
        self.cell.record(
            InferenceUsage::tokens(self.route_class, self.variant.dir_name(), input, output)
                .with_estimate(Some(self.estimated_units))
                .with_outcome(outcome),
        );
    }

    fn completed(&self, generation: &ChatGeneration) {
        self.record(
            generation.prompt_tokens as u64,
            generation.tokens_generated as u64,
            UsageOutcome::Completed,
        );
    }

    /// A guard for a stream of this request.
    pub(crate) fn stream(self) -> ChatStreamUsage {
        ChatStreamUsage {
            usage: Some(self),
            deltas: 0,
        }
    }
}

/// Reports a local chat stream's usage: on its terminal event, or, when the
/// stream is dropped before one (the client went away), as `cancelled` with
/// the text deltas sent so far as its output units.
pub(crate) struct ChatStreamUsage {
    usage: Option<ChatUsage>,
    deltas: u64,
}

impl ChatStreamUsage {
    /// A guard that reports nothing.
    pub(crate) fn none() -> Self {
        Self {
            usage: None,
            deltas: 0,
        }
    }
}

impl ChatStreamObserver for ChatStreamUsage {
    fn record_delta(&mut self) {
        self.deltas += 1;
    }

    fn record_completion(&mut self, generation: &ChatGeneration) {
        if let Some(usage) = self.usage.take() {
            usage.completed(generation);
        }
    }

    fn record_failure(&mut self) {
        if let Some(usage) = self.usage.take() {
            usage.record(0, self.deltas, UsageOutcome::Failed);
        }
    }
}

impl Drop for ChatStreamUsage {
    fn drop(&mut self) {
        if let Some(usage) = self.usage.take() {
            usage.record(0, self.deltas, UsageOutcome::Cancelled);
        }
    }
}

/// The engine generation parameters of a chat request: its resolved
/// sampling, output budget and controls.
pub(crate) fn chat_generation_params(request: &ChatExecutionRequest) -> GenerationParams {
    GenerationParams::for_chat(
        request.resolved_sampling(),
        request.resolved_max_new_tokens(),
        ChatGenerationControls {
            seed: request.seed,
            stop: request.stop.clone(),
            logprobs: request.requested_logprobs(),
            constrain_json_object: request.response_format_json_object,
            keep_special_tokens: request.skip_special_tokens == Some(false),
        },
    )
}

/// Chat on this process's own runtime, reporting its usage to `.1`.
pub(crate) struct LocalChat(pub(crate) AppState, pub(crate) Option<ChatUsage>);

impl ChatBackend for LocalChat {
    type StreamGuard = ChatStreamUsage;

    async fn generate(self, request: ChatExecutionRequest) -> Result<ChatGeneration, ApiError> {
        generate_chat(&self.0, request, self.1.as_ref()).await
    }

    async fn stream(
        self,
        request: ChatExecutionRequest,
    ) -> Result<(mpsc::Receiver<ChatStreamEvent>, ChatStreamUsage), ApiError> {
        let events = start_chat_stream(self.0, request).await?;
        Ok((
            events,
            self.1
                .map(ChatUsage::stream)
                .unwrap_or_else(ChatStreamUsage::none),
        ))
    }
}

/// Generate a whole chat answer. Once the request is admitted, what it used
/// is reported to `usage`: its tokens, or `failed` with none.
pub async fn generate_chat(
    state: &AppState,
    request: ChatExecutionRequest,
    usage: Option<&ChatUsage>,
) -> Result<ChatGeneration, ApiError> {
    let params = chat_generation_params(&request);
    let chat_config = request.resolved_chat_config();
    let variant = request.variant;
    let messages = request.messages;
    let correlation_id = request.correlation_id;
    let permit = state.admit_request(WorkloadClass::Interactive).await?;

    let generation = state
        .runtime
        .chat_generate_with_runtime_context(
            variant,
            messages,
            params,
            chat_config,
            correlation_id.as_deref(),
            permit.runtime_context(),
        )
        .await
        .map_err(chat_error);
    if let Some(usage) = usage {
        match &generation {
            Ok(generation) => usage.completed(generation),
            Err(_) => usage.record(0, 0, UsageOutcome::Failed),
        }
    }
    generation
}

/// A local chat failure as an API error. An overflow is about the request's
/// `messages`, as the gateway reports it.
fn chat_error(err: izwi_core::Error) -> ApiError {
    let overflow = err.kind() == izwi_core::ErrorKind::ContextLengthExceeded;
    let error = crate::error::core_api_error(err);
    if overflow {
        error.with_param("messages")
    } else {
        error
    }
}

/// Start a chat stream on this process's runtime. The request is admitted
/// first, so a request that cannot run (its prompt does not fit the context,
/// the server is shutting down) fails here, before a streamed response
/// commits to `200`.
pub async fn start_chat_stream(
    state: AppState,
    request: ChatExecutionRequest,
) -> Result<mpsc::Receiver<ChatStreamEvent>, ApiError> {
    start_chat_stream_inner(state, request, (), None).await
}

/// [`start_chat_stream`] retaining `keepalive` until inference has fully
/// unwound and the response consumer has handled the terminal event. This is
/// used by persisted thread chats to keep their per-thread turn lock through
/// cancellation and atomic terminal persistence.
pub async fn start_chat_stream_with_keepalive<K>(
    state: AppState,
    request: ChatExecutionRequest,
    keepalive: K,
) -> Result<(mpsc::Receiver<ChatStreamEvent>, ChatStreamCompletion), ApiError>
where
    K: Send + 'static,
{
    let (completion, completion_rx) = ChatStreamCompletion::channel();
    let events = start_chat_stream_inner(state, request, keepalive, Some(completion_rx)).await?;
    Ok((events, completion))
}

async fn start_chat_stream_inner<K>(
    state: AppState,
    request: ChatExecutionRequest,
    keepalive: K,
    completion_rx: Option<tokio::sync::oneshot::Receiver<()>>,
) -> Result<mpsc::Receiver<ChatStreamEvent>, ApiError>
where
    K: Send + 'static,
{
    let runtime = state.runtime.clone();
    let shutdown = state.stream_shutdown.subscribe();
    let params = chat_generation_params(&request);
    let chat_config = request.resolved_chat_config();
    let permit = state.admit_request_owned(WorkloadClass::Streaming).await?;
    let admitted = runtime
        .admit_streaming_chat(
            request.variant,
            request.messages,
            params,
            chat_config,
            request.correlation_id.as_deref(),
            permit.runtime_context(),
        )
        .await
        .map_err(chat_error)?;

    let (event_tx, event_rx) = mpsc::channel(CHAT_STREAM_CAPACITY);
    let sink = ChatDeltaSink::new(event_tx.clone(), izwi_core::stream_slow_consumer_timeout());
    tokio::spawn(async move {
        async move {
            if event_tx.send(ChatStreamEvent::Started).await.is_err() {
                return;
            }

            let generation = runtime
                .run_admitted_streaming_chat(admitted, {
                    let sink = sink.clone();
                    move |delta: String, logprobs: Vec<izwi_core::engine::TokenLogprob>| {
                        sink.offer(delta, logprobs);
                    }
                })
                .map(|result| result.map_err(chat_error));
            let terminal = resolve_chat_terminal(&sink, generation, Some(shutdown)).await;
            drop(permit);
            if let Some(terminal) = terminal {
                sink.finish(terminal).await;
            }
        }
        .await;

        if let Some(completion_rx) = completion_rx {
            let _ = completion_rx.await;
        }
        drop(keepalive);
    });

    Ok(event_rx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use izwi_core::{ChatMessage, ChatRequestConfig, ChatRole, ModelVariant};
    use izwi_serving_client::WorkerClientError;
    use izwi_serving_protocol::{AttemptId, InvocationRejection, RejectionCode, RequestId};

    #[test]
    fn explicit_overrides_win_over_default_generation_params() {
        let request = ChatExecutionRequest {
            variant: ModelVariant::Gemma34BIt,
            messages: vec![ChatMessage {
                role: ChatRole::User,
                content: "hello".to_string(),
            }],
            max_completion_tokens: None,
            max_tokens: Some(32),
            temperature: Some(0.42),
            top_p: Some(0.73),
            top_k: None,
            repetition_penalty: None,
            presence_penalty: Some(0.25),
            seed: Some(7),
            stop: vec!["END".into()],
            logprobs: None,
            top_logprobs: None,
            response_format_json_object: false,
            skip_special_tokens: None,
            chat_config: ChatRequestConfig::default(),
            correlation_id: None,
        };

        let params = chat_generation_params(&request);
        assert_eq!(params.temperature, 0.42);
        assert_eq!(params.top_p, 0.73);
        assert_eq!(params.top_k, 0);
        assert_eq!(params.presence_penalty, 0.25);
        assert_eq!(params.max_tokens, 32);
        assert_eq!(params.seed, Some(7));
        assert_eq!(params.stop_sequences, ["END"]);
        assert!(params.skip_special_tokens);

        let keep_special = ChatExecutionRequest {
            skip_special_tokens: Some(false),
            ..request
        };
        assert!(!chat_generation_params(&keep_special).skip_special_tokens);
    }

    /// D8 over the wire: a worker's context overflow is the same OpenAI
    /// `context_length_exceeded` 400 the local server returns.
    #[test]
    fn worker_context_overflow_maps_like_the_local_server() {
        let message = "This model's maximum context length is 32 tokens.";
        let remote = map_worker_client_error(WorkerClientError::Rejected {
            rejection: InvocationRejection::new(
                RequestId::new("request-1").unwrap(),
                AttemptId::new("attempt-1").unwrap(),
                RejectionCode::ContextLengthExceeded,
                message,
            ),
        });
        let local = chat_error(izwi_core::Error::ContextLengthExceeded(message.into()));
        assert_eq!(remote.status, local.status);
        assert_eq!(remote.message, local.message);
        assert_eq!(remote.detail, local.detail);
    }
}

/// A chat route's usage reaches the quota hook once, when its response body
/// ends, with how the answer ended.
#[cfg(test)]
mod usage_tests {
    use super::*;
    use crate::api::openai::chat::completions::{complete_chat, prepare_execution_request};
    use crate::api::openai::chat::dto::ChatCompletionRequest;
    use crate::api::request_context::{
        attach_enterprise_request_context_with_hooks, RequestContext,
    };
    use axum::body::Body;
    use axum::extract::Extension;
    use axum::http::Request;
    use axum::response::Response;
    use axum::{middleware, routing::post, Json, Router};
    use izwi_hooks::recording::RecordingHooks;
    use std::time::Duration;
    use tower::Service;

    fn generation() -> ChatGeneration {
        ChatGeneration {
            latency_breakdown: None,
            finish_reason: None,
            text: "Hello".to_string(),
            prompt_tokens: 5,
            tokens_generated: 2,
            generation_time_ms: 1.0,
            cached_prompt_tokens: None,
            logprobs: Vec::new(),
        }
    }

    /// A backend that answers in two deltas: to the end, or
    /// leaving the stream open when `completes` is false.
    struct FakeChat {
        usage: ChatUsage,
        completes: bool,
    }

    impl ChatBackend for FakeChat {
        type StreamGuard = ChatStreamUsage;

        async fn generate(
            self,
            _request: ChatExecutionRequest,
        ) -> Result<ChatGeneration, ApiError> {
            let generation = generation();
            self.usage.completed(&generation);
            Ok(generation)
        }

        async fn stream(
            self,
            _request: ChatExecutionRequest,
        ) -> Result<(mpsc::Receiver<ChatStreamEvent>, ChatStreamUsage), ApiError> {
            let (tx, rx) = mpsc::channel(8);
            let completes = self.completes;
            tokio::spawn(async move {
                let _ = tx.send(ChatStreamEvent::Started).await;
                for text in ["Hel", "zzq"] {
                    let _ = tx
                        .send(ChatStreamEvent::Delta {
                            text: text.to_string(),
                            logprobs: Vec::new(),
                        })
                        .await;
                }
                if completes {
                    let _ = tx
                        .send(ChatStreamEvent::Completed(Box::new(generation())))
                        .await;
                } else {
                    tx.closed().await;
                }
            });
            Ok((rx, self.usage.stream()))
        }
    }

    fn app(completes: bool) -> (Router, RecordingHooks) {
        let recorder = RecordingHooks::new();
        let hooks = recorder.hooks();
        let route = post(
            move |Extension(ctx): Extension<RequestContext>,
                  Json(req): Json<ChatCompletionRequest>| async move {
                let (execution_request, format) = prepare_execution_request(
                    &req,
                    &ctx,
                    crate::api::openai::compat::compatibility_profile(),
                )?;
                let usage = ChatUsage::new(
                    ctx.usage(),
                    izwi_hooks::usage_keys::route_class::CHAT,
                    &execution_request,
                );
                complete_chat(
                    FakeChat { usage, completes },
                    req,
                    execution_request,
                    format,
                    ctx.stream_outcome.clone(),
                )
                .await
            },
        );
        let app = Router::new()
            .route("/v1/chat/completions", route)
            .layer(middleware::from_fn(move |req, next| {
                let hooks = hooks.clone();
                async move {
                    attach_enterprise_request_context_with_hooks(
                        &hooks, None, None, true, req, next,
                    )
                    .await
                }
            }));
        (app, recorder)
    }

    async fn send(app: Router, stream: bool) -> Response {
        let body = serde_json::json!({
            "model": "Qwen3.5-4B",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 32,
            "stream": stream,
        });
        app.clone()
            .as_service::<Body>()
            .call(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    async fn settled(recorder: &RecordingHooks) -> Vec<izwi_hooks::QuotaUsage> {
        recorder.quota_usage_where(|_| true).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        recorder.quota_usages()
    }

    #[tokio::test]
    async fn a_whole_answer_commits_its_tokens_once() {
        let (app, recorder) = app(true);
        let response = send(app, false).await;
        assert!(response.status().is_success());
        let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
        let usages = settled(&recorder).await;
        assert_eq!(usages.len(), 1);
        let usage = &usages[0];
        assert_eq!((usage.input_units, usage.output_units), (5, 2));
        assert_eq!(usage.estimated_units, Some(32));
        assert_eq!(usage.metadata["route_class"], "chat");
        assert_eq!(usage.metadata["model"], "Qwen3.5-4B");
        assert_eq!(usage.metadata["outcome"], "completed");
        assert_eq!(usage.resource.model_id.as_deref(), Some("Qwen3.5-4B"));
    }

    #[tokio::test]
    async fn a_streamed_answer_commits_once_when_its_stream_ends() {
        let (app, recorder) = app(true);
        let response = send(app, true).await;
        let mut body = response.into_body().into_data_stream();
        let _first = futures::StreamExt::next(&mut body).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            recorder.quota_usages().is_empty(),
            "nothing is committed while the stream runs"
        );
        while futures::StreamExt::next(&mut body).await.is_some() {}
        drop(body);
        let usages = settled(&recorder).await;
        assert_eq!(usages.len(), 1);
        assert_eq!((usages[0].input_units, usages[0].output_units), (5, 2));
        assert_eq!(usages[0].metadata["outcome"], "completed");
    }

    #[tokio::test]
    async fn a_stream_the_client_leaves_commits_cancelled_with_what_it_sent() {
        let (app, recorder) = app(false);
        let response = send(app, true).await;
        let mut body = response.into_body().into_data_stream();
        // The role chunk, then the two deltas; the stream then stays open.
        let mut text = String::new();
        while !text.contains("zzq") {
            let frame =
                tokio::time::timeout(Duration::from_secs(5), futures::StreamExt::next(&mut body))
                    .await
                    .expect("the deltas arrive")
                    .expect("a frame")
                    .unwrap();
            text.push_str(&String::from_utf8_lossy(&frame));
        }
        drop(body);
        let usages = settled(&recorder).await;
        assert_eq!(usages.len(), 1);
        assert_eq!(usages[0].metadata["outcome"], "cancelled");
        assert_eq!((usages[0].input_units, usages[0].output_units), (0, 2));
    }
}
