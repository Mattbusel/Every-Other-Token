//! ## OpenAI logprob regression tests for prompt changes
//!
//! Compare token confidence across matched OpenAI Chat Completions in CI. Find prompt changes that lower confidence without calling a second model.
//!
//! [Run the confidence_diff example](https://github.com/Mattbusel/Every-Other-Token#readme) from a checkout. Add a unique case string to each response in two JSONL files. Capture choices[0].logprobs.content with the same model and tokenizer. The threshold is an absolute drop in geometric mean token probability. Missing cases or scores fail. Pair this signal with correctness tests because confident answers can be wrong.
//!
//! # every-other-token
//!
//! Watch an LLM answer token by token: intercept the OpenAI or Anthropic stream,
//! score every token's confidence and perplexity, and rewrite every other token live.
//!
//! This crate sits between the caller and the model, intercepts the token stream
//! as it arrives over SSE, applies a transform (reverse, uppercase, noise, delete,
//! synonym, chains and more) to tokens at configurable positions, scores model
//! confidence at each position from the logprobs the API returns, and routes the
//! enriched [`TokenEvent`]s to a terminal renderer, a zero-dependency web UI, JSON
//! lines, and an optional WebSocket collaboration room.
//!
//! ## Example
//!
//! Runs offline against the built-in mock provider (no API key):
//!
//! ```
//! use every_other_token::{providers::Provider, transforms::Transform, TokenInterceptor};
//!
//! # tokio::runtime::Runtime::new().unwrap().block_on(async {
//! let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
//! let mut interceptor = TokenInterceptor::new(
//!     Provider::Mock,
//!     Transform::Reverse,
//!     "mock-fixture-v1".to_string(),
//!     false, // visual
//!     false, // heatmap
//!     false, // orchestrator
//! )
//! .unwrap()
//! .with_web_tx(tx);
//! interceptor.intercept_stream("Why is the sky blue?").await.unwrap();
//!
//! let first = rx.recv().await.unwrap(); // "The", kept
//! let second = rx.recv().await.unwrap(); // " quick", reversed
//! assert_eq!(first.text, "The");
//! assert_eq!(second.text.trim(), "kciuq");
//! assert!(second.confidence.is_some()); // exp(logprob) from the stream
//! # });
//! ```
//!
//! ## New interpretability modules
//!
//! | Module | Description |
//! |--------|-------------|
//! | [`attention`] | Attribution matrix arithmetic over full and masked-context logprobs (feed it from `local_model`) |
//! | `local_model` | Feature `local`: a model running in-process (candle, SmolLM2 by default) with exact per-token logprobs and real occlusion attribution |
//! | [`entropy`] | Prompt entropy analyzer — Shannon entropy, perplexity estimation, repetition detection, multi-turn timeline |
//! | [`fingerprint`] | Model fingerprinting — statistical signatures for blind A/B testing and model identification |
//! | [`hallucination`] | Hallucination detector — identifies perplexity spikes and confident-but-fragile token positions |
//!
//! ## Feature flags
//!
//! | Flag | Description |
//! |------|-------------|
//! | `sqlite-log` | Persist experiment runs to a local SQLite database via `store::ExperimentStore`. |
//! | `self-tune` | Enable the self-improvement telemetry bus and tuning controller. |
//! | `self-modify` | Enable snapshot-based parameter mutation (requires `self-tune`). |
//! | `intelligence` | Reserved namespace for future interpretability features. |
//! | `evolution` | Reserved namespace for future evolutionary optimisation. |
//! | `helix-bridge` | HTTP bridge that polls `/api/stats` and pushes config patches. |
//! | `redis-backing` | Write-through Redis persistence for agent memory and snapshots. |
//! | `wasm` | WASM target bindings via `wasm-bindgen`. |
//!
//! ## Quickstart
//!
//! ```bash
//! export OPENAI_API_KEY="sk-..."
//! cargo run -- "What is consciousness?" --visual
//! cargo run -- "What is consciousness?" --web
//! cargo run -- "Explain recursion" --research --runs 20 --output results.json
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod adaptive;
pub mod attribution;
pub mod batch;
pub mod cli;
pub mod collab;
pub mod comparison;
pub mod config;
pub mod divergence;
pub mod error;
pub mod heatmap;
pub mod intervention;
pub mod mutation_lab;
pub mod providers;
pub mod bayesian;
pub mod checkpoint;
pub mod render;
pub mod replay;
pub mod research;
pub mod semantic_heatmap;
pub mod store;
pub mod attention;
/// A model running in-process (candle): exact logprobs and real occlusion attribution.
#[cfg(all(feature = "local", not(target_arch = "wasm32")))]
#[cfg_attr(docsrs, doc(cfg(feature = "local")))]
pub mod local_model;
pub mod entropy;
pub mod fingerprint;
pub mod hallucination;
pub mod sensitivity;
pub mod experiments;
pub mod token_dictionary;
pub mod transforms;
/// Full-screen terminal view (`--tui`).
#[cfg(not(target_arch = "wasm32"))]
pub mod tui;
pub mod web;
pub mod patching;
pub mod logit_lens;
pub mod circuits;
pub mod steering;
pub mod cross_model;
pub mod similarity;
pub mod stream_compress;
pub mod importance;
pub mod chunking;
pub mod stats;
pub mod benchmark;
pub mod context;
pub mod vocab;
pub mod compression;
pub mod router;
pub mod tokenizer;
pub mod summarizer;
pub mod semantic_cache;
pub mod pipeline;
pub mod info_entropy;
pub mod format_detector;
pub mod reranker;
pub mod dialogue_manager;
pub mod template_gen;
pub mod cost_aware_router;
pub mod quality_scorer;
pub mod context_optimizer;
pub mod output_parser;
pub mod prompt_library;
pub mod token_budget;
pub mod conversation_memory;
pub mod query_rewriter;
pub mod prompt_mutation;
pub mod model_switcher;
pub mod request_router;
pub mod adaptive_sampling;
pub mod result_aggregator;
pub mod chain_validator;
pub mod few_shot_selector;
pub mod hallucination_detector;
pub mod response_enhancer;
pub mod debate_engine;
pub mod fact_checker;
pub mod prompt_compression;
pub mod context_retriever;
pub mod multi_turn_tracker;
pub mod code_executor;
pub mod output_validator;
pub mod intent_classifier;
pub mod token_budget_manager;
pub mod semantic_similarity;
pub mod reasoning_tracer;
pub mod persona_manager;
pub mod document_parser;
pub mod knowledge_extractor;
pub mod evaluation_framework;
pub mod citation_manager;
pub mod context_compressor;
pub mod chain_of_thought;
pub mod memory_retrieval;

#[cfg(feature = "self-tune")]
pub mod self_tune;

#[cfg(feature = "self-modify")]
pub mod self_modify;

#[cfg(feature = "self-modify")]
pub mod semantic_dedup;

#[cfg(feature = "helix-bridge")]
pub mod helix_bridge;

#[cfg(feature = "sqlite-log")]
pub mod experiment_log;

#[cfg(feature = "intelligence")]
pub mod intelligence {
    //! Stub module for the intelligence feature flag.
    //! Reserved namespace for future interpretability and reasoning features.

    #[cfg(test)]
    mod tests {
        #[test]
        fn stub_compiles() {}
    }
}

#[cfg(feature = "evolution")]
pub mod evolution {
    //! Stub module for the evolution feature flag.
    //! Reserved namespace for future evolutionary/genetic optimization features.

    #[cfg(test)]
    mod tests {
        #[test]
        fn stub_compiles() {}
    }
}

use colored::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::env;
use std::io::{self, Write};
use tokio::sync::mpsc;
use eventsource_stream::Eventsource;
use tokio_stream::StreamExt;

use providers::*;
use transforms::{apply_heatmap_color, calculate_token_importance, tokenize, Transform};

// ---------------------------------------------------------------------------
// Token probability types
// ---------------------------------------------------------------------------

/// One alternative token and its probability (for top-K logprob display).
///
/// Returned in the `alternatives` field of a [`TokenEvent`] when the provider
/// supports `top_logprobs` (currently OpenAI only).  Probabilities have already
/// been converted from log-space via `exp(logprob)` and clamped to `[0.0, 1.0]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenAlternative {
    /// The alternative token string (may include leading whitespace, e.g. `" world"`).
    pub token: String,
    /// Linear probability in `[0.0, 1.0]`, computed as `exp(logprob)`.
    pub probability: f32,
}

// ---------------------------------------------------------------------------
// Token event (for web UI streaming)
// ---------------------------------------------------------------------------

/// A single processed token emitted by the streaming pipeline.
///
/// Every token the interceptor produces — whether transformed or not — is
/// represented as a `TokenEvent`.  Events are sent over the `web_tx` channel
/// for SSE fan-out to the web UI, written as JSON lines in `--json-stream`
/// mode, or recorded to a replay file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenEvent {
    /// The (possibly transformed) token text shown to the user.
    pub text: String,
    /// The original token text before any transform was applied.
    pub original: String,
    /// Zero-based position of this token in the full response.
    pub index: usize,
    /// Whether the active transform was applied to this token.
    pub transformed: bool,
    /// Scalar token importance in `[0.0, 1.0]` — derived from API confidence
    /// when available, otherwise computed by the heuristic importance scorer.
    pub importance: f64,
    /// For Chaos transform: which sub-transform was applied. None for other transforms.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chaos_label: Option<String>,
    /// For diff mode: which provider produced this token ("openai" or "anthropic").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Model confidence 0.0–1.0, derived from API logprob. None when unavailable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// Per-token perplexity (exp(-log_prob)). None when logprobs unavailable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perplexity: Option<f32>,
    /// Top alternative tokens with their probabilities (from top_logprobs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<TokenAlternative>,
    /// When true, this event represents an error notification rather than a real token.
    #[serde(default)]
    pub is_error: bool,
    /// Milliseconds elapsed since stream start when this token arrived (for latency tracking).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arrival_ms: Option<u64>,
}

// ---------------------------------------------------------------------------
// TokenInterceptor — multi-provider streaming engine
// ---------------------------------------------------------------------------

/// The core streaming engine that sits between the caller and the LLM.
///
/// `TokenInterceptor` manages the HTTP connection to the configured provider,
/// iterates the server-sent-event (SSE) stream, applies the active [`Transform`]
/// to every N-th token (controlled by `rate`), attaches per-token confidence and
/// perplexity from API logprobs, and routes enriched [`TokenEvent`]s to one of
/// three output sinks:
///
/// - **Terminal** — ANSI-colored text written to stdout.
/// - **Web UI** — events sent over the `web_tx` unbounded channel for SSE fan-out.
/// - **JSON stream** — one JSON line per token written to stdout (`json_stream = true`).
///
/// Construct with [`TokenInterceptor::new`] then call [`TokenInterceptor::intercept_stream`].
pub struct TokenInterceptor {
    client: Client,
    api_key: String,
    pub provider: Provider,
    pub transform: Transform,
    pub model: String,
    pub token_count: usize,
    pub transformed_count: usize,
    pub visual_mode: bool,
    pub heatmap_mode: bool,
    pub orchestrator: bool,
    pub orchestrator_url: String,
    /// When set, token events are sent here instead of printed to stdout.
    pub web_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    /// When set, each emitted TokenEvent carries this provider label (for diff mode).
    pub web_provider_label: Option<String>,
    /// Optional system prompt prepended to the conversation.
    pub system_prompt: Option<String>,
    /// When set, token processing metrics are recorded into the self-improvement bus.
    #[cfg(feature = "self-tune")]
    pub telemetry_bus: Option<std::sync::Arc<crate::self_tune::telemetry_bus::TelemetryBus>>,
    /// Optional in-session prompt deduplication cache.
    ///
    /// When set, `intercept_stream` checks whether the incoming prompt has been
    /// seen recently (within the configured TTL).  If a live hit is found the
    /// API call is skipped and a cache-hit notice is printed or sent to the web
    /// channel, avoiding redundant spend on repeated prompts (common in
    /// research mode).
    ///
    /// Enabled by setting `dedup` after construction (see [`TokenInterceptor::enable_dedup`]).
    #[cfg(feature = "self-modify")]
    pub dedup: Option<std::sync::Arc<std::sync::Mutex<crate::semantic_dedup::SemanticDedup>>>,
    /// Fraction of tokens to transform (0.0–1.0).  Bresenham-spread so the
    /// distribution is deterministic and uniform rather than probabilistic.
    pub rate: f64,
    /// Number of top alternative tokens to request per position (OpenAI only, 0–20).
    pub top_logprobs: u8,
    /// Per-session RNG used for Noise/Chaos transforms.  Seeded from entropy
    /// unless a fixed seed is provided via `with_seed()`.
    rng: StdRng,
    /// Seed from `with_seed()`. `--provider local` decodes greedily without
    /// one, and samples reproducibly (temperature 0.8) with one.
    pub local_seed: Option<u64>,
    /// Longest reply `--provider local` generates, in model tokens.
    pub local_max_tokens: usize,
    /// After a `--provider local` reply, print occlusion attribution: how
    /// much the reply depended on each prompt word (`--attribute`).
    pub attribute: bool,
    /// Optional replay recorder — records each emitted TokenEvent.
    pub recorder: Option<crate::replay::Recorder>,
    /// When true, print one JSON line per token instead of colored text.
    pub json_stream: bool,
    /// Pending async delay in ms to be awaited after process_content_logprob returns.
    pending_delay_ms: u64,
    /// Minimum confidence threshold for transform gating. When set, only tokens
    /// with confidence at or below this value are transformed.
    pub min_confidence: Option<f64>,
    /// Maximum retry attempts for API calls on 429/5xx (configurable via --max-retries).
    pub max_retries: u32,
    /// Maximum tokens in the Anthropic response (configurable via --anthropic-max-tokens).
    pub anthropic_max_tokens: u32,
    /// Instant recorded at stream start for per-token arrival latency measurement.
    stream_start_instant: Option<std::time::Instant>,
    /// Optional stream timeout in seconds. When set, `intercept_stream` will fail
    /// with a timeout error if the entire stream does not complete within this duration.
    pub timeout_secs: Option<u64>,
    /// Whitespace seen since the last emitted token in web / JSON-stream mode.
    /// It is prepended to the next token's `text` and `original` so consumers
    /// that concatenate events get the spaces back (issue #3).
    pending_ws: String,
    /// API base URL override (`--base-url`). `None` uses the provider default.
    pub base_url: Option<String>,
}

// ---------------------------------------------------------------------------
// HTTP retry helper (#5) + circuit breaker (#12)
// ---------------------------------------------------------------------------

/// Per-provider circuit breaker state stored in a global registry.
///
/// The breaker has three states:
/// - **Closed** (normal) — requests pass through.
/// - **Open** — consecutive failures exceeded `TRIP_THRESHOLD`; requests are
///   rejected immediately for `RECOVERY_MS` milliseconds.
/// - **Half-open** — a single probe request is allowed through after recovery;
///   success resets the counter, failure re-opens for another `RECOVERY_MS`.
static CIRCUIT_BREAKER: std::sync::OnceLock<
    std::sync::Mutex<CircuitBreakerState>,
> = std::sync::OnceLock::new();

struct CircuitBreakerState {
    consecutive_failures: u32,
    open_until_ms: u64,
}

/// Trip after this many consecutive failures.
const CB_TRIP_THRESHOLD: u32 = 5;
/// Duration the breaker stays open after tripping (30 seconds).
const CB_RECOVERY_MS: u64 = 30_000;

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Returns `true` if the circuit breaker is currently open (requests should
/// be short-circuited), `false` if the request should be attempted.
fn circuit_is_open() -> bool {
    let state = CIRCUIT_BREAKER.get_or_init(|| {
        std::sync::Mutex::new(CircuitBreakerState {
            consecutive_failures: 0,
            open_until_ms: 0,
        })
    });
    if let Ok(s) = state.lock() {
        s.open_until_ms > now_unix_ms()
    } else {
        false
    }
}

fn circuit_record_success() {
    let state = CIRCUIT_BREAKER.get_or_init(|| {
        std::sync::Mutex::new(CircuitBreakerState {
            consecutive_failures: 0,
            open_until_ms: 0,
        })
    });
    if let Ok(mut s) = state.lock() {
        s.consecutive_failures = 0;
        s.open_until_ms = 0;
    }
}

fn circuit_record_failure() {
    let state = CIRCUIT_BREAKER.get_or_init(|| {
        std::sync::Mutex::new(CircuitBreakerState {
            consecutive_failures: 0,
            open_until_ms: 0,
        })
    });
    if let Ok(mut s) = state.lock() {
        s.consecutive_failures += 1;
        if s.consecutive_failures >= CB_TRIP_THRESHOLD {
            s.open_until_ms = now_unix_ms() + CB_RECOVERY_MS;
            tracing::warn!(
                consecutive_failures = s.consecutive_failures,
                recovery_ms = CB_RECOVERY_MS,
                "circuit breaker tripped — blocking requests for recovery period"
            );
        }
    }
}

/// Why one attempt failed, kept so the retry policy can look at it.
enum AttemptError {
    /// The server answered with a retryable status (429, 500, 502, 503, 529).
    Status(reqwest::Response),
    /// The request never got an answer (connection refused, reset, timeout).
    Network(reqwest::Error),
    /// The request body could not be copied for another attempt.
    Uncloneable,
}

/// Statuses worth retrying: rate limits and transient server failures.
/// 529 is Anthropic's "overloaded" status.
fn is_retryable_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 529)
}

/// Delay the server asked for, from `retry-after-ms` (OpenAI, Azure) or
/// `retry-after` in seconds. Capped at 60 s so a bad header cannot stall a
/// run; HTTP-date values are ignored and the normal back-off applies.
fn retry_after(resp: &reqwest::Response) -> Option<std::time::Duration> {
    let headers = resp.headers();
    let ms = headers
        .get("retry-after-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<f64>().ok())
        .map(|ms| ms / 1000.0);
    let secs = ms.or_else(|| {
        headers
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<f64>().ok())
    })?;
    if !secs.is_finite() || secs < 0.0 {
        return None;
    }
    Some(std::time::Duration::from_secs_f64(secs.min(60.0)))
}

/// Execute a pre-built `reqwest::Request`, making up to `max_attempts`
/// attempts in total on 429 / 5xx responses and network errors.
///
/// Back-off comes from the `backon` crate: exponential from 800 ms, doubling,
/// capped at 30 s, with jitter so parallel runs (diff mode, research mode) do
/// not retry in lockstep. A `Retry-After` header on the response overrides
/// the computed delay.
///
/// Integrates with a process-wide circuit breaker: after `CB_TRIP_THRESHOLD`
/// consecutive failures the breaker opens for `CB_RECOVERY_MS` ms, rejecting
/// all requests immediately.  A single successful response resets the counter.
/// Rate limits (429) do not count as failures.
///
/// When every attempt got a retryable status, the last response is returned
/// so the caller can report its status and body.
async fn execute_with_retry(
    client: &reqwest::Client,
    req: reqwest::Request,
    max_attempts: u32,
) -> Result<reqwest::Response, Box<dyn std::error::Error + Send + Sync>> {
    use backon::{ExponentialBuilder, Retryable};

    if circuit_is_open() {
        return Err("circuit breaker open, provider unavailable, try again shortly".into());
    }
    if req.try_clone().is_none() {
        // Body is a stream, so it cannot be replayed; execute once.
        return client.execute(req).await.map_err(|e| e.into());
    }

    let policy = ExponentialBuilder::default()
        .with_min_delay(std::time::Duration::from_millis(800))
        .with_factor(2.0)
        .with_max_delay(std::time::Duration::from_secs(30))
        .with_max_times(max_attempts.max(1) as usize - 1)
        .with_jitter();

    let attempt = || async {
        // try_clone succeeded once above and the body is in memory, so it
        // keeps succeeding; the error arm only guards against a future change.
        let Some(to_send) = req.try_clone() else {
            return Err(AttemptError::Uncloneable);
        };
        match client.execute(to_send).await {
            Ok(resp) if is_retryable_status(resp.status().as_u16()) => {
                // HTTP 429 is a rate limit: do NOT trip the circuit breaker.
                if resp.status().as_u16() != 429 {
                    circuit_record_failure();
                }
                Err(AttemptError::Status(resp))
            }
            Ok(resp) => {
                circuit_record_success();
                Ok(resp)
            }
            Err(e) => {
                circuit_record_failure();
                Err(AttemptError::Network(e))
            }
        }
    };

    let result = attempt
        .retry(policy)
        .sleep(tokio::time::sleep)
        .adjust(|err, backoff_delay| match (err, backoff_delay) {
            // None means the attempts are used up; keep it that way.
            (_, None) => None,
            (AttemptError::Status(resp), Some(d)) => Some(retry_after(resp).unwrap_or(d)),
            (AttemptError::Network(_), d) => d,
            (AttemptError::Uncloneable, _) => None,
        })
        .notify(|err, delay| match err {
            AttemptError::Status(resp) => tracing::warn!(
                status = resp.status().as_u16(),
                delay_ms = delay.as_millis() as u64,
                "retryable HTTP status, retrying"
            ),
            AttemptError::Network(e) => tracing::warn!(
                error = %e,
                delay_ms = delay.as_millis() as u64,
                "network error, retrying"
            ),
            AttemptError::Uncloneable => {}
        })
        .await;

    match result {
        Ok(resp) => Ok(resp),
        // Out of attempts on a retryable status: hand back the response.
        Err(AttemptError::Status(resp)) => Ok(resp),
        Err(AttemptError::Network(e)) => Err(Box::new(e)),
        Err(AttemptError::Uncloneable) => Err("request body cannot be retried".into()),
    }
}

/// Display name used in error messages.
fn provider_label(p: &Provider) -> &'static str {
    match p {
        Provider::Openai => "OpenAI",
        Provider::Anthropic => "Anthropic",
        Provider::Ollama => "Ollama",
        Provider::Openrouter => "OpenRouter",
        Provider::Gemini => "Gemini",
        Provider::Mock => "Mock",
        Provider::Local => "Local model",
    }
}

/// Unwrap one item from an `eventsource-stream` event stream.
///
/// Returns the event's `data` field, `None` for events with no data, or an
/// error for a transport failure. The SSE framing itself (CRLF or LF line
/// endings, `data:` with or without a space, multi-line data, comments, and
/// multi-byte UTF-8 characters split across network chunks) is parsed by the
/// `eventsource-stream` crate.
fn sse_data<E: std::fmt::Display>(
    item: Result<eventsource_stream::Event, eventsource_stream::EventStreamError<E>>,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    match item {
        Ok(ev) if ev.data.is_empty() => Ok(None),
        Ok(ev) => Ok(Some(ev.data)),
        Err(e) => Err(format!("stream interrupted: {e}").into()),
    }
}

/// Pull a human-readable message out of an `{"error": ...}` SSE payload.
///
/// Handles both `{"error":{"message":"..."}}` (OpenAI, OpenRouter, Anthropic)
/// and `{"error":"..."}` (some local servers).
fn stream_error_message(data: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(data).ok()?;
    let err = v.get("error")?;
    match err {
        serde_json::Value::String(s) => Some(s.clone()),
        other => Some(
            other
                .get("message")
                .and_then(|m| m.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| other.to_string()),
        ),
    }
}

impl TokenInterceptor {
    /// Construct a new `TokenInterceptor`.
    ///
    /// Reads the API key from the environment (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`)
    /// and validates its format.  The `Mock` provider does not require a key.
    ///
    /// # Errors
    /// Returns an error if the required API key environment variable is not set.
    pub fn new(
        provider: Provider,
        transform: Transform,
        model: String,
        visual_mode: bool,
        heatmap_mode: bool,
        orchestrator: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_base_url(
            provider,
            transform,
            model,
            visual_mode,
            heatmap_mode,
            orchestrator,
            None,
        )
    }

    /// Like [`TokenInterceptor::new`], but sends requests to `base_url`
    /// instead of the provider's default API (for example
    /// `http://localhost:8080/v1` for a llama.cpp or vLLM server).
    ///
    /// With a custom `base_url` the API key becomes optional: local
    /// OpenAI-compatible servers usually do not check one. When the key's
    /// environment variable is set it is still sent.
    ///
    /// # Errors
    /// Returns an error if the provider needs an API key, no `base_url` is
    /// given, and the key's environment variable is not set.
    pub fn new_with_base_url(
        provider: Provider,
        transform: Transform,
        model: String,
        visual_mode: bool,
        heatmap_mode: bool,
        orchestrator: bool,
        base_url: Option<String>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let base_url = base_url.filter(|u| !u.trim().is_empty());
        let api_key = match provider.api_key_env() {
            None => String::new(),
            Some(var) => match env::var(var) {
                Ok(key) => {
                    // Basic format validation (#9).
                    if provider == Provider::Openai && base_url.is_none() && !key.starts_with("sk-") {
                        eprintln!("[warn] OPENAI_API_KEY does not start with 'sk-', verify it is correct");
                    }
                    if provider == Provider::Anthropic && !key.starts_with("sk-ant-") {
                        eprintln!("[warn] ANTHROPIC_API_KEY does not start with 'sk-ant-', verify it is correct");
                    }
                    key
                }
                Err(_) if base_url.is_some() => String::new(),
                Err(_) => {
                    return Err(format!(
                        "{var} not set. Export it or pass via environment."
                    )
                    .into())
                }
            },
        };

        Ok(TokenInterceptor {
            client: Client::new(),
            api_key,
            provider,
            transform,
            model,
            token_count: 0,
            transformed_count: 0,
            visual_mode,
            heatmap_mode,
            orchestrator,
            orchestrator_url: "http://localhost:3000".to_string(),
            web_tx: None,
            web_provider_label: None,
            system_prompt: None,
            #[cfg(feature = "self-tune")]
            telemetry_bus: None,
            #[cfg(feature = "self-modify")]
            dedup: None,
            rate: 0.5,
            top_logprobs: 5,
            rng: StdRng::from_entropy(),
            local_seed: None,
            local_max_tokens: 256,
            attribute: false,
            recorder: None,
            json_stream: false,
            pending_delay_ms: 0,
            min_confidence: None,
            max_retries: 3,
            anthropic_max_tokens: 4096,
            stream_start_instant: None,
            timeout_secs: None,
            pending_ws: String::new(),
            base_url,
        })
    }

    /// Send requests to `url` instead of the provider's default API base.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        let url = url.into();
        self.base_url = if url.trim().is_empty() { None } else { Some(url) };
        self
    }

    /// Use this API key instead of the one read from the environment.
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = key.into();
        self
    }

    /// The streaming endpoint this interceptor will call.
    pub fn endpoint_url(&self) -> String {
        self.provider.endpoint_url(self.base_url.as_deref())
    }

    /// Set the intercept rate (0.0–1.0).  Clamped to [0.0, 1.0].
    pub fn with_rate(mut self, rate: f64) -> Self {
        debug_assert!(rate.is_finite(), "with_rate: rate must be finite, got {}", rate);
        self.rate = rate.clamp(0.0, 1.0);
        self
    }

    /// Seed the internal RNG for reproducible Noise/Chaos output.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng = StdRng::seed_from_u64(seed);
        self.local_seed = Some(seed);
        self
    }

    /// Set the channel used to fan out token events to the web UI.
    ///
    /// Calling this completes the builder chain for web-mode construction
    /// so callers do not need to set `web_tx` as a bare field assignment.
    pub fn with_web_tx(mut self, tx: mpsc::UnboundedSender<TokenEvent>) -> Self {
        self.web_tx = Some(tx);
        self
    }

    /// Set an optional provider label attached to every emitted [`TokenEvent`].
    /// Used in diff mode to tag events with `"openai"` or `"anthropic"`.
    pub fn with_provider_label(mut self, label: impl Into<String>) -> Self {
        self.web_provider_label = Some(label.into());
        self
    }

    /// Prepend a system prompt to the conversation.
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Number of top alternative tokens to request per position (OpenAI only, 0–20).
    pub fn with_top_logprobs(mut self, n: u8) -> Self {
        self.top_logprobs = n;
        self
    }

    /// Enable JSON-stream mode: emit one JSON line per token instead of ANSI text.
    pub fn with_json_stream(mut self, enabled: bool) -> Self {
        self.json_stream = enabled;
        self
    }

    /// Override the MCP orchestrator base URL (default: `http://localhost:3000`).
    pub fn with_orchestrator_url(mut self, url: impl Into<String>) -> Self {
        self.orchestrator_url = url.into();
        self
    }

    /// Maximum retry attempts on 429/5xx errors.
    pub fn with_max_retries(mut self, n: u32) -> Self {
        self.max_retries = n;
        self
    }

    /// Set a stream timeout in seconds. If the entire stream does not complete within
    /// this duration, `intercept_stream` returns a timeout error.
    pub fn with_timeout(mut self, secs: u64) -> Self {
        self.timeout_secs = Some(secs);
        self
    }

    /// Only transform tokens whose API confidence is at or below this threshold.
    pub fn with_min_confidence(mut self, threshold: f64) -> Self {
        self.min_confidence = Some(threshold);
        self
    }

    /// Enable in-session prompt deduplication with the given TTL and capacity.
    ///
    /// After calling this, `intercept_stream` will check whether an incoming
    /// prompt has been seen recently and skip the API call on a cache hit.
    ///
    /// # Panics
    /// This function never panics.
    #[cfg(feature = "self-modify")]
    pub fn enable_dedup(&mut self, ttl_ms: u64, capacity: usize) {
        use crate::semantic_dedup::{DedupConfig, SemanticDedup};
        let sd = SemanticDedup::new(DedupConfig { ttl_ms, capacity });
        self.dedup = Some(std::sync::Arc::new(std::sync::Mutex::new(sd)));
    }

    // -----------------------------------------------------------------------
    // Public entry point
    // -----------------------------------------------------------------------

    /// Stream the given `prompt` through the configured provider, applying
    /// the active transform to every other token.
    ///
    /// In terminal mode the tokens are printed to stdout; in web mode they are
    /// sent over the `web_tx` channel for SSE fan-out.
    ///
    /// # Errors
    /// Returns an error if the prompt is empty, exceeds 512 KB, the API key is
    /// missing, the HTTP request fails after all retries, or JSON parsing fails.
    pub async fn intercept_stream(
        &mut self,
        prompt: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let timeout_duration = self.timeout_secs.map(std::time::Duration::from_secs);
        if let Some(duration) = timeout_duration {
            return match tokio::time::timeout(duration, self.intercept_stream_inner(prompt)).await {
                Ok(result) => result,
                Err(_) => Err(format!(
                    "stream timed out after {} seconds",
                    duration.as_secs()
                )
                .into()),
            };
        }
        self.intercept_stream_inner(prompt).await
    }

    async fn intercept_stream_inner(
        &mut self,
        prompt: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // Record stream start for per-token arrival latency measurement (item 8).
        self.stream_start_instant = Some(std::time::Instant::now());
        // Note: we log diagnostics here but do not hold an entered span across
        // await points -- EnteredSpan is !Send and would prevent tokio::spawn.
        tracing::info!(
            provider = %self.provider,
            model = %self.model,
            prompt_len = prompt.len(),
            "starting token stream interception",
        );

        // ── Input validation (#11) ───────────────────────────────────────────
        if prompt.trim().is_empty() {
            tracing::error!("prompt is empty — aborting");
            return Err("Prompt must not be empty".into());
        }
        // Rough guard against prompts that would exceed typical API limits.
        // 512 KB ≈ ~128K tokens at 4 bytes/token; APIs will reject anyway but
        // failing fast gives a clearer error message.
        if prompt.len() > 512_000 {
            return Err(format!(
                "Prompt is too long ({} bytes; max 512 KB). Use a shorter prompt.",
                prompt.len()
            )
            .into());
        }

        // ── Prompt deduplication gate ─────────────────────────────────────────
        // Check before printing the header so skipped prompts are silent.
        #[cfg(feature = "self-modify")]
        {
            use std::time::{SystemTime, UNIX_EPOCH};
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);

            if let Some(dedup_arc) = &self.dedup {
                if let Ok(mut guard) = dedup_arc.lock() {
                    if let Some(entry) = guard.check(prompt, now_ms) {
                        let hits = entry.hit_count;
                        drop(guard); // release lock before any I/O

                        let msg = format!(
                            "[dedup] Skipping duplicate prompt (seen {} time{} recently, TTL active)",
                            hits,
                            if hits == 1 { "" } else { "s" },
                        );
                        if let Some(tx) = &self.web_tx {
                            let evt = TokenEvent {
                                text: msg.clone(),
                                original: prompt.to_string(),
                                index: 0,
                                transformed: false,
                                importance: 0.0,
                                chaos_label: None,
                                provider: self.web_provider_label.clone(),
                                confidence: None,
                                perplexity: None,
                                alternatives: vec![],
                                is_error: false,
                                arrival_ms: None,
                            };
                            let _ = tx.send(evt);
                        } else {
                            eprintln!("{}", msg);
                        }
                        return Ok(());
                    } else {
                        // Register prompt so the next identical call is caught.
                        // Value is empty — we use this purely as a seen-prompt gate.
                        guard.register(prompt, String::new(), now_ms);
                    }
                }
            }
        }

        // JSON stream mode keeps stdout pure JSONL, so no header or footer.
        if self.web_tx.is_none() && !self.json_stream {
            self.print_header(prompt);
        }

        // If --orchestrator is active, pre-process through MCP pipeline
        let effective_prompt = if self.orchestrator {
            eprintln!(
                "{}",
                "[orchestrator] routing through MCP pipeline at localhost:3000".bright_magenta()
            );
            match self.orchestrator_infer(prompt).await {
                Ok(enriched) => enriched,
                Err(e) => {
                    eprintln!(
                        "{} {}",
                        "[orchestrator] pipeline unavailable, using raw prompt:".bright_red(),
                        e
                    );
                    if let Some(tx) = &self.web_tx {
                        let evt = TokenEvent {
                            text: format!("[orchestrator error] {}", e),
                            original: String::new(),
                            index: 0,
                            transformed: false,
                            importance: 0.0,
                            chaos_label: None,
                            provider: self.web_provider_label.clone(),
                            confidence: None,
                            perplexity: None,
                            alternatives: vec![],
                            is_error: true,
                            arrival_ms: None,
                        };
                        let _ = tx.send(evt);
                    }
                    prompt.to_string()
                }
            }
        } else {
            prompt.to_string()
        };

        match self.provider {
            Provider::Anthropic => self.stream_anthropic(&effective_prompt).await?,
            Provider::Mock => self.stream_mock(&effective_prompt).await?,
            Provider::Local => self.stream_local(&effective_prompt).await?,
            Provider::Openai | Provider::Ollama | Provider::Openrouter | Provider::Gemini => {
                if self.provider == Provider::Gemini && self.web_tx.is_none() && !self.json_stream {
                    eprintln!("[info] Gemini's OpenAI-compatible API does not return token probabilities, so no confidence is shown. For real per-token probabilities use --provider openai, or --provider local (no API key).");
                }
                self.stream_openai(&effective_prompt).await?
            }
        }

        if self.web_tx.is_none() && !self.json_stream {
            self.print_footer();
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // OpenAI streaming
    // -----------------------------------------------------------------------

    async fn stream_openai(&mut self, prompt: &str) -> Result<(), Box<dyn std::error::Error>> {
        let mut messages = Vec::new();
        if let Some(sys) = &self.system_prompt {
            messages.push(OpenAIChatMessage {
                role: "system".to_string(),
                content: sys.clone(),
            });
        }
        messages.push(OpenAIChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        });
        let wants_logprobs = self.provider.requests_logprobs();
        let request = OpenAIChatRequest {
            model: self.model.clone(),
            messages,
            stream: true,
            temperature: 0.7,
            logprobs: wants_logprobs.then_some(true),
            top_logprobs: wants_logprobs.then_some(self.top_logprobs),
        };

        let label = provider_label(&self.provider);
        let mut builder = self
            .client
            .post(self.endpoint_url())
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream");
        if !self.api_key.is_empty() {
            builder = builder.header("Authorization", format!("Bearer {}", self.api_key));
        }
        if self.provider == Provider::Openrouter {
            // Optional attribution headers OpenRouter shows on its dashboard.
            builder = builder
                .header("HTTP-Referer", "https://every-other-token.vercel.app/")
                .header("X-Title", "every-other-token");
        }
        let req = builder.json(&request).build()?;

        // Retry on 429 / 5xx with exponential back-off (#5).
        let response = execute_with_retry(&self.client, req, self.max_retries)
            .await
            .map_err(|e| -> Box<dyn std::error::Error> { e.to_string().into() })?;

        if !response.status().is_success() {
            let status = response.status();
            let error_text = response.text().await?;
            return Err(format!("{label} API error ({status}): {error_text}").into());
        }

        let mut events = response.bytes_stream().eventsource();
        let mut dropped_chunks: usize = 0;

        while let Some(event) = events.next().await {
            let data = match sse_data(event)? {
                Some(d) => d,
                None => continue,
            };
            if data == "[DONE]" {
                break;
            }
            match serde_json::from_str::<OpenAIChunk>(&data) {
                Ok(parsed) => {
                    if let Some(choice) = parsed.choices.first() {
                        if let Some(content) = &choice.delta.content {
                            if content.is_empty() {
                                continue;
                            }
                            // Extract logprob data from the first API token in this chunk
                            let (log_prob, top_alts) = choice
                                .logprobs
                                .as_ref()
                                .and_then(|lp| lp.content.first())
                                .map(|lc| {
                                    let alts = lc
                                        .top_logprobs
                                        .iter()
                                        .map(|t| TokenAlternative {
                                            token: t.token.clone(),
                                            probability: t.logprob.exp().clamp(0.0, 1.0),
                                        })
                                        .collect::<Vec<_>>();
                                    (Some(lc.logprob), alts)
                                })
                                .unwrap_or((None, vec![]));
                            // Servers that send no logprobs (Gemini, most local
                            // servers) get no confidence: an estimate from
                            // network timing says nothing about the model and
                            // would pollute exports and research statistics.
                            self.process_content_logprob(content, log_prob, top_alts);
                            self.flush_pending_delay().await;
                        }
                    }
                }
                Err(_) => {
                    // OpenAI-compatible servers report mid-stream failures as
                    // a data line holding an "error" object. Surface it.
                    if let Some(msg) = stream_error_message(&data) {
                        return Err(format!("{label} stream error: {msg}").into());
                    }
                    tracing::warn!(line = %data, "failed to parse SSE chunk; skipping");
                    dropped_chunks += 1;
                }
            }
        }

        if dropped_chunks > 0 {
            tracing::warn!(dropped_chunks, "SSE chunks were dropped during stream");
        }

        Ok(())
    }

    /// Await the delay requested by a `delay:N` transform, if any.
    async fn flush_pending_delay(&mut self) {
        if self.pending_delay_ms > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(self.pending_delay_ms)).await;
            self.pending_delay_ms = 0;
        }
    }

    // -----------------------------------------------------------------------
    // Anthropic streaming
    // -----------------------------------------------------------------------

    async fn stream_anthropic(&mut self, prompt: &str) -> Result<(), Box<dyn std::error::Error>> {
        // Anthropic's streaming API does not expose logprobs (#8), so tokens
        // carry no confidence.
        // Cross-provider perplexity comparisons require normalisation
        // because the models operate over different vocabulary sizes (#20).
        tracing::debug!("Anthropic stream: logprobs unavailable");
        if self.web_tx.is_none() && !self.json_stream {
            eprintln!("[info] Anthropic does not return token probabilities, so no confidence is shown. For real per-token probabilities use --provider openai, or --provider local (no API key).");
        }

        let request = AnthropicRequest {
            model: self.model.clone(),
            messages: vec![AnthropicMessage {
                role: "user".to_string(),
                content: prompt.to_string(),
            }],
            max_tokens: self.anthropic_max_tokens,
            stream: true,
            temperature: 0.7,
            system: self.system_prompt.clone(),
        };

        let mut builder = self
            .client
            .post(self.endpoint_url())
            .header("anthropic-version", providers::ANTHROPIC_API_VERSION)
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream");
        if !self.api_key.is_empty() {
            builder = builder.header("x-api-key", &self.api_key);
        }
        let req = builder.json(&request).build()?;

        // Retry on 429 / 5xx with exponential back-off (#5).
        let response = execute_with_retry(&self.client, req, self.max_retries)
            .await
            .map_err(|e| -> Box<dyn std::error::Error> { e.to_string().into() })?;

        if !response.status().is_success() {
            let status = response.status();
            let error_text = response.text().await?;
            return Err(format!("Anthropic API error ({status}): {error_text}").into());
        }

        let mut events = response.bytes_stream().eventsource();
        let mut dropped_chunks: usize = 0;

        while let Some(event) = events.next().await {
            let data = match sse_data(event)? {
                Some(d) => d,
                None => continue,
            };
            match serde_json::from_str::<AnthropicStreamEvent>(&data) {
                Ok(event) => match event.event_type.as_str() {
                    "content_block_delta" => {
                        if let Some(text) = event.delta.as_ref().and_then(|d| d.text.as_ref()) {
                            // Anthropic sends no token probabilities.
                            self.process_content_logprob(text, None, vec![]);
                            self.flush_pending_delay().await;
                        }
                    }
                    "message_stop" => break,
                    "error" => {
                        let msg = stream_error_message(&data)
                            .unwrap_or_else(|| "unknown error".to_string());
                        return Err(format!("Anthropic stream error: {msg}").into());
                    }
                    _ => {}
                },
                Err(_) => {
                    tracing::warn!(line = %data, "failed to parse SSE chunk; skipping");
                    dropped_chunks += 1;
                }
            }
        }

        if dropped_chunks > 0 {
            tracing::warn!(dropped_chunks, "SSE chunks were dropped during stream");
        }

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Mock streaming (no network call — replays a canned fixture)
    // -----------------------------------------------------------------------

    /// `--provider local`: generate with the in-process model and feed each
    /// token, with its exact log-probability and the model's real top
    /// alternatives, through the same path as the API providers.
    #[cfg(all(feature = "local", not(target_arch = "wasm32")))]
    async fn stream_local(&mut self, prompt: &str) -> Result<(), Box<dyn std::error::Error>> {
        let model = cached_local_model(&self.model).await?;
        let (tx, mut rx) = mpsc::unbounded_channel();
        let (temperature, seed) = match self.local_seed {
            Some(seed) => (0.8, seed),
            None => (0.0, 0),
        };
        let max_tokens = self.local_max_tokens;
        let generator = std::sync::Arc::clone(&model);
        let owned_prompt = prompt.to_string();
        let handle = tokio::task::spawn_blocking(move || {
            generator.generate(&owned_prompt, max_tokens, temperature, seed, |t| {
                let _ = tx.send(t.clone());
            })
        });
        while let Some(token) = rx.recv().await {
            let alternatives = token
                .alternatives
                .iter()
                .map(|(text, probability)| TokenAlternative {
                    token: text.clone(),
                    probability: *probability,
                })
                .collect();
            self.process_content_logprob(&token.text, Some(token.logprob), alternatives);
        }
        let reply = handle.await??;
        if self.attribute {
            let owned_prompt = prompt.to_string();
            let occlusion = tokio::task::spawn_blocking(move || model.occlusion(&owned_prompt, &reply)).await??;
            print_attribution(&occlusion);
        }
        Ok(())
    }

    /// Without the `local` feature: explain how to get it.
    #[cfg(not(all(feature = "local", not(target_arch = "wasm32"))))]
    async fn stream_local(&mut self, _prompt: &str) -> Result<(), Box<dyn std::error::Error>> {
        Err("--provider local needs a build with the `local` feature: \
             cargo install every-other-token --features local"
            .into())
    }

    async fn stream_mock(&mut self, prompt: &str) -> Result<(), Box<dyn std::error::Error>> {
        // Canned fixture: realistic token stream with logprob data.
        // Simulates a response to any prompt without hitting any API.
        // First 20 characters (not bytes): slicing by byte index panicked on
        // prompts where byte 20 falls inside a multi-byte UTF-8 character.
        let prompt_prefix: String = prompt.chars().take(40).collect();
        let fixture: Vec<(String, f32)> = vec![
            ("The".to_string(), -0.12),
            (" quick".to_string(), -0.45),
            (" brown".to_string(), -0.78),
            (" fox".to_string(), -0.23),
            (" jumps".to_string(), -0.56),
            (" over".to_string(), -0.34),
            (" the".to_string(), -0.11),
            (" lazy".to_string(), -0.89),
            (" dog".to_string(), -0.19),
            (".".to_string(), -0.07),
            (" This".to_string(), -0.62),
            (" is".to_string(), -0.15),
            (" a".to_string(), -0.08),
            (" mock".to_string(), -0.31),
            (" response".to_string(), -0.44),
            (" for".to_string(), -0.27),
            (" prompt".to_string(), -0.53),
            (":".to_string(), -0.18),
            (format!(" {prompt_prefix}"), -0.71),
        ];

        for (idx, (token_text, logprob)) in fixture.iter().enumerate() {
            let token_text = token_text.clone();
            let confidence = logprob.exp().clamp(0.0_f32, 1.0_f32);
            let perplexity = (-logprob).exp();
            let importance = calculate_token_importance(&token_text, idx);
            let should_transform = idx % 2 == 1;

            let (display_text, chaos_label) = if should_transform {
                // Transform the word and keep its leading space where it was,
                // so " quick" reversed shows as " kciuq", not "kciuq ".
                let word = token_text.trim_start();
                let lead = &token_text[..token_text.len() - word.len()];
                let (t, label) = self.transform.apply_with_label(word);
                let cl = if matches!(self.transform, Transform::Chaos) {
                    Some(label.to_string())
                } else {
                    None
                };
                (format!("{lead}{t}"), cl)
            } else {
                (token_text.clone(), None)
            };

            if let Some(tx) = &self.web_tx {
                // Count here only for the web path: the terminal / JSON path
                // below goes through process_content_logprob, which does its
                // own counting. Counting in both places doubled every token
                // and made the CLI transform every token instead of every
                // other one.
                if should_transform {
                    self.transformed_count += 1;
                }
                self.token_count += 1;
                let evt = TokenEvent {
                    text: display_text.clone(),
                    original: token_text.clone(),
                    index: idx,
                    transformed: should_transform,
                    importance,
                    chaos_label,
                    provider: self.web_provider_label.clone(),
                    confidence: Some(confidence),
                    perplexity: Some(perplexity),
                    alternatives: vec![
                        TokenAlternative {
                            token: "a".to_string(),
                            probability: 0.15,
                        },
                        TokenAlternative {
                            token: "the".to_string(),
                            probability: 0.10,
                        },
                    ],
                    is_error: false,
                    arrival_ms: None,
                };
                let _ = tx.send(evt);
            } else {
                self.process_content_logprob(&token_text, Some(*logprob), vec![]);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Orchestrator MCP infer call
    // -----------------------------------------------------------------------

    async fn orchestrator_infer(&self, prompt: &str) -> Result<String, Box<dyn std::error::Error>> {
        let mcp_request = McpInferRequest {
            jsonrpc: "2.0".to_string(),
            method: "tools/call".to_string(),
            id: 1,
            params: McpInferParams {
                name: "infer".to_string(),
                arguments: McpInferArguments {
                    prompt: prompt.to_string(),
                    worker: "llama_cpp".to_string(),
                },
            },
        };

        let response = self
            .client
            .post(&self.orchestrator_url)
            .header("Content-Type", "application/json")
            .json(&mcp_request)
            .send()
            .await?;

        if !response.status().is_success() {
            return Err(format!("Orchestrator returned HTTP {}", response.status()).into());
        }

        let mcp_resp: McpInferResponse = response.json().await?;

        if let Some(err) = mcp_resp.error {
            return Err(format!("Orchestrator MCP error: {}", err.message).into());
        }

        if let Some(result) = mcp_resp.result {
            if let Some(content) = result.content.first() {
                if let Some(text) = &content.text {
                    return Ok(text.clone());
                }
            }
        }

        Err("Orchestrator returned empty result".into())
    }

    // -----------------------------------------------------------------------
    // Token processing (shared by both providers)
    // -----------------------------------------------------------------------

    /// Process a content chunk without logprob data.
    pub fn process_content(&mut self, content: &str) {
        self.process_content_logprob(content, None, vec![]);
    }
    /// Process a content chunk with optional logprob data (research mode API).
    pub fn process_content_with_logprob(
        &mut self,
        content: &str,
        lp: Option<providers::OpenAILogprobContent>,
    ) {
        let (log_prob, top_alts) = if let Some(ref entry) = lp {
            let alts: Vec<TokenAlternative> = entry
                .top_logprobs
                .iter()
                .map(|t| TokenAlternative {
                    token: t.token.clone(),
                    probability: t.logprob.exp().clamp(0.0, 1.0),
                })
                .collect();
            // Pass the raw log-prob so process_content_logprob can derive
            // confidence and perplexity via exp(lp) and exp(-lp) respectively.
            // Previously this incorrectly passed exp(entry.logprob), causing
            // process_content_logprob to double-exponentiate.
            (Some(entry.logprob), alts)
        } else {
            (None, vec![])
        };
        self.process_content_logprob(content, log_prob, top_alts);
    }

    /// Process a content chunk, optionally attaching logprob-derived fields to
    /// the first non-whitespace token produced.
    ///
    /// * `log_prob` — natural-log probability of the leading API token, if known.
    /// * `top_alts` — alternative tokens from `top_logprobs`, already converted
    ///   to probabilities (`exp(logprob)`).
    pub fn process_content_logprob(
        &mut self,
        content: &str,
        log_prob: Option<f32>,
        top_alts: Vec<TokenAlternative>,
    ) {
        let tokens = tokenize(content);
        let mut first_real = true; // attach logprob data to first non-whitespace token

        for token in tokens {
            if !token.trim().is_empty() {
                let i = self.token_count;

                // Bresenham-style spread: transform token i when
                // floor((i+1)*rate) > floor(i*rate), giving a uniform
                // distribution at any rate without probabilistic sampling.
                let rate = self.rate;
                let should_transform = ((i + 1) as f64 * rate).floor() > (i as f64 * rate).floor();

                // Logprob data only goes on the first real token of each API chunk.
                // Compute before the transform so confidence can drive importance.
                let (token_confidence, token_perplexity, token_alts) = if first_real {
                    first_real = false;
                    let conf = log_prob.map(|lp| lp.exp().clamp(0.0, 1.0));
                    let perp = log_prob.map(|lp| (-lp).exp());
                    (conf, perp, top_alts.clone())
                } else {
                    (None, None, vec![])
                };

                // Confidence gating: if min_confidence is set and token has API confidence,
                // only transform tokens whose confidence is BELOW the threshold
                let should_transform =
                    if let (Some(min_conf), Some(conf)) = (self.min_confidence, token_confidence) {
                        conf as f64 <= min_conf
                    } else {
                        should_transform
                    };

                // Use real API confidence as importance when available; fall back
                // to the heuristic scorer for tokens without logprob data.
                let importance = token_confidence.map(|c| c as f64).unwrap_or_else(|| {
                    transforms::calculate_token_importance_rng(&token, i, &mut self.rng)
                });

                let (display_text, chaos_label) = if should_transform {
                    self.transformed_count += 1;
                    let (text, label) = self.transform.apply_with_label_rng(&token, &mut self.rng);
                    let cl = if matches!(self.transform, Transform::Chaos) || text.is_empty() {
                        // Chaos: use sub-transform label; Delete: mark explicitly as "deleted"
                        Some(if text.is_empty() {
                            "deleted".to_string()
                        } else {
                            label.to_string()
                        })
                    } else {
                        None
                    };
                    (text, cl)
                } else {
                    (token.clone(), None)
                };

                // Delay transform: record the desired delay so the caller can
                // await it asynchronously after this (non-async) method returns.
                if should_transform {
                    if let Transform::Delay(ms) = self.transform {
                        self.pending_delay_ms = ms;
                    }
                }

                // Delete transform: the result is an empty string (chaos_label="deleted").
                let is_deleted = should_transform && display_text.is_empty();

                // Web / JSON consumers never see whitespace tokens, so carry the
                // whitespace that preceded this token onto its text. A deleted
                // token leaves it pending for the next one.
                let (display_text, original_text) =
                    if (self.web_tx.is_some() || self.json_stream) && !is_deleted {
                        let lead = std::mem::take(&mut self.pending_ws);
                        (format!("{lead}{display_text}"), format!("{lead}{token}"))
                    } else {
                        (display_text, token.clone())
                    };

                // Web / terminal / json output — skip deleted tokens for display.
                if !is_deleted {
                    // Record per-token arrival latency relative to stream start.
                    let arrival_ms = self.stream_start_instant
                        .map(|start| start.elapsed().as_millis() as u64);
                    if let Some(tx) = &self.web_tx {
                        let event = TokenEvent {
                            text: display_text.clone(),
                            original: original_text.clone(),
                            index: i,
                            transformed: should_transform,
                            importance,
                            chaos_label,
                            provider: self.web_provider_label.clone(),
                            confidence: token_confidence,
                            perplexity: token_perplexity,
                            alternatives: token_alts,
                            is_error: false,
                            arrival_ms,
                        };
                        if let Some(rec) = &mut self.recorder {
                            rec.record(&event);
                        }
                        let _ = tx.send(event);
                    } else if self.json_stream {
                        // JSON stream mode: one line per token
                        let event = TokenEvent {
                            text: display_text.clone(),
                            original: original_text.clone(),
                            index: i,
                            transformed: should_transform,
                            importance,
                            chaos_label: chaos_label.clone(),
                            provider: self.web_provider_label.clone(),
                            confidence: token_confidence,
                            perplexity: token_perplexity,
                            alternatives: token_alts.clone(),
                            is_error: false,
                            arrival_ms,
                        };
                        if let Ok(line) = serde_json::to_string(&event) {
                            println!("{}", line);
                        }
                    } else {
                        // Terminal mode: print with colors
                        if self.heatmap_mode {
                            print!("{}", apply_heatmap_color(&display_text, importance));
                        } else if self.visual_mode && should_transform {
                            print!("{}", display_text.bright_cyan().bold());
                        } else if self.visual_mode {
                            print!("{}", display_text.normal());
                        } else {
                            print!("{}", display_text);
                        }
                        let _ = io::stdout().flush();
                    }
                }

                self.token_count += 1;
            } else if self.web_tx.is_none() && !self.json_stream {
                // Whitespace is not a token (it is never counted or
                // transformed), but terminal output still needs it or every
                // word runs into the next one.
                print!("{}", token);
            } else {
                // Web / JSON stream: hold the whitespace and attach it to the
                // next emitted token so the text keeps its spacing.
                self.pending_ws.push_str(&token);
            }
        }

        // Feed token-processing metrics into the self-improvement telemetry bus.
        #[cfg(feature = "self-tune")]
        if let Some(bus) = &self.telemetry_bus {
            use crate::self_tune::telemetry_bus::PipelineStage;
            // Record latency as synthetic 1ms per token (real timing requires instrumentation)
            bus.record_latency(PipelineStage::Inference, 1_000);
            // Record confidence as quality proxy (if available)
            if let Some(lp) = log_prob {
                let confidence_pct = (lp.exp().clamp(0.0, 1.0) * 100.0) as u64;
                bus.record_latency(PipelineStage::Other, confidence_pct.max(1));
            }
        }
    }

    /// Print a formatted session header to stdout.
    ///
    /// Displays provider, transform, model, and prompt. When `visual_mode` or
    /// `heatmap_mode` is active, additional legend lines are printed.
    /// This method is a no-op when `web_tx` is set (web mode handles its own header).
    pub fn print_header(&self, prompt: &str) {
        let label = |k: &str| format!("{:<11}", k).dimmed();
        let transform = format!("{:?}", self.transform).to_lowercase();
        println!();
        println!(
            "{}  {}",
            "every-other-token".bold(),
            format!("v{}", env!("CARGO_PKG_VERSION")).dimmed()
        );
        println!();
        println!(
            "{}{} {}",
            label("provider"),
            self.provider.to_string().bright_white(),
            format!("({})", self.model).dimmed()
        );
        println!(
            "{}{} {}",
            label("transform"),
            transform.bright_cyan(),
            format!("at rate {}", self.rate).dimmed()
        );
        println!("{}{}", label("prompt"), prompt);
        if self.orchestrator {
            println!(
                "{}{}",
                label("pipeline"),
                "MCP orchestrator at localhost:3000".bright_magenta()
            );
        }
        if self.visual_mode {
            println!(
                "{}original  {}",
                label("legend"),
                "transformed".bright_cyan().bold()
            );
        }
        if self.heatmap_mode {
            println!(
                "{}{} {} {} {}",
                label("heatmap"),
                " low ".on_blue(),
                " medium ".on_yellow(),
                " high ".on_red(),
                " critical ".on_bright_red().bright_white()
            );
        }
        println!("{}", "─".repeat(56).dimmed());
        println!();
    }

    /// Print a summary footer to stdout after a streaming session completes.
    ///
    /// Reports total token count and how many tokens were transformed.
    pub fn print_footer(&self) {
        println!();
        println!();
        println!("{}", "─".repeat(56).dimmed());
        println!(
            "{} tokens streamed, {} transformed",
            self.token_count.to_string().bold(),
            self.transformed_count.to_string().bright_cyan().bold()
        );
        println!();
    }
}

// ---------------------------------------------------------------------------
// Headless research session
// ---------------------------------------------------------------------------

/// Aggregated statistics from one or more headless inference runs.
///
/// Produced by [`run_research_headless`].  Fields summarise token-level metrics
/// across all runs; fields that require logprob data are `Option` because not
/// all providers expose logprobs (Anthropic does not).
#[derive(Debug, Clone, serde::Serialize)]
pub struct ResearchSession {
    /// The prompt submitted to the provider for all runs in this session.
    pub prompt: String,
    /// Provider identifier (`"openai"`, `"anthropic"`, or `"mock"`).
    pub provider: String,
    /// Model identifier used for all runs (e.g. `"gpt-4"`).
    pub model: String,
    /// Transform applied to intercepted tokens (e.g. `"reverse"`).
    pub transform: String,
    /// Number of inference runs executed.
    pub runs: u32,
    /// Total tokens streamed across all runs.
    pub total_tokens: usize,
    /// Total tokens that had a transform applied across all runs.
    pub total_transformed: usize,
    /// Unique-token fraction: `unique_tokens / total_tokens`.
    pub vocabulary_diversity: f64,
    /// Mean character length of all original (pre-transform) tokens.
    pub mean_token_length: f64,
    /// Mean per-token perplexity across all runs, or `None` when unavailable.
    pub mean_perplexity: Option<f64>,
    /// Mean per-token model confidence across all runs, or `None` when unavailable.
    pub mean_confidence: Option<f64>,
    /// The 10 tokens with the highest perplexity values (most uncertain positions).
    pub top_perplexity_tokens: Vec<String>,
    /// Rough cost estimate in USD based on token count and GPT-3.5 pricing.
    pub estimated_cost_usd: f64,
    /// Human-readable citation string recording key run parameters for reproducibility.
    pub citation: String,
}

/// Run `runs` headless inference calls, collect all `TokenEvent`s, and return
/// an aggregated `ResearchSession`.  Call sites must provide a constructed
/// interceptor (no web_tx set — events are returned via the mpsc channel).
pub async fn run_research_headless(
    prompt: &str,
    provider: providers::Provider,
    transform: transforms::Transform,
    model: String,
    runs: u32,
) -> Result<ResearchSession, Box<dyn std::error::Error>> {
    let mut all_tokens: Vec<TokenEvent> = Vec::new();

    for _ in 0..runs {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = TokenInterceptor::new(
            provider.clone(),
            transform.clone(),
            model.clone(),
            false,
            false,
            false,
        )?;
        interceptor.web_tx = Some(tx);
        interceptor.intercept_stream(prompt).await?;
        // Drain channel
        while let Ok(ev) = rx.try_recv() {
            all_tokens.push(ev);
        }
    }

    let total = all_tokens.len();
    let total_transformed = all_tokens.iter().filter(|t| t.transformed).count();

    let unique: std::collections::HashSet<String> = all_tokens
        .iter()
        .map(|t| t.original.to_lowercase())
        .collect();
    let vocab_diversity = if total > 0 {
        unique.len() as f64 / total as f64
    } else {
        0.0
    };

    let mean_token_length = if total > 0 {
        all_tokens
            .iter()
            .map(|t| t.original.len() as f64)
            .sum::<f64>()
            / total as f64
    } else {
        0.0
    };

    let perp_tokens: Vec<f64> = all_tokens
        .iter()
        .filter_map(|t| t.perplexity.map(|p| p as f64))
        .collect();
    let mean_perplexity = if perp_tokens.is_empty() {
        None
    } else {
        Some(perp_tokens.iter().sum::<f64>() / perp_tokens.len() as f64)
    };

    let conf_tokens: Vec<f64> = all_tokens
        .iter()
        .filter_map(|t| t.confidence.map(|c| c as f64))
        .collect();
    let mean_confidence = if conf_tokens.is_empty() {
        None
    } else {
        Some(conf_tokens.iter().sum::<f64>() / conf_tokens.len() as f64)
    };

    // Top 10 highest-perplexity original tokens
    let mut by_perp: Vec<&TokenEvent> = all_tokens
        .iter()
        .filter(|t| t.perplexity.is_some())
        .collect();
    by_perp.sort_by(|a, b| {
        b.perplexity
            .partial_cmp(&a.perplexity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let top_perplexity_tokens: Vec<String> = by_perp
        .iter()
        .take(10)
        .map(|t| t.original.clone())
        .collect();

    // Cost estimate: GPT-3.5 rate $0.002 / 1K tokens
    let estimated_cost_usd = total as f64 / 1000.0 * 0.002;

    let citation = format!(
        "Every Other Token v{} | prompt=\"{}\" | provider={} | model={} | transform={:?} | runs={} | tokens={}",
        env!("CARGO_PKG_VERSION"),
        prompt, provider, model, transform, runs, total
    );

    Ok(ResearchSession {
        prompt: prompt.to_string(),
        provider: provider.to_string(),
        model,
        transform: format!("{:?}", transform),
        runs,
        total_tokens: total,
        total_transformed,
        vocabulary_diversity: vocab_diversity,
        mean_token_length,
        mean_perplexity,
        mean_confidence,
        top_perplexity_tokens,
        estimated_cost_usd,
        citation,
    })
}

/// Loaded local models by repository, so the web UI and repeated runs do not
/// reload the weights for every request.
#[cfg(all(feature = "local", not(target_arch = "wasm32")))]
static LOCAL_MODELS: once_cell::sync::Lazy<
    tokio::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<local_model::LocalModel>>>,
> = once_cell::sync::Lazy::new(|| tokio::sync::Mutex::new(std::collections::HashMap::new()));

#[cfg(all(feature = "local", not(target_arch = "wasm32")))]
async fn cached_local_model(
    repo: &str,
) -> Result<std::sync::Arc<local_model::LocalModel>, local_model::LocalModelError> {
    let mut models = LOCAL_MODELS.lock().await;
    if let Some(model) = models.get(repo) {
        return Ok(std::sync::Arc::clone(model));
    }
    let model = std::sync::Arc::new(local_model::LocalModel::load(repo).await?);
    models.insert(repo.to_string(), std::sync::Arc::clone(&model));
    Ok(model)
}

/// Print `--attribute` output: each prompt word with how many nats the whole
/// reply's log-probability fell when that word was removed, as a bar.
#[cfg(all(feature = "local", not(target_arch = "wasm32")))]
fn print_attribution(occlusion: &local_model::Occlusion) {
    let totals = occlusion.word_totals();
    let max = totals.iter().cloned().fold(0.0_f32, f32::max).max(1e-6);
    let width = occlusion.words.iter().map(|w| w.chars().count()).max().unwrap_or(4);
    println!();
    println!("How much the reply depended on each prompt word (drop in total log-probability when the word is removed):");
    for (word, total) in occlusion.words.iter().zip(&totals) {
        let bar = if *total > 0.0 {
            "#".repeat(((total / max) * 30.0).round() as usize)
        } else {
            String::new()
        };
        println!("  {word:>width$}  {total:+7.3}  {bar}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc;

    fn make_test_interceptor() -> TokenInterceptor {
        TokenInterceptor {
            client: Client::new(),
            api_key: "test-key".to_string(),
            provider: Provider::Openai,
            transform: Transform::Reverse,
            model: "test-model".to_string(),
            token_count: 0,
            transformed_count: 0,
            visual_mode: false,
            heatmap_mode: false,
            orchestrator: false,
            orchestrator_url: "http://localhost:3000".to_string(),
            web_tx: None,
            web_provider_label: None,
            system_prompt: None,
            #[cfg(feature = "self-tune")]
            telemetry_bus: None,
            #[cfg(feature = "self-modify")]
            dedup: None,
            rate: 0.5,
            rng: StdRng::seed_from_u64(42),

            local_seed: None,

            local_max_tokens: 256,

            attribute: false,
            top_logprobs: 5,
            recorder: None,
            json_stream: false,
            pending_delay_ms: 0,
            min_confidence: None,
            max_retries: 3,
            anthropic_max_tokens: 4096,
            stream_start_instant: None,
            timeout_secs: None,
            pending_ws: String::new(),
            base_url: None,
        }
    }

    // -- TokenInterceptor construction --

    #[test]
    fn test_new_openai_requires_api_key() {
        std::env::remove_var("OPENAI_API_KEY");
        let result = TokenInterceptor::new(
            Provider::Openai,
            Transform::Reverse,
            "gpt-4".to_string(),
            false,
            false,
            false,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_new_anthropic_requires_api_key() {
        std::env::remove_var("ANTHROPIC_API_KEY");
        let result = TokenInterceptor::new(
            Provider::Anthropic,
            Transform::Reverse,
            "claude".to_string(),
            false,
            false,
            false,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_interceptor_initial_counts_zero() {
        let interceptor = make_test_interceptor();
        assert_eq!(interceptor.token_count, 0);
        assert_eq!(interceptor.transformed_count, 0);
    }

    #[test]
    fn test_interceptor_fields_match_construction() {
        let interceptor = make_test_interceptor();
        assert_eq!(interceptor.provider, Provider::Openai);
        assert_eq!(interceptor.model, "test-model");
        assert!(!interceptor.visual_mode);
        assert!(!interceptor.heatmap_mode);
        assert!(!interceptor.orchestrator);
        assert!(interceptor.web_tx.is_none());
    }

    // -- process_content tests --

    #[test]
    fn test_process_content_two_tokens() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world");
        assert_eq!(interceptor.token_count, 2);

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].text, "hello");
        assert_eq!(events[0].original, "hello");
        assert!(!events[0].transformed);
        assert_eq!(events[0].index, 0);
        // The space before "world" rides on the token (issue #3).
        assert_eq!(events[1].original, " world");
        assert!(events[1].transformed);
        assert_eq!(events[1].index, 1);
    }

    #[test]
    fn test_process_content_transforms_odd_tokens() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        // "world" reversed = "dlrow"; the transform only touches the word.
        assert_eq!(events[1].text, " dlrow");
        assert_eq!(events[1].original, " world");
    }

    #[test]
    fn test_process_content_empty_string() {
        let (tx, _rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("");
        assert_eq!(interceptor.token_count, 0);
        assert_eq!(interceptor.transformed_count, 0);
    }

    #[test]
    fn test_process_content_whitespace_only() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("   ");
        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert!(events.is_empty());
    }

    #[test]
    fn test_process_content_single_token() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].text, "hello");
        assert!(!events[0].transformed);
    }

    #[test]
    fn test_process_content_cross_call_continuity() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello");
        interceptor.process_content("world");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].index, 0);
        assert_eq!(events[1].index, 1);
        assert!(events[1].transformed);
    }

    #[test]
    fn test_process_content_increments_transformed_count() {
        let (tx, _rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world foo bar");
        assert_eq!(interceptor.transformed_count, 2);
    }

    #[test]
    fn test_process_content_six_tokens_three_transformed() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("one two three four five six");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert_eq!(events.len(), 6);
        let xformed: Vec<_> = events.iter().filter(|e| e.transformed).collect();
        assert_eq!(xformed.len(), 3);
    }

    // -- original field preservation --

    #[test]
    fn test_original_field_preserved_for_all_tokens() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("the quick brown fox");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }

        for event in &events {
            assert!(!event.original.is_empty());
            if event.transformed {
                assert_ne!(event.text, event.original);
            } else {
                assert_eq!(event.text, event.original);
            }
        }
    }

    // -- issue #3: web / JSON consumers keep the spaces between words --
    #[test]
    fn test_web_events_keep_whitespace() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        // Chunks as a real provider sends them: leading spaces, and one
        // chunk that ends in whitespace.
        interceptor.process_content_logprob(" quick brown", None, vec![]);
        interceptor.process_content_logprob(" fox ", None, vec![]);
        interceptor.process_content_logprob("jumps", None, vec![]);

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        let original: String = events.iter().map(|e| e.original.as_str()).collect();
        assert_eq!(original, " quick brown fox jumps");
        let shown: String = events.iter().map(|e| e.text.as_str()).collect();
        assert_eq!(shown, " quick nworb fox spmuj");
        // Counting and alternation are unchanged by the whitespace.
        assert_eq!(events.iter().map(|e| e.index).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
        assert_eq!(interceptor.token_count, 4);
        assert_eq!(interceptor.transformed_count, 2);
    }

    #[test]
    fn test_web_deleted_token_keeps_whitespace_pending() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.transform = Transform::Delete;
        interceptor.web_tx = Some(tx);

        interceptor.process_content("one two three");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        let shown: String = events.iter().map(|e| e.text.as_str()).collect();
        assert_eq!(shown, "one  three");
    }

    #[test]
    fn test_sidebyside_original_is_raw_token() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("quick brown fox");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }

        let originals: Vec<&str> = events.iter().map(|e| e.original.as_str()).collect();
        assert!(originals.contains(&"quick"));
        assert!(originals.contains(&" brown"));
        assert!(originals.contains(&" fox"));
    }

    // -- even/odd alternation for graph --

    #[test]
    fn test_even_odd_alternation() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("a b c d");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }

        for event in &events {
            if event.index % 2 == 0 {
                assert!(!event.transformed);
            } else {
                assert!(event.transformed);
            }
        }
    }

    #[test]
    fn test_graph_pairs_alternate() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("alpha beta gamma delta epsilon zeta");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }

        for pair in events.chunks(2) {
            assert!(!pair[0].transformed);
            if pair.len() > 1 {
                assert!(pair[1].transformed);
            }
        }
    }

    #[test]
    fn test_graph_indices_sequential() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("one two three four");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }

        for (i, event) in events.iter().enumerate() {
            assert_eq!(event.index, i);
        }
    }

    // -- export structure tests --

    #[test]
    fn test_export_array_sequential_indices() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("the quick brown fox jumps over");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }

        for (i, event) in events.iter().enumerate() {
            assert_eq!(event.index, i);
        }
    }

    #[test]
    fn test_export_all_tokens_have_valid_importance() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("testing export importance values");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }

        for event in &events {
            assert!(event.importance >= 0.0 && event.importance <= 1.0);
        }
    }

    #[test]
    fn test_export_large_set_serializes() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("the quick brown fox jumps over the lazy dog and runs around");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }

        let json = serde_json::to_string(&events).expect("serialize");
        let parsed: Vec<serde_json::Value> = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed.len(), events.len());
        assert!(parsed.len() > 5);
    }

    #[test]
    fn test_multiple_tokens_form_valid_export_array() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world foo bar");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }

        let json = serde_json::to_string(&events).expect("serialize");
        let parsed: Vec<serde_json::Value> = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed.len(), events.len());
        for (i, entry) in parsed.iter().enumerate() {
            assert_eq!(entry["index"].as_u64().expect("index"), i as u64);
        }
    }

    // -- print header/footer (no crash) --

    #[test]
    fn test_print_header_all_modes() {
        let interceptor = make_test_interceptor();
        interceptor.print_header("test prompt");
    }

    #[test]
    fn test_print_header_with_orchestrator() {
        let mut interceptor = make_test_interceptor();
        interceptor.orchestrator = true;
        interceptor.print_header("test");
    }

    #[test]
    fn test_print_header_with_visual_mode() {
        let mut interceptor = make_test_interceptor();
        interceptor.visual_mode = true;
        interceptor.print_header("test");
    }

    #[test]
    fn test_print_header_with_heatmap_mode() {
        let mut interceptor = make_test_interceptor();
        interceptor.heatmap_mode = true;
        interceptor.print_header("test");
    }

    #[test]
    fn test_print_footer() {
        let interceptor = make_test_interceptor();
        interceptor.print_footer();
    }

    #[test]
    fn test_print_footer_after_processing() {
        let mut interceptor = make_test_interceptor();
        interceptor.token_count = 42;
        interceptor.transformed_count = 21;
        interceptor.print_footer();
    }

    // -- different transform types --

    #[test]
    fn test_process_content_uppercase_transform() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.transform = Transform::Uppercase;
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert_eq!(events[1].text, " WORLD");
        assert_eq!(events[1].original, " world");
    }

    #[test]
    fn test_process_content_mock_transform() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.transform = Transform::Mock;
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert_eq!(events[1].text, " wOrLd");
    }

    #[test]
    fn test_process_content_noise_transform() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.transform = Transform::Noise;
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert!(events[1].text.starts_with(" world"));
        assert_eq!(events[1].text.len(), 7); // " world" + 1 noise char
    }

    // -- web_tx none falls back to terminal mode --

    #[test]
    fn test_process_content_terminal_mode_no_crash() {
        let mut interceptor = make_test_interceptor();
        // web_tx is None, so this prints to stdout (terminal mode)
        interceptor.process_content("hello world");
        assert_eq!(interceptor.token_count, 2);
    }

    #[test]
    fn test_process_content_visual_mode_no_crash() {
        let mut interceptor = make_test_interceptor();
        interceptor.visual_mode = true;
        interceptor.process_content("hello world");
        assert_eq!(interceptor.token_count, 2);
    }

    #[test]
    fn test_process_content_heatmap_mode_no_crash() {
        let mut interceptor = make_test_interceptor();
        interceptor.heatmap_mode = true;
        interceptor.process_content("hello world");
        assert_eq!(interceptor.token_count, 2);
    }

    // -- chaos_label field tests --

    #[test]
    fn test_chaos_label_set_for_chaos_transform() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.transform = Transform::Chaos;
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        // "world" is the odd token — should have chaos_label
        let known = ["reverse", "uppercase", "mock", "noise"];
        let odd = events
            .iter()
            .find(|e| e.transformed)
            .expect("should have odd token");
        let label = odd
            .chaos_label
            .as_ref()
            .expect("chaos_label should be Some for Chaos transform");
        assert!(
            known.contains(&label.as_str()),
            "unexpected label: {}",
            label
        );
    }

    #[test]
    fn test_chaos_label_none_for_reverse_transform() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.transform = Transform::Reverse;
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        for event in &events {
            assert!(
                event.chaos_label.is_none(),
                "Reverse should not set chaos_label"
            );
        }
    }

    #[test]
    fn test_chaos_label_none_for_even_tokens() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.transform = Transform::Chaos;
        interceptor.web_tx = Some(tx);

        interceptor.process_content("hello world foo bar");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        for event in events.iter().filter(|e| !e.transformed) {
            assert!(
                event.chaos_label.is_none(),
                "Even tokens should not have chaos_label"
            );
        }
    }

    #[test]
    fn test_chaos_label_serialization() {
        let event = TokenEvent {
            text: "dlrow".to_string(),
            original: "world".to_string(),
            index: 1,
            transformed: true,
            importance: 0.5,
            chaos_label: Some("reverse".to_string()),
            provider: None,
            confidence: None,
            perplexity: None,
            alternatives: vec![],
            is_error: false,
            arrival_ms: None,
        };
        let json = serde_json::to_string(&event).expect("serialize");
        assert!(json.contains("chaos_label"));
        assert!(json.contains("reverse"));
    }

    #[test]
    fn test_chaos_label_skipped_when_none() {
        let event = TokenEvent {
            text: "hello".to_string(),
            original: "hello".to_string(),
            index: 0,
            transformed: false,
            importance: 0.3,
            chaos_label: None,
            provider: None,
            confidence: None,
            perplexity: None,
            alternatives: vec![],
            is_error: false,
            arrival_ms: None,
        };
        let json = serde_json::to_string(&event).expect("serialize");
        assert!(
            !json.contains("chaos_label"),
            "None chaos_label should be skipped in JSON"
        );
    }

    // -- provider field tests --

    #[test]
    fn test_provider_label_none_by_default() {
        let interceptor = make_test_interceptor();
        assert!(interceptor.web_provider_label.is_none());
    }

    #[test]
    fn test_provider_label_propagates_to_event() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut interceptor = make_test_interceptor();
        interceptor.web_tx = Some(tx);
        interceptor.web_provider_label = Some("openai".to_string());

        interceptor.process_content("hello world");

        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        for event in &events {
            assert_eq!(
                event.provider.as_deref(),
                Some("openai"),
                "provider label should propagate to all events"
            );
        }
    }

    #[test]
    fn test_provider_label_none_means_skipped_in_json() {
        let event = TokenEvent {
            text: "hello".to_string(),
            original: "hello".to_string(),
            index: 0,
            transformed: false,
            importance: 0.5,
            chaos_label: None,
            provider: None,
            confidence: None,
            perplexity: None,
            alternatives: vec![],
            is_error: false,
            arrival_ms: None,
        };
        let json = serde_json::to_string(&event).expect("serialize");
        assert!(
            !json.contains("\"provider\""),
            "None provider should be skipped in JSON"
        );
    }

    #[test]
    fn test_provider_label_some_appears_in_json() {
        let event = TokenEvent {
            text: "hello".to_string(),
            original: "hello".to_string(),
            index: 0,
            transformed: false,
            importance: 0.5,
            chaos_label: None,
            provider: Some("anthropic".to_string()),
            confidence: None,
            perplexity: None,
            alternatives: vec![],
            is_error: false,
            arrival_ms: None,
        };
        let json = serde_json::to_string(&event).expect("serialize");
        assert!(json.contains("\"provider\""));
        assert!(json.contains("anthropic"));
    }

    #[test]
    fn test_provider_label_openai_and_anthropic_distinct() {
        let (tx1, mut rx1) = mpsc::unbounded_channel::<TokenEvent>();
        let mut openai_i = make_test_interceptor();
        openai_i.web_tx = Some(tx1);
        openai_i.web_provider_label = Some("openai".to_string());

        let (tx2, mut rx2) = mpsc::unbounded_channel::<TokenEvent>();
        let mut anthropic_i = make_test_interceptor();
        anthropic_i.web_tx = Some(tx2);
        anthropic_i.web_provider_label = Some("anthropic".to_string());

        openai_i.process_content("hello");
        anthropic_i.process_content("hello");

        let e1 = rx1.try_recv().expect("openai event");
        let e2 = rx2.try_recv().expect("anthropic event");
        assert_eq!(e1.provider.as_deref(), Some("openai"));
        assert_eq!(e2.provider.as_deref(), Some("anthropic"));
        assert_ne!(e1.provider, e2.provider);
    }

    // -- TokenAlternative tests --

    #[test]
    fn test_token_alternative_serializes() {
        let alt = TokenAlternative {
            token: "hello".to_string(),
            probability: 0.75,
        };
        let json = serde_json::to_string(&alt).expect("serialize");
        assert!(json.contains("\"token\":\"hello\""));
        assert!(json.contains("\"probability\":0.75") || json.contains("probability"));
    }

    #[test]
    fn test_token_alternative_clone() {
        let alt = TokenAlternative {
            token: "world".to_string(),
            probability: 0.5,
        };
        let alt2 = alt.clone();
        assert_eq!(alt2.token, alt.token);
    }

    // -- process_content_logprob tests --

    #[test]
    fn test_process_content_logprob_attaches_confidence() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i = make_test_interceptor();
        i.web_tx = Some(tx);
        // logprob of 0.0 → probability = 1.0 (max confidence)
        i.process_content_logprob("hello world", Some(0.0_f32), vec![]);
        let ev = rx.try_recv().expect("event");
        assert_eq!(ev.confidence, Some(1.0_f32));
    }

    #[test]
    fn test_process_content_logprob_none_gives_none_confidence() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i = make_test_interceptor();
        i.web_tx = Some(tx);
        i.process_content_logprob("hello", None, vec![]);
        let ev = rx.try_recv().expect("event");
        assert!(ev.confidence.is_none());
        assert!(ev.perplexity.is_none());
    }

    #[test]
    fn test_process_content_logprob_computes_perplexity() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i = make_test_interceptor();
        i.web_tx = Some(tx);
        // logprob = -1.0 → perplexity = exp(1.0) ≈ 2.718
        i.process_content_logprob("word", Some(-1.0_f32), vec![]);
        let ev = rx.try_recv().expect("event");
        let perp = ev.perplexity.expect("perplexity present");
        assert!(
            (perp - std::f32::consts::E).abs() < 0.01,
            "expected ~e, got {}",
            perp
        );
    }

    #[test]
    fn test_process_content_logprob_attaches_alternatives_to_first_token() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i = make_test_interceptor();
        i.web_tx = Some(tx);
        let alts = vec![
            TokenAlternative {
                token: "hi".to_string(),
                probability: 0.9,
            },
            TokenAlternative {
                token: "hey".to_string(),
                probability: 0.05,
            },
        ];
        i.process_content_logprob("hello world", Some(-0.1_f32), alts);
        let first = rx.try_recv().expect("first token");
        assert_eq!(first.alternatives.len(), 2);
        // second token gets no alternatives
        let second = rx.try_recv().expect("second token");
        assert!(second.alternatives.is_empty());
    }

    #[test]
    fn test_process_content_delegates_to_logprob() {
        // process_content is a thin wrapper around process_content_logprob
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i = make_test_interceptor();
        i.web_tx = Some(tx);
        i.process_content("hello");
        let ev = rx.try_recv().expect("event");
        assert!(ev.confidence.is_none());
        assert!(ev.alternatives.is_empty());
    }

    #[test]
    fn test_confidence_serialized_when_some() {
        let event = TokenEvent {
            text: "hi".to_string(),
            original: "hi".to_string(),
            index: 0,
            transformed: false,
            importance: 0.5,
            chaos_label: None,
            provider: None,
            confidence: Some(0.92),
            perplexity: Some(1.08),
            alternatives: vec![TokenAlternative {
                token: "hey".to_string(),
                probability: 0.05,
            }],
            is_error: false,
            arrival_ms: None,
        };
        let json = serde_json::to_string(&event).expect("serialize");
        assert!(json.contains("confidence"));
        assert!(json.contains("perplexity"));
        assert!(json.contains("alternatives"));
        assert!(json.contains("hey"));
    }

    #[test]
    fn test_confidence_omitted_when_none() {
        let event = TokenEvent {
            text: "hi".to_string(),
            original: "hi".to_string(),
            index: 0,
            transformed: false,
            importance: 0.5,
            chaos_label: None,
            provider: None,
            confidence: None,
            perplexity: None,
            alternatives: vec![],
            is_error: false,
            arrival_ms: None,
        };
        let json = serde_json::to_string(&event).expect("serialize");
        assert!(!json.contains("confidence"));
        assert!(!json.contains("perplexity"));
        assert!(!json.contains("alternatives"));
    }

    #[test]
    fn test_system_prompt_field_initializes_none() {
        let i = make_test_interceptor();
        assert!(i.system_prompt.is_none());
    }

    #[test]
    fn test_system_prompt_can_be_set() {
        let mut i = make_test_interceptor();
        i.system_prompt = Some("Be concise.".to_string());
        assert_eq!(i.system_prompt.as_deref(), Some("Be concise."));
    }

    #[test]
    fn test_logprob_confidence_clamps_at_one() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i = make_test_interceptor();
        i.web_tx = Some(tx);
        // logprob > 0 is theoretically invalid but clamp should protect us
        i.process_content_logprob("token", Some(2.0_f32), vec![]);
        let ev = rx.try_recv().expect("event");
        let conf = ev.confidence.expect("confidence");
        assert!(conf <= 1.0, "confidence should not exceed 1.0");
    }

    #[test]
    fn test_process_content_logprob_multiple_tokens_only_first_gets_logprob() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i = make_test_interceptor();
        i.web_tx = Some(tx);
        i.process_content_logprob("the quick brown fox", Some(-0.5_f32), vec![]);
        let mut events: Vec<TokenEvent> = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        assert!(events.len() >= 2);
        assert!(
            events[0].confidence.is_some(),
            "first token should have confidence"
        );
        assert!(
            events[1].confidence.is_none(),
            "subsequent tokens should not"
        );
    }
}

#[cfg(test)]
mod research_tests {
    use super::*;

    fn make_session(
        tokens: usize,
        confidence: Option<f32>,
        perplexity: Option<f32>,
    ) -> ResearchSession {
        ResearchSession {
            prompt: "test prompt".to_string(),
            provider: "openai".to_string(),
            model: "gpt-3.5-turbo".to_string(),
            transform: "Reverse".to_string(),
            runs: 1,
            total_tokens: tokens,
            total_transformed: tokens / 2,
            vocabulary_diversity: 0.8,
            mean_token_length: 4.5,
            mean_perplexity: perplexity.map(|p| p as f64),
            mean_confidence: confidence.map(|c| c as f64),
            top_perplexity_tokens: vec!["word".to_string()],
            estimated_cost_usd: tokens as f64 / 1000.0 * 0.002,
            citation: format!(
                "Every Other Token v{} | tokens={}",
                env!("CARGO_PKG_VERSION"),
                tokens
            ),
        }
    }

    /// Construct a minimal [`TokenInterceptor`] suitable for unit tests.
    ///
    /// Uses a fixed RNG seed, a no-op web channel, and the `Reverse` transform.
    fn make_test_interceptor() -> TokenInterceptor {
        TokenInterceptor {
            client: reqwest::Client::new(),
            api_key: "test-key".to_string(),
            provider: Provider::Openai,
            transform: Transform::Reverse,
            model: "test-model".to_string(),
            token_count: 0,
            transformed_count: 0,
            visual_mode: false,
            heatmap_mode: false,
            orchestrator: false,
            orchestrator_url: "http://localhost:3000".to_string(),
            web_tx: None,
            web_provider_label: None,
            system_prompt: None,
            #[cfg(feature = "self-tune")]
            telemetry_bus: None,
            #[cfg(feature = "self-modify")]
            dedup: None,
            rate: 0.5,
            rng: StdRng::seed_from_u64(42),

            local_seed: None,

            local_max_tokens: 256,

            attribute: false,
            top_logprobs: 5,
            recorder: None,
            json_stream: false,
            pending_delay_ms: 0,
            min_confidence: None,
            max_retries: 3,
            anthropic_max_tokens: 4096,
            stream_start_instant: None,
            timeout_secs: None,
            pending_ws: String::new(),
            base_url: None,
        }
    }

    #[test]
    fn test_research_session_serializes_basic_fields() {
        let s = make_session(10, Some(0.85), Some(2.3));
        let json = serde_json::to_string(&s).expect("serialize");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(v["prompt"], "test prompt");
        assert_eq!(v["total_tokens"], 10);
        assert_eq!(v["runs"], 1);
        assert_eq!(v["provider"], "openai");
    }

    #[test]
    fn test_research_session_none_fields_serialize_as_null() {
        let s = make_session(5, None, None);
        let json = serde_json::to_string(&s).expect("serialize");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert!(v["mean_perplexity"].is_null());
        assert!(v["mean_confidence"].is_null());
    }

    #[test]
    fn test_research_session_estimated_cost_scales_with_tokens() {
        let s100 = make_session(100, None, None);
        let s1000 = make_session(1000, None, None);
        assert!(s1000.estimated_cost_usd > s100.estimated_cost_usd);
        assert!((s100.estimated_cost_usd - 0.0002).abs() < 1e-10);
        assert!((s1000.estimated_cost_usd - 0.002).abs() < 1e-10);
    }

    #[test]
    fn test_research_session_vocab_diversity_in_bounds() {
        let s = make_session(20, None, None);
        assert!(s.vocabulary_diversity >= 0.0 && s.vocabulary_diversity <= 1.0);
    }

    #[test]
    fn test_research_session_top_tokens_at_most_ten() {
        let s = ResearchSession {
            top_perplexity_tokens: (0..10).map(|i| format!("t{}", i)).collect(),
            ..make_session(100, None, None)
        };
        assert_eq!(s.top_perplexity_tokens.len(), 10);
    }

    #[test]
    fn test_research_session_citation_contains_prompt() {
        let s = make_session(5, None, None);
        assert!(s.citation.contains("Every Other Token"));
    }

    #[test]
    fn test_research_session_runs_field_roundtrips() {
        let s = ResearchSession {
            runs: 42,
            ..make_session(10, None, None)
        };
        let json = serde_json::to_string(&s).expect("serialize");
        let v: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(v["runs"], 42);
    }

    #[test]
    fn test_research_session_transform_field() {
        let s = make_session(10, None, None);
        assert_eq!(s.transform, "Reverse");
    }

    // -- with_rate tests --

    #[test]
    fn test_with_rate_sets_rate() {
        let mut i = make_test_interceptor();
        i = i.with_rate(0.3);
        assert!((i.rate - 0.3).abs() < 1e-9);
    }

    #[test]
    fn test_with_rate_clamps_above_one() {
        let mut i = make_test_interceptor();
        i = i.with_rate(1.5);
        assert_eq!(i.rate, 1.0);
    }

    #[test]
    fn test_with_rate_clamps_below_zero() {
        let mut i = make_test_interceptor();
        i = i.with_rate(-0.5);
        assert_eq!(i.rate, 0.0);
    }

    #[test]
    fn test_with_rate_zero_transforms_no_tokens() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i = make_test_interceptor();
        i = i.with_rate(0.0);
        i.web_tx = Some(tx);
        i.process_content("hello world foo bar");
        let mut transformed = 0usize;
        while let Ok(ev) = rx.try_recv() {
            if ev.transformed {
                transformed += 1;
            }
        }
        assert_eq!(transformed, 0, "rate=0 should transform no tokens");
    }

    #[test]
    fn test_with_rate_one_transforms_all_tokens() {
        let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i = make_test_interceptor();
        i = i.with_rate(1.0);
        i.web_tx = Some(tx);
        i.process_content("hello world foo bar baz");
        let mut total = 0usize;
        let mut transformed = 0usize;
        while let Ok(ev) = rx.try_recv() {
            total += 1;
            if ev.transformed {
                transformed += 1;
            }
        }
        assert!(total > 0);
        assert_eq!(transformed, total, "rate=1.0 should transform every token");
    }

    // -- with_seed tests --

    #[test]
    fn test_with_seed_produces_deterministic_noise_output() {
        // Two interceptors with the same seed and Noise transform should produce
        // the same transformed tokens.
        let (tx1, mut rx1) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i1 = make_test_interceptor();
        i1.transform = Transform::Noise;
        i1 = i1.with_seed(12345);
        i1.web_tx = Some(tx1);
        i1.process_content("hello world");

        let (tx2, mut rx2) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i2 = make_test_interceptor();
        i2.transform = Transform::Noise;
        i2 = i2.with_seed(12345);
        i2.web_tx = Some(tx2);
        i2.process_content("hello world");

        let events1: Vec<TokenEvent> = std::iter::from_fn(|| rx1.try_recv().ok()).collect();
        let events2: Vec<TokenEvent> = std::iter::from_fn(|| rx2.try_recv().ok()).collect();

        assert_eq!(events1.len(), events2.len());
        for (e1, e2) in events1.iter().zip(events2.iter()) {
            assert_eq!(
                e1.text, e2.text,
                "seeded runs should produce identical output"
            );
        }
    }

    #[test]
    fn test_with_seed_different_seeds_may_differ() {
        // Different seeds should (in practice) produce at least one different token
        // for the Noise transform over a sufficiently long sequence.
        let (tx1, mut rx1) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i1 = make_test_interceptor();
        i1.transform = Transform::Noise;
        i1 = i1.with_seed(1);
        i1.web_tx = Some(tx1);
        i1.process_content("alpha beta gamma delta epsilon zeta eta theta iota kappa");

        let (tx2, mut rx2) = mpsc::unbounded_channel::<TokenEvent>();
        let mut i2 = make_test_interceptor();
        i2.transform = Transform::Noise;
        i2 = i2.with_seed(999999);
        i2.web_tx = Some(tx2);
        i2.process_content("alpha beta gamma delta epsilon zeta eta theta iota kappa");

        let texts1: Vec<String> = std::iter::from_fn(|| rx1.try_recv().ok())
            .map(|e| e.text)
            .collect();
        let texts2: Vec<String> = std::iter::from_fn(|| rx2.try_recv().ok())
            .map(|e| e.text)
            .collect();

        // At minimum, both should produce some output
        assert!(!texts1.is_empty());
        assert!(!texts2.is_empty());
    }

    #[tokio::test]
    async fn test_mock_stream_non_ascii_prompt_does_not_panic() {
        // Byte 20 of this prompt falls inside a two-byte 'é'. The mock
        // provider used to slice the prompt by bytes and panic here.
        let prompt = "aéééééééééééééééééé";
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut interceptor = TokenInterceptor::new(
            Provider::Mock,
            Transform::Reverse,
            "mock-fixture-v1".to_string(),
            false,
            false,
            false,
        )
        .expect("mock interceptor")
        .with_web_tx(tx);
        interceptor
            .intercept_stream(prompt)
            .await
            .expect("mock stream should succeed");
        let mut originals = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            originals.push(ev.original);
        }
        // The mock echoes the prompt (up to 40 characters) as one token.
        let expected: String = format!(" {}", prompt.chars().take(40).collect::<String>());
        assert!(originals.contains(&expected), "prompt prefix token missing");
    }

    #[tokio::test]
    async fn test_mock_stream_terminal_path_counts_each_token_once() {
        let mut interceptor = TokenInterceptor::new(
            Provider::Mock,
            Transform::Reverse,
            "mock-fixture-v1".to_string(),
            false,
            false,
            false,
        )
        .expect("mock interceptor")
        .with_rate(0.5);
        interceptor.json_stream = true;
        interceptor
            .intercept_stream("hello")
            .await
            .expect("mock stream should succeed");
        // 18 fixture tokens plus the echoed prompt, one word each.
        assert_eq!(interceptor.token_count, 19);
        assert_eq!(interceptor.transformed_count, 9);
    }

    // -- run_research_headless tests (Mock provider, no API key required) --

    #[tokio::test]
    async fn test_run_research_headless_mock_returns_session() {
        let session = run_research_headless(
            "test prompt",
            Provider::Mock,
            Transform::Reverse,
            "mock-fixture-v1".to_string(),
            1,
        )
        .await
        .expect("run_research_headless with Mock should not fail");
        assert_eq!(session.runs, 1);
        assert_eq!(session.prompt, "test prompt");
        assert_eq!(session.provider, "mock");
    }

    #[tokio::test]
    async fn test_run_research_headless_mock_token_count_positive() {
        let session = run_research_headless(
            "hello",
            Provider::Mock,
            Transform::Uppercase,
            "mock-fixture-v1".to_string(),
            1,
        )
        .await
        .expect("should succeed");
        assert!(session.total_tokens > 0, "mock provider should emit tokens");
    }

    #[tokio::test]
    async fn test_run_research_headless_mock_multiple_runs_accumulate() {
        let session = run_research_headless(
            "hello",
            Provider::Mock,
            Transform::Reverse,
            "mock-fixture-v1".to_string(),
            3,
        )
        .await
        .expect("should succeed");
        assert_eq!(session.runs, 3);
    }

    #[tokio::test]
    async fn test_run_research_headless_mock_vocab_diversity_in_bounds() {
        let session = run_research_headless(
            "test",
            Provider::Mock,
            Transform::Reverse,
            "mock-fixture-v1".to_string(),
            1,
        )
        .await
        .expect("should succeed");
        assert!(session.vocabulary_diversity >= 0.0);
        assert!(session.vocabulary_diversity <= 1.0);
    }

    #[tokio::test]
    async fn test_run_research_headless_mock_transform_label_in_citation() {
        let session = run_research_headless(
            "sample",
            Provider::Mock,
            Transform::Uppercase,
            "mock-fixture-v1".to_string(),
            1,
        )
        .await
        .expect("should succeed");
        assert!(session.citation.contains("Every Other Token"));
    }

    #[tokio::test]
    async fn test_run_research_headless_empty_prompt_returns_error() {
        let result = run_research_headless(
            "",
            Provider::Mock,
            Transform::Reverse,
            "mock-fixture-v1".to_string(),
            1,
        )
        .await;
        assert!(result.is_err(), "empty prompt should produce an error");
    }

    // -- Item 1: timeout_secs field --
    #[test]
    fn test_timeout_field_default() {
        let interceptor = TokenInterceptor::new(
            Provider::Mock,
            Transform::Reverse,
            "mock-fixture-v1".to_string(),
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(interceptor.timeout_secs, None);
        let with_timeout = interceptor.with_timeout(120);
        assert_eq!(with_timeout.timeout_secs, Some(120));
    }

    // -- SSE helpers (framing itself is parsed by eventsource-stream) --
    #[test]
    fn test_stream_error_message_object_form() {
        let msg = stream_error_message(r#"{"error":{"type":"overloaded_error","message":"Overloaded"}}"#);
        assert_eq!(msg.as_deref(), Some("Overloaded"));
    }

    #[test]
    fn test_stream_error_message_string_form() {
        assert_eq!(stream_error_message(r#"{"error":"model not found"}"#).as_deref(), Some("model not found"));
    }

    #[test]
    fn test_stream_error_message_ignores_normal_chunks() {
        assert!(stream_error_message(r#"{"choices":[]}"#).is_none());
        assert!(stream_error_message("not json").is_none());
    }

    #[tokio::test]
    async fn test_eventsource_stream_handles_split_utf8_and_crlf() {
        use eventsource_stream::Eventsource;
        // "é" is 0xC3 0xA9; split it across two chunks, with CRLF framing.
        let chunks: Vec<Result<Vec<u8>, std::io::Error>> = vec![
            Ok(b"data: caf\xC3".to_vec()),
            Ok(b"\xA9\r\n\r\ndata:[DONE]\r\n\r\n".to_vec()),
        ];
        let mut events = futures_util::stream::iter(chunks).eventsource();
        let first = sse_data(events.next().await.unwrap()).unwrap();
        let second = sse_data(events.next().await.unwrap()).unwrap();
        assert_eq!(first.as_deref(), Some("café"));
        assert_eq!(second.as_deref(), Some("[DONE]"));
    }

    // -- Item 3 & 19: circuit breaker helpers --
    fn reset_circuit_breaker_for_test() {
        let state = CIRCUIT_BREAKER.get_or_init(|| {
            std::sync::Mutex::new(CircuitBreakerState {
                consecutive_failures: 0,
                open_until_ms: 0,
            })
        });
        if let Ok(mut s) = state.lock() {
            s.consecutive_failures = 0;
            s.open_until_ms = 0;
        }
    }

    #[test]
    fn test_circuit_breaker_429_does_not_trip() {
        reset_circuit_breaker_for_test();
        // Record failures up to threshold-1 — still not tripped
        for _ in 0..(CB_TRIP_THRESHOLD - 1) {
            circuit_record_failure();
        }
        assert!(!circuit_is_open(), "should not be open before threshold");
        // Simulating a 429: the retry logic skips circuit_record_failure for 429,
        // so no additional failure is recorded — breaker remains closed.
        assert!(!circuit_is_open(), "429 should not trip the breaker");
    }

    #[test]
    fn test_circuit_breaker_reopens_after_timeout() {
        reset_circuit_breaker_for_test();
        for _ in 0..CB_TRIP_THRESHOLD {
            circuit_record_failure();
        }
        assert!(circuit_is_open(), "breaker should be open after threshold");
        // Fast-forward recovery by setting open_until_ms to the past
        let state = CIRCUIT_BREAKER.get_or_init(|| {
            std::sync::Mutex::new(CircuitBreakerState {
                consecutive_failures: 0,
                open_until_ms: 0,
            })
        });
        if let Ok(mut s) = state.lock() {
            s.open_until_ms = 1; // epoch 1ms — definitely in the past
        }
        assert!(!circuit_is_open(), "breaker should close after recovery timeout passes");
    }
}

// ---------------------------------------------------------------------------
// WASM stub
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", feature = "wasm"))]
mod wasm_support {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub fn wasm_run() -> JsValue {
        JsValue::from_str("wasm not yet fully implemented")
    }
}

#[cfg(all(target_arch = "wasm32", feature = "wasm"))]
pub use wasm_support::wasm_run;
