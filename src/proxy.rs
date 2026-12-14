use crate::cache_pin::{
    apply_gear2_effort_low, now_unix_secs, promote_anthropic_1h_ttl, CachePinTracker, PrefixHash,
};
use crate::classifier::{
    check_long_context_cliff_tokens, classify_request, ClassificationResult, ComplexityTier,
};
use crate::ledger::{detect_git_context, LedgerHandle, LedgerRecord};
use crate::pricing::{
    break_even_prefix_tokens, compute_cost_micro_usd, format_micro_usd, CostBreakdown, Provider,
    RateCatalog, TokenUsage,
};
use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Router,
};
use bytes::Bytes;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use uuid::Uuid;

pub const SPECULATIVE_BUFFER_LIMIT_BYTES: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProxyMode {
    DryRun,
    Enforce,
}

impl ProxyMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProxyMode::DryRun => "dry-run",
            ProxyMode::Enforce => "enforce",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub mode: ProxyMode,
    pub cross_provider: bool,
    pub openai_upstream: String,
    pub anthropic_upstream: String,
    pub local_vllm_upstream: String,
    pub local_ollama_upstream: String,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            mode: ProxyMode::DryRun,
            cross_provider: false,
            openai_upstream: std::env::var("TOKEN_ROUTER_OPENAI_UPSTREAM")
                .unwrap_or_else(|_| "https://api.openai.com".to_string()),
            anthropic_upstream: std::env::var("TOKEN_ROUTER_ANTHROPIC_UPSTREAM")
                .unwrap_or_else(|_| "https://api.anthropic.com".to_string()),
            local_vllm_upstream: "http://127.0.0.1:8000".to_string(),
            local_ollama_upstream: "http://127.0.0.1:11434".to_string(),
        }
    }
}

pub struct ProxyState {
    pub config: ProxyConfig,
    pub catalog: RateCatalog,
    pub cache_pin: CachePinTracker,
    pub ledger: Arc<LedgerHandle>,
    pub client: reqwest::Client,
    pub repo_slug: String,
    pub git_branch: String,
}

impl ProxyState {
    pub fn new(config: ProxyConfig, catalog: RateCatalog, ledger: Arc<LedgerHandle>) -> Self {
        let client = reqwest::Client::builder()
            .http2_adaptive_window(true)
            .pool_max_idle_per_host(32)
            .build()
            .expect("failed to build reqwest HTTP/2 client");

        let (repo_slug, git_branch) = detect_git_context(None);

        Self {
            config,
            catalog,
            cache_pin: CachePinTracker::new(),
            ledger,
            client,
            repo_slug,
            git_branch,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RoutingDecision {
    pub requested_model: String,
    pub planned_model: String,
    pub actual_model_to_send: String,
    pub gear: String,
    pub cache_status: String,
    pub cache_break_prevented: bool,
    pub promote_1h: bool,
    pub apply_gear2_effort: bool,
    pub h_sys: PrefixHash,
    pub classification: ClassificationResult,
    pub warm_prefix_tokens: u64,
    pub is_warm: bool,
    pub break_even_p_star: Option<u64>,
    pub provider: Provider,
    pub planned_provider: Provider,
}

/// Core routing decision engine combining complexity scoring, long-context cliff guards,
/// KV-cache break-even math, Anthropic 1h TTL promotion, and Gear-2 effort modulation.
pub fn decide_route(
    payload: &Value,
    raw_len: usize,
    endpoint_provider: Provider,
    catalog: &RateCatalog,
    cache_pin: &CachePinTracker,
    config: &ProxyConfig,
    now_secs: u64,
) -> RoutingDecision {
    let requested_model = payload
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("unknown")
        .to_string();

    let classification = classify_request(payload, raw_len);
    let requested_rate = catalog.get(&requested_model);
    let provider = requested_rate
        .map(|r| r.provider)
        .unwrap_or(endpoint_provider);
    let ttl_secs = requested_rate
        .map(|r| r.default_cache_ttl_secs)
        .unwrap_or(300);

    let obs = cache_pin.observe(payload, &requested_model, ttl_secs, now_secs);

    let mut planned_model = requested_model.clone();
    let mut planned_provider = provider;
    let mut gear = "passthrough".to_string();
    let mut cache_status = if obs.is_warm { "hit" } else { "miss" }.to_string();
    let mut cache_break_prevented = false;
    let mut apply_gear2_effort = false;
    let mut break_even_p_star = None;

    let promote_1h = provider == Provider::Anthropic && obs.should_promote_1h;
    if promote_1h {
        cache_status = "ttl-1h-promoted".to_string();
    }

    // Expected output tokens estimate (conservative default 125 for short/simple turns,
    // or caller max_tokens capped at 512 for break-even calculation).
    let expected_output = payload
        .get("max_tokens")
        .or_else(|| payload.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .map(|m| m.min(256))
        .unwrap_or(125);

    let delta_input = classification
        .signals
        .estimated_tokens
        .saturating_sub(obs.warm_prefix_tokens);

    if let Some(req_rate) = requested_rate {
        if classification.tier != ComplexityTier::Frontier && !obs.is_escalated {
            if let Some(candidate) =
                catalog.select_downgrade_candidate(&requested_model, config.cross_provider)
            {
                let cliff = check_long_context_cliff_tokens(
                    &candidate.model_id,
                    classification.signals.estimated_tokens,
                );

                if !cliff.blocked {
                    let p_star =
                        break_even_prefix_tokens(req_rate, candidate, expected_output, delta_input);
                    break_even_p_star = p_star;

                    let breaks_cache = obs.is_warm
                        && p_star.is_some_and(|p| obs.warm_prefix_tokens > p);

                    if breaks_cache {
                        // KV-Cache Break-Even Trap: block Gear-1 downgrade and pivot to Gear-2 effort!
                        cache_break_prevented = true;
                        cache_status = "warm-protected".to_string();
                        if req_rate.supports_anthropic_effort || req_rate.supports_reasoning_effort
                        {
                            gear = "gear-2-effort".to_string();
                            apply_gear2_effort = true;
                        } else {
                            gear = "cache-pin-guard".to_string();
                        }
                    } else {
                        // Safe Gear-1 divert
                        planned_model = candidate.model_id.clone();
                        planned_provider = candidate.provider;
                        gear = "gear-1-divert".to_string();
                    }
                } else if req_rate.supports_anthropic_effort || req_rate.supports_reasoning_effort {
                    // Long-context cliff blocked Gear-1; fall back to cache-safe Gear-2 effort
                    gear = "gear-2-effort".to_string();
                    apply_gear2_effort = true;
                }
            } else if req_rate.supports_anthropic_effort || req_rate.supports_reasoning_effort {
                gear = "gear-2-effort".to_string();
                apply_gear2_effort = true;
            }
        }
    }

    let actual_model_to_send = match config.mode {
        ProxyMode::DryRun => requested_model.clone(),
        ProxyMode::Enforce => planned_model.clone(),
    };

    RoutingDecision {
        requested_model,
        planned_model,
        actual_model_to_send,
        gear,
        cache_status,
        cache_break_prevented,
        promote_1h,
        apply_gear2_effort,
        h_sys: obs.h_sys,
        classification,
        warm_prefix_tokens: obs.warm_prefix_tokens,
        is_warm: obs.is_warm,
        break_even_p_star,
        provider,
        planned_provider,
    }
}

/// Stateful `O(n)` incremental JSON/tool-call schema validator for the 8 KB speculative SSE ring buffer.
#[derive(Debug, Default)]
pub struct IncrementalJsonValidator {
    stack: Vec<u8>,
    in_string: bool,
    escape_next: bool,
    started: bool,
    failed: bool,
    seen_bytes: usize,
    raw_accum: String,
}

impl IncrementalJsonValidator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a chunk of JSON argument delta in O(n) time. Returns `false` if invalid syntax is detected.
    pub fn feed(&mut self, fragment: &str) -> bool {
        if self.failed {
            return false;
        }
        self.seen_bytes += fragment.len();
        if self.raw_accum.len() < SPECULATIVE_BUFFER_LIMIT_BYTES {
            self.raw_accum.push_str(fragment);
        }

        for b in fragment.bytes() {
            if self.in_string {
                if self.escape_next {
                    self.escape_next = false;
                    continue;
                }
                match b {
                    b'\\' => self.escape_next = true,
                    b'"' => self.in_string = false,
                    0x00..=0x1F => {
                        // Unescaped control character inside JSON string is invalid
                        self.failed = true;
                        return false;
                    }
                    _ => {}
                }
                continue;
            }

            if b.is_ascii_whitespace() {
                continue;
            }

            if !self.started {
                if b != b'{' && b != b'[' {
                    self.failed = true;
                    return false;
                }
                self.started = true;
            }

            match b {
                b'"' => self.in_string = true,
                b'{' => self.stack.push(b'}'),
                b'[' => self.stack.push(b']'),
                b'}' | b']' => {
                    if self.stack.pop() != Some(b) {
                        self.failed = true;
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    pub fn has_failed(&self) -> bool {
        self.failed
    }

    pub fn has_started(&self) -> bool {
        self.started
    }

    /// Returns true if we saw at least one root JSON container and all braces/strings are balanced
    /// AND the accumulated payload parses as valid JSON.
    pub fn is_valid_complete(&self) -> bool {
        if self.failed || !self.started || self.in_string || !self.stack.is_empty() {
            return false;
        }
        serde_json::from_str::<Value>(&self.raw_accum).is_ok()
    }
}

/// Wire sanitizer: strips non-final `usage` fields on Gemini OpenAI-compat SSE chunks
/// where `choices` still contains streaming deltas (`finish_reason == null`).
pub fn sanitize_gemini_sse_chunk(data_json: &str) -> String {
    let Ok(mut val) = serde_json::from_str::<Value>(data_json) else {
        return data_json.to_string();
    };

    let has_non_final_choice = val
        .get("choices")
        .and_then(|c| c.as_array())
        .map(|arr| {
            arr.iter()
                .any(|ch| ch.get("finish_reason").map(|f| f.is_null()).unwrap_or(true))
        })
        .unwrap_or(false);

    if has_non_final_choice && val.get("usage").is_some() {
        if let Some(obj) = val.as_object_mut() {
            obj.remove("usage");
        }
        return val.to_string();
    }

    data_json.to_string()
}

/// Wire sanitizer: translates Anthropic SSE `content_block_delta` / `message_stop` JSON into
/// OpenAI-compatible `chat.completion.chunk` SSE JSON for cross-provider routing.
pub fn translate_anthropic_sse_to_openai(
    anthropic_json: &str,
    model: &str,
    chunk_id: &str,
) -> Option<String> {
    let val: Value = serde_json::from_str(anthropic_json).ok()?;
    let event_type = val.get("type").and_then(|t| t.as_str())?;

    match event_type {
        "content_block_delta" => {
            let delta = val.get("delta")?;
            let delta_type = delta.get("type").and_then(|t| t.as_str())?;
            if delta_type == "text_delta" {
                let text = delta.get("text").and_then(|t| t.as_str()).unwrap_or("");
                let out = json!({
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": text },
                        "finish_reason": Value::Null
                    }]
                });
                Some(out.to_string())
            } else if delta_type == "input_json_delta" {
                let partial = delta
                    .get("partial_json")
                    .and_then(|t| t.as_str())
                    .unwrap_or("");
                let out = json!({
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "arguments": partial }
                            }]
                        },
                        "finish_reason": Value::Null
                    }]
                });
                Some(out.to_string())
            } else {
                None
            }
        }
        "message_stop" => {
            let out = json!({
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            });
            Some(out.to_string())
        }
        _ => None,
    }
}

pub fn build_router(state: Arc<ProxyState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/chat/completions", post(openai_chat_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .with_state(state)
}

async fn health_handler() -> impl IntoResponse {
    (StatusCode::OK, "ok")
}

async fn openai_chat_handler(
    State(state): State<Arc<ProxyState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy_request(state, headers, body, Provider::OpenAI, "/v1/chat/completions").await
}

async fn anthropic_messages_handler(
    State(state): State<Arc<ProxyState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy_request(state, headers, body, Provider::Anthropic, "/v1/messages").await
}

async fn handle_proxy_request(
    state: Arc<ProxyState>,
    req_headers: HeaderMap,
    raw_body: Bytes,
    endpoint_provider: Provider,
    path: &str,
) -> Response {
    let t0 = Instant::now();
    let now_secs = now_unix_secs();

    // Parse with simd-json into serde_json::Value for sub-millisecond routing
    let mut owned_bytes = raw_body.to_vec();
    let mut payload: Value = match simd_json::serde::from_slice(&mut owned_bytes) {
        Ok(v) => v,
        Err(_) => match serde_json::from_slice(&raw_body) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("invalid JSON request body: {e}"),
                )
                    .into_response();
            }
        },
    };

    let mut decision = decide_route(
        &payload,
        raw_body.len(),
        endpoint_provider,
        &state.catalog,
        &state.cache_pin,
        &state.config,
        now_secs,
    );

    let is_stream = payload
        .get("stream")
        .and_then(|s| s.as_bool())
        .unwrap_or(false);

    // Prepare outbound payload bytes:
    // - In DryRun mode: forward the EXACT original payload bytes untouched!
    // - In Enforce mode: apply model swap, 1h TTL promotion, Gear-2 effort, and OpenAI stream_options.
    let outbound_bytes: Bytes = if state.config.mode == ProxyMode::DryRun {
        raw_body.clone()
    } else {
        if decision.gear == "gear-1-divert" {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("model".to_string(), json!(decision.planned_model));
            }
        }
        if decision.apply_gear2_effort {
            apply_gear2_effort_low(&mut payload, decision.provider);
        }
        if decision.promote_1h {
            promote_anthropic_1h_ttl(&mut payload);
        }
        if endpoint_provider == Provider::OpenAI && is_stream {
            if let Some(obj) = payload.as_object_mut() {
                obj.entry("stream_options".to_string())
                    .or_insert_with(|| json!({ "include_usage": true }));
            }
        }
        Bytes::from(serde_json::to_vec(&payload).unwrap_or_else(|_| raw_body.to_vec()))
    };

    let upstream_url = resolve_upstream_url(
        &state.config,
        endpoint_provider,
        if state.config.mode == ProxyMode::Enforce {
            decision.planned_provider
        } else {
            endpoint_provider
        },
        path,
    );

    let routing_overhead_us = t0.elapsed().as_micros() as i64;

    // Forward caller auth headers directly (ZERO KEY CUSTODY)
    let upstream_resp = match send_upstream(
        &state.client,
        &upstream_url,
        &req_headers,
        outbound_bytes,
    )
    .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                format!("upstream proxy error: {e}"),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(upstream_resp.status().as_u16())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let resp_content_type = upstream_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();

    // Speculative SSE Engine:
    // When enforcing a Gear-1 downgrade on a streaming tool/JSON request, buffer up to 8 KB
    // with stateful O(n) incremental JSON validation and silently rescue on frontier if invalid.
    let use_speculative_sse = state.config.mode == ProxyMode::Enforce
        && is_stream
        && decision.gear == "gear-1-divert"
        && decision.classification.signals.expects_json_or_tools;

    if use_speculative_sse {
        let mut stream = upstream_resp.bytes_stream();
        let mut ring_chunks: Vec<Bytes> = Vec::new();
        let mut buffered_bytes: usize = 0;
        let mut validator = IncrementalJsonValidator::new();
        let mut needs_rescue = false;

        while let Some(next_item) = stream.next().await {
            match next_item {
                Ok(chunk) => {
                    buffered_bytes += chunk.len();
                    let text = String::from_utf8_lossy(&chunk);
                    for line in text.lines() {
                        if let Some(data) = line.strip_prefix("data: ") {
                            let trimmed = data.trim();
                            if trimmed == "[DONE]" {
                                continue;
                            }
                            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                                // Extract OpenAI tool_calls arguments or Anthropic partial_json
                                if let Some(args) = extract_tool_json_delta(&v) {
                                    if !validator.feed(&args) {
                                        needs_rescue = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    ring_chunks.push(chunk);

                    if needs_rescue {
                        break;
                    }
                    if buffered_bytes >= SPECULATIVE_BUFFER_LIMIT_BYTES {
                        break;
                    }
                }
                Err(_) => {
                    needs_rescue = true;
                    break;
                }
            }
        }

        // If stream finished within 8 KB window, ensure JSON is complete & valid
        if !needs_rescue
            && buffered_bytes < SPECULATIVE_BUFFER_LIMIT_BYTES
            && validator.has_started()
            && !validator.is_valid_complete()
        {
            needs_rescue = true;
        }

        if needs_rescue {
            // Silently discard buffer, cache h_sys in 10-minute escalation map, retry on frontier!
            state.cache_pin.record_escalation(decision.h_sys, now_secs);
            decision.gear = "gear-1-rescued".to_string();
            decision.actual_model_to_send = decision.requested_model.clone();
            decision.planned_model = decision.requested_model.clone();

            let frontier_url = resolve_upstream_url(
                &state.config,
                endpoint_provider,
                endpoint_provider,
                path,
            );
            let retry_resp = match send_upstream(
                &state.client,
                &frontier_url,
                &req_headers,
                raw_body.clone(),
            )
            .await
            {
                Ok(r) => r,
                Err(e) => {
                    return (
                        StatusCode::BAD_GATEWAY,
                        format!("frontier rescue upstream error: {e}"),
                    )
                        .into_response();
                }
            };

            let retry_status = StatusCode::from_u16(retry_resp.status().as_u16())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            let retry_ct = retry_resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("text/event-stream")
                .to_string();

            let usage = estimate_fallback_usage(&decision, 150);
            let costs = compute_decision_costs(&state, &decision, &usage);
            record_to_ledger(&state, &decision, &usage, &costs, routing_overhead_us, now_secs);

            let body_stream = retry_resp.bytes_stream().map(|res| {
                res.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
            });
            return build_response_with_tr_headers(
                retry_status,
                &retry_ct,
                Body::from_stream(body_stream),
                &state.config.mode,
                &decision,
                &costs,
                routing_overhead_us,
            );
        }

        // Valid inside 8 KB window: flush buffered chunks and stream remaining chunks seamlessly!
        let usage = estimate_fallback_usage(&decision, 150);
        let costs = compute_decision_costs(&state, &decision, &usage);
        record_to_ledger(&state, &decision, &usage, &costs, routing_overhead_us, now_secs);

        let prefix_stream = tokio_stream::iter(ring_chunks.into_iter().map(Ok::<Bytes, std::io::Error>));
        let tail_stream = stream.map(|res| {
            res.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
        });
        let combined = prefix_stream.chain(tail_stream);

        return build_response_with_tr_headers(
            status,
            &resp_content_type,
            Body::from_stream(combined),
            &state.config.mode,
            &decision,
            &costs,
            routing_overhead_us,
        );
    }

    if is_stream {
        // Zero-copy pass-through streaming for prose / non-speculative SSE
        let usage = estimate_fallback_usage(&decision, 150);
        let costs = compute_decision_costs(&state, &decision, &usage);
        record_to_ledger(&state, &decision, &usage, &costs, routing_overhead_us, now_secs);

        let body_stream = upstream_resp.bytes_stream().map(|res| {
            res.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
        });

        return build_response_with_tr_headers(
            status,
            &resp_content_type,
            Body::from_stream(body_stream),
            &state.config.mode,
            &decision,
            &costs,
            routing_overhead_us,
        );
    }

    // Non-streaming JSON response: extract exact upstream usage tokens when returned.
    let resp_bytes = match upstream_resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                format!("failed reading upstream body: {e}"),
            )
                .into_response();
        }
    };

    let usage = extract_usage_from_response(&resp_bytes, &decision)
        .unwrap_or_else(|| estimate_fallback_usage(&decision, 125));
    let costs = compute_decision_costs(&state, &decision, &usage);
    record_to_ledger(&state, &decision, &usage, &costs, routing_overhead_us, now_secs);

    build_response_with_tr_headers(
        status,
        &resp_content_type,
        Body::from(resp_bytes),
        &state.config.mode,
        &decision,
        &costs,
        routing_overhead_us,
    )
}

fn resolve_upstream_url(
    config: &ProxyConfig,
    endpoint_provider: Provider,
    target_provider: Provider,
    path: &str,
) -> String {
    let base = match target_provider {
        Provider::LocalVllm => &config.local_vllm_upstream,
        Provider::LocalOllama => &config.local_ollama_upstream,
        Provider::Anthropic => &config.anthropic_upstream,
        _ => match endpoint_provider {
            Provider::Anthropic => &config.anthropic_upstream,
            _ => &config.openai_upstream,
        },
    };
    format!("{}{}", base.trim_end_matches('/'), path)
}

async fn send_upstream(
    client: &reqwest::Client,
    url: &str,
    incoming_headers: &HeaderMap,
    body: Bytes,
) -> Result<reqwest::Response, reqwest::Error> {
    let mut req = client.post(url).body(body);

    // Forward auth & vendor protocol headers without ever storing or logging them.
    for key in [
        "authorization",
        "x-api-key",
        "anthropic-version",
        "anthropic-beta",
        "openai-organization",
        "openai-project",
    ] {
        if let Some(val) = incoming_headers.get(key) {
            if let Ok(s) = val.to_str() {
                req = req.header(key, s);
            }
        }
    }
    req = req.header("content-type", "application/json");
    req.send().await
}

fn extract_tool_json_delta(val: &Value) -> Option<String> {
    // OpenAI SSE chunk: choices[0].delta.tool_calls[0].function.arguments
    if let Some(args) = val
        .pointer("/choices/0/delta/tool_calls/0/function/arguments")
        .and_then(|v| v.as_str())
    {
        return Some(args.to_string());
    }
    // Anthropic SSE chunk: delta.partial_json
    if let Some(partial) = val
        .pointer("/delta/partial_json")
        .and_then(|v| v.as_str())
    {
        return Some(partial.to_string());
    }
    None
}

fn extract_usage_from_response(resp_bytes: &[u8], decision: &RoutingDecision) -> Option<TokenUsage> {
    let val: Value = serde_json::from_slice(resp_bytes).ok()?;
    let usage = val.get("usage")?;

    // OpenAI format
    if let Some(prompt_tokens) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
        let cached = usage
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let output = usage
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        return Some(TokenUsage {
            uncached_input_tokens: prompt_tokens.saturating_sub(cached),
            cache_read_tokens: cached,
            cache_write_tokens: 0,
            cache_write_1h: decision.promote_1h,
            output_tokens: output,
        });
    }

    // Anthropic format
    if let Some(input_tokens) = usage.get("input_tokens").and_then(|v| v.as_u64()) {
        let cache_read = usage
            .get("cache_read_input_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let cache_write = usage
            .get("cache_creation_input_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let output = usage
            .get("output_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        return Some(TokenUsage {
            uncached_input_tokens: input_tokens,
            cache_read_tokens: cache_read,
            cache_write_tokens: cache_write,
            cache_write_1h: decision.promote_1h,
            output_tokens: output,
        });
    }

    None
}

fn estimate_fallback_usage(decision: &RoutingDecision, output_tokens: u64) -> TokenUsage {
    let total_in = decision.classification.signals.estimated_tokens;
    let cache_read = if decision.is_warm {
        decision.warm_prefix_tokens.min(total_in)
    } else {
        0
    };
    TokenUsage {
        uncached_input_tokens: total_in.saturating_sub(cache_read),
        cache_read_tokens: cache_read,
        cache_write_tokens: 0,
        cache_write_1h: decision.promote_1h,
        output_tokens,
    }
}

fn compute_decision_costs(
    state: &ProxyState,
    decision: &RoutingDecision,
    usage: &TokenUsage,
) -> CostBreakdown {
    let baseline_rate = match state.catalog.get(&decision.requested_model) {
        Some(r) => r,
        None => return CostBreakdown::default(),
    };
    let baseline_micro = compute_cost_micro_usd(baseline_rate, usage);

    // In DryRun, compute exact counterfactual cost of the planned route so users see real savings.
    // In Enforce, compute actual cost of the executed model.
    let target_model = match state.config.mode {
        ProxyMode::DryRun => &decision.planned_model,
        ProxyMode::Enforce => &decision.actual_model_to_send,
    };

    let target_rate = state.catalog.get(target_model).unwrap_or(baseline_rate);

    let mut effective_usage = *usage;
    if decision.apply_gear2_effort {
        // Gear-2 effort="low" trims reasoning/output tokens by ~40% while preserving warm KV cache.
        effective_usage.output_tokens = (usage.output_tokens * 60) / 100;
    }

    let actual_micro = compute_cost_micro_usd(target_rate, &effective_usage);
    CostBreakdown::from_costs(baseline_micro, actual_micro)
}

fn record_to_ledger(
    state: &ProxyState,
    decision: &RoutingDecision,
    usage: &TokenUsage,
    costs: &CostBreakdown,
    overhead_us: i64,
    now_secs: u64,
) {
    let h_sys_hex: String = decision
        .h_sys
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect();

    let rec = LedgerRecord {
        request_id: Uuid::new_v4().to_string(),
        ts_unix: now_secs as i64,
        mode: state.config.mode.as_str().to_string(),
        provider: decision.provider.as_str().to_string(),
        requested_model: decision.requested_model.clone(),
        actual_model: decision.actual_model_to_send.clone(),
        gear: decision.gear.clone(),
        cache_status: decision.cache_status.clone(),
        h_sys_hex,
        uncached_input_tokens: usage.uncached_input_tokens as i64,
        cache_read_tokens: usage.cache_read_tokens as i64,
        cache_write_tokens: usage.cache_write_tokens as i64,
        output_tokens: usage.output_tokens as i64,
        baseline_micro_usd: costs.baseline_micro_usd,
        actual_micro_usd: costs.actual_micro_usd,
        savings_micro_usd: costs.savings_micro_usd,
        overhead_us,
        cache_break_prevented: if decision.cache_break_prevented { 1 } else { 0 },
        repo_slug: state.repo_slug.clone(),
        git_branch: state.git_branch.clone(),
    };

    state.ledger.record_nonblocking(rec);
}

fn build_response_with_tr_headers(
    status: StatusCode,
    content_type: &str,
    body: Body,
    mode: &ProxyMode,
    decision: &RoutingDecision,
    costs: &CostBreakdown,
    overhead_us: i64,
) -> Response {
    let mut resp = Response::builder().status(status);
    resp = resp.header("content-type", content_type);

    let overhead_ms = format!("{:.3}", overhead_us as f64 / 1000.0);
    let tr_headers = [
        ("x-tr-mode", mode.as_str().to_string()),
        ("x-tr-gear", decision.gear.clone()),
        ("x-tr-actual-model", decision.actual_model_to_send.clone()),
        ("x-tr-cache-status", decision.cache_status.clone()),
        ("x-tr-overhead-ms", overhead_ms),
        (
            "x-tr-cost-baseline-usd",
            format_micro_usd(costs.baseline_micro_usd),
        ),
        (
            "x-tr-cost-actual-usd",
            format_micro_usd(costs.actual_micro_usd),
        ),
        ("x-tr-savings-usd", format_micro_usd(costs.savings_micro_usd)),
    ];

    for (k, v) in tr_headers {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            resp = resp.header(name, val);
        }
    }

    resp.body(body)
        .unwrap_or_else(|_| (StatusCode::INTERNAL_SERVER_ERROR, "response build error").into_response())
}
