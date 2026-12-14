use axum::{
    body::Body,
    extract::{Path, State},
    http::StatusCode,
    response::Response,
    routing::{get, patch, post},
    Json, Router,
};
use bytes::Bytes;
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use token_router::cache_pin::{
    compute_prefix_hashes, count_anthropic_cache_control_blocks, now_unix_secs,
    promote_anthropic_1h_ttl, CacheEntry, CachePinTracker, ANTHROPIC_MAX_CACHE_CONTROL_BLOCKS,
};
use token_router::classifier::{check_long_context_cliff, check_long_context_cliff_tokens};
use token_router::cli::{post_or_update_pr_comment, PR_COMMENT_MARKER};
use token_router::ledger::{query_summary, LedgerHandle, LedgerSummary};
use token_router::pricing::{
    break_even_prefix_tokens, compute_cost_micro_usd, CostBreakdown, Provider, RateCatalog,
    TokenUsage,
};
use token_router::proxy::{
    build_router, decide_route, ProxyConfig, ProxyMode, ProxyState,
};

/// Test 1: KV-Cache Break-Even Trap
/// 50K-token warm `claude-opus-5-5` session blocks `claude-sonnet-5-5` downgrade (`P* = 5,000`)
/// and executes Gear-2 `output_config.effort = "low"` instead.
#[test]
fn test_1_kv_cache_break_even_trap() {
    let catalog = RateCatalog::late_2026();
    assert!(catalog.verify_signature(), "rate card BLAKE3 signature must verify");

    let opus = catalog.get("claude-opus-5-5").expect("opus rate");
    let sonnet = catalog.get("claude-sonnet-5-5").expect("sonnet rate");

    // Verify exact break-even prefix length P* = 5,000 for O=125, Delta_in=0:
    // (125 * (75_000_000 - 15_000_000)) / (3_000_000 - 1_500_000) = 7_500_000_000 / 1_500_000 = 5_000
    let p_star = break_even_prefix_tokens(opus, sonnet, 125, 0);
    assert_eq!(p_star, Some(5_000), "expected exact P* = 5,000 tokens");

    // Build a simple prompt on a 50K-token warm claude-opus-5-5 session
    let payload = json!({
        "model": "claude-opus-5-5",
        "max_tokens": 125,
        "system": "You are a helpful assistant.",
        "messages": [
            { "role": "user", "content": "hello summarize this briefly" }
        ]
    });

    let (h_sys, h_prefix, _) = compute_prefix_hashes(&payload);
    let tracker = CachePinTracker::new();
    let now = 1_765_000_000u64;

    // Seed warm 50,000-token prefix entry (30s ago, well within 300s TTL)
    tracker.seed_warm_entry(CacheEntry {
        h_sys,
        h_prefix,
        model_id: "claude-opus-5-5".to_string(),
        provider_ttl_secs: 300,
        last_seen_unix_secs: now - 30,
        inter_turn_gap_ema_secs: 30.0,
        prefix_tokens: 50_000,
        turn_count: 4,
        promoted_1h: false,
    });

    let config = ProxyConfig {
        mode: ProxyMode::Enforce,
        ..Default::default()
    };

    let decision = decide_route(
        &payload,
        payload.to_string().len(),
        Provider::Anthropic,
        &catalog,
        &tracker,
        &config,
        now,
    );

    assert!(
        decision.cache_break_prevented,
        "50K warm opus session must block sonnet downgrade"
    );
    assert_eq!(
        decision.actual_model_to_send, "claude-opus-5-5",
        "model must stay claude-opus-5-5 to preserve warm KV cache"
    );
    assert_eq!(decision.gear, "gear-2-effort");
    assert!(decision.apply_gear2_effort);
    assert_eq!(decision.cache_status, "warm-protected");

    // Apply Gear-2 effort modulation and verify model + prefix bytes stay untouched
    let mut mutated = payload.clone();
    assert!(token_router::cache_pin::apply_gear2_effort_low(
        &mut mutated,
        Provider::Anthropic
    ));
    assert_eq!(mutated["model"], "claude-opus-5-5");
    assert_eq!(mutated["system"], payload["system"]);
    assert_eq!(mutated["messages"], payload["messages"]);
    assert_eq!(mutated["output_config"]["effort"], "low");
}

/// Test 2: Long-Context Cliff Guard
/// 105K-token prompt blocks `claude-haiku-5-5` (>98K cliff).
#[test]
fn test_2_long_context_cliff_guard() {
    // 105,000 tokens * 3.2 bytes/token = 336,000 bytes
    let prompt_bytes = 336_000usize;
    let haiku_guard = check_long_context_cliff("claude-haiku-5-5", prompt_bytes);
    assert!(
        haiku_guard.blocked,
        "105K-token prompt must block claude-haiku-5-5 (>98K cliff)"
    );
    assert_eq!(haiku_guard.cliff_limit, Some(98_000));
    assert_eq!(haiku_guard.estimated_tokens, 105_000);

    // Also verify grok-4.7 (>198K) and gpt-6.2-* (>270K) cliffs
    let grok_guard = check_long_context_cliff_tokens("grok-4.7", 199_000);
    assert!(grok_guard.blocked);
    assert_eq!(grok_guard.cliff_limit, Some(198_000));

    let gpt62_guard = check_long_context_cliff_tokens("gpt-6.2-sol", 271_000);
    assert!(gpt62_guard.blocked);
    assert_eq!(gpt62_guard.cliff_limit, Some(270_000));

    // Under cliff should pass
    let haiku_ok = check_long_context_cliff_tokens("claude-haiku-5-5", 90_000);
    assert!(!haiku_ok.blocked);
}

/// Test 3: Speculative SSE Schema Rescue
/// Simulated downgraded cheap model emitting truncated/invalid tool-call JSON inside the 8 KB
/// buffer silently retries on the frontier model and caches `h_sys` for 10 minutes.
#[tokio::test]
async fn test_3_speculative_sse_schema_rescue() {
    let cheap_hits = Arc::new(AtomicUsize::new(0));
    let frontier_hits = Arc::new(AtomicUsize::new(0));

    let c_hits = cheap_hits.clone();
    let f_hits = frontier_hits.clone();

    let mock_upstream = Router::new().route(
        "/v1/chat/completions",
        post(move |body: Bytes| {
            let c_hits = c_hits.clone();
            let f_hits = f_hits.clone();
            async move {
                let val: Value = serde_json::from_slice(&body).unwrap();
                let model = val["model"].as_str().unwrap_or("");
                if model == "gpt-6.1-terra" {
                    c_hits.fetch_add(1, Ordering::SeqCst);
                    // Emit truncated / invalid JSON tool-call arguments inside 8 KB buffer
                    let broken_sse = concat!(
                        "data: {\"id\":\"chatcmpl-bad\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"Boston\\\", \\\"units\\\": \"}}]},\"finish_reason\":null}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(broken_sse))
                        .unwrap()
                } else {
                    f_hits.fetch_add(1, Ordering::SeqCst);
                    // Frontier model emits valid complete JSON tool-call arguments
                    let good_sse = concat!(
                        "data: {\"id\":\"chatcmpl-good\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"Boston\\\", \\\"units\\\": \\\"celsius\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(good_sse))
                        .unwrap()
                }
            }
        }),
    );

    let upstream_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = upstream_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(upstream_listener, mock_upstream).await.unwrap();
    });

    let tmp_db = std::env::temp_dir().join(format!("tr_test3_{}.db", uuid::Uuid::new_v4()));
    let ledger = Arc::new(LedgerHandle::open(tmp_db.clone(), 50).unwrap());
    let config = ProxyConfig {
        mode: ProxyMode::Enforce,
        openai_upstream: format!("http://{upstream_addr}"),
        ..Default::default()
    };
    let state = Arc::new(ProxyState::new(config, RateCatalog::late_2026(), ledger));
    let proxy_app = build_router(state.clone());

    let proxy_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(proxy_listener, proxy_app).await.unwrap();
    });

    let req_payload = json!({
        "model": "gpt-6.3-astra",
        "stream": true,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        }],
        "messages": [
            { "role": "system", "content": "Classify weather query and format JSON." },
            { "role": "user", "content": "hello list weather in Boston" }
        ]
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("Authorization", "Bearer sk-test-zero-custody")
        .json(&req_payload)
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("x-tr-gear")
            .and_then(|v| v.to_str().ok()),
        Some("gear-1-rescued")
    );
    assert_eq!(
        resp.headers()
            .get("x-tr-actual-model")
            .and_then(|v| v.to_str().ok()),
        Some("gpt-6.3-astra")
    );

    let body_text = resp.text().await.unwrap();
    assert!(
        body_text.contains("chatcmpl-good"),
        "caller must transparently receive rescued frontier stream"
    );
    assert_eq!(cheap_hits.load(Ordering::SeqCst), 1);
    assert_eq!(frontier_hits.load(Ordering::SeqCst), 1);

    // Verify h_sys is now cached in the 10-minute escalation map!
    let (h_sys, _, _) = compute_prefix_hashes(&req_payload);
    assert!(
        state.cache_pin.is_escalated(&h_sys, now_unix_secs()),
        "h_sys must be cached in 10-minute escalation map after rescue"
    );

    // Second request with the same h_sys must bypass Gear-1 downgrade directly
    let resp2 = client
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("Authorization", "Bearer sk-test-zero-custody")
        .json(&req_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(resp2.status(), 200);
    assert_eq!(
        cheap_hits.load(Ordering::SeqCst),
        1,
        "escalated h_sys must skip cheap model on subsequent calls"
    );
    assert_eq!(frontier_hits.load(Ordering::SeqCst), 2);

    let _ = std::fs::remove_file(tmp_db);
}

/// Test 4: Dry-Run Shadow Accuracy
/// `--dry-run` forwards the exact original payload/model untouched while recording accurate
/// counterfactual savings in SQLite.
#[tokio::test]
async fn test_4_dry_run_shadow_accuracy() {
    let received_raw = Arc::new(Mutex::new(Vec::<u8>::new()));
    let cap = received_raw.clone();

    let mock_upstream = Router::new().route(
        "/v1/chat/completions",
        post(move |body: Bytes| {
            let cap = cap.clone();
            async move {
                *cap.lock().unwrap() = body.to_vec();
                Json(json!({
                    "id": "chatcmpl-dryrun",
                    "model": "gpt-6.3-astra",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "Summary ready." },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 200
                    }
                }))
            }
        }),
    );

    let upstream_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = upstream_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(upstream_listener, mock_upstream).await.unwrap();
    });

    let tmp_db = std::env::temp_dir().join(format!("tr_test4_{}.db", uuid::Uuid::new_v4()));
    let ledger = Arc::new(LedgerHandle::open(tmp_db.clone(), 50).unwrap());
    let config = ProxyConfig {
        mode: ProxyMode::DryRun,
        openai_upstream: format!("http://{upstream_addr}"),
        ..Default::default()
    };
    let state = Arc::new(ProxyState::new(config, RateCatalog::late_2026(), ledger.clone()));
    let proxy_app = build_router(state);

    let proxy_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(proxy_listener, proxy_app).await.unwrap();
    });

    let original_bytes = br#"{"model":"gpt-6.3-astra","messages":[{"role":"user","content":"hello shorten and format this title"}]}"#.to_vec();

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("content-type", "application/json")
        .header("authorization", "Bearer sk-dryrun")
        .body(original_bytes.clone())
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("x-tr-mode")
            .and_then(|v| v.to_str().ok()),
        Some("dry-run")
    );
    assert_eq!(
        resp.headers()
            .get("x-tr-actual-model")
            .and_then(|v| v.to_str().ok()),
        Some("gpt-6.3-astra")
    );

    // Exact byte-for-byte identity on upstream payload
    assert_eq!(
        *received_raw.lock().unwrap(),
        original_bytes,
        "dry-run must forward exact original bytes untouched"
    );

    // Flush SQLite WAL and verify counterfactual savings recorded accurately
    ledger.flush();
    let summary = query_summary(&tmp_db, None).unwrap();
    assert_eq!(summary.total_requests, 1);
    assert!(
        summary.baseline_micro_usd > summary.actual_micro_usd,
        "baseline must exceed counterfactual downgraded spend"
    );
    assert_eq!(
        summary.baseline_micro_usd - summary.actual_micro_usd,
        summary.savings_micro_usd
    );
    assert!(summary.savings_micro_usd > 0);

    let _ = std::fs::remove_file(tmp_db);
}

/// Test 5: Anthropic `cache_control` 4-Block Cap
/// 1h TTL promoter never exceeds 4 `cache_control` blocks on a request.
#[test]
fn test_5_anthropic_cache_control_4_block_cap() {
    let mut payload_at_cap = json!({
        "model": "claude-opus-5-5",
        "system": [
            { "type": "text", "text": "System block 1", "cache_control": { "type": "ephemeral" } },
            { "type": "text", "text": "System block 2" }
        ],
        "tools": [
            { "name": "t1", "input_schema": {}, "cache_control": { "type": "ephemeral" } }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "Doc A", "cache_control": { "type": "ephemeral" } },
                    { "type": "text", "text": "Doc B", "cache_control": { "type": "ephemeral" } },
                    { "type": "text", "text": "Question" }
                ]
            }
        ]
    });

    assert_eq!(count_anthropic_cache_control_blocks(&payload_at_cap), 4);

    let promoted = promote_anthropic_1h_ttl(&mut payload_at_cap);
    assert!(promoted, "promoter should upgrade an existing block in place");
    assert!(
        count_anthropic_cache_control_blocks(&payload_at_cap)
            <= ANTHROPIC_MAX_CACHE_CONTROL_BLOCKS,
        "cache_control blocks must NEVER exceed 4"
    );
    assert_eq!(count_anthropic_cache_control_blocks(&payload_at_cap), 4);
    assert_eq!(
        payload_at_cap["messages"][0]["content"][1]["cache_control"]["ttl"],
        "1h"
    );

    // Also verify fresh request with 0 blocks gets promoted to 1 block with ttl: "1h"
    let mut fresh = json!({
        "model": "claude-opus-5-5",
        "system": "Long system prompt...",
        "messages": [{ "role": "user", "content": "Hi" }]
    });
    assert_eq!(count_anthropic_cache_control_blocks(&fresh), 0);
    assert!(promote_anthropic_1h_ttl(&mut fresh));
    assert_eq!(count_anthropic_cache_control_blocks(&fresh), 1);
    assert_eq!(fresh["system"][0]["cache_control"]["ttl"], "1h");
}

/// Test 6: Micro-Dollar Conservation
/// `baseline_micro_usd - actual_micro_usd == savings_micro_usd` across 10,000 simulated turns
/// with zero rounding drift.
#[test]
fn test_6_micro_dollar_conservation_10k_turns() {
    let catalog = RateCatalog::late_2026();
    let models = catalog.all_models();
    let n = models.len();

    let mut total_baseline: i128 = 0;
    let mut total_actual: i128 = 0;
    let mut total_savings: i128 = 0;

    for i in 0..10_000u64 {
        let base_rate = models[(i as usize) % n];
        let actual_rate = models[((i as usize) * 7 + 3) % n];

        let usage = TokenUsage {
            uncached_input_tokens: 137 + (i * 97) % 120_000,
            cache_read_tokens: (i * 53) % 80_000,
            cache_write_tokens: (i * 29) % 25_000,
            cache_write_1h: i % 5 == 0,
            output_tokens: 41 + (i * 19) % 4_096,
        };

        let base_cost = compute_cost_micro_usd(base_rate, &usage);
        let actual_cost = compute_cost_micro_usd(actual_rate, &usage);
        let breakdown = CostBreakdown::from_costs(base_cost, actual_cost);

        assert_eq!(
            breakdown.baseline_micro_usd - breakdown.actual_micro_usd,
            breakdown.savings_micro_usd,
            "turn {i} violated integer micro-dollar conservation"
        );

        total_baseline += breakdown.baseline_micro_usd as i128;
        total_actual += breakdown.actual_micro_usd as i128;
        total_savings += breakdown.savings_micro_usd as i128;
    }

    assert_eq!(
        total_baseline - total_actual,
        total_savings,
        "cumulative 10,000-turn micro-dollar conservation must have zero rounding drift"
    );
}

/// Test 7: Idempotent GitHub PR Comment
/// Running `pr-comment` twice updates the existing comment marker rather than spamming
/// duplicate comments.
#[tokio::test]
async fn test_7_idempotent_github_pr_comment() {
    #[derive(Clone, Default)]
    struct MockGhState {
        comments: Arc<Mutex<Vec<(u64, String)>>>,
        next_id: Arc<AtomicUsize>,
    }

    let gh_state = MockGhState {
        comments: Arc::new(Mutex::new(Vec::new())),
        next_id: Arc::new(AtomicUsize::new(100)),
    };

    let gh_app = Router::new()
        .route(
            "/repos/{owner}/{repo}/issues/{pr}/comments",
            get(|State(st): State<MockGhState>| async move {
                let list: Vec<Value> = st
                    .comments
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(id, body)| json!({ "id": id, "body": body }))
                    .collect();
                Json(list)
            })
            .post(|State(st): State<MockGhState>, Json(payload): Json<Value>| async move {
                let id = st.next_id.fetch_add(1, Ordering::SeqCst) as u64;
                let body = payload["body"].as_str().unwrap_or("").to_string();
                st.comments.lock().unwrap().push((id, body.clone()));
                Json(json!({ "id": id, "body": body }))
            }),
        )
        .route(
            "/repos/{owner}/{repo}/issues/comments/{comment_id}",
            patch(
                |State(st): State<MockGhState>,
                 Path((_owner, _repo, comment_id)): Path<(String, String, u64)>,
                 Json(payload): Json<Value>| async move {
                    let new_body = payload["body"].as_str().unwrap_or("").to_string();
                    let mut guard = st.comments.lock().unwrap();
                    for (id, body) in guard.iter_mut() {
                        if *id == comment_id {
                            *body = new_body.clone();
                        }
                    }
                    Json(json!({ "id": comment_id, "body": new_body }))
                },
            ),
        )
        .with_state(gh_state.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, gh_app).await.unwrap();
    });

    let api_base = format!("http://{addr}");

    let summary_v1 = LedgerSummary {
        total_requests: 100,
        baseline_micro_usd: 10_000_000,
        actual_micro_usd: 4_000_000,
        savings_micro_usd: 6_000_000,
        savings_pct: 60.0,
        cache_breaks_prevented: 12,
        gear1_diverts: 45,
        gear2_effort_downgrades: 18,
        p99_overhead_ms: 1.12,
        repo_slug: "acme/app".into(),
        git_branch: "feat/router".into(),
        verification_digest: "aaaaaaaaaaaaaaaa".into(),
    };

    let first = post_or_update_pr_comment(&api_base, "acme/app", 42, "ghs_test", &summary_v1)
        .await
        .unwrap();
    assert_eq!(first.action, "created");
    assert!(first.body.contains(PR_COMMENT_MARKER));
    assert_eq!(gh_state.comments.lock().unwrap().len(), 1);

    let mut summary_v2 = summary_v1.clone();
    summary_v2.total_requests = 250;
    summary_v2.savings_micro_usd = 14_500_000;
    summary_v2.verification_digest = "bbbbbbbbbbbbbbbb".into();

    let second = post_or_update_pr_comment(&api_base, "acme/app", 42, "ghs_test", &summary_v2)
        .await
        .unwrap();
    assert_eq!(second.action, "updated");
    assert_eq!(second.comment_id, first.comment_id);
    assert_eq!(
        gh_state.comments.lock().unwrap().len(),
        1,
        "running pr-comment twice must NOT spam duplicate comments"
    );
    assert!(gh_state.comments.lock().unwrap()[0]
        .1
        .contains("bbbbbbbbbbbbbbbb"));
}
