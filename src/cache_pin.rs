use crate::classifier::conservative_token_floor;
use crate::pricing::Provider;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::{SystemTime, UNIX_EPOCH};

pub type PrefixHash = [u8; 32];

pub const ANTHROPIC_MAX_CACHE_CONTROL_BLOCKS: usize = 4;
pub const ANTHROPIC_1H_PROMOTE_GAP_SECS: f64 = 240.0;
pub const ANTHROPIC_1H_PROMOTE_MIN_PREFIX_TOKENS: u64 = 15_000;
pub const ESCALATION_TTL_SECS: u64 = 600; // 10 minutes

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEntry {
    pub h_sys: PrefixHash,
    pub h_prefix: PrefixHash,
    pub model_id: String,
    pub provider_ttl_secs: u64,
    pub last_seen_unix_secs: u64,
    pub inter_turn_gap_ema_secs: f64,
    pub prefix_tokens: u64,
    pub turn_count: u64,
    pub promoted_1h: bool,
}

#[derive(Debug, Clone)]
pub struct CacheObservation {
    pub h_sys: PrefixHash,
    pub h_prefix: PrefixHash,
    pub is_warm: bool,
    pub warm_prefix_tokens: u64,
    pub inter_turn_gap_ema_secs: f64,
    pub should_promote_1h: bool,
    pub is_escalated: bool,
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Compute 32-byte BLAKE3 hashes (`h_sys`, `h_prefix`) and estimated prefix tokens `P`.
pub fn compute_prefix_hashes(payload: &Value) -> (PrefixHash, PrefixHash, u64) {
    let mut sys_hasher = blake3::Hasher::new();
    let mut prefix_hasher = blake3::Hasher::new();
    let mut prefix_bytes: usize = 0;

    // 1. System prompt (Anthropic top-level `system` or OpenAI system/developer messages)
    if let Some(sys) = payload.get("system") {
        let s = sys.to_string();
        sys_hasher.update(b"sys:");
        sys_hasher.update(s.as_bytes());
        prefix_hasher.update(b"sys:");
        prefix_hasher.update(s.as_bytes());
        prefix_bytes += s.len();
    }

    if let Some(tools) = payload.get("tools") {
        let t = tools.to_string();
        sys_hasher.update(b"tools:");
        sys_hasher.update(t.as_bytes());
        prefix_hasher.update(b"tools:");
        prefix_hasher.update(t.as_bytes());
        prefix_bytes += t.len();
    }

    if let Some(msgs) = payload.get("messages").and_then(|m| m.as_array()) {
        for (idx, msg) in msgs.iter().enumerate() {
            let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
            let is_system_role = role == "system" || role == "developer";
            let is_last = idx + 1 == msgs.len();

            if is_system_role {
                let s = msg.to_string();
                sys_hasher.update(b"msg_sys:");
                sys_hasher.update(s.as_bytes());
                prefix_hasher.update(b"msg_sys:");
                prefix_hasher.update(s.as_bytes());
                prefix_bytes += s.len();
            } else if !is_last {
                // Prior conversation turns form the warm KV-cache prefix.
                let s = msg.to_string();
                prefix_hasher.update(b"msg:");
                prefix_hasher.update(s.as_bytes());
                prefix_bytes += s.len();
            }
        }
    }

    let h_sys = *sys_hasher.finalize().as_bytes();
    let h_prefix = *prefix_hasher.finalize().as_bytes();
    let prefix_tokens = conservative_token_floor(prefix_bytes);

    (h_sys, h_prefix, prefix_tokens)
}

pub struct CachePinTracker {
    entries: DashMap<PrefixHash, CacheEntry>,
    /// 10-minute escalation map keyed by `h_sys` -> expiry unix timestamp.
    escalations: DashMap<PrefixHash, u64>,
}

impl Default for CachePinTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl CachePinTracker {
    pub fn new() -> Self {
        Self {
            entries: DashMap::new(),
            escalations: DashMap::new(),
        }
    }

    /// Observe an incoming request at timestamp `now_secs` and check whether its prefix is warm.
    pub fn observe(
        &self,
        payload: &Value,
        model_id: &str,
        provider_ttl_secs: u64,
        now_secs: u64,
    ) -> CacheObservation {
        let (h_sys, h_prefix, prefix_tokens) = compute_prefix_hashes(payload);
        let is_escalated = self.is_escalated(&h_sys, now_secs);

        // Check exact prefix match first, then system-prompt prefix match for multi-turn continuation
        let lookup_key = if self.entries.contains_key(&h_prefix) {
            h_prefix
        } else {
            h_sys
        };

        let mut is_warm = false;
        let mut warm_prefix_tokens = prefix_tokens;
        let mut gap_ema = 0.0;
        let mut should_promote_1h = false;

        if let Some(mut entry) = self.entries.get_mut(&lookup_key) {
            let gap = now_secs.saturating_sub(entry.last_seen_unix_secs);
            let effective_ttl = if entry.promoted_1h {
                3600
            } else {
                entry.provider_ttl_secs
            };

            if entry.model_id == model_id && gap <= effective_ttl {
                is_warm = true;
                warm_prefix_tokens = prefix_tokens.max(entry.prefix_tokens);
            }

            // Update inter-turn gap EMA (alpha = 0.35)
            if entry.turn_count == 1 {
                entry.inter_turn_gap_ema_secs = gap as f64;
            } else {
                entry.inter_turn_gap_ema_secs =
                    0.35 * (gap as f64) + 0.65 * entry.inter_turn_gap_ema_secs;
            }
            gap_ema = entry.inter_turn_gap_ema_secs;
            entry.last_seen_unix_secs = now_secs;
            entry.prefix_tokens = warm_prefix_tokens;
            entry.turn_count += 1;

            if gap_ema > ANTHROPIC_1H_PROMOTE_GAP_SECS
                && warm_prefix_tokens >= ANTHROPIC_1H_PROMOTE_MIN_PREFIX_TOKENS
            {
                entry.promoted_1h = true;
                should_promote_1h = true;
            }
        } else {
            let new_entry = CacheEntry {
                h_sys,
                h_prefix,
                model_id: model_id.to_string(),
                provider_ttl_secs,
                last_seen_unix_secs: now_secs,
                inter_turn_gap_ema_secs: 0.0,
                prefix_tokens,
                turn_count: 1,
                promoted_1h: false,
            };
            self.entries.insert(h_prefix, new_entry.clone());
            if h_sys != h_prefix {
                self.entries.insert(h_sys, new_entry);
            }
        }

        // Also keep h_prefix fresh if we matched via h_sys
        if lookup_key != h_prefix {
            self.entries.insert(
                h_prefix,
                CacheEntry {
                    h_sys,
                    h_prefix,
                    model_id: model_id.to_string(),
                    provider_ttl_secs,
                    last_seen_unix_secs: now_secs,
                    inter_turn_gap_ema_secs: gap_ema,
                    prefix_tokens: warm_prefix_tokens,
                    turn_count: 2,
                    promoted_1h: should_promote_1h,
                },
            );
        }

        CacheObservation {
            h_sys,
            h_prefix,
            is_warm,
            warm_prefix_tokens,
            inter_turn_gap_ema_secs: gap_ema,
            should_promote_1h,
            is_escalated,
        }
    }

    /// Seed a warm cache entry directly (useful for testing or external warmup hooks).
    pub fn seed_warm_entry(&self, entry: CacheEntry) {
        let h_sys = entry.h_sys;
        let h_prefix = entry.h_prefix;
        self.entries.insert(h_prefix, entry.clone());
        if h_sys != h_prefix {
            self.entries.insert(h_sys, entry);
        }
    }

    /// Record a 10-minute escalation for `h_sys` after a Gear-1 schema rescue.
    pub fn record_escalation(&self, h_sys: PrefixHash, now_secs: u64) {
        self.escalations
            .insert(h_sys, now_secs + ESCALATION_TTL_SECS);
    }

    pub fn is_escalated(&self, h_sys: &PrefixHash, now_secs: u64) -> bool {
        if let Some(expiry) = self.escalations.get(h_sys) {
            if now_secs < *expiry {
                return true;
            }
        }
        false
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }
}

/// Count all `cache_control` blocks present across Anthropic `system`, `tools`, and `messages`.
pub fn count_anthropic_cache_control_blocks(payload: &Value) -> usize {
    let mut count = 0usize;

    if let Some(sys_arr) = payload.get("system").and_then(|s| s.as_array()) {
        for block in sys_arr {
            if block.get("cache_control").is_some() {
                count += 1;
            }
        }
    }

    if let Some(tools) = payload.get("tools").and_then(|t| t.as_array()) {
        for tool in tools {
            if tool.get("cache_control").is_some() {
                count += 1;
            }
        }
    }

    if let Some(msgs) = payload.get("messages").and_then(|m| m.as_array()) {
        for msg in msgs {
            if let Some(content_arr) = msg.get("content").and_then(|c| c.as_array()) {
                for block in content_arr {
                    if block.get("cache_control").is_some() {
                        count += 1;
                    }
                }
            }
        }
    }

    count
}

/// Promote Anthropic KV-cache TTL to `"1h"` while strictly enforcing the max-4 `cache_control` block cap.
///
/// - If existing blocks < 4: attaches `{"type": "ephemeral", "ttl": "1h"}` to the last system block
///   (converting string `system` into a content block array if needed) or last cacheable message block.
/// - If existing blocks >= 4: NEVER adds a 5th block; upgrades the last existing `cache_control`
///   block in place to `"ttl": "1h"`.
pub fn promote_anthropic_1h_ttl(payload: &mut Value) -> bool {
    let existing = count_anthropic_cache_control_blocks(payload);

    if existing >= ANTHROPIC_MAX_CACHE_CONTROL_BLOCKS {
        // Strictly respect the 4-block cap: upgrade an existing block's TTL in place.
        if upgrade_existing_cache_control_in_place(payload) {
            return true;
        }
        return false;
    }

    // Try upgrading an existing system/tool/message cache_control block first if one exists,
    // otherwise attach a new block (since existing < 4).
    if let Some(sys) = payload.get_mut("system") {
        if let Some(sys_str) = sys.as_str().map(|s| s.to_string()) {
            *sys = json!([
                {
                    "type": "text",
                    "text": sys_str,
                    "cache_control": { "type": "ephemeral", "ttl": "1h" }
                }
            ]);
            return true;
        } else if let Some(sys_arr) = sys.as_array_mut() {
            if let Some(last) = sys_arr.last_mut().and_then(|b| b.as_object_mut()) {
                last.insert(
                    "cache_control".to_string(),
                    json!({ "type": "ephemeral", "ttl": "1h" }),
                );
                return true;
            }
        }
    }

    // Fallback: attach to last message content block if array
    if let Some(msgs) = payload.get_mut("messages").and_then(|m| m.as_array_mut()) {
        if let Some(last_msg) = msgs.last_mut() {
            if let Some(content_arr) = last_msg.get_mut("content").and_then(|c| c.as_array_mut()) {
                if let Some(last_block) = content_arr.last_mut().and_then(|b| b.as_object_mut()) {
                    last_block.insert(
                        "cache_control".to_string(),
                        json!({ "type": "ephemeral", "ttl": "1h" }),
                    );
                    return true;
                }
            }
        }
    }

    false
}

fn upgrade_existing_cache_control_in_place(payload: &mut Value) -> bool {
    // Check messages in reverse first, then tools, then system.
    if let Some(msgs) = payload.get_mut("messages").and_then(|m| m.as_array_mut()) {
        for msg in msgs.iter_mut().rev() {
            if let Some(content_arr) = msg.get_mut("content").and_then(|c| c.as_array_mut()) {
                for block in content_arr.iter_mut().rev() {
                    if let Some(cc) = block.get_mut("cache_control").and_then(|c| c.as_object_mut())
                    {
                        cc.insert("ttl".to_string(), json!("1h"));
                        return true;
                    }
                }
            }
        }
    }

    if let Some(tools) = payload.get_mut("tools").and_then(|t| t.as_array_mut()) {
        for tool in tools.iter_mut().rev() {
            if let Some(cc) = tool.get_mut("cache_control").and_then(|c| c.as_object_mut()) {
                cc.insert("ttl".to_string(), json!("1h"));
                return true;
            }
        }
    }

    if let Some(sys_arr) = payload.get_mut("system").and_then(|s| s.as_array_mut()) {
        for block in sys_arr.iter_mut().rev() {
            if let Some(cc) = block.get_mut("cache_control").and_then(|c| c.as_object_mut()) {
                cc.insert("ttl".to_string(), json!("1h"));
                return true;
            }
        }
    }

    false
}

/// Apply Gear-2 cache-safe effort modulation (`"low"`) without mutating model ID or prefix bytes.
pub fn apply_gear2_effort_low(payload: &mut Value, provider: Provider) -> bool {
    let obj = match payload.as_object_mut() {
        Some(o) => o,
        None => return false,
    };

    match provider {
        Provider::Anthropic => {
            let oc = obj
                .entry("output_config".to_string())
                .or_insert_with(|| json!({}));
            if let Some(oc_obj) = oc.as_object_mut() {
                oc_obj.insert("effort".to_string(), json!("low"));
                return true;
            }
            false
        }
        Provider::OpenAI | Provider::Google | Provider::Xai | Provider::Qwen => {
            obj.insert("reasoning_effort".to_string(), json!("low"));
            true
        }
        _ => false,
    }
}
