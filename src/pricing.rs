use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;

/// 1 USD = 1_000_000 integer micro-dollars (zero floating-point drift).
pub const MICRO_USD_PER_USD: i64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    OpenAI,
    Anthropic,
    Google,
    Xai,
    DeepSeek,
    Qwen,
    LocalVllm,
    LocalOllama,
}

impl Provider {
    pub fn as_str(&self) -> &'static str {
        match self {
            Provider::OpenAI => "openai",
            Provider::Anthropic => "anthropic",
            Provider::Google => "google",
            Provider::Xai => "xai",
            Provider::DeepSeek => "deepseek",
            Provider::Qwen => "qwen",
            Provider::LocalVllm => "vllm",
            Provider::LocalOllama => "ollama",
        }
    }

    pub fn is_local(&self) -> bool {
        matches!(self, Provider::LocalVllm | Provider::LocalOllama)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTier {
    Frontier,
    Balanced,
    Fast,
    Local,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRate {
    pub model_id: String,
    pub provider: Provider,
    pub tier: ModelTier,
    /// Uncached input cost in micro-dollars per 1M tokens.
    pub input_micro_per_1m: u64,
    /// Cached prefix read cost in micro-dollars per 1M tokens.
    pub cache_read_micro_per_1m: u64,
    /// Cache write cost (standard/5m TTL) in micro-dollars per 1M tokens.
    pub cache_write_5m_micro_per_1m: u64,
    /// Extended 1h cache write cost in micro-dollars per 1M tokens.
    pub cache_write_1h_micro_per_1m: u64,
    /// Output token cost in micro-dollars per 1M tokens.
    pub output_micro_per_1m: u64,
    /// Hard token threshold above which silent 2x long-context pricing kicks in.
    pub long_context_cliff_tokens: Option<u64>,
    /// Supports OpenAI-style `reasoning_effort: "low"` Gear-2 modulation.
    pub supports_reasoning_effort: bool,
    /// Supports Anthropic-style `output_config.effort: "low"` Gear-2 modulation.
    pub supports_anthropic_effort: bool,
    /// Provider default KV-cache TTL in seconds (e.g., 300s, 1800s, 3600s).
    pub default_cache_ttl_secs: u64,
    /// Preferred same-vendor Gear-1 downgrade model when cache is cold.
    pub downgrade_target: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub uncached_input_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_write_1h: bool,
    pub output_tokens: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CostBreakdown {
    pub baseline_micro_usd: i64,
    pub actual_micro_usd: i64,
    pub savings_micro_usd: i64,
}

impl CostBreakdown {
    pub fn from_costs(baseline_micro_usd: i64, actual_micro_usd: i64) -> Self {
        let savings_micro_usd = baseline_micro_usd - actual_micro_usd;
        Self {
            baseline_micro_usd,
            actual_micro_usd,
            savings_micro_usd,
        }
    }
}

/// Format integer micro-dollars cleanly as a USD string with 6 decimal places.
pub fn format_micro_usd(micro: i64) -> String {
    let neg = micro < 0;
    let abs = micro.unsigned_abs();
    let dollars = abs / 1_000_000;
    let frac = abs % 1_000_000;
    if neg {
        format!("-${dollars}.{frac:06}")
    } else {
        format!("${dollars}.{frac:06}")
    }
}

/// Format integer micro-dollars cleanly as a 2-decimal or 4-decimal human USD string.
pub fn format_micro_usd_short(micro: i64) -> String {
    let neg = micro < 0;
    let abs = micro.unsigned_abs();
    let dollars = abs / 1_000_000;
    let cents = (abs % 1_000_000) / 10_000;
    if abs > 0 && abs < 10_000 {
        return format_micro_usd(micro);
    }
    if neg {
        format!("-${dollars}.{cents:02}")
    } else {
        format!("${dollars}.{cents:02}")
    }
}

/// Exact integer micro-dollar cost for a given model and token usage.
/// Uses `u128` intermediates to guarantee zero overflow and zero floating-point drift.
pub fn compute_cost_micro_usd(rate: &ModelRate, usage: &TokenUsage) -> i64 {
    let write_rate = if usage.cache_write_1h {
        rate.cache_write_1h_micro_per_1m
    } else {
        rate.cache_write_5m_micro_per_1m
    };

    let input_cost = (usage.uncached_input_tokens as u128 * rate.input_micro_per_1m as u128) / 1_000_000;
    let cache_read_cost =
        (usage.cache_read_tokens as u128 * rate.cache_read_micro_per_1m as u128) / 1_000_000;
    let cache_write_cost = (usage.cache_write_tokens as u128 * write_rate as u128) / 1_000_000;
    let output_cost = (usage.output_tokens as u128 * rate.output_micro_per_1m as u128) / 1_000_000;

    (input_cost + cache_read_cost + cache_write_cost + output_cost) as i64
}

/// Exact KV-Cache Break-Even Prefix Length Formula (integer micro-dollars):
///
/// `P* = (O * (c_out_F - c_out_C) + Delta_in * (c_write_F - c_in_C)) / (c_in_C - c_read_F)`
///
/// Returns:
/// - `Some(p_star)` when `c_in_C > c_read_F`: if warm prefix `P > P*`, downgrading to cheap model `C`
///   is MORE expensive than staying on warm frontier `F` due to KV-cache eviction.
/// - `None` when `c_in_C <= c_read_F`: cheap uncached input is already <= frontier cache read, so
///   downgrading never triggers a prefix cost inversion.
pub fn break_even_prefix_tokens(
    frontier: &ModelRate,
    cheap: &ModelRate,
    expected_output_tokens: u64,
    delta_input_tokens: u64,
) -> Option<u64> {
    let denom = cheap.input_micro_per_1m as i128 - frontier.cache_read_micro_per_1m as i128;
    if denom <= 0 {
        return None;
    }

    let out_diff = frontier.output_micro_per_1m as i128 - cheap.output_micro_per_1m as i128;
    let write_diff = frontier.cache_write_5m_micro_per_1m as i128 - cheap.input_micro_per_1m as i128;

    let numerator =
        (expected_output_tokens as i128 * out_diff) + (delta_input_tokens as i128 * write_diff);

    if numerator <= 0 {
        return Some(0);
    }

    Some((numerator / denom) as u64)
}

#[derive(Debug, Clone)]
pub struct RateCatalog {
    pub version: String,
    pub signature_hex: String,
    models: HashMap<String, ModelRate>,
}

impl RateCatalog {
    /// Late-2026 signed rate card catalog.
    pub fn late_2026() -> Self {
        let entries = vec![
            // === OpenAI ===
            ModelRate {
                model_id: "gpt-6.3-astra".into(),
                provider: Provider::OpenAI,
                tier: ModelTier::Frontier,
                input_micro_per_1m: 12_000_000,       // $12.00
                cache_read_micro_per_1m: 1_200_000,   // $1.20 (10%)
                cache_write_5m_micro_per_1m: 12_000_000,
                cache_write_1h_micro_per_1m: 15_000_000,
                output_micro_per_1m: 48_000_000,      // $48.00
                long_context_cliff_tokens: None,
                supports_reasoning_effort: true,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 300,
                downgrade_target: Some("gpt-6.1-terra".into()),
            },
            ModelRate {
                model_id: "gpt-6.2-sol".into(),
                provider: Provider::OpenAI,
                tier: ModelTier::Frontier,
                input_micro_per_1m: 5_000_000,        // $5.00
                cache_read_micro_per_1m: 500_000,     // $0.50
                cache_write_5m_micro_per_1m: 5_000_000,
                cache_write_1h_micro_per_1m: 6_250_000,
                output_micro_per_1m: 20_000_000,      // $20.00
                long_context_cliff_tokens: Some(270_000),
                supports_reasoning_effort: true,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 300,
                downgrade_target: Some("gpt-6-luna".into()),
            },
            ModelRate {
                model_id: "gpt-6.1-terra".into(),
                provider: Provider::OpenAI,
                tier: ModelTier::Balanced,
                input_micro_per_1m: 2_000_000,        // $2.00
                cache_read_micro_per_1m: 200_000,     // $0.20
                cache_write_5m_micro_per_1m: 2_000_000,
                cache_write_1h_micro_per_1m: 2_500_000,
                output_micro_per_1m: 8_000_000,       // $8.00
                long_context_cliff_tokens: None,
                supports_reasoning_effort: true,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 300,
                downgrade_target: Some("gpt-6-luna".into()),
            },
            ModelRate {
                model_id: "gpt-6-luna".into(),
                provider: Provider::OpenAI,
                tier: ModelTier::Fast,
                input_micro_per_1m: 400_000,          // $0.40
                cache_read_micro_per_1m: 40_000,      // $0.04
                cache_write_5m_micro_per_1m: 400_000,
                cache_write_1h_micro_per_1m: 500_000,
                output_micro_per_1m: 1_600_000,       // $1.60
                long_context_cliff_tokens: None,
                supports_reasoning_effort: false,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 300,
                downgrade_target: None,
            },
            // === Anthropic ===
            ModelRate {
                model_id: "claude-fable-5-2".into(),
                provider: Provider::Anthropic,
                tier: ModelTier::Frontier,
                input_micro_per_1m: 20_000_000,       // $20.00
                cache_read_micro_per_1m: 2_000_000,   // $2.00
                cache_write_5m_micro_per_1m: 25_000_000,
                cache_write_1h_micro_per_1m: 40_000_000,
                output_micro_per_1m: 90_000_000,      // $90.00
                long_context_cliff_tokens: None,
                supports_reasoning_effort: false,
                supports_anthropic_effort: true,
                default_cache_ttl_secs: 300,
                downgrade_target: Some("claude-sonnet-5-5".into()),
            },
            ModelRate {
                model_id: "claude-opus-5-5".into(),
                provider: Provider::Anthropic,
                tier: ModelTier::Frontier,
                input_micro_per_1m: 15_000_000,       // $15.00
                cache_read_micro_per_1m: 1_500_000,   // $1.50
                cache_write_5m_micro_per_1m: 18_750_000, // $18.75 (1.25x)
                cache_write_1h_micro_per_1m: 30_000_000, // $30.00 (2.0x)
                output_micro_per_1m: 75_000_000,      // $75.00
                long_context_cliff_tokens: None,
                supports_reasoning_effort: false,
                supports_anthropic_effort: true,
                default_cache_ttl_secs: 300,
                downgrade_target: Some("claude-sonnet-5-5".into()),
            },
            ModelRate {
                model_id: "claude-sonnet-5-5".into(),
                provider: Provider::Anthropic,
                tier: ModelTier::Balanced,
                input_micro_per_1m: 3_000_000,        // $3.00
                cache_read_micro_per_1m: 300_000,     // $0.30
                cache_write_5m_micro_per_1m: 3_750_000,
                cache_write_1h_micro_per_1m: 6_000_000,
                output_micro_per_1m: 15_000_000,      // $15.00
                long_context_cliff_tokens: None,
                supports_reasoning_effort: false,
                supports_anthropic_effort: true,
                default_cache_ttl_secs: 300,
                downgrade_target: Some("claude-haiku-5-5".into()),
            },
            ModelRate {
                model_id: "claude-haiku-5-5".into(),
                provider: Provider::Anthropic,
                tier: ModelTier::Fast,
                input_micro_per_1m: 800_000,          // $0.80
                cache_read_micro_per_1m: 80_000,      // $0.08
                cache_write_5m_micro_per_1m: 1_000_000,
                cache_write_1h_micro_per_1m: 1_600_000,
                output_micro_per_1m: 4_000_000,       // $4.00
                long_context_cliff_tokens: Some(98_000),
                supports_reasoning_effort: false,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 300,
                downgrade_target: None,
            },
            // === Google ===
            ModelRate {
                model_id: "gemini-4-carbon".into(),
                provider: Provider::Google,
                tier: ModelTier::Frontier,
                input_micro_per_1m: 4_000_000,
                cache_read_micro_per_1m: 400_000,
                cache_write_5m_micro_per_1m: 4_000_000,
                cache_write_1h_micro_per_1m: 4_500_000,
                output_micro_per_1m: 16_000_000,
                long_context_cliff_tokens: None,
                supports_reasoning_effort: true,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 3600,
                downgrade_target: Some("gemini-3.8-flash".into()),
            },
            ModelRate {
                model_id: "gemini-4-hydrogen".into(),
                provider: Provider::Google,
                tier: ModelTier::Balanced,
                input_micro_per_1m: 1_250_000,
                cache_read_micro_per_1m: 125_000,
                cache_write_5m_micro_per_1m: 1_250_000,
                cache_write_1h_micro_per_1m: 1_500_000,
                output_micro_per_1m: 5_000_000,
                long_context_cliff_tokens: None,
                supports_reasoning_effort: true,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 3600,
                downgrade_target: Some("gemini-3.8-flash".into()),
            },
            ModelRate {
                model_id: "gemini-3.8-flash".into(),
                provider: Provider::Google,
                tier: ModelTier::Fast,
                input_micro_per_1m: 150_000,
                cache_read_micro_per_1m: 15_000,
                cache_write_5m_micro_per_1m: 150_000,
                cache_write_1h_micro_per_1m: 180_000,
                output_micro_per_1m: 600_000,
                long_context_cliff_tokens: None,
                supports_reasoning_effort: false,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 3600,
                downgrade_target: None,
            },
            // === xAI ===
            ModelRate {
                model_id: "grok-4.7".into(),
                provider: Provider::Xai,
                tier: ModelTier::Frontier,
                input_micro_per_1m: 3_000_000,
                cache_read_micro_per_1m: 300_000,
                cache_write_5m_micro_per_1m: 3_000_000,
                cache_write_1h_micro_per_1m: 3_750_000,
                output_micro_per_1m: 15_000_000,
                long_context_cliff_tokens: Some(198_000),
                supports_reasoning_effort: true,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 1800,
                downgrade_target: None,
            },
            // === DeepSeek ===
            ModelRate {
                model_id: "V4.1-Flash".into(),
                provider: Provider::DeepSeek,
                tier: ModelTier::Fast,
                input_micro_per_1m: 140_000,
                cache_read_micro_per_1m: 14_000,
                cache_write_5m_micro_per_1m: 140_000,
                cache_write_1h_micro_per_1m: 140_000,
                output_micro_per_1m: 280_000,
                long_context_cliff_tokens: None,
                supports_reasoning_effort: false,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 1800,
                downgrade_target: None,
            },
            // === Qwen ===
            ModelRate {
                model_id: "qwen4-max".into(),
                provider: Provider::Qwen,
                tier: ModelTier::Frontier,
                input_micro_per_1m: 1_600_000,
                cache_read_micro_per_1m: 160_000,
                cache_write_5m_micro_per_1m: 1_600_000,
                cache_write_1h_micro_per_1m: 2_000_000,
                output_micro_per_1m: 6_400_000,
                long_context_cliff_tokens: None,
                supports_reasoning_effort: true,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 1800,
                downgrade_target: Some("qwen3.5-flash".into()),
            },
            ModelRate {
                model_id: "qwen3.5-flash".into(),
                provider: Provider::Qwen,
                tier: ModelTier::Fast,
                input_micro_per_1m: 120_000,
                cache_read_micro_per_1m: 12_000,
                cache_write_5m_micro_per_1m: 120_000,
                cache_write_1h_micro_per_1m: 120_000,
                output_micro_per_1m: 360_000,
                long_context_cliff_tokens: None,
                supports_reasoning_effort: false,
                supports_anthropic_effort: false,
                default_cache_ttl_secs: 1800,
                downgrade_target: None,
            },
        ];

        let mut models = HashMap::new();
        for entry in entries {
            models.insert(entry.model_id.clone(), entry);
        }

        let version = "2026.12.signed-v1".to_string();
        let signature_hex = Self::compute_catalog_digest(&version, &models);

        Self {
            version,
            signature_hex,
            models,
        }
    }

    fn compute_catalog_digest(version: &str, models: &HashMap<String, ModelRate>) -> String {
        let mut keys: Vec<&String> = models.keys().collect();
        keys.sort();
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"token-router:rate-card:");
        hasher.update(version.as_bytes());
        for k in keys {
            if let Some(m) = models.get(k) {
                hasher.update(m.model_id.as_bytes());
                hasher.update(&m.input_micro_per_1m.to_le_bytes());
                hasher.update(&m.cache_read_micro_per_1m.to_le_bytes());
                hasher.update(&m.cache_write_5m_micro_per_1m.to_le_bytes());
                hasher.update(&m.output_micro_per_1m.to_le_bytes());
            }
        }
        hasher.finalize().to_hex().to_string()
    }

    pub fn verify_signature(&self) -> bool {
        Self::compute_catalog_digest(&self.version, &self.models) == self.signature_hex
    }

    pub fn get(&self, model_id: &str) -> Option<&ModelRate> {
        self.models.get(model_id).or_else(|| {
            // Prefix match for dated snapshots (e.g., claude-opus-5-5-20261001)
            self.models
                .values()
                .find(|m| model_id.starts_with(&m.model_id))
        })
    }

    pub fn register_local_model(&mut self, model_id: String, provider: Provider) {
        let rate = ModelRate {
            model_id: model_id.clone(),
            provider,
            tier: ModelTier::Local,
            input_micro_per_1m: 0,
            cache_read_micro_per_1m: 0,
            cache_write_5m_micro_per_1m: 0,
            cache_write_1h_micro_per_1m: 0,
            output_micro_per_1m: 0,
            long_context_cliff_tokens: None,
            supports_reasoning_effort: false,
            supports_anthropic_effort: false,
            default_cache_ttl_secs: 3600,
            downgrade_target: None,
        };
        self.models.insert(model_id, rate);
    }

    /// Select a Gear-1 downgrade candidate, respecting vendor scoping unless `cross_provider` is true.
    pub fn select_downgrade_candidate(
        &self,
        requested_model: &str,
        cross_provider: bool,
    ) -> Option<&ModelRate> {
        let current = self.get(requested_model)?;

        if cross_provider {
            // Prefer local zero-cost model if available, else cheapest fast cloud model.
            if let Some(local) = self.models.values().find(|m| m.provider.is_local()) {
                return Some(local);
            }
            if let Some(fast) = self.get("V4.1-Flash") {
                if fast.input_micro_per_1m < current.input_micro_per_1m {
                    return Some(fast);
                }
            }
        }

        let target_id = current.downgrade_target.as_deref()?;
        self.get(target_id)
    }

    /// Auto-probe local vLLM (127.0.0.1:8000) and Ollama (127.0.0.1:11434) instances.
    pub async fn probe_local_endpoints(&mut self) -> Vec<String> {
        let client = match reqwest::Client::builder()
            .timeout(Duration::from_millis(250))
            .build()
        {
            Ok(c) => c,
            Err(_) => return Vec::new(),
        };

        let mut discovered = Vec::new();

        // Probe vLLM OpenAI-compatible /v1/models
        if let Ok(resp) = client.get("http://127.0.0.1:8000/v1/models").send().await {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<serde_json::Value>().await {
                    if let Some(arr) = val.get("data").and_then(|d| d.as_array()) {
                        for item in arr {
                            if let Some(id) = item.get("id").and_then(|s| s.as_str()) {
                                self.register_local_model(id.to_string(), Provider::LocalVllm);
                                discovered.push(format!("vllm:{id}"));
                            }
                        }
                    }
                }
            }
        }

        // Probe Ollama /api/tags
        if let Ok(resp) = client.get("http://127.0.0.1:11434/api/tags").send().await {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<serde_json::Value>().await {
                    if let Some(arr) = val.get("models").and_then(|d| d.as_array()) {
                        for item in arr {
                            if let Some(name) = item.get("name").and_then(|s| s.as_str()) {
                                self.register_local_model(name.to_string(), Provider::LocalOllama);
                                discovered.push(format!("ollama:{name}"));
                            }
                        }
                    }
                }
            }
        }

        discovered
    }

    pub fn all_models(&self) -> Vec<&ModelRate> {
        let mut v: Vec<&ModelRate> = self.models.values().collect();
        v.sort_by(|a, b| a.model_id.cmp(&b.model_id));
        v
    }
}
