use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Conservative token floor: `bytes / 3.2` so we never underestimate token count
/// near long-context pricing cliffs.
pub fn conservative_token_floor(prompt_bytes: usize) -> u64 {
    ((prompt_bytes as f64) / 3.2).ceil() as u64
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComplexityTier {
    Simple,
    Moderate,
    Frontier,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StructuralSignals {
    pub prompt_bytes: usize,
    pub estimated_tokens: u64,
    pub tool_schema_count: usize,
    pub json_nesting_depth: usize,
    pub has_stack_trace: bool,
    pub has_git_diff: bool,
    pub has_multimodal: bool,
    pub expects_json_or_tools: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationResult {
    pub embedding_logit: f32,
    pub structural_logit: f32,
    pub complexity_score: f32,
    pub tier: ComplexityTier,
    pub signals: StructuralSignals,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliffGuardDecision {
    pub blocked: bool,
    pub estimated_tokens: u64,
    pub cliff_limit: Option<u64>,
    pub reason: Option<String>,
}

/// Hard Long-Context Pricing-Cliff Guards (conservative `bytes / 3.2` token floor).
/// Blocks:
/// - `claude-haiku-5-5` > 98,000 tokens
/// - `grok-4.7` > 198,000 tokens
/// - `gpt-6.2-*` > 270,000 tokens
pub fn check_long_context_cliff(target_model: &str, prompt_bytes: usize) -> CliffGuardDecision {
    let estimated_tokens = conservative_token_floor(prompt_bytes);
    check_long_context_cliff_tokens(target_model, estimated_tokens)
}

pub fn check_long_context_cliff_tokens(
    target_model: &str,
    estimated_tokens: u64,
) -> CliffGuardDecision {
    let lower = target_model.to_ascii_lowercase();
    let cliff = if lower.starts_with("claude-haiku-5-5") {
        Some(98_000u64)
    } else if lower.starts_with("grok-4.7") {
        Some(198_000u64)
    } else if lower.starts_with("gpt-6.2-") {
        Some(270_000u64)
    } else {
        None
    };

    if let Some(limit) = cliff {
        if estimated_tokens > limit {
            return CliffGuardDecision {
                blocked: true,
                estimated_tokens,
                cliff_limit: Some(limit),
                reason: Some(format!(
                    "Long-context cliff guard blocked {target_model}: {estimated_tokens} est. tokens > {limit} limit (prevents 2x tier jump)"
                )),
            };
        }
    }

    CliffGuardDecision {
        blocked: false,
        estimated_tokens,
        cliff_limit: cliff,
        reason: None,
    }
}

/// Static embedded `potion-base-8M` style 8-dimensional vocabulary-lookup table.
/// Each token maps to an 8-dim dense embedding vector representing latent dimensions:
/// [reasoning, code_arch, math_formal, debugging, synthesis, brevity_simple, extraction_simple, formatting_simple].
const EMBED_DIM: usize = 8;

/// Calibrated logistic head weights `w` over the 8-dim embedding space.
const LOGISTIC_WEIGHTS: [f32; EMBED_DIM] = [
    1.45,  // reasoning
    1.25,  // code_arch
    1.55,  // math_formal
    1.30,  // debugging
    0.85,  // synthesis
    -1.20, // brevity_simple
    -1.05, // extraction_simple
    -0.95, // formatting_simple
];

const LOGISTIC_BIAS: f32 = -0.35;

/// Compact static vocabulary-lookup table (sorted for O(log V) binary search, zero heap allocs).
const POTION_VOCAB: &[(&str, [f32; EMBED_DIM])] = &[
    ("algorithm", [0.8, 0.7, 0.8, 0.2, 0.1, -0.3, -0.2, -0.2]),
    ("architect", [0.9, 0.9, 0.3, 0.2, 0.5, -0.4, -0.3, -0.3]),
    ("async", [0.5, 0.7, 0.1, 0.4, 0.1, -0.2, -0.1, -0.1]),
    ("benchmark", [0.5, 0.6, 0.5, 0.3, 0.2, -0.1, -0.1, -0.1]),
    ("bullet", [-0.3, -0.2, -0.3, -0.2, 0.1, 0.7, 0.4, 0.8]),
    ("classify", [-0.4, -0.2, -0.2, -0.2, -0.2, 0.8, 0.9, 0.5]),
    ("concurrency", [0.8, 0.9, 0.4, 0.6, 0.2, -0.4, -0.3, -0.3]),
    ("convert", [-0.3, -0.1, -0.1, -0.2, -0.2, 0.7, 0.7, 0.8]),
    ("deadlock", [0.8, 0.8, 0.3, 0.9, 0.1, -0.4, -0.3, -0.3]),
    ("debug", [0.6, 0.6, 0.2, 0.9, 0.1, -0.3, -0.2, -0.2]),
    ("derive", [0.9, 0.2, 0.9, 0.1, 0.3, -0.4, -0.3, -0.3]),
    ("distributed", [0.9, 0.9, 0.4, 0.4, 0.4, -0.4, -0.3, -0.3]),
    ("ebpf", [0.8, 0.9, 0.4, 0.7, 0.2, -0.4, -0.3, -0.3]),
    ("extract", [-0.4, -0.2, -0.3, -0.2, -0.1, 0.8, 0.9, 0.6]),
    ("format", [-0.4, -0.2, -0.3, -0.2, -0.2, 0.8, 0.6, 0.9]),
    ("formal", [0.9, 0.5, 0.9, 0.2, 0.3, -0.4, -0.3, -0.3]),
    ("grammar", [-0.5, -0.3, -0.3, -0.2, -0.2, 0.9, 0.6, 0.9]),
    ("greeting", [-0.6, -0.4, -0.4, -0.4, -0.3, 0.9, 0.5, 0.6]),
    ("hello", [-0.6, -0.4, -0.4, -0.4, -0.3, 0.9, 0.5, 0.6]),
    ("invariant", [0.9, 0.7, 0.9, 0.5, 0.2, -0.4, -0.3, -0.3]),
    ("json", [-0.2, 0.1, -0.1, 0.0, -0.1, 0.5, 0.7, 0.8]),
    ("kernel", [0.8, 0.9, 0.4, 0.7, 0.2, -0.4, -0.3, -0.3]),
    ("list", [-0.4, -0.2, -0.3, -0.2, -0.1, 0.8, 0.7, 0.7]),
    ("memory", [0.6, 0.7, 0.3, 0.7, 0.2, -0.2, -0.1, -0.1]),
    ("migration", [0.6, 0.7, 0.2, 0.4, 0.4, -0.2, -0.2, -0.2]),
    ("optimize", [0.7, 0.8, 0.6, 0.4, 0.3, -0.3, -0.2, -0.2]),
    ("panic", [0.6, 0.6, 0.2, 0.9, 0.1, -0.3, -0.2, -0.2]),
    ("proof", [0.9, 0.3, 1.0, 0.2, 0.3, -0.5, -0.4, -0.4]),
    ("prove", [0.9, 0.3, 1.0, 0.2, 0.3, -0.5, -0.4, -0.4]),
    ("refactor", [0.6, 0.8, 0.2, 0.4, 0.3, -0.2, -0.2, -0.2]),
    ("regex", [0.2, 0.3, 0.2, 0.2, -0.1, 0.3, 0.5, 0.5]),
    ("rewrite", [-0.3, -0.1, -0.3, -0.2, 0.1, 0.7, 0.4, 0.8]),
    ("security", [0.8, 0.8, 0.4, 0.6, 0.3, -0.3, -0.3, -0.3]),
    ("sentiment", [-0.5, -0.3, -0.3, -0.3, -0.2, 0.9, 0.9, 0.5]),
    ("shorten", [-0.5, -0.3, -0.3, -0.3, -0.2, 0.9, 0.6, 0.8]),
    ("summarize", [-0.3, -0.2, -0.3, -0.2, 0.2, 0.8, 0.7, 0.7]),
    ("theorem", [0.9, 0.3, 1.0, 0.1, 0.3, -0.5, -0.4, -0.4]),
    ("title", [-0.5, -0.3, -0.3, -0.3, -0.2, 0.9, 0.7, 0.8]),
    ("traceback", [0.6, 0.6, 0.2, 1.0, 0.1, -0.4, -0.3, -0.3]),
    ("translate", [-0.4, -0.3, -0.3, -0.3, -0.1, 0.8, 0.6, 0.8]),
    ("unsafe", [0.8, 0.9, 0.3, 0.7, 0.2, -0.4, -0.3, -0.3]),
    ("vulnerability", [0.9, 0.8, 0.4, 0.7, 0.3, -0.4, -0.3, -0.3]),
];

fn lookup_potion_embedding(token: &str) -> Option<&'static [f32; EMBED_DIM]> {
    POTION_VOCAB
        .binary_search_by_key(&token, |&(k, _)| k)
        .ok()
        .map(|idx| &POTION_VOCAB[idx].1)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Computes maximum JSON nesting depth in a single O(n) pass.
fn json_nesting_depth(val: &Value) -> usize {
    match val {
        Value::Object(map) => {
            1 + map.values().map(json_nesting_depth).max().unwrap_or(0)
        }
        Value::Array(arr) => {
            1 + arr.iter().map(json_nesting_depth).max().unwrap_or(0)
        }
        _ => 0,
    }
}

/// Extract plain text from OpenAI or Anthropic request JSON for sub-millisecond scoring.
fn extract_prompt_text_and_signals(payload: &Value, raw_len: usize) -> (String, StructuralSignals) {
    let mut text = String::with_capacity(raw_len.min(16_384));
    let mut signals = StructuralSignals {
        prompt_bytes: raw_len,
        estimated_tokens: conservative_token_floor(raw_len),
        json_nesting_depth: json_nesting_depth(payload),
        ..Default::default()
    };

    if let Some(tools) = payload.get("tools").and_then(|t| t.as_array()) {
        signals.tool_schema_count = tools.len();
        if !tools.is_empty() {
            signals.expects_json_or_tools = true;
        }
    }

    if payload.get("response_format").is_some() {
        signals.expects_json_or_tools = true;
    }

    // Anthropic top-level `system`
    if let Some(sys) = payload.get("system") {
        collect_content_text(sys, &mut text, &mut signals);
    }

    // OpenAI & Anthropic `messages`
    if let Some(msgs) = payload.get("messages").and_then(|m| m.as_array()) {
        for msg in msgs {
            if let Some(content) = msg.get("content") {
                collect_content_text(content, &mut text, &mut signals);
            }
        }
    }

    // Check stack-trace and git-diff markers
    if text.contains("Traceback (most recent call last)")
        || text.contains("panicked at")
        || text.contains("Stack trace:")
        || text.contains("SIGSEGV")
        || text.contains("NullPointerException")
    {
        signals.has_stack_trace = true;
    }

    if text.contains("diff --git") || (text.contains("@@ ") && text.contains("+++ ")) {
        signals.has_git_diff = true;
    }

    (text, signals)
}

fn collect_content_text(val: &Value, out: &mut String, signals: &mut StructuralSignals) {
    match val {
        Value::String(s) => {
            if out.len() < 32_768 {
                out.push_str(s);
                out.push(' ');
            }
        }
        Value::Array(parts) => {
            for part in parts {
                if let Some(ptype) = part.get("type").and_then(|t| t.as_str()) {
                    if matches!(ptype, "image_url" | "image" | "input_audio" | "document") {
                        signals.has_multimodal = true;
                    }
                }
                if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                    if out.len() < 32_768 {
                        out.push_str(t);
                        out.push(' ');
                    }
                }
            }
        }
        _ => {}
    }
}

/// Sub-millisecond Gear-1 complexity classifier fusing `potion-base-8M` vocabulary
/// lookup embeddings + logistic head with deterministic structural signals.
pub fn classify_request(payload: &Value, raw_len: usize) -> ClassificationResult {
    let (text, signals) = extract_prompt_text_and_signals(payload, raw_len);

    // 1. Vocabulary-lookup mean-pooled embedding dot product
    let mut pooled = [0.0f32; EMBED_DIM];
    let mut matched_tokens = 0u32;

    for raw_tok in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if raw_tok.len() < 3 || raw_tok.len() > 24 {
            continue;
        }
        let lower = raw_tok.to_ascii_lowercase();
        if let Some(vec) = lookup_potion_embedding(&lower) {
            for (acc, v) in pooled.iter_mut().zip(vec.iter()) {
                *acc += *v;
            }
            matched_tokens += 1;
        }
    }

    let embedding_logit = if matched_tokens > 0 {
        let inv = 1.0 / (matched_tokens as f32);
        let mut dot = LOGISTIC_BIAS;
        for i in 0..EMBED_DIM {
            dot += (pooled[i] * inv) * LOGISTIC_WEIGHTS[i];
        }
        dot
    } else {
        LOGISTIC_BIAS
    };

    // 2. Deterministic structural signals fusion
    let mut structural_logit = 0.0f32;
    if signals.estimated_tokens > 16_000 {
        structural_logit += 0.90;
    } else if signals.estimated_tokens > 4_000 {
        structural_logit += 0.35;
    } else if signals.estimated_tokens < 400 {
        structural_logit -= 0.45;
    }

    if signals.tool_schema_count >= 5 {
        structural_logit += 0.85;
    } else if signals.tool_schema_count > 0 {
        structural_logit += 0.25;
    }

    if signals.json_nesting_depth >= 8 {
        structural_logit += 0.45;
    }
    if signals.has_stack_trace {
        structural_logit += 1.15;
    }
    if signals.has_git_diff {
        structural_logit += 0.95;
    }
    if signals.has_multimodal {
        structural_logit += 1.40;
    }

    let complexity_score = sigmoid(embedding_logit + structural_logit);
    let tier = if complexity_score < 0.42 {
        ComplexityTier::Simple
    } else if complexity_score < 0.72 {
        ComplexityTier::Moderate
    } else {
        ComplexityTier::Frontier
    };

    ClassificationResult {
        embedding_logit,
        structural_logit,
        complexity_score,
        tier,
        signals,
    }
}
