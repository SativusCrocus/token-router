use crate::ledger::{
    default_db_path, query_hourly_rollups, query_summary, LedgerHandle, LedgerSummary,
    DEFAULT_MAX_DB_MB,
};
use crate::pricing::{format_micro_usd_short, RateCatalog};
use crate::proxy::{build_router, ProxyConfig, ProxyMode, ProxyState};
use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const PR_COMMENT_MARKER: &str = "[//]: <> (token-router-cost-diff)";

#[derive(Parser, Debug)]
#[command(
    name = "token-router",
    version,
    about = "Zero-key-custody local AI cost & prompt-cache arbitrage proxy"
)]
pub struct Cli {
    /// Path to SQLite metadata ledger (default: ~/.token-router/ledger.db)
    #[arg(long, global = true, env = "TOKEN_ROUTER_DB")]
    pub db: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Start the local HTTP/2 reverse proxy (defaults to --dry-run if no mode flag is passed)
    Start {
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Shadow mode: forward untouched requests while proving exact counterfactual savings
        #[arg(long, conflicts_with = "enforce")]
        dry_run: bool,

        /// Live arbitrage mode: enforce Gear-1 diverts, Gear-2 effort modulation, and 1h TTL promotion
        #[arg(long, conflicts_with = "dry_run")]
        enforce: bool,

        /// Allow routing across vendor families (e.g. Anthropic -> DeepSeek/Local vLLM)
        #[arg(long, default_value_t = false)]
        cross_provider: bool,

        /// Maximum SQLite ledger size in MB before automatic rotation
        #[arg(long, default_value_t = DEFAULT_MAX_DB_MB)]
        max_db_mb: u64,
    },

    /// Print a crisp terminal FinOps receipt from the local metadata ledger
    Status {
        /// Optional git branch filter
        #[arg(long)]
        branch: Option<String>,
    },

    /// Generate a zero-PII, cryptographically self-consistent SVG benchmark card
    Share {
        #[arg(long, default_value = "savings.svg")]
        out: PathBuf,
    },

    /// Post or idempotently update a GitHub PR cost-diff receipt comment
    PrComment {
        /// GitHub repository in owner/repo format
        #[arg(long, env = "GITHUB_REPOSITORY")]
        repo: String,

        /// Pull request number
        #[arg(long)]
        pr: u64,

        /// GitHub API base URL (override for GitHub Enterprise or tests)
        #[arg(long, default_value = "https://api.github.com")]
        api_base: String,

        /// GitHub token (or GITHUB_TOKEN env var)
        #[arg(long, env = "GITHUB_TOKEN", default_value = "")]
        token: String,

        /// Optional git branch filter
        #[arg(long)]
        branch: Option<String>,
    },

    /// Sync anonymized hourly rollups to a Team FinOps Cloudflare Worker endpoint
    Sync {
        /// Team FinOps ingest URL (e.g. https://finops.example.workers.dev)
        #[arg(long, env = "TOKEN_ROUTER_SYNC_URL")]
        endpoint: String,

        /// Optional team bearer token
        #[arg(long, env = "TOKEN_ROUTER_TEAM_KEY", default_value = "")]
        api_key: String,
    },
}

pub fn resolve_mode(dry_run: bool, enforce: bool) -> ProxyMode {
    if enforce {
        ProxyMode::Enforce
    } else {
        // Default to --dry-run on first run if no mode flag is passed.
        let _ = dry_run;
        ProxyMode::DryRun
    }
}

pub async fn run_cli(cli: Cli) -> Result<()> {
    let db_path = cli.db.unwrap_or_else(default_db_path);

    match cli.command {
        Commands::Start {
            port,
            dry_run,
            enforce,
            cross_provider,
            max_db_mb,
        } => {
            let mode = resolve_mode(dry_run, enforce);
            let mut catalog = RateCatalog::late_2026();
            let local_models = catalog.probe_local_endpoints().await;

            let ledger = Arc::new(LedgerHandle::open(db_path.clone(), max_db_mb)?);
            let config = ProxyConfig {
                mode,
                cross_provider,
                ..Default::default()
            };

            let state = Arc::new(ProxyState::new(config, catalog, ledger));
            let app = build_router(state);

            let addr = SocketAddr::from(([127, 0, 0, 1], port));
            let listener = tokio::net::TcpListener::bind(addr)
                .await
                .with_context(|| format!("failed to bind to {addr}"))?;

            println!("┌──────────────────────────────────────────────────────────────┐");
            println!("│  token-router v{}  |  mode: {:<8}  |  zero-key-custody │", env!("CARGO_PKG_VERSION"), mode.as_str());
            println!("├──────────────────────────────────────────────────────────────┤");
            println!("│  OPENAI_BASE_URL=http://127.0.0.1:{:<5}/v1                  │", port);
            println!("│  ANTHROPIC_BASE_URL=http://127.0.0.1:{:<5}                  │", port);
            println!("│  Ledger: {:<51} │", truncate_middle(&db_path.display().to_string(), 51));
            if !local_models.is_empty() {
                println!("│  Local probes: {:<45} │", truncate_middle(&local_models.join(", "), 45));
            }
            println!("└──────────────────────────────────────────────────────────────┘");

            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await?;
            Ok(())
        }
        Commands::Status { branch } => {
            let summary = query_summary(&db_path, branch.as_deref())?;
            println!("{}", format_status_receipt(&summary));
            Ok(())
        }
        Commands::Share { out } => {
            let summary = query_summary(&db_path, None)?;
            let svg = render_savings_svg(&summary);
            std::fs::write(&out, svg)
                .with_context(|| format!("failed writing SVG card to {}", out.display()))?;
            println!(
                "Wrote zero-PII benchmark card to {} (digest: {})",
                out.display(),
                summary.verification_digest
            );
            Ok(())
        }
        Commands::PrComment {
            repo,
            pr,
            api_base,
            token,
            branch,
        } => {
            let summary = query_summary(&db_path, branch.as_deref())?;
            let outcome = post_or_update_pr_comment(&api_base, &repo, pr, &token, &summary).await?;
            println!(
                "PR #{pr} cost-diff comment {} (id: {})",
                outcome.action, outcome.comment_id
            );
            Ok(())
        }
        Commands::Sync { endpoint, api_key } => {
            let rollups = query_hourly_rollups(&db_path)?;
            let count = sync_rollups(&endpoint, &api_key, &rollups).await?;
            println!("Synced {count} anonymized hourly rollups to {endpoint}");
            Ok(())
        }
    }
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

fn truncate_middle(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        return s.to_string();
    }
    let keep = (max_len.saturating_sub(3)) / 2;
    format!("{}...{}", &s[..keep], &s[s.len() - keep..])
}

/// Format a crisp terminal receipt for `token-router status`.
pub fn format_status_receipt(s: &LedgerSummary) -> String {
    let baseline = format_micro_usd_short(s.baseline_micro_usd);
    let actual = format_micro_usd_short(s.actual_micro_usd);
    let savings = format_micro_usd_short(s.savings_micro_usd);
    format!(
        "\
┌────────────────────────────────────────────────────────┐
│               token-router FinOps Receipt              │
├────────────────────────────────────────────────────────┤
│  Requests Observed:         {:>24}   │
│  Baseline Spend:            {:>24}   │
│  Actual Spend:              {:>24}   │
│  Net Savings:               {:>15} ({:>5.1}%)   │
├────────────────────────────────────────────────────────┤
│  Cache-Break Events Prevented: {:>21}   │
│  Gear-1 Diverts:               {:>21}   │
│  Gear-2 Effort Downgrades:     {:>21}   │
│  P99 Proxy Overhead:           {:>18.2} ms   │
├────────────────────────────────────────────────────────┤
│  BLAKE3 Digest: {:<38} │
└────────────────────────────────────────────────────────┘",
        s.total_requests,
        baseline,
        actual,
        savings,
        s.savings_pct,
        s.cache_breaks_prevented,
        s.gear1_diverts,
        s.gear2_effort_downgrades,
        s.p99_overhead_ms,
        s.verification_digest
    )
}

/// Generate a zero-PII, cryptographically self-consistent SVG benchmark card.
pub fn render_savings_svg(s: &LedgerSummary) -> String {
    let baseline = format_micro_usd_short(s.baseline_micro_usd);
    let actual = format_micro_usd_short(s.actual_micro_usd);
    let savings = format_micro_usd_short(s.savings_micro_usd);
    let pct = format!("{:.1}%", s.savings_pct);
    let p99 = format!("{:.2} ms", s.p99_overhead_ms);

    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="680" height="260" viewBox="0 0 680 260" role="img" aria-label="token-router benchmark receipt">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1020"/>
      <stop offset="100%" stop-color="#131b2e"/>
    </linearGradient>
    <linearGradient id="accent" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
  </defs>
  <rect width="680" height="260" rx="16" fill="url(#bg)" stroke="#1e293b" stroke-width="1.5"/>
  <rect x="0" y="0" width="680" height="4" rx="2" fill="url(#accent)"/>
  <text x="28" y="38" fill="#f8fafc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="16" font-weight="700">token-router // Zero-PII FinOps Benchmark Card</text>
  <text x="652" y="38" text-anchor="end" fill="#64748b" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">blake3:{digest}</text>

  <rect x="28" y="58" width="200" height="84" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="42" y="82" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="12">NET SAVINGS</text>
  <text x="42" y="114" fill="#10b981" font-family="ui-monospace,monospace" font-size="24" font-weight="700">{savings}</text>
  <text x="42" y="132" fill="#38bdf8" font-family="ui-monospace,monospace" font-size="12">{pct} vs baseline</text>

  <rect x="240" y="58" width="200" height="84" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="254" y="82" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="12">BASELINE → ACTUAL</text>
  <text x="254" y="112" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="18" font-weight="700">{baseline} → {actual}</text>
  <text x="254" y="132" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="12">{reqs} requests</text>

  <rect x="452" y="58" width="200" height="84" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="466" y="82" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="12">P99 PROXY OVERHEAD</text>
  <text x="466" y="114" fill="#38bdf8" font-family="ui-monospace,monospace" font-size="24" font-weight="700">{p99}</text>
  <text x="466" y="132" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="12">zero-key-custody</text>

  <rect x="28" y="158" width="624" height="66" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="46" y="184" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">CACHE-BREAKS PREVENTED</text>
  <text x="46" y="208" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="18" font-weight="700">{cb}</text>

  <text x="260" y="184" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">GEAR-1 DIVERTS</text>
  <text x="260" y="208" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="18" font-weight="700">{g1}</text>

  <text x="450" y="184" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11">GEAR-2 EFFORT DOWNGRADES</text>
  <text x="450" y="208" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="18" font-weight="700">{g2}</text>

  <text x="28" y="246" fill="#64748b" font-family="ui-monospace,monospace" font-size="11">Zero prompts or API keys stored · Verified integer micro-dollar conservation</text>
</svg>"##,
        digest = s.verification_digest,
        savings = savings,
        pct = pct,
        baseline = baseline,
        actual = actual,
        reqs = s.total_requests,
        p99 = p99,
        cb = s.cache_breaks_prevented,
        g1 = s.gear1_diverts,
        g2 = s.gear2_effort_downgrades,
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrCommentOutcome {
    pub action: String,
    pub comment_id: u64,
    pub body: String,
}

/// Build the markdown body for the idempotent GitHub PR cost-diff receipt.
pub fn build_pr_comment_body(s: &LedgerSummary) -> String {
    let baseline = format_micro_usd_short(s.baseline_micro_usd);
    let actual = format_micro_usd_short(s.actual_micro_usd);
    let savings = format_micro_usd_short(s.savings_micro_usd);
    format!(
        "{marker}\n### token-router AI Cost & Cache Receipt\n\n\
| Metric | Value |\n\
|---|---|\n\
| Requests Observed | `{reqs}` |\n\
| Baseline Spend | `{baseline}` |\n\
| Actual Spend | `{actual}` |\n\
| **Net Savings** | **`{savings}` ({pct:.1}%)** |\n\
| Cache-Break Events Prevented | `{cb}` |\n\
| Gear-1 Diverts | `{g1}` |\n\
| Gear-2 Effort Downgrades | `{g2}` |\n\
| P99 Proxy Overhead | `{p99:.2} ms` |\n\n\
<sub>Verified BLAKE3 digest: `{digest}` · Zero prompts or API keys stored.</sub>\n",
        marker = PR_COMMENT_MARKER,
        reqs = s.total_requests,
        baseline = baseline,
        actual = actual,
        savings = savings,
        pct = s.savings_pct,
        cb = s.cache_breaks_prevented,
        g1 = s.gear1_diverts,
        g2 = s.gear2_effort_downgrades,
        p99 = s.p99_overhead_ms,
        digest = s.verification_digest
    )
}

/// Idempotently create or update the PR cost-diff comment using `PR_COMMENT_MARKER`.
pub async fn post_or_update_pr_comment(
    api_base: &str,
    repo: &str,
    pr: u64,
    token: &str,
    summary: &LedgerSummary,
) -> Result<PrCommentOutcome> {
    let client = reqwest::Client::builder()
        .user_agent("token-router-cli/0.1")
        .build()?;

    let base = api_base.trim_end_matches('/');
    let list_url = format!("{base}/repos/{repo}/issues/{pr}/comments");

    let mut req = client.get(&list_url);
    if !token.is_empty() {
        req = req.bearer_auth(token);
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        bail!("failed listing PR comments: HTTP {}", resp.status());
    }
    let comments: Vec<Value> = resp.json().await?;

    let existing_id = comments.iter().find_map(|c| {
        let body = c.get("body").and_then(|b| b.as_str()).unwrap_or("");
        if body.contains(PR_COMMENT_MARKER) {
            c.get("id").and_then(|id| id.as_u64())
        } else {
            None
        }
    });

    let body = build_pr_comment_body(summary);

    if let Some(comment_id) = existing_id {
        let patch_url = format!("{base}/repos/{repo}/issues/comments/{comment_id}");
        let mut req = client.patch(&patch_url).json(&json!({ "body": body }));
        if !token.is_empty() {
            req = req.bearer_auth(token);
        }
        let resp = req.send().await?;
        if !resp.status().is_success() {
            bail!("failed updating PR comment {comment_id}: HTTP {}", resp.status());
        }
        Ok(PrCommentOutcome {
            action: "updated".to_string(),
            comment_id,
            body,
        })
    } else {
        let mut req = client.post(&list_url).json(&json!({ "body": body }));
        if !token.is_empty() {
            req = req.bearer_auth(token);
        }
        let resp = req.send().await?;
        if !resp.status().is_success() {
            bail!("failed creating PR comment: HTTP {}", resp.status());
        }
        let created: Value = resp.json().await?;
        let comment_id = created.get("id").and_then(|id| id.as_u64()).unwrap_or(0);
        Ok(PrCommentOutcome {
            action: "created".to_string(),
            comment_id,
            body,
        })
    }
}

pub async fn sync_rollups(
    endpoint: &str,
    api_key: &str,
    rollups: &[crate::ledger::HourlyRollup],
) -> Result<usize> {
    let client = reqwest::Client::builder()
        .user_agent("token-router-cli/0.1")
        .build()?;
    let url = format!("{}/v1/ingest", endpoint.trim_end_matches('/'));
    let mut req = client.post(&url).json(&json!({ "rollups": rollups }));
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        bail!("rollup sync failed: HTTP {}", resp.status());
    }
    Ok(rollups.len())
}

pub fn write_svg_card(db_path: &Path, out_path: &Path) -> Result<LedgerSummary> {
    let summary = query_summary(db_path, None)?;
    let svg = render_savings_svg(&summary);
    std::fs::write(out_path, svg)?;
    Ok(summary)
}
