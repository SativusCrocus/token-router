use anyhow::{Context, Result};
use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const DEFAULT_MAX_DB_MB: u64 = 250;
pub const FLUSH_INTERVAL_MS: u64 = 100;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerRecord {
    pub request_id: String,
    pub ts_unix: i64,
    pub mode: String,
    pub provider: String,
    pub requested_model: String,
    pub actual_model: String,
    pub gear: String,
    pub cache_status: String,
    pub h_sys_hex: String,
    pub uncached_input_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub output_tokens: i64,
    pub baseline_micro_usd: i64,
    pub actual_micro_usd: i64,
    pub savings_micro_usd: i64,
    pub overhead_us: i64,
    pub cache_break_prevented: i64,
    pub repo_slug: String,
    pub git_branch: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LedgerSummary {
    pub total_requests: i64,
    pub baseline_micro_usd: i64,
    pub actual_micro_usd: i64,
    pub savings_micro_usd: i64,
    pub savings_pct: f64,
    pub cache_breaks_prevented: i64,
    pub gear1_diverts: i64,
    pub gear2_effort_downgrades: i64,
    pub p99_overhead_ms: f64,
    pub repo_slug: String,
    pub git_branch: String,
    pub verification_digest: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HourlyRollup {
    pub hour_bucket: i64,
    pub repo_slug: String,
    pub git_branch: String,
    pub request_count: i64,
    pub baseline_micro_usd: i64,
    pub actual_micro_usd: i64,
    pub savings_micro_usd: i64,
    pub cache_breaks_prevented: i64,
    pub gear1_diverts: i64,
    pub gear2_effort_downgrades: i64,
}

enum WriterCommand {
    Record(Box<LedgerRecord>),
    Flush(crossbeam_channel::Sender<()>),
    Shutdown,
}

pub struct LedgerHandle {
    tx: Sender<WriterCommand>,
    db_path: PathBuf,
    _worker: Option<JoinHandle<()>>,
}

impl Drop for LedgerHandle {
    fn drop(&mut self) {
        let _ = self.tx.try_send(WriterCommand::Shutdown);
    }
}

/// Resolve default SQLite ledger path (`~/.token-router/ledger.db`).
pub fn default_db_path() -> PathBuf {
    if let Ok(p) = std::env::var("TOKEN_ROUTER_DB") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".token-router").join("ledger.db")
}

/// Auto-detect `(repo_slug, git_branch)` by inspecting `.git/HEAD` and `.git/config`.
pub fn detect_git_context(start_dir: Option<&Path>) -> (String, String) {
    let cwd = match start_dir {
        Some(p) => p.to_path_buf(),
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };

    let mut dir = cwd.as_path();
    loop {
        let git_dir = dir.join(".git");
        if git_dir.is_dir() {
            let branch = read_git_branch(&git_dir).unwrap_or_else(|| "detached".to_string());
            let slug = read_git_repo_slug(&git_dir).unwrap_or_else(|| {
                dir.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("local")
                    .to_string()
            });
            return (slug, branch);
        }
        match dir.parent() {
            Some(p) => dir = p,
            None => break,
        }
    }

    ("untracked".to_string(), "none".to_string())
}

fn read_git_branch(git_dir: &Path) -> Option<String> {
    let head = std::fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let trimmed = head.trim();
    if let Some(rest) = trimmed.strip_prefix("ref: refs/heads/") {
        Some(rest.to_string())
    } else if trimmed.len() >= 8 {
        Some(trimmed[..8].to_string())
    } else {
        None
    }
}

fn read_git_repo_slug(git_dir: &Path) -> Option<String> {
    let cfg = std::fs::read_to_string(git_dir.join("config")).ok()?;
    let mut in_origin = false;
    for line in cfg.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            in_origin = l == "[remote \"origin\"]";
            continue;
        }
        if in_origin {
            if let Some(url) = l.strip_prefix("url = ") {
                return parse_repo_slug_from_url(url.trim());
            }
        }
    }
    None
}

fn parse_repo_slug_from_url(url: &str) -> Option<String> {
    let cleaned = url.trim_end_matches(".git");
    if let Some(idx) = cleaned.rfind(':') {
        let tail = &cleaned[idx + 1..];
        let parts: Vec<&str> = tail.trim_start_matches('/').split('/').collect();
        if parts.len() >= 2 {
            return Some(format!(
                "{}/{}",
                parts[parts.len() - 2],
                parts[parts.len() - 1]
            ));
        }
    }
    let parts: Vec<&str> = cleaned.split('/').collect();
    if parts.len() >= 2 {
        return Some(format!(
            "{}/{}",
            parts[parts.len() - 2],
            parts[parts.len() - 1]
        ));
    }
    None
}

fn init_db(db_path: &Path) -> Result<Connection> {
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create ledger directory {}", parent.display()))?;
    }

    let conn = Connection::open(db_path)
        .with_context(|| format!("failed to open SQLite ledger {}", db_path.display()))?;

    conn.execute_batch(
        "
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA auto_vacuum = INCREMENTAL;
        PRAGMA busy_timeout = 5000;

        CREATE TABLE IF NOT EXISTS request_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            ts_unix INTEGER NOT NULL,
            hour_bucket INTEGER NOT NULL,
            mode TEXT NOT NULL,
            provider TEXT NOT NULL,
            requested_model TEXT NOT NULL,
            actual_model TEXT NOT NULL,
            gear TEXT NOT NULL,
            cache_status TEXT NOT NULL,
            h_sys_hex TEXT NOT NULL,
            uncached_input_tokens INTEGER NOT NULL,
            cache_read_tokens INTEGER NOT NULL,
            cache_write_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            baseline_micro_usd INTEGER NOT NULL,
            actual_micro_usd INTEGER NOT NULL,
            savings_micro_usd INTEGER NOT NULL,
            overhead_us INTEGER NOT NULL,
            cache_break_prevented INTEGER NOT NULL,
            repo_slug TEXT NOT NULL,
            git_branch TEXT NOT NULL
        ) STRICT;

        CREATE INDEX IF NOT EXISTS idx_request_ledger_ts ON request_ledger(ts_unix);
        CREATE INDEX IF NOT EXISTS idx_request_ledger_branch ON request_ledger(repo_slug, git_branch);

        CREATE TABLE IF NOT EXISTS hourly_rollups (
            hour_bucket INTEGER NOT NULL,
            repo_slug TEXT NOT NULL,
            git_branch TEXT NOT NULL,
            request_count INTEGER NOT NULL,
            baseline_micro_usd INTEGER NOT NULL,
            actual_micro_usd INTEGER NOT NULL,
            savings_micro_usd INTEGER NOT NULL,
            cache_breaks_prevented INTEGER NOT NULL,
            gear1_diverts INTEGER NOT NULL,
            gear2_effort_downgrades INTEGER NOT NULL,
            PRIMARY KEY (hour_bucket, repo_slug, git_branch)
        ) STRICT;
        ",
    )?;

    Ok(conn)
}

impl LedgerHandle {
    pub fn open(db_path: PathBuf, max_db_mb: u64) -> Result<Self> {
        // Initialize schema synchronously so readers can immediately query.
        let conn = init_db(&db_path)?;
        let (tx, rx) = bounded::<WriterCommand>(4096);
        let worker_path = db_path.clone();

        let worker = thread::Builder::new()
            .name("token-router-ledger".to_string())
            .spawn(move || {
                run_writer_loop(conn, rx, max_db_mb, worker_path);
            })
            .context("failed to spawn ledger writer thread")?;

        Ok(Self {
            tx,
            db_path,
            _worker: Some(worker),
        })
    }

    /// Non-blocking enqueue into the crossbeam MPSC channel.
    /// Drops gracefully if saturated so the proxy hot path never stalls.
    pub fn record_nonblocking(&self, rec: LedgerRecord) -> bool {
        match self.tx.try_send(WriterCommand::Record(Box::new(rec))) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => false,
        }
    }

    /// Synchronously wait for all queued records to flush to SQLite WAL.
    pub fn flush(&self) {
        let (ack_tx, ack_rx) = bounded(1);
        if self.tx.send(WriterCommand::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv_timeout(Duration::from_secs(3));
        }
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }
}

fn run_writer_loop(
    mut conn: Connection,
    rx: Receiver<WriterCommand>,
    max_db_mb: u64,
    _db_path: PathBuf,
) {
    let mut batch: Vec<LedgerRecord> = Vec::with_capacity(256);
    let mut last_flush = Instant::now();
    let mut writes_since_rotation_check = 0u64;
    let flush_every = Duration::from_millis(FLUSH_INTERVAL_MS);

    loop {
        let timeout = flush_every.saturating_sub(last_flush.elapsed());
        match rx.recv_timeout(timeout) {
            Ok(WriterCommand::Record(rec)) => {
                batch.push(*rec);
                if batch.len() >= 256 {
                    flush_batch(&mut conn, &mut batch);
                    writes_since_rotation_check += 256;
                    last_flush = Instant::now();
                }
            }
            Ok(WriterCommand::Flush(ack)) => {
                if !batch.is_empty() {
                    let n = batch.len() as u64;
                    flush_batch(&mut conn, &mut batch);
                    writes_since_rotation_check += n;
                    last_flush = Instant::now();
                }
                let _ = ack.send(());
            }
            Ok(WriterCommand::Shutdown) => {
                if !batch.is_empty() {
                    flush_batch(&mut conn, &mut batch);
                }
                break;
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                if !batch.is_empty() {
                    let n = batch.len() as u64;
                    flush_batch(&mut conn, &mut batch);
                    writes_since_rotation_check += n;
                }
                last_flush = Instant::now();
            }
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                if !batch.is_empty() {
                    flush_batch(&mut conn, &mut batch);
                }
                break;
            }
        }

        if writes_since_rotation_check >= 500 {
            enforce_disk_cap(&conn, max_db_mb);
            writes_since_rotation_check = 0;
        }
    }
}

fn flush_batch(conn: &mut Connection, batch: &mut Vec<LedgerRecord>) {
    if batch.is_empty() {
        return;
    }

    let Ok(tx) = conn.transaction() else {
        batch.clear();
        return;
    };

    {
        let Ok(mut stmt_req) = tx.prepare_cached(
            "INSERT INTO request_ledger (
                request_id, ts_unix, hour_bucket, mode, provider,
                requested_model, actual_model, gear, cache_status, h_sys_hex,
                uncached_input_tokens, cache_read_tokens, cache_write_tokens, output_tokens,
                baseline_micro_usd, actual_micro_usd, savings_micro_usd,
                overhead_us, cache_break_prevented, repo_slug, git_branch
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21)",
        ) else {
            batch.clear();
            return;
        };

        let Ok(mut stmt_rollup) = tx.prepare_cached(
            "INSERT INTO hourly_rollups (
                hour_bucket, repo_slug, git_branch, request_count,
                baseline_micro_usd, actual_micro_usd, savings_micro_usd,
                cache_breaks_prevented, gear1_diverts, gear2_effort_downgrades
            ) VALUES (?1, ?2, ?3, 1, ?4, ?5, ?6, ?7, ?8, ?9)
            ON CONFLICT(hour_bucket, repo_slug, git_branch) DO UPDATE SET
                request_count = request_count + 1,
                baseline_micro_usd = baseline_micro_usd + excluded.baseline_micro_usd,
                actual_micro_usd = actual_micro_usd + excluded.actual_micro_usd,
                savings_micro_usd = savings_micro_usd + excluded.savings_micro_usd,
                cache_breaks_prevented = cache_breaks_prevented + excluded.cache_breaks_prevented,
                gear1_diverts = gear1_diverts + excluded.gear1_diverts,
                gear2_effort_downgrades = gear2_effort_downgrades + excluded.gear2_effort_downgrades",
        ) else {
            batch.clear();
            return;
        };

        for r in batch.drain(..) {
            let hour_bucket = (r.ts_unix / 3600) * 3600;
            let gear1 = if r.gear == "gear-1-divert" { 1i64 } else { 0i64 };
            let gear2 = if r.gear == "gear-2-effort" { 1i64 } else { 0i64 };

            let _ = stmt_req.execute(params![
                r.request_id,
                r.ts_unix,
                hour_bucket,
                r.mode,
                r.provider,
                r.requested_model,
                r.actual_model,
                r.gear,
                r.cache_status,
                r.h_sys_hex,
                r.uncached_input_tokens,
                r.cache_read_tokens,
                r.cache_write_tokens,
                r.output_tokens,
                r.baseline_micro_usd,
                r.actual_micro_usd,
                r.savings_micro_usd,
                r.overhead_us,
                r.cache_break_prevented,
                r.repo_slug,
                r.git_branch
            ]);

            let _ = stmt_rollup.execute(params![
                hour_bucket,
                r.repo_slug,
                r.git_branch,
                r.baseline_micro_usd,
                r.actual_micro_usd,
                r.savings_micro_usd,
                r.cache_break_prevented,
                gear1,
                gear2
            ]);
        }
    }

    let _ = tx.commit();
}

/// Bounded disk rotation: if DB size exceeds `max_db_mb`, prune oldest 20% of `request_ledger`
/// and run incremental vacuum so developer disks never fill up.
fn enforce_disk_cap(conn: &Connection, max_db_mb: u64) {
    let page_count: i64 = conn
        .query_row("PRAGMA page_count", [], |r| r.get(0))
        .unwrap_or(0);
    let page_size: i64 = conn
        .query_row("PRAGMA page_size", [], |r| r.get(0))
        .unwrap_or(4096);

    let db_bytes = (page_count.max(0) as u64).saturating_mul(page_size.max(0) as u64);
    let limit_bytes = max_db_mb.saturating_mul(1024 * 1024);

    if db_bytes > limit_bytes {
        let _ = conn.execute(
            "DELETE FROM request_ledger WHERE id IN (
                SELECT id FROM request_ledger ORDER BY id ASC LIMIT (
                    SELECT MAX(1, COUNT(*) / 5) FROM request_ledger
                )
            )",
            [],
        );
        let _ = conn.execute_batch("PRAGMA incremental_vacuum(256);");
    }
}

/// Query aggregated receipt summary from the SQLite ledger.
pub fn query_summary(db_path: &Path, branch_filter: Option<&str>) -> Result<LedgerSummary> {
    let conn = init_db(db_path)?;

    let (
        total_requests,
        baseline_micro_usd,
        actual_micro_usd,
        savings_micro_usd,
        cache_breaks_prevented,
        gear1_diverts,
        gear2_effort_downgrades,
    ): (i64, i64, i64, i64, i64, i64, i64) = if let Some(branch) = branch_filter {
        conn.query_row(
            "SELECT
                COUNT(*),
                COALESCE(SUM(baseline_micro_usd), 0),
                COALESCE(SUM(actual_micro_usd), 0),
                COALESCE(SUM(savings_micro_usd), 0),
                COALESCE(SUM(cache_break_prevented), 0),
                COALESCE(SUM(CASE WHEN gear = 'gear-1-divert' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN gear = 'gear-2-effort' THEN 1 ELSE 0 END), 0)
             FROM request_ledger WHERE git_branch = ?1",
            params![branch],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                ))
            },
        )?
    } else {
        conn.query_row(
            "SELECT
                COUNT(*),
                COALESCE(SUM(baseline_micro_usd), 0),
                COALESCE(SUM(actual_micro_usd), 0),
                COALESCE(SUM(savings_micro_usd), 0),
                COALESCE(SUM(cache_break_prevented), 0),
                COALESCE(SUM(CASE WHEN gear = 'gear-1-divert' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN gear = 'gear-2-effort' THEN 1 ELSE 0 END), 0)
             FROM request_ledger",
            [],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                ))
            },
        )?
    };

    // Compute exact P99 proxy overhead from overhead_us samples
    let mut overheads: Vec<i64> = Vec::new();
    {
        let mut stmt = if branch_filter.is_some() {
            conn.prepare("SELECT overhead_us FROM request_ledger WHERE git_branch = ?1 ORDER BY overhead_us ASC")?
        } else {
            conn.prepare("SELECT overhead_us FROM request_ledger ORDER BY overhead_us ASC")?
        };
        if let Some(b) = branch_filter {
            for val in stmt.query_map(params![b], |r| r.get::<_, i64>(0))?.flatten() {
                overheads.push(val);
            }
        } else {
            for val in stmt.query_map([], |r| r.get::<_, i64>(0))?.flatten() {
                overheads.push(val);
            }
        }
    }

    let p99_overhead_ms = if overheads.is_empty() {
        0.0
    } else {
        let idx = ((overheads.len() as f64 * 0.99).ceil() as usize)
            .saturating_sub(1)
            .min(overheads.len() - 1);
        overheads[idx] as f64 / 1000.0
    };

    let savings_pct = if baseline_micro_usd > 0 {
        (savings_micro_usd as f64 / baseline_micro_usd as f64) * 100.0
    } else {
        0.0
    };

    let (repo_slug, git_branch) = detect_git_context(None);

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"token-router:receipt:v1:");
    hasher.update(&total_requests.to_le_bytes());
    hasher.update(&baseline_micro_usd.to_le_bytes());
    hasher.update(&actual_micro_usd.to_le_bytes());
    hasher.update(&savings_micro_usd.to_le_bytes());
    hasher.update(&cache_breaks_prevented.to_le_bytes());
    hasher.update(&gear1_diverts.to_le_bytes());
    hasher.update(&gear2_effort_downgrades.to_le_bytes());
    let verification_digest = hasher.finalize().to_hex()[..16].to_string();

    Ok(LedgerSummary {
        total_requests,
        baseline_micro_usd,
        actual_micro_usd,
        savings_micro_usd,
        savings_pct,
        cache_breaks_prevented,
        gear1_diverts,
        gear2_effort_downgrades,
        p99_overhead_ms,
        repo_slug,
        git_branch,
        verification_digest,
    })
}

pub fn query_hourly_rollups(db_path: &Path) -> Result<Vec<HourlyRollup>> {
    let conn = init_db(db_path)?;
    let mut stmt = conn.prepare(
        "SELECT hour_bucket, repo_slug, git_branch, request_count,
                baseline_micro_usd, actual_micro_usd, savings_micro_usd,
                cache_breaks_prevented, gear1_diverts, gear2_effort_downgrades
         FROM hourly_rollups
         ORDER BY hour_bucket DESC
         LIMIT 168",
    )?;

    let rows = stmt.query_map([], |r| {
        Ok(HourlyRollup {
            hour_bucket: r.get(0)?,
            repo_slug: r.get(1)?,
            git_branch: r.get(2)?,
            request_count: r.get(3)?,
            baseline_micro_usd: r.get(4)?,
            actual_micro_usd: r.get(5)?,
            savings_micro_usd: r.get(6)?,
            cache_breaks_prevented: r.get(7)?,
            gear1_diverts: r.get(8)?,
            gear2_effort_downgrades: r.get(9)?,
        })
    })?;

    let mut out = Vec::new();
    for row in rows.flatten() {
        out.push(row);
    }
    Ok(out)
}
