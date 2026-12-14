-- D1 Team FinOps Rollup & Policy Schema (Zero-PII Metadata Only)
CREATE TABLE IF NOT EXISTS team_hourly_rollups (
  org_id TEXT NOT NULL,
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
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (org_id, hour_bucket, repo_slug, git_branch)
);

CREATE TABLE IF NOT EXISTS team_policies (
  org_id TEXT PRIMARY KEY,
  default_mode TEXT NOT NULL DEFAULT 'dry-run',
  cross_provider_allowed INTEGER NOT NULL DEFAULT 0,
  max_monthly_budget_micro_usd INTEGER NOT NULL DEFAULT 0,
  blocked_models_json TEXT NOT NULL DEFAULT '[]',
  updated_at INTEGER NOT NULL
);
