export interface Env {
  DB: D1Database;
  TEAM_API_KEY?: string;
  STRIPE_SECRET_KEY?: string;
  STRIPE_PRICE_ID_TEAM_SEAT: string;
  STRIPE_SUCCESS_URL: string;
  STRIPE_CANCEL_URL: string;
}

interface HourlyRollup {
  hour_bucket: number;
  repo_slug: string;
  git_branch: string;
  request_count: number;
  baseline_micro_usd: number;
  actual_micro_usd: number;
  savings_micro_usd: number;
  cache_breaks_prevented: number;
  gear1_diverts: number;
  gear2_effort_downgrades: number;
}

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

function jsonResp(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS },
  });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);

    // Health check
    if (url.pathname === "/health") {
      return jsonResp({ status: "ok", service: "token-router-finops" });
    }

    // One trusted team per deployment. Never expose rollups without a key.
    if (["/v1/ingest", "/v1/rollups", "/v1/policy"].includes(url.pathname)) {
      if (!env.TEAM_API_KEY) return jsonResp({ error: "team_key_required" }, 503);
      if (request.headers.get("Authorization") !== `Bearer ${env.TEAM_API_KEY}`) {
        return jsonResp({ error: "unauthorized" }, 401);
      }
    }

    // POST /v1/ingest — receive zero-PII hourly rollups from `token-router sync`
    if (url.pathname === "/v1/ingest" && request.method === "POST") {


      const body = (await request.json()) as { org_id?: string; rollups?: HourlyRollup[] };
      const orgId = body.org_id || "default-org";
      const rollups = Array.isArray(body.rollups) ? body.rollups : [];
      const now = Math.floor(Date.now() / 1000);

      const stmts = rollups.map((r) =>
        env.DB.prepare(
          `INSERT INTO team_hourly_rollups (
            org_id, hour_bucket, repo_slug, git_branch, request_count,
            baseline_micro_usd, actual_micro_usd, savings_micro_usd,
            cache_breaks_prevented, gear1_diverts, gear2_effort_downgrades, updated_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(org_id, hour_bucket, repo_slug, git_branch) DO UPDATE SET
            request_count = excluded.request_count,
            baseline_micro_usd = excluded.baseline_micro_usd,
            actual_micro_usd = excluded.actual_micro_usd,
            savings_micro_usd = excluded.savings_micro_usd,
            cache_breaks_prevented = excluded.cache_breaks_prevented,
            gear1_diverts = excluded.gear1_diverts,
            gear2_effort_downgrades = excluded.gear2_effort_downgrades,
            updated_at = excluded.updated_at`
        ).bind(
          orgId,
          r.hour_bucket,
          r.repo_slug,
          r.git_branch,
          r.request_count,
          r.baseline_micro_usd,
          r.actual_micro_usd,
          r.savings_micro_usd,
          r.cache_breaks_prevented,
          r.gear1_diverts,
          r.gear2_effort_downgrades,
          now
        )
      );

      if (stmts.length > 0) {
        await env.DB.batch(stmts);
      }

      return jsonResp({ ingested: stmts.length, org_id: orgId });
    }

    // GET /v1/rollups?org_id=... — aggregate Team FinOps savings summary
    if (url.pathname === "/v1/rollups" && request.method === "GET") {
      const orgId = url.searchParams.get("org_id") || "default-org";
      const row = await env.DB.prepare(
        `SELECT
          COALESCE(SUM(request_count), 0) AS total_requests,
          COALESCE(SUM(baseline_micro_usd), 0) AS baseline_micro_usd,
          COALESCE(SUM(actual_micro_usd), 0) AS actual_micro_usd,
          COALESCE(SUM(savings_micro_usd), 0) AS savings_micro_usd,
          COALESCE(SUM(cache_breaks_prevented), 0) AS cache_breaks_prevented,
          COALESCE(SUM(gear1_diverts), 0) AS gear1_diverts,
          COALESCE(SUM(gear2_effort_downgrades), 0) AS gear2_effort_downgrades
         FROM team_hourly_rollups WHERE org_id = ?`
      )
        .bind(orgId)
        .first();

      return jsonResp({ org_id: orgId, summary: row });
    }

    // GET /v1/policy?org_id=... — fetch org routing policy
    if (url.pathname === "/v1/policy" && request.method === "GET") {
      const orgId = url.searchParams.get("org_id") || "default-org";
      const policy = await env.DB.prepare(
        `SELECT org_id, default_mode, cross_provider_allowed, max_monthly_budget_micro_usd, blocked_models_json
         FROM team_policies WHERE org_id = ?`
      )
        .bind(orgId)
        .first();

      return jsonResp(
        policy ?? {
          org_id: orgId,
          default_mode: "dry-run",
          cross_provider_allowed: 0,
          max_monthly_budget_micro_usd: 0,
          blocked_models_json: "[]",
        }
      );
    }

    // POST /v1/checkout — create $29/seat/mo Team FinOps Stripe Checkout session
    if (url.pathname === "/v1/checkout" && request.method === "POST") {
      const body = (await request.json()) as { seats?: number; email?: string };
      const seats = Math.max(1, Math.min(500, Math.floor(body.seats ?? 5)));

      if (!env.STRIPE_SECRET_KEY) {
        return jsonResp({
          mode: "preview",
          plan: "Team FinOps ($29/seat/mo)",
          seats,
          monthly_usd: seats * 29,
        });
      }

      const form = new URLSearchParams({
        mode: "subscription",
        "line_items[0][price]": env.STRIPE_PRICE_ID_TEAM_SEAT,
        "line_items[0][quantity]": String(seats),
        success_url: env.STRIPE_SUCCESS_URL,
        cancel_url: env.STRIPE_CANCEL_URL,
      });
      if (body.email) {
        form.set("customer_email", body.email);
      }

      const stripeResp = await fetch("https://api.stripe.com/v1/checkout/sessions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.STRIPE_SECRET_KEY}`,
          "Content-Type": "application/x-www-form-urlencoded",
        },
        body: form.toString(),
      });
      const session = (await stripeResp.json()) as { url?: string; id?: string; error?: unknown };
      if (!stripeResp.ok) {
        return jsonResp({ error: "stripe_error", details: session.error }, 502);
      }
      return jsonResp({ session_id: session.id, checkout_url: session.url, seats, monthly_usd: seats * 29 });
    }

    return jsonResp({ error: "not_found" }, 404);
  },
};
