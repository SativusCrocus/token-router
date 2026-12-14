<p align="center">
  <img src="docs/architecture.svg" width="100%" alt="token-router routes SDK calls through a local Rust proxy, compares model switching with cache pinning and records costs in SQLite.">
</p>

<h1 align="center">token-router</h1>
<p align="center">
  <a href="#product-tour">Product tour</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#routing-decisions">Routing decisions</a> ·
  <a href="#interactive-simulator">Simulator</a> ·
  <a href="#receipts-and-team-sync">Receipts</a> ·
  <a href="#verification">Tests</a>
</p>

A cheaper model can make a conversation more expensive if it has to read a long prompt again. **token-router** compares that cost with reading a warm prefix on the original model. It runs on loopback, accepts OpenAI Chat Completions and Anthropic Messages requests, and records cost estimates in SQLite.

> [!IMPORTANT]
> **Dry run is the default.** It forwards the original request body to the provider. Requests can incur charges. The catalogue is bundled with the code. Check model availability, rates and cache behaviour against your provider before enabling enforcement.

## Product tour

[![Watch the narrated token-router walkthrough with the simulator, local proxy and cost receipts](web/poster.jpg)](https://raw.githubusercontent.com/SativusCrocus/token-router/main/web/walkthrough.mp4)

**[Watch or download the 1 min 39 sec tour](https://raw.githubusercontent.com/SativusCrocus/token-router/main/web/walkthrough.mp4)** · [English captions](web/captions.vtt) · [Transcript](docs/tour.md)

Follow two requests, drag the cached prefix across the break-even point and inspect a dry-run receipt. The terminal example uses a local mock provider. The browser receipt uses illustrative data.

## Quickstart

With stable Rust, Cargo and a C compiler for bundled SQLite, run the following in a terminal.

```sh
git clone https://github.com/SativusCrocus/token-router.git
cd token-router
cargo build --locked
./target/debug/token-router start --dry-run
```

In another terminal, check the listener and choose the base URL for your client. Keep credentials in the client’s normal secret store.

```sh
curl -fsS http://127.0.0.1:8080/health
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
```

Run an existing client that honours the relevant variable and uses `POST /v1/chat/completions` or `POST /v1/messages`. From the repository root, inspect the ledger.

```sh
./target/debug/token-router status
./target/debug/token-router share --out savings.svg
```

To apply routing decisions, stop the first process and restart it with `start --enforce`. This can change the model, effort and cache settings. Return to `--dry-run` to stop rewriting requests, or unset both base URLs and restart your client to bypass the proxy.

## Routing decisions

![Animated request flow showing a short prompt switching models and a long warm prefix staying on the original model](web/workflow.svg)

**Follow the orange path** for a short request that qualifies for a model switch. **Follow the mint path** for a long warm prefix that stays on the original model. Each pass shows an enforcement decision and the metadata queued for SQLite.


For a simple turn with a **50,000-token warm prefix**, **125 output tokens** and no fresh input, the bundled Opus → Sonnet example gives the following estimates.

| Path | Prefix cost | Output cost | Total per turn |
| --- | ---: | ---: | ---: |
| Keep Opus warm | $0.075000 | $0.009375 | **$0.084375** |
| Switch to Sonnet | $0.150000 | $0.001875 | $0.151875 |

Here the break-even point is 5,000 prefix tokens. Above it, the router protects the warm prefix. A different output budget or fresh input changes the threshold. This comparison holds output length constant and excludes potential savings from lowering effort.

```mermaid
flowchart TD
  A[SDK request] --> B[Classify and inspect prefix]
  B --> C{Eligible candidate?}
  C -->|No| D[Keep requested model]
  C -->|Yes| E{Context guard or costly cache break?}
  E -->|Yes| F[Keep model and lower effort if supported]
  E -->|No| G[Plan model switch]
  D --> H{Enforce?}
  F --> H
  G --> H
  H -->|No| I[Send original body]
  H -->|Yes| J[Apply plan]
  I --> K[Provider response]
  J --> K
  K --> L[Return response to client]
  K --> M[Queue SQLite metadata]
```

| Component | Responsibility |
| --- | --- |
| [Proxy](src/proxy.rs) | HTTP handlers, routing decisions, streaming and tool-call recovery |
| [Classifier](src/classifier.rs) | Complexity signals and model-specific context limits |
| [Cache tracker](src/cache_pin.rs) | Prefix fingerprints, warm observations and escalation state |
| [Pricing](src/pricing.rs) | Model catalogue, break-even calculation and integer micro-dollar accounting |
| [Ledger](src/ledger.rs) | Background SQLite writes, summaries and hourly rollups |

## Interactive simulator

```sh
python3 -m http.server 8081 --bind 127.0.0.1 --directory web
```

Open [localhost:8081](http://127.0.0.1:8081). Try a warm prefix, change the monthly workload or move past the 98,000-token Haiku guard. The page runs independently of the proxy and does not read live traffic.

The receipt viewer accepts a **summary JSON** up to 1 MiB. The CLI exports SVG directly. To test browser import, save this example as `ledger.json`.

```json
{
  "total_requests": 100,
  "baseline_micro_usd": 15187500,
  "actual_micro_usd": 8437500
}
```

One dollar equals 1,000,000 micro-dollars. Browser exports are unsigned summaries. Imported files stay in the browser.

## Receipts and team sync

- **Local** — The default ledger is `~/.token-router/ledger.db`. Override it with `TOKEN_ROUTER_DB`. Git branch and repository metadata can identify projects. Review exports before sharing.
- **Pull requests** — The [composite action](action.yml) requires a trusted `token-router` binary on PATH, an existing ledger on the runner and permission to write PR comments. Pin the action to a reviewed commit. Keep write tokens away from untrusted PR code.
- **Team** — The optional [Worker](worker/src/index.ts) uses [D1](worker/schema.sql). Configure a separate deployment per trusted team. Set the D1 binding and a private `TEAM_API_KEY` before use. Set `TOKEN_ROUTER_SYNC_URL` and `TOKEN_ROUTER_TEAM_KEY` on the client, then run `token-router sync`. This sends hourly aggregates including repository and branch names.
- **Billing** — The seat calculator is illustrative. The [Worker configuration](worker/wrangler.toml) contains placeholders. Replace them and validate Stripe in test mode before accepting payments.

Keep the proxy on a trusted machine. It handles credentials in transit. Review upstream overrides and local services before using `--cross-provider`. Streaming costs can be estimates. Reconcile results with provider invoices.

## Verification

```sh
cargo test --locked
node --check web/app.js
```

The [integration suite](tests/adversarial_gate.rs) covers cache protection, context limits, stream recovery, dry runs, cache markers, cost conservation and PR comment updates.
