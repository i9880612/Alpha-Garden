# Alpha Garden

**Grow WorldQuant BRAIN formulas into research you can inspect, improve, and build on.**

**English** · [简体中文](README.zh-CN.md) · [English Guide](docs/guide.en.md)

[![CI](https://github.com/i9880612/Alpha-Garden/actions/workflows/ci.yml/badge.svg)](https://github.com/i9880612/Alpha-Garden/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![MCP Ready](https://img.shields.io/badge/MCP-zero--dependency-green.svg)](#ai-agent--mcp-integration)
[![License: MITNC-1.1](https://img.shields.io/badge/license-MITNC--1.1-lightgrey.svg)](LICENSE)

Alpha Garden is an **unattended local research workspace** for **WorldQuant BRAIN**: a deterministic Python research engine explores, mutates, backtests, and pre-screens formulas with strict **local self-correlation (SC) control** and **anti-overfitting combo checks**, paired with a bilingual web console and a **zero-dependency MCP Server** for AI agents.

**Python (Zero 3rd-Party Deps) · React · TypeScript · Ant Design · ECharts · SQLite WAL · Docker**

[Why Not Just a Script?](#why-alpha-garden-instead-of-a-200-line-script) · [Observed Results](#observed-research-results) · [Quick Start](#quick-start) · [AI Agent & MCP](#ai-agent--mcp-integration) · [How Research Works](#how-research-works) · [Docs](#documentation)

![Alpha Garden dashboard in English: research totals, 15-day backtest activity, grades and batch progress](assets/screenshots/dashboard.en-US.jpg)

> Time-series and yearly/check screenshots use authorized saved platform backtest data with formula identifiers omitted; expressions, lineage, and logs on other screens are synthetic examples.

---

## Why Alpha Garden Instead of a 200-Line Script?

Simple scripts make it easy to burn daily simulation quota on duplicate expressions or `SELF_CORRELATION` failures. Alpha Garden treats BRAIN research as an end-to-end engineering pipeline:

| Capability | Typical Random / LLM Script | Alpha Garden |
| --- | --- | --- |
| **Self-Correlation (SC) Control** | Discovers SC conflicts *after* wasting submission checks | **Local 4-year daily PnL SC guard** (`>= 0.7`, `+10%` Sharpe rule) across seed admission, combo selection, queue, and submission |
| **Search Strategy** | Blind random trees or stateless LLM prompts | **27 financial logic templates** + custom claims + **weakness-guided mutations** + **anti-overfitting combos** (`<= 4` terms, half-period & yearly stability, variance-shrunk weights) |
| **Cold Start & Lineage** | Re-tests similar variants in circles | Deduplicates `(account, formula, settings)` & near-duplicate PnLs (`>= 0.9999`), caps attempts (`20/parent`, `80/root`), **retires entire lineage upon submission** |
| **429 / Outage Recovery** | Crashes or loses pending tasks mid-batch | **SQLite WAL atomic checkpoints**, `Retry-After` cooldowns, bounded request retries, safe Pause & Resume |
| **AI Agent Integration** | Ad-hoc prompt wrappers with raw credentials | **Built-in stdio MCP Server (`alpha-garden mcp`) + portable `SKILL.md`** — agents inspect failures, add economic hypotheses, and pre-validate locally without touching credentials or auto-submitting |
| **Observability** | Scrolling terminal logs | **Bilingual Web Console** for runs, lineage trees, PnL curves, failure breakdown, and ranked submissions |

---

## Observed Research Results

Summary metrics aggregated from a single account's local research database (`USA / TOP3000 / delay=1`, **10 active research days**, **31 automated runs**, **53 settled cycles**; all expressions, Alpha IDs, and account details omitted):

### 1. Backtest Quality by Candidate Origin (`3,839` completed / `3,920` total tasks — **97.9% completion rate**)

| Origin | Completed | All Non-SC Checks Pass | `GOOD+` | `EXCELLENT+` | `SPECTACULAR` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shallow random probes | 136 | 0 (`0.0%`) | 0 | 0 | 0 |
| Financial logic templates | 1,256 | 85 (`6.8%`) | 25 (`2.0%`) | 3 (`0.24%`) | 0 |
| Seed mutation & combo optimization | 2,447 | **892 (`36.5%`)** | **435 (`17.8%`)** | **154 (`6.3%`)** | **20 (`0.82%`)** |
| **Total** | **3,839** | **977 (`25.4%`)** | **460 (`12.0%`)** | **157 (`4.1%`)** | **20 (`0.52%`)** |

### 2. Local SC Screening & Submission Outcomes

- **Seed discovery & reserves**: **64** independent signal seeds discovered; **329** qualified archive candidates and **17** `SPECTACULAR` queue entries accumulated.
- **Local SC interception**: out of **1,007** completed backtests with local PnL evidence (**825** passed, **177** failed, **5** submitted references; **1,393** kept `pending` due to absent/insufficient curves without false passes), local SC screening **blocked 177 correlated conflicts** before submission and accurately identified **8** high-correlation candidates qualifying for the platform's `+10% Sharpe` exemption.
- **Formal submission execution**: **7 / 7** formal submissions initiated through Alpha Garden succeeded (**0** failed / **0** unresolved); account submitted portfolio contains **2 `SPECTACULAR` + 6 `EXCELLENT`** alphas.

> *Disclaimer: These figures reflect historical anonymized aggregates from the author's own study under a specific region and account tier; actual pass rates depend on dataset permissions, market regime, configuration, and platform rules.*

---

## Quick Start

### Option 1: Docker Prebuilt Image (Recommended)

Pull the multi-architecture image (`linux/amd64`, `linux/arm64`) from GHCR and start immediately — no local Python, Node.js, or frontend build required:

```sh
docker compose up -d --wait
```

Or build locally from source (Windows users can also double-click [start-docker.cmd](start-docker.cmd)):

```sh
docker compose up -d --build --wait
```

1. Open <http://127.0.0.1:8787> and sign in to the local console with `admin` / `123123`.
2. Enter your WorldQuant BRAIN email and password on the connection screen to initialize SQLite and sync fields, operators, submitted alphas, and PnL baselines. Neither startup nor sync triggers backtests or submissions.
3. **Cold start ready out of the box**: even without a pre-existing `data/field-profiles.json`, Alpha Garden automatically profiles your synced catalog fields by deterministic rules, immediately enabling the **27 financial logic templates**, **custom logic library**, and **field-replacement mutations**.
4. **Running on a Linux VPS**: [compose.yaml](compose.yaml) binds strictly to `127.0.0.1:8787` so stored state is never exposed publicly. Access your remote console securely via SSH port forwarding:
   ```sh
   ssh -L 8787:127.0.0.1:8787 user@your-vps-ip
   ```

Stop safely with `docker compose down` (**do not add `-v`**, which removes the `alpha-garden_state` volume). See [docs/guide.en.md](docs/guide.en.md) for custom ports and updates.

### Option 2: Manual Installation

Requires **Python 3.11+**, **Node.js 24 + pnpm 11**, and a **WorldQuant BRAIN account**:

```powershell
python -m pip install --no-deps -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }   # fill WQB_ACCOUNT_SCOPE & credentials
alpha-garden init                                           # initialize DB + sync fields & operators
alpha-garden sync-submitted                                 # baseline of submitted alphas & PnL for SC checks
pnpm --dir webui install --frozen-lockfile
pnpm --dir webui build
alpha-garden web                                            # open http://127.0.0.1:8787
```

### Multi-Region & Account Tiers

Alpha Garden ships defaults for `EQUITY / USA / TOP3000 / delay=1` in [config/backtest.default.json](config/backtest.default.json) and concurrency `maxInFlightBacktests: 3` in [config/run.default.json](config/run.default.json). You can switch `catalogContext` to `ASI`, `EUR`, `GLB`, `CHN`, etc. (re-run `alpha-garden init` after changing context) and raise `maxInFlightBacktests` to match Consultant simulation quotas.

---

## AI Agent & MCP Integration

For Codex, see [local setup](docs/operations.zh-CN.md#codex-本地接入). The JSON example below assumes a client using `mcpServers` with the repository root as its working directory. Draft claims can be previewed without saving. MCP saves new entries disabled and revalidates them on explicit activation.

Alpha Garden includes a **zero-dependency stdio MCP server** (`alpha-garden mcp`) and a portable **Agent Skill** at [skills/alpha-garden/SKILL.md](skills/alpha-garden/SKILL.md) for **OpenAI Codex, Cursor, Windsurf, Gemini CLI, Antigravity**, and any standard MCP client.

```json
{
  "mcpServers": {
    "alpha-garden": {
      "command": "python",
      "args": [
        "-m", "alpha_garden.cli", "mcp",
        "--database", "data/alpha_garden.sqlite3",
        "--settings", "config/backtest.default.json",
        "--env", ".env"
      ]
    }
  }
}
```

- **11 local tools**: `research_overview`, `search_catalog`, `list_formulas`, `get_formula_detail`, `list_seeds`, `diagnose_quality`, `validate_formula` (syntax + types + risk guards + duplicate detection), `check_local_sc` (`0.7` / `+10%` Sharpe local SC check), `list_financial_logics`, `preview_financial_logic`, and `save_financial_logic`.
- **Safe by design**: pass `--read-only` to disable writes; **no MCP tool can start remote backtests or submit alphas**. Agents diagnose bottlenecks, author structured economic claims, and pre-validate expressions locally while you keep full control over execution and submission.

---

## Workspace & Screenshots

| Workspace | What You Can Do |
| --- | --- |
| **Dashboard** | 15-day backtest trend, submitted grade distribution, remaining optimization budget, cycle progress. |
| **Runs** | Start normal runs or focused optimization (`-opt`), inspect colored live logs, Pause & Resume safely. |
| **Seed pool & optimization** | Track signal roots, research branches, lineage trees, and remaining mutation attempts. |
| **Formulas & Backtest analysis** | Inspect metrics, yearly stats, failed checks, PnL curves, and separate platform vs. local SC panels. |
| **Financial logic library** | Browse 27 built-in templates, define structured economic claims, and preview generated formulas. |
| **Qualified archive & submissions** | Submit one by one, by grade, or "All grades, best first" with live platform pre-check. |
| **Data catalog & operators** | Search locally synced fields, datasets, and operator signatures. |

<details>
<summary>More screenshots</summary>

![Run logs with colored results, aligned metrics and progress](assets/screenshots/run-logs.en-US.jpg)
![Formula detail drawer with expression, lineage, remaining attempts and metrics](assets/screenshots/formula-details.en-US.jpg)
![Formula time series with the original saved historical PnL](assets/screenshots/formula-timeseries.en-US.jpg)
![Five years of performance and the corresponding platform check results](assets/screenshots/formula-yearly-checks.en-US.jpg)
![Research settings, an operator replacement and direct descendant formulas](assets/screenshots/formula-research-lineage.en-US.jpg)
![Quality diagnosis with Sharpe/Fitness scatter and turnover distribution](assets/screenshots/analysis.en-US.jpg)
![Failed-check breakdown and separate platform and local correlation panels](assets/screenshots/analysis-checks.en-US.jpg)
![Editable backtest settings for data scope and signal processing](assets/screenshots/settings.en-US.jpg)

</details>

---

## How Research Works

```text
Explore (27 logic templates + random probes) → Independent signals become seeds → Weakness mutations / Combos
→ Focused optimization (-opt) → Local SC & peak screening → Platform re-check → Best-grade-first submission
```

- **Seeds & Budgets**: independent signals (`Sharpe >= 1`, `Fitness >= 0.7`, `1% < turnover < 70%`) enter the seed pool. Up to **20** mutations per parent and **80** quality-research backtests per root lineage.
- **Anti-Overfitting Combos**: combines strong parents with low-correlation companions (`<= 4` terms), requiring half-period directional consistency, multi-year robustness, and `50%` variance-shrunk weights.
- **Peak & Lineage Retirement**: ranked by `grade -> yearly stability -> Fitness -> Sharpe` (plus lower SC tie-breaking within top 98% cohorts). Submitting any formula retires its entire lineage.

---

## Common Commands

| Action | Command |
| --- | --- |
| One cycle / five cycles / continuous | `alpha-garden run` / `run 5` / `run -1` |
| Focused optimization on qualified parents | `alpha-garden run -opt` |
| Resume a paused or interrupted run | `alpha-garden resume <run_id>` |
| Submit 2 from Spectacular / Good archive | `alpha-garden submit 2` / `submit good 2` |
| Sync submitted alphas & PnL / operators only | `alpha-garden sync-submitted` / `sync-operators` |
| Inspect DB size & prune old failed PnL | `alpha-garden storage inspect` / `storage prune --dry-run` |
| Start Web Console / MCP stdio server | `alpha-garden web` / `alpha-garden mcp [--read-only]` |

---

## Documentation

- **[English Guide](docs/guide.en.md)**: full walkthrough for deployment (GHCR, VPS SSH tunnel), multi-region config, cold-start profiling, MCP setup, and operations.
- **[Agent Skill](skills/alpha-garden/SKILL.md)**: drop-in skill file for MCP-enabled coding and research agents.
- **[Research Rules (Chinese)](docs/research-rules.zh-CN.md)**: detailed exploration, combo anti-overfitting, SC governance, and submission thresholds.
- **[Operations Guide (Chinese)](docs/operations.zh-CN.md)**: initialization, recovery, rate-limit handling, storage pruning, and MCP usage.
- **[Architecture (Chinese)](docs/architecture.zh-CN.md)**: module ownership and SQLite data boundaries.
- **[Frontend Console (Chinese)](webui/README.md)**: Vite + React + AntD + ECharts dev workflow (`alpha-garden web --read-only` + `pnpm --dir webui dev`).

## License

Alpha Garden is source-available (not OSI Open Source) under the [MIT + No Capture License (MITNC-1.1)](LICENSE). Section 2 excludes entities defined as Excluded Parties based on asymmetric research restriction or VIP gating conduct. Other users may use, modify, and distribute the software, including commercially, subject to the license terms.
