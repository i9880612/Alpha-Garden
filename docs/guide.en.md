# Alpha Garden English Guide

[Back to README](../README.md) · [Operations (Chinese)](operations.zh-CN.md) · [Research Rules (Chinese)](research-rules.zh-CN.md) · [Architecture (Chinese)](architecture.zh-CN.md)

Alpha Garden is a local, unattended formula research engine and bilingual console for **WorldQuant BRAIN**, with a zero-dependency **MCP server** and **Agent Skill** for AI-assisted research.

---

## 1. Architecture & Data Ownership

```text
alpha-garden CLI / Web Console / MCP Server (stdio)
    ↓
execution       (run plans, transaction boundaries, pause/resume, recovery)
    ↓
generation / selection / evaluation / learning / submission
    ↓
persistence (SQLite WAL) / worldquant (auth, rate limits, 429 backoff)
```

- **Single source of truth**: all catalog snapshots, tasks, metrics, yearly stats, selective daily PnL series, lineages, and formal submission records live in SQLite (`data/alpha_garden.sqlite3`, WAL mode).
- **Idempotent task identity**: tasks are deduplicated by `(account_scope, normalized_formula, settings_json)`. Resuming a paused or interrupted run reads frozen tasks directly instead of regenerating.
- **No blind auto-submission**: web-started runs never submit automatically; CLI runs only submit automatically when `--auto-submit` is explicitly passed. Formal submissions always re-verify live platform checks immediately before sending.

---

## 2. Deployment Options

### Option A: Docker Prebuilt Image (Recommended)

Pull the multi-arch image (`linux/amd64`, `linux/arm64`) published to GitHub Container Registry without compiling Python or React locally:

```sh
docker compose up -d --wait
```

To build locally from source instead (or via `start-docker.cmd` on Windows):

```sh
docker compose up -d --build --wait
```

1. Open <http://127.0.0.1:8787> and sign in to the local console with `admin` / `123123`.
2. On the setup screen, enter your WorldQuant BRAIN email and password and start the sync. Neither container startup nor catalog sync triggers backtests or submissions.
3. Stop safely without deleting state: `docker compose down` (**never add `-v`** unless you intend to wipe the `alpha-garden_state` volume).

### Option B: Linux VPS / Headless Server (SSH Tunnel)

Because [compose.yaml](../compose.yaml) binds strictly to `127.0.0.1:8787` (so plain-text credentials stored after sync are never exposed to the public internet), access a remote Linux VPS console via SSH port forwarding:

```sh
# Run on your local machine
ssh -L 8787:127.0.0.1:8787 user@your-vps-ip
```

Then open <http://127.0.0.1:8787> in your local browser while Alpha Garden runs 24/7 inside Docker or tmux on the VPS. Override the port with `ALPHA_GARDEN_PORT=18787` if needed.

### Option C: Manual Python + Node Installation

Requires **Python 3.11+**, **Node.js 24 + pnpm 11**, and a **WorldQuant BRAIN account**:

```sh
python -m pip install --no-deps -e .
cp .env.example .env   # set WQB_ACCOUNT_SCOPE and credentials
alpha-garden init
alpha-garden sync-submitted
pnpm --dir webui install --frozen-lockfile
pnpm --dir webui build
alpha-garden web
```

---

## 3. Multi-Region & Account Tier Configuration

Edit [config/backtest.default.json](../config/backtest.default.json) and [config/run.default.json](../config/run.default.json) before starting new runs (or adjust them in **Settings** in the web console):

- **Switch Region / Universe / Delay**: update `catalogContext` in `config/backtest.default.json`:
  - Examples: `USA / TOP3000 / delay=1`, `ASI / MINVOL1M / delay=1`, `EUR / TOP2500 / delay=1`, `GLB / TOP3000 / delay=1`, `CHN / TOP2000U / delay=1` (subject to your account permissions).
  - Run `alpha-garden init` whenever you change `catalogContext` so the local catalog syncs fields and datasets for that context.
  - Review `neutralization.byFieldCategory` to match the categories available in your selected region.
- **Tune Concurrency & Failure Guards**: edit `config/run.default.json`:
  - `maxInFlightBacktests`: set to `3` for standard accounts or higher (e.g., `6`–`8`) for Consultant accounts with higher concurrent simulation quotas.
  - `backtestCount`: simulations per cycle (default `100`). Use `alpha-garden run -1` for continuous cycles until stopped or paused.
  - `maxConsecutiveFailures` / `maxRequestFailures` / `maxPendingSeconds`: bounded failure and outage tolerances.

---

## 4. How the Research Engine Works

```text
Explore (27 Financial Logic Templates + Shallow Random Probes)
  -> Independent promising signals enter Seed Pool (Sharpe >= 1, Fitness >= 0.7, 1% < TO < 70%)
  -> Weakness-guided mutations + Anti-overfitting Combo Enhancement (<= 4 terms)
  -> Focused Optimization (`alpha-garden run -opt`) on qualified branches
  -> Local SC screening & peak ranking -> Platform re-check & formal submission
```

- **Cold-start Auto-Profiling**: if `data/field-profiles.json` is not present on a fresh clone or Docker volume, Alpha Garden automatically profiles your synced `field_catalog` using deterministic rules (`profile_field_by_rules`), immediately enabling the built-in financial logic templates, custom logic claims, and field-replacement mutations.
- **Anti-overfitting Combo Enhancement**: combines qualified parents with low-correlation companions (`<= 0.5` daily PnL correlation, `<= 4` total signal terms), enforces half-period and multi-year stability checks, and shrinks weights 50% toward `1:1` equal volatility.
- **Local Self-Correlation (SC) Control**: compares recent 4-year daily PnL increments (`>= 252` overlapping trading days) against your synced submitted alphas (`corr >= 0.7` fails unless candidate Sharpe is at least `10%` higher). Missing curves remain `pending` rather than falsely passing.
- **Lineage Retirement & Peak Protection**: once any formula in a lineage is formally submitted, that lineage retires from further mutations/combos so your simulation quota shifts to fresh ideas.

---

## 5. AI Agent & MCP Server Integration

Alpha Garden ships a **zero-dependency stdio MCP server** (`alpha-garden mcp`) and a portable **Agent Skill** at [skills/alpha-garden/SKILL.md](../skills/alpha-garden/SKILL.md) compatible with OpenAI Codex, Cursor, Windsurf, Gemini CLI, Antigravity, and other MCP clients.

### MCP Client Configuration

```json
{
  "mcpServers": {
    "alpha-garden": {
      "command": "python",
      "args": [
        "-m",
        "alpha_garden.cli",
        "mcp",
        "--database",
        "data/alpha_garden.sqlite3",
        "--settings",
        "config/backtest.default.json",
        "--env",
        ".env"
      ]
    }
  }
}
```

Add `--read-only` to disable `save_financial_logic` when inspecting a read-only database backup (if `.env` is absent, `mcp` falls back to the `account_scope` recorded in the synced database catalog).

### Exposed Tools (11 Local Tools — Zero Remote Backtest or Submit Tools)

| Tool | Access | Purpose |
| --- | --- | --- |
| `research_overview` | Read-only | 15-day activity, submitted grade counts, optimization budget, recent runs |
| `search_catalog` | Read-only | Search synced `fields` or `operators` by category, dataset, or keyword |
| `list_formulas` | Read-only | Filter `all`, `optimization`, `archive`, `candidates`, or `submitted` formulas |
| `get_formula_detail` | Read-only | Inspect expression, settings, checks, yearly stats, and direct children |
| `list_seeds` | Read-only | Inspect seed roots or active optimization frontier branches |
| `diagnose_quality` | Read-only | Summarize failed checks (`LOW_SHARPE`, `LOW_FITNESS`, etc.) and local SC counts |
| `validate_formula` | Read-only | Check FASTEXPR syntax, catalog types, selection risk rules, settings, and local duplicates |
| `check_local_sc` | Read-only | Screen a completed `task_id` against synced submitted PnL (`0.7` / `+10%` Sharpe rule) |
| `list_financial_logics` | Read-only | List built-in/custom logic templates and recognized economic concepts |
| `preview_financial_logic` | Read-only | Preview an existing ID or an unsaved claim. Omit `condition` or pass `null` if unused. |
| `save_financial_logic` | Local write | Save a disabled draft or explicitly toggle an ID. Enabling requires a fresh successful preview. Unavailable under `--read-only`. |

SC remains pending if the account baseline is incomplete. A confirmed empty baseline with usable candidate PnL returns `no_references`. Use `retired` to distinguish retirement from exhausted attempts. Formula history reports attempts, platform acceptances and completions separately. A planned task alone does not count as tested.

---

## 6. Operations & Maintenance

| Task | Command |
| --- | --- |
| Initialize DB & sync catalog | `alpha-garden init` |
| Sync submitted alphas & PnL baseline | `alpha-garden sync-submitted` |
| Refresh operators only | `alpha-garden sync-operators` |
| Run 5 normal cycles / continuous | `alpha-garden run 5` / `alpha-garden run -1` |
| Focused optimization on qualified parents | `alpha-garden run -opt` |
| Resume an interrupted run | `alpha-garden resume <run_id>` |
| Submit 2 from Spectacular / Good grade | `alpha-garden submit 2` / `alpha-garden submit good 2` |
| Inspect DB & prune old failed PnL | `alpha-garden storage inspect` / `storage prune --apply --retention-days 30 --vacuum` |
| Start local web console / MCP server | `alpha-garden web` / `alpha-garden mcp [--read-only]` |

- **Rate Limits (429)**: backtest polling, formal checks, and submissions automatically honor `Retry-After` headers and enforce safe cooldowns (`>= 60s` on formal submission throttles).
- **Storage Growth**: `storage prune` removes only expired, non-SC-failed PnL payloads with zero seed/companion/submission dependencies while retaining all task records, metrics, and checks. Details view still fetches uncached PnL live on demand.
