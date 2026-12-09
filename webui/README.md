# Alpha Garden web console

A local React console connected to the existing Python research engine. Dashboard charts, run history, formula lists, grades, checks, budgets and submission history come from the configured SQLite database. No sample data is used as a fallback.

## Start

Complete the project setup first: install the Python package, configure `.env`, and initialize the research database using the instructions in [the root README](../README.md). The web service never initializes or migrates a database during a read.

From the repository root (Node.js 24 and pnpm 11):

```powershell
pnpm --dir webui install --frozen-lockfile
pnpm --dir webui build
alpha-garden web
```

Open [the local console](http://127.0.0.1:8787/). The Python service serves both the built frontend and its API. Starting it does not trigger platform authentication, backtests or submissions.

Unauthenticated visits open the login page. The local console account is `admin` with password `123123`; both are prefilled in the inputs and are separate from WorldQuant credentials. After login, the browser returns to the requested console page. The account menu provides Sign out. Login lasts up to 12 hours and is cleared by logout or a backend restart. It does not start, pause or resume research.

For observation only:

```powershell
alpha-garden web --read-only
```

This disables write endpoints as well as the UI controls. `--port`, `--database`, `--settings`, `--run-config`, `--env` and `--assets` select the local paths and port; defaults match the CLI and `webui/dist`.

## Research workspace

The sidebar groups twelve pages into Overview (`/`), Research (`/runs`, `/seeds`, `/optimization`, `/formulas`, `/data`, `/operators`), Results (`/analysis`, `/archive`, `/submissions`, `/submitted`), and System (`/settings`).

- **Formulas (`/formulas`):** requests `execution=started`, so only tasks with a recorded backtest submission start are included (including pending, uncertain and failed requests). Unsent candidates and cancellations before submission are excluded before search, grade filtering and pagination. Run details keep separate finished, in-progress and not-started lists.
- **Seed pool & Optimization formulas (`/seeds`, `/optimization`):** admitted roots come from persisted engine membership, and active normal-research branches come from `load_signal_frontiers` with their remaining 20-attempt budgets. Optimization formulas list checked, unsubmitted qualified parents and support server-side filtering by Alpha ID, grade and source (`exploration`, `sc`, `mutation`, `reversal`). Merely viewing these pages never admits seeds or triggers research.
- **Data catalog & Operators (`/data`, `/operators`):** search, category filters, dataset filters (fields), pagination and details use the locally synchronized catalog for the active account. Viewing never triggers platform synchronization.
- **Formula details:** clicking a formula row opens a drawer showing the highlighted expression, settings, recorded metrics, latest saved check observation (explicitly labeled as a backtest snapshot when no full check exists), annual results, saved PnL and paginated descendants (`GET /api/formula/children`, 10 per page). Parent and descendant rows open nested detail layers while preserving list filters and pagination underneath. Submitted Alphas without a local task show only their platform summary.
- **Platform curves:** opening formula details displays the locally saved PnL curve directly when present; when PnL is not persisted locally (for instance, unqualified non-research failures), opening details fetches live PnL without writing to SQLite. Sharpe and Turnover tabs are always fetched on demand via protected `POST /api/formula/series/{pnl,sharpe,turnover}` endpoints using the authenticated Python client. Responses are serialized and briefly cached (30s or `Retry-After`, with bounded retries for pending series) and are disabled in `--read-only` mode.
- **Backtest analysis (`/analysis`):** provides quality diagnostics (Sharpe/Fitness scatter, turnover distribution, failed-check breakdown, platform self-correlation and independent local 4-year daily-return correlation) scoped by time, mode, run, source and exact backtest configuration. Statistics come strictly from saved local facts.

## Operations

- **Run settings (`/settings`):** edit Backtest settings (including category-dependent neutralization and truncation) or Research & runs in separate tabs and save each section atomically via `POST /api/settings` with revision checking. Validation reuses the engine's policy and run-limit checks (`allocation` totaling 100%, `backtestCount <= generationCount`, `directionValidationPercent <= mutationPercent`, etc.). Saving is blocked in `--read-only` mode or while an operation holds the database lock; existing runs retain their frozen settings.
- **Runs (`/runs`):** start normal research or focused optimization for a positive cycle count, or resume an existing run. Runs started from the web keep automatic submission disabled. Cooperative pause (`POST /api/jobs/stop`) stops at a safe execution boundary after the current request finishes and records `stop_reason=user_paused` without discarding completed work. Closing the browser does not stop an active run.
- **Code version check:** because web operations run inside threads of the web server process, `POST /api/jobs` recomputes the `src/**/*.py` fingerprint and rejects starting or resuming with HTTP `409` (`console_code_changed`) if backend source files changed since startup. Restart `alpha-garden web` to load updated backend code.
- **Submissions (`/submissions`):** defaults to **"All grades, best first"** (`grade: "RANKED"`, `minimum_grade: "GOOD"`), combining the Spectacular queue, the qualified archive and Excellent+ optimization formulas, ordered by **grade → Fitness → Sharpe** (with blocked-candidate count used only as a tiebreaker) and offering only each lineage's peak formula. Specific-grade selection uses the Spectacular queue (`SPECTACULAR`) or qualified archive (`GOOD` / `EXCELLENT` / etc.). Manual exact selection from Optimization formulas or Qualified archive (`{"kind":"submit","task_id":"..."}`) is also supported. Candidates are re-evaluated locally via `select_submission_opportunities` and always re-checked on the platform before formal submission. Unfinished or uncertain submissions are resumed/reconciled first.
- **Logs:** the service retains the last 20 web operations in memory with up to 500 log lines each plus the latest transient progress message. Restarting the service clears in-memory logs; research results remain in SQLite.

## Data boundaries and live updates

- **Local boundary:** the server binds only to `127.0.0.1`, validates `Host`, `Origin` and `Sec-Fetch-Site`, and uses a server-owned `HttpOnly; SameSite=Strict` session cookie (`12h` TTL) plus `X-Console-Token` CSRF protection and `Idempotency-Key` for jobs. No credentials or session tokens are stored in `localStorage`.
- **Read-only queries & SSE:** read endpoints open SQLite read-only transactions and never mutate business state or call WorldQuant BRAIN. Each browser tab holds one `/api/events` SSE connection emitting lightweight `versions` notifications (`database`, `jobs`, `session`) checked once per second against SQLite `PRAGMA data_version` and configuration timestamps.
- **Caching & consistency:**
  - `learning/pnl.py` maintains bounded in-process caches for standardized curves and pairwise correlations keyed by curve `content_hash`.
  - A single HTTP read shares submission opportunity planning across its internal lookups (`shared_submission_plans`).
  - Heavy read endpoints (`/api/analysis/*`, `/api/dashboard/activity`, `/api/dashboard/research`, and filtered `/api/formulas` views) cache responses in `ConsoleEvents` keyed strictly by the current SQLite revision and background-warm recently viewed scopes after `2s` of database quiet time.
  - Formal submission claims always re-check live database facts inside the claiming transaction and call the platform check API; display caches never authorize submission.

## Frontend development

Run the backend in read-only mode and the Vite dev server in separate terminals from the repository root:

```powershell
alpha-garden web --read-only
```

```powershell
pnpm --dir webui dev
```

Vite dev (`http://127.0.0.1:5173/`) and preview (`http://127.0.0.1:4173/`) proxy `/api` to `127.0.0.1:8787`.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/auth` | Local console login status; no research data |
| POST | `/api/login` | Validate the local account and issue its session cookie |
| POST | `/api/logout` | Revoke the current local console session |
| GET | `/api/session` | Local readiness, read-only mode and write token |
| GET | `/api/events` | SSE topic revisions and heartbeat comments |
| GET | `/api/dashboard/activity` | Daily activity, totals and seven-day trends |
| GET | `/api/dashboard/submitted-grades` | Platform grades of locally recorded submitted Alphas |
| GET | `/api/dashboard/research` | Eligible optimization parents, attempts and manual candidates |
| GET | `/api/dashboard/progress` | Latest batch and its progress by formula source |
| GET | `/api/dashboard/recent` | Four latest completed results with expressions |
| GET | `/api/analysis/quality` | Account-scoped quality diagnostics and drilldown records |
| GET | `/api/analysis/correlation` | Independent saved-PnL reference comparison for the same diagnostic scope |
| GET | `/api/runs` | Paginated run history |
| GET | `/api/catalog/fields`, `/api/catalog/operators` | Paginated local catalog, search, filters and details |
| GET | `/api/seeds` | Admitted roots or active normal-research branches; search and pagination |
| GET | `/api/formula` | Scoped formula detail by `task_id`, with `child_page` |
| GET | `/api/formula/children` | Paginated direct descendants of `task_id` |
| POST | `/api/formula/series/pnl` | Read only the PnL recordset for `task_id`; no database writes |
| POST | `/api/formula/series/sharpe` | Read only the Sharpe recordset for `task_id`; no database writes |
| POST | `/api/formula/series/turnover` | Read only the Turnover recordset for `task_id`; no database writes |
| GET | `/api/formulas` | Search, grade, category, source, run and execution filters |
| GET | `/api/submissions` | Paginated submission attempts |
| GET | `/api/settings` | Validated current configuration |
| POST | `/api/settings` | Save one defaults section (`backtest` or `run`) with its current revision |
| GET | `/api/jobs` | Web-owned operations and bounded logs |
| POST | `/api/jobs` | Start normal/optimization run, resume, or submit |
| POST | `/api/jobs/stop` | Request cooperative pause |

Write requests use JSON and `X-Console-Token`. Starting a job also requires an `Idempotency-Key`.

## Verification

```powershell
pnpm --dir webui lint
pnpm --dir webui test
pnpm --dir webui build
python -m unittest tests.alpha_garden.test_web tests.alpha_garden.test_web_events tests.alpha_garden.test_cli tests.execution.test_console tests.execution.test_console_jobs tests.persistence.test_console_research
```

Tests use synthetic databases and simulated platform clients. Dependencies, build output (`webui/dist`), local databases and logs stay excluded from Git.
