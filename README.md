# Alpha Garden

**Grow formulas into research you can inspect, improve, and build on.**

**English** · [简体中文](README.zh-CN.md)

Alpha Garden is a local research workspace for **WorldQuant BRAIN**. A Python engine explores, mutates, backtests and checks formulas in bulk; a bilingual web console lets you watch and steer it. You set the budget and limits, and the system keeps producing formulas unattended, with a strong focus on controlling self-correlation (SC) and submitting the highest-graded results first.

**Python · React · TypeScript · Ant Design · ECharts · SQLite**

[Features](#features) · [Quick start](#quick-start) · [How research works](#how-research-works) · [Commands](#commands) · [Development](#development) · [More docs](#more-docs)

![Alpha Garden dashboard in English: research totals, 15-day backtest activity, grades and batch progress](assets/screenshots/dashboard.en-US.jpg)

> The time-series and yearly/check screenshots use authorized, saved platform backtest data with formula identifiers omitted. Expressions, lineage and logs on other screens are synthetic examples.

## Features

| Workspace | What you can do |
| --- | --- |
| **Dashboard** | 15-day backtest activity, grade distribution, remaining optimization attempts, batch progress. |
| **Runs** | Start normal research or focused optimization, set cycles, follow live logs, pause and resume. |
| **Seed pool & optimization** | Browse seeds and research branches, lineage and remaining mutation attempts. |
| **Formulas** | Search backtested formulas, grades and checks, and open details. |
| **Backtest analysis** | Diagnose Sharpe / Fitness, turnover, failed checks and correlation. |
| **Qualified archive & submissions** | Submit one at a time, by grade, or "All grades, best first". |
| **Data catalog & operators** | Search synchronized fields and operators. |
| **Settings** | Edit backtest defaults, research allocation, budgets, concurrency and failure limits. |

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

## Quick start

### Docker (recommended)

Download and extract the project, then start Docker Desktop in Linux container mode. On Windows, double-click [start-docker.cmd](start-docker.cmd) to build and open the console. Alternatively, run this command at the repository root with Docker Compose v2 or later.

```sh
docker compose up -d --build --wait
```

1. Open <http://127.0.0.1:8787> and sign in to the local console with `admin` / `123123`. The first build downloads images and frontend dependencies. Docker supplies Python, Node.js and pnpm.
2. Enter your WorldQuant BRAIN email and password on the connection screen and start the sync. This initializes the database and retrieves fields, operators, submitted alphas and PnL. Retry with the same account after an interruption. Neither startup nor sync runs backtests or submits alphas.
3. Review your settings and budget before starting research. Subsequent starts reuse your data.

Docker keeps a separate workspace in the `alpha-garden_state` volume. It does not import your host database or credentials. After sync, the volume stores credentials in plain text. Use a trusted machine and keep the port local. Stop with `docker compose down` **without `-v`**. See [Docker operations (Chinese)](docs/operations.zh-CN.md#docker) for updates and troubleshooting.

### Manual installation

You need **Python 3.11+**, **Node.js 24 + pnpm 11** and a **WorldQuant BRAIN account**. Run the commands below in PowerShell from the repository root.

**1. Install and configure**

```powershell
python -m pip install --no-deps -e .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Fill in `WQB_ACCOUNT_SCOPE` and your credentials following [.env.example](.env.example). Never commit credentials. Defaults live in [config/](config/).

**2. Initialize and sync submitted alphas**

```powershell
alpha-garden init             # create the database, sync fields and operators (resumable)
alpha-garden sync-submitted   # baseline of submitted alphas and PnL; SC checks rely on it
```

**3. Build and open the console**

```powershell
pnpm --dir webui install --frozen-lockfile
pnpm --dir webui build
alpha-garden web              # add --read-only to only view data
```

Open <http://127.0.0.1:8787> and sign in with the local console account `admin` / `123123` (unrelated to your WorldQuant account; loopback only).

**4. Start researching**

Check budgets in **Settings** → start normal research or focused optimization in **Runs** → inspect results in **Formulas / Backtest analysis** → submit from **Qualified archive & submissions**. Runs started from the web **never submit automatically**. Closing the browser does not stop a run; use Pause to stop at a safe boundary and Resume later.

## How research works

```text
Explore (idea templates + random) → promising independent signals become seeds → mutations / combo enhancement
→ focused optimization → local queue checks → submit best grade first (platform re-check before submitting)
```

- **Exploration**: most exploration slots come from 27 idea templates in 7 families; the rest are 1–2 layer shallow random probes.
- **Seeds and lineages** can include promising signals that still need better Fitness, Sharpe or sub-universe Sharpe. Submission requires separate checks. Each formula has up to 20 mutation attempts and each root lineage has up to 80 quality-research backtests.
- **Mutation and diagnosis** use fixed rules based on the parent's turnover, returns and Sharpe. Past success rates do not change action priorities.
- **Combo enhancement**: a qualified parent is combined with a low-correlation companion from a different signal source (`<= 4` total terms), filtered for half-period and yearly robustness with variance-shrunk weights.
- **SC control & PnL**: seed admission, companion choice, queue checks and submissions compare locally with the platform rule (correlation ≥0.7 fails unless Sharpe is at least 10% higher); PnL is stored for four research uses. Other curves load on demand in formula details.
- **Submission**: ordered by grade → yearly robustness → Fitness → Sharpe; only the peak formula of each lineage is submitted.

Full details: [Research rules (Chinese)](docs/research-rules.zh-CN.md).

## Commands

| Action | Command |
| --- | --- |
| One cycle / five cycles | `alpha-garden run` / `alpha-garden run 5` |
| Focused optimization | `alpha-garden run -opt` |
| Resume a run | `alpha-garden resume <run_id>` |
| Submit two from the Spectacular queue | `alpha-garden submit 2` |
| Submit two of a grade | `alpha-garden submit good 2` |
| Sync submitted alphas and PnL | `alpha-garden sync-submitted` |
| Refresh operators only | `alpha-garden sync-operators` |
| Research feedback for a run | `alpha-garden research-status <run_id>` |
| Local storage usage & prune preview | `alpha-garden storage inspect` / `storage prune --dry-run` |
| Open the console | `alpha-garden web` |

Rate limits, storage pruning and maintenance are covered in the [Operations guide (Chinese)](docs/operations.zh-CN.md).

## Development

Research data lives in `data/alpha_garden.sqlite3` and account settings in `.env`. Credentials, databases, logs and the submitted-formula list are kept out of Git.

| Content | Location |
| --- | --- |
| Research engine, platform client, web API | [src/](src/) |
| React frontend | [webui/](webui/README.md) |
| Default configuration | [config/](config/) |
| Tests | [tests/](tests/) |

For frontend work, use two terminals:

```powershell
alpha-garden web --read-only   # terminal 1
pnpm --dir webui dev           # terminal 2, then open http://127.0.0.1:5173
```

## More docs

Detailed documentation is maintained in Simplified Chinese:

- [Research rules (Chinese)](docs/research-rules.zh-CN.md): research flow, combo anti-overfitting, SC control, submission order and thresholds.
- [Operations guide (Chinese)](docs/operations.zh-CN.md): setup, runs and recovery, submissions, storage pruning, rate limits and maintenance.
- [Architecture (Chinese)](docs/architecture.zh-CN.md): module layers, single-cycle flow and data boundaries.
- [Frontend console (Chinese)](webui/README.md): web UI startup, navigation and development.

## License

Alpha Garden is source-available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Section 2 excludes Anthropic, PBC and the other parties it defines. Other users may use, modify and distribute the software, including commercially, subject to the license terms.

The project is provided as is, without a commitment to ongoing maintenance or support.
