---
name: alpha-garden
description: Local WorldQuant BRAIN research assistant skill via the Alpha Garden MCP server. Use to inspect local backtest lineages, diagnose Sharpe/Fitness/turnover/self-correlation bottlenecks, search synced fields and operators, validate FASTEXPR syntax and local SC conflicts, and author/preview financial logic hypotheses without running remote backtests or submitting alphas.
---

# Alpha Garden Agent Skill

Use **Alpha Garden** as your local quantitative research engine, local self-correlation (SC) guard, and lineage tracker for WorldQuant BRAIN.

## 1. Connect the MCP Server

Alpha Garden ships a zero-dependency stdio MCP server (`alpha-garden mcp`) inside the repository package. Configure your MCP client (OpenAI Codex, Cursor, Windsurf, Gemini CLI, Antigravity, or custom agent runner) with:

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

Pass `--read-only` in `args` if you want to disable `save_financial_logic` and keep the session strictly read-only.

## 2. Hard Safety & Disclosure Boundaries

- **Never trigger platform backtests or submissions autonomously**: the MCP server intentionally exposes no backtest execution or formal submission tools. When new logic hypotheses or expressions are ready, instruct the user to run a bounded CLI batch (`alpha-garden run`, `alpha-garden run -opt`) or review and submit from the web console (`alpha-garden web`).
- **Never read or expose secrets or real alpha assets**: never ask for or print `.env` credentials, database file contents directly, or private submitted expressions outside the user's local session.
- **No guessing catalog names**: always verify field IDs, operator names, parameter order, and neutralizations using `search_catalog` and `validate_formula`.

## 3. Recommended Research Workflow

1. **Assess current research state**
   - Call `research_overview` to inspect recent backtest activity, grade breakdown, remaining optimization budget, and latest cycle progress.
   - Call `diagnose_quality` (`days: "30"`) to identify the primary failure modes (`LOW_SHARPE`, `LOW_FITNESS`, `HIGH_TURNOVER`, `LOW_SUB_UNIVERSE_SHARPE`, `CONCENTRATED_WEIGHT`, `SELF_CORRELATION`) and local SC pass/conflict counts.
2. **Inspect active seeds and high-potential lineages**
   - Call `list_seeds` (`mode: "roots"` or `"normal"`) and `list_formulas` (`category: "optimization"` or `"archive"`) to inspect active parent tasks.
   - Call `get_formula_detail` (`include_children: true`) to review historical metrics, yearly robustness, failed checks, and mutations already tried.
3. **Research new economic hypotheses via the Financial Logic Library**
   - Call `list_financial_logics` to inspect built-in presets, custom claims, and locally mapped economic concepts (`concepts`, `aliases`).
   - Propose a new structured economic claim (`concept`, `behavior`, `horizon`, `reference`, `direction`, `forecast`, optional `condition`) using `save_financial_logic`, then verify candidate generation via `preview_financial_logic`.
4. **Pre-screen expressions locally before spending simulation quota**
   - Use `search_catalog` (`kind: "fields"` or `"operators"`) to check coverage, dataset IDs, field types (`MATRIX` / `VECTOR` / `GROUP`), and operator signatures.
   - Call `validate_formula` on every candidate FASTEXPR expression to verify syntax, typing, selection risk rules, recommended backtest settings, and local duplicate status (`already_tested`, `already_submitted`).
   - For completed tasks with saved PnL, call `check_local_sc` to inspect high-correlation conflicts (`>= 0.7`) and `>= 10%` Sharpe improvement exemptions against the local submitted baseline.
5. **Hand off execution cleanly**
   - Summarize validated findings, newly added/enabled financial logic IDs, and concrete next commands (e.g., `alpha-garden run 1` or opening `http://127.0.0.1:8787`) for the user to authorize and execute.
