"""Read the evidence for research retirement; never modify a seed or its usage history."""
from __future__ import annotations

import sqlite3

from learning.retirement import ResearchRetirement, derive_retirement
from persistence.backtests import list_backtest_mutations, list_backtest_tasks
from persistence.formula_ideas import list_formula_ideas
from persistence.seeds import list_signal_seeds


def load_retirement(connection: sqlite3.Connection) -> ResearchRetirement:
    confirmed = {r[0] for r in connection.execute(
        "SELECT task_id FROM formal_submission_attempts WHERE status='submitted'")}
    submitted = tuple(connection.execute(
        "SELECT account_scope, platform_alpha_id, normalized_formula FROM platform_submitted_alphas"))
    if not confirmed and not submitted:
        return ResearchRetirement()
    return derive_retirement(
        list_backtest_tasks(connection), list_backtest_mutations(connection),
        {s.root_task_id for s in list_signal_seeds(connection)},
        {r.task_id: r.template_id for r in list_formula_ideas(connection)},
        confirmed, submitted,
    )
