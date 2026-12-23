"""Read and reserve quality allowances from task provenance, never mutable counters."""
from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import replace

from execution.retirement import ResearchRetirement, load_retirement
from learning.frontiers import PARENT_ATTEMPT_BUDGET, SignalFrontierBranch, count_parent_attempts
from learning.quality_budget import QualityBudget, quality_budgets
from persistence.backtests import (
    BacktestMutationRecord, BacktestSnapshot, list_active_backtest_tasks, list_backtest_mutations,
    list_completed_backtests, list_started_backtest_task_ids,
)
from persistence.quality_research import list_quality_research_tasks, record_quality_research_task
from persistence.seeds import list_signal_seeds


def load_quality_usage(
    connection: sqlite3.Connection, candidates: tuple[BacktestSnapshot, ...], *,
    mutations: tuple[BacktestMutationRecord, ...] | None = None,
) -> dict[str, QualityBudget]:
    """Historical consumption for archive and submission decisions, independent of future research."""
    return quality_budgets(
        candidates, list_backtest_mutations(connection) if mutations is None else mutations,
        frozenset(seed.root_task_id for seed in list_signal_seeds(connection)),
        list_quality_research_tasks(connection),
    )


def load_quality_budgets(
    connection: sqlite3.Connection, candidates: tuple[BacktestSnapshot, ...], *,
    mutations: tuple[BacktestMutationRecord, ...] | None = None,
    retirement: ResearchRetirement | None = None,
) -> dict[str, QualityBudget]:
    """Retirement closes capacity, without fabricating attempts or changing submission status."""
    usage = load_quality_usage(connection, candidates, mutations=mutations)
    retired = (retirement or load_retirement(connection)).task_ids
    return {k: replace(b, retired=True) if k in retired else b for k, b in usage.items()}


def available_optimization_attempts(
    connection: sqlite3.Connection, branches: tuple[SignalFrontierBranch, ...], *,
    retirement: ResearchRetirement,
) -> int:
    """Upper bound for current parents, excluding frozen work at both limits."""
    parent_ids = frozenset(branch.task_id for branch in branches)
    if not parent_ids:
        return 0
    mutations = list_backtest_mutations(connection)
    budgets = load_quality_budgets(
        connection, list_completed_backtests(connection, task_ids=parent_ids),
        mutations=mutations, retirement=retirement,
    )
    frozen = frozenset(task.task_id for task in list_active_backtest_tasks(connection) if not task.was_attempted)
    used = count_parent_attempts(mutations, list_started_backtest_task_ids(connection) | frozen)
    capacity = Counter()
    for branch in branches:
        budget = budgets[branch.task_id]
        key = (branch.account_scope, branch.settings_key, budget.root_task_id)
        room = max(0, PARENT_ATTEMPT_BUDGET - used[branch.task_id])
        capacity[key] = min(budget.available, capacity[key] + room)
    return sum(capacity.values())


def reserve_quality_task(
    connection: sqlite3.Connection, *, parent: BacktestSnapshot, child_task_id: str, root_task_id: str,
    retirement: ResearchRetirement | None = None,
) -> None:
    budget = load_quality_budgets(connection, (parent,), retirement=retirement)[parent.task.task_id]
    if budget.root_task_id != root_task_id:
        raise ValueError("quality_research_lineage_mismatch")
    existing = connection.execute("SELECT root_task_id FROM quality_research_tasks WHERE task_id=?", (child_task_id,)).fetchone()
    if existing is None and budget.available <= 0:
        raise ValueError("quality_lineage_budget_exhausted")
    record_quality_research_task(connection, task_id=child_task_id, root_task_id=root_task_id)
