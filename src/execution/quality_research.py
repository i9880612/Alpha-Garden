"""Read and reserve quality allowances from task provenance, never mutable counters."""
from __future__ import annotations

import sqlite3
from dataclasses import replace

from execution.retirement import ResearchRetirement, load_retirement
from learning.quality_budget import QualityBudget, quality_budgets
from persistence.backtests import BacktestMutationRecord, BacktestSnapshot, list_backtest_mutations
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
