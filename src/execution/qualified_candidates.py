from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from execution.progress import LOGGER_NAME
from execution.quality_research import load_quality_budgets

from learning.evidence import LearningEvidenceSet
from learning.quality import qualified_order_key
from learning.seed_correlation import assess_seed_correlation
from learning.seeds import SIGNAL_TARGET_CHECKS, signal_branch_is_safe
from learning.qualified_evolution import QualifiedEvolutionRecord, assess_qualified_evolution
from learning.pnl import PnlCorrelations
from persistence.backtests import (
    BacktestMutationRecord, BacktestSnapshot, get_backtest_task,
    list_active_backtest_tasks, list_backtest_mutations, list_backtest_tasks_by_platform_alpha_id,
    list_completed_backtests, list_started_backtest_task_ids,
)
from persistence.submission_checks import list_submission_checks
from persistence.submission_queue import list_formal_submission_queue
from persistence.pnl import PnlSeriesRecord, list_pnl_series, shared_pnl_reads
from persistence.qualified_archive import list_qualified_alpha_archive
from persistence.submissions import (
    PlatformSubmittedAlphaRecord, list_formal_submission_formulas, list_platform_submitted_alphas,
    normalize_submitted_formula, list_formal_submission_attempts,
)
from submission.formal import (
    BELOW_TARGET_GRADES, assess_formal_check_payload, local_formal_submission_eligible, qualified_archive_eligible,
)
from submission.opportunities import select_submission_opportunities


def load_unconsumed_qualified_candidates(
    connection: sqlite3.Connection, task_ids: set[str],
) -> tuple[BacktestSnapshot, ...]:
    """Read fully checked candidates without duplicating submission or archive state."""
    if not task_ids:
        return ()
    snapshots = tuple(get_backtest_task(connection, task_id) for task_id in sorted(task_ids))
    if any(snapshot is None for snapshot in snapshots):
        raise ValueError("qualified_candidate_source_missing")
    return _unconsumed_candidates(connection, snapshots)


def _unconsumed_candidates(
    connection: sqlite3.Connection,
    snapshots: tuple[BacktestSnapshot, ...],
) -> tuple[BacktestSnapshot, ...]:
    if not snapshots:
        return ()
    consumed = {
        (account, normalize_submitted_formula(formula))
        for account, formula in list_formal_submission_formulas(connection)
    }
    submitted_ids = set()
    for account in {snapshot.task.account_scope for snapshot in snapshots}:
        for record in list_platform_submitted_alphas(connection, account_scope=account):
            consumed.add((account, record.normalized_formula))
            submitted_ids.add((account, record.platform_alpha_id))
    candidates = []
    checks = {record.task_id: record for record in list_submission_checks(connection)}
    for snapshot in sorted(snapshots, key=lambda item: item.task.task_id):
        task = snapshot.task
        if ((task.account_scope, normalize_submitted_formula(task.formula)) in consumed
                or (task.account_scope, task.platform_alpha_id) in submitted_ids):
            continue
        check = checks.get(task.task_id)
        payload = json.loads(check.payload_json) if check and check.payload_json else None
        if qualified_archive_eligible(snapshot, payload):
            candidates.append(snapshot)
    return tuple(candidates)


def load_submittable_qualified_candidates(
    connection: sqlite3.Connection, *, account_scope: str,
) -> tuple[BacktestSnapshot, ...]:
    """The archive page and manual submission use exactly the same current steps."""
    plan = load_submission_opportunity_ids(connection, account_scope=account_scope, source="qualified_archive")
    snapshots = {s.task.task_id: s for s in list_completed_backtests(
        connection, task_ids=frozenset(plan),
    ) if s.result.grade in BELOW_TARGET_GRADES}
    return tuple(snapshots[task_id] for task_id in plan if task_id in snapshots)


def _lineage_roots(
    mutations: tuple[BacktestMutationRecord, ...],
) -> dict[str, str]:
    """Map every task seen in research to its lineage root for peak-only submission."""
    parent = {}
    for mutation in mutations:
        parent.setdefault(mutation.child_task_id, mutation.parent_task_id)

    def root(task_id: str) -> str:
        seen = set()
        while task_id in parent and task_id not in seen:
            seen.add(task_id)
            task_id = parent[task_id]
        return task_id

    return {task_id: root(task_id) for task_id in set(parent) | set(parent.values())}


def _submitted_peak_snapshots(
    connection: sqlite3.Connection, *, account_scope: str,
    references: tuple[PlatformSubmittedAlphaRecord, ...],
) -> tuple[BacktestSnapshot, ...]:
    """Snapshots of locally submitted alphas for peak-only submission.

    A lineage submits only its peak, ever: once the peak is submitted, weaker
    rungs stay suppressed in later plannings instead of becoming the "new peak"
    of what remains. A strictly better descendant still supersedes it.
    """
    snapshots = []
    seen = set()
    for reference in references:
        for task in list_backtest_tasks_by_platform_alpha_id(
            connection, account_scope=account_scope, platform_alpha_id=reference.platform_alpha_id,
        ):
            if task.task_id in seen:
                continue
            seen.add(task.task_id)
            snapshot = get_backtest_task(connection, task.task_id)
            if snapshot is not None and snapshot.result is not None:
                snapshots.append(snapshot)
    return tuple(snapshots)


# One read that lists several sources plans from the same facts several times; on
# 10-24 the ranked candidate page planned three times and passed the console's 15 s.
_shared_plans: ContextVar[dict | None] = ContextVar("shared_submission_plans", default=None)


@contextmanager
def shared_submission_plans():
    """Reuse plans and decoded curves within one read-only listing; facts cannot change inside it."""
    if _shared_plans.get() is not None:
        yield
        return
    token = _shared_plans.set({})
    try:
        with shared_pnl_reads():
            yield
    finally:
        _shared_plans.reset(token)


def _shared_correlations(series) -> PnlCorrelations:
    """Pair results depend only on the two stored curves, so plans of one read share them."""
    plans = _shared_plans.get()
    if plans is None:
        return PnlCorrelations(series)
    key = ("correlations", frozenset((r.account_scope, r.platform_alpha_id, r.observed_at) for r in series))
    if key not in plans:
        plans[key] = PnlCorrelations(series)
    return plans[key]


def load_submission_opportunity_ids(
    connection: sqlite3.Connection, *, account_scope: str,
    include_optimization: bool = False, reserved_task_id: str | None = None,
    source: str | None = None, observed_at: datetime | None = None,
) -> tuple[str, ...]:
    """Plan globally before applying source, grade, page or explicit-selection filters.

    Archive rows record completed research. Eligibility is derived from current
    facts, never written by readers. A claimed item is reintroduced only for the
    final pre-submit guard; an uncertain submission is never retried here.
    """
    plans = _shared_plans.get()
    key = (id(connection), account_scope, include_optimization, reserved_task_id, observed_at)
    if plans is not None and key in plans:
        plan = plans[key]
    else:
        plan = _plan_submission_opportunities(
            connection, account_scope=account_scope, include_optimization=include_optimization,
            reserved_task_id=reserved_task_id, observed_at=observed_at or datetime.now(UTC))
        if plans is not None:
            plans[key] = plan
    return tuple(task_id for task_id in plan if source is None or plan[task_id] == source)


def _check_evidence(connection: sqlite3.Connection) -> tuple[dict[str, str], set[str]]:
    passed, waiting = {}, set()
    for record in list_submission_checks(connection):
        payload = json.loads(record.payload_json) if record.payload_json else None
        assessment = assess_formal_check_payload(payload)
        if assessment.state == "passed":
            passed[record.task_id] = record.observed_at
        elif (assessment.unresolved_checks == ("SELF_CORRELATION",)
              and isinstance(payload, dict) and payload.get("source") == "local"):
            waiting.add(record.task_id)
    return passed, waiting


def _plan_submission_opportunities(
    connection: sqlite3.Connection, *, account_scope: str,
    include_optimization: bool, reserved_task_id: str | None, observed_at: datetime,
) -> dict[str, str]:
    """Ordered task -> original source. A retry never needs a physical requeue."""
    checked_at, waiting = _check_evidence(connection)
    passed_ids = set(checked_at)
    if reserved_task_id:
        passed_ids.add(reserved_task_id)
    checked = tuple(s for s in list_completed_backtests(connection, task_ids=frozenset(passed_ids))
                    if s.task.account_scope == account_scope and local_formal_submission_eligible(s)
                    and s.result.grade in BELOW_TARGET_GRADES | {"SPECTACULAR"})
    if not checked:
        return {}
    references, series = _qualified_curves(connection, checked)
    retries = {a.task_id: a for a in list_formal_submission_attempts(connection, account_scope=account_scope)
               if a.can_restart_check}
    consumed = {normalize_submitted_formula(formula) for account, formula
                in list_formal_submission_formulas(connection) if account == account_scope}
    submitted_ids = {ref.platform_alpha_id for ref in references}
    submitted_formulas = {ref.normalized_formula for ref in references}
    correlations = _shared_correlations(series)
    mutations = list_backtest_mutations(connection)
    archived = {r.task_id: r.archived_at for r in list_qualified_alpha_archive(connection)}
    decisions = {r.task_id: r for r in assess_qualified_evolution(
        checked, mutations, list_started_backtest_task_ids(connection), series,
        correlations=correlations, references=references, archived_at=archived, checked_at=checked_at,
        quality_remaining={task: budget.unspent for task, budget in load_quality_budgets(
            connection, checked, mutations=mutations).items()})}
    def available_for_check(snapshot):
        task = snapshot.task
        if task.task_id == reserved_task_id:
            return True
        formula = normalize_submitted_formula(task.formula)
        return (task.platform_alpha_id not in submitted_ids and formula not in submitted_formulas
                and (task.task_id in retries or formula not in consumed))

    available = tuple(s for s in checked if available_for_check(s))
    unsettled_tasks = {task.task_id for task in list_active_backtest_tasks(connection)
                       if task.was_attempted}
    unsettled_parents = {
        mutation.parent_task_id for mutation in mutations
        if mutation.child_task_id in unsettled_tasks
    }
    queued = {r.task_id for r in list_formal_submission_queue(connection, account_scope=account_scope)}
    sources = {}
    protected = []
    deferred = []
    for snapshot in available:
        task_id = snapshot.task.task_id
        retry = retries.get(task_id)
        if retry is not None:
            if (not retry.check_due(observed_at) or task_id in unsettled_parents
                    or (retry.source == "optimization" and not include_optimization)):
                if decisions[task_id].correlation_state != "failed":
                    deferred.append(snapshot)
                continue
            sources[task_id] = retry.source
            continue
        if task_id == reserved_task_id:
            if task_id not in unsettled_parents:
                sources[task_id] = "reserved"
            continue
        if task_id in queued:
            if task_id not in unsettled_parents:
                sources[task_id] = "queue"
        elif not decisions[task_id].retired:
            protected.append(snapshot)
            if include_optimization and task_id not in archived and task_id not in unsettled_parents:
                sources[task_id] = "optimization"
        elif task_id in archived and task_id not in unsettled_parents:
            sources[task_id] = "qualified_archive"
    # Pending local checks participate only in peak protection. Do not grant
    # them archive eligibility, research credit, or cross-lineage veto power.
    pending = tuple(s for s in list_completed_backtests(connection, task_ids=frozenset(waiting - passed_ids))
                    if s.task.account_scope == account_scope and local_formal_submission_eligible(s)
                    and available_for_check(s))
    exclusions: dict[str, str] = {}
    ordered = select_submission_opportunities(
        tuple(s for s in available if s.task.task_id in sources), tuple(protected), references, series,
        pending=(*pending, *deferred),
        correlations=correlations, exclusions=exclusions,
        lineage_roots=_lineage_roots(mutations),
        submitted=_submitted_peak_snapshots(
            connection, account_scope=account_scope, references=references),
    )
    if not ordered and exclusions and reserved_task_id is None:
        # This is the account-wide plan, before the command's grade/source filter.
        logging.getLogger(LOGGER_NAME).info(
            "本账号本次规划暂无可提交候选。相关性证据不足 %s 条，明确冲突 %s 条。",
            sum(state == "pending" for state in exclusions.values()),
            sum(state == "failed" for state in exclusions.values()),
        )
    return {task_id: sources[task_id] for task_id in ordered}


def _qualified_curves(
    connection: sqlite3.Connection, snapshots: tuple[BacktestSnapshot, ...],
) -> tuple[tuple[PlatformSubmittedAlphaRecord, ...], tuple[PnlSeriesRecord, ...]]:
    accounts = sorted({s.task.account_scope for s in snapshots})
    references = tuple(ref for account in accounts
                       for ref in list_platform_submitted_alphas(connection, account_scope=account))
    series = tuple(record for account in accounts for record in list_pnl_series(
        connection, account_scope=account, platform_alpha_ids=frozenset(
            [s.task.platform_alpha_id for s in snapshots if s.task.account_scope == account
             and s.task.platform_alpha_id is not None]
            + [r.platform_alpha_id for r in references if r.account_scope == account])))
    return references, series


def load_frontier_priorities(
    connection: sqlite3.Connection, completed: tuple[BacktestSnapshot, ...], evidence: LearningEvidenceSet,
) -> dict[str, tuple]:
    """Only qualified branches compete on submission quality. SC repair stays available."""
    ids = {r.task_id for r in evidence.records
           if SIGNAL_TARGET_CHECKS <= set(r.passed_checks) and signal_branch_is_safe(r)}
    if len(ids) < 2:
        return {}
    candidates = tuple(s for s in completed if s.task.task_id in ids)
    references, series = _qualified_curves(connection, candidates)
    correlations = _shared_correlations(series)
    return {s.task.task_id: qualified_order_key(
        s, assess_seed_correlation(s, references, series, correlations=correlations).state,
    ) for s in candidates}


def load_qualified_evolution(
    connection: sqlite3.Connection, *, excluded_task_ids: frozenset[str] = frozenset(),
    mutations: tuple[BacktestMutationRecord, ...] | None = None,
) -> tuple[QualifiedEvolutionRecord, ...]:
    """Read individual checked candidates and retirement from the original facts."""
    checked_at, _ = _check_evidence(connection)
    passed_ids = frozenset(checked_at) - excluded_task_ids
    checked = tuple(snapshot for snapshot in list_completed_backtests(connection, task_ids=passed_ids)
                    if local_formal_submission_eligible(snapshot))
    eligible = {s.task.task_id for s in _unconsumed_candidates(connection, checked)}
    references, series = _qualified_curves(connection, checked)
    decisions = assess_qualified_evolution(
        checked, list_backtest_mutations(connection) if mutations is None else mutations,
        list_started_backtest_task_ids(connection) - excluded_task_ids,
        series, references=references, correlations=_shared_correlations(series),
        checked_at=checked_at, archived_at={r.task_id: r.archived_at for r in list_qualified_alpha_archive(connection)},
        quality_remaining={task: budget.unspent for task, budget in load_quality_budgets(
            connection, checked, mutations=mutations).items()},
    )
    return tuple(record for record in decisions if record.task_id in eligible)
