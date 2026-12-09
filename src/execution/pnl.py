from __future__ import annotations

import logging
import sqlite3
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta

from evaluation.backtests import evaluate_backtest
from execution.progress import LOGGER_NAME
from generation.combo_enhancement import MIN_COMPANION_ABS_SHARPE
from generation.direction import DIRECTION_REVERSAL
from generation.ideas import COMBO_TEMPLATE_ID
from learning.diagnosis import LEARNING_WINDOW_DAYS, mutation_outcome
from learning.evidence import build_learning_evidence
from learning.frontiers import build_signal_frontiers
from learning.seeds import assess_signal_seed
from persistence.backtests import (
    BacktestMutationRecord,
    BacktestSnapshot,
    get_backtest_mutation,
    get_backtest_task,
    list_backtest_mutations,
    list_completed_backtests,
    list_started_backtest_task_ids,
)
from persistence.database import open_database
from persistence.pnl import PnlSeriesRecord, pnl_capture_states, save_pnl_series
from persistence.seeds import list_signal_seeds
from persistence.submissions import list_platform_submitted_alphas
from worldquant.backtests import WorldQuantProtocolError
from worldquant.client import WorldQuantRequestError
from worldquant.pnl import PnlObservation


PNL_CAPTURE_ACTIONS = frozenset({"pnl_captured", "pnl_pending"})


class PnlAccountRequestError(WorldQuantRequestError):
    """An account fault during a curve read, never a simulation failure."""


def active_frontier_task_ids(
    connection: sqlite3.Connection,
    *,
    completed: Sequence[BacktestSnapshot] | None = None,
) -> frozenset[str]:
    """Return seed roots and currently active non-recovery frontier branch task IDs."""
    if not _has_table(connection, "signal_seeds"):
        return frozenset()
    roots = tuple(seed.root_task_id for seed in list_signal_seeds(connection))
    if not roots:
        return frozenset()
    mutations = list_backtest_mutations(connection)
    started = list_started_backtest_task_ids(connection)
    attempted_children = tuple(
        sorted(
            mutation.child_task_id
            for mutation in mutations
            if mutation.child_task_id in started
        )
    )
    completed_snapshots = tuple(
        list_completed_backtests(connection) if completed is None else completed
    )
    frontiers = build_signal_frontiers(
        build_learning_evidence(completed_snapshots),
        mutations,
        roots,
        attempted_children,
        recovery_task_ids=frozenset(),
    )
    return frozenset(roots) | frozenset(frontiers.active_branch_task_ids)


def task_requires_pnl(
    connection: sqlite3.Connection,
    snapshot: BacktestSnapshot,
) -> bool:
    """True when one backtest needs a local PnL curve for SC, seeds, combos, or cure learning."""
    alpha_id = snapshot.task.platform_alpha_id
    if snapshot.task.status not in {"pending", "completed"} or snapshot.result is None or not alpha_id:
        return False
    task_id = snapshot.task.task_id
    is_submitted = _has_table(connection, "platform_submitted_alphas") and (
        connection.execute(
            "SELECT 1 FROM platform_submitted_alphas WHERE account_scope = ? AND platform_alpha_id = ? LIMIT 1",
            (snapshot.task.account_scope, alpha_id),
        ).fetchone()
        is not None
    )
    is_seed = _has_table(connection, "signal_seeds") and (
        connection.execute(
            "SELECT 1 FROM signal_seeds WHERE root_task_id = ? LIMIT 1",
            (task_id,),
        ).fetchone()
        is not None
    )
    is_recovery_ref = _has_table(connection, "backtest_mutation_references") and (
        connection.execute(
            "SELECT 1 FROM backtest_mutation_references r "
            "LEFT JOIN backtest_mutations m ON m.child_task_id = r.child_task_id "
            "WHERE r.child_task_id = ? OR m.parent_task_id = ? LIMIT 1",
            (task_id, task_id),
        ).fetchone()
        is not None
    )
    is_single_idea = _has_table(connection, "formula_ideas") and (
        connection.execute(
            "SELECT 1 FROM formula_ideas WHERE task_id = ? AND template_id != ? LIMIT 1",
            (task_id, COMBO_TEMPLATE_ID),
        ).fetchone()
        is not None
    )
    mutation = get_backtest_mutation(connection, task_id)
    parent = get_backtest_task(connection, mutation.parent_task_id) if mutation is not None else None
    return _classify_pnl_requirement(
        snapshot,
        is_submitted=is_submitted,
        is_persistent_research_ref=is_seed or is_recovery_ref,
        is_single_idea=is_single_idea,
        mutation=mutation,
        parent_snapshot=parent,
    ) is not None


def pnl_required_task_ids(
    connection: sqlite3.Connection,
    snapshots: Sequence[BacktestSnapshot],
    *,
    observed_at: datetime | None = None,
    candidate_task_ids: frozenset[str] | None = None,
    submitted_alpha_ids: frozenset[str] | None = None,
) -> frozenset[str]:
    """Batch-classify which completed tasks genuinely require stored PnL curves."""
    eligible_pool = tuple(
        snapshot for snapshot in snapshots
        if snapshot.task.status in {"pending", "completed"}
        and snapshot.result is not None
        and snapshot.task.platform_alpha_id
    )
    if not eligible_pool:
        return frozenset()

    submitted_pairs: frozenset[tuple[str, str]] = frozenset()
    if submitted_alpha_ids is None and _has_table(connection, "platform_submitted_alphas"):
        accounts = sorted({snapshot.task.account_scope for snapshot in eligible_pool})
        submitted_pairs = frozenset(
            (record.account_scope, record.platform_alpha_id)
            for account in accounts
            for record in list_platform_submitted_alphas(connection, account_scope=account)
        )

    mutations = list_backtest_mutations(connection)
    mutations_by_child = {mutation.child_task_id: mutation for mutation in mutations}

    persistent_research_ids = set(active_frontier_task_ids(connection))
    if _has_table(connection, "backtest_mutation_references"):
        for row in connection.execute("SELECT child_task_id FROM backtest_mutation_references"):
            child_id = row[0]
            persistent_research_ids.add(child_id)
            mutation = mutations_by_child.get(child_id)
            if mutation is not None:
                persistent_research_ids.add(mutation.parent_task_id)

    single_idea_ids: frozenset[str] = (
        frozenset(
            row[0]
            for row in connection.execute(
                "SELECT task_id FROM formula_ideas WHERE template_id != ?",
                (COMBO_TEMPLATE_ID,),
            )
        )
        if _has_table(connection, "formula_ideas")
        else frozenset()
    )

    by_id = {snapshot.task.task_id: snapshot for snapshot in eligible_pool}
    missing_parent_ids = frozenset(
        mutation.parent_task_id
        for snapshot in eligible_pool
        if (mutation := mutations_by_child.get(snapshot.task.task_id)) is not None
        and mutation.parent_task_id not in by_id
    )
    if missing_parent_ids:
        for parent in list_completed_backtests(connection, task_ids=missing_parent_ids):
            by_id[parent.task.task_id] = parent

    window_start = (
        observed_at - timedelta(days=LEARNING_WINDOW_DAYS)
        if observed_at is not None
        else None
    )
    required: set[str] = set()
    for snapshot in eligible_pool:
        task_id = snapshot.task.task_id
        alpha_id = snapshot.task.platform_alpha_id
        assert alpha_id is not None
        is_submitted = (
            alpha_id in submitted_alpha_ids
            if submitted_alpha_ids is not None
            else (snapshot.task.account_scope, alpha_id) in submitted_pairs
        )
        mutation = mutations_by_child.get(task_id)
        parent = by_id.get(mutation.parent_task_id) if mutation is not None else None
        tier = _classify_pnl_requirement(
            snapshot,
            is_submitted=is_submitted,
            is_persistent_research_ref=task_id in persistent_research_ids,
            is_single_idea=task_id in single_idea_ids,
            mutation=mutation,
            parent_snapshot=parent,
        )
        if tier == "long_lived":
            required.add(task_id)
        elif tier == "short_lived":
            if (
                (candidate_task_ids is not None and task_id in candidate_task_ids)
                or window_start is None
                or _finished_within_window(snapshot, window_start)
            ):
                required.add(task_id)
    return frozenset(required)


def _classify_pnl_requirement(
    snapshot: BacktestSnapshot,
    *,
    is_submitted: bool,
    is_persistent_research_ref: bool,
    is_single_idea: bool,
    mutation: BacktestMutationRecord | None,
    parent_snapshot: BacktestSnapshot | None,
) -> str | None:
    if is_submitted or is_persistent_research_ref:
        return "long_lived"
    assert snapshot.result is not None
    eval_snapshot = _completed_evaluation_snapshot(snapshot)
    evaluation = evaluate_backtest(eval_snapshot)
    if (
        evaluation.non_sc_check_set_complete
        and not (set(evaluation.failed_checks) - {"SELF_CORRELATION"})
        and not (set(evaluation.pending_checks) - {"SELF_CORRELATION"})
    ):
        return "long_lived"
    if (
        is_single_idea
        and abs(snapshot.result.sharpe) >= MIN_COMPANION_ABS_SHARPE
        and "CONCENTRATED_WEIGHT" not in evaluation.failed_checks
    ):
        return "long_lived"
    if assess_signal_seed(eval_snapshot).eligible and (
        mutation is None or mutation.action == DIRECTION_REVERSAL
    ):
        return "short_lived"
    if (
        mutation is not None
        and parent_snapshot is not None
        and parent_snapshot.result is not None
    ):
        outcome = mutation_outcome(
            parent_snapshot.result,
            snapshot.result,
            mutation.action,
        )
        if outcome is not None and outcome.cured:
            return "short_lived"
    return None


def _completed_evaluation_snapshot(snapshot: BacktestSnapshot) -> BacktestSnapshot:
    if snapshot.task.status == "completed" and snapshot.yearly_stats is not None:
        return snapshot
    finished_at = snapshot.task.finished_at or snapshot.task.last_observed_at
    completed_task = replace(
        snapshot.task,
        status="completed",
        retry_not_before=None,
        finished_at=finished_at,
        failure_code=None,
        failure_message=None,
    )
    return BacktestSnapshot(completed_task, snapshot.result, ())


def _finished_within_window(snapshot: BacktestSnapshot, window_start: datetime) -> bool:
    if snapshot.task.finished_at is None:
        return False
    try:
        finished = datetime.fromisoformat(snapshot.task.finished_at)
    except ValueError:
        return False
    if finished.utcoffset() is None:
        return False
    return finished >= window_start


def _has_table(connection: sqlite3.Connection, table_name: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        is not None
    )


def capture_pnl_series(
    database_path, client, *, account_scope: str, platform_alpha_id: str, observed_at: str,
) -> PnlObservation | None:
    """Read one due curve; None means cached or still in its saved cooldown."""
    now = datetime.fromisoformat(observed_at)
    with open_database(database_path) as connection:
        state = pnl_capture_states(connection, account_scope=account_scope,
            platform_alpha_ids=frozenset((platform_alpha_id,))).get(platform_alpha_id)
    if state is not None and (state[0] or (state[1] is not None and datetime.fromisoformat(state[1]) > now)):
        return None
    logger = logging.getLogger(LOGGER_NAME)
    logger.info("[PnL采集] %s 开始获取每日曲线", platform_alpha_id)
    error_code = None
    try:
        observation = client.fetch_pnl(platform_alpha_id=platform_alpha_id)
    except (WorldQuantRequestError, WorldQuantProtocolError) as exc:
        if isinstance(exc, WorldQuantRequestError) and (
            exc.status_code in {401, 403, 429} or exc.code.startswith("worldquant_authentication_")
        ):
            logger.warning("[PnL采集] %s 请求异常（%s），交由账号级故障处理", platform_alpha_id, exc.code)
            raise PnlAccountRequestError(
                exc.code, status_code=exc.status_code, retryable=exc.retryable,
                outcome_unknown=exc.outcome_unknown, retry_after_seconds=exc.retry_after_seconds,
                transport_error_type=exc.transport_error_type,
            ) from exc
        observation = PnlObservation(None, getattr(exc, "retry_after_seconds", None))
        error_code = exc.code
    retry = max(600, observation.retry_after_seconds or 0)
    retry_at = (now + timedelta(seconds=retry)).isoformat() if observation.points is None else None
    with open_database(database_path) as connection:
        save_pnl_series(connection, PnlSeriesRecord(
            account_scope, platform_alpha_id, observed_at, observation.points, retry_at))
    if observation.points is None:
        logger.warning("[PnL采集] %s %s，证据待定，%g 秒后可重试", platform_alpha_id,
            f"读取失败（{error_code}）" if error_code else "暂未就绪", retry)
    else:
        logger.info("[PnL采集] %s 每日曲线已保存（%s 个点）", platform_alpha_id, len(observation.points))
    return observation
