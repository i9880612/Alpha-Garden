from __future__ import annotations

import logging
import json
from datetime import datetime, timedelta
from pathlib import Path

from learning.seed_correlation import assess_seed_correlation
from persistence.backtests import get_backtest_task
from persistence.pnl import list_pnl_series, pnl_capture_states
from persistence.database import open_database
from persistence.submission_checks import (
    SubmissionCheckRecord, get_submission_check, list_deferred_checks, save_submission_check,
)
from persistence.submissions import (
    canonical_submission_json, get_formal_submission_attempt,
    list_platform_submitted_alphas, normalize_submitted_formula,
)
from execution.submission_queue import synchronize_submission_queue
from execution.qualified_archive import synchronize_qualified_alpha_archive
from submission.formal import (assess_formal_check_payload, local_formal_submission_eligible,
                               formal_submission_grade_rejection)
from worldquant.backtests import WorldQuantProtocolError
from worldquant.client import WorldQuantClient, WorldQuantRequestError


MAX_SUBMISSION_CHECK_ATTEMPTS = 3
DEFERRED_SUBMISSION_CHECK_SECONDS = 600


def remaining_submission_check_seconds(connection, snapshot, observed_at: str, *, include_deferred: bool = False) -> float | None:
    if not local_formal_submission_eligible(snapshot):
        return None
    if get_formal_submission_attempt(connection, snapshot.task.task_id) is not None:
        return None
    references = list_platform_submitted_alphas(connection, account_scope=snapshot.task.account_scope)
    if _already_submitted(snapshot, references):
        return None
    saved = get_submission_check(connection, snapshot.task.task_id)
    if saved is None:
        return 0.0
    captured = _captured_curves(connection, snapshot.task.account_scope, (saved,))
    return _check_delay(saved, observed_at, include_deferred, captured, references)


def _already_submitted(snapshot, references):
    formula = normalize_submitted_formula(snapshot.task.formula)
    return any(item.normalized_formula == formula or item.platform_alpha_id == snapshot.task.platform_alpha_id
               for item in references)


def _captured_curves(connection, account_scope, checks):
    missing = frozenset(alpha for check in checks for alpha in (check.local_payload or {}).get("missing_curves", ()))
    if not missing:
        return frozenset()
    states = pnl_capture_states(connection, account_scope=account_scope, platform_alpha_ids=missing)
    return frozenset(alpha for alpha, (captured, _) in states.items() if captured)


def _check_delay(saved: SubmissionCheckRecord, observed_at: str, include_deferred: bool,
                 captured: frozenset[str], references) -> float | None:
    local = saved.local_payload
    if LOCAL_SUBMISSION_CHECKS and local is not None:
        missing = local.get("missing_curves")
        if missing is not None and not captured.isdisjoint(missing):
            return 0.0
        if missing is not None and saved.retry_not_before is None and any(
                datetime.fromisoformat(saved.observed_at) < datetime.fromisoformat(ref.observed_at)
                <= datetime.fromisoformat(observed_at) for ref in references):
            return 0.0
        if saved.retry_not_before is None or not include_deferred:
            return None
        return max(0.0, (datetime.fromisoformat(saved.retry_not_before)
                         - datetime.fromisoformat(observed_at)).total_seconds())
    if saved.attempt_count >= MAX_SUBMISSION_CHECK_ATTEMPTS and not include_deferred:
        return None
    retry_at = saved.retry_not_before
    if retry_at is None:
        # Older runs stopped polling after three empty observations. Their raw
        # pending result remains usable without rewriting history on reads.
        if (saved.attempt_count < MAX_SUBMISSION_CHECK_ATTEMPTS
                or saved.payload_json is None
                or assess_formal_check_payload(json.loads(saved.payload_json)).state != "pending"):
            return None
        retry_at = (datetime.fromisoformat(saved.observed_at)
                    + timedelta(seconds=DEFERRED_SUBMISSION_CHECK_SECONDS)).isoformat()
    return max(0.0, (datetime.fromisoformat(retry_at)
                     - datetime.fromisoformat(observed_at)).total_seconds())


# Queue checks use local PnL. Formal submissions still require a fresh platform check.
LOCAL_SUBMISSION_CHECKS = True
# What check_completed_backtest did: nothing due, a local check, or a platform read.
LOCAL_CHECK = "local"
PLATFORM_CHECK = "platform"
# A local check waiting for a PnL curve looks again after this, without blocking the batch.
LOCAL_CHECK_RETRY_SECONDS = 60


def check_completed_backtest(
    database_path: str | Path, client: WorldQuantClient, task_id: str, *, observed_at: str,
    recovered: bool = False, include_deferred: bool = False,
) -> str | None:
    """Run one due check; terminal checks are not repeated, transient reads are bounded.

    Research checks use the platform; everything else is decided locally (see
    _check_locally). The platform's check still runs right before any submission.
    """
    with open_database(database_path) as connection:
        snapshot = get_backtest_task(connection, task_id)
        if snapshot is None:
            return None
        delay = remaining_submission_check_seconds(connection, snapshot, observed_at,
            include_deferred=include_deferred)
        if delay is None or delay > 0:
            return None
        previous = get_submission_check(connection, task_id)
        attempts = previous.attempt_count + 1 if previous else 1
    if LOCAL_SUBMISSION_CHECKS:
        _check_locally(database_path, snapshot, attempts=attempts, observed_at=observed_at,
                       recovered=recovered)
        return LOCAL_CHECK
    assert snapshot.task.platform_alpha_id is not None
    try:
        observation = client.fetch_formal_submission_check(platform_alpha_id=snapshot.task.platform_alpha_id)
        payload = canonical_submission_json(observation.payload)
        error_code = None
        assessment = assess_formal_check_payload(observation.payload)
        state = assessment.state
        retryable = state == "pending"
        retry_after = observation.retry_after_seconds
    except (WorldQuantRequestError, WorldQuantProtocolError) as exc:
        if isinstance(exc, WorldQuantRequestError) and (
            exc.status_code in {401, 403, 429} or exc.code.startswith("worldquant_authentication_")
        ):
            raise
        payload, error_code = None, exc.code
        state = "error"
        retryable = isinstance(exc, WorldQuantProtocolError) or exc.retryable
        retry_after = getattr(exc, "retry_after_seconds", None)
    retry_at = None
    if retryable:
        interval = (30.0 * attempts if attempts < MAX_SUBMISSION_CHECK_ATTEMPTS
                    else DEFERRED_SUBMISSION_CHECK_SECONDS)
        retry_at = (datetime.fromisoformat(observed_at)
                    + timedelta(seconds=max(interval, retry_after or 0.0))).isoformat()
    record = SubmissionCheckRecord(task_id, observed_at, payload, error_code, attempts, retry_at)
    with open_database(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        save_submission_check(connection, record)
        synchronize_submission_queue(connection, candidate_task_ids=(task_id,), enqueued_at=observed_at)
        synchronize_qualified_alpha_archive(connection, observed_at=observed_at)
    label = {"passed": "通过，已核对入队资格", "failed": "未通过，不入队",
             "pending": "待定，不入队", "error": f"请求异常（{record.error_code}），不入队"}[state]
    if state == "passed" and snapshot.result is not None:
        rejection = formal_submission_grade_rejection(snapshot.result.grade)
        if rejection == "formal_submission_grade_unavailable":
            label = "检查通过；评级未确认，不入队"
        elif rejection is not None:
            label = f"检查通过；评级 {snapshot.result.grade} 未达 SPECTACULAR，不入队"
    deferred = retry_at is not None and attempts >= MAX_SUBMISSION_CHECK_ATTEMPTS
    if deferred:
        label += "；已安排延后自动复查，不阻塞回测"
    logging.getLogger("execution.progress").info(
        "%s入队检查 %s：%s", "旧" if recovered else "本批", snapshot.task.platform_alpha_id, label,
        extra={"transient": retry_at is not None and not deferred},
    )
    return PLATFORM_CHECK


def _check_locally(database_path, snapshot, *, attempts: int, observed_at: str, recovered: bool) -> None:
    """The platform's check, rebuilt from facts already saved.

    Across every saved platform check the only item that differed from the backtest's own
    was SELF_CORRELATION (PENDING in the backtest), and that is the platform rule applied
    to this account's submitted alphas: daily PnL correlation of 0.7 or more fails unless
    Sharpe is 10% higher. The other items are copied from the backtest. A missing curve
    leaves the check pending and looks again later without holding up the batch; the
    platform's own check still runs right before a submission.
    """
    task = snapshot.task
    with open_database(database_path) as connection:
        references = list_platform_submitted_alphas(connection, account_scope=task.account_scope)
        series = list_pnl_series(connection, account_scope=task.account_scope, platform_alpha_ids=frozenset(
            [task.platform_alpha_id, *(ref.platform_alpha_id for ref in references)]))
    correlation = assess_seed_correlation(snapshot, references, series, require_candidate_curve=True)
    sc_result = {"passed": "PASS", "failed": "FAIL"}.get(correlation.state, "PENDING")
    checks = [{"name": check.name, "result": check.status.strip().upper()}
              for check in snapshot.result.checks if check.name != "SELF_CORRELATION"]
    sc_check = {"name": "SELF_CORRELATION", "result": sc_result, "limit": 0.7,
                "compared": correlation.compared, "required": correlation.required}
    if correlation.maximum is not None:
        sc_check.update(value=round(correlation.maximum, 4), reference=correlation.reference_id)
    payload = {"source": "local", "is": {"checks": sorted([*checks, sc_check], key=lambda item: item["name"])}}
    assessment = assess_formal_check_payload(payload)
    pending = assessment.state == "pending"
    if pending:
        required = {task.platform_alpha_id, *(r.platform_alpha_id for r in references)}
        payload["missing_curves"] = sorted(required - {s.platform_alpha_id for s in series if s.points})
    retry_at = ((datetime.fromisoformat(observed_at)
                 + timedelta(seconds=LOCAL_CHECK_RETRY_SECONDS * attempts)).isoformat()
                if pending and attempts < MAX_SUBMISSION_CHECK_ATTEMPTS else None)
    record = SubmissionCheckRecord(task.task_id, observed_at, canonical_submission_json(payload), None,
                                   attempts, retry_at)
    with open_database(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        save_submission_check(connection, record)
        synchronize_submission_queue(connection, candidate_task_ids=(task.task_id,), enqueued_at=observed_at)
        synchronize_qualified_alpha_archive(connection, observed_at=observed_at)
    compared = f"本地比对 {correlation.compared} 条已提交公式" if references else "尚无已提交公式"
    label = {"passed": f"通过（{compared}）", "failed": f"自相关未通过（{compared}，最高 {correlation.maximum:.2f}），不入队"
             if correlation.maximum is not None else "未通过，不入队"}.get(
        assessment.state, "待定，等待补充证据，不阻塞回测")
    if assessment.state == "failed" and "SELF_CORRELATION" not in assessment.failed_checks:
        label = "未通过，不入队"
    if assessment.state == "passed" and snapshot.result is not None:
        rejection = formal_submission_grade_rejection(snapshot.result.grade)
        if rejection == "formal_submission_grade_unavailable":
            label += "；评级未确认，不入队"
        elif rejection is not None:
            label += f"；评级 {snapshot.result.grade} 未达 SPECTACULAR，不入队"
    logging.getLogger("execution.progress").info(
        "%s入队检查 %s：%s", "旧" if recovered else "本批", task.platform_alpha_id, label)


def next_deferred_submission_check(connection, *, account_scope: str, observed_at: str) -> tuple[str, float] | None:
    """Evaluate all pending timers against the same evidence, load results only for eligible work."""
    checks = list_deferred_checks(connection, account_scope=account_scope,
                                  platform_attempt_limit=MAX_SUBMISSION_CHECK_ATTEMPTS)
    if not checks:
        return None
    references = list_platform_submitted_alphas(connection, account_scope=account_scope)
    captured = _captured_curves(connection, account_scope, checks)
    due = [(check.task_id, delay) for check in checks
           if (delay := _check_delay(check, observed_at, True, captured, references)) is not None]
    for task_id, delay in sorted(due, key=lambda item: item[1]):
        snapshot = get_backtest_task(connection, task_id)
        if local_formal_submission_eligible(snapshot) and not _already_submitted(snapshot, references):
            return task_id, delay
    return None


def advance_deferred_submission_check(database_path, client, *, account_scope: str, observed_at: str) -> bool:
    """Run at most one due deferred check; True only if it read the platform."""
    with open_database(database_path) as connection:
        selected = next_deferred_submission_check(connection, account_scope=account_scope,
                                                  observed_at=observed_at)
    return selected is not None and selected[1] == 0 and check_completed_backtest(
        database_path, client, selected[0], observed_at=observed_at, recovered=True, include_deferred=True,
    ) == PLATFORM_CHECK
