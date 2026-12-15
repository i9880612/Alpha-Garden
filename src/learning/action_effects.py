from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from learning.evidence import (
    LearningEvidenceRecord,
    LearningEvidenceSet,
    MutationLearningEvidenceRecord,
    MutationLearningEvidenceSet,
)
from learning.optimization_targets import normalized_failure_gap
from learning.seeds import SIGNAL_TARGET_CHECKS, signal_branch_is_safe
from learning.quality import QUALITY_IMPROVEMENT, quality_metrics_ready, quality_progress
from worldquant.backtests import STANDARD_NON_SC_CHECK_NAMES


ACTION_EFFECT_SAFE_PROGRESS = "safe_progress"
ACTION_EFFECT_NO_PROGRESS = "no_progress"
ACTION_EFFECT_CONFLICT = "conflict"
ACTION_EFFECT_UNRESOLVED = "unresolved"

_SELF_CORRELATION = "SELF_CORRELATION"
_METRIC_DELTA_BY_TARGET = {
    "LOW_FITNESS": "fitness_delta",
    "LOW_SHARPE": "sharpe_delta",
}


@dataclass(frozen=True, slots=True)
class ExplicitSelfCorrelationEvidence:
    task_id: str
    status: str
    formal_check_state: str
    observed_at: str
    other_checks_passed: bool | None = None


@dataclass(frozen=True, slots=True)
class ActionEffectObservation:
    child_task_id: str
    target_name: str
    outcome: str
    parent_grade: str | None
    child_grade: str | None


def build_action_observations(
    evidence: LearningEvidenceSet,
    mutation_evidence: MutationLearningEvidenceSet,
    *,
    seed_root_task_ids: Iterable[str],
    run_task_ids: frozenset[str],
    explicit_self_correlations: Iterable[ExplicitSelfCorrelationEvidence],
) -> tuple[ActionEffectObservation, ...]:
    """Measure this run's progress against its parents for the research report."""
    if not isinstance(evidence, LearningEvidenceSet):
        raise ValueError("action_effect_learning_evidence_invalid")
    if not isinstance(mutation_evidence, MutationLearningEvidenceSet):
        raise ValueError("action_effect_mutation_evidence_invalid")

    roots = _validated_roots(seed_root_task_ids)
    explicit_sc_by_task = _self_correlations_by_task(explicit_self_correlations)

    records_by_task = {record.task_id: record for record in evidence.records}
    if len(records_by_task) != len(evidence.records):
        raise ValueError("action_effect_learning_task_duplicated")
    parent_by_child = {
        record.child_task_id: record.parent_task_id
        for record in mutation_evidence.records
    }
    if len(parent_by_child) != len(mutation_evidence.records):
        raise ValueError("action_effect_mutation_child_duplicated")

    built: list[ActionEffectObservation] = []
    for mutation in mutation_evidence.records:
        if mutation.child_task_id not in run_task_ids or not mutation.comparison_available:
            continue
        parent = records_by_task.get(mutation.parent_task_id)
        child = records_by_task.get(mutation.child_task_id)
        if parent is None or child is None:
            raise ValueError("action_effect_mutation_result_missing")
        root_task_id = _lineage_root(
            parent.task_id,
            parent_by_child=parent_by_child,
            roots=roots,
        )
        if root_task_id is None:
            continue
        parent_sc = explicit_sc_by_task.get(parent.task_id)
        child_sc = explicit_sc_by_task.get(child.task_id)
        targets = _eligible_defect_checks(parent, parent_sc)
        if targets is None:
            if not quality_parent_eligible(parent, parent_sc):
                continue
            targets = (QUALITY_IMPROVEMENT,)
        for target in targets:
            built.append(
                ActionEffectObservation(
                    child_task_id=child.task_id,
                    target_name=target,
                    outcome=_classify_observation(
                        parent, child, mutation, target_name=target, explicit_sc=child_sc,
                    ),
                    parent_grade=parent.grade,
                    child_grade=child.grade,
                )
            )
    return tuple(built)


def _eligible_defect_checks(
    parent: LearningEvidenceRecord,
    explicit_sc: ExplicitSelfCorrelationEvidence | None = None,
) -> tuple[str, ...] | None:
    passed = set(parent.passed_checks)
    failed = set(parent.failed_checks)
    if (
        not parent.non_sc_check_set_complete
        or not SIGNAL_TARGET_CHECKS <= (passed | failed)
        or not signal_branch_is_safe(parent)
    ):
        return None
    defects = tuple(sorted(failed & SIGNAL_TARGET_CHECKS))
    if (not defects and STANDARD_NON_SC_CHECK_NAMES <= passed
            and explicit_sc is not None and explicit_sc.status == "FAIL"
            and explicit_sc.other_checks_passed is True
            and datetime.fromisoformat(explicit_sc.observed_at) >= datetime.fromisoformat(parent.finished_at)):
        return (_SELF_CORRELATION,)
    return defects or None


def _classify_observation(
    parent: LearningEvidenceRecord,
    child: LearningEvidenceRecord,
    mutation: MutationLearningEvidenceRecord,
    *,
    target_name: str,
    explicit_sc: ExplicitSelfCorrelationEvidence | None,
) -> str:
    if target_name == QUALITY_IMPROVEMENT:
        status = _quality_check_state(child, explicit_sc)
        return quality_progress(parent, child) if status == "passed" else status
    if target_name == _SELF_CORRELATION:
        if (explicit_sc is None
                or datetime.fromisoformat(explicit_sc.observed_at) < datetime.fromisoformat(child.finished_at)):
            return ACTION_EFFECT_UNRESOLVED
        if explicit_sc.other_checks_passed is False:
            return ACTION_EFFECT_CONFLICT
        if explicit_sc.status == "PENDING" or explicit_sc.other_checks_passed is None:
            return ACTION_EFFECT_UNRESOLVED
        if explicit_sc.status == "PASS" and explicit_sc.formal_check_state == "passed":
            return ACTION_EFFECT_SAFE_PROGRESS if _child_has_no_safety_regression(child, mutation) else ACTION_EFFECT_CONFLICT
        return ACTION_EFFECT_NO_PROGRESS if explicit_sc.status == "FAIL" else ACTION_EFFECT_UNRESOLVED
    progress = _target_progress(
        parent,
        child,
        mutation,
        target_name,
    )
    if progress == ACTION_EFFECT_UNRESOLVED:
        return ACTION_EFFECT_UNRESOLVED
    if progress == ACTION_EFFECT_CONFLICT:
        return ACTION_EFFECT_CONFLICT
    if progress == ACTION_EFFECT_NO_PROGRESS:
        return ACTION_EFFECT_NO_PROGRESS

    if not _child_has_no_safety_regression(child, mutation):
        return ACTION_EFFECT_CONFLICT
    sc_status = _effective_sc_status(child, explicit_sc)
    if sc_status == "failed":
        return ACTION_EFFECT_CONFLICT
    if sc_status != "passed":
        return ACTION_EFFECT_UNRESOLVED
    return ACTION_EFFECT_SAFE_PROGRESS


def quality_parent_eligible(
    record: LearningEvidenceRecord, explicit_sc: ExplicitSelfCorrelationEvidence | None,
) -> bool:
    return (quality_metrics_ready(record) and record.grade != "SPECTACULAR"
            and _quality_check_state(record, explicit_sc) == "passed")


def _quality_check_state(record, explicit_sc) -> str:
    if set(record.failed_checks) - {_SELF_CORRELATION}:
        return ACTION_EFFECT_CONFLICT
    if not quality_metrics_ready(record):
        return ACTION_EFFECT_UNRESOLVED
    if explicit_sc is not None:
        if datetime.fromisoformat(explicit_sc.observed_at) < datetime.fromisoformat(record.finished_at):
            return ACTION_EFFECT_UNRESOLVED
        if explicit_sc.other_checks_passed is False or explicit_sc.status == "FAIL":
            return ACTION_EFFECT_CONFLICT
        return ("passed" if explicit_sc.status == "PASS" and explicit_sc.formal_check_state == "passed"
                and explicit_sc.other_checks_passed is True else ACTION_EFFECT_UNRESOLVED)
    if _SELF_CORRELATION in record.failed_checks:
        return ACTION_EFFECT_CONFLICT
    return "passed" if _SELF_CORRELATION in record.passed_checks else ACTION_EFFECT_UNRESOLVED


def _target_progress(
    parent: LearningEvidenceRecord,
    child: LearningEvidenceRecord,
    mutation: MutationLearningEvidenceRecord,
    target_name: str,
) -> str:
    if (
        target_name in child.pending_checks
        or target_name in mutation.child_missing_checks
        or target_name
        not in (set(child.passed_checks) | set(child.failed_checks))
    ):
        return ACTION_EFFECT_UNRESOLVED

    if target_name in child.passed_checks:
        metric_delta_name = _METRIC_DELTA_BY_TARGET.get(target_name)
        if metric_delta_name is not None and not _positive_finite(
            getattr(mutation, metric_delta_name)
        ):
            return ACTION_EFFECT_CONFLICT
        return ACTION_EFFECT_SAFE_PROGRESS

    if target_name not in child.failed_checks:
        return ACTION_EFFECT_UNRESOLVED
    metric_delta_name = _METRIC_DELTA_BY_TARGET.get(target_name)
    if metric_delta_name is not None:
        delta = getattr(mutation, metric_delta_name)
        if not _finite_number(delta):
            return ACTION_EFFECT_UNRESOLVED
        return (
            ACTION_EFFECT_SAFE_PROGRESS
            if delta > 1e-12
            else ACTION_EFFECT_NO_PROGRESS
        )

    gap_comparison = _sub_universe_gap_improved(parent, child)
    if gap_comparison is None:
        return ACTION_EFFECT_UNRESOLVED
    return (
        ACTION_EFFECT_SAFE_PROGRESS
        if gap_comparison
        else ACTION_EFFECT_NO_PROGRESS
    )


def _child_has_no_safety_regression(
    child: LearningEvidenceRecord,
    mutation: MutationLearningEvidenceRecord,
) -> bool:
    return bool(
        signal_branch_is_safe(child)
        and not (set(mutation.introduced_failed_checks) - {_SELF_CORRELATION})
        and not (set(mutation.introduced_pending_checks) - {_SELF_CORRELATION})
        and not (set(mutation.child_missing_checks) - {_SELF_CORRELATION})
        and not mutation.child_unexpected_checks
        and mutation.child_non_sc_check_set_complete
    )


def _effective_sc_status(
    child: LearningEvidenceRecord,
    explicit_sc: ExplicitSelfCorrelationEvidence | None,
) -> str:
    if _SELF_CORRELATION in child.passed_checks:
        backtest_status = "passed"
    elif _SELF_CORRELATION in child.failed_checks:
        backtest_status = "failed"
    elif _SELF_CORRELATION in child.pending_checks:
        backtest_status = "pending"
    else:
        backtest_status = "missing"
    if explicit_sc is None:
        return backtest_status
    if explicit_sc.status == "PENDING":
        return "unresolved"
    if explicit_sc.status == "PASS" and explicit_sc.formal_check_state != "passed":
        return "unresolved"
    formal_status = {"PASS": "passed", "FAIL": "failed"}[explicit_sc.status]
    if backtest_status in {"passed", "failed"} and backtest_status != formal_status:
        return "conflict"
    return formal_status


def _sub_universe_gap_improved(
    parent: LearningEvidenceRecord,
    child: LearningEvidenceRecord,
) -> bool | None:
    parent_gap, parent_state = _failure_gap(parent, "LOW_SUB_UNIVERSE_SHARPE")
    child_gap, child_state = _failure_gap(child, "LOW_SUB_UNIVERSE_SHARPE")
    if parent_state != "available" or child_state != "available":
        return None
    assert parent_gap is not None and child_gap is not None
    return child_gap + 1e-12 < parent_gap


def _failure_gap(
    record: LearningEvidenceRecord,
    check_name: str,
) -> tuple[float | None, str]:
    check = next((item for item in record.checks if item.name == check_name), None)
    if check is None or check.status.strip().upper() != "FAIL":
        return None, "unavailable"
    return normalized_failure_gap(
        details_captured=record.check_details_captured,
        threshold=check.threshold,
        actual=check.actual,
    )


def _lineage_root(
    task_id: str,
    *,
    parent_by_child: dict[str, str],
    roots: frozenset[str],
) -> str | None:
    current = task_id
    visited: set[str] = set()
    seed_root: str | None = None
    while True:
        if current in visited:
            raise ValueError("action_effect_mutation_lineage_cycle")
        visited.add(current)
        if seed_root is None and current in roots:
            seed_root = current
        parent = parent_by_child.get(current)
        if parent is None:
            return seed_root
        current = parent


def _validated_roots(values: Iterable[str]) -> frozenset[str]:
    roots = tuple(values)
    if any(not isinstance(value, str) or not value.strip() for value in roots):
        raise ValueError("action_effect_seed_root_invalid")
    if len(set(roots)) != len(roots):
        raise ValueError("action_effect_seed_root_duplicated")
    return frozenset(roots)


def _self_correlations_by_task(
    values: Iterable[ExplicitSelfCorrelationEvidence],
) -> dict[str, ExplicitSelfCorrelationEvidence]:
    built: dict[str, ExplicitSelfCorrelationEvidence] = {}
    for value in values:
        if (
            not isinstance(value, ExplicitSelfCorrelationEvidence)
            or not isinstance(value.task_id, str)
            or not value.task_id.strip()
            or value.status not in {"PASS", "FAIL", "PENDING"}
            or value.formal_check_state not in {"passed", "failed", "pending"}
            or (value.status == "FAIL" and value.formal_check_state != "failed")
        ):
            raise ValueError("action_effect_self_correlation_invalid")
        _timestamp(value.observed_at, "action_effect_self_correlation_invalid")
        if value.task_id in built:
            raise ValueError("action_effect_self_correlation_duplicated")
        built[value.task_id] = value
    return built


def _finite_number(value: object) -> bool:
    return bool(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _positive_finite(value: object) -> bool:
    return _finite_number(value) and value > 1e-12


def _timestamp(value: object, error: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(error)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(error) from exc
    if parsed.utcoffset() is None:
        raise ValueError(error)
    return parsed
