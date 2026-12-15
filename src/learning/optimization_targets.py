from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Iterable

from learning.evidence import (
    LearningEvidenceSet,
    MutationLearningEvidenceSet,
)
from learning.seeds import SIGNAL_TARGET_CHECKS
from learning.self_correlation import SelfCorrelationReference
from learning.quality import QUALITY_IMPROVEMENT


@dataclass(frozen=True, slots=True)
class OptimizationActionEvidence:
    action: str
    comparable_count: int


@dataclass(frozen=True, slots=True)
class OptimizationTarget:
    check_name: str | None
    details_captured: bool
    threshold: float | None
    actual: float | None
    platform_date: str | None
    normalized_gap: float | None
    gap_state: str
    actions: tuple[OptimizationActionEvidence, ...]
    objective: str | None = None

    @property
    def name(self) -> str:
        return self.objective if self.objective is not None else self.check_name


@dataclass(frozen=True, slots=True)
class ParentOptimizationTargets:
    parent_task_id: str
    account_scope: str
    settings_key: str
    targets: tuple[OptimizationTarget, ...]


@dataclass(frozen=True, slots=True)
class ParentOptimizationTargetSet:
    records: tuple[ParentOptimizationTargets, ...]


def include_quality_targets(
    targets: ParentOptimizationTargetSet, eligible_parent_ids: frozenset[str],
) -> ParentOptimizationTargetSet:
    """Add a research objective without inventing a failed platform check."""
    return ParentOptimizationTargetSet(tuple(
        replace(record, targets=(OptimizationTarget(
            check_name=None, details_captured=True, threshold=None, actual=None, platform_date=None,
            normalized_gap=None, gap_state="quality_objective", actions=(), objective=QUALITY_IMPROVEMENT,
        ),)) if record.parent_task_id in eligible_parent_ids and not record.targets else record
        for record in targets.records
    ))


def include_self_correlation_targets(
    targets: ParentOptimizationTargetSet, evidence: LearningEvidenceSet,
    references: tuple[SelfCorrelationReference, ...],
) -> ParentOptimizationTargetSet:
    """SC is a separate research target; quality stage and submission gates stay intact."""
    parents = {record.task_id: record for record in evidence.records}
    conflicts = {ref.parent_task_id: ref for ref in references if ref.correlation is not None}
    records = []
    for record in targets.records:
        ref = conflicts.get(record.parent_task_id)
        if ref is not None:
            actual = parents[record.parent_task_id].sharpe
            required = ref.required_sharpe
            target = OptimizationTarget(
                "SELF_CORRELATION", True, required, actual, None,
                max(0.0, required - actual) / required if required else None,
                "available" if required else "platform_values_missing", (),
            )
            record = replace(record, targets=(*record.targets, target))
        records.append(record)
    return ParentOptimizationTargetSet(tuple(records))


def build_parent_optimization_targets(
    evidence: LearningEvidenceSet,
    mutation_evidence: MutationLearningEvidenceSet,
    parent_task_ids: Iterable[str],
) -> ParentOptimizationTargetSet:
    if not isinstance(evidence, LearningEvidenceSet):
        raise ValueError("optimization_learning_evidence_invalid")
    if not isinstance(mutation_evidence, MutationLearningEvidenceSet):
        raise ValueError("optimization_mutation_evidence_invalid")
    parent_ids = tuple(parent_task_ids)
    if any(not isinstance(value, str) or not value.strip() for value in parent_ids):
        raise ValueError("optimization_parent_id_invalid")
    if len(set(parent_ids)) != len(parent_ids):
        raise ValueError("optimization_parent_duplicated")

    records_by_task = {record.task_id: record for record in evidence.records}
    # Rotation uses direct attempts under the same account and settings.
    counts_by_parent: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for record in mutation_evidence.records:
        if record.comparison_available:
            counts_by_parent[record.parent_task_id][record.action] += 1

    built: list[ParentOptimizationTargets] = []
    for parent_task_id in sorted(parent_ids):
        parent = records_by_task.get(parent_task_id)
        if parent is None:
            raise ValueError("optimization_parent_result_missing")
        checks_by_name = {check.name: check for check in parent.checks}
        target_names = tuple(sorted(set(parent.failed_checks) & SIGNAL_TARGET_CHECKS))
        actions = tuple(
            OptimizationActionEvidence(action, count)
            for action, count in sorted(counts_by_parent[parent_task_id].items())
        )
        targets: list[OptimizationTarget] = []
        for check_name in target_names:
            check = checks_by_name.get(check_name)
            if check is None or check.status.strip().upper() != "FAIL":
                raise ValueError("optimization_parent_check_mismatch")
            threshold = check.threshold if parent.check_details_captured else None
            actual = check.actual if parent.check_details_captured else None
            platform_date = (
                check.platform_date if parent.check_details_captured else None
            )
            normalized_gap, gap_state = normalized_failure_gap(
                details_captured=parent.check_details_captured,
                threshold=threshold,
                actual=actual,
            )
            targets.append(
                OptimizationTarget(
                    check_name=check_name,
                    details_captured=parent.check_details_captured,
                    threshold=threshold,
                    actual=actual,
                    platform_date=platform_date,
                    normalized_gap=normalized_gap,
                    gap_state=gap_state,
                    actions=actions,
                )
            )
        built.append(
            ParentOptimizationTargets(
                parent_task_id=parent.task_id,
                account_scope=parent.account_scope,
                settings_key=parent.settings_key,
                targets=tuple(targets),
            )
        )
    return ParentOptimizationTargetSet(records=tuple(built))


def normalized_failure_gap(
    *,
    details_captured: bool,
    threshold: float | None,
    actual: float | None,
) -> tuple[float | None, str]:
    if not details_captured:
        return None, "historical_not_captured"
    if threshold is None or actual is None:
        return None, "platform_values_missing"
    if threshold == 0:
        return None, "threshold_zero"
    gap = threshold - actual
    if gap <= 0:
        return None, "status_value_conflict"
    return gap / abs(threshold), "available"
