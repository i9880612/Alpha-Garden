from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from learning.action_effects import (
    ACTION_EFFECT_CONFLICT,
    ACTION_EFFECT_SAFE_PROGRESS,
    ACTION_EFFECT_UNRESOLVED,
    ExplicitSelfCorrelationEvidence,
    build_action_observations,
)
from learning.evidence import (
    LearningEvidenceRecord,
    LearningEvidenceSet,
    build_mutation_learning_evidence,
)
from persistence.backtests import BacktestCheckRecord, BacktestMutationRecord
from worldquant.backtests import STANDARD_REGULAR_CHECK_NAMES


class DefectActionEffectTests(unittest.TestCase):
    def test_sc_progress_requires_a_full_pass_and_excludes_other_runs(self):
        cases = (
            ("repaired", "PASS", "passed", True, "safe_progress"),
            ("still_blocked", "FAIL", "failed", True, "no_progress"),
            ("read_error", "PENDING", "pending", None, "unresolved"),
            ("quality_regression", "PASS", "failed", False, "conflict"),
            ("quality_regression_pending_sc", "PENDING", "failed", False, "conflict"),
            ("missing_checks", "FAIL", "failed", None, "unresolved"),
        )
        root = self._record("root", defects=(), fitness=1.2, sharpe=1.8)
        records = [root]
        checks = [ExplicitSelfCorrelationEvidence(
            "root", "FAIL", "failed", "2026-09-01T00:00:00+00:00", other_checks_passed=True,
        )]
        mutations = []
        for child, status, state, other, _ in (*cases, ("prior-run", "PASS", "passed", True, "safe_progress")):
            records.append(self._record(child, defects=(), fitness=1.1, sharpe=1.9))
            mutations.append(BacktestMutationRecord(child, "root", "swap", "formula", "root", child))
            checks.append(ExplicitSelfCorrelationEvidence(
                child, status, state, "2026-09-01T01:00:00+00:00", other_checks_passed=other,
            ))
        evidence = LearningEvidenceSet(tuple(records), ())
        result = build_action_observations(
            evidence, build_mutation_learning_evidence(evidence, tuple(mutations)),
            seed_root_task_ids=("root",), run_task_ids=frozenset(row[0] for row in cases),
            explicit_self_correlations=checks,
        )
        self.assertEqual({item.child_task_id: item.outcome for item in result},
                         {row[0]: row[-1] for row in cases})

    def test_direction_seed_counts_later_repairs_without_counting_the_reversal(self):
        negative = self._record(
            "negative", defects=("LOW_FITNESS", "LOW_SHARPE"), fitness=-1.1, sharpe=-1.4
        )
        seed = self._record(
            "positive", defects=("LOW_FITNESS",), fitness=0.8, sharpe=1.4
        )
        child = self._record(
            "repair", defects=("LOW_FITNESS",), fitness=0.9, sharpe=1.4
        )
        evidence = LearningEvidenceSet(records=(negative, seed, child), settings=())
        mutations = (
            BacktestMutationRecord(
                child_task_id="positive",
                parent_task_id="negative",
                action="direction_reversal",
                location="formula",
                before="negative",
                after="positive",
            ),
            BacktestMutationRecord(
                child_task_id="repair",
                parent_task_id="positive",
                action="distribution_stabilization",
                location="formula",
                before="positive",
                after="repair",
            ),
        )
        observations = build_action_observations(
            evidence, build_mutation_learning_evidence(evidence, mutations),
            seed_root_task_ids=("positive",), explicit_self_correlations=(),
            run_task_ids=frozenset({"positive", "repair"}),
        )
        self.assertEqual([(item.child_task_id, item.outcome) for item in observations],
                         [("repair", ACTION_EFFECT_UNRESOLVED)])

    def test_formal_self_correlation_resolves_only_the_matching_child(
        self,
    ) -> None:
        parent = self._record("root", defects=("LOW_FITNESS",), fitness=0.8, sharpe=1.1)
        statuses = (("safe", "PASS", "passed"), ("conflict", "FAIL", "failed"),
                    ("other", "PASS", "failed"), ("pending", "PENDING", "pending"))
        children = [self._record(key, defects=parent.failed_checks, fitness=0.9, sharpe=1.1)
                    for key in ("safe", "conflict", "other", "pending", "missing")]
        evidence = LearningEvidenceSet((parent, *children), ())
        mutations = tuple(BacktestMutationRecord(c.task_id, "root", "swap", "field", "a", "b")
                          for c in children)
        result = build_action_observations(
            evidence, build_mutation_learning_evidence(evidence, mutations),
            seed_root_task_ids=("root",), run_task_ids=frozenset(c.task_id for c in children),
            explicit_self_correlations=tuple(
                ExplicitSelfCorrelationEvidence(child, status, state, "2026-09-01T00:00:00+00:00")
                for child, status, state in statuses
            ),
        )
        self.assertEqual({item.child_task_id: item.outcome for item in result}, {
            "safe": ACTION_EFFECT_SAFE_PROGRESS, "conflict": ACTION_EFFECT_CONFLICT,
            "missing": ACTION_EFFECT_UNRESOLVED, "pending": ACTION_EFFECT_UNRESOLVED,
            "other": ACTION_EFFECT_UNRESOLVED,
        })

    def test_missing_low_sub_universe_gap_stays_unresolved(self) -> None:
        records = tuple(self._record(task, defects=("LOW_SUB_UNIVERSE_SHARPE",),
                                     fitness=1.1, sharpe=1.4, capture_low_sub_gap=False)
                        for task in ("parent", "child"))
        evidence = LearningEvidenceSet(records, ())
        mutation = BacktestMutationRecord("child", "parent", "swap", "field", "a", "b")
        observations = build_action_observations(
            evidence, build_mutation_learning_evidence(evidence, (mutation,)),
            seed_root_task_ids=("parent",), run_task_ids=frozenset({"child"}),
            explicit_self_correlations=(ExplicitSelfCorrelationEvidence(
                "child", "PASS", "passed", "2026-09-01T00:00:00+00:00",
            ),),
        )
        self.assertEqual(observations[0].outcome, ACTION_EFFECT_UNRESOLVED)

    @staticmethod
    def _record(
        task_id: str,
        *,
        defects: tuple[str, ...],
        fitness: float,
        sharpe: float,
        capture_low_sub_gap: bool = True,
        low_sub_actual: float = 0.20,
        account_scope: str = "group-account",
        settings_key: str = "settings-a",
    ) -> LearningEvidenceRecord:
        statuses = {name: "PASS" for name in STANDARD_REGULAR_CHECK_NAMES}
        statuses.update({name: "FAIL" for name in defects})
        statuses["SELF_CORRELATION"] = "PENDING"
        checks = tuple(
            BacktestCheckRecord(
                name=name,
                status=status,
                threshold=(
                    0.36
                    if name == "LOW_SUB_UNIVERSE_SHARPE"
                    and capture_low_sub_gap
                    else None
                ),
                actual=(
                    low_sub_actual
                    if name == "LOW_SUB_UNIVERSE_SHARPE"
                    and capture_low_sub_gap
                    else None
                ),
                platform_date="2026-09-01" if capture_low_sub_gap else None,
            )
            for name, status in sorted(statuses.items())
        )
        passed = tuple(sorted(name for name, status in statuses.items() if status == "PASS"))
        failed = tuple(sorted(name for name, status in statuses.items() if status == "FAIL"))
        pending = tuple(
            sorted(name for name, status in statuses.items() if status == "PENDING")
        )
        return LearningEvidenceRecord(
            task_id=task_id,
            account_scope=account_scope,
            formula=task_id,
            formula_fingerprint=f"fingerprint-{task_id}",
            settings_key=settings_key,
            finished_at="2026-08-31T00:00:00+00:00",
            check_details_captured=capture_low_sub_gap,
            checks=checks,
            outcome="failed",
            passed_checks=passed,
            failed_checks=failed,
            failure_categories=("signal_quality",),
            pending_checks=pending,
            missing_checks=(),
            unexpected_checks=(),
            check_set_complete=True,
            non_sc_check_set_complete=True,
            sharpe=sharpe,
            fitness=fitness,
            turnover=0.08,
            returns=0.02,
            drawdown=0.10,
            margin=0.0002,
            book_size=None,
            pnl=None,
        )


if __name__ == "__main__":
    unittest.main()
