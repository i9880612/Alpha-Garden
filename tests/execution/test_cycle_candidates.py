from __future__ import annotations

# ruff: noqa: E402

import json
import sys
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from execution.cycle_candidates import (
    CandidateSelectionShortfall,
    ExplorationAttemptBudgetExhausted,
    ImprovementCandidatePool,
    ImprovementPoolCandidate,
    build_cycle_candidates,
    build_improvement_candidate_pools,
)
from execution.generation import (
    BatchShortfall,
    ExclusionCount,
    ExplorationBatch,
    ExplorationCandidate,
)
from generation.candidate import (
    CandidateChange,
    exploration_candidate,
    mutation_candidate,
)
from generation.catalog import (
    CatalogContext,
    FieldDefinition,
    GenerationCatalog,
    OperatorDefinition,
    OperatorParameter,
    WindowDefinition,
)
from generation.field_profiles import FieldProfile, FieldProfileSet
from generation.parser import parse_formula
from generation.polishing import SINGLE_WINDOW_MUTATION
from generation.internal_edits import (
    INTERNAL_EDIT_FAMILIES,
    INTERNAL_FIELD_REPLACEMENT,
    INTERNAL_LAYER_REMOVAL,
    INTERNAL_OPERATOR_REPLACEMENT,
)
from generation.self_correlation import (
    SELF_CORRELATION_INTERNAL_FAMILIES,
    SELF_CORRELATION_LIGHT_FAMILIES,
)
from learning.self_correlation import SelfCorrelationReference
from generation.transformations import (
    COMPLEMENTARY_SIGNAL_REFRAME,
    GROUP_RELATIVE_REFRAME,
    STRUCTURAL_TRANSFORMATION_FAMILIES,
    TEMPORAL_CHANGE_REFRAME,
    TEMPORAL_PERSISTENCE_REFRAME,
    iter_transformation_leaves,
)
from learning.optimization_targets import OptimizationTarget
from learning.quality_proximity import (
    LOCAL_POLISHING_STAGE,
    QUALIFIED_EVOLUTION_STAGE,
    STRUCTURAL_EVOLUTION_STAGE,
    ParentImprovementStage,
    ParentImprovementStageSet,
)
from persistence.backtests import (
    BacktestCheckRecord,
    BacktestMutationRecord,
    BacktestResultRecord,
    BacktestSnapshot,
    BacktestTaskRecord,
)
from persistence.run_diagnostics import (
    CandidatePlanningDiagnostic,
    CandidatePlanningExclusionCount,
)
from selection.allocations import (
    BacktestSourceAllocation,
    SignalImprovementAllocation,
)
from selection.settings import (
    BacktestSettingsPolicy,
    CategoryNeutralization,
)
from worldquant.backtests import BacktestSettings


class ImprovementCandidatePoolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = GenerationCatalog(
            context=CatalogContext("EQUITY", "USA", "TOP3000", 1),
            fields=(self._field("close"), self._field("open")),
            operators=(
                self._operator(
                    "rank",
                    ("cross_sectional_normalization",),
                    OperatorParameter("x", "expr"),
                ),
                self._operator(
                    "zscore",
                    ("cross_sectional_normalization",),
                    OperatorParameter("x", "expr"),
                ),
                self._operator(
                    "ts_delta",
                    ("time_series_change",),
                    OperatorParameter("x", "expr"),
                    OperatorParameter("d", "window"),
                ),
                self._operator(
                    "ts_mean",
                    ("time_series_smoothing",),
                    OperatorParameter("x", "expr"),
                    OperatorParameter("d", "window"),
                ),
            ),
            windows=(
                WindowDefinition(5, "week"),
                WindowDefinition(22, "month"),
            ),
        )
        self.settings = BacktestSettings(
            instrument_type="EQUITY",
            region="USA",
            universe="TOP3000",
            delay=1,
            decay=4,
            neutralization="SECTOR",
            truncation=0.08,
            pasteurization="ON",
            unit_handling="VERIFY",
            nan_handling="OFF",
            language="FASTEXPR",
            visualization=False,
            max_trade="OFF",
            max_position="OFF",
        )
        self.settings_json = self._settings_json(self.settings)
        self.policy = BacktestSettingsPolicy(
            instrument_type="EQUITY",
            region="USA",
            universe="TOP3000",
            delay=1,
            decay=4,
            default_neutralization="SECTOR",
            root_group_neutralization="NONE",
            category_neutralizations=(CategoryNeutralization("sample", "SECTOR"),),
            default_truncation=0.08,
            tail_risk_truncation=0.05,
            pasteurization="ON",
            unit_handling="VERIFY",
            nan_handling="OFF",
            language="FASTEXPR",
            visualization=False,
            max_trade="OFF",
            max_position="OFF",
        )
        self.parent = self._parent_snapshot(
            "parent-a",
            "rank(close)",
        )

    def test_completed_and_failed_requests_are_consumed(self) -> None:
        baseline = self._pool()
        self.assertTrue(baseline.candidates)
        leaf = baseline.candidates[0]

        for status in ("completed", "failed"):
            with self.subTest(status=status):
                reserved = self._reserved_task(leaf, status=status)
                pool = self._pool(reserved_tasks=(reserved,))

                self.assertEqual(pool.consumed_request_count, 1)
                self.assertEqual(pool.blocked_request_count, 0)
                self.assertEqual(
                    pool.attempted_request_count,
                    1 if status == "completed" else 0,
                )
                self.assertEqual(
                    len(pool.candidates),
                    len(baseline.candidates) - 1,
                )
                self.assertNotIn(
                    leaf.leaf_id,
                    {item.leaf_id for item in pool.candidates},
                )

    def test_active_requests_are_blocked(self) -> None:
        baseline = self._pool()
        leaf = baseline.candidates[0]

        for status in ("created", "pending", "submission_unknown"):
            with self.subTest(status=status):
                reserved = self._reserved_task(leaf, status=status)
                pool = self._pool(reserved_tasks=(reserved,))

                self.assertEqual(pool.blocked_request_count, 1)
                self.assertEqual(pool.consumed_request_count, 0)
                self.assertEqual(
                    pool.attempted_request_count,
                    0 if status == "created" else 1,
                )
                self.assertEqual(
                    len(pool.candidates),
                    len(baseline.candidates) - 1,
                )
                self.assertNotIn(
                    leaf.leaf_id,
                    {item.leaf_id for item in pool.candidates},
                )

    def test_only_unsent_cancellation_releases_candidate_and_cannot_hide_new_attempt(self):
        leaf = self._pool().candidates[0]
        cancelled = replace(self._reserved_task(leaf, status="failed"),
                            failure_code="automated_run_stopped_before_submission")
        pool = self._pool(reserved_tasks=(cancelled,))
        self.assertIn(leaf.leaf_id, {c.leaf_id for c in pool.candidates})
        active = replace(self._reserved_task(leaf, status="pending"), task_id="retried-task")
        for history in ((active, cancelled), (cancelled, active)):
            pool = self._pool(reserved_tasks=history)
            self.assertNotIn(leaf.leaf_id, {c.leaf_id for c in pool.candidates})
            self.assertEqual(pool.blocked_request_count, 1)

    def test_explicitly_excluded_formula_is_consumed(self) -> None:
        baseline = self._pool()
        leaf = baseline.candidates[0]

        pool = self._pool(
            excluded_formula_fingerprints=frozenset(
                {leaf.candidate.fingerprint}
            ),
        )

        self.assertEqual(pool.consumed_request_count, 1)
        self.assertEqual(pool.blocked_request_count, 0)
        self.assertEqual(pool.attempted_request_count, 0)
        self.assertEqual(len(pool.candidates), len(baseline.candidates) - 1)
        self.assertNotIn(
            leaf.leaf_id,
            {item.leaf_id for item in pool.candidates},
        )

    def test_failed_request_counts_only_after_platform_attempt_started(self) -> None:
        baseline = self._pool()
        leaf = baseline.candidates[0]
        failed_before_submission = self._reserved_task(leaf, status="failed")
        failed_after_submission = replace(
            failed_before_submission,
            submission_started_at="2026-09-01T00:01:00+00:00",
        )

        before_pool = self._pool(reserved_tasks=(failed_before_submission,))
        after_pool = self._pool(reserved_tasks=(failed_after_submission,))

        self.assertEqual(before_pool.consumed_request_count, 1)
        self.assertEqual(before_pool.attempted_request_count, 0)
        self.assertEqual(after_pool.consumed_request_count, 1)
        self.assertEqual(after_pool.attempted_request_count, 1)

    def test_same_formula_under_different_settings_does_not_block(self) -> None:
        baseline = self._pool()
        leaf = baseline.candidates[0]
        other_settings = replace(self.settings, neutralization="NONE")
        reserved = self._reserved_task(
            leaf,
            status="completed",
            settings_json=self._settings_json(other_settings),
        )

        pool = self._pool(reserved_tasks=(reserved,))

        self.assertEqual(pool.candidates, baseline.candidates)
        self.assertEqual(pool.blocked_request_count, 0)
        self.assertEqual(pool.consumed_request_count, 0)

    def test_same_formula_under_different_account_does_not_block(self) -> None:
        baseline = self._pool()
        leaf = baseline.candidates[0]
        reserved = self._reserved_task(
            leaf,
            status="completed",
            account_scope="other-account",
        )

        pool = self._pool(reserved_tasks=(reserved,))

        self.assertEqual(pool.candidates, baseline.candidates)
        self.assertEqual(pool.blocked_request_count, 0)
        self.assertEqual(pool.consumed_request_count, 0)

    def test_shared_request_is_claimed_by_one_stable_parent(self) -> None:
        parents = {
            "parent-z": self._parent_snapshot("parent-z", "rank(close)"),
            "parent-a": self._parent_snapshot("parent-a", "rank(open)"),
        }
        shared_leaf = next(
            iter_transformation_leaves(
                parse_formula("rank(close)").expression,
                self.catalog,
                families=(TEMPORAL_PERSISTENCE_REFRAME,),
            )
        )

        with patch(
            "execution.cycle_candidates.iter_transformation_leaves",
            return_value=(shared_leaf,),
        ):
            reversed_input = self._pools(
                eligible_parent_task_ids=("parent-z", "parent-a"),
                completed_by_task_id=parents,
            )
            forward_input = self._pools(
                eligible_parent_task_ids=("parent-a", "parent-z"),
                completed_by_task_id=parents,
            )

        expected = (("parent-a", 1), ("parent-z", 0))
        self.assertEqual(
            tuple(
                (
                    pool.parent_task_id,
                    sum(
                        c.candidate.fingerprint == shared_leaf.formula_fingerprint
                        for c in pool.candidates
                    ),
                )
                for pool in reversed_input
            ),
            expected,
        )
        self.assertEqual(
            tuple(
                (
                    pool.parent_task_id,
                    sum(
                        c.candidate.fingerprint == shared_leaf.formula_fingerprint
                        for c in pool.candidates
                    ),
                )
                for pool in forward_input
            ),
            expected,
        )

    def test_cycle_uses_allocated_families_without_reusing_a_leaf(self) -> None:
        pool = ImprovementCandidatePool(
            parent_task_id=self.parent.task.task_id,
            stage=STRUCTURAL_EVOLUTION_STAGE,
            settings=self.settings,
            candidates=(
                self._pool_candidate(
                    "rank(ts_delta(rank(close),5))",
                    TEMPORAL_CHANGE_REFRAME,
                ),
                self._pool_candidate(
                    "rank(ts_delta(rank(close),22))",
                    TEMPORAL_CHANGE_REFRAME,
                ),
                self._pool_candidate(
                    "rank(ts_mean(rank(close),5))",
                    TEMPORAL_PERSISTENCE_REFRAME,
                ),
            ),
            family_usage=(),
        )
        target = OptimizationTarget(
            check_name="LOW_FITNESS",
            details_captured=True,
            threshold=1.0,
            actual=0.8,
            platform_date="2026-09-01",
            normalized_gap=0.2,
            gap_state="available",
            actions=(),
        )
        persistence = SignalImprovementAllocation(
            root_task_id="root-a",
            parent_task_id=self.parent.task.task_id,
            stage=STRUCTURAL_EVOLUTION_STAGE,
            sc_risk_state="acceptable",
            target=target,
            candidate_family=TEMPORAL_PERSISTENCE_REFRAME,
        )
        change = SignalImprovementAllocation(
            root_task_id="root-a",
            parent_task_id=self.parent.task.task_id,
            stage=STRUCTURAL_EVOLUTION_STAGE,
            sc_risk_state="acceptable",
            target=target,
            candidate_family=TEMPORAL_CHANGE_REFRAME,
        )
        allocation = BacktestSourceAllocation(
            requested_count=3,
            minimum_exploration_count=1,
            exploration_count=1,
            structural_evolution_count=2,
            local_polishing_count=0,
            signal_improvements=(persistence, change),
            reason="signal_improvement_attempts",
        )
        exploration = exploration_candidate(parse_formula("rank(open)").expression)
        exploration_batch = ExplorationBatch(
            candidates=(ExplorationCandidate(exploration, seed=0),),
            attempted_seed_count=1,
            exclusions=(),
            shortfall=None,
        )

        with patch(
            "execution.cycle_candidates.generate_exploration_batch",
            return_value=exploration_batch,
        ):
            plan = build_cycle_candidates(
                self.catalog,
                self.policy,
                cycle_number=1,
                requested_generation_count=3,
                requested_backtest_count=3,
                exploration_seed_attempt_multiplier=4,
                source_allocation=allocation,
                improvement_pools=(pool,),
                exploration_field_candidates=("close", "open"),
                group_candidates=(),
                existing_formulas=(),
                seed_start=0,
            )

        evolved = plan.candidates[: allocation.improvement_count]
        self.assertEqual(
            plan.structural_evolution_backtest_count,
            allocation.structural_evolution_count,
        )
        self.assertEqual(plan.local_polishing_backtest_count, 0)
        self.assertEqual(plan.exploration_backtest_count, 1)
        self.assertEqual(len(plan.candidates), allocation.requested_count)
        self.assertEqual(
            tuple(item.candidate.change.action for item in evolved),
            (TEMPORAL_PERSISTENCE_REFRAME, TEMPORAL_CHANGE_REFRAME),
        )
        self.assertEqual(
            len({item.candidate.fingerprint for item in evolved}),
            allocation.improvement_count,
        )

    def test_selection_rejection_shortfall_has_its_own_stop_type(self) -> None:
        allocation = BacktestSourceAllocation(
            requested_count=1,
            minimum_exploration_count=1,
            exploration_count=1,
            structural_evolution_count=0,
            local_polishing_count=0,
            signal_improvements=(),
            reason="exploration_reserve_uses_full_batch",
        )
        rejected = exploration_candidate(parse_formula("close/open").expression)
        exploration_batch = ExplorationBatch(
            candidates=(ExplorationCandidate(rejected, seed=0),),
            attempted_seed_count=1,
            exclusions=(),
            shortfall=None,
        )

        with (
            patch(
                "execution.cycle_candidates.generate_exploration_batch",
                return_value=exploration_batch,
            ),
            self.assertRaisesRegex(
                CandidateSelectionShortfall,
                "automated_cycle_selection_shortfall:1",
            ) as raised,
        ):
            build_cycle_candidates(
                self.catalog,
                self.policy,
                cycle_number=1,
                requested_generation_count=1,
                requested_backtest_count=1,
                exploration_seed_attempt_multiplier=4,
                source_allocation=allocation,
                improvement_pools=(),
                exploration_field_candidates=("close", "open"),
                group_candidates=(),
                existing_formulas=(),
                seed_start=0,
            )

        self.assertEqual(
            raised.exception.diagnostic,
            CandidatePlanningDiagnostic(
                cycle_number=1,
                exploration_generation_target_count=1,
                exploration_backtest_target_count=1,
                seed_attempt_limit=4,
                attempted_seed_count=1,
                generated_candidate_count=1,
                selected_candidate_count=0,
                generation_exclusions=(),
                selection_rejections=(
                    CandidatePlanningExclusionCount("uncontrolled_tail", 1),
                ),
            ),
        )

    def test_frozen_multiplier_sets_attempt_limit_and_generation_diagnostic(
        self,
    ) -> None:
        allocation = BacktestSourceAllocation(
            requested_count=1,
            minimum_exploration_count=1,
            exploration_count=1,
            structural_evolution_count=0,
            local_polishing_count=0,
            signal_improvements=(),
            reason="exploration_reserve_uses_full_batch",
        )
        shortfall = ExplorationBatch(
            candidates=(),
            attempted_seed_count=6,
            exclusions=(ExclusionCount("test_rejection", 6),),
            shortfall=BatchShortfall(missing_count=2),
        )

        with (
            patch(
                "execution.cycle_candidates.generate_exploration_batch",
                return_value=shortfall,
            ) as generate,
            self.assertRaisesRegex(
                ExplorationAttemptBudgetExhausted,
                "automated_cycle_generation_shortfall:2",
            ) as raised,
        ):
            build_cycle_candidates(
                self.catalog,
                self.policy,
                cycle_number=2,
                requested_generation_count=2,
                requested_backtest_count=1,
                exploration_seed_attempt_multiplier=3,
                source_allocation=allocation,
                improvement_pools=(),
                exploration_field_candidates=("close", "open"),
                group_candidates=(),
                existing_formulas=(),
                seed_start=10,
            )

        self.assertEqual(generate.call_args.kwargs["seeds"], tuple(range(10, 16)))
        self.assertEqual(
            raised.exception.diagnostic,
            CandidatePlanningDiagnostic(
                cycle_number=2,
                exploration_generation_target_count=2,
                exploration_backtest_target_count=1,
                seed_attempt_limit=6,
                attempted_seed_count=6,
                generated_candidate_count=0,
                selected_candidate_count=None,
                generation_exclusions=(
                    CandidatePlanningExclusionCount("test_rejection", 6),
                ),
                selection_rejections=(),
            ),
        )

    def test_local_polishing_pool_uses_single_window_mutation(self) -> None:
        parent = self._parent_snapshot(
            "parent-polish",
            "rank(ts_delta(close,5))",
        )
        pool = self._pools(
            eligible_parent_task_ids=(parent.task.task_id,),
            completed_by_task_id={parent.task.task_id: parent},
            stage=LOCAL_POLISHING_STAGE,
        )[0]

        self.assertEqual(pool.stage, LOCAL_POLISHING_STAGE)
        self.assertTrue(
            any(c.family in INTERNAL_EDIT_FAMILIES for c in pool.candidates)
        )
        self.assertTrue(
            all(
                c.family in (SINGLE_WINDOW_MUTATION, *INTERNAL_EDIT_FAMILIES)
                for c in pool.candidates
            )
        )
        self.assertEqual(
            pool.candidates[0].candidate.formula,
            "rank(ts_delta(close,22))",
        )
        self.assertEqual(
            pool.candidates[0].candidate.change.action,
            SINGLE_WINDOW_MUTATION,
        )

    def test_local_pool_accepts_only_proven_inherited_tail_structure(self) -> None:
        parent = self._parent_snapshot(
            "parent-polish-tail",
            "ts_delta(close / open,5)",
        )

        pool = self._pools(
            eligible_parent_task_ids=(parent.task.task_id,),
            completed_by_task_id={parent.task.task_id: parent},
            stage=LOCAL_POLISHING_STAGE,
        )[0]

        self.assertEqual(len(pool.candidates), 1)
        self.assertEqual(
            pool.candidates[0].candidate.formula,
            "ts_delta(close/open,22)",
        )

    def _window_plan(self, pool, slots=1, *, direction=()):
        requests = (SignalImprovementAllocation(
            root_task_id="root", parent_task_id=pool.parent_task_id, stage=pool.stage,
            sc_risk_state="acceptable", target=None, candidate_family=SINGLE_WINDOW_MUTATION,
        ),) * slots
        total = slots + len(direction)
        allocation = BacktestSourceAllocation(
            requested_count=total, minimum_exploration_count=0, exploration_count=0,
            structural_evolution_count=0, local_polishing_count=slots if pool.stage == LOCAL_POLISHING_STAGE else 0,
            signal_improvements=requests, direction_validation_count=len(direction), reason="signal_improvement_attempts",
        )
        return build_cycle_candidates(
            self.catalog, self.policy, cycle_number=1, requested_generation_count=total,
            requested_backtest_count=total, exploration_seed_attempt_multiplier=4, seed_start=0,
            source_allocation=allocation, improvement_pools=(pool,), direction_candidates=direction,
            exploration_field_candidates=("close", "open"), group_candidates=(), existing_formulas=(),
        ).candidates

    def test_window_slots_alternate_across_runs_and_do_not_expand_capacity(self):
        self.catalog = replace(self.catalog, windows=tuple(WindowDefinition(n, str(n)) for n in (5, 22, 66, 120)))
        parent = self._parent_snapshot("window-parent", "rank(ts_mean(close,22))")
        parent = replace(parent, result=replace(parent.result, grade="EXCELLENT"))
        key = parent.task.task_id

        def plan(history=(), parent_id=key):
            return self._pools(
                eligible_parent_task_ids=(key,), completed_by_task_id={key: parent},
                stage=QUALIFIED_EVOLUTION_STAGE, reserved_tasks=history,
                mutations=tuple(BacktestMutationRecord(
                    task.task_id, parent_id, SINGLE_WINDOW_MUTATION, "formula.arguments[0].arguments[1]",
                    "22", task.formula.split(",")[-1].rstrip(")")) for task in history),
            )[0]

        initial = plan()
        self.assertEqual(sum(x.family == SINGLE_WINDOW_MUTATION for x in initial.candidates), 3)
        first, second = self._window_plan(initial, 2)
        self.assertEqual(self._window_plan(initial), (first,))
        self.assertEqual({x.quality_root_task_id for x in (first, second)}, {"root"})
        self.assertEqual({x.settings for x in (first, second)}, {self.settings})
        self.assertEqual({x.candidate.parent_task_id for x in (first, second)}, {key})
        near = {"20", "24"}
        self.assertEqual(sum(x.candidate.change.after in near for x in (first, second)), 1)
        child = self._task_record(
            task_id="tried", formula=first.candidate.formula, formula_fingerprint=first.candidate.fingerprint,
            account_scope=parent.task.account_scope, settings_json=self.settings_json, status="completed",
        )
        original_is_near = first.candidate.change.after in near
        for task in (child, replace(child, submission_started_at=None, platform_error_at=child.finished_at)):
            next_slot, = self._window_plan(plan((task,)))
            self.assertNotEqual(next_slot.candidate.change.after in near, original_is_near)
            self.assertNotEqual(next_slot.candidate.fingerprint, first.candidate.fingerprint)
        cancelled = replace(child, status="failed", failure_code="automated_run_stopped_before_submission",
                            remote_id=None, platform_alpha_id=None, submission_started_at=None)
        self.assertEqual(self._window_plan(plan((cancelled,))), (first,))
        other, = self._window_plan(plan((child,), parent_id="another-parent"))
        self.assertEqual(other.candidate.change.after in near, original_is_near)

    def test_neighbors_do_not_claim_existing_requests_or_change_sc_repairs(self):
        from execution.cycle_candidates import CycleCandidate

        parent = self._parent_snapshot("window-parent", "rank(ts_mean(close,22))")
        key = parent.task.task_id
        args = dict(eligible_parent_task_ids=(key,), completed_by_task_id={key: parent}, stage=LOCAL_POLISHING_STAGE)
        pool, = self._pools(**args)
        self.assertEqual(len(pool.nearby_windows), 2)
        # Exercise both possible initial turns without relying on a particular parent hash.
        turns = (pool, replace(pool, window_attempts=1))
        options = [self._window_plan(p)[0].candidate for p in turns]
        self.assertEqual(sum(x.change.after == "5" for x in options), 1)
        short, long = pool.nearby_windows
        excluded, = self._pools(**args, excluded_formula_fingerprints=frozenset({short.fingerprint}))
        direction = CycleCandidate(exploration_candidate(long.expression), self.settings)
        for attempts in (0, 1):
            frozen, window = self._window_plan(replace(excluded, window_attempts=attempts), direction=(direction,))
            self.assertEqual(frozen, direction)
            self.assertEqual(window.candidate.change.after, "5")
        repair, = self._pools(**args, self_correlation_references=(
            SelfCorrelationReference(key, "rank(open)", "reference", .9),))
        self.assertFalse(repair.nearby_windows)
        self.assertEqual(self._window_plan(repair)[0].candidate.change.after, "5")

    def test_qualified_pool_only_generates_actions_usable_at_this_grade(self) -> None:
        parent = self._parent_snapshot(
            "parent-qualified",
            "rank(ts_delta(close,5))",
        )

        for grade in ("AVERAGE", "GOOD", "EXCELLENT", "SPECTACULAR"):
            snapshot = replace(parent, result=replace(parent.result, grade=grade))
            pool = self._pools(
                eligible_parent_task_ids=(parent.task.task_id,),
                completed_by_task_id={parent.task.task_id: snapshot},
                stage=QUALIFIED_EVOLUTION_STAGE,
            )[0]
            families = {candidate.family for candidate in pool.candidates}
            self.assertEqual(families, {SINGLE_WINDOW_MUTATION, INTERNAL_LAYER_REMOVAL}
                             if grade in ("EXCELLENT", "SPECTACULAR") else set())

    def test_unallocatable_edits_do_not_reserve_another_parents_layer_removal(self):
        parents = {}
        for name, grade, window in (("a", "GOOD", 5), ("b", "EXCELLENT", 22)):
            parent = self._parent_snapshot(name, f"rank(ts_mean(close,{window}))")
            parents[name] = replace(parent, result=replace(parent.result, grade=grade))
        first, second = self._pools(eligible_parent_task_ids=("a", "b"),
            completed_by_task_id=parents, stage=QUALIFIED_EVOLUTION_STAGE)
        self.assertFalse(first.candidates)
        self.assertIn("rank(close)", [item.candidate.formula for item in second.candidates])

    def test_turnover_separates_change_and_grouping_from_smoothing(self) -> None:
        expr = OperatorParameter("x", "expr")
        window = OperatorParameter("d", "window")
        group = OperatorParameter("group", "group")
        self.catalog = replace(self.catalog,
            fields=(*self.catalog.fields, replace(self._field("industry"), field_type="GROUP")),
            operators=(*self.catalog.operators,
                self._operator("ts_av_diff", ("time_series_change",), expr, window),
                self._operator("ts_decay_linear", ("time_series_smoothing",), expr, window),
                self._operator("group_rank", (), expr, group),
                self._operator("group_zscore", (), expr, group)))

        def formulas(turnover, stage=STRUCTURAL_EVOLUTION_STAGE, excluded=frozenset()):
            parent = replace(self.parent, result=replace(self.parent.result, turnover=turnover))
            pool = self._pools(eligible_parent_task_ids=(parent.task.task_id,),
                completed_by_task_id={parent.task.task_id: parent}, stage=stage,
                self_correlation_references=(SelfCorrelationReference(parent.task.task_id, "rank(open)",
                    correlation=0.9),) if stage == QUALIFIED_EVOLUTION_STAGE else (),
                excluded_formula_fingerprints=excluded)[0]
            return {family: [x.candidate.formula for x in pool.candidates if x.family == family]
                    for family in STRUCTURAL_TRANSFORMATION_FAMILIES}

        slow = formulas(0.0499)
        self.assertFalse(slow[TEMPORAL_PERSISTENCE_REFRAME])
        self.assertTrue(slow[TEMPORAL_CHANGE_REFRAME])
        self.assertTrue(all("ts_av_diff(" in f for f in slow[TEMPORAL_CHANGE_REFRAME]))
        grouped = slow[GROUP_RELATIVE_REFRAME]
        self.assertTrue(grouped[0].startswith("group_rank("))
        used = frozenset(parse_formula(f).fingerprint for f in grouped if f.startswith("group_rank("))
        fallback = formulas(0.02, excluded=used)[GROUP_RELATIVE_REFRAME]
        self.assertTrue(fallback[0].startswith("group_zscore("))

        at_boundary = formulas(0.05)
        self.assertFalse(at_boundary[TEMPORAL_CHANGE_REFRAME])
        self.assertFalse(at_boundary[GROUP_RELATIVE_REFRAME])
        self.assertIn("ts_decay_linear(", at_boundary[TEMPORAL_PERSISTENCE_REFRAME][0])
        moderate = replace(self.parent, result=replace(self.parent.result, turnover=0.20))
        [pool] = self._pools(eligible_parent_task_ids=(moderate.task.task_id,),
            completed_by_task_id={moderate.task.task_id: moderate}, stage=STRUCTURAL_EVOLUTION_STAGE)
        # With no directly applicable prescription, keep smoothing and edits
        # available for normal rotation without forcing either ahead.
        self.assertTrue(any(item.family == TEMPORAL_PERSISTENCE_REFRAME for item in pool.candidates))
        self.assertEqual(pool.prescribed_families, ())
        fast = formulas(0.4)[TEMPORAL_PERSISTENCE_REFRAME]
        self.assertIn("ts_decay_linear(rank(close),5)", fast[0])
        self.assertLess(next(i for i, f in enumerate(fast) if "ts_mean(rank(close),5)" in f),
                        next(i for i, f in enumerate(fast) if "ts_decay_linear(rank(close),22)" in f))

        qualified = formulas(0.10, QUALIFIED_EVOLUTION_STAGE)
        self.assertTrue(qualified[GROUP_RELATIVE_REFRAME])
        self.assertTrue(any("ts_delta(" in f for f in qualified[TEMPORAL_CHANGE_REFRAME]))
        self.assertFalse(formulas(0.02, QUALIFIED_EVOLUTION_STAGE)[TEMPORAL_PERSISTENCE_REFRAME])

    def test_no_delta_fallback_when_change_operator_is_unavailable(self) -> None:
        self.parent = replace(self.parent, result=replace(self.parent.result, turnover=0.02))
        self.assertFalse(any(x.family == TEMPORAL_CHANGE_REFRAME for x in self._pool().candidates))

    def test_complement_uses_added_field_cadence_and_prefers_long_ranks(self):
        x, d = OperatorParameter("x", "expr"), OperatorParameter("d", "window")
        self.catalog = replace(self.catalog, operators=(
            self._operator("rank", ("cross_sectional_normalization",), x),
            *(self._operator(name, ("time_series_normalization",), x, d)
              for name in ("ts_rank", "ts_scale", "ts_zscore", "ts_quantile")),
        ), windows=tuple(WindowDefinition(n, str(n)) for n in (5, 22, 66, 120, 250)))
        quarterly = FieldProfile("open", "sample-dataset", "MATRIX", "rule",
                                 kind="fundamental", cadence="quarterly", scale="amount")

        def complements(profile=None, stage=STRUCTURAL_EVOLUTION_STAGE, reserved=()):
            pool = self._pools(eligible_parent_task_ids=(self.parent.task.task_id,),
                completed_by_task_id={self.parent.task.task_id: self.parent}, stage=stage,
                field_profiles=FieldProfileSet.from_profiles((profile,)) if profile else None,
                reserved_tasks=reserved)[0]
            return [x for x in pool.candidates if x.family == COMPLEMENTARY_SIGNAL_REFRAME]

        def signals(items):
            return [item.candidate.expression.arguments[0].value.right for item in items]

        items = complements(quarterly)
        preferred = [parse_formula(f"ts_rank(open,{n})").expression for n in (120, 250)]
        self.assertCountEqual(signals(items[:2]), preferred)
        self.assertFalse(any(s.operator == "ts_zscore" for s in signals(items)))
        self.assertCountEqual([s for s in signals(items) if s.operator == "ts_scale"],
                              [parse_formula(f"ts_scale(open,{n})").expression for n in (120, 250)])
        used = tuple(self._reserved_task(item, status="completed") for item in items[:2])
        fallback = signals(complements(quarterly, reserved=used))
        self.assertIn(parse_formula("ts_rank(open,22)").expression, fallback)
        self.assertTrue(set(preferred).isdisjoint(fallback))
        unrestricted = signals(complements())
        self.assertIn(parse_formula("ts_scale(open,66)").expression, unrestricted)
        self.assertIn(parse_formula("ts_zscore(open,250)").expression, unrestricted)
        for profile in (replace(quarterly, cadence="daily"), replace(quarterly, field_id="close")):
            self.assertEqual(signals(complements(profile)), unrestricted)
        self.assertFalse(complements(quarterly, QUALIFIED_EVOLUTION_STAGE))

    def test_unqualified_edits_skip_only_the_specified_swaps_and_delta_removal(self):
        x, y = OperatorParameter("x", "expr"), OperatorParameter("y", "expr")
        d = OperatorParameter("d", "window")
        self.catalog = replace(self.catalog, operators=(*self.catalog.operators,
            self._operator("normalize", ("cross_sectional_normalization",), x),
            self._operator("ts_av_diff", ("time_series_change",), x, d),
            *(self._operator(name, ("time_series_pairwise",), x, y, d)
              for name in ("ts_corr", "ts_covariance"))))

        def edits(formula, stage):
            parent = self._parent_snapshot("parent", formula)
            pool = self._pools(eligible_parent_task_ids=("parent",), completed_by_task_id={"parent": parent},
                               stage=stage, field_relatives=lambda field: (),
                               self_correlation_references=(SelfCorrelationReference("parent", "rank(high)",
                                   correlation=0.9),) if stage == QUALIFIED_EVOLUTION_STAGE else ())[0]
            return {item.candidate.formula for item in pool.candidates if item.family in INTERNAL_EDIT_FAMILIES}

        for original, blocked in (
            ("ts_mean(zscore(close),5)", "ts_mean(normalize(close),5)"),
            ("ts_mean(normalize(close),5)", "ts_mean(zscore(close),5)"),
            ("rank(ts_corr(close,open,5))", "rank(ts_covariance(close,open,5))"),
            ("rank(ts_delta(close,5))", "rank(close)"),
        ):
            with self.subTest(original=original):
                self.assertIn(blocked, edits(original, QUALIFIED_EVOLUTION_STAGE))
                for stage in (STRUCTURAL_EVOLUTION_STAGE, LOCAL_POLISHING_STAGE):
                    self.assertNotIn(blocked, edits(original, stage))
        for stage in (STRUCTURAL_EVOLUTION_STAGE, LOCAL_POLISHING_STAGE):
            self.assertIn("rank(ts_corr(close,open,5))", edits("rank(ts_covariance(close,open,5))", stage))
            self.assertIn("rank(ts_av_diff(close,5))", edits("rank(ts_delta(close,5))", stage))

    def test_prioritize_outer_rank_and_mean_or_quantile_layers_without_losing_other_edits(self):
        x, d = OperatorParameter("x", "expr"), OperatorParameter("d", "window")
        self.catalog = replace(self.catalog, operators=(*self.catalog.operators,
            self._operator("quantile", ("cross_sectional_normalization",), x),
            self._operator("ts_av_diff", ("time_series_change",), x, d)))

        def candidates(formula, family):
            parent = self._parent_snapshot("parent", formula)
            pool = self._pools(eligible_parent_task_ids=("parent",), completed_by_task_id={"parent": parent},
                               field_relatives=lambda field: ())[0]
            return [item.candidate.formula for item in pool.candidates if item.family == family]

        for formula, first in (
            ("rank(ts_mean(rank(close),22))", "zscore(ts_mean(rank(close),22))"),
            ("rank(close)+ts_mean(rank(open),22)", "zscore(close)+ts_mean(rank(open),22)"),
        ):
            swaps = candidates(formula, INTERNAL_OPERATOR_REPLACEMENT)
            self.assertEqual(swaps[0], first)
            self.assertGreater(len(swaps), 1)
        removals = candidates("quantile(ts_av_diff(ts_mean(close,5),22))", INTERNAL_LAYER_REMOVAL)
        self.assertCountEqual(removals[:2], ["ts_av_diff(ts_mean(close,5),22)", "quantile(ts_av_diff(close,22))"])
        self.assertIn("quantile(ts_mean(close,5))", removals[2:])

    def test_field_swaps_cover_distinct_inputs_before_repeating_and_skip_used_requests(self):
        alternatives = ("alt_a", "alt_b", "alt_c")
        self.catalog = replace(self.catalog, fields=(*self.catalog.fields, self._field("high"),
            *(self._field(name) for name in alternatives)))

        def swaps(formula, stage=STRUCTURAL_EVOLUTION_STAGE, reserved=()):
            parent = self._parent_snapshot("parent-fields", formula)
            pool = self._pools(eligible_parent_task_ids=(parent.task.task_id,),
                completed_by_task_id={parent.task.task_id: parent}, stage=stage,
                reserved_tasks=reserved, field_relatives=lambda name: alternatives)[0]
            return [item for item in pool.candidates if item.family == INTERNAL_FIELD_REPLACEMENT]

        for stage in (STRUCTURAL_EVOLUTION_STAGE, LOCAL_POLISHING_STAGE):
            with self.subTest(stage=stage):
                items = swaps("rank(close)-rank(open)+rank(high)", stage)
                fields = [item.candidate.change.before for item in items]
                self.assertEqual(set(fields[:3]), {"close", "open", "high"})
                self.assertEqual(sorted(fields), ["close", "close", "high", "high", "open", "open"])
        first = swaps("rank(close)")
        self.assertEqual(len(first), 2)
        reserved = self._reserved_task(first[0], status="completed")
        remaining = swaps("rank(close)", reserved=(reserved,))
        self.assertEqual(len(remaining), 2)
        self.assertNotIn(first[0], remaining)
        self.assertFalse(swaps("rank(close)", QUALIFIED_EVOLUTION_STAGE))

    def test_unused_field_replacement_remains_available_to_another_parent(self):
        alternatives = ("alt_a", "alt_b", "alt_c")
        self.catalog = replace(self.catalog, fields=(*self.catalog.fields,
            *(self._field(name) for name in alternatives)))
        parents = {name: self._parent_snapshot(name, f"rank({name})") for name in ("close", "open")}
        pools = self._pools(eligible_parent_task_ids=tuple(parents), completed_by_task_id=parents,
                            field_relatives=lambda name: alternatives)
        fields = [[item.candidate.change.after for item in pool.candidates
                   if item.family == INTERNAL_FIELD_REPLACEMENT] for pool in pools]
        self.assertEqual([len(group) for group in fields], [2, 1])
        self.assertCountEqual(fields[0] + fields[1], alternatives)

    def test_decay_ladder_waits_for_turnover_above_thirty_percent(self) -> None:
        from dataclasses import replace
        from unittest.mock import patch
        def climbs(turnover):
            parent = self._parent_snapshot("parent-busy", "rank(ts_delta(close,5))")
            parent = replace(parent, result=replace(parent.result, turnover=turnover))
            with patch("execution.cycle_candidates.iter_decay_ladder_leaves",
                       return_value=iter(())) as ladder:
                self._pools(eligible_parent_task_ids=(parent.task.task_id,),
                            completed_by_task_id={parent.task.task_id: parent})
            return ladder.called
        self.assertFalse(climbs(0.20))
        self.assertTrue(climbs(0.40))

    def test_root_affine_child_of_a_neutralized_parent_is_skipped(self) -> None:
        # Under neutralization zscore(x) and x hold the same positions, so removing
        # the root zscore is no change at all.
        parent = self._parent_snapshot("parent-mix", "zscore(rank(close)-rank(open))")
        pool = self._pools(eligible_parent_task_ids=(parent.task.task_id,),
                           completed_by_task_id={parent.task.task_id: parent})[0]
        formulas = {candidate.candidate.formula for candidate in pool.candidates}
        self.assertTrue(formulas)
        self.assertNotIn("rank(close)-rank(open)", formulas)

    def test_high_sc_can_use_targeted_edits_while_unknown_sc_remains_ordinary(self):
        parent = self._parent_snapshot("parent-sc", "rank(ts_mean(close,5))")
        def pool(correlation):
            return self._pools(eligible_parent_task_ids=(parent.task.task_id,),
                completed_by_task_id={parent.task.task_id: parent}, stage=QUALIFIED_EVOLUTION_STAGE,
                self_correlation_references=(SelfCorrelationReference(parent.task.task_id,
                    "ts_mean(close,22)", correlation=correlation),))[0]
        result = pool(None)
        self.assertFalse(any(x.family.startswith("self_correlation_") for x in result.candidates))
        self.assertFalse(any(x.family == INTERNAL_FIELD_REPLACEMENT for x in result.candidates))
        self.assertTrue(any(x.family == SINGLE_WINDOW_MUTATION for x in result.candidates))
        for correlation in (0.8, 0.85, 0.99):
            result = pool(correlation)
            same = [x for x in result.candidates if x.candidate.formula == "rank(ts_mean(open,5))"]
            self.assertEqual(len(same), 1)
            self.assertIn(same[0].family, SELF_CORRELATION_INTERNAL_FAMILIES)

    def test_targeted_internal_edits_keep_sc_identity_when_ordinary_edits_overlap(self):
        parent = self._parent_snapshot("parent-sc", "rank(ts_mean(close,5))")
        references = (SelfCorrelationReference(parent.task.task_id, "ts_mean(close,22)", "original-peer", correlation=0.8),)
        def pool(**kwargs):
            return self._pools(
                eligible_parent_task_ids=(parent.task.task_id,),
                completed_by_task_id={parent.task.task_id: parent},
                stage=QUALIFIED_EVOLUTION_STAGE,
                self_correlation_references=references, **kwargs,
            )[0]
        baseline = pool()
        repairs = [item for item in baseline.candidates
                   if item.family in SELF_CORRELATION_INTERNAL_FAMILIES]
        self.assertEqual({item.family for item in repairs}, set(SELF_CORRELATION_INTERNAL_FAMILIES))
        self.assertEqual(len({item.candidate.fingerprint for item in baseline.candidates}), len(baseline.candidates))
        for repair in repairs:
            self.assertEqual(repair.candidate.change.conflict_reference_alpha_id, "original-peer")
            self.assertEqual(repair.candidate.change.conflict_reference_formula, "ts_mean(close,22)")
            self.assertEqual(repair.candidate.parent_task_id, parent.task.task_id)
            self.assertEqual(repair.candidate.parent_formula_fingerprint, parent.task.formula_fingerprint)
            self.assertEqual(baseline.settings, self.settings)
            for status in ("created", "pending", "submission_unknown", "completed", "failed"):
                repeated = pool(reserved_tasks=(self._reserved_task(repair, status=status),))
                self.assertNotIn(repair.candidate.fingerprint, {item.candidate.fingerprint for item in repeated.candidates})
            submitted = pool(excluded_formula_fingerprints=frozenset({repair.candidate.fingerprint}))
            self.assertNotIn(repair.candidate.fingerprint, {item.candidate.fingerprint for item in submitted.candidates})
        for stage in (LOCAL_POLISHING_STAGE, STRUCTURAL_EVOLUTION_STAGE):
            ordinary = self._pools(
                eligible_parent_task_ids=(parent.task.task_id,),
                completed_by_task_id={parent.task.task_id: parent}, stage=stage,
                self_correlation_references=references,
            )[0]
            self.assertFalse(any(item.family in SELF_CORRELATION_INTERNAL_FAMILIES for item in ordinary.candidates))

    def test_light_sc_candidates_keep_parent_settings_and_request_deduplication(self):
        self.catalog = replace(self.catalog,
            fields=self.catalog.fields + (
                FieldDefinition("industry", "groups", "sample", "sample", "GROUP", 1.0),),
            operators=self.catalog.operators + (
                self._operator("group_rank", (), OperatorParameter("x", "expr"), OperatorParameter("group", "group")),
                self._operator("group_neutralize", (), OperatorParameter("x", "expr"), OperatorParameter("group", "group")),
                self._operator("ts_decay_linear", ("time_series_smoothing",), OperatorParameter("x", "expr"), OperatorParameter("d", "window")),))
        parent = self.parent
        def pool(**kwargs):
            return self._pools(eligible_parent_task_ids=(parent.task.task_id,),
                completed_by_task_id={parent.task.task_id: parent}, stage=QUALIFIED_EVOLUTION_STAGE,
                self_correlation_references=(SelfCorrelationReference(parent.task.task_id, "rank(open)", correlation=0.74),),
                **kwargs)[0]
        baseline = pool()
        light = [item for item in baseline.candidates if item.family in SELF_CORRELATION_LIGHT_FAMILIES]
        self.assertEqual({item.family for item in light}, set(SELF_CORRELATION_LIGHT_FAMILIES))
        self.assertEqual(len({item.candidate.fingerprint for item in baseline.candidates}), len(baseline.candidates))
        self.assertEqual(baseline.settings, self.settings)
        for item in light:
            self.assertEqual(item.candidate.parent_task_id, parent.task.task_id)
            for status in ("created", "pending", "submission_unknown", "completed", "failed"):
                repeated = pool(reserved_tasks=(self._reserved_task(item, status=status),))
                self.assertNotIn(item.candidate.fingerprint, {c.candidate.fingerprint for c in repeated.candidates})
            excluded = pool(excluded_formula_fingerprints=frozenset({item.candidate.fingerprint}))
            self.assertNotIn(item.candidate.fingerprint, {c.candidate.fingerprint for c in excluded.candidates})

    def test_sc_trial_history_survives_catalog_changes_and_counts_pending_once(self):
        from generation.self_correlation import SELF_CORRELATION_SOURCE_CHANGE
        tasks = tuple(self._task_record(task_id=f"trial-{status}", formula=f"rank(removed_{status})",
            formula_fingerprint=parse_formula(f"rank(removed_{status})").fingerprint, account_scope="group-account",
            settings_json=self.settings_json, status=status) for status in ("completed", "pending", "created"))
        mutations = tuple(BacktestMutationRecord(task.task_id, self.parent.task.task_id,
            SELF_CORRELATION_SOURCE_CHANGE, "formula", self.parent.task.formula, task.formula,
            "conflict", "rank(close)") for task in tasks)
        pools = build_improvement_candidate_pools(self.catalog, self.policy,
            eligible_parent_task_ids=(self.parent.task.task_id,),
            improvement_stages=ParentImprovementStageSet((ParentImprovementStage(
                parent_task_id=self.parent.task.task_id, stage=QUALIFIED_EVOLUTION_STAGE, proximity=None),)),
            completed_by_task_id={self.parent.task.task_id: self.parent}, field_candidates=("close", "open"),
            group_candidates=(), reserved_tasks=tasks, mutations=mutations,
            self_correlation_references=(SelfCorrelationReference(self.parent.task.task_id, "rank(close)", "conflict", .9),))
        usage = next(item for item in pools[0].family_usage if item.family == SELF_CORRELATION_SOURCE_CHANGE)
        self.assertEqual(usage.attempted_request_count, 2)
        self.assertEqual(usage.unsubmitted_request_count, 1)
        self.assertFalse(any(item.family == SELF_CORRELATION_SOURCE_CHANGE for item in pools[0].candidates))

    def _pool(
        self,
        *,
        reserved_tasks: tuple[BacktestTaskRecord, ...] = (),
        excluded_formula_fingerprints: frozenset[str] = frozenset(),
    ) -> ImprovementCandidatePool:
        return self._pools(
            eligible_parent_task_ids=(self.parent.task.task_id,),
            completed_by_task_id={self.parent.task.task_id: self.parent},
            reserved_tasks=reserved_tasks,
            excluded_formula_fingerprints=excluded_formula_fingerprints,
        )[0]

    def _pools(
        self,
        *,
        eligible_parent_task_ids: tuple[str, ...],
        completed_by_task_id: dict[str, BacktestSnapshot],
        reserved_tasks: tuple[BacktestTaskRecord, ...] = (),
        mutations: tuple[BacktestMutationRecord, ...] = (),
        excluded_formula_fingerprints: frozenset[str] = frozenset(),
        stage: str = STRUCTURAL_EVOLUTION_STAGE,
        self_correlation_references: tuple[SelfCorrelationReference, ...] = (),
        field_relatives=None,
        field_profiles: FieldProfileSet | None = None,
    ) -> tuple[ImprovementCandidatePool, ...]:
        return build_improvement_candidate_pools(
            self.catalog,
            self.policy,
            eligible_parent_task_ids=eligible_parent_task_ids,
            improvement_stages=ParentImprovementStageSet(
                records=tuple(
                    ParentImprovementStage(
                        parent_task_id=task_id,
                        stage=stage,
                        proximity=None,
                    )
                    for task_id in eligible_parent_task_ids
                )
            ),
            completed_by_task_id=completed_by_task_id,
            field_candidates=("close", "open"),
            field_relatives=field_relatives,
            field_profiles=field_profiles,
            group_candidates=(),
            reserved_tasks=reserved_tasks,
            mutations=mutations,
            excluded_formula_fingerprints=excluded_formula_fingerprints,
            self_correlation_references=self_correlation_references,
        )

    def _parent_snapshot(self, task_id: str, formula: str) -> BacktestSnapshot:
        parsed = parse_formula(formula)
        task = self._task_record(
            task_id=task_id,
            formula=parsed.normalized,
            formula_fingerprint=parsed.fingerprint,
            account_scope="group-account",
            settings_json=self.settings_json,
            status="completed",
        )
        return BacktestSnapshot(
            task=task,
            result=BacktestResultRecord(
                task_id=task.task_id,
                sharpe=1.2,
                fitness=0.9,
                turnover=0.1,
                returns=0.02,
                drawdown=0.05,
                margin=0.001,
                book_size=None,
                pnl=None,
                long_count=None,
                short_count=None,
                check_details_captured=True,
                checks=(
                    BacktestCheckRecord(
                        name="CONCENTRATED_WEIGHT",
                        status="PASS",
                        threshold=None,
                        actual=None,
                        platform_date=None,
                    ),
                    BacktestCheckRecord(
                        name="LOW_FITNESS",
                        status="FAIL",
                        threshold=1.0,
                        actual=0.9,
                        platform_date="2026-09-01",
                    ),
                    BacktestCheckRecord(
                        name="LOW_SUB_UNIVERSE_SHARPE",
                        status="PASS",
                        threshold=None,
                        actual=None,
                        platform_date=None,
                    ),
                ),
            ),
            yearly_stats=(),
        )

    def _reserved_task(
        self,
        leaf: ImprovementPoolCandidate,
        *,
        status: str,
        account_scope: str = "group-account",
        settings_json: str | None = None,
    ) -> BacktestTaskRecord:
        return self._task_record(
            task_id=f"reserved-{status}-{leaf.candidate.fingerprint}",
            formula=leaf.candidate.formula,
            formula_fingerprint=leaf.candidate.fingerprint,
            account_scope=account_scope,
            settings_json=settings_json or self.settings_json,
            status=status,
        )

    def _pool_candidate(
        self,
        formula: str,
        family: str,
    ) -> ImprovementPoolCandidate:
        parsed = parse_formula(formula)
        parent = parse_formula(self.parent.task.formula)
        candidate = mutation_candidate(
            parsed.expression,
            parent_task_id=self.parent.task.task_id,
            parent_formula_fingerprint=parent.fingerprint,
            change=CandidateChange(
                action=family,
                location="formula",
                before=parent.normalized,
                after=parsed.normalized,
            ),
        )
        return ImprovementPoolCandidate(
            candidate=candidate,
            leaf_id=f"{family}:{candidate.fingerprint}",
            family=family,
        )

    @staticmethod
    def _task_record(
        *,
        task_id: str,
        formula: str,
        formula_fingerprint: str,
        account_scope: str,
        settings_json: str,
        status: str,
    ) -> BacktestTaskRecord:
        remote_id = None
        platform_alpha_id = None
        submission_started_at = None
        last_observed_at = None
        finished_at = None
        failure_code = None
        failure_message = None
        if status == "submission_unknown":
            submission_started_at = "2026-09-01T00:01:00+00:00"
            last_observed_at = "2026-09-01T00:01:00+00:00"
        elif status in {"pending", "completed"}:
            remote_id = f"remote-{task_id}"
            submission_started_at = "2026-09-01T00:01:00+00:00"
            last_observed_at = "2026-09-01T00:02:00+00:00"
            if status == "completed":
                platform_alpha_id = f"alpha-{task_id}"
                finished_at = "2026-09-01T00:02:00+00:00"
        elif status == "failed":
            last_observed_at = "2026-09-01T00:02:00+00:00"
            finished_at = "2026-09-01T00:02:00+00:00"
            failure_code = "platform_zero_capital"
        failure_message = None
        request_fingerprint = sha256(
            f"{account_scope}|{formula_fingerprint}|{settings_json}".encode()
        ).hexdigest()
        return BacktestTaskRecord(
            task_id=task_id,
            account_scope=account_scope,
            formula=formula,
            formula_fingerprint=formula_fingerprint,
            settings_json=settings_json,
            request_fingerprint=request_fingerprint,
            status=status,
            remote_id=remote_id,
            platform_alpha_id=platform_alpha_id,
            created_at="2026-09-01T00:00:00+00:00",
            submission_started_at=submission_started_at,
            last_observed_at=last_observed_at,
            retry_not_before=None,
            finished_at=finished_at,
            failure_code=failure_code,
            failure_message=failure_message,
        )

    @staticmethod
    def _settings_json(settings: BacktestSettings) -> str:
        return json.dumps(
            settings.as_platform_dict(),
            sort_keys=True,
            separators=(",", ":"),
        )

    @staticmethod
    def _field(field_id: str) -> FieldDefinition:
        return FieldDefinition(
            field_id=field_id,
            dataset_id="sample-dataset",
            category="sample",
            subcategory="sample",
            field_type="MATRIX",
            coverage=1.0,
        )

    @staticmethod
    def _operator(
        name: str,
        roles: tuple[str, ...],
        *parameters: OperatorParameter,
    ) -> OperatorDefinition:
        return OperatorDefinition(
            name=name,
            category="sample",
            scope=("REGULAR",),
            parameters=tuple(parameters),
            roles=roles,
            output_kind="signal",
        )


class IdeaExplorationShareTests(unittest.TestCase):
    """Template share inside the random exploration slots, with random fallback."""

    def setUp(self) -> None:
        from generation.catalog import FieldDefinition, OperatorDefinition, OperatorParameter
        from generation.field_profiles import FieldProfile, FieldProfileSet
        from generation.ideas import build_idea_variant_pool

        def operator(name, *parameters, roles=()):
            return OperatorDefinition(name, None, ("REGULAR",), tuple(
                OperatorParameter(key, kind, optional=optional)
                for key, kind, optional in parameters), roles=roles, output_kind="signal")

        x, d = ("x", "expr", False), ("d", "window", False)
        self.catalog = GenerationCatalog(
            context=CatalogContext("EQUITY", "USA", "TOP3000", 1),
            fields=tuple(FieldDefinition(name, "pv1", "sample", None, "MATRIX", 1.0)
                         for name in ("close", "open", "returns", "volume")),
            operators=(
                operator("rank", x, roles=("cross_sectional_normalization",)),
                *(operator(name, x, d) for name in ("ts_delay", "ts_mean", "ts_std_dev")),
                operator("ts_corr", x, ("y", "expr", False), d),
            ),
            windows=(WindowDefinition(5, "week"), WindowDefinition(22, "month")),
        )
        profiles = FieldProfileSet.from_profiles([
            FieldProfile("close", "pv1", "MATRIX", "reviewed", "price", "daily", "price"),
            FieldProfile("returns", "pv1", "MATRIX", "reviewed", "price", "daily", "ratio"),
            FieldProfile("volume", "pv1", "MATRIX", "reviewed", "volume", "daily", "count"),
        ])
        self.pool = build_idea_variant_pool(
            self.catalog, profiles, enabled_field_ids=frozenset({"close", "returns", "volume"}))
        self.policy = BacktestSettingsPolicy(
            instrument_type="EQUITY", region="USA", universe="TOP3000", delay=1, decay=4,
            default_neutralization="SECTOR", root_group_neutralization="NONE",
            category_neutralizations=(CategoryNeutralization("sample", "SECTOR"),),
            default_truncation=0.08, tail_risk_truncation=0.05, pasteurization="ON",
            unit_handling="VERIFY", nan_handling="OFF", language="FASTEXPR",
            visualization=False, max_trade="OFF", max_position="OFF",
        )

    def _plan(self, *, exploration_count, idea_percent, pool=None, random_formulas=()):
        allocation = BacktestSourceAllocation(
            requested_count=exploration_count, minimum_exploration_count=exploration_count,
            exploration_count=exploration_count, structural_evolution_count=0,
            local_polishing_count=0, signal_improvements=(),
            reason="exploration_reserve_uses_full_batch",
        )
        random_batch = ExplorationBatch(
            candidates=tuple(
                ExplorationCandidate(exploration_candidate(parse_formula(f).expression), seed=i)
                for i, f in enumerate(random_formulas)),
            attempted_seed_count=len(random_formulas), exclusions=(), shortfall=None,
        )
        with patch("execution.cycle_candidates.generate_exploration_batch",
                   return_value=random_batch) as generate:
            plan = build_cycle_candidates(
                self.catalog, self.policy, cycle_number=1,
                requested_generation_count=20, requested_backtest_count=exploration_count,
                exploration_seed_attempt_multiplier=2, source_allocation=allocation,
                improvement_pools=(), exploration_field_candidates=("close", "open"),
                group_candidates=(), existing_formulas=(), seed_start=7,
                idea_pool=self.pool if pool is None else pool, idea_percent=idea_percent,
            )
        return plan, generate

    def test_templates_take_their_share_and_random_fills_the_rest(self):
        plan, generate = self._plan(exploration_count=4, idea_percent=50,
                                    random_formulas=("rank(open)", "rank(-open)"))
        ideas = [item for item in plan.candidates if item.idea is not None]
        self.assertEqual(len(ideas), 2)
        self.assertTrue(all(item.candidate.fingerprint == item.idea.fingerprint for item in ideas))
        self.assertEqual(len(plan.candidates), 4)
        self.assertEqual(plan.exploration_backtest_count, 4)
        excluded = generate.call_args.kwargs["existing_formulas"]
        self.assertTrue({item.candidate.formula for item in ideas} <= set(excluded))

    def test_exhausted_templates_leave_the_gap_to_random_exploration(self):
        tiny = replace(self.pool, variants=self.pool.variants[:1])
        plan, _ = self._plan(exploration_count=4, idea_percent=100, pool=tiny,
                             random_formulas=("rank(open)", "rank(-open)", "rank(open*open)"))
        self.assertEqual(sum(item.idea is not None for item in plan.candidates), 1)
        self.assertEqual(len(plan.candidates), 4)

    def test_already_tested_variants_are_not_drawn_again(self):
        plan, _ = self._plan(exploration_count=len(self.pool.variants), idea_percent=100)
        drawn = {item.candidate.formula for item in plan.candidates}
        self.assertEqual(len(drawn), len(self.pool.variants))

    def test_zero_share_or_no_pool_keeps_random_exploration_unchanged(self):
        for pool, percent in ((self.pool, 0), (None, 50)):
            allocation_pool = pool if pool is not None else replace(self.pool, variants=())
            plan, _ = self._plan(exploration_count=2, idea_percent=percent, pool=allocation_pool,
                                 random_formulas=("rank(open)", "rank(-open)"))
            self.assertTrue(all(item.idea is None for item in plan.candidates))

    def test_combos_take_their_share_first_and_are_recorded_as_combos(self):
        import math
        from generation.ideas import ComboParent, ComboPool, plan_combo_variants

        by_template = self.pool.by_template()
        other_family = replace(by_template["low_vol"][0], family="valuation")
        parents = tuple(
            ComboParent(variant, 1.5, {str(i): math.sin(i * (0.11 + 0.37 * k)) for i in range(300)})
            for k, variant in enumerate((other_family, *by_template["reversal"])))
        # Every pair uses the valuation group. Skipping its first result must
        # free one of the group's three uses for a different partner.
        combos = plan_combo_variants(parents, self.catalog)
        self.assertEqual(len(combos), 3)
        allocation = BacktestSourceAllocation(
            requested_count=10, minimum_exploration_count=10, exploration_count=10,
            structural_evolution_count=0, local_polishing_count=0, signal_improvements=(),
            reason="exploration_reserve_uses_full_batch",
        )
        plan = build_cycle_candidates(
            self.catalog, self.policy, cycle_number=1, requested_generation_count=20,
            requested_backtest_count=10, exploration_seed_attempt_multiplier=2,
            source_allocation=allocation, improvement_pools=(),
            exploration_field_candidates=("close", "open"), group_candidates=(),
            existing_formulas=(combos[0].formula,), seed_start=1,
            idea_pool=self.pool, idea_percent=100, combo_pool=ComboPool(parents),
        )
        drawn = [item.idea for item in plan.candidates if item.idea is not None]
        self.assertEqual(len(drawn), 10)
        combo_drawn = [idea for idea in drawn if idea.family == "combo"]
        self.assertEqual(len(combo_drawn), 3)
        self.assertNotIn(combos[0].fingerprint, {idea.fingerprint for idea in combo_drawn})
        self.assertEqual(drawn[:len(combo_drawn)], combo_drawn)

    def test_invalid_share_is_rejected(self):
        for bad in (-1, 101, True):
            with self.assertRaisesRegex(ValueError, "automated_cycle_idea_percent_invalid"):
                self._plan(exploration_count=1, idea_percent=bad, random_formulas=("rank(open)",))


if __name__ == "__main__":
    unittest.main()
