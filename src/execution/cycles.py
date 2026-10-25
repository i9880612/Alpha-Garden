from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from execution.backtest_batches import (
    AutomatedCandidateBacktest,
    prepare_automated_candidate_backtest_batch,
)
from execution.backtests import backtest_request_fingerprint
from execution.catalog import load_generation_catalog
from execution.combo_enhancement import load_combo_enhancement_leaves
from execution.idea_planning import (
    field_relatives_from,
    load_combo_variants,
    load_enabled_field_profiles,
    no_field_relatives,
)
from generation.ideas import build_idea_variant_pool
from execution.direction import build_direction_candidates
from execution.cycle_candidates import (
    OptimizationCandidatesExhausted,
    build_cycle_candidates,
    build_improvement_candidate_pools,
    supported_formula_identities,
)
from execution.seeds import load_signal_frontiers
from execution.quality_research import load_quality_budgets
from execution.signal_duplicates import load_ordinary_signal_duplicates
from execution.self_correlation import load_self_correlation_references, load_action_check_evidence
from execution.cycle_schedule import scheduled_cycle_number
from execution.runs import remaining_automated_run_backtests
from execution.progress import phase
from generation.parser import parse_formula
from learning.action_effects import (
    ActionRequest,
    TaskRunEvidence,
    build_action_strategies,
    quality_parent_eligible,
)
from learning.evidence import (
    build_learning_evidence,
    build_mutation_learning_evidence,
)
from learning.optimization_targets import (
    include_self_correlation_targets,
    include_quality_targets,
    ParentOptimizationTargetSet,
    build_parent_optimization_targets,
)
from learning.parent_settings import (
    ParentSettingsEvidenceSet,
    build_parent_settings_evidence,
)
from learning.quality_proximity import (
    QUALIFIED_EVOLUTION_STAGE,
    STRUCTURAL_EVOLUTION_STAGE,
    build_parent_improvement_stages,
)
from learning.seed_correlation import submitted_seed
from learning.signal_duplicates import SignalDuplicate
from evaluation.correlation import CORRELATION_CALENDAR_YEARS, MIN_CORRELATION_INTERVALS
from learning.pnl import PnlCorrelations
from persistence.pnl import list_pnl_series
from learning.diagnosis import (
    LEARNING_WINDOW_DAYS,
    MAX_LEARNING_OUTCOMES,
    PRESCRIPTIONS,
    PROBLEM_LABELS,
    learn_prescriptions,
    mutation_outcome,
)
from persistence.backtests import (
    backtest_was_cancelled_before_submission,
    BacktestMutationRecord,
    BacktestSnapshot,
    get_backtest_task,
    list_backtest_mutations,
    list_backtest_tasks,
    list_completed_backtests,
)
from persistence.catalog import FieldCatalogContext
from persistence.database import open_database
from persistence.formula_ideas import get_run_idea_percent
from persistence.run_allocations import get_run_allocation
from persistence.runs import (
    AutomatedRunBacktestRecord,
    AutomatedRunRecord,
    get_automated_run,
    list_all_automated_run_backtests,
    list_automated_run_backtests,
)
from persistence.seeds import list_signal_seeds
from persistence.submissions import (
    list_platform_submitted_alphas,
)
from selection.allocations import (
    MAX_FAMILY_ATTEMPTS_PER_PARENT_PER_CYCLE,
    BacktestSourceAllocation,
    IMPROVEMENT_FAMILIES_BY_STAGE,
    SignalImprovementFamilyCapacity,
    SignalImprovementSource,
    allocate_backtest_sources,
    direction_validation_limit,
)
from selection.settings import BacktestSettingsPolicy
from worldquant.backtests import BacktestSettings


@dataclass(frozen=True, slots=True)
class AutomatedCyclePlan:
    run_id: str
    cycle_number: int
    planned_source_allocation: BacktestSourceAllocation | None
    catalog_fingerprint: str | None
    requested_generation_count: int
    requested_backtest_count: int
    exploration_backtest_count: int | None
    structural_evolution_backtest_count: int | None
    local_polishing_backtest_count: int | None
    backtests: tuple[BacktestSnapshot, ...]
    recovered: bool
    signal_duplicates: tuple[SignalDuplicate, ...] = ()

    @property
    def direction_validation_backtest_count(self) -> int | None:
        return (
            self.planned_source_allocation.direction_validation_count
            if self.planned_source_allocation is not None
            else None
        )

    @property
    def qualified_evolution_backtest_count(self) -> int | None:
        return (
            self.planned_source_allocation.qualified_evolution_count
            if self.planned_source_allocation is not None
            else None
        )


def plan_automated_cycle(
    database_path: str | Path,
    *,
    run_id: str,
    created_at: str,
    cycle_number: int | None = None,
) -> AutomatedCyclePlan:
    with open_database(database_path) as connection:
        run = _required_running_run(connection, run_id)
        if not run.real_backtests_authorized:
            raise ValueError("automated_run_backtests_not_authorized")
        if cycle_number is None:
            cycle_number = scheduled_cycle_number(connection, run)
        links = list_automated_run_backtests(connection, run.run_id)
        prior_links = tuple(link for link in links if link.cycle_number < cycle_number)
        current_links = tuple(
            link for link in links if link.cycle_number == cycle_number
        )
        remaining_backtests = remaining_automated_run_backtests(
            run,
            len(prior_links),
        )
        requested_backtests = (
            run.backtest_count
            if remaining_backtests is None
            else min(run.backtest_count, remaining_backtests)
        )
        if requested_backtests <= 0:
            raise ValueError("automated_run_backtest_limit_reached")
        if ((not run.optimization_only and len(current_links) not in {0, requested_backtests})
                or len(current_links) > requested_backtests):
            raise ValueError("automated_cycle_partial_tasks_detected")
        if current_links:
            # The persisted task set IS the frozen plan. Re-running selection here
            # would let late results or later submissions rewrite that plan.
            recovered = _required_snapshots(connection, current_links)
            _action_evidence_cutoff(created_at, recovered)
            _validate_frozen_cycle(run, recovered)
            return AutomatedCyclePlan(
                run_id=run.run_id,
                cycle_number=cycle_number,
                planned_source_allocation=None,
                catalog_fingerprint=None,
                requested_generation_count=run.generation_count,
                requested_backtest_count=requested_backtests,
                exploration_backtest_count=None,
                structural_evolution_backtest_count=None,
                local_polishing_backtest_count=None,
                backtests=tuple(
                    sorted(
                        recovered,
                        key=lambda item: (
                            item.task.formula_fingerprint,
                            item.task.settings_json,
                        ),
                    )
                ),
                recovered=True,
            )
        if run.self_correlation_plan_json is not None:
            return _prepare_sc_research_cycle(
                database_path, run, cycle_number=cycle_number, created_at=created_at,
            )

        allocation_policy = get_run_allocation(connection, run.run_id)
        if allocation_policy is None:
            raise ValueError("automated_run_allocation_missing:start_a_new_run")
        phase(cycle_number, 1, "评级提升专项：读取完整检查通过的活动父代..." if run.optimization_only
              else "公式生成中，读取研究证据并准备探索与改善候选...")
        settings_policy = BacktestSettingsPolicy.from_config_dict(
            json.loads(run.settings_policy_json)
        )
        catalog_context = FieldCatalogContext(
            instrument_type=settings_policy.instrument_type,
            region=settings_policy.region,
            universe=settings_policy.universe,
            delay=settings_policy.delay,
        )
        catalog = load_generation_catalog(
            connection,
            catalog_context,
            account_scope=run.account_scope,
        )
        idea_percent = 0 if run.optimization_only else (
            get_run_idea_percent(connection, run.run_id) or 0)
        enabled_profiles = load_enabled_field_profiles(
            connection, database_path, catalog_context, cycle_number=cycle_number,
            unavailable_note=("本轮模板名额由随机探索补齐，变异不做换字段" if idea_percent
                              else "本轮变异不做换字段"),
        )
        idea_pool = build_idea_variant_pool(
            catalog, enabled_profiles[0], enabled_field_ids=enabled_profiles[1],
        ) if idea_percent and enabled_profiles is not None else None
        field_relatives = field_relatives_from(enabled_profiles) or no_field_relatives
        combo_variants = load_combo_variants(
            connection, catalog, account_scope=run.account_scope,
        ) if idea_pool is not None else ()
        evidence_cutoff = _timestamp(created_at, "action_effect_cutoff_invalid")
        historical_tasks = list_backtest_tasks(connection)
        reserved_tasks = tuple(task for task in historical_tasks
                               if not backtest_was_cancelled_before_submission(task))
        submitted_alphas = list_platform_submitted_alphas(
            connection,
            account_scope=run.account_scope,
        )
        submitted_formula_identities = supported_formula_identities(
            tuple(record.formula for record in submitted_alphas),
        )
        completed = list_completed_backtests(connection)
        completed_by_task_id = {
            snapshot.task.task_id: snapshot for snapshot in completed
        }
        evidence = build_learning_evidence(completed)
        frontiers = load_signal_frontiers(connection, optimization_only=run.optimization_only)
        parent_task_ids = tuple(
            branch.task_id
            for frontier in frontiers.records
            for branch in frontier.branches
        )
        qualified_parent_task_ids = tuple(
            branch.task_id
            for frontier in frontiers.records
            for branch in frontier.branches
            if branch.task_id in frontier.qualified_task_ids
        )
        not_signals = profiled_non_signals(enabled_profiles)
        exploration_fields = tuple(
            field.field_id
            for field in catalog.fields
            if field.field_type in {"MATRIX", "VECTOR"}
            and field.coverage is not None
            and field.coverage > 0
            and field.field_id not in not_signals
        )
        groups = meaningful_groups(catalog)
        mutation_fields = tuple(
            field.field_id
            for field in catalog.fields
            if field.field_type == "MATRIX"
            and field.coverage is not None
            and field.coverage > 0
            and field.field_id not in not_signals
        )
        planning_mutations = list_backtest_mutations(connection)
        prescriptions = _learned_prescriptions(
            planning_mutations, completed_by_task_id,
            account_scope=run.account_scope, observed_at=evidence_cutoff,
            connection=connection,
        )
        changed = {problem: families for problem, families in prescriptions.items()
                   if families != PRESCRIPTIONS[problem]}
        if changed:
            phase(cycle_number, 1, "变异处方已按近 30 天结果调整：" + "；".join(
                f"{PROBLEM_LABELS[problem]} → {'、'.join(families)}"
                for problem, families in sorted(changed.items())))
        effective_exploration_reserve = (
            requested_backtests * allocation_policy.exploration_percent + 99
        ) // 100 if not run.optimization_only else 0
        direction_candidates = () if run.optimization_only else build_direction_candidates(
            catalog,
            settings_policy,
            completed=completed,
            mutations=planning_mutations,
            reserved_tasks=reserved_tasks,
            excluded_formula_fingerprints=(
                submitted_formula_identities.formula_fingerprints
            ),
            account_scope=run.account_scope,
            evidence_cutoff=evidence_cutoff,
            max_candidates=direction_validation_limit(
                requested_backtests, effective_exploration_reserve,
                allocation_policy.direction_validation_percent,
            ),
        )
        explicit_checks = load_action_check_evidence(
            connection, account_scope=run.account_scope, evidence_cutoff=evidence_cutoff,
        )
        parent_evidence = build_parent_settings_evidence(
            evidence,
            planning_mutations,
            parent_task_ids,
            explicit_self_correlations=explicit_checks,
        )
        mutation_evidence = build_mutation_learning_evidence(
            evidence,
            planning_mutations,
        )
        optimization_targets = build_parent_optimization_targets(
            evidence,
            mutation_evidence,
            parent_task_ids,
        )
        eligible_parent_task_ids = _eligible_improvement_parent_task_ids(
            parent_task_ids,
            account_scope=run.account_scope,
            settings_evidence=parent_evidence,
            optimization_targets=optimization_targets,
            qualified_parent_task_ids=qualified_parent_task_ids,
        )
        signal_duplicates = ()
        if not run.optimization_only and eligible_parent_task_ids:
            comparable_ids = {task for frontier in frontiers.records for task in frontier.comparable_task_ids}
            active_settings = {completed_by_task_id[task].task.settings_json for task in eligible_parent_task_ids}
            # Keep historical/exhausted representatives in the comparison pool;
            # otherwise equivalent roots could restart their research allowance.
            signal_duplicates = load_ordinary_signal_duplicates(
                connection, tuple(snapshot for snapshot in completed
                    if snapshot.task.task_id in comparable_ids and snapshot.task.settings_json in active_settings),
                account_scope=run.account_scope, observed_at=evidence_cutoff,
                explicit_checks=explicit_checks, submitted_alphas=submitted_alphas,
            )
            signal_duplicates = tuple(record for record in signal_duplicates
                                      if record.task_id in eligible_parent_task_ids)
        duplicate_task_ids = {record.task_id for record in signal_duplicates}
        eligible_parent_task_ids = tuple(task for task in eligible_parent_task_ids if task not in duplicate_task_ids)
        if signal_duplicates:
            phase(cycle_number, 1, f"收益近重复：本批跳过 {len(signal_duplicates)} 个父代，保留原谱系与额度记录。")
        improvement_stages = build_parent_improvement_stages(
            evidence,
            optimization_targets,
            eligible_parent_task_ids,
            qualified_parent_task_ids=tuple(
                parent_task_id
                for parent_task_id in qualified_parent_task_ids
                if parent_task_id in eligible_parent_task_ids
            ),
        )
        sc_references = () if run.optimization_only else load_self_correlation_references(
            connection,
            parents=tuple(completed_by_task_id[task_id] for task_id in eligible_parent_task_ids),
            submitted_alphas=submitted_alphas,
            account_scope=run.account_scope,
            observed_at=evidence_cutoff,
        )
        sc_by_parent = {item.parent_task_id: item.correlation for item in sc_references}
        optimization_targets = include_self_correlation_targets(optimization_targets, evidence, sc_references)
        explicit_by_task = {item.task_id: item for item in explicit_checks}
        optimization_targets = include_quality_targets(optimization_targets, frozenset(
            record.task_id for record in evidence.records if record.task_id in qualified_parent_task_ids
            and quality_parent_eligible(record, explicit_by_task.get(record.task_id))
        ))
        quality_allowances = load_quality_budgets(connection,
            tuple(completed_by_task_id[task] for task in eligible_parent_task_ids), mutations=planning_mutations)
        enhancement = load_combo_enhancement_leaves(
            connection, catalog, account_scope=run.account_scope,
            parents=tuple(completed_by_task_id[record.parent_task_id] for record in improvement_stages.records
                          if record.stage == QUALIFIED_EVOLUTION_STAGE),
            mutations=planning_mutations,
        )
        enhancement_leaves = enhancement.leaves
        merge_leaf_ids = frozenset(leaf.leaf_id for leaves in enhancement_leaves.values()
                                   for leaf in leaves if leaf.lineage_merge)
        if enhancement_leaves or enhancement.skipped_as_duplicates:
            phase(cycle_number, 1, f"组合增强：{len(enhancement_leaves)} 个合格父代找到 "
                  f"{sum(map(len, enhancement_leaves.values()))} 个低相关补充信号"
                  f"（其中谱系合并 {enhancement.merges} 个）；"
                  f"跳过 {enhancement.skipped_as_duplicates} 个预计与其他谱系重复的组合")
        improvement_pools = build_improvement_candidate_pools(
            catalog,
            settings_policy,
            eligible_parent_task_ids=eligible_parent_task_ids,
            improvement_stages=improvement_stages,
            completed_by_task_id=completed_by_task_id,
            field_candidates=mutation_fields,
            internal_field_candidates=exploration_fields,
            rotation_key=f"{run.run_id}|{cycle_number}",
            field_relatives=field_relatives,
            prescriptions=prescriptions,
            enhancement_leaves=enhancement_leaves,
            group_candidates=groups,
            reserved_tasks=reserved_tasks,
            self_correlation_references=sc_references,
            mutations=planning_mutations,
            excluded_formula_fingerprints=(
                submitted_formula_identities.formula_fingerprints
                | frozenset(item.candidate.fingerprint for item in direction_candidates)
            ),
        )
        pools_by_parent = {pool.parent_task_id: pool for pool in improvement_pools}
        diagnosed = Counter(pool.diagnosis.label for pool in improvement_pools if pool.diagnosis is not None)
        if diagnosed:
            phase(cycle_number, 1, "变异诊断：" + "，".join(
                f"{label} {count} 个" for label, count in sorted(diagnosed.items())))
        signal_source_items: list[SignalImprovementSource] = []
        for frontier in frontiers.records:
            for branch in frontier.branches:
                if branch.task_id in duplicate_task_ids:
                    continue
                pool = pools_by_parent.get(branch.task_id)
                stage = pool.stage if pool is not None else STRUCTURAL_EVOLUTION_STAGE
                families = IMPROVEMENT_FAMILIES_BY_STAGE[stage]
                available_by_family = (
                    Counter(candidate.family for candidate in pool.candidates)
                    if pool is not None
                    else Counter()
                )
                usage_by_family = (
                    {item.family: item for item in pool.family_usage}
                    if pool is not None
                    else {}
                )
                signal_source_items.append(
                    SignalImprovementSource(
                        root_task_id=frontier.root_task_id,
                        branch_task_id=branch.task_id,
                        stage=stage,
                        parent_remaining_attempts=branch.remaining_attempts,
                        is_submitted=submitted_seed(
                            completed_by_task_id[branch.task_id], submitted_alphas,
                        ),
                        self_correlation=sc_by_parent.get(branch.task_id),
                        quality_budget_key=(quality_allowances[branch.task_id].root_task_id, branch.settings_key)
                            if branch.task_id in quality_allowances else None,
                        quality_remaining=quality_allowances[branch.task_id].available if branch.task_id in quality_allowances else None,
                        prescribed_families=pool.prescribed_families if pool is not None else (),
                        grade=completed_by_task_id[branch.task_id].result.grade
                            if completed_by_task_id[branch.task_id].result is not None else None,
                        has_lineage_merge=pool is not None and any(
                            candidate.leaf_id in merge_leaf_ids for candidate in pool.candidates),
                        family_capacities=tuple(
                            SignalImprovementFamilyCapacity(
                                family=family,
                                available_leaf_count=available_by_family[family],
                                blocked_leaf_count=(
                                    usage_by_family[family].blocked_request_count
                                    if family in usage_by_family
                                    else 0
                                ),
                                attempted_leaf_count=(
                                    usage_by_family[family].attempted_request_count
                                    if family in usage_by_family
                                    else 0
                                ),
                                unsubmitted_leaf_count=(
                                    usage_by_family[family].unsubmitted_request_count
                                    if family in usage_by_family else 0
                                ),
                            )
                            for family in families
                        ),
                    )
                )
        improvement_sources = tuple(signal_source_items)
        action_completed = tuple(
            snapshot
            for snapshot in completed
            if _timestamp(
                snapshot.task.finished_at,
                "action_effect_finished_at_invalid",
            )
            <= evidence_cutoff
        )
        action_evidence = build_learning_evidence(action_completed)
        action_mutation_evidence = build_mutation_learning_evidence(
            action_evidence,
            planning_mutations,
        )
        targets_by_parent = {
            record.parent_task_id: record for record in optimization_targets.records
        }
        action_strategies = build_action_strategies(
            action_evidence,
            action_mutation_evidence,
            tuple(
                ActionRequest(
                    parent_task_id=source.branch_task_id,
                    target_name=target.name,
                    candidate_actions=tuple(
                        capacity.family for capacity in source.family_capacities
                    ),
                )
                for source in improvement_sources
                for target in targets_by_parent[source.branch_task_id].targets
            ),
            seed_root_task_ids=tuple(
                seed.root_task_id
                for seed in list_signal_seeds(connection)
                if _timestamp(
                    seed.promoted_at,
                    "action_effect_seed_timestamp_invalid",
                )
                <= evidence_cutoff
            ),
            task_runs=tuple(
                TaskRunEvidence(task_id=link.task_id, run_id=link.run_id)
                for link in list_all_automated_run_backtests(connection)
            ),
            sc_observation_start=evidence_cutoff - timedelta(days=30),
            quality_observation_start=evidence_cutoff - timedelta(days=30),
            explicit_self_correlations=explicit_checks,
        )
        rotation_key = f"{run.run_id}:{cycle_number}"
        source_allocation = allocate_backtest_sources(
            requested_count=requested_backtests,
            minimum_exploration_count=effective_exploration_reserve,
            improvement_sources=improvement_sources,
            settings_evidence=parent_evidence,
            optimization_targets=optimization_targets,
            action_strategies=action_strategies,
            account_scope=run.account_scope,
            rotation_key=rotation_key,
            direction_validation_count=len(direction_candidates),
            self_correlation_percent=0 if run.optimization_only else allocation_policy.self_correlation_percent,
            direction_validation_percent=0 if run.optimization_only else allocation_policy.direction_validation_percent,
            optimization_only=run.optimization_only,
            max_family_attempts_per_parent=MAX_FAMILY_ATTEMPTS_PER_PARENT_PER_CYCLE,
        )
        if run.optimization_only and source_allocation.requested_count == 0:
            raise OptimizationCandidatesExhausted("optimization_candidates_exhausted")
        existing_formulas = (
            tuple(task.formula for task in reserved_tasks)
            + submitted_formula_identities.formulas
        )
        candidate_plan = build_cycle_candidates(
            catalog,
            settings_policy,
            cycle_number=cycle_number,
            requested_generation_count=run.generation_count,
            requested_backtest_count=source_allocation.requested_count,
            exploration_seed_attempt_multiplier=(
                run.exploration_seed_attempt_multiplier
            ),
            source_allocation=source_allocation,
            improvement_pools=improvement_pools,
            exploration_field_candidates=exploration_fields,
            group_candidates=groups,
            existing_formulas=existing_formulas,
            seed_start=_cycle_seed_start(run.run_id, cycle_number),
            direction_candidates=direction_candidates,
            idea_pool=idea_pool,
            idea_percent=idea_percent,
            combo_variants=combo_variants,
        )
        selected_candidates = candidate_plan.candidates
    prepared = prepare_automated_candidate_backtest_batch(
        database_path,
        run_id=run.run_id,
        candidates=tuple(
            AutomatedCandidateBacktest(
                candidate=item.candidate,
                settings=item.settings,
                quality_root_task_id=item.quality_root_task_id,
                idea=item.idea,
            )
            for item in selected_candidates
        ),
        created_at=created_at,
        cycle_number=cycle_number,
    )

    phase(cycle_number, 2, f"筛选完成，已冻结本轮 {len(prepared)} 条回测任务")
    return AutomatedCyclePlan(
        run_id=run.run_id,
        cycle_number=cycle_number,
        planned_source_allocation=source_allocation,
        catalog_fingerprint=catalog.fingerprint,
        requested_generation_count=run.generation_count,
        requested_backtest_count=requested_backtests,
        exploration_backtest_count=candidate_plan.exploration_backtest_count,
        structural_evolution_backtest_count=(
            candidate_plan.structural_evolution_backtest_count
        ),
        local_polishing_backtest_count=candidate_plan.local_polishing_backtest_count,
        backtests=tuple(
            sorted(
                prepared,
                key=lambda item: (
                    item.task.formula_fingerprint,
                    item.task.settings_json,
                ),
            )
        ),
        recovered=False,
        signal_duplicates=signal_duplicates,
    )


def _prepare_sc_research_cycle(
    database_path: str | Path, run: AutomatedRunRecord, *, cycle_number: int, created_at: str,
) -> AutomatedCyclePlan:
    from execution.sc_research import SelfCorrelationResearchPlan
    plan = SelfCorrelationResearchPlan.from_json(run.self_correlation_plan_json)
    candidates = plan.candidates[(cycle_number - 1) * 2:cycle_number * 2]
    if len(candidates) != 2:
        raise ValueError("sc_research_cycle_invalid")
    settings = BacktestSettings.from_platform_dict(json.loads(plan.settings_json))
    prepared = prepare_automated_candidate_backtest_batch(
        database_path, run_id=run.run_id,
        candidates=tuple(AutomatedCandidateBacktest(c, settings) for c in candidates),
        created_at=created_at, cycle_number=cycle_number,
    )
    phase(cycle_number, 2, "SC 定向研究：已冻结本批两条任务，共用原父代额度")
    return AutomatedCyclePlan(
        run_id=run.run_id, cycle_number=cycle_number, planned_source_allocation=None,
        catalog_fingerprint=plan.catalog_fingerprint, requested_generation_count=2,
        requested_backtest_count=2, exploration_backtest_count=0,
        structural_evolution_backtest_count=0, local_polishing_backtest_count=0,
        backtests=tuple(sorted(prepared, key=lambda s: (s.task.formula_fingerprint, s.task.settings_json))),
        recovered=False,
    )


def _required_snapshots(
    connection: sqlite3.Connection,
    links: tuple[AutomatedRunBacktestRecord, ...],
) -> tuple[BacktestSnapshot, ...]:
    snapshots: list[BacktestSnapshot] = []
    for link in links:
        snapshot = get_backtest_task(connection, link.task_id)
        if snapshot is None:
            raise ValueError("automated_run_backtest_task_missing")
        snapshots.append(snapshot)
    return tuple(snapshots)


def _action_evidence_cutoff(
    created_at: str,
    current_snapshots: tuple[BacktestSnapshot, ...],
) -> datetime:
    requested = _timestamp(created_at, "action_effect_cutoff_invalid")
    if not current_snapshots:
        return requested
    existing_values = {snapshot.task.created_at for snapshot in current_snapshots}
    if len(existing_values) != 1:
        raise ValueError("automated_cycle_recovery_created_at_conflict")
    return _timestamp(
        existing_values.pop(),
        "automated_cycle_recovery_created_at_invalid",
    )


def _eligible_improvement_parent_task_ids(
    parent_task_ids: tuple[str, ...],
    *,
    account_scope: str,
    settings_evidence: ParentSettingsEvidenceSet,
    optimization_targets: ParentOptimizationTargetSet,
    qualified_parent_task_ids: tuple[str, ...],
) -> tuple[str, ...]:
    settings_by_parent = {
        record.parent_task_id: record
        for record in settings_evidence.records
        if record.account_scope == account_scope
    }
    target_records_by_parent = {
        record.parent_task_id: record
        for record in optimization_targets.records
        if record.account_scope == account_scope
    }
    qualified_parent_ids = set(qualified_parent_task_ids)
    return tuple(
        parent_task_id
        for parent_task_id in parent_task_ids
        if (settings := settings_by_parent.get(parent_task_id)) is not None
        and (targets := target_records_by_parent.get(parent_task_id)) is not None
        and settings.settings_key == targets.settings_key
        and (parent_task_id in qualified_parent_ids or bool(targets.targets))
    )


def _required_running_run(
    connection: sqlite3.Connection,
    run_id: str,
) -> AutomatedRunRecord:
    run = get_automated_run(connection, run_id)
    if run is None:
        raise ValueError("automated_run_missing")
    if run.status != "running":
        raise ValueError("automated_run_status_invalid")
    return run


def _validate_frozen_cycle(run, snapshots: tuple[BacktestSnapshot, ...]) -> None:
    policy = BacktestSettingsPolicy.from_config_dict(
        json.loads(run.settings_policy_json)
    )
    for snapshot in snapshots:
        task = snapshot.task
        if (
            task.account_scope != run.account_scope
            or not policy.allows(
                BacktestSettings.from_platform_dict(json.loads(task.settings_json))
            )
            or parse_formula(task.formula).fingerprint != task.formula_fingerprint
            or backtest_request_fingerprint(
                account_scope=task.account_scope,
                formula=task.formula,
                settings_json=task.settings_json,
            )
            != task.request_fingerprint
        ):
            raise ValueError("automated_cycle_recovery_identity_conflict")


def _cycle_seed_start(run_id: str, cycle_number: int) -> int:
    return _stable_seed(f"{run_id}:{cycle_number}")


def _stable_seed(identity: str) -> int:
    return int.from_bytes(sha256(identity.encode("utf-8")).digest()[:8], "big")


def _learned_prescriptions(
    mutations: tuple[BacktestMutationRecord, ...],
    completed_by_task_id: dict[str, BacktestSnapshot],
    *,
    account_scope: str,
    observed_at: datetime,
    connection: sqlite3.Connection | None = None,
) -> dict[str, tuple[str, ...]]:
    """Problem -> actions, from this account's mutations finished in the learning window.

    With a connection, an apparent cure whose PnL is identical to its parent's is not
    counted (see IDENTICAL_PNL_CORRELATION).
    """
    window_start = observed_at - timedelta(days=LEARNING_WINDOW_DAYS)
    recent: list[tuple[datetime, BacktestMutationRecord]] = []
    for mutation in mutations:
        child = completed_by_task_id.get(mutation.child_task_id)
        parent = completed_by_task_id.get(mutation.parent_task_id)
        if (child is None or parent is None or child.result is None or parent.result is None
                or child.task.account_scope != account_scope or not child.task.finished_at):
            continue
        try:
            finished = datetime.fromisoformat(child.task.finished_at)
        except ValueError:
            continue
        if finished.utcoffset() is None or not window_start <= finished <= observed_at:
            continue
        recent.append((finished, mutation))
    recent.sort(key=lambda item: (item[0], item[1].child_task_id), reverse=True)
    outcomes = []
    cured: list[tuple[int, BacktestMutationRecord]] = []
    for _, mutation in recent[:MAX_LEARNING_OUTCOMES]:
        outcome = mutation_outcome(completed_by_task_id[mutation.parent_task_id].result,
                                   completed_by_task_id[mutation.child_task_id].result,
                                   mutation.action)
        if outcome is not None:
            if outcome.cured:
                cured.append((len(outcomes), mutation))
            outcomes.append(outcome)
    if cured and connection is not None:
        # Only apparent cures need the PnL check, so the curves read stay few.
        alpha = {task_id: completed_by_task_id[task_id].task.platform_alpha_id
                 for _, mutation in cured for task_id in (mutation.parent_task_id, mutation.child_task_id)}
        correlations = PnlCorrelations(list_pnl_series(
            connection, account_scope=account_scope,
            platform_alpha_ids=frozenset(value for value in alpha.values() if value)))
        for index, mutation in cured:
            parent_alpha, child_alpha = alpha[mutation.parent_task_id], alpha[mutation.child_task_id]
            value = None if not parent_alpha or not child_alpha else correlations.correlation(
                (account_scope, parent_alpha), (account_scope, child_alpha),
                minimum_intervals=MIN_CORRELATION_INTERVALS, calendar_years=CORRELATION_CALENDAR_YEARS)
            outcomes[index] = mutation_outcome(
                completed_by_task_id[mutation.parent_task_id].result,
                completed_by_task_id[mutation.child_task_id].result,
                mutation.action, parent_child_correlation=value)
    return learn_prescriptions(outcomes)


# Regions that span several countries; elsewhere country and currency are one group.
_MULTI_COUNTRY_REGIONS = frozenset({"GLB", "EUR", "ASI", "AMR"})
# market groups the whole universe in every region.
_SINGLE_GROUP_FIELDS = frozenset({"market"})
_COUNTRY_GROUP_FIELDS = frozenset({"country", "currency"})


def meaningful_groups(catalog: GenerationCatalog) -> tuple[str, ...]:
    """Group fields that split the universe: a one-group field makes group_zscore(x, g)
    the plain zscore(x) (group_zscore(...,country) matched its USA parent at 0.998)."""
    single = _SINGLE_GROUP_FIELDS | (
        frozenset() if catalog.context.region in _MULTI_COUNTRY_REGIONS else _COUNTRY_GROUP_FIELDS)
    return tuple(field.field_id for field in catalog.fields
                 if field.field_type == "GROUP" and field.field_id not in single)


def profiled_non_signals(loaded) -> frozenset[str]:
    """Fields the profile marks as codes, constants or mechanical factors (adjfactor):
    as a mutation ingredient such a field adds nothing (2026-10-22: +ts_quantile(adjfactor,5)
    matched its parent at 1.000). Without profiles nothing is excluded."""
    if loaded is None:
        return frozenset()
    return frozenset(field_id for field_id, profile in loaded[0].profiles.items()
                     if profile.excluded is not None)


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
