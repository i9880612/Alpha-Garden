"""Submission is the event. Neither backtesting nor combining signals retires a family."""
import pytest

from execution.backtests import prepare_backtest_task, record_submission_accepted
from execution.idea_planning import load_combo_pool
from execution.quality_research import load_quality_budgets, reserve_quality_task
from execution.retirement import load_retirement
from execution.seeds import load_signal_frontiers, synchronize_signal_seeds
from generation.combo_enhancement import COMBO_ENHANCEMENT
from generation.ideas import COMBO_TEMPLATE_ID
from persistence.backtests import BacktestMutationRecord, create_backtest_mutation
from persistence.database import open_database
from persistence.formula_ideas import FormulaIdeaRecord, record_formula_idea
from persistence.seeds import list_signal_seeds
from persistence.submissions import PlatformSubmittedAlphaRecord, record_platform_submitted_alphas
from tests.execution.console_fixture import make_console_reader
from tests.execution.test_qualified_archive import (
    FINISHED, complete_candidate, prepare_candidate,
)


def submit(c, snapshot):
    task = snapshot.task
    detail = {"id": task.platform_alpha_id, "status": "ACTIVE", "hidden": False,
              "dateSubmitted": FINISHED, "regular": {"code": task.formula}, "is": {"sharpe": 1.5}}
    record_platform_submitted_alphas(c, (PlatformSubmittedAlphaRecord(
        task.account_scope, task.platform_alpha_id, task.formula, "ACTIVE", FINISHED, False,
        detail, FINISHED),))


def signal(c, text, *, parent=None, action="edit", template=None, account="group-account",
           delay=1, stamp=FINISHED):
    s = prepare_backtest_task(c, account_scope=account, formula=text, settings={"delay": delay}, created_at=stamp)
    key = s.task.task_id
    if parent:
        create_backtest_mutation(c, BacktestMutationRecord(
            key, parent.task.task_id, action, "formula", parent.task.formula, s.task.formula))
    if template:
        record_formula_idea(c, FormulaIdeaRecord(key, template, "test", ("close",), "synthetic"))
    return complete_candidate(c, record_submission_accepted(c, key, remote_id="sim-" + key, observed_at=stamp))


def test_weighted_semantic_combo_retires_only_its_actual_inputs(tmp_path):
    from generation.ideas import IdeaVariant, build_combo_variant
    from generation.parser import parse_formula
    from tests.generation.test_ideas import _catalog

    reader = make_console_reader(tmp_path)
    with open_database(reader.paths.database) as c:
        a = signal(c, "-(rank(close)-0.5)*ts_rank(volume,22)", template="logic_a")
        b = signal(c, "rank(income)", template="value")
        same_field = signal(c, "rank(close)", template="reversal")
        left = IdeaVariant("logic_a", "price_action", "test", ("close", "volume"), None,
                           parse_formula(a.task.formula).expression)
        right = IdeaVariant("value", "valuation", "test", ("income",), None,
                            parse_formula(b.task.formula).expression)
        pair = build_combo_variant(left, right, _catalog(), weights=(1.3, 1.0))
        assert pair is not None
        winner = signal(c, pair.formula, template=COMBO_TEMPLATE_ID)
        assert not load_retirement(c).task_ids
        submit(c, winner)
        closed = load_retirement(c).task_ids
        assert {a.task.task_id, b.task.task_id, winner.task.task_id} == closed
        assert same_field.task.task_id not in closed


def test_grandchild_retires_both_siblings_and_closes_budgets_without_changing_usage(tmp_path):
    reader = make_console_reader(tmp_path)
    with open_database(reader.paths.database) as c:
        p = complete_candidate(c, prepare_candidate(c))
        synchronize_signal_seeds(c)
        child = complete_candidate(c, prepare_candidate(c, parent=p))
        sibling = complete_candidate(c, prepare_candidate(c, parent=p))
        winner = complete_candidate(c, prepare_candidate(c, parent=child))
        reserve_quality_task(c, parent=p, child_task_id=child.task.task_id, root_task_id=p.task.task_id)
        assert load_signal_frontiers(c).active_branch_task_ids
        assert not load_retirement(c).task_ids
        submit(c, winner)
        submit(c, winner)
        assert not load_signal_frontiers(c).active_branch_task_ids
        assert not load_signal_frontiers(c, optimization_only=True).active_branch_task_ids
        assert not synchronize_signal_seeds(c)
        assert [s.root_task_id for s in list_signal_seeds(c)] == [p.task.task_id]
        budgets = load_quality_budgets(c, (p, child, sibling, winner))
        assert all(b.attempted == 1 and b.available == b.unspent == 0 for b in budgets.values())
        with pytest.raises(ValueError, match="quality_lineage_budget_exhausted"):
            reserve_quality_task(c, parent=p, child_task_id=sibling.task.task_id, root_task_id=p.task.task_id)
    rows = reader.seeds()["items"]
    assert len(rows) == 1 and rows[0]["attempts_used"] == 2 and rows[0]["attempts_remaining"] == 0
    assert reader.seeds(mode="normal")["total"] == 0
    assert all(r["attempts_remaining"] == 0 for r in reader.formulas()["items"])


def test_only_real_nested_inputs_retire_and_old_mixes_do_not_spread_retirement(tmp_path):
    reader = make_console_reader(tmp_path)
    with open_database(reader.paths.database) as c:
        a = signal(c, "rank(close)", template="reversal")
        b = signal(c, "rank(open)", template="momentum")
        other = signal(c, "rank(volume)", template="abnormal_volume")
        unused = signal(c, "rank(vwap)", template="mean_deviation")
        different = signal(c, "rank(close)", account="elsewhere")
        synchronize_signal_seeds(c)
        sibling = signal(c, "rank(high)", parent=a)
        mix = signal(c, "rank(close)-0.5*rank(open)", template=COMBO_TEMPLATE_ID)
        previous_mix = signal(c, "rank(close)+rank(vwap)", template=COMBO_TEMPLATE_ID)
        main = signal(c, "ts_mean(low,5)")
        winner = signal(c, "zscore(ts_mean(low,5))+0.5*zscore(rank(close)-0.5*rank(open))",
                        parent=main, action=COMBO_ENHANCEMENT)
        assert not load_retirement(c).task_ids
        submit(c, winner)
        retirement = load_retirement(c)
        assert retirement.task_ids == {s.task.task_id for s in (a, b, main, sibling, winner, mix)}
        assert previous_mix.task.task_id in retirement.combo_task_ids
        assert different.task.task_id not in retirement.combo_task_ids
        assert retirement.blocks_combo("group-account", "rank(high)+rank(volume)")
        assert retirement.blocks_combo("group-account", "rank(vwap)+0.2*rank(open)", parent="rank(vwap)")
        assert not retirement.blocks_combo("group-account", "rank(vwap)+rank(volume)")
        pool = load_combo_pool(c, account_scope="group-account")
        assert {p.variant.formula for p in pool.parents} == {other.task.formula, unused.task.formula}


def test_removed_ingredient_shared_field_and_ambiguous_provenance_are_not_evidence(tmp_path):
    reader = make_console_reader(tmp_path)
    with open_database(reader.paths.database) as c:
        x = signal(c, "rank(close)", template="a")
        y = signal(c, "rank(open)", template="b")
        copy = signal(c, "rank(open)", template="b", delay=2)
        not_used = signal(c, "rank(high)", template="c")
        parent = signal(c, "rank(close)+rank(open)", template=COMBO_TEMPLATE_ID)
        modified = signal(c, "rank(ts_mean(close,5))+rank(open)", parent=parent)
        submit(c, modified)
        assert load_retirement(c).task_ids == {parent.task.task_id, modified.task.task_id}
        assert {x.task.task_id, y.task.task_id, copy.task.task_id, not_used.task.task_id}.isdisjoint(
            load_retirement(c).combo_task_ids)


def test_new_task_key_cannot_reopen_an_already_retired_signal(tmp_path):
    reader = make_console_reader(tmp_path)
    with open_database(reader.paths.database) as c:
        p = signal(c, "rank(open)")
        synchronize_signal_seeds(c)
        submit(c, signal(c, "rank(close)", parent=p))
        repeat = signal(c, "rank(open)", delay=2, template="intraday")
        other = signal(c, "rank(open)", account="other")
        assert repeat.task.task_id in load_retirement(c).task_ids
        assert other.task.task_id not in load_retirement(c).task_ids
        assert repeat.task.task_id not in {r.root_task_id for r in synchronize_signal_seeds(c)}
