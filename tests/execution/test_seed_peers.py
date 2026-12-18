"""Forward-only admission. All completions and confirmations are synthetic."""
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import pytest

from execution.backtests import prepare_backtest_task, record_submission_accepted
from execution.quality_research import load_quality_budgets
from execution.retirement import load_retirement
from execution.seed_peers import RETIREMENT_POLICY_FROM
from execution.seeds import load_signal_frontiers, synchronize_signal_seeds
from generation.financial_logic import parse_logic
from persistence.backtests import BacktestMutationRecord, create_backtest_mutation
from persistence.database import open_database
from persistence.formula_ideas import FormulaIdeaRecord, record_formula_idea
from persistence.logic_library import edit_library, store_logic
from persistence.seeds import list_signal_seeds
from tests.execution import test_qualified_archive as fixture
from tests.execution.console_fixture import make_console_reader
from tests.execution.test_idea_planning import install_catalog
from tests.execution.test_retirement import submit
from tests.learning.test_seed_correlation import independent_series


@pytest.fixture
def connection(tmp_path):
    reader = make_console_reader(tmp_path)
    with open_database(reader.paths.database) as db:
        install_catalog(db, fields=("close", "open", "volume"))
        yield db


def complete(db, formula, *, offset, template="reversal", curve="root", parent=None,
             delay=1, sharpe=1.4, qualified=False):
    stamp = (RETIREMENT_POLICY_FROM + timedelta(hours=offset)).isoformat()
    pending = prepare_backtest_task(db, account_scope="lab-account", formula=formula,
                                    settings={"delay": delay}, created_at=stamp)
    key = pending.task.task_id
    if parent:
        create_backtest_mutation(db, BacktestMutationRecord(
            key, parent.task.task_id, "structural", "formula", parent.task.formula, formula))
    elif template:
        record_formula_idea(db, FormulaIdeaRecord(key, template, "price_action", ("close",), "signal"))
    pending = record_submission_accepted(db, key, remote_id="sim-" + key, observed_at=stamp)

    def series(alpha):
        return replace(independent_series(curve, "lab-account"), platform_alpha_id=alpha)

    with patch.object(fixture, "FINISHED", stamp), patch.object(fixture, "independent_series", series):
        return fixture.complete_candidate(db, pending, sharpe=sharpe, qualified=qualified)


def retired_root(db, *, retirement=-1, template="reversal"):
    old = complete(db, "ts_mean(close,5)", offset=retirement-2, template=template)
    synchronize_signal_seeds(db)
    child = complete(db, "rank(volume)", offset=retirement, curve="submitted", parent=old, qualified=True)
    with patch("tests.execution.test_retirement.FINISHED", child.task.finished_at):
        submit(db, child)
    return old


def test_history_stays_closed_but_new_logic_can_enter_once(connection):
    old = retired_root(connection)
    past = complete(connection, "rank(open)", template="momentum", offset=-0.5)
    assert not synchronize_signal_seeds(connection, candidate_task_ids=(past.task.task_id,))
    assert not synchronize_signal_seeds(connection)
    first = complete(connection, "rank(close)", offset=1, template="momentum", sharpe=1.6)
    other = complete(connection, "rank(ts_delta(close,5))", offset=2, template="quality")
    created = synchronize_signal_seeds(connection)
    assert [record.root_task_id for record in created] == [first.task.task_id]
    assert not synchronize_signal_seeds(connection, candidate_task_ids=(other.task.task_id,))
    assert {s.root_task_id for s in list_signal_seeds(connection)} == {old.task.task_id, first.task.task_id}
    budgets = load_quality_budgets(connection, (old, first))
    assert budgets[old.task.task_id].available == 0
    assert budgets[first.task.task_id].root_task_id == first.task.task_id
    assert load_signal_frontiers(connection).active_branch_task_ids == (first.task.task_id,)


def test_later_retirement_does_not_reopen_a_previously_blocked_task(connection):
    retired_root(connection, retirement=2)
    complete(connection, "rank(open)", offset=1, template="momentum")
    assert not synchronize_signal_seeds(connection)
    assert not synchronize_signal_seeds(connection)


def test_stronger_replacement_preserves_retired_reference_for_next_candidate(connection):
    old = retired_root(connection)
    active = complete(connection, "rank(open)", offset=1, template="momentum", curve="live")
    assert synchronize_signal_seeds(connection)[0].root_task_id == active.task.task_id
    stronger = complete(connection, "rank(close)", offset=2, template="momentum", curve="live", sharpe=1.8)
    complete(connection, "ts_mean(close,10)", offset=2, sharpe=1.6)
    assert [s.root_task_id for s in synchronize_signal_seeds(connection)] == [stronger.task.task_id]
    assert {s.root_task_id for s in list_signal_seeds(connection)} == {old.task.task_id, stronger.task.task_id}


@pytest.mark.parametrize("formula,template,delay,curve,admit", [
    ("ts_mean(close,10)", "reversal", 1, "root", False),
    ("ts_mean(close,10)", "reversal", 1, "independent", True),
    ("ts_mean(close,10)", "reversal", 2, "root", True),
    ("ts_mean(close,10)", "momentum", 1, "root", True),
    ("ts_mean(close,10)", None, 1, "root", False),
    ("ts_mean(open,10)", None, 1, "root", True),
    ("ts_mean(close,10)*2", "reversal", 1, "root", True),
    ("ts_mean(open,10)", "reversal", 1, "root", True),
    ("ts_delta(close,5)", "reversal", 1, "root", True),
    ("ts_mean(close,5)", "reversal", 2, "root", False),
])
def test_only_matching_window_variant_or_retired_alias_is_rejected(connection, formula, template, delay, curve, admit):
    old = retired_root(connection)
    candidate = complete(connection, formula, offset=0, template=template, delay=delay, curve=curve, sharpe=1.8)
    new = synchronize_signal_seeds(connection, candidate_task_ids=(candidate.task.task_id,))
    assert bool(new) is admit
    assert old.task.task_id in load_retirement(connection).task_ids


@pytest.mark.parametrize("offset,active", [(-0.5, True), (1, False)])
def test_window_only_quality_lineage_respects_original_creation_time(connection, offset, active):
    retired_root(connection)
    other = complete(connection, "ts_mean(close,10)", offset=offset, qualified=True)
    assert not synchronize_signal_seeds(connection)
    parents = load_signal_frontiers(connection, optimization_only=True).active_branch_task_ids
    assert (other.task.task_id in parents) is active


@pytest.mark.parametrize("forecast,admit", [(5, False), (20, True)])
def test_custom_claim_ignores_observation_window_but_preserves_forecast(connection, forecast, admit):
    database = connection.execute("PRAGMA database_list").fetchone()[2]
    before = {"name": "反转", "hypothesis": "过去涨幅较大的股票未来相对收益偏低",
              "claim": {"concept": "股价", "behavior": "return", "horizon": 5,
                        "reference": "cross_section", "direction": "negative",
                        "forecast": 5, "condition": None}}
    after = {**before, "claim": {**before["claim"], "horizon": 10, "forecast": forecast}}
    with edit_library(database) as library:
        for data in (before, after):
            store_logic(library, "lab-account", parse_logic(data).template_id, True, {"logic": data})
    retired_root(connection, template=parse_logic(before).template_id)
    complete(connection, "ts_mean(close,10)", offset=1, template=parse_logic(after).template_id)
    assert bool(synchronize_signal_seeds(connection)) is admit
