"""Synthetic history and an offline platform double. No production credentials or SQLite files."""
from dataclasses import replace
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alpha_garden.cli import run
from execution.backtests import prepare_backtest_task, record_submission_accepted
from execution.catalog import load_generation_catalog
from execution.retirement import load_retirement
from execution.reuse import reuse_result
from execution.seeds import load_signal_frontiers
from generation.parser import parse_formula
from persistence.backtests import (
    BacktestMutationRecord, create_backtest_mutation, get_backtest_task, list_backtest_tasks,
)
from persistence.catalog import get_platform_catalog_sync
from persistence.database import open_database, read_database
from persistence.formula_ideas import FormulaIdeaRecord, get_formula_idea, record_formula_idea
from persistence.pnl import list_pnl_series
from persistence.schema import initialize_database_schema
from persistence.seeds import list_signal_seeds
from persistence.submission_checks import get_submission_check
from persistence.submitted_sync import complete_submitted_sync
from selection.settings import choose_backtest_settings, load_backtest_settings_policy
from tests.execution.console_fixture import make_console_reader
from tests.execution.test_qualified_archive import CREATED, STARTED, FINISHED, ARCHIVED, complete_candidate
from tests.execution.test_retirement import submit
from worldquant.backtests import BacktestCheck, BacktestDetail, BacktestYearlyStat

ACCOUNT = "group-account"


@pytest.fixture
def history(tmp_path, monkeypatch):
    paths = make_console_reader(tmp_path).paths
    source = tmp_path / "research.sqlite3"
    with open_database(paths.database) as target:
        complete_submitted_sync(target, account_scope=ACCOUNT, alpha_ids=(), completed_at=FINISHED)
        catalog = load_generation_catalog(target, get_platform_catalog_sync(target).context, account_scope=ACCOUNT)
        settings = choose_backtest_settings(parse_formula("rank(close)").expression,
                                             catalog, load_backtest_settings_policy(paths.settings)).as_platform_dict()

    def complete(db, formula, name, family, fields, *, pair=False):
        task = prepare_backtest_task(db, account_scope=ACCOUNT, formula=formula, settings=settings,
                                     created_at=FINISHED if pair else CREATED).task
        pending = record_submission_accepted(db, task.task_id, remote_id="simulation-" + name,
                                              observed_at=FINISHED if pair else STARTED)
        snapshot = complete_candidate(db, pending)
        record_formula_idea(db, FormulaIdeaRecord(task.task_id, name, family, fields, "test idea"))
        return snapshot

    with open_database(paths.database) as target:
        left = complete(target, "rank(close)", "quality", "quality", ("close",))
        complete(target, "rank(open)", "revision", "analyst", ("open",))
    with open_database(source) as origin:
        initialize_database_schema(origin)
        item = complete(origin, "rank(close)+rank(open)", "combo", "combo", ("close", "open"), pair=True)
        payload = {"is": {"checks": [{"name": c.name, "result": "PASS", "value": .3} for c in item.result.checks]}}
        origin.execute("UPDATE submission_checks SET payload_json=?, attempt_count=2", (json.dumps(payload),))
        series, = list_pnl_series(origin)
    client = Mock()
    factory = Mock(return_value=client)
    monkeypatch.setattr("execution.reuse.WorldQuantClient", factory)
    monkeypatch.setattr("execution.reuse.sleep", lambda seconds: None)
    r = item.result
    client.fetch_backtest_detail.return_value = BacktestDetail(
        item.task.platform_alpha_id, r.sharpe, r.fitness, r.turnover, r.returns, r.drawdown, r.margin,
        r.book_size, r.pnl, tuple(BacktestCheck(c.name, c.status, c.threshold, c.actual, c.platform_date)
                                 for c in r.checks), grade=r.grade)
    client.fetch_backtest_yearly_stats.return_value = SimpleNamespace(state="ready", stats=tuple(
        BacktestYearlyStat(y.year, y.pnl, y.book_size, y.turnover, y.sharpe, y.returns, y.drawdown,
                           y.margin, y.fitness, y.long_count, y.short_count, y.stage) for y in item.yearly_stats))
    client.fetch_pnl.return_value = SimpleNamespace(points=series.points, retry_after_seconds=None)
    client.fetch_formal_submission_check.return_value = SimpleNamespace(payload=payload, retry_after_seconds=None)

    def reuse():
        return reuse_result(paths.database, source, alpha_id=item.task.platform_alpha_id,
                            environment=paths.environment, settings=paths.settings, apply=True)

    return SimpleNamespace(paths=paths, source=source, item=item, left=left, series=series, client=client,
                           payload=payload, factory=factory, settings=settings, complete=complete, reuse=reuse)


def test_preview_import_replay_and_daily_reuse(history):
    h = history
    args = ["reuse-result", h.item.task.platform_alpha_id, "--source", str(h.source),
            "--database", str(h.paths.database), "--settings", str(h.paths.settings), "--env", str(h.paths.environment)]
    before = h.source.read_bytes()
    assert run(args) == 0
    h.factory.assert_not_called()
    with read_database(h.paths.database) as db:
        assert not list_signal_seeds(db) and len(list_backtest_tasks(db)) == 2
    assert run(args + ["--apply"]) == 0
    assert h.reuse() == "existing"
    h.factory.assert_called_once()
    h.client.submit_backtest.assert_not_called()
    h.client.submit_formal_alpha.assert_not_called()
    assert before == h.source.read_bytes()
    key = h.item.task.task_id
    with open_database(h.paths.database) as db:
        assert get_backtest_task(db, key) == h.item
        assert get_formula_idea(db, key).template_id == "combo"
        assert get_submission_check(db, key).attempt_count == 1
        assert [s.root_task_id for s in list_signal_seeds(db)] == [key]
        assert not load_retirement(db).task_ids
        for opt in (True, False):
            assert key in load_signal_frontiers(db, optimization_only=opt).active_branch_task_ids
        repeated = prepare_backtest_task(db, account_scope=ACCOUNT, formula=h.item.task.formula,
                                          settings=h.settings, created_at=ARCHIVED)
        assert repeated == h.item and len(list_backtest_tasks(db)) == 3


@pytest.mark.parametrize("reason", ["wrong_account", "identity", "missing_leg", "mutation", "source_pending"])
def test_invalid_history_rejected_before_platform(history, reason):
    h = history
    with open_database(h.source) as db:
        if reason == "wrong_account":
            db.execute("UPDATE backtest_tasks SET account_scope='other'")
        if reason == "identity":
            db.execute("UPDATE backtest_tasks SET request_fingerprint='wrong'")
        if reason == "mutation":
            parent = h.complete(db, "rank(high)", "quality", "quality", ("high",))
            create_backtest_mutation(db, BacktestMutationRecord(h.item.task.task_id, parent.task.task_id,
                "structural", "formula", parent.task.formula, h.item.task.formula))
        if reason == "source_pending":
            db.execute("UPDATE submission_checks SET payload_json='{}'")
    if reason == "missing_leg":
        with open_database(h.paths.database) as db:
            db.execute("DELETE FROM formula_ideas WHERE task_id=?", (h.left.task.task_id,))
    with pytest.raises(ValueError, match="reuse_"):
        h.reuse()
    h.factory.assert_not_called()


@pytest.mark.parametrize("reason", ["metric", "year", "curve", "curve_pending", "checks", "sc", "seed_write"])
def test_unverified_or_partial_import_leaves_no_research_facts(history, reason):
    h = history
    if reason == "metric":
        detail = h.client.fetch_backtest_detail
        detail.return_value = replace(detail.return_value, sharpe=3.1)
    if reason == "year":
        years = h.client.fetch_backtest_yearly_stats.return_value
        years.stats = (replace(years.stats[0], year=2024),)
    if reason == "curve":
        h.client.fetch_pnl.return_value.points = h.series.points[:-1]
    if reason == "curve_pending":
        h.client.fetch_pnl.return_value.points = None
    if reason == "checks":
        h.client.fetch_formal_submission_check.return_value.payload = {}
    if reason == "sc":
        for check in h.payload["is"]["checks"]:
            check["value"] = .7
    if reason == "seed_write":
        with open_database(h.paths.database) as db:
            db.execute("CREATE TRIGGER deny_seed BEFORE INSERT ON signal_seeds "
                       "BEGIN SELECT RAISE(ABORT, 'seed insertion failed'); END")
    with pytest.raises((ValueError, sqlite3.IntegrityError), match="reuse_|seed insertion failed"):
        h.reuse()
    if reason == "curve_pending":
        h.client.fetch_pnl.assert_called_once()
    with read_database(h.paths.database) as db:
        assert not list_signal_seeds(db) and len(list_backtest_tasks(db)) == 2
        assert get_submission_check(db, h.item.task.task_id) is None
        assert get_formula_idea(db, h.item.task.task_id) is None
        assert h.series not in list_pnl_series(db)


def test_recheck_preserves_original_pending_sc_and_only_submission_retires_inputs(history):
    h = history
    with open_database(h.source) as db:
        db.execute("UPDATE backtest_checks SET status='PENDING' WHERE check_name='SELF_CORRELATION'")
    assert h.reuse() == "imported"
    key = h.item.task.task_id
    with open_database(h.paths.database) as db:
        original = get_backtest_task(db, key)
        assert {c.status for c in original.result.checks if c.name == "SELF_CORRELATION"} == {"PENDING"}
        assert json.loads(get_submission_check(db, key).payload_json) == h.payload
        assert not load_retirement(db).task_ids
        submit(db, original)
        assert load_retirement(db).task_ids == {t.task_id for t in list_backtest_tasks(db)}
    assert h.reuse() == "existing"
    h.factory.assert_called_once()
    with read_database(h.paths.database) as db:
        assert not load_signal_frontiers(db, optimization_only=True).active_branch_task_ids


def test_retired_input_during_platform_read_blocks_admission(history):
    h = history

    def retire_input():
        with open_database(h.paths.database) as db:
            submit(db, h.left)

    h.client.authenticate.side_effect = retire_input
    with pytest.raises(ValueError, match="reuse_combo_source"):
        h.reuse()
    with read_database(h.paths.database) as db:
        assert not list_signal_seeds(db) and len(list_backtest_tasks(db)) == 2


def test_same_formula_as_an_existing_request_with_different_alpha_is_a_conflict(history):
    h = history
    with open_database(h.paths.database) as db:
        h.complete(db, h.item.task.formula, "combo", "combo", ("close", "open"))
        db.execute("UPDATE backtest_tasks SET platform_alpha_id='other' WHERE task_id=?", (h.item.task.task_id,))
    with pytest.raises(ValueError, match="reuse_identity_conflict"):
        h.reuse()
    h.factory.assert_not_called()


def test_yearly_stats_can_finish_on_demand_without_replaying_the_backtest(history):
    h = history
    yearly = h.client.fetch_backtest_yearly_stats
    yearly.side_effect = [SimpleNamespace(state="pending", retry_after_seconds=2), yearly.return_value]
    assert h.reuse() == "imported"
    h.client.submit_backtest.assert_not_called()


@pytest.mark.parametrize("delay", [None, 60])
def test_unresolved_yearly_stats_stop_with_no_writes(history, delay):
    h = history
    yearly = h.client.fetch_backtest_yearly_stats
    yearly.return_value = SimpleNamespace(state="pending", retry_after_seconds=delay)
    with pytest.raises(ValueError, match="reuse_yearly_stats_pending"):
        h.reuse()
    assert yearly.call_count == (1 if delay == 60 else 3)
    with read_database(h.paths.database) as db:
        assert get_backtest_task(db, h.item.task.task_id) is None
