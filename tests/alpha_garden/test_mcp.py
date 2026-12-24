from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from alpha_garden.cli import run as cli_run
from alpha_garden.mcp import AlphaGardenMcpServer, run_mcp_stdio_server
from execution.backtests import (
    apply_backtest_detail,
    cancel_unsubmitted_backtest_task,
    prepare_backtest_task,
    record_backtest_yearly_stats,
    record_submission_accepted,
    record_submission_unknown,
)
from execution.console import ConsolePaths
from persistence.backtests import BacktestMutationRecord, create_backtest_mutation, get_backtest_task
from persistence.database import open_database
from persistence.logic_library import library_path, read_library
from persistence.platform_retries import record_platform_retry
from persistence.pnl import save_pnl_series
from persistence.schema import initialize_database_schema
from persistence.seeds import SignalSeedRecord, create_signal_seed
from persistence.submitted_sync import complete_submitted_sync, invalidate_submitted_sync
from persistence.submissions import PlatformSubmittedAlphaRecord, record_platform_submitted_alphas
from tests.execution.test_idea_planning import ACCOUNT, SYNCED_AT, install_catalog
from tests.execution.test_retirement import submit
from tests.learning.test_seed_correlation import independent_series, series
from worldquant.backtests import BacktestCheck, BacktestDetail, BacktestYearlyStat, STANDARD_REGULAR_CHECK_NAMES


def _setup_workspace(root: Path, *, with_env: bool = True) -> ConsolePaths:
    root.mkdir(parents=True, exist_ok=True)
    database_path = root / "alpha.sqlite3"
    settings_path = root / "backtest.json"
    run_config_path = root / "run.json"
    env_path = root / ".env"

    settings_path.write_text(json.dumps({
        "catalogContext": {"instrumentType": "EQUITY", "region": "USA", "universe": "TOP3000", "delay": 1},
        "decay": 4,
        "neutralization": {"default": "SUBINDUSTRY", "rootGroupNeutralize": "NONE",
                           "byFieldCategory": {"Price Volume": "SUBINDUSTRY"}},
        "truncation": {"default": 0.08, "tailRisk": 0.05},
        "pasteurization": "ON", "unitHandling": "VERIFY", "nanHandling": "OFF",
        "language": "FASTEXPR", "visualization": False, "maxTrade": "OFF", "maxPosition": "OFF",
    }), encoding="utf-8")
    run_config_path.write_text(json.dumps({"backtestCount": 10}), encoding="utf-8")
    if with_env:
        env_path.write_text(
            f"WQB_ACCOUNT_SCOPE={ACCOUNT}\n"
            "WQB_BASE_URL=https://api.worldquantbrain.com\n"
            "WQB_SESSION_TOKEN=synthetic\n",
            encoding="utf-8",
        )

    with open_database(database_path) as connection:
        initialize_database_schema(connection)
        install_catalog(connection)

        # Submitted alpha reference with daily PnL
        ref_curve = [math.sin(i * 0.21) for i in range(300)]
        record_platform_submitted_alphas(connection, (
            PlatformSubmittedAlphaRecord(
                account_scope=ACCOUNT,
                platform_alpha_id="SUB-REF-1",
                formula="rank(vwap)",
                status="ACTIVE",
                date_submitted="2026-10-01T00:00:00+00:00",
                hidden=False,
                raw_payload={
                    "id": "SUB-REF-1",
                    "status": "ACTIVE",
                    "dateSubmitted": "2026-10-01T00:00:00+00:00",
                    "hidden": False,
                    "regular": {"code": "rank(vwap)"},
                    "grade": "EXCELLENT",
                    "is": {"sharpe": 1.6},
                },
                observed_at=SYNCED_AT,
            ),
        ))
        save_pnl_series(connection, series("SUB-REF-1", ref_curve, account=ACCOUNT))
        complete_submitted_sync(connection, account_scope=ACCOUNT, alpha_ids=("SUB-REF-1",), completed_at=SYNCED_AT)

        checks = tuple(BacktestCheck(name, "PASS", None, None, None) for name in STANDARD_REGULAR_CHECK_NAMES)
        yearly = (
            BacktestYearlyStat(2024, 50_000, 20_000_000, 0.12, 1.4, 0.07, 0.03, 0.001, 1.1, 100, 100, "IS"),
        )

        # Task 1: high correlation with SUB-REF-1 and insufficient Sharpe improvement -> SC fail
        t1 = prepare_backtest_task(
            connection, account_scope=ACCOUNT, formula="rank(close)",
            settings={"delay": 1, "neutralization": "SUBINDUSTRY"}, created_at=SYNCED_AT,
        ).task
        record_submission_accepted(connection, t1.task_id, remote_id="sim-1", observed_at=SYNCED_AT)
        apply_backtest_detail(connection, t1.task_id, BacktestDetail(
            platform_alpha_id="ALPHA-1", sharpe=1.5, fitness=1.1, turnover=0.12,
            returns=0.07, drawdown=0.03, margin=0.001, book_size=20_000_000,
            pnl=100_000, checks=checks, grade="GOOD",
        ), observed_at=SYNCED_AT)
        record_backtest_yearly_stats(connection, t1.task_id, yearly, observed_at=SYNCED_AT)
        save_pnl_series(connection, series("ALPHA-1", ref_curve, account=ACCOUNT))

        # Task 2: low correlation with SUB-REF-1 -> SC pass
        t2 = prepare_backtest_task(
            connection, account_scope=ACCOUNT, formula="rank(returns)",
            settings={"delay": 1, "neutralization": "SUBINDUSTRY"}, created_at=SYNCED_AT,
        ).task
        record_submission_accepted(connection, t2.task_id, remote_id="sim-2", observed_at=SYNCED_AT)
        apply_backtest_detail(connection, t2.task_id, BacktestDetail(
            platform_alpha_id="ALPHA-2", sharpe=2.1, fitness=1.6, turnover=0.15,
            returns=0.11, drawdown=0.02, margin=0.002, book_size=20_000_000,
            pnl=150_000, checks=checks, grade="EXCELLENT",
        ), observed_at=SYNCED_AT)
        record_backtest_yearly_stats(connection, t2.task_id, yearly, observed_at=SYNCED_AT)
        save_pnl_series(connection, independent_series("ALPHA-2", account=ACCOUNT))

        # Task 3: completed task without PnL -> SC pending
        t3 = prepare_backtest_task(
            connection, account_scope=ACCOUNT, formula="rank(volume)",
            settings={"delay": 1, "neutralization": "SUBINDUSTRY"}, created_at=SYNCED_AT,
        ).task
        record_submission_accepted(connection, t3.task_id, remote_id="sim-3", observed_at=SYNCED_AT)
        apply_backtest_detail(connection, t3.task_id, BacktestDetail(
            platform_alpha_id="ALPHA-3", sharpe=1.2, fitness=0.9, turnover=0.20,
            returns=0.05, drawdown=0.04, margin=0.001, book_size=20_000_000,
            pnl=80_000, checks=checks, grade="AVERAGE",
        ), observed_at=SYNCED_AT)
        record_backtest_yearly_stats(connection, t3.task_id, yearly, observed_at=SYNCED_AT)

        connection.commit()

    return ConsolePaths(database_path, settings_path, run_config_path, env_path)


def _call_tool(server: AlphaGardenMcpServer, name: str, arguments: dict | None = None, *, req_id: int = 1) -> dict:
    response = server.handle_message(json.dumps({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    }))
    assert response is not None
    return response["result"]


class AlphaGardenMcpTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.paths = _setup_workspace(self.root)
        self.server = AlphaGardenMcpServer(self.paths, read_only=False)

    def test_jsonrpc_lifecycle_and_error_handling(self):
        init = self.server.handle_message(json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "test"}},
        }))
        self.assertEqual(init["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(init["result"]["serverInfo"]["name"], "alpha-garden")

        notif = self.server.handle_message(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertIsNone(notif)

        ping = self.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}))
        self.assertEqual(ping["result"], {})

        tools_resp = self.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}))
        names = [tool["name"] for tool in tools_resp["result"]["tools"]]
        self.assertEqual(len(names), 11)
        self.assertTrue(all("submit" not in name and "backtest" not in name for name in names))

        bad_json = self.server.handle_message("{broken")
        self.assertEqual(bad_json["error"]["code"], -32700)

        unknown_method = self.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "unknown/method"}))
        self.assertEqual(unknown_method["error"]["code"], -32601)

        unknown_tool = self.server.handle_message(json.dumps({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "run_backtest", "arguments": {}},
        }))
        self.assertEqual(unknown_tool["error"]["code"], -32602)

    def test_read_only_research_tools_work_without_env_file(self):
        paths = _setup_workspace(self.root / "no_env", with_env=False)
        server = AlphaGardenMcpServer(paths, read_only=True)

        overview = _call_tool(server, "research_overview")["structuredContent"]
        self.assertEqual(overview["account_scope"], ACCOUNT)
        self.assertEqual(overview["grades"]["grades"][0]["label"], "EXCELLENT")

        fields = _call_tool(server, "search_catalog", {"kind": "fields", "search": "close"})["structuredContent"]
        self.assertEqual(fields["total"], 1)
        self.assertEqual(fields["items"][0]["field_id"], "close")

        formulas = _call_tool(server, "list_formulas", {"category": "all"})["structuredContent"]
        self.assertEqual(formulas["total"], 3)
        task_id = formulas["items"][0]["task_id"]

        detail = _call_tool(server, "get_formula_detail", {"task_id": task_id, "include_children": True})["structuredContent"]
        self.assertEqual(detail["summary"]["task_id"], task_id)
        self.assertEqual(detail["children"]["total"], 0)

        seeds = _call_tool(server, "list_seeds", {"mode": "roots"})["structuredContent"]
        self.assertEqual(seeds["total"], 0)

        diag = _call_tool(server, "diagnose_quality", {"days": "all"})["structuredContent"]
        self.assertEqual(diag["completed"], 3)
        self.assertEqual(diag["local_sc"]["counts"]["failed"], 1)
        self.assertEqual(diag["local_sc"]["counts"]["passed"], 1)
        self.assertEqual(diag["local_sc"]["counts"]["pending"], 1)
        self.assertNotIn("quality_records", diag)

        valid_check = _call_tool(server, "validate_formula", {"formula": "ts_mean(close, 22)"})["structuredContent"]
        self.assertTrue(valid_check["valid"])
        logics = _call_tool(server, "list_financial_logics", {"include_concepts": False})["structuredContent"]
        self.assertEqual(logics["total"], 27)

    def test_validate_formula_and_check_local_sc(self):
        valid_new = _call_tool(self.server, "validate_formula", {"formula": "ts_mean(close, 22)"})["structuredContent"]
        self.assertTrue(valid_new["valid"])
        self.assertEqual(valid_new["canonical_formula"], "ts_mean(close,22)")
        self.assertFalse(valid_new["already_tested"])
        self.assertFalse(valid_new["already_submitted"])
        self.assertIsNotNone(valid_new["recommended_settings"])

        dup_tested = _call_tool(self.server, "validate_formula", {"formula": "rank(close)"})["structuredContent"]
        self.assertTrue(dup_tested["already_tested"])
        self.assertEqual(dup_tested["completed_count"], 1)
        self.assertFalse(dup_tested["already_submitted"])

        dup_submitted = _call_tool(self.server, "validate_formula", {"formula": "rank(vwap)"})["structuredContent"]
        self.assertTrue(dup_submitted["already_submitted"])

        bad_syntax = _call_tool(self.server, "validate_formula", {"formula": "rank("})["structuredContent"]
        self.assertFalse(bad_syntax["valid"])
        self.assertIsNotNone(bad_syntax["syntax_error"])

        bad_field = _call_tool(self.server, "validate_formula", {"formula": "rank(no_such_field)"})["structuredContent"]
        self.assertFalse(bad_field["valid"])
        self.assertTrue(bad_field["validation_issues"])

        formulas = _call_tool(self.server, "list_formulas", {"category": "all"})["structuredContent"]["items"]
        by_alpha = {item["alpha_id"]: item["task_id"] for item in formulas}

        sc_fail = _call_tool(self.server, "check_local_sc", {"task_id": by_alpha["ALPHA-1"]})["structuredContent"]
        self.assertEqual(sc_fail["state"], "failed")
        self.assertEqual(len(sc_fail["conflicts"]), 1)
        self.assertEqual(sc_fail["conflicts"][0]["reference_alpha_id"], "SUB-REF-1")
        self.assertFalse(sc_fail["conflicts"][0]["sharpe_improvement_passed"])

        sc_pass = _call_tool(self.server, "check_local_sc", {"task_id": by_alpha["ALPHA-2"]})["structuredContent"]
        self.assertEqual(sc_pass["state"], "passed")
        self.assertEqual(sc_pass["conflicts"], [])

        sc_pending = _call_tool(self.server, "check_local_sc", {"task_id": by_alpha["ALPHA-3"]})["structuredContent"]
        self.assertEqual(sc_pending["state"], "pending")

        # Zero submitted references with a valid curve reports "no_references", never "passed".
        with open_database(self.paths.database) as connection:
            connection.execute("DELETE FROM platform_submitted_alphas")
            complete_submitted_sync(connection, account_scope=ACCOUNT, alpha_ids=(), completed_at=SYNCED_AT)
            connection.commit()
        no_refs = _call_tool(self.server, "check_local_sc", {"task_id": by_alpha["ALPHA-2"]})["structuredContent"]
        self.assertEqual(no_refs["state"], "no_references")
        no_refs_missing_curve = _call_tool(self.server, "check_local_sc", {"task_id": by_alpha["ALPHA-3"]})["structuredContent"]
        self.assertEqual(no_refs_missing_curve["state"], "pending")
        diagnostic = _call_tool(self.server, "diagnose_quality", {"days": "all"})["structuredContent"]
        self.assertEqual(diagnostic["local_sc"]["counts"], {"no_references": 2, "pending": 1})

    def test_incomplete_scan_cannot_report_passes_even_with_a_visible_reference(self):
        with open_database(self.paths.database) as db:
            key = db.execute("SELECT task_id FROM backtest_tasks WHERE platform_alpha_id='ALPHA-2'").fetchone()[0]
            complete_submitted_sync(db, account_scope="other", alpha_ids=(), completed_at=SYNCED_AT)
            invalidate_submitted_sync(db, account_scope=ACCOUNT)

        def check_pending(reason):
            single = _call_tool(self.server, "check_local_sc", {"task_id": key})["structuredContent"]
            self.assertEqual((single["state"], single["reason"]), ("pending", reason))
            self.assertIsNone(single["max_correlation"])
            result = _call_tool(self.server, "diagnose_quality", {"days": "all", "include_records": True})["structuredContent"]
            self.assertEqual(result["completed"], 3)
            self.assertEqual(result["local_sc"]["reason"], reason)
            self.assertIsNone(result["local_sc"]["counts"])
            self.assertNotIn("correlation_records", result)

        check_pending("submitted_baseline_incomplete")
        with open_database(self.paths.database) as db:
            complete_submitted_sync(db, account_scope=ACCOUNT, alpha_ids=("SUB-REF-1",), completed_at=SYNCED_AT)
            db.execute("DELETE FROM platform_pnl_series WHERE platform_alpha_id='SUB-REF-1'")
        check_pending("submitted_baseline_pnl_incomplete")
        with open_database(self.paths.database) as db:
            db.execute("DELETE FROM platform_submitted_alphas")
        check_pending("submitted_baseline_record_missing")

    def test_duplicate_history_distinguishes_plans_attempts_and_completed_results(self):
        formula = "ts_mean(close,22)"

        def check(planned, attempted, accepted, completed):
            result = _call_tool(self.server, "validate_formula", {"formula": formula})["structuredContent"]
            self.assertEqual((result["planned_count"], result["tested_count"], result["accepted_count"],
                              result["completed_count"]), (planned, attempted, accepted, completed))
            self.assertEqual(result["already_tested"], attempted > 0)

        with open_database(self.paths.database) as db:
            def create(n, scope=ACCOUNT):
                return prepare_backtest_task(db, account_scope=scope, formula=formula,
                                             settings={"delay": 1, "decay": n}, created_at=SYNCED_AT).task.task_id
            first = create(1)
            cancel_unsubmitted_backtest_task(db, create(2), observed_at=SYNCED_AT)
            record_submission_accepted(db, create(1, "other"), remote_id="elsewhere", observed_at=SYNCED_AT)
        check(1, 0, 0, 0)
        with open_database(self.paths.database) as db:
            record_submission_unknown(db, first, observed_at=SYNCED_AT)
        check(0, 1, 0, 0)
        with open_database(self.paths.database) as db:
            record_submission_accepted(db, first, remote_id="sim-new", observed_at=SYNCED_AT)
            record_platform_retry(db, task_id=create(3), first_remote_id="sim-old",
                                  failure_message="platform error", retried_at=SYNCED_AT)
        check(0, 2, 2, 0)

    def test_retired_root_is_labelled_and_not_offered_as_a_normal_branch(self):
        with open_database(self.paths.database) as db:
            key = db.execute("SELECT task_id FROM backtest_tasks WHERE platform_alpha_id='ALPHA-2'").fetchone()[0]
            create_signal_seed(db, SignalSeedRecord(key, SYNCED_AT))
            submit(db, get_backtest_task(db, key))
        roots = _call_tool(self.server, "list_seeds", {"mode": "roots"})["structuredContent"]
        self.assertTrue(roots["items"][0]["retired"])
        self.assertEqual(roots["items"][0]["attempts_remaining"], 0)
        active = _call_tool(self.server, "list_seeds", {"mode": "normal"})["structuredContent"]
        self.assertEqual(active["items"], [])

    def test_exhausted_unsubmitted_root_is_not_retired(self):
        with open_database(self.paths.database) as db:
            parent = db.execute("SELECT task_id FROM backtest_tasks WHERE platform_alpha_id='ALPHA-2'").fetchone()[0]
            create_signal_seed(db, SignalSeedRecord(parent, SYNCED_AT))
            for i in range(20):
                child = prepare_backtest_task(db, account_scope=ACCOUNT, formula=f"ts_mean(returns,{i+2})",
                    settings={"delay": 1, "neutralization": "SUBINDUSTRY"}, created_at=SYNCED_AT).task
                create_backtest_mutation(db, BacktestMutationRecord(
                    child.task_id, parent, "structural", "formula", "rank(returns)", child.formula))
                record_submission_accepted(db, child.task_id, remote_id=f"spent-{i}", observed_at=SYNCED_AT)
        root, = _call_tool(self.server, "list_seeds", {"mode": "roots"})["structuredContent"]["items"]
        self.assertEqual(root["attempts_remaining"], 0)
        self.assertFalse(root["retired"])

    def test_financial_logic_tools_and_read_only_guard(self):
        # Cold start without field-profiles.json still works via rule profiling.
        logics = _call_tool(self.server, "list_financial_logics", {"include_concepts": False})["structuredContent"]
        self.assertEqual(logics["total"], 27)
        self.assertNotIn("concepts", logics)

        preview = _call_tool(self.server, "preview_financial_logic", {"logic_id": "reversal"})["structuredContent"]
        self.assertEqual(preview["status"], "ready")
        self.assertTrue(preview["examples"])

        draft = {
            "name": "周度反转测试",
            "hypothesis": "短期涨幅过大后次周倾向回落。",
            "claim": {
                "concept": "股价", "behavior": "return", "horizon": 5,
                "reference": "cross_section", "direction": "negative", "forecast": 5,
            },
        }
        ro_server = AlphaGardenMcpServer(self.paths, read_only=True)
        preview = _call_tool(ro_server, "preview_financial_logic", draft)["structuredContent"]
        self.assertEqual(preview["status"], "ready")
        self.assertTrue(preview["examples"])
        mixed = _call_tool(ro_server, "preview_financial_logic", {**draft, "logic_id": "reversal"})
        self.assertEqual(mixed["structuredContent"]["error"], "mcp_expected_logic_id_or_draft")
        self.assertFalse(library_path(self.paths.database).exists())
        saved = _call_tool(self.server, "save_financial_logic", {
            **draft, "claim": {**draft["claim"], "condition": None}})
        self.assertFalse(saved["isError"])
        new_id = saved["structuredContent"]["id"]
        self.assertEqual(new_id, preview["logic_id"])
        self.assertFalse(saved["structuredContent"]["enabled"])
        self.assertFalse(read_library(self.paths.database, ACCOUNT)[new_id][0])
        existing = _call_tool(ro_server, "preview_financial_logic", {"logic_id": new_id})["structuredContent"]
        self.assertEqual(existing["examples"], preview["examples"])
        enabled = _call_tool(self.server, "save_financial_logic", {"id": new_id, "enabled": True})
        self.assertFalse(enabled["isError"])
        self.assertTrue(read_library(self.paths.database, ACCOUNT)[new_id][0])

        toggled = _call_tool(self.server, "save_financial_logic", {"id": new_id, "enabled": False})
        self.assertFalse(toggled["isError"])

        unknown = {**draft, "claim": {**draft["claim"], "concept": "无匹配测试指标"}}
        unknown_id = _call_tool(self.server, "save_financial_logic", unknown)["structuredContent"]["id"]
        denied = _call_tool(self.server, "save_financial_logic", {"id": unknown_id, "enabled": True})
        self.assertTrue(denied["isError"])
        self.assertFalse(read_library(self.paths.database, ACCOUNT)[unknown_id][0])
        for bad in ({**draft, "enabled": True}, {"id": new_id, "enabled": None}):
            self.assertTrue(_call_tool(self.server, "save_financial_logic", bad)["isError"])
        self.assertFalse(read_library(self.paths.database, ACCOUNT)[new_id][0])
        ro_names = [tool["name"] for tool in ro_server.list_tools()]
        self.assertNotIn("save_financial_logic", ro_names)
        denied = _call_tool(ro_server, "save_financial_logic", {"id": "reversal", "enabled": False})
        self.assertTrue(denied["isError"])
        self.assertIn("mcp_read_only", denied["content"][0]["text"])
        for enabled in (False, True):
            response = _call_tool(self.server, "save_financial_logic", {"id": "reversal", "enabled": enabled})
            self.assertFalse(response["isError"])
            self.assertEqual(read_library(self.paths.database, ACCOUNT)["reversal"][0], enabled)

    def test_stdio_stream_and_cli_help(self):
        stdin = io.StringIO(
            "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            + "\n"
        )
        stdout = io.StringIO()
        code = run_mcp_stdio_server(self.paths, read_only=True, stdin=stdin, stdout=stdout)
        self.assertEqual(code, 0)
        lines = stdout.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        first = json.loads(lines[0])
        second = json.loads(lines[1])
        self.assertEqual(first["id"], 1)
        self.assertEqual(second["id"], 2)
        self.assertEqual(len(second["result"]["tools"]), 10)

        with self.assertRaises(SystemExit) as exited:
            cli_run(["mcp", "--help"])
        self.assertEqual(exited.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
