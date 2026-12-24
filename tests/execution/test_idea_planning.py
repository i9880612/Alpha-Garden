from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from execution.backtests import (
    apply_backtest_detail,
    fail_backtest_task,
    prepare_backtest_task,
    record_backtest_yearly_stats,
    record_submission_accepted,
)
from execution.backtest_batches import (
    AutomatedCandidateBacktest,
    prepare_automated_candidate_backtest_batch,
)
from execution.catalog import load_generation_catalog
from execution.cycles import plan_automated_cycle
from execution.idea_planning import field_profiles_path, load_combo_pool, load_idea_pool
from execution.progress import LOGGER_NAME
from execution.runs import (
    AutomatedRunLimits,
    prepare_automated_run,
    start_automated_run,
)
from generation.candidate import exploration_candidate
from generation.ideas import plan_combo_variants
from generation.parser import parse_formula
from persistence.catalog import (
    FieldCatalogContext,
    FieldCatalogRecord,
    OperatorCatalogRecord,
    OperatorOutputRecord,
    OperatorRoleRecord,
    PlatformCatalogSyncRecord,
    WindowCatalogRecord,
    replace_operator_outputs,
    replace_operator_roles,
    replace_platform_catalog,
    replace_window_catalog,
)
from persistence.database import open_database
from persistence.formula_ideas import (
    FormulaIdeaRecord,
    get_run_idea_percent,
    list_formula_ideas,
    record_formula_idea,
)
from persistence.pnl import save_pnl_series
from persistence.schema import initialize_database_schema
from tests.learning.test_seed_correlation import independent_series, series
from worldquant.backtests import BacktestCheck, BacktestDetail, BacktestSettings, BacktestYearlyStat, STANDARD_REGULAR_CHECK_NAMES

ACCOUNT = "lab-account"
CONTEXT = FieldCatalogContext("EQUITY", "USA", "TOP3000", 1)
SYNCED_AT = "2026-10-19T00:00:00+00:00"
_X = {"name": "x", "kind": "expr"}
_D = {"name": "d", "kind": "window"}
_OPERATORS = {
    "rank": (_X, {"name": "rate", "kind": "float", "optional": True}),
    "abs": (_X,), "vec_avg": (_X,),
    "ts_backfill": (_X, {"name": "lookback", "kind": "window", "optional": True},
                    {"name": "k", "kind": "int", "optional": True}),
    "ts_corr": (_X, {"name": "y", "kind": "expr"}, _D),
    "ts_delay": (_X, _D), "ts_delta": (_X, _D), "ts_mean": (_X, _D), "ts_std_dev": (_X, _D),
}
_FIELDS = ("close", "vwap", "volume", "returns")


def install_catalog(connection, fields=_FIELDS):
    records = tuple(
        FieldCatalogRecord(
            context=CONTEXT, field_id=field_id, dataset_id="pv1", category="Price Volume",
            subcategory=None, field_type="MATRIX", coverage=1.0, description=f"Daily {field_id}",
            dataset_name="pv", category_id="pv", subcategory_id=None,
            raw_payload={"id": field_id}, synced_at=SYNCED_AT,
        )
        for field_id in fields
    )
    operators = tuple(
        OperatorCatalogRecord(
            operator_name=name, category=None, definition=name, description=name,
            documentation=None, level="ALL", scope=("REGULAR",), parameters=parameters,
            raw_payload={"name": name}, synced_at=SYNCED_AT,
        )
        for name, parameters in _OPERATORS.items()
    )
    replace_operator_roles(connection, (OperatorRoleRecord("rank", "cross_sectional_normalization"),))
    replace_operator_outputs(connection, tuple(OperatorOutputRecord(name, "signal") for name in _OPERATORS))
    replace_window_catalog(connection, (WindowCatalogRecord(22, "month"),))
    replace_platform_catalog(
        connection,
        PlatformCatalogSyncRecord(account_scope=ACCOUNT, context=CONTEXT, field_count=len(records),
                                  operator_count=len(operators), synced_at=SYNCED_AT),
        records, operators,
    )


def profile_entry(field_id, *, tier="reviewed", kind="price", scale="price"):
    return {"field_id": field_id, "dataset": "pv1", "type": "MATRIX", "tier": tier,
            "kind": kind, "cadence": "daily", "scale": scale, "direction": "unknown"}


def write_profiles(database_path, entries):
    field_profiles_path(database_path).write_text(
        json.dumps({"version": 1, "fields": entries}), encoding="utf-8")


_ALL_REVIEWED = [
    profile_entry("close"), profile_entry("vwap"), profile_entry("returns", scale="ratio"),
    profile_entry("volume", kind="volume", scale="count"),
]


class IdeaPoolLoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "lab.sqlite3"
        with open_database(self.database_path) as connection:
            initialize_database_schema(connection)
            install_catalog(connection)
            connection.commit()

    def _load(self):
        with open_database(self.database_path) as connection:
            catalog = load_generation_catalog(connection, CONTEXT, account_scope=ACCOUNT)
            return load_idea_pool(connection, self.database_path, catalog, CONTEXT, cycle_number=3)

    def test_missing_profile_file_auto_profiles_catalog_by_rules(self):
        with self.assertLogs(LOGGER_NAME, logging.INFO) as logs:
            pool = self._load()
        self.assertIsNotNone(pool)
        self.assertIn("已按规则画像启用", logs.output[0])
        self.assertEqual(set(pool.by_template()),
                         {"reversal", "mean_deviation", "momentum", "price_volume", "low_vol",
                          "abnormal_volume", "close_vs_vwap"})

        with open_database(self.database_path) as connection:
            connection.execute("UPDATE platform_fields SET dataset_id = 'custom_unknown'")
            connection.commit()
        with self.assertLogs(LOGGER_NAME, logging.INFO) as empty_logs:
            self.assertIsNone(self._load())
        self.assertIn("随机探索补齐", empty_logs.output[0])

    def test_broken_profile_file_hands_the_share_back_without_failing(self):
        field_profiles_path(self.database_path).write_text("{not json", encoding="utf-8")
        with self.assertLogs(LOGGER_NAME, logging.INFO) as logs:
            self.assertIsNone(self._load())
        self.assertIn("随机探索补齐", logs.output[0])

    def test_reviewed_fields_build_price_templates(self):
        write_profiles(self.database_path, _ALL_REVIEWED)
        pool = self._load()
        self.assertEqual(set(pool.by_template()),
                         {"reversal", "mean_deviation", "momentum", "price_volume", "low_vol",
                          "abnormal_volume", "close_vs_vwap"})

    def test_catalog_changes_are_reconciled_and_rule_fields_extend_the_pool(self):
        write_profiles(self.database_path, [
            profile_entry("close"), profile_entry("returns", scale="ratio"),
            profile_entry("volume", tier="rule", kind="volume", scale="count"),
            profile_entry("gone"), profile_entry("odd", tier="unclassified"),
        ])  # vwap missing from the file, gone missing from the catalog
        with self.assertLogs(LOGGER_NAME, logging.INFO) as logs:
            pool = self._load()
        self.assertIn("停用 2 个已消失字段，1 个新字段已按规则画像", logs.output[0])
        used = {field for variant in pool.variants for field in variant.field_ids}
        self.assertEqual(used, {"close", "returns", "vwap", "volume"})
        reviewed = {v.formula for v in pool.variants if v.reviewed}
        self.assertTrue(reviewed)
        self.assertTrue(all({"close", "returns"} >= set(v.field_ids)
                            for v in pool.variants if v.formula in reviewed))


class IdeaRunAndBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.database_path = root / "lab.sqlite3"
        self.settings_path = root / "backtest.json"
        self.settings_path.write_text(json.dumps({
            "catalogContext": {"instrumentType": "EQUITY", "region": "USA",
                               "universe": "TOP3000", "delay": 1},
            "decay": 4,
            "neutralization": {"default": "SECTOR", "rootGroupNeutralize": "NONE",
                               "byFieldCategory": {"Price Volume": "SECTOR"}},
            "truncation": {"default": 0.08, "tailRisk": 0.05},
            "pasteurization": "ON", "unitHandling": "VERIFY", "nanHandling": "OFF",
            "language": "FASTEXPR", "visualization": False, "maxTrade": "OFF",
            "maxPosition": "OFF",
        }), encoding="utf-8")
        with open_database(self.database_path) as connection:
            initialize_database_schema(connection)
            install_catalog(connection)
            connection.commit()
        self.settings = BacktestSettings(
            instrument_type="EQUITY", region="USA", universe="TOP3000", delay=1, decay=4,
            neutralization="SECTOR", truncation=0.08, pasteurization="ON",
            unit_handling="VERIFY", nan_handling="OFF", language="FASTEXPR",
            visualization=False, max_trade="OFF", max_position="OFF",
        )

    def _prepare_run(self, idea_percent):
        return prepare_automated_run(
            self.database_path, self.settings_path, account_scope=ACCOUNT,
            limits=AutomatedRunLimits(
                exploration_percent=100, self_correlation_percent=0, mutation_percent=0,
                direction_validation_percent=0, generation_count=10, backtest_count=4,
                max_cycles=1, max_backtests=4, max_pending_seconds=3600,
                max_consecutive_failures=2, max_request_failures=3,
                max_in_flight_backtests=3, exploration_seed_attempt_multiplier=4,
                real_backtests_authorized=True, idea_percent=idea_percent,
            ),
            created_at="2026-10-19T00:01:00+00:00",
        )

    def _pool(self):
        with open_database(self.database_path) as connection:
            catalog = load_generation_catalog(connection, CONTEXT, account_scope=ACCOUNT)
            return load_idea_pool(connection, self.database_path, catalog, CONTEXT, cycle_number=1)

    def test_missing_profile_file_does_not_block_a_run(self):
        # Missing field-profiles.json falls back to rule-based profiling when possible,
        # or hands the template share back to random exploration if nothing matches.
        prepared = self._prepare_run(90)
        with open_database(self.database_path) as connection:
            self.assertEqual(get_run_idea_percent(connection, prepared.run_id), 90)

    def test_run_freezes_its_share(self):
        write_profiles(self.database_path, _ALL_REVIEWED)
        prepared = self._prepare_run(50)
        with open_database(self.database_path) as connection:
            self.assertEqual(get_run_idea_percent(connection, prepared.run_id), 50)

    def test_idea_is_recorded_with_its_task_and_mismatches_roll_back(self):
        write_profiles(self.database_path, _ALL_REVIEWED)
        prepared = self._prepare_run(50)
        start_automated_run(self.database_path, prepared.run_id,
                            started_at="2026-10-19T00:02:00+00:00")
        variant = self._pool().by_template()["reversal"][0]
        candidate = exploration_candidate(variant.expression, strategy_label="idea:reversal")
        other = exploration_candidate(parse_formula("rank(close)").expression)

        with self.assertRaisesRegex(ValueError, "backtest_automated_candidate_idea_invalid"):
            prepare_automated_candidate_backtest_batch(
                self.database_path, run_id=prepared.run_id,
                candidates=(AutomatedCandidateBacktest(candidate, self.settings),
                            AutomatedCandidateBacktest(other, self.settings, idea=variant)),
                created_at="2026-10-19T00:03:00+00:00",
            )
        with open_database(self.database_path) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM backtest_tasks").fetchone()[0], 0)

        batch = prepare_automated_candidate_backtest_batch(
            self.database_path, run_id=prepared.run_id,
            candidates=(AutomatedCandidateBacktest(candidate, self.settings, idea=variant),
                        AutomatedCandidateBacktest(other, self.settings)),
            created_at="2026-10-19T00:03:00+00:00",
        )
        with open_database(self.database_path) as connection:
            ideas = list_formula_ideas(connection)
            formulas = dict(connection.execute("SELECT task_id, formula FROM backtest_tasks"))
        self.assertEqual(len(batch), 2)
        self.assertEqual(len(ideas), 1)
        self.assertEqual(formulas[ideas[0].task_id], variant.formula)
        self.assertEqual((ideas[0].template_id, ideas[0].family, ideas[0].field_ids),
                         ("reversal", "price_action", variant.field_ids))

    def _completed_idea_parent(self, connection, *, formula, family, template_id, sharpe,
                               yearly_sharpes, curve):
        count = connection.execute("SELECT COUNT(*) FROM backtest_tasks").fetchone()[0] + 1
        snap = prepare_backtest_task(
            connection, account_scope=ACCOUNT, formula=formula,
            settings={"delay": 1}, created_at=SYNCED_AT,
        )
        snap = record_submission_accepted(
            connection, snap.task.task_id, remote_id=f"sim-idea-{count}", observed_at=SYNCED_AT,
        )
        checks = tuple(BacktestCheck(name, "PASS", None, None, None) for name in STANDARD_REGULAR_CHECK_NAMES)
        alpha_id = f"alpha-idea-{count}"
        apply_backtest_detail(connection, snap.task.task_id, BacktestDetail(
            platform_alpha_id=alpha_id, sharpe=sharpe, fitness=1.2, turnover=0.12,
            returns=0.08, drawdown=0.04, margin=0.001, book_size=20_000_000,
            pnl=100_000, checks=checks, grade="AVERAGE",
        ), observed_at=SYNCED_AT)
        stats = tuple(
            BacktestYearlyStat(2019 + idx, 100_000, 20_000_000, 0.12, val, 0.08, 0.04, 0.001, 1.2, 100, 100, "IS")
            for idx, val in enumerate(yearly_sharpes)
        )
        record_backtest_yearly_stats(connection, snap.task.task_id, stats, observed_at=SYNCED_AT)
        record_formula_idea(connection, FormulaIdeaRecord(snap.task.task_id, template_id, family, ("close",), "test"))
        save_pnl_series(connection, curve(alpha_id))

    def test_load_combo_variants_skips_yearly_decaying_parents(self):
        import math
        with open_database(self.database_path) as connection:
            catalog = load_generation_catalog(connection, CONTEXT, account_scope=ACCOUNT)
            self._completed_idea_parent(
                connection, formula="rank(close)", family="price_action", template_id="reversal",
                sharpe=1.5, yearly_sharpes=(1.4, 1.5, 1.6, 1.4, 1.5),
                curve=lambda aid: series(aid, [math.sin(i * 0.25) for i in range(300)], account=ACCOUNT),
            )
            self._completed_idea_parent(
                connection, formula="rank(vwap)", family="valuation", template_id="value",
                sharpe=1.4, yearly_sharpes=(1.3, 1.4, 1.5, 1.3, 1.4),
                curve=lambda aid: series(aid, [math.cos(i * 0.37) for i in range(300)], account=ACCOUNT),
            )
            self._completed_idea_parent(
                connection, formula="rank(returns)", family="quality", template_id="quality",
                sharpe=1.8, yearly_sharpes=(2.8, 2.6, 2.0, -0.2, 0.0),
                curve=lambda aid: independent_series(aid, account=ACCOUNT),
            )
            pool = load_combo_pool(connection, account_scope=ACCOUNT)
            variants = plan_combo_variants(pool.parents, catalog, tried_pairs=pool.tried_pairs)
        self.assertEqual(len(variants), 1)
        self.assertNotIn("returns", variants[0].formula)

    def test_cycle_prefers_untried_pair_using_only_this_accounts_started_combos(self):
        import math

        write_profiles(self.database_path, _ALL_REVIEWED)
        with open_database(self.database_path) as connection:
            # The old volume signal has decayed. Its flipped PnL matches close.
            for field, family, sharpe, wave in (
                ("close", "price_action", 1.8, 0.11),
                ("volume", "price_action", -1.5, 0.11),
                ("vwap", "valuation", 1.7, 0.53),
                ("returns", "valuation", 0.8, 0.97),
            ):
                direction = 1 if sharpe > 0 else -1
                changes = [direction * math.sin(i * wave) for i in range(300)]
                self._completed_idea_parent(
                    connection, formula=f"rank({field})", family=family, template_id=field,
                    sharpe=sharpe, yearly_sharpes=(-2, -2, -2, 0, 0) if sharpe < 0 else (sharpe,) * 5,
                    curve=lambda aid: series(aid, changes, account=ACCOUNT),
                )
            for scope, formula, sent in (
                (ACCOUNT, "-2*rank(volume)-rank(vwap)", True),
                ("other-account", "rank(returns)+rank(volume)", True),
                (ACCOUNT, "rank(volume)+rank(returns)", False),
            ):
                task = prepare_backtest_task(
                    connection, account_scope=scope, formula=formula,
                    settings={"delay": 1}, created_at=SYNCED_AT,
                ).task
                record_formula_idea(connection, FormulaIdeaRecord(
                    task.task_id, "combo", "combo", ("volume", "vwap" if "vwap" in formula else "returns"), "test"))
                if sent:
                    record_submission_accepted(connection, task.task_id, remote_id=f"sim-{scope}",
                                               observed_at=SYNCED_AT)
                    fail_backtest_task(connection, task.task_id, observed_at=SYNCED_AT,
                                       failure_message="test", failure_code="platform_pending_timeout")
            connection.commit()

        run = self._prepare_run(100)
        start_automated_run(self.database_path, run.run_id, started_at="2026-10-19T00:02:00+00:00")
        plan = plan_automated_cycle(self.database_path, run_id=run.run_id,
                                    created_at="2026-10-19T00:03:00+00:00")
        with open_database(self.database_path) as connection:
            combos = {i.task_id for i in list_formula_ideas(connection) if i.template_id == "combo"}
        (chosen,) = [item.task.formula for item in plan.backtests if item.task.task_id in combos]
        self.assertIn("rank(close)", chosen)
        self.assertIn("rank(returns)", chosen)


if __name__ == "__main__":
    unittest.main()
