"""Load the idea variant pool for one cycle without letting profile problems stop a run."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

from evaluation.yearly import assess_yearly_stability
from execution.progress import phase
from execution.retirement import ResearchRetirement, load_retirement
from persistence.platform_retries import BACKTEST_ATTEMPTED_SQL
from learning.pnl import pnl_increments
from generation.catalog import GenerationCatalog
from generation.field_profiles import (
    CatalogFieldInfo,
    FieldProfileSet,
    FieldRelatives,
    load_field_profiles,
    reconcile_field_profiles,
)
from generation.formula import Expression
from generation.financial_logic import PRESETS, parse_logic
from generation.ideas import (
    COMBO_MIN_ABS_SHARPE,
    COMBO_TEMPLATE_ID,
    ComboParent,
    ComboPool,
    IdeaVariant,
    IdeaVariantPool,
    build_idea_variant_pool,
    combo_parent_expressions,
)
from generation.parser import FormulaSyntaxError, parse_formula
from persistence.backtests import list_backtest_yearly_stats
from persistence.catalog import FieldCatalogContext, get_platform_catalog_sync, list_field_catalog
from persistence.formula_ideas import idea_usage
from persistence.logic_library import read_library
from persistence.pnl import list_pnl_series

FIELD_PROFILE_FILE_NAME = "field-profiles.json"
# Hand-reviewed and rule-profiled fields both feed templates; within each template the
# reviewed variants are drawn first (see plan_idea_batch), so rule-tier fields extend the
# pool instead of diluting it. Unclassified fields stay with random exploration.
ENABLED_TIERS = frozenset({"reviewed", "rule"})


def field_profiles_path(database_path: str | Path) -> Path:
    return Path(database_path).parent / FIELD_PROFILE_FILE_NAME


def load_idea_pool(
    connection: sqlite3.Connection,
    database_path: str | Path,
    catalog: GenerationCatalog,
    context: FieldCatalogContext,
    *,
    cycle_number: int,
) -> IdeaVariantPool | None:
    """None means "no templates this cycle": random exploration takes the whole share."""
    loaded = load_enabled_field_profiles(
        connection, database_path, context, cycle_number=cycle_number,
        unavailable_note="本轮模板名额由随机探索补齐",
    )
    if loaded is None:
        return None
    scope = get_platform_catalog_sync(connection).account_scope
    return build_library_pool(connection, scope, catalog, loaded, read_library(database_path, scope))


def build_library_pool(connection, scope, catalog, loaded, entries):
    active = [rule for rule in PRESETS if entries.get(rule.template_id, (True, None))[0]]
    for key, (enabled, definition) in entries.items():
        if not enabled or definition is None:
            continue
        rule = parse_logic(definition["logic"])
        if key != rule.template_id:
            raise ValueError("logic_identity_conflict")
        active.append(rule)
    profiles, fields = loaded
    pool = build_idea_variant_pool(catalog, profiles, enabled_field_ids=fields, templates=tuple(active))
    return replace(pool, uses=tuple(idea_usage(connection, scope).items()))


def load_enabled_field_profiles(
    connection: sqlite3.Connection,
    database_path: str | Path,
    context: FieldCatalogContext,
    *,
    cycle_number: int,
    unavailable_note: str,
) -> tuple[FieldProfileSet, frozenset[str]] | None:
    """Profiles reconciled with today's catalog, plus the fields enabled for use."""
    missing_file = False
    try:
        profiles = load_field_profiles(field_profiles_path(database_path))
    except FileNotFoundError:
        missing_file = True
        profiles = FieldProfileSet.from_profiles(())
    except (OSError, ValueError) as exc:
        phase(cycle_number, 1, f"字段画像不可用（{exc}），{unavailable_note}")
        return None
    reconciled = reconcile_field_profiles(profiles, tuple(
        CatalogFieldInfo(record.field_id, record.dataset_id, record.field_type,
                         record.coverage, record.description)
        for record in list_field_catalog(connection, context)
    ))
    enabled = frozenset(
        profile.field_id for profile in reconciled.profiles.template_fields()
        if profile.tier in ENABLED_TIERS
    )
    if missing_file:
        if not enabled:
            phase(cycle_number, 1, f"未发现本地字段画像文件且当前目录无可用规则字段，{unavailable_note}")
            return None
        phase(
            cycle_number, 1,
            f"未发现本地字段画像文件，已按规则画像启用 {len(enabled)} 个目录字段"
            f"（共核对 {len(reconciled.added_field_ids)} 个信号字段）",
        )
    elif reconciled.missing_field_ids or reconciled.added_field_ids:
        phase(cycle_number, 1,
              f"字段画像与平台目录核对：停用 {len(reconciled.missing_field_ids)} 个已消失字段，"
              f"{len(reconciled.added_field_ids)} 个新字段已按规则画像")
    return reconciled.profiles, enabled


def no_field_relatives(field_id: str) -> tuple[str, ...]:
    """Without profiles a mutation swaps no fields rather than random ones."""
    return ()


def field_relatives_from(loaded: tuple[FieldProfileSet, frozenset[str]] | None) -> FieldRelatives | None:
    return FieldRelatives(*loaded) if loaded is not None else None


def load_combo_pool(
    connection: sqlite3.Connection,
    *,
    account_scope: str,
    retirement: ResearchRetirement | None = None,
    disabled: frozenset[str] = frozenset(),
) -> ComboPool:
    """Load eligible parents and recover attempted pairs from this account's template history."""
    rows = connection.execute(
        """SELECT i.task_id, i.template_id, i.family, i.field_ids_json, i.hypothesis,
                  t.formula, t.platform_alpha_id, r.sharpe
           FROM formula_ideas i
           JOIN backtest_tasks t ON t.task_id = i.task_id
           JOIN backtest_results r ON r.task_id = i.task_id
           WHERE t.account_scope = ? AND t.status = 'completed'
             AND t.platform_alpha_id IS NOT NULL AND i.template_id != ?
             AND abs(r.sharpe) >= ?
             -- A parent whose book piles into a few stocks passes that onto every combo:
             -- all 15 failed combos of 2026-10-22 carried such an option parent.
             AND NOT EXISTS (SELECT 1 FROM backtest_checks c
                             WHERE c.task_id = i.task_id AND c.check_name = 'CONCENTRATED_WEIGHT'
                               AND c.status = 'FAIL')""",
        (account_scope, COMBO_TEMPLATE_ID, COMBO_MIN_ABS_SHARPE),
    ).fetchall()
    if len(rows) < 2:
        return ComboPool(())
    yearly_by_task = list_backtest_yearly_stats(connection, task_ids=frozenset(row[0] for row in rows))
    series = {
        record.platform_alpha_id: pnl_increments(record.points)
        for record in list_pnl_series(
            connection,
            platform_alpha_ids=frozenset(row[6] for row in rows),
            account_scope=account_scope,
        )
        if record.points
    }
    retired = (retirement or load_retirement(connection)).combo_task_ids
    parents = []
    by_expression: dict[Expression, ComboParent | None] = {}
    for task_id, template_id, family, field_ids_json, hypothesis, formula, alpha_id, sharpe in rows:
        daily = series.get(alpha_id)
        if not daily:
            continue
        try:
            expression = parse_formula(formula).expression
        except FormulaSyntaxError:
            continue
        parent = ComboParent(
            variant=IdeaVariant(
                template_id=template_id, family=family, hypothesis=hypothesis,
                field_ids=tuple(json.loads(field_ids_json)), window=None, expression=expression,
            ),
            sharpe=float(sharpe),
            daily_pnl=daily,
        )
        # A decaying parent still describes an old attempt. Ambiguous matches
        # cannot identify which backtest supplied the signal.
        by_expression[expression] = parent if expression not in by_expression else None
        stability = assess_yearly_stability(yearly_by_task.get(task_id), overall_sharpe=sharpe)
        if template_id not in disabled and task_id not in retired and (stability is None or stability.companion_stable):
            parents.append(parent)

    tried = []
    for (formula,) in connection.execute(
        f"""SELECT t.formula FROM formula_ideas i JOIN backtest_tasks t USING (task_id)
           WHERE t.account_scope = ? AND i.template_id = ?
             AND {BACKTEST_ATTEMPTED_SQL}""",
        (account_scope, COMBO_TEMPLATE_ID),
    ):
        try:
            pair = combo_parent_expressions(parse_formula(formula).expression)
        except FormulaSyntaxError:
            continue
        if pair is None:
            continue
        first, second = (by_expression.get(term) for term in pair)
        if first is not None and second is not None:
            tried.append((first, second))
    return ComboPool(tuple(parents), tuple(tried))
