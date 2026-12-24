"""One account's local library and a non-submitting preview of its generation paths."""
from __future__ import annotations

from dataclasses import asdict

from execution.catalog import load_generation_catalog
from execution.idea_planning import load_enabled_field_profiles
from generation.concepts import ConceptIndex
from generation.financial_logic import PRESETS, bind_logic, parse_logic
from generation.formula import analyze_formula
from generation.ideas import FAMILY_LABELS, build_idea_variant_pool, usable_profiles
from persistence.catalog import FieldCatalogContext
from persistence.database import read_database
from persistence.formula_ideas import idea_usage
from persistence.logic_library import edit_library, logic_entries, read_library, store_logic
from selection.formulas import formula_selection_candidate
from selection.settings import choose_backtest_settings, load_backtest_settings_policy

_BUILTINS = {logic.template_id: logic for logic in PRESETS}


def _inputs(paths, scope):
    policy = load_backtest_settings_policy(paths.settings)
    context = FieldCatalogContext(policy.instrument_type, policy.region, policy.universe, policy.delay)
    with read_database(paths.database) as db:
        loaded = load_enabled_field_profiles(db, paths.database, context, cycle_number=0,
                                             unavailable_note="金融逻辑缺少字段画像")
        catalog = load_generation_catalog(db, context, account_scope=scope) if loaded else None
    return policy, catalog, loaded


def load_concepts(paths, scope):
    _, catalog, loaded = _inputs(paths, scope)
    return ConceptIndex(usable_profiles(catalog, *loaded) if loaded else ())


def logical_ids(entries, concepts):
    """An old unmapped entry may have gained a recognized alias. Keep its original ID."""
    return {bind_logic(definition["logic"], concepts)[0].template_id: key
            for key, (_, definition) in entries.items() if definition}


def library_page(paths, scope):
    entries = read_library(paths.database, scope)
    concepts = load_concepts(paths, scope)
    with read_database(paths.database) as db:
        counts = idea_usage(db, scope)
    items = []
    user_ids = [key for key in reversed(entries) if key not in _BUILTINS]
    for key in (*user_ids, *_BUILTINS):
        enabled, custom = entries.get(key, (True, None))
        logic = parse_logic(custom["logic"]) if custom else _BUILTINS[key]
        available = concepts.supports(logic.claim)
        family = concepts.family(logic.claim.concept) if custom else logic.family
        items.append({**asdict(logic), "family": family, "available": available, "enabled": enabled and available,
                      "source": custom["source"] if custom else "preset",
                      "evidence": list(custom["evidence"].values()) if custom else [],
                      "uses": counts.get(key, 0)})
    return {"items": items, "concepts": concepts.names, "aliases": concepts.search_aliases,
            "families": FAMILY_LABELS}


def save_logic(paths, scope, payload, *, enable_on_create=True):
    if set(payload) == {"id", "enabled"}:
        key, enabled = payload["id"], payload["enabled"]
        if not isinstance(key, str) or type(enabled) is not bool:
            raise ValueError("console_logic_invalid")
        concepts = load_concepts(paths, scope) if enabled and key not in _BUILTINS else None
        with edit_library(paths.database) as db:
            entries = logic_entries(db, scope)
            if key not in _BUILTINS and key not in entries:
                raise ValueError("console_logic_not_found")
            definition = entries.get(key, (True, None))[1]
            if concepts and definition and not concepts.supports(parse_logic(definition["logic"]).claim):
                raise ValueError("console_logic_unmapped")
            store_logic(db, scope, key, enabled, definition)
        return {"id": key}
    concepts = load_concepts(paths, scope)
    logic, payload = bind_logic(payload, concepts)
    enabled = enable_on_create and concepts.supports(logic.claim)
    with edit_library(paths.database) as db:
        entries = logic_entries(db, scope)
        if logic.template_id in entries or logic.template_id in logical_ids(entries, concepts):
            raise ValueError("console_logic_duplicate")
        store_logic(db, scope, logic.template_id, enabled,
                    {"version": 1, "logic": payload, "source": "manual", "evidence": {}})
    return {"id": logic.template_id, "enabled": enabled}


def preview_logic(paths, scope, key):
    rule = _BUILTINS.get(key)
    if not rule:
        entry = read_library(paths.database, scope).get(key)
        if not entry or not entry[1]:
            raise ValueError("console_logic_not_found")
        rule = parse_logic(entry[1]["logic"])
    return _preview(rule, *_inputs(paths, scope))


def preview_logic_draft(paths, scope, payload):
    """Bind an unsaved claim exactly as on creation, without opening the library for writing."""
    policy, catalog, loaded = _inputs(paths, scope)
    concepts = ConceptIndex(usable_profiles(catalog, *loaded) if loaded else ())
    rule, _ = bind_logic(payload, concepts)
    return {"logic_id": rule.template_id, **_preview(rule, policy, catalog, loaded)}


def _preview(rule, policy, catalog, loaded):
    if loaded is None:
        return {"status": "no_profiles", "examples": []}
    if rule.claim and not ConceptIndex(usable_profiles(catalog, *loaded)).supports(rule.claim):
        return {"status": "unmapped", "examples": []}
    pool = build_idea_variant_pool(catalog, loaded[0], enabled_field_ids=loaded[1], templates=(rule,))
    examples = []
    for variant in pool.variants:
        settings = choose_backtest_settings(variant.expression, catalog, policy)
        if formula_selection_candidate(variant.expression, catalog, settings).rejection_reasons:
            continue
        facts = analyze_formula(variant.expression)
        examples.append({"formula": variant.formula, "fields": list(dict.fromkeys(facts.referenced_names)),
                         "operators": list(dict.fromkeys(facts.operator_names))})
        if len(examples) == 3:
            break
    return {"status": "ready" if examples else "no_match", "examples": examples}
