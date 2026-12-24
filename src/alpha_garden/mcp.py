"""Zero-dependency stdio MCP server exposing local research queries, pre-checks, and logic library tools."""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

from evaluation.correlation import (
    CORRELATION_CALENDAR_YEARS,
    CORRELATION_CUTOFF,
    MIN_CORRELATION_INTERVALS,
    correlation_check,
    submitted_sharpe,
)
from execution.catalog import load_generation_catalog
from execution.console import ConsolePaths, ConsoleReader
from execution.cycle_candidates import supported_formula_identities
from execution.logic_library import library_page, preview_logic, preview_logic_draft, save_logic
from execution.quality_diagnosis import QualityDiagnosis
from generation.formula import analyze_formula, formula_fingerprint, render_formula
from generation.parser import FormulaSyntaxError, parse_formula
from generation.validation import validate_formula
from learning.pnl import PnlCorrelations
from learning.seed_correlation import assess_seed_correlation
from persistence.backtests import get_backtest_task, list_backtest_tasks
from persistence.catalog import FieldCatalogContext, get_platform_catalog_sync
from persistence.console import read_console_database
from persistence.pnl import list_pnl_series
from persistence.submissions import list_platform_submitted_alphas
from persistence.submitted_sync import SubmittedBaselineUnavailable, require_submitted_baseline
from selection.formulas import formula_selection_candidate
from selection.settings import choose_backtest_settings, load_backtest_settings_policy

_SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
_SERVER_INFO = {"name": "alpha-garden", "version": "0.1.0"}
_SERVER_INSTRUCTIONS = (
    "Alpha Garden local MCP server. Provides read-only research inspection, "
    "local formula syntax/type/selection validation, local self-correlation (SC) "
    "screening against synced submitted alphas, and financial logic library "
    "management. Never runs platform backtests or submits alphas."
)


_DRAFT_PROPERTIES = {
    "name": {"type": "string"},
    "hypothesis": {"type": "string"},
    "claim": {
        "type": "object",
        "properties": {
            "concept": {"type": "string"},
            "behavior": {"type": "string", "enum": ["level", "change", "return", "abnormal_level", "volatility"]},
            "horizon": {"type": "integer", "minimum": 0, "maximum": 2500},
            "reference": {"type": "string", "enum": ["cross_section", "industry", "subindustry"]},
            "direction": {"type": "string", "enum": ["positive", "negative"]},
            "forecast": {"type": "integer", "minimum": 0, "maximum": 2500},
            "condition": {
                "type": ["object", "null"],
                "properties": {
                    "concept": {"type": "string"},
                    "horizon": {"type": "integer", "minimum": 0, "maximum": 2500},
                    "state": {"type": "string", "enum": ["high", "low"]},
                    "effect": {"type": "string", "enum": ["strengthen", "weaken", "require", "reverse"]},
                },
                "required": ["concept", "horizon", "state", "effect"],
                "additionalProperties": False,
            },
        },
        "required": ["concept", "behavior", "horizon", "reference", "direction", "forecast"],
        "additionalProperties": False,
    },
}


class _McpConsoleReader(ConsoleReader):
    """ConsoleReader that falls back to the synced catalog scope when .env is absent."""

    @property
    def account_scope(self) -> str:
        if self.paths.environment.exists():
            return super().account_scope
        if not self.paths.database.exists():
            raise ValueError("mcp_account_scope_missing")
        with read_console_database(self.paths.database) as connection:
            sync = get_platform_catalog_sync(connection)
        if sync is None or not sync.account_scope.strip():
            raise ValueError("mcp_account_scope_missing")
        return sync.account_scope.strip()


def _pending_baseline(exc: SubmittedBaselineUnavailable) -> dict[str, Any]:
    return {"state": "pending", "baseline_ready": False, "reason": str(exc).partition(":")[0],
            "reference_count": None}


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    return value


def _require_str(arguments: Mapping[str, Any], key: str, *, required: bool = True, default: str = "") -> str:
    if key not in arguments or arguments[key] is None:
        if required:
            raise ValueError(f"mcp_argument_required:{key}")
        return default
    value = arguments[key]
    if not isinstance(value, str):
        raise ValueError(f"mcp_argument_invalid:{key}")
    cleaned = value.strip()
    if required and not cleaned:
        raise ValueError(f"mcp_argument_required:{key}")
    return cleaned


def _optional_bool(arguments: Mapping[str, Any], key: str, *, default: bool = False) -> bool:
    if key not in arguments or arguments[key] is None:
        return default
    value = arguments[key]
    if type(value) is not bool:
        raise ValueError(f"mcp_argument_invalid:{key}")
    return value


def _bounded_int(arguments: Mapping[str, Any], key: str, *, default: int, minimum: int = 1, maximum: int = 50) -> int:
    if key not in arguments or arguments[key] is None:
        return default
    value = arguments[key]
    if type(value) is not int or value < minimum:
        raise ValueError(f"mcp_argument_invalid:{key}")
    return min(value, maximum)


def _draft(arguments: dict[str, Any]) -> dict[str, Any]:
    if set(arguments) != set(_DRAFT_PROPERTIES) or not isinstance(arguments["claim"], dict):
        raise ValueError("console_logic_invalid")
    return {**arguments, "claim": {"condition": None, **arguments["claim"]}}


def _normalize_grade(raw: str) -> str:
    if not raw:
        return ""
    upper = raw.upper()
    return upper if upper.startswith("RANKED_") else upper


class AlphaGardenMcpServer:
    """Dispatches local MCP requests without performing any platform network writes."""

    def __init__(self, paths: ConsolePaths, *, read_only: bool = False) -> None:
        self.paths = paths
        self.read_only = read_only
        self.reader = _McpConsoleReader(paths)
        self.diagnosis = QualityDiagnosis(self.reader)
        self._tool_specs: list[tuple[dict[str, Any], Callable[[dict[str, Any]], dict[str, Any]]]] = [
            (
                {
                    "name": "research_overview",
                    "description": "Get local research totals, 15-day backtest activity, submitted grade distribution, remaining optimization attempts, latest cycle progress, and recent runs.",
                    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_research_overview,
            ),
            (
                {
                    "name": "search_catalog",
                    "description": "Search locally synced WorldQuant BRAIN data fields or operators.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": ["fields", "operators"], "description": "Catalog table to query."},
                            "search": {"type": "string", "description": "Case-insensitive substring matching name or description."},
                            "category": {"type": "string", "description": "Exact category filter."},
                            "dataset": {"type": "string", "description": "Exact dataset_id filter (only applies when kind='fields')."},
                            "page": {"type": "integer", "minimum": 1, "default": 1},
                            "page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
                        },
                        "required": ["kind"],
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_search_catalog,
            ),
            (
                {
                    "name": "list_formulas",
                    "description": "List locally recorded formulas across all backtests, optimization parents, qualified archive, submission candidates, or submitted alphas.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "category": {
                                "type": "string",
                                "enum": ["all", "optimization", "archive", "candidates", "submitted"],
                                "default": "all",
                            },
                            "search": {"type": "string", "description": "Filter by task_id or platform alpha_id."},
                            "grade": {
                                "type": "string",
                                "description": "Grade filter such as SPECTACULAR, EXCELLENT, GOOD, AVERAGE, INFERIOR, or RANKED_GOOD.",
                            },
                            "run_id": {"type": "string"},
                            "source": {
                                "type": "string",
                                "enum": ["", "exploration", "sc", "mutation", "reversal"],
                                "description": "Allowed only when category='optimization'.",
                            },
                            "page": {"type": "integer", "minimum": 1, "default": 1},
                            "page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
                        },
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_list_formulas,
            ),
            (
                {
                    "name": "get_formula_detail",
                    "description": "Inspect one local backtest task: expression, settings, checks, yearly stats, lineage, and optional direct children.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "task_id": {"type": "string"},
                            "include_children": {"type": "boolean", "default": False},
                        },
                        "required": ["task_id"],
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_get_formula_detail,
            ),
            (
                {
                    "name": "list_seeds",
                    "description": "List all historical roots (including retired ones) or active normal branches. Use retired, not remaining attempts, to identify retirement.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "mode": {"type": "string", "enum": ["roots", "normal"], "default": "roots"},
                            "search": {"type": "string"},
                            "page": {"type": "integer", "minimum": 1, "default": 1},
                            "page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
                        },
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_list_seeds,
            ),
            (
                {
                    "name": "diagnose_quality",
                    "description": "Aggregate quality and local SC checks. If local_sc.baseline_ready is false, counts are null and correlation_records are omitted.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "days": {"type": "string", "enum": ["7", "15", "30", "all"], "default": "30"},
                            "mode": {"type": "string", "enum": ["all", "normal", "optimization", "unassigned"], "default": "all"},
                            "run_id": {"type": "string"},
                            "source": {"type": "string", "enum": ["", "exploration", "mutation", "sc", "reversal"]},
                            "include_records": {"type": "boolean", "default": False},
                        },
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_diagnose_quality,
            ),
            (
                {
                    "name": "validate_formula",
                    "description": "Validate FASTEXPR locally. tested_count counts attempts for this account and formula across settings. accepted_count and completed_count track actual outcomes.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"formula": {"type": "string"}},
                        "required": ["formula"],
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_validate_formula,
            ),
            (
                {
                    "name": "check_local_sc",
                    "description": "Run local self-correlation (SC) screening for a completed task_id against locally synced submitted alphas (cutoff 0.7, >=10% Sharpe exemption).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"task_id": {"type": "string"}},
                        "required": ["task_id"],
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_check_local_sc,
            ),
            (
                {
                    "name": "list_financial_logics",
                    "description": "List built-in and custom financial logic templates together with locally mapped economic concepts.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "only_enabled": {"type": "boolean", "default": False},
                            "include_concepts": {"type": "boolean", "default": True},
                        },
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_list_financial_logics,
            ),
            (
                {
                    "name": "preview_financial_logic",
                    "description": "Preview up to 3 candidates. Supply either logic_id alone or an unsaved {name, hypothesis, claim}, never both. No writes or backtests.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"logic_id": {"type": "string"}, **_DRAFT_PROPERTIES},
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                },
                self._tool_preview_financial_logic,
            ),
            (
                {
                    "name": "save_financial_logic",
                    "description": "Write only with explicit user approval. New claims are saved disabled. Enabling an ID separately requires a successful fresh preview.",
                    "inputSchema": {
                        "type": "object",
                        "description": "Provide either {id, enabled} to toggle an entry, or {name, hypothesis, claim} to add a custom logic.",
                        "properties": {
                            "id": {"type": "string"},
                            "enabled": {"type": "boolean"},
                            **_DRAFT_PROPERTIES,
                        },
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
                },
                self._tool_save_financial_logic,
            ),
        ]
        self._handlers = {spec["name"]: handler for spec, handler in self._tool_specs}

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            spec
            for spec, _ in self._tool_specs
            if not (self.read_only and spec["name"] == "save_financial_logic")
        ]

    def handle_message(self, raw_line: str) -> dict[str, Any] | None:
        try:
            message = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            return _error_response(None, -32700, f"Parse error: {exc.msg}")
        if not isinstance(message, Mapping) or message.get("jsonrpc") != "2.0":
            return _error_response(None, -32600, "Invalid Request")
        request_id = message.get("id")
        method = message.get("method")
        if not isinstance(method, str):
            return _error_response(request_id, -32600, "Invalid Request")
        # Notifications have no id and expect no response.
        if "id" not in message or request_id is None and method.startswith("notifications/"):
            return None
        params = message.get("params") or {}
        if not isinstance(params, Mapping):
            return _error_response(request_id, -32602, "Invalid params")
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = requested if requested in _SUPPORTED_PROTOCOL_VERSIONS else _SUPPORTED_PROTOCOL_VERSIONS[-1]
            return _result_response(
                request_id,
                {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": _SERVER_INFO,
                    "instructions": _SERVER_INSTRUCTIONS,
                },
            )
        if method == "ping":
            return _result_response(request_id, {})
        if method == "tools/list":
            return _result_response(request_id, {"tools": self.list_tools()})
        if method == "tools/call":
            return self._handle_tool_call(request_id, params)
        return _error_response(request_id, -32601, f"Method not found: {method}")

    def _handle_tool_call(self, request_id: Any, params: Mapping[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(name, str) or name not in self._handlers:
            return _error_response(request_id, -32602, f"Unknown tool: {name!r}")
        if not isinstance(arguments, Mapping):
            return _error_response(request_id, -32602, "Tool arguments must be an object")
        try:
            payload = _sanitize_json(self._handlers[name](dict(arguments)))
        except (ValueError, FormulaSyntaxError, FileNotFoundError, sqlite3.Error) as exc:
            error_payload = {"error": str(exc)}
            return _result_response(
                request_id,
                {
                    "content": [{"type": "text", "text": json.dumps(error_payload, ensure_ascii=False)}],
                    "structuredContent": error_payload,
                    "isError": True,
                },
            )
        return _result_response(
            request_id,
            {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                "structuredContent": payload,
                "isError": False,
            },
        )

    def _tool_research_overview(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if arguments:
            raise ValueError("mcp_unexpected_arguments")
        return {
            "account_scope": self.reader.account_scope,
            "activity": self.reader.dashboard_activity(),
            "grades": self.reader.dashboard_grades(),
            "research": self.reader.dashboard_research(),
            "progress": self.reader.dashboard_progress(),
            "recent_runs": self.reader.runs(page=1, page_size=5),
        }

    def _tool_search_catalog(self, arguments: dict[str, Any]) -> dict[str, Any]:
        kind = _require_str(arguments, "kind")
        search = _require_str(arguments, "search", required=False)
        category = _require_str(arguments, "category", required=False)
        dataset = _require_str(arguments, "dataset", required=False)
        page = _bounded_int(arguments, "page", default=1, maximum=10000)
        page_size = _bounded_int(arguments, "page_size", default=20, maximum=50)
        return self.reader.catalog(
            kind=kind, search=search, category=category, dataset=dataset, page=page, page_size=page_size
        )

    def _tool_list_formulas(self, arguments: dict[str, Any]) -> dict[str, Any]:
        category = _require_str(arguments, "category", required=False, default="all")
        search = _require_str(arguments, "search", required=False)
        grade = _normalize_grade(_require_str(arguments, "grade", required=False))
        run_id = _require_str(arguments, "run_id", required=False)
        source = _require_str(arguments, "source", required=False)
        page = _bounded_int(arguments, "page", default=1, maximum=10000)
        page_size = _bounded_int(arguments, "page_size", default=20, maximum=50)
        return self.reader.formulas(
            category=category, search=search, grade=grade, run_id=run_id, source=source, page=page, page_size=page_size
        )

    def _tool_get_formula_detail(self, arguments: dict[str, Any]) -> dict[str, Any]:
        task_id = _require_str(arguments, "task_id")
        include_children = _optional_bool(arguments, "include_children", default=False)
        detail = self.reader.formula_detail(task_id)
        if include_children:
            detail["children"] = self.reader.formula_children(task_id, page=1, page_size=20)
        return detail

    def _tool_list_seeds(self, arguments: dict[str, Any]) -> dict[str, Any]:
        mode = _require_str(arguments, "mode", required=False, default="roots")
        search = _require_str(arguments, "search", required=False)
        page = _bounded_int(arguments, "page", default=1, maximum=10000)
        page_size = _bounded_int(arguments, "page_size", default=20, maximum=50)
        return self.reader.seeds(mode=mode, search=search, page=page, page_size=page_size)

    def _tool_diagnose_quality(self, arguments: dict[str, Any]) -> dict[str, Any]:
        days = _require_str(arguments, "days", required=False, default="30")
        mode = _require_str(arguments, "mode", required=False, default="all")
        run_id = _require_str(arguments, "run_id", required=False)
        source = _require_str(arguments, "source", required=False)
        include_records = _optional_bool(arguments, "include_records", default=False)
        quality = self.diagnosis.quality(days=days, mode=mode, run_id=run_id, source=source)
        result = {
            "configuration": quality["configuration"],
            "configurations": quality["configurations"],
            "runs": quality["runs"],
            "since": quality["since"],
            "until": quality["until"],
            "total": quality["total"],
            "completed": quality["completed"],
            "inflight": quality["inflight"],
            "errors": quality["errors"],
            "analyzable": quality["analyzable"],
            "thresholds": quality["thresholds"],
            "reasons": quality["reasons"],
            "platform": quality["platform"],
        }
        if include_records:
            result["quality_records"] = quality["records"][:50]
        try:
            correlation = self.diagnosis.correlation(
                days=days, mode=mode, run_id=run_id, source=source,
                configuration=quality["configuration"], require_baseline=True,
            )
        except SubmittedBaselineUnavailable as exc:
            result["local_sc"] = {**_pending_baseline(exc), "counts": None, "improvement_passed": None}
            return result
        result["local_sc"] = {
            "baseline_ready": True,
            "counts": correlation["counts"],
            "reference_count": correlation["reference_count"],
            "cutoff": correlation["cutoff"],
            "minimum_intervals": correlation["minimum_intervals"],
            "improvement_passed": correlation["improvement_passed"],
        }
        if include_records:
            result["correlation_records"] = correlation["records"][:50]
        return result

    def _tool_validate_formula(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_formula = _require_str(arguments, "formula")
        try:
            expression = parse_formula(raw_formula).expression
        except FormulaSyntaxError as exc:
            return {
                "valid": False,
                "canonical_formula": None,
                "fingerprint": None,
                "already_tested": False,
                "tested_count": 0,
                "planned_count": 0,
                "accepted_count": 0,
                "completed_count": 0,
                "already_submitted": False,
                "syntax_error": str(exc),
                "validation_issues": [],
                "selection_rejections": [],
                "recommended_settings": None,
                "referenced_fields": [],
                "referenced_operators": [],
            }
        scope = self.reader.account_scope
        policy = load_backtest_settings_policy(self.paths.settings)
        context = FieldCatalogContext(
            policy.instrument_type, policy.region, policy.universe, policy.delay
        )
        facts = analyze_formula(expression)
        canonical_formula = render_formula(expression)
        fingerprint = formula_fingerprint(expression)
        with read_console_database(self.paths.database) as connection:
            catalog = load_generation_catalog(connection, context, account_scope=scope)
            validation = validate_formula(expression, catalog)
            issues = [{"code": issue.code, "location": issue.location} for issue in validation.issues]
            selection_rejections: list[str] = []
            recommended_settings: dict[str, Any] | None = None
            if validation.is_valid:
                settings = choose_backtest_settings(expression, catalog, policy)
                candidate = formula_selection_candidate(expression, catalog, settings)
                selection_rejections = list(candidate.rejection_reasons)
                recommended_settings = settings.as_platform_dict()
            matches = [task for task in list_backtest_tasks(connection)
                       if task.account_scope == scope and task.formula_fingerprint == fingerprint]
            tested_count = sum(task.was_attempted for task in matches)
            submitted = list_platform_submitted_alphas(connection, account_scope=scope)
            submitted_identities = supported_formula_identities(tuple(item.formula for item in submitted))
            already_submitted = fingerprint in submitted_identities.formula_fingerprints
        return {
            "valid": not issues and not selection_rejections,
            "canonical_formula": canonical_formula,
            "fingerprint": fingerprint,
            "already_tested": tested_count > 0,
            "tested_count": tested_count,
            "planned_count": sum(task.status == "created" and not task.was_attempted for task in matches),
            # A task between retries still has a recorded first remote acceptance.
            "accepted_count": sum(task.remote_id is not None or task.platform_error_at is not None for task in matches),
            "completed_count": sum(task.status == "completed" for task in matches),
            "already_submitted": already_submitted,
            "syntax_error": None,
            "validation_issues": issues,
            "selection_rejections": selection_rejections,
            "recommended_settings": recommended_settings,
            "referenced_fields": list(dict.fromkeys(facts.referenced_names)),
            "referenced_operators": list(dict.fromkeys(facts.operator_names)),
        }

    def _tool_check_local_sc(self, arguments: dict[str, Any]) -> dict[str, Any]:
        task_id = _require_str(arguments, "task_id")
        scope = self.reader.account_scope
        with read_console_database(self.paths.database) as connection:
            snapshot = get_backtest_task(connection, task_id)
            if snapshot is None or snapshot.task.account_scope != scope:
                raise ValueError("mcp_task_not_found")
            if snapshot.task.status != "completed" or snapshot.result is None:
                raise ValueError("mcp_task_not_completed")
            try:
                require_submitted_baseline(connection, account_scope=scope)
            except SubmittedBaselineUnavailable as exc:
                return {**_pending_baseline(exc), "task_id": task_id, "alpha_id": snapshot.task.platform_alpha_id,
                        "compared_count": None, "max_correlation": None, "max_reference_alpha_id": None,
                        "conflicts": None}
            references = list_platform_submitted_alphas(connection, account_scope=scope)
            alpha_ids = {ref.platform_alpha_id for ref in references if ref.platform_alpha_id}
            if snapshot.task.platform_alpha_id:
                alpha_ids.add(snapshot.task.platform_alpha_id)
            series = list_pnl_series(
                connection, account_scope=scope, platform_alpha_ids=frozenset(alpha_ids)
            )
        correlations = PnlCorrelations(series)
        assessment = assess_seed_correlation(
            snapshot, references, series, correlations=correlations, require_candidate_curve=True
        )
        ref_by_id = {ref.platform_alpha_id: ref for ref in references}
        conflicts = []
        for peer_id, corr_value in sorted(assessment.peers, key=lambda item: (-item[1], item[0])):
            if corr_value < CORRELATION_CUTOFF:
                continue
            ref = ref_by_id.get(peer_id)
            ref_sharpe = submitted_sharpe(ref.raw_payload) if ref is not None else None
            check_state = correlation_check(corr_value, snapshot.result.sharpe, ref_sharpe)
            conflicts.append({
                "reference_alpha_id": peer_id,
                "correlation": round(corr_value, 6),
                "sharpe_improvement_passed": check_state == "passed",
                "check_state": check_state,
            })
        state = "no_references" if not references and assessment.state == "passed" else assessment.state
        return {
            "task_id": task_id,
            "alpha_id": snapshot.task.platform_alpha_id,
            "state": state,
            "baseline_ready": True,
            "reference_count": len(references),
            "compared_count": assessment.compared,
            "cutoff": CORRELATION_CUTOFF,
            "minimum_intervals": MIN_CORRELATION_INTERVALS,
            "calendar_years": CORRELATION_CALENDAR_YEARS,
            "max_correlation": round(assessment.maximum, 6) if assessment.maximum is not None else None,
            "max_reference_alpha_id": assessment.reference_id,
            "conflicts": conflicts,
        }

    def _tool_list_financial_logics(self, arguments: dict[str, Any]) -> dict[str, Any]:
        only_enabled = _optional_bool(arguments, "only_enabled", default=False)
        include_concepts = _optional_bool(arguments, "include_concepts", default=True)
        page = library_page(self.paths, self.reader.account_scope)
        items = page["items"]
        if only_enabled:
            items = [item for item in items if item["enabled"]]
        result: dict[str, Any] = {
            "items": items,
            "families": page["families"],
            "total": len(items),
        }
        if include_concepts:
            result["concepts"] = page["concepts"]
            result["aliases"] = page["aliases"]
        return result

    def _tool_preview_financial_logic(self, arguments: dict[str, Any]) -> dict[str, Any]:
        scope = self.reader.account_scope
        if set(arguments) == {"logic_id"}:
            return preview_logic(self.paths, scope, _require_str(arguments, "logic_id"))
        if set(arguments) != set(_DRAFT_PROPERTIES):
            raise ValueError("mcp_expected_logic_id_or_draft")
        return preview_logic_draft(self.paths, scope, _draft(arguments))

    def _tool_save_financial_logic(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.read_only:
            raise ValueError("mcp_read_only")
        scope = self.reader.account_scope
        if set(arguments) == {"id", "enabled"}:
            key = _require_str(arguments, "id")
            enabled = arguments["enabled"]
            if type(enabled) is not bool:
                raise ValueError("mcp_argument_invalid:enabled")
            if enabled:
                preview = preview_logic(self.paths, scope, key)
                if preview["status"] != "ready" or not preview["examples"]:
                    raise ValueError(f"mcp_logic_preview_required:{preview['status']}")
            return {**save_logic(self.paths, scope, {"id": key, "enabled": enabled}), "enabled": enabled}
        return save_logic(self.paths, scope, _draft(arguments), enable_on_create=False)


def _result_response(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error_response(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def run_mcp_stdio_server(
    paths: ConsolePaths,
    *,
    read_only: bool = False,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Serve MCP JSON-RPC messages over stdio until EOF."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    server = AlphaGardenMcpServer(paths, read_only=read_only)
    for line in in_stream:
        stripped = line.strip()
        if not stripped:
            continue
        response = server.handle_message(stripped)
        if response is None:
            continue
        out_stream.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n")
        out_stream.flush()
    return 0
