from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from execution.runs import AutomatedRunLimits, validate_automated_run_limits


_CONFIG_KEYS = {
    "generationCount": "generation_count",
    "backtestCount": "backtest_count",
    "explorationPercent": "exploration_percent",
    "selfCorrelationPercent": "self_correlation_percent",
    "mutationPercent": "mutation_percent",
    "directionValidationPercent": "direction_validation_percent",
    "maxPendingSeconds": "max_pending_seconds",
    "maxConsecutiveFailures": "max_consecutive_failures",
    "maxRequestFailures": "max_request_failures",
    "maxInFlightBacktests": "max_in_flight_backtests",
    "explorationSeedAttemptMultiplier": "exploration_seed_attempt_multiplier",
}
# Optional keys keep older config files valid; absent means the field default.
_OPTIONAL_CONFIG_KEYS = {
    "ideaPercent": "idea_percent",
}
OPTIONAL_RUN_CONFIG_KEYS = frozenset(_OPTIONAL_CONFIG_KEYS)


def load_automated_run_limits(
    path: str | Path,
    *,
    cycles: int,
    automatic_submissions_enabled: bool = False,
    optimization_only: bool = False,
) -> AutomatedRunLimits:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        limits = automated_run_limits_from_config(
            payload,
            cycles=cycles,
            automatic_submissions_enabled=automatic_submissions_enabled,
            optimization_only=optimization_only,
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("automated_run_config_file_invalid") from exc
    return limits


def automated_run_limits_from_config(
    payload: object,
    *,
    cycles: int,
    automatic_submissions_enabled: bool = False,
    optimization_only: bool = False,
) -> AutomatedRunLimits:
    if (not isinstance(payload, Mapping) or not set(_CONFIG_KEYS) <= set(payload)
            or not set(payload) <= set(_CONFIG_KEYS) | set(_OPTIONAL_CONFIG_KEYS)):
        raise ValueError("automated_run_config_invalid")
    values: dict[str, int] = {}
    for config_name, field_name in (*_CONFIG_KEYS.items(), *_OPTIONAL_CONFIG_KEYS.items()):
        if config_name not in payload:
            continue
        value = payload[config_name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("automated_run_config_invalid")
        values[field_name] = value
    backtest_count = values["backtest_count"]
    max_backtests = 0 if cycles == -1 else cycles * backtest_count
    if not isinstance(automatic_submissions_enabled, bool):
        raise ValueError("automated_run_automatic_submission_setting_invalid")
    limits = AutomatedRunLimits(
        **values,
        max_cycles=cycles,
        max_backtests=max_backtests,
        real_backtests_authorized=True,
        automatic_submissions_enabled=automatic_submissions_enabled,
        optimization_only=optimization_only,
    )
    validate_automated_run_limits(limits)
    return limits
