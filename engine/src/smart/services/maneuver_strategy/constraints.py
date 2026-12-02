from __future__ import annotations

from typing import Any

from .config import (
    MISSION_MODE_STANDARD_4BURN,
    MISSION_MODE_STANDARD_NA,
    MISSION_MODE_SUPERSYNC_5BURN,
    MISSION_MODE_SUPERSYNC_NA1P,
    _burn_longitude_window,
    _has_per_burn_longitude_window,
    _linear_range_excess,
    _terminal_raan_constraint,
    _terminal_raan_delta_constraint,
    is_standard_mode,
    is_supersync_mode,
    resolve_mission_mode,
)
from .models import ContinuousThrustManeuverParameter
from .propagator import (
    _in_window,
    _initial_raan_deg,
    _window_distance,
    _wrap180,
)


def continuous_terminal_lon_tolerance_deg(config: dict[str, Any]) -> float:
    continuous_cfg = config.get("continuous_thrust_optimizer", {})
    if isinstance(continuous_cfg, dict):
        value = continuous_cfg.get("terminal_lon_tolerance_deg")
        if value is not None:
            return max(0.0, float(value))
    return 0.01


def standard_terminal_e_tolerance(config: dict[str, Any]) -> float:
    continuous_cfg = config.get("continuous_thrust_optimizer", {})
    if isinstance(continuous_cfg, dict) and continuous_cfg.get("standard_terminal_e_tolerance") is not None:
        return max(1.0e-5, float(continuous_cfg["standard_terminal_e_tolerance"]))
    tol_e = float(config.get("terminal_tolerance", {}).get("e", 1.0e-4))
    return max(tol_e, 5.0e-3)


def pulse_raan_eligibility_margin_deg(config: dict[str, Any]) -> float:
    """Margin (deg) allowed at pulse-planning stage for RAAN/ΔRAAN constraints
    so candidates reachable by continuous-thrust (and optional off-apsis burns)
    are not prematurely pruned."""
    raan_enabled, _ = _terminal_raan_constraint(config)
    raan_delta_enabled, _ = _terminal_raan_delta_constraint(config)
    if not (raan_enabled or raan_delta_enabled):
        return 0.0
    continuous_cfg = config.get("continuous_thrust_optimizer", {})
    base_margin = max(0.0, float(continuous_cfg.get("pulse_raan_margin_deg", 2.5)))
    apsis_cfg = config.get("apsis", {})
    if bool(apsis_cfg.get("allow_off_apsis_burn", False)):
        off_max = max(0.0, float(apsis_cfg.get("off_apsis_max_offset_min", 45.0)))
        return max(base_margin, 2.5 + 0.15 * off_max)
    return base_margin


def _infer_eval_mission_mode(
    config: dict[str, Any],
    parameters: list[ContinuousThrustManeuverParameter],
    mission_mode: str | None,
) -> str:
    if mission_mode in (
        MISSION_MODE_SUPERSYNC_5BURN,
        MISSION_MODE_SUPERSYNC_NA1P,
        MISSION_MODE_STANDARD_4BURN,
        MISSION_MODE_STANDARD_NA,
    ):
        return str(mission_mode)
    resolved = resolve_mission_mode(config)
    if parameters:
        last_label = str(parameters[-1].position_label or "")
        if "修圆" in last_label or "trim" in last_label.lower():
            return MISSION_MODE_STANDARD_NA if resolved == MISSION_MODE_STANDARD_NA else MISSION_MODE_STANDARD_4BURN
        if "近地点" in last_label:
            return MISSION_MODE_SUPERSYNC_5BURN if len(parameters) == 5 else MISSION_MODE_SUPERSYNC_NA1P
    return resolved


def evaluate_continuous_hard_constraints(
    config: dict[str, Any],
    parameters: list[ContinuousThrustManeuverParameter],
    *,
    mission_mode: str | None = None,
) -> dict[str, Any]:
    """Unified hard-constraint evaluator for continuous-thrust solutions.

    Supports ``supersync_5burn``, ``supersync_na1p``, ``standard_4burn``, ``standard_na``, and ``NA+1Trim``.
    """
    resolved_mode = _infer_eval_mission_mode(config, parameters, mission_mode)
    if is_standard_mode(resolved_mode):
        return _evaluate_standard_4burn_hard_constraints(config, parameters)
    return _evaluate_supersync_5burn_hard_constraints(config, parameters)


def _evaluate_common_tail_constraints(
    config: dict[str, Any],
    parameters: list[ContinuousThrustManeuverParameter],
    failed: list[str],
) -> tuple[float, float, float, float]:
    max_burn_time_min = float(config["burn_limit"]["max_total_burn_time_min"])
    max_dur = max(float(item.total_burn_time_min) for item in parameters)
    duration_excess = max(0.0, max_dur - max_burn_time_min)
    if not all(item.duration_ok for item in parameters):
        failed.append("总点火时长")

    per_burn_lon_excess = 0.0
    for item in parameters:
        if _has_per_burn_longitude_window(config, item.maneuver_index) and not item.longitude_ok:
            failed.append(f"MV{item.maneuver_index}经度窗口")
            per_burn_lon_excess += _window_distance(
                item.cutoff_longitude_deg_e,
                _burn_longitude_window(config, item.maneuver_index, kind="planning"),
            )

    last = parameters[-1]
    raan_excess = 0.0
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    if raan_enabled and not _in_window(last.post_raan_deg, raan_window):
        failed.append("末次点火后升交点赤经")
        raan_excess = _window_distance(last.post_raan_deg, raan_window)

    raan_delta_excess = 0.0
    raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
    if raan_delta_enabled:
        raan_delta = _wrap180(last.post_raan_deg - _initial_raan_deg(config))
        raan_delta_excess = _linear_range_excess(raan_delta, raan_delta_window)
        if raan_delta_excess > 1.0e-9:
            failed.append("末次点火后RAAN变化量")

    return duration_excess, per_burn_lon_excess, raan_excess, raan_delta_excess


def _evaluate_supersync_5burn_hard_constraints(
    config: dict[str, Any],
    parameters: list[ContinuousThrustManeuverParameter],
) -> dict[str, Any]:
    if len(parameters) < 3:
        return {
            "passed": False,
            "failed_constraints": ["连续推力参数"],
            "violation_score": 1.0e9,
            "details": {},
        }

    failed: list[str] = []
    mv4 = parameters[-2]
    mv5 = parameters[-1]
    re_km = float(config["earth"]["Re_km"])
    sync_a_km = float(config["target"]["a_km"])
    target_i_deg = float(config["target"]["i_deg"])
    target_lon_deg = float(config["target"]["lon_degE"])
    tolerance = config["terminal_tolerance"]

    mv4_hp_err = abs(mv4.post_a_km * (1.0 - mv4.post_e) - re_km - (sync_a_km - re_km))
    mv4_hp_excess = max(0.0, mv4_hp_err - 0.05)
    if mv4_hp_excess > 0.0:
        failed.append("MV4近地点高度")

    mv4_i_err = abs(mv4.post_i_deg - target_i_deg)
    mv4_i_excess = max(0.0, mv4_i_err - float(tolerance["i_deg"]))
    if mv4_i_excess > 0.0:
        failed.append("MV4倾角")

    mv5_a_err = abs(mv5.post_a_km - sync_a_km)
    mv5_a_excess = max(0.0, mv5_a_err - float(tolerance["a_km"]))
    if mv5_a_excess > 0.0:
        failed.append("MV5半长轴")

    lon_tolerance_deg = continuous_terminal_lon_tolerance_deg(config)
    mv5_lon_err = abs(_wrap180(mv5.cutoff_longitude_deg_e - target_lon_deg))
    mv5_lon_excess = max(0.0, mv5_lon_err - lon_tolerance_deg)
    if mv5_lon_excess > 0.0:
        failed.append("MV5熄火经度")

    duration_excess, per_burn_lon_excess, raan_excess, raan_delta_excess = _evaluate_common_tail_constraints(
        config,
        parameters,
        failed,
    )

    passed = not failed
    violation_score = (
        0.0
        if passed
        else (
            float(len(failed))
            + mv4_hp_excess
            + 10.0 * mv4_i_excess
            + mv5_a_excess
            + 10.0 * mv5_lon_excess
            + duration_excess
            + per_burn_lon_excess
            + raan_excess
            + raan_delta_excess
        )
    )
    return {
        "passed": passed,
        "failed_constraints": failed,
        "violation_score": float(violation_score),
        "details": {
            "mv4_hp_excess_km": float(mv4_hp_excess),
            "mv4_i_excess_deg": float(mv4_i_excess),
            "mv5_a_excess_km": float(mv5_a_excess),
            "mv5_lon_excess_deg": float(mv5_lon_excess),
            "duration_excess_min": float(duration_excess),
            "per_burn_lon_excess_deg": float(per_burn_lon_excess),
            "raan_excess_deg": float(raan_excess),
            "raan_delta_excess_deg": float(raan_delta_excess),
            "mv5_e": float(mv5.post_e),
        },
    }


def _evaluate_standard_4burn_hard_constraints(
    config: dict[str, Any],
    parameters: list[ContinuousThrustManeuverParameter],
) -> dict[str, Any]:
    if len(parameters) < 2:
        return {
            "passed": False,
            "failed_constraints": ["连续推力参数"],
            "violation_score": 1.0e9,
            "details": {},
        }

    failed: list[str] = []
    mv_last = parameters[-1]
    last_label = f"MV{int(mv_last.maneuver_index)}"
    sync_a_km = float(config["target"]["a_km"])
    target_i_deg = float(config["target"]["i_deg"])
    target_lon_deg = float(config["target"]["lon_degE"])
    tolerance = config["terminal_tolerance"]

    mv4_a_err = abs(mv_last.post_a_km - sync_a_km)
    mv4_a_excess = max(0.0, mv4_a_err - float(tolerance["a_km"]))
    if mv4_a_excess > 0.0:
        failed.append(f"{last_label}半长轴")

    e_tol = standard_terminal_e_tolerance(config)
    mv4_e_excess = max(0.0, float(mv_last.post_e) - e_tol)
    if mv4_e_excess > 0.0:
        failed.append(f"{last_label}偏心率")

    mv4_i_err = abs(mv_last.post_i_deg - target_i_deg)
    mv4_i_excess = max(0.0, mv4_i_err - float(tolerance["i_deg"]))
    if mv4_i_excess > 0.0:
        failed.append(f"{last_label}倾角")

    lon_tolerance_deg = continuous_terminal_lon_tolerance_deg(config)
    mv4_lon_err = abs(_wrap180(mv_last.cutoff_longitude_deg_e - target_lon_deg))
    mv4_lon_excess = max(0.0, mv4_lon_err - lon_tolerance_deg)
    if mv4_lon_excess > 0.0:
        failed.append(f"{last_label}熄火经度")

    duration_excess, per_burn_lon_excess, raan_excess, raan_delta_excess = _evaluate_common_tail_constraints(
        config,
        parameters,
        failed,
    )

    passed = not failed
    violation_score = (
        0.0
        if passed
        else (
            float(len(failed))
            + mv4_a_excess
            + 500.0 * mv4_e_excess
            + 10.0 * mv4_i_excess
            + 10.0 * mv4_lon_excess
            + duration_excess
            + per_burn_lon_excess
            + raan_excess
            + raan_delta_excess
        )
    )
    return {
        "passed": passed,
        "failed_constraints": failed,
        "violation_score": float(violation_score),
        "details": {
            "mv4_a_excess_km": float(mv4_a_excess),
            "mv4_e_excess": float(mv4_e_excess),
            "mv4_i_excess_deg": float(mv4_i_excess),
            "mv4_lon_excess_deg": float(mv4_lon_excess),
            "duration_excess_min": float(duration_excess),
            "per_burn_lon_excess_deg": float(per_burn_lon_excess),
            "raan_excess_deg": float(raan_excess),
            "raan_delta_excess_deg": float(raan_delta_excess),
            "mv4_e": float(mv_last.post_e),
            "terminal_e": float(mv_last.post_e),
        },
    }


def continuous_candidate_rank_key(
    hard_constraint_passed: bool,
    violation_score: float,
    total_propellant_kg: float,
    *,
    terminal_e: float = 0.0,
) -> tuple[float, float, float, float]:
    """Ranking key for continuous-thrust candidates:
    feasible first -> lowest violation score -> lowest propellant -> lowest eccentricity.
    """
    return (
        0.0 if hard_constraint_passed else 1.0,
        float(violation_score),
        float(total_propellant_kg),
        float(terminal_e),
    )
