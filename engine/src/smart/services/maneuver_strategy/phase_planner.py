from __future__ import annotations

import math
from datetime import timedelta
from itertools import product
from time import perf_counter
from typing import Any

import numpy as np

try:
    from scipy.optimize import minimize
except Exception:  # pragma: no cover - optional runtime fallback
    minimize = None

from smart.services.earth_orientation import parse_utc
from .constants import BEIJING_OFFSET, G0_M_S2
from .config import (
    _burn_longitude_window,
    _classify_orbit,
    _first_post_a_control_km,
    _linear_range_excess,
    _optional_float,
    _terminal_raan_constraint,
    _terminal_raan_delta_constraint,
    normalize_design_maneuver_strategy_payload,
)
from .models import DesignManeuverBurn, DesignManeuverResult
from .propagator import _alpha_from_local_horizontal_vector, _build_checks, _burn_time_for_delta_v, _find_initial_burn_event, _find_next_burn_event, _in_window, _initial_raan_deg, _initial_state_km, _local_horizontal_direction, _orbit_period_min, _rv_to_coe, _solve_dv_for_target_a, _terminal_inclination_trim_delta_v_mps, _uniform_spread, _window_distance, _wrap180
from .config import (
    MISSION_MODE_STANDARD_4BURN,
    MISSION_MODE_SUPERSYNC_5BURN,
    apply_mission_mode_override,
    is_standard_mode,
    is_supersync_mode,
    resolve_mission_mode,
    resolve_standard_burn_count,
    resolve_supersync_burn_count,
)
from .standard_pulse_planner import plan_standard_4burn_pulse
from .supersync_pulse_planner import plan_supersync_5burn_pulse as _plan_v51_hard_constrained

def plan_design_maneuver_strategy(
    payload: dict[str, Any] | None,
    *,
    feasibility_only: bool = False,
    mission_mode: str | None = None,
) -> DesignManeuverResult:
    config = apply_mission_mode_override(payload, mission_mode)
    resolved_mode = resolve_mission_mode(config, mission_mode=mission_mode)
    warnings: list[str] = []

    initial = config["initial"]
    earth = config["earth"]
    target = config["target"]
    engine = config["engine"]
    burn_limit = config["burn_limit"]
    count_cfg = config["maneuver_count"]
    distribution = config["distribution"]
    supersync = config["supersynchronous_transfer"]
    alpha_cfg = config["alpha"]

    mu = float(earth["mu_km3_s2"])
    a0 = float(initial["a_km"])
    e0 = float(initial["e"])
    i0 = float(initial["i_deg"])
    a_target = float(target["a_km"])
    e_target = float(target["e"])
    i_target = float(target["i_deg"])
    r_a0 = a0 * (1.0 + e0)
    h_a0 = r_a0 - float(earth["Re_km"])
    h_sync = a_target - float(earth["Re_km"])

    orbit_type = _classify_orbit(config, r_a0, a_target)
    dv_tail_apogee_est, dv_tail_perigee_est = _estimate_tail_delta_v(config, orbit_type)
    dv_total_est = _estimate_total_delta_v(
        config,
        orbit_type,
        dv_tail_apogee_est=dv_tail_apogee_est,
        dv_tail_perigee_est=dv_tail_perigee_est,
    )
    design_dv = _estimate_design_single_burn_dv(config, float(initial["m0_kg"]))
    recommended_count = _recommend_count(config, orbit_type, dv_total_est, design_dv)
    user_count = int(count_cfg["user"])
    actual_count = user_count if user_count > 0 else recommended_count
    actual_count = max(1, actual_count)
    if orbit_type == "supersynchronous_transfer" and actual_count < 2:
        warnings.append("超同步转移至少需要 2 次变轨，已按 2 次生成。")
        actual_count = 2
    if bool(supersync["tail_fixed_enabled"]):
        tail_count = int(supersync["tail_fixed_count"])
        if orbit_type == "supersynchronous_transfer" and actual_count < tail_count:
            warnings.append(f"固定尾段要求变轨次数不小于 {tail_count}，已自动抬高。")
            actual_count = tail_count
    if user_count > 0 and user_count < recommended_count:
        warnings.append("用户指定次数小于自动推荐次数，可能导致点火时长超限。")

    if bool(config["hard_constraint_planner"]["enabled"]):
        if is_standard_mode(resolved_mode):
            std_n = resolve_standard_burn_count(config, resolved_mode)
            return plan_standard_4burn_pulse(
                config,
                orbit_type=orbit_type,
                dv_total_est=dv_total_est,
                design_dv=design_dv,
                recommended_count=std_n,
                actual_count=std_n,
                user_count=user_count,
                warnings=warnings,
                feasibility_only=feasibility_only,
            )
        if is_supersync_mode(resolved_mode):
            sup_n = resolve_supersync_burn_count(config, resolved_mode, recommended_count=recommended_count)
            res = _plan_v51_hard_constrained(
                config,
                orbit_type=orbit_type,
                dv_total_est=dv_total_est,
                design_dv=design_dv,
                recommended_count=recommended_count,
                actual_count=sup_n,
                user_count=user_count if user_count > 0 else sup_n,
                warnings=warnings,
                feasibility_only=feasibility_only,
            )
            res.summary["mission_mode"] = resolved_mode
            return res

    apsis_pattern = _apsis_pattern(config, orbit_type, actual_count)
    delta_vs = _distribute_delta_v(
        config,
        orbit_type,
        actual_count,
        dv_total_est,
        dv_tail_apogee_est,
        dv_tail_perigee_est,
    )
    alpha_values = _alpha_values(config, orbit_type, apsis_pattern)
    phase_plan = _select_phase_plan(
        config,
        orbit_type=orbit_type,
        apsis_pattern=apsis_pattern,
        delta_vs=delta_vs,
        alpha_values=alpha_values,
    )
    delta_vs = phase_plan["delta_vs"]
    alpha_values = phase_plan["alpha_values"]
    if phase_plan["burns"]:
        burns = phase_plan["burns"]
    else:
        burns = _build_burns(
            config,
            apsis_pattern=apsis_pattern,
            delta_vs=delta_vs,
            alpha_values=alpha_values,
            warnings=warnings,
            q_sequence_override=phase_plan["q_sequence"],
        )
    ignore_uniform = bool(phase_plan["delta_v_optimized"])
    checks = _build_checks(config, burns, ignore_uniform=ignore_uniform)
    duration_limit = float(burn_limit["max_total_burn_time_min"])
    duration_ok = all(burn.total_burn_time_min <= duration_limit + 1.0e-9 for burn in burns)
    longitude_ok = all(burn.longitude_ok for burn in burns)
    uniform_spread = _uniform_spread([burn.delta_v_mps for burn in burns if burn.burn_type != "tail_fixed"])
    uniform_ok = ignore_uniform or uniform_spread <= float(distribution["max_uniform_dv_spread_mps"]) + 1.0e-9
    if not duration_ok:
        warnings.append("至少一次点火总时长超过上限。")
    if not longitude_ok:
        warnings.append("至少一次点火经度未落入规划窗口。")
    if not uniform_ok:
        warnings.append("参与分配的点火 Δv 离散度超过均匀性约束。")

    terminal_a = burns[-1].post_a_km if burns else a0
    terminal_e = burns[-1].post_e if burns else e0
    terminal_i = burns[-1].post_i_deg if burns else i0
    terminal_raan = burns[-1].post_raan_deg if burns else 0.0
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    raan_excess = _window_distance(terminal_raan, raan_window) if (raan_enabled and burns) else 0.0
    raan_ok = raan_excess <= 1.0e-9
    if raan_enabled and not raan_ok:
        warnings.append("末次点火结束后升交点赤经未落入目标范围。")
    terminal_raan_delta = _wrap180(terminal_raan - _initial_raan_deg(config)) if burns else 0.0
    raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
    raan_delta_excess = _linear_range_excess(terminal_raan_delta, raan_delta_window) if (raan_delta_enabled and burns) else 0.0
    raan_delta_ok = raan_delta_excess <= 1.0e-9
    if raan_delta_enabled and not raan_delta_ok:
        warnings.append("末次点火结束后RAAN变化量未落入目标范围。")
    terminal_errors = {
        "a_km": terminal_a - a_target,
        "e": terminal_e - e_target,
        "i_deg": terminal_i - i_target,
        "lon_deg": _wrap180((burns[-1].longitude_deg_e if burns else 0.0) - float(target["lon_degE"])),
        "raan_excess_deg": raan_excess,
        "raan_delta_excess_deg": raan_delta_excess,
    }
    summary = {
        "initial_apogee_altitude_km": h_a0,
        "sync_altitude_km": h_sync,
        "orbit_type": orbit_type,
        "estimated_total_delta_v_mps": dv_total_est,
        "design_single_burn_delta_v_mps": design_dv,
        "recommended_count": recommended_count,
        "user_count": user_count,
        "actual_count": actual_count,
        "apsis_pattern": ",".join(apsis_pattern),
        "q_sequence": ",".join(str(value) for value in phase_plan["q_sequence"]),
        "phase_optimized": bool(phase_plan["optimized"]),
        "phase_delta_v_optimized": bool(phase_plan["delta_v_optimized"]),
        "phase_alpha_optimized": bool(phase_plan["alpha_optimized"]),
        "optimized_propellant_kg": sum(burn.propellant_kg for burn in burns),
        "phase_lon_error_before_deg": phase_plan["initial_error_deg"],
        "duration_ok": duration_ok,
        "longitude_ok": longitude_ok,
        "terminal_raan_deg": terminal_raan,
        "raan_ok": raan_ok,
        "terminal_raan_delta_deg": terminal_raan_delta,
        "raan_delta_ok": raan_delta_ok,
        "uniform_spread_mps": uniform_spread,
        "uniform_ok": uniform_ok,
        "terminal_errors": terminal_errors,
        "phase_diagnostics": dict(phase_plan.get("diagnostics", {})),
    }
    return DesignManeuverResult(config=config, summary=summary, burns=burns, checks=checks, warnings=warnings)


def _estimate_design_single_burn_dv(config: dict[str, Any], mass_kg: float) -> float:
    engine = config["engine"]
    limit = config["burn_limit"]
    use_settling = bool(engine["use_settling"])
    tau_set = float(engine["tau_set_s"]) if use_settling else 0.0
    isp_set = max(1.0, float(engine["Isp_set_s"]))
    f_set = max(0.0, float(engine["F_set_N"]))
    isp_main_eff = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))
    c_main_eff = isp_main_eff * G0_M_S2
    mdot_main = max(1.0e-12, float(engine["F_main_N"]) / c_main_eff)
    max_total_s = max(0.0, float(limit["max_total_burn_time_min"]) * 60.0)
    tau_main_max = max_total_s - tau_set if bool(limit["include_settling_in_burn_time"]) else max_total_s
    tau_main_max = max(0.0, tau_main_max)
    mdot_set = f_set / (isp_set * G0_M_S2) if use_settling else 0.0
    mp_set = min(max(0.0, mass_kg * 0.95), mdot_set * tau_set)
    m_after_set = max(1.0, mass_kg - mp_set)
    dv_set = isp_set * G0_M_S2 * math.log(mass_kg / m_after_set) if mp_set > 0.0 else 0.0
    mp_main = min(max(0.0, m_after_set * 0.95), mdot_main * tau_main_max)
    dv_main = c_main_eff * math.log(m_after_set / (m_after_set - mp_main)) if mp_main > 0.0 else 0.0
    return max(1.0, min(float(limit["design_dv_per_burn_mps"]), float(limit["burn_utilization"]) * (dv_set + dv_main)))


def _estimate_total_delta_v(
    config: dict[str, Any],
    orbit_type: str,
    *,
    dv_tail_apogee_est: float,
    dv_tail_perigee_est: float,
) -> float:
    count_cfg = config["maneuver_count"]
    if float(count_cfg["total_dv_est_user_mps"]) > 0.0:
        return float(count_cfg["total_dv_est_user_mps"])
    initial = config["initial"]
    target = config["target"]
    earth = config["earth"]
    mu = float(earth["mu_km3_s2"])
    a0 = float(initial["a_km"])
    e0 = float(initial["e"])
    r_a0 = a0 * (1.0 + e0)
    v_a0 = math.sqrt(max(0.0, mu * (2.0 / r_a0 - 1.0 / a0)))
    v_sync = math.sqrt(mu / float(target["a_km"]))
    di = math.radians(abs(float(initial["i_deg"]) - float(target["i_deg"])))
    dv_standard = math.sqrt(max(0.0, v_a0 * v_a0 + v_sync * v_sync - 2.0 * v_a0 * v_sync * math.cos(di)))
    dv_standard_mps = dv_standard * 1000.0 + float(target["dv_lon_margin_mps"])
    if orbit_type == "supersynchronous_transfer":
        plane_margin = max(0.0, abs(float(initial["i_deg"]) - float(target["i_deg"])) * 15.0)
        return max(dv_standard_mps, dv_tail_apogee_est + dv_tail_perigee_est + plane_margin + float(target["dv_lon_margin_mps"]))
    return dv_standard_mps


def _estimate_tail_delta_v(config: dict[str, Any], orbit_type: str) -> tuple[float, float]:
    if orbit_type != "supersynchronous_transfer":
        return 0.0, 0.0
    supersync = config["supersynchronous_transfer"]
    tail_apogee_user = _optional_float(supersync.get("dv_tail_apogee_fixed_mps"))
    tail_perigee_user = _optional_float(supersync.get("dv_tail_perigee_fixed_mps"))
    if (tail_apogee_user or 0.0) > 0.0 or (tail_perigee_user or 0.0) > 0.0:
        return (
            max(0.0, float(tail_apogee_user or 0.0)),
            max(0.0, float(tail_perigee_user or 0.0)),
        )
    initial = config["initial"]
    earth = config["earth"]
    mu = float(earth["mu_km3_s2"])
    a0 = float(initial["a_km"])
    e0 = float(initial["e"])
    r_a = a0 * (1.0 + e0)
    a_tail = float(supersync["a_tail_apogee_plus_fixed_km"])
    a_final = float(supersync["a_tail_perigee_plus_fixed_km"])
    v_before_a = math.sqrt(max(0.0, mu * (2.0 / r_a - 1.0 / a0)))
    v_after_a = math.sqrt(max(0.0, mu * (2.0 / r_a - 1.0 / a_tail)))
    r_p_tail = max(float(earth["Re_km"]) + 1.0, 2.0 * a_tail - r_a)
    v_before_p = math.sqrt(max(0.0, mu * (2.0 / r_p_tail - 1.0 / a_tail)))
    v_after_p = math.sqrt(max(0.0, mu * (2.0 / r_p_tail - 1.0 / a_final)))
    return abs(v_after_a - v_before_a) * 1000.0, abs(v_after_p - v_before_p) * 1000.0


def _recommend_count(config: dict[str, Any], orbit_type: str, total_dv: float, design_dv: float) -> int:
    count_cfg = config["maneuver_count"]
    supersync = config["supersynchronous_transfer"]
    n_raw = math.ceil(max(0.0, total_dv) / max(1.0, design_dv))
    if orbit_type == "supersynchronous_transfer":
        n_geom_min = 2
        if bool(supersync["tail_fixed_enabled"]):
            n_geom_min = max(n_geom_min, int(supersync["tail_fixed_count"]))
        engineering_min = int(count_cfg["engineering_min_count_supersync"])
    elif orbit_type == "standard_transfer":
        n_geom_min = 1
        engineering_min = int(count_cfg["engineering_min_count_standard"])
    else:
        n_geom_min = 1
        engineering_min = int(count_cfg["engineering_min_count_standard"])
    value = max(n_raw, n_geom_min, engineering_min)
    return min(max(value, int(count_cfg["min"])), int(count_cfg["max"]))


def _apsis_pattern(config: dict[str, Any], orbit_type: str, count: int) -> list[str]:
    apsis_cfg = config["apsis"]
    if str(apsis_cfg.get("pattern_mode", "auto")) == "user":
        raw = str(apsis_cfg.get("pattern_user", "")).replace("，", ",")
        parsed = [item.strip().upper() for item in raw.split(",") if item.strip().upper() in {"A", "P"}]
        if len(parsed) >= count:
            return parsed[:count]
    if orbit_type == "supersynchronous_transfer":
        return ["A"] * max(0, count - 1) + ["P"]
    return ["A"] * count


def _distribute_delta_v(
    config: dict[str, Any],
    orbit_type: str,
    count: int,
    total_dv: float,
    tail_apogee: float,
    tail_perigee: float,
) -> list[float | None]:
    distribution = config["distribution"]
    supersync = config["supersynchronous_transfer"]
    if str(distribution.get("mode", "")) == "user_template":
        template = distribution.get("user_dv_template_mps", [])
        if isinstance(template, list) and len(template) == count:
            return [float(value) for value in template]
    if orbit_type == "supersynchronous_transfer" and bool(supersync["tail_fixed_enabled"]) and count >= 2:
        if str(supersync["tail_control_mode"]) == "fixed_delta_v":
            tail_a = supersync.get("dv_tail_apogee_fixed_mps")
            tail_p = supersync.get("dv_tail_perigee_fixed_mps")
            if tail_a is None or tail_p is None:
                raise ValueError("fixed_delta_v tail requires dv_tail_apogee_fixed_mps and dv_tail_perigee_fixed_mps.")
            tail_values: list[float | None] = [float(tail_a), float(tail_p)]
        else:
            tail_values = [None, None]
        front_count = max(0, count - 2)
        front_total = float(distribution["front_dv_total_user_mps"])
        if front_total <= 0.0:
            front_total = max(0.0, total_dv - float(distribution["tail_dv_est_user_mps"]))
        weights = distribution.get("weights", [])
        if not isinstance(weights, list) or len(weights) != front_count:
            weights = [1.0] * front_count
        weight_sum = sum(float(value) for value in weights) or 1.0
        front = [front_total * float(weight) / weight_sum for weight in weights] if front_count else []
        return front + tail_values
    reserve = float(distribution["standard_terminal_reserve_mps"])
    if orbit_type == "standard_transfer":
        reserve = max(reserve, float(config["standard_transfer"]["terminal_reserve_mps"]))
    if reserve > 0.0 and count > 1:
        return [(max(0.0, total_dv - reserve) / (count - 1))] * (count - 1) + [reserve]
    return [total_dv / count] * count


def _alpha_values(config: dict[str, Any], orbit_type: str, apsis_pattern: list[str]) -> list[float]:
    alpha_default = float(config["alpha"]["alpha_default_deg"])
    template = config["alpha"].get("initial_template_deg", [])
    if isinstance(template, list) and template:
        values = [float(value) for value in template[: len(apsis_pattern)]]
        if len(values) < len(apsis_pattern):
            values.extend([alpha_default] * (len(apsis_pattern) - len(values)))
        return values
    values: list[float] = []
    for index, apsis in enumerate(apsis_pattern):
        if orbit_type == "supersynchronous_transfer" and index == len(apsis_pattern) - 1 and apsis == "P":
            values.append(180.0)
        else:
            values.append(alpha_default)
    return values


def _q_sequence(config: dict[str, Any], count: int, orbit_type: str) -> list[int]:
    q_limit = _q_limit(config)
    q_user = config["apsis"].get("q_sequence_user", [])
    if isinstance(q_user, list) and q_user:
        if len(q_user) != count - 1:
            raise ValueError("apsis.q_sequence_user length must be N-1.")
        return [min(q_limit, max(1, int(value))) for value in q_user]
    if orbit_type == "supersynchronous_transfer" and count >= 3:
        return [q_limit] * max(0, count - 3) + [min(2, q_limit), 1]
    return [q_limit] * max(0, count - 1)


def _q_limit(config: dict[str, Any]) -> int:
    return max(1, int(config["apsis"]["q_AA_default"]))


def _select_phase_plan(
    config: dict[str, Any],
    *,
    orbit_type: str,
    apsis_pattern: list[str],
    delta_vs: list[float | None],
    alpha_values: list[float],
) -> dict[str, Any]:
    base_sequence = _q_sequence(config, len(apsis_pattern), orbit_type)
    empty_diagnostics = {
        "q_total_candidates": 1,
        "q_tested_fast": 0,
        "q_tested_slsqp": 0,
        "feasible_solutions": 0,
        "optimizer_method": "disabled",
        "optimizer_converged": False,
        "fallback_used": False,
    }
    if not _can_phase_optimize(config, orbit_type, apsis_pattern):
        return {
            "q_sequence": list(base_sequence),
            "delta_vs": list(delta_vs),
            "alpha_values": list(alpha_values),
            "optimized": False,
            "delta_v_optimized": False,
            "alpha_optimized": False,
            "initial_error_deg": None,
            "burns": [],
            "diagnostics": empty_diagnostics,
        }

    base_score, base_error, _base_burns = _phase_score(
        config, apsis_pattern, delta_vs, alpha_values, base_sequence
    )
    q_candidates = _phase_q_candidates(config, apsis_pattern, base_sequence)
    screened: list[dict[str, Any]] = []
    for candidate in q_candidates:
        score, error, burns = _phase_score(config, apsis_pattern, delta_vs, alpha_values, candidate)
        screened.append(
            {
                "q_sequence": list(candidate),
                "score": score,
                "error_deg": error,
                "burns": burns,
            }
        )
    screened.sort(key=lambda item: item["score"])
    optimize_top_k = min(len(screened), int(config["optimizer"].get("q_fast_optimize_top_k", 10)))
    selected_keys = {tuple(item["q_sequence"]) for item in screened[:optimize_top_k]}
    selected_keys.add(tuple(base_sequence))
    candidates: list[dict[str, Any]] = []
    for candidate in [item["q_sequence"] for item in screened if tuple(item["q_sequence"]) in selected_keys]:
        optimized = _optimize_phase_controls(
            config,
            orbit_type=orbit_type,
            apsis_pattern=apsis_pattern,
            delta_vs=delta_vs,
            alpha_values=alpha_values,
            q_sequence=candidate,
        )
        candidates.append(
            {
                "q_sequence": list(candidate),
                "delta_vs": list(optimized["delta_vs"]),
                "alpha_values": list(optimized["alpha_values"]),
                "error_deg": float(optimized["error_deg"]),
                "score": optimized["score"],
                "burns": optimized["burns"],
                "method": "coordinate",
                "slsqp_success": False,
                "slsqp_message": "",
                "slsqp_nfev": 0,
            }
        )
    if not candidates:
        candidates.append(
            {
                "q_sequence": list(base_sequence),
                "delta_vs": list(delta_vs),
                "alpha_values": list(alpha_values),
                "error_deg": base_error,
                "score": base_score,
                "burns": _base_burns,
                "method": "base",
                "slsqp_success": False,
                "slsqp_message": "",
                "slsqp_nfev": 0,
            }
        )
    candidates.sort(key=lambda item: item["score"])
    diagnostics = _build_phase_diagnostics(config, candidates, optimizer_method="coordinate")
    diagnostics["q_total_candidates"] = len(q_candidates)
    diagnostics["q_screened_candidates"] = len(screened)
    if _should_use_slsqp(config):
        start = perf_counter()
        refined, slsqp_diag = _refine_top_phase_candidates_slsqp(
            config,
            orbit_type=orbit_type,
            apsis_pattern=apsis_pattern,
            candidates=candidates,
            started_at=start,
        )
        candidates = refined
        diagnostics.update(slsqp_diag)
    else:
        diagnostics.update(
            {
                "q_tested_slsqp": 0,
                "optimizer_method": str(config["optimizer"].get("method", "coordinate")),
                "optimizer_converged": False,
                "fallback_used": False,
            }
        )
    candidates.sort(key=lambda item: item["score"])
    best = candidates[0]
    best_sequence = list(best["q_sequence"])
    best_delta_vs = list(best["delta_vs"])
    best_alpha_values = list(best["alpha_values"])
    best_burns = list(best["burns"])
    best_error = float(best["error_deg"])
    final_diagnostics = _build_phase_diagnostics(config, candidates, optimizer_method=str(best["method"]))
    final_diagnostics["q_total_candidates"] = len(q_candidates)
    final_diagnostics["q_screened_candidates"] = len(screened)
    diagnostics.update(final_diagnostics)
    return {
        "q_sequence": best_sequence,
        "delta_vs": best_delta_vs,
        "alpha_values": best_alpha_values,
        "optimized": best_sequence != base_sequence
        or best_delta_vs != list(delta_vs)
        or best_alpha_values != list(alpha_values),
        "delta_v_optimized": best_delta_vs != list(delta_vs),
        "alpha_optimized": best_alpha_values != list(alpha_values),
        "initial_error_deg": base_error,
        "burns": best_burns,
        "diagnostics": diagnostics,
    }


def _can_phase_optimize(config: dict[str, Any], orbit_type: str, apsis_pattern: list[str]) -> bool:
    if not bool(config["optimizer"]["enabled"]):
        return False
    if orbit_type != "supersynchronous_transfer":
        return False
    if len(apsis_pattern) < 4 or apsis_pattern[-1] != "P":
        return False
    if not bool(config["supersynchronous_transfer"]["tail_fixed_enabled"]):
        return False
    return True


def _phase_q_candidates(
    config: dict[str, Any],
    apsis_pattern: list[str],
    base_sequence: list[int],
) -> list[list[int]]:
    if len(base_sequence) != len(apsis_pattern) - 1:
        return [base_sequence]
    q_user = config["apsis"].get("q_sequence_user", [])
    if isinstance(q_user, list) and q_user:
        return [base_sequence]
    q_limit = _q_limit(config)
    candidates: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    raw: list[list[int]] = [base_sequence]
    for values in product(range(1, q_limit + 1), repeat=len(base_sequence)):
        candidate = list(values)
        if apsis_pattern[-2:] == ["A", "P"]:
            candidate[-1] = 1
        raw.append(candidate)
    for candidate in raw:
        normalized = [max(1, min(q_limit, int(value))) for value in candidate]
        if apsis_pattern[-2:] == ["A", "P"]:
            normalized[-1] = 1
        key = tuple(normalized)
        if key not in seen:
            candidates.append(normalized)
            seen.add(key)
    return candidates


def _optimize_phase_controls(
    config: dict[str, Any],
    *,
    orbit_type: str,
    apsis_pattern: list[str],
    delta_vs: list[float | None],
    alpha_values: list[float],
    q_sequence: list[int],
) -> dict[str, Any]:
    front_count = max(0, len(delta_vs) - 2)
    if front_count < 3:
        score, error, _burns = _phase_score(config, apsis_pattern, delta_vs, alpha_values, q_sequence)
        return {
            "delta_vs": list(delta_vs),
            "alpha_values": list(alpha_values),
            "error_deg": error,
            "score": score,
            "burns": _burns,
        }
    front_base = [float(value or 0.0) for value in delta_vs[:front_count]]
    seeds = [
        front_base,
        [front_base[0] * 0.55, front_base[1] * 0.55, front_base[2] * 1.18],
    ]
    best_delta_vs = list(delta_vs)
    best_alpha_values = list(alpha_values)
    best_score, best_error, best_burns = _phase_score(
        config, apsis_pattern, best_delta_vs, best_alpha_values, q_sequence
    )
    for seed in seeds:
        optimized_delta_vs, optimized_alpha_values, error, score, opt_burns = _coordinate_search_phase_controls(
            config,
            orbit_type=orbit_type,
            apsis_pattern=apsis_pattern,
            delta_vs=delta_vs,
            alpha_values=alpha_values,
            q_sequence=q_sequence,
            seed_front=seed,
            search_alpha=False,
        )
        if score < best_score:
            best_delta_vs = optimized_delta_vs
            best_alpha_values = optimized_alpha_values
            best_error = error
            best_score = score
            best_burns = opt_burns
    if bool(config["alpha"]["optimize_alpha"]):
        target_post_a_values = [burn.post_a_km for burn in best_burns] if best_burns else None
        alpha_seed = (
            _inclination_weighted_alpha_seed(config, apsis_pattern, best_burns, best_alpha_values)
            if target_post_a_values is not None
            else best_alpha_values
        )
        refined_delta_vs, refined_alpha_values, refined_error, refined_score, refined_burns = (
            _coordinate_search_phase_controls(
                config,
                orbit_type=orbit_type,
                apsis_pattern=apsis_pattern,
                delta_vs=[None] * len(delta_vs),
                alpha_values=alpha_seed,
                q_sequence=q_sequence,
                seed_front=[float(value or 0.0) for value in best_delta_vs[:front_count]],
                search_alpha=True,
                target_post_a_values=target_post_a_values,
            )
        )
        if refined_score < best_score:
            best_delta_vs = refined_delta_vs
            best_alpha_values = refined_alpha_values
            best_error = refined_error
            best_score = refined_score
            best_burns = refined_burns
    return {
        "delta_vs": best_delta_vs,
        "alpha_values": best_alpha_values,
        "error_deg": best_error,
        "score": best_score,
        "burns": best_burns,
    }


def _should_use_slsqp(config: dict[str, Any]) -> bool:
    if minimize is None:
        return False
    optimizer = config["optimizer"]
    method = str(optimizer.get("method", "")).upper()
    return (
        bool(optimizer.get("enabled", True))
        and bool(config["alpha"].get("optimize_alpha", True))
        and method == "SLSQP"
        and int(optimizer.get("slsqp_top_k", 0)) > 0
    )


def _refine_top_phase_candidates_slsqp(
    config: dict[str, Any],
    *,
    orbit_type: str,
    apsis_pattern: list[str],
    candidates: list[dict[str, Any]],
    started_at: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    top_k = min(len(candidates), int(config["optimizer"]["slsqp_top_k"]))
    multistart_top_k = min(top_k, int(config["optimizer"]["slsqp_multistart_top_k"]))
    refined = [dict(candidate) for candidate in candidates]
    tested = 0
    converged = 0
    nfev = 0
    fallback_used = False
    time_budget = max(0.0, float(config["optimizer"].get("time_budget_sec", 30.0)))
    for rank, candidate in enumerate(candidates[:top_k]):
        if time_budget > 0.0 and perf_counter() - started_at >= time_budget:
            fallback_used = True
            break
        result = _optimize_phase_continuous_slsqp(
            config,
            orbit_type=orbit_type,
            apsis_pattern=apsis_pattern,
            candidate=candidate,
            seed_count=3 if rank < multistart_top_k else 1,
            started_at=started_at,
        )
        tested += 1
        nfev += int(result.get("slsqp_nfev", 0)) if result else 0
        if not result:
            fallback_used = True
            continue
        converged += 1 if bool(result.get("slsqp_success", False)) else 0
        if result["score"] < refined[rank]["score"]:
            refined[rank] = result
        else:
            fallback_used = True
    refined.sort(key=lambda item: item["score"])
    return refined, {
        "q_tested_slsqp": tested,
        "optimizer_method": "SLSQP" if tested else "coordinate",
        "optimizer_converged": converged > 0,
        "slsqp_converged_candidates": converged,
        "slsqp_nfev": nfev,
        "fallback_used": fallback_used or (refined and refined[0].get("method") != "SLSQP"),
        "elapsed_sec": perf_counter() - started_at,
    }


def _optimize_phase_continuous_slsqp(
    config: dict[str, Any],
    *,
    orbit_type: str,
    apsis_pattern: list[str],
    candidate: dict[str, Any],
    seed_count: int,
    started_at: float,
) -> dict[str, Any] | None:
    if minimize is None or orbit_type != "supersynchronous_transfer" or apsis_pattern[-1] != "P":
        return None
    x0 = _continuous_x_from_burns(config, apsis_pattern, candidate.get("burns", []))
    if x0 is None:
        return None
    bounds = _continuous_bounds(config, orbit_type, apsis_pattern, x0)
    seeds = _continuous_seeds(config, apsis_pattern, x0)[: max(1, seed_count)]
    best: dict[str, Any] | None = None
    total_nfev = 0
    time_budget = max(0.0, float(config["optimizer"].get("time_budget_sec", 30.0)))
    for seed in seeds:
        if time_budget > 0.0 and perf_counter() - started_at >= time_budget:
            break
        cache: dict[tuple[float, ...], tuple[tuple[float, ...], float, dict[str, float | bool], list[DesignManeuverBurn]]] = {}

        def evaluate(x_values: Any) -> tuple[tuple[float, ...], float, dict[str, float | bool], list[DesignManeuverBurn]]:
            key = tuple(round(float(value), 7) for value in x_values)
            cached = cache.get(key)
            if cached is not None:
                return cached
            target_post_a_values, alpha_trial = _continuous_unpack(config, apsis_pattern, [float(v) for v in x_values])
            warnings: list[str] = []
            burns = _build_burns(
                config,
                apsis_pattern=apsis_pattern,
                delta_vs=[None] * len(apsis_pattern),
                alpha_values=alpha_trial,
                warnings=warnings,
                q_sequence_override=list(candidate["q_sequence"]),
                target_post_a_values=target_post_a_values,
            )
            score, signed_error, details = _phase_score_from_burns(config, burns, warnings)
            value = (score, signed_error, details, burns)
            cache[key] = value
            return value

        def objective(x_values: Any) -> float:
            _score, _error, details, _burns = evaluate(x_values)
            return _scalar_phase_cost(config, details)

        def hard_constraints(x_values: Any) -> list[float]:
            _score, _error, details, _burns = evaluate(x_values)
            tolerance = config["terminal_tolerance"]
            duration_limit = float(config["burn_limit"]["max_total_burn_time_min"])
            values = [
                float(tolerance["lon_deg"]) - abs(float(details["terminal_lon_error_deg"])),
                float(tolerance["i_deg"]) - abs(float(details["terminal_i_error_deg"])),
                float(tolerance["a_km"]) - abs(float(details["terminal_a_error_km"])),
                float(tolerance["e"]) - abs(float(details["terminal_e_error"])),
                duration_limit - float(details["max_burn_duration_min"]),
            ]
            values.extend(_post_a_chain_constraints(config, apsis_pattern, [float(v) for v in x_values]))
            return values

        result = minimize(
            objective,
            np.asarray(seed, dtype=float),
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": hard_constraints}],
            options={
                "maxiter": int(config["optimizer"]["slsqp_maxiter"]),
                "ftol": 1.0e-7,
                "disp": False,
            },
        )
        total_nfev += int(getattr(result, "nfev", 0) or 0)
        score, signed_error, _details, burns = evaluate(result.x)
        if not burns:
            continue
        refined = {
            "q_sequence": list(candidate["q_sequence"]),
            "delta_vs": [burn.delta_v_mps for burn in burns],
            "alpha_values": [burn.alpha_deg for burn in burns],
            "error_deg": signed_error,
            "score": score,
            "burns": burns,
            "method": "SLSQP",
            "slsqp_success": bool(getattr(result, "success", False)),
            "slsqp_message": str(getattr(result, "message", "")),
            "slsqp_nfev": total_nfev,
        }
        if best is None or refined["score"] < best["score"]:
            best = refined
    if best is not None:
        best["slsqp_nfev"] = total_nfev
    return best


def _continuous_x_from_burns(
    config: dict[str, Any],
    apsis_pattern: list[str],
    burns: list[DesignManeuverBurn],
) -> list[float] | None:
    front_count = max(0, len(apsis_pattern) - 2)
    alpha_count = max(0, len(apsis_pattern) - 1)
    if len(burns) < len(apsis_pattern) or front_count <= 0 or alpha_count <= 0:
        return None
    post_a = [float(burns[index].post_a_km) for index in range(front_count)]
    alpha = [float(burns[index].alpha_deg) for index in range(alpha_count)]
    return post_a + alpha


def _continuous_unpack(
    config: dict[str, Any],
    apsis_pattern: list[str],
    x_values: list[float],
) -> tuple[list[float | None], list[float]]:
    front_count = max(0, len(apsis_pattern) - 2)
    post_a_front = [float(value) for value in x_values[:front_count]]
    supersync = config["supersynchronous_transfer"]
    target_post_a_values: list[float | None] = post_a_front + [
        float(supersync["a_tail_apogee_plus_fixed_km"]),
        float(supersync["a_tail_perigee_plus_fixed_km"]),
    ]
    alpha_values = [float(value) for value in x_values[front_count:]] + [0.0]
    return target_post_a_values[: len(apsis_pattern)], alpha_values[: len(apsis_pattern)]


def _continuous_bounds(
    config: dict[str, Any],
    orbit_type: str,
    apsis_pattern: list[str],
    x0: list[float],
) -> list[tuple[float, float]]:
    front_count = max(0, len(apsis_pattern) - 2)
    initial_a = float(config["initial"]["a_km"])
    tail_a = float(config["supersynchronous_transfer"]["a_tail_apogee_plus_fixed_km"])
    manual_first_control = _first_post_a_control_km(config)
    bounds: list[tuple[float, float]] = []
    for index in range(front_count):
        current = float(x0[index])
        if index == 0 and manual_first_control is not None:
            bounds.append((current, current))
            continue
        low = max(initial_a + 1.0, current - 15000.0)
        high = min(tail_a - 1.0, current + 15000.0)
        low = min(low, current)
        high = max(high, current)
        bounds.append((low, high))
    alpha_bounds = _alpha_search_bounds(config, orbit_type, apsis_pattern)
    for index in range(max(0, len(apsis_pattern) - 1)):
        bounds.append(alpha_bounds[index])
    return bounds


def _continuous_seeds(config: dict[str, Any], apsis_pattern: list[str], x0: list[float]) -> list[list[float]]:
    front_count = max(0, len(apsis_pattern) - 2)
    alpha_count = max(0, len(apsis_pattern) - 1)
    seeds = [list(x0)]
    if front_count <= 0:
        return seeds
    initial_a = float(config["initial"]["a_km"])
    tail_a = float(config["supersynchronous_transfer"]["a_tail_apogee_plus_fixed_km"])
    linear = [initial_a + (tail_a - initial_a) * (index + 1) / (front_count + 1) for index in range(front_count)]
    alpha_base = list(x0[front_count : front_count + alpha_count])
    seeds.append(linear + alpha_base)
    small_alpha = [min(20.0, max(-20.0, value * 0.5)) for value in alpha_base]
    seeds.append(linear + small_alpha)
    return seeds


def _post_a_chain_constraints(config: dict[str, Any], apsis_pattern: list[str], x_values: list[float]) -> list[float]:
    front_count = max(0, len(apsis_pattern) - 2)
    if front_count <= 0:
        return []
    values: list[float] = []
    initial_a = float(config["initial"]["a_km"])
    tail_a = float(config["supersynchronous_transfer"]["a_tail_apogee_plus_fixed_km"])
    post_a = [float(value) for value in x_values[:front_count]]
    values.append(post_a[0] - initial_a - 1.0)
    for previous, current in zip(post_a, post_a[1:]):
        values.append(current - previous - 1.0)
    values.append(tail_a - post_a[-1] - 1.0)
    return values


def _scalar_phase_cost(config: dict[str, Any], details: dict[str, float | bool]) -> float:
    optimizer = config["optimizer"]
    invalid_penalty = 1.0e12 if bool(details.get("invalid", False)) else 0.0
    def finite(value: object, fallback: float = 1.0e6) -> float:
        number = float(value)
        return number if math.isfinite(number) else fallback

    return (
        invalid_penalty
        + finite(details["total_propellant_kg"])
        + float(optimizer["longitude_weight"]) * finite(details["terminal_lon_excess"]) ** 2
        + float(optimizer["inclination_weight"]) * finite(details["terminal_i_excess"]) ** 2
        + float(optimizer["semi_major_axis_weight"]) * finite(details["terminal_a_excess"]) ** 2
        + float(optimizer["eccentricity_weight"]) * finite(details["terminal_e_excess"]) ** 2
        + float(optimizer["inclination_weight"]) * finite(details.get("terminal_raan_excess", 0.0)) ** 2
        + float(optimizer["duration_weight"]) * finite(details["max_burn_duration_excess_min"]) ** 2
    )


def _coordinate_search_phase_controls(
    config: dict[str, Any],
    *,
    orbit_type: str,
    apsis_pattern: list[str],
    delta_vs: list[float | None],
    alpha_values: list[float],
    q_sequence: list[int],
    seed_front: list[float],
    search_alpha: bool,
    target_post_a_values: list[float | None] | None = None,
) -> tuple[list[float | None], list[float], float, tuple[float, ...], list[DesignManeuverBurn]]:
    front_count = len(seed_front)
    current = [float(value) for value in seed_front]
    current_alpha = list(alpha_values)
    candidate_delta_vs: list[float | None] = (
        [None] * len(delta_vs) if target_post_a_values is not None else current + list(delta_vs[front_count:])
    )
    best_score, best_error, best_burns = _phase_score(
        config,
        apsis_pattern,
        candidate_delta_vs,
        current_alpha,
        q_sequence,
        target_post_a_values=target_post_a_values,
    )
    min_dv = float(config["distribution"]["dv_min_per_burn_mps"])
    max_dv = max(700.0, max(current, default=0.0) + 100.0)
    if target_post_a_values is not None:
        search_indices = range(0)
    else:
        search_indices = range(1, front_count) if _first_post_a_control_km(config) is not None else range(front_count)
    alpha_bounds = _alpha_search_bounds(config, orbit_type, apsis_pattern)
    eval_count = 1
    eval_cap = 80 if search_alpha else 25
    eval_limit = min(eval_cap, max(1, int(config["optimizer"]["maxfev"])))
    for step in (80.0, 40.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5):
        improved = True
        while improved and eval_count < eval_limit:
            improved = False
            for index in search_indices:
                for sign in (1.0, -1.0):
                    trial = list(current)
                    trial[index] += sign * step
                    if trial[index] < min_dv or trial[index] > max_dv:
                        continue
                    trial_delta_vs: list[float | None] = trial + list(delta_vs[front_count:])
                    score, trial_error, _trial_burns = _phase_score(
                        config, apsis_pattern, trial_delta_vs, current_alpha, q_sequence
                    )
                    eval_count += 1
                    if score < best_score:
                        current = trial
                        best_score = score
                        best_error = trial_error
                        best_burns = _trial_burns
                        candidate_delta_vs = trial_delta_vs
                        improved = True
                        break
                if improved:
                    break
            if improved or not search_alpha:
                continue
            alpha_step = max(0.1, min(10.0, step))
            for index, bounds in enumerate(alpha_bounds):
                for sign in (1.0, -1.0):
                    trial_alpha = list(current_alpha)
                    trial_alpha[index] = max(bounds[0], min(bounds[1], trial_alpha[index] + sign * alpha_step))
                    if trial_alpha[index] == current_alpha[index]:
                        continue
                    score, trial_error, _trial_burns = _phase_score(
                        config,
                        apsis_pattern,
                        candidate_delta_vs,
                        trial_alpha,
                        q_sequence,
                        target_post_a_values=target_post_a_values,
                    )
                    eval_count += 1
                    if score < best_score:
                        current_alpha = trial_alpha
                        best_score = score
                        best_error = trial_error
                        best_burns = _trial_burns
                        improved = True
                        break
                if improved or eval_count >= eval_limit:
                    break
    return candidate_delta_vs, current_alpha, best_error, best_score, best_burns


def _inclination_weighted_alpha_seed(
    config: dict[str, Any],
    apsis_pattern: list[str],
    burns: list[DesignManeuverBurn],
    fallback_alpha_values: list[float],
) -> list[float]:
    values = list(fallback_alpha_values)
    if not burns or len(values) < len(apsis_pattern):
        return values
    initial_i = float(config["initial"]["i_deg"])
    target_i = float(config["target"]["i_deg"])
    direction = 1.0 if initial_i >= target_i else -1.0
    active = [
        index
        for index, apsis in enumerate(apsis_pattern)
        if apsis == "A" and index < len(burns) and not (index == len(apsis_pattern) - 1)
    ]
    if not active:
        return values
    weights = [abs(burns[index].semi_major_axis_control_km) for index in active]
    total = sum(weights)
    if total <= 1.0e-9:
        weights = [1.0] * len(active)
        total = float(len(active))
    for index, weight in zip(active, weights):
        fraction = weight / total
        magnitude = min(40.0, max(2.0, 40.0 * fraction))
        values[index] = direction * magnitude
    return values


def _alpha_search_bounds(
    config: dict[str, Any],
    orbit_type: str,
    apsis_pattern: list[str],
) -> list[tuple[float, float]]:
    alpha_cfg = config["alpha"]
    initial_i = float(config["initial"]["i_deg"])
    target_i = float(config["target"]["i_deg"])
    bounds: list[tuple[float, float]] = []
    for index, apsis in enumerate(apsis_pattern):
        if orbit_type == "standard_transfer":
            raw_bounds = alpha_cfg["standard_bounds_deg"]
        elif index == len(apsis_pattern) - 1 and apsis == "P":
            raw_bounds = alpha_cfg["tail_perigee_bounds_deg"]
        elif index >= max(0, len(apsis_pattern) - 2):
            raw_bounds = alpha_cfg["tail_apogee_bounds_deg"]
        else:
            raw_bounds = alpha_cfg["front_bounds_deg"]
        low, high = float(raw_bounds[0]), float(raw_bounds[1])
        low, high = min(low, high), max(low, high)
        if apsis == "A":
            if initial_i > target_i:
                low = max(0.0, low)
            elif initial_i < target_i:
                high = min(0.0, high)
            if low > high:
                low = high = 0.0
        bounds.append((low, high))
    return bounds


def _build_phase_diagnostics(
    config: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    optimizer_method: str,
) -> dict[str, Any]:
    feasible = 0
    top_candidates: list[dict[str, Any]] = []
    for item in candidates:
        burns = item.get("burns", [])
        score, _error, details = _phase_score_from_burns(config, burns, [])
        is_feasible = (
            float(item.get("score", score)[0]) <= 0.0
            and not bool(details["invalid"])
            and float(details["terminal_lon_excess"]) <= 0.0
            and float(details["terminal_i_excess"]) <= 0.0
            and float(details["terminal_a_excess"]) <= 0.0
            and float(details["terminal_e_excess"]) <= 0.0
            and float(details["max_burn_duration_excess_min"]) <= 0.0
        )
        feasible += 1 if is_feasible else 0
        if len(top_candidates) < 5:
            top_candidates.append(
                {
                    "q_sequence": list(item.get("q_sequence", [])),
                    "method": str(item.get("method", "")),
                    "score": list(score),
                    "propellant_kg": float(details["total_propellant_kg"]),
                    "lon_error_deg": float(details["terminal_lon_error_deg"]),
                    "i_error_deg": float(details["terminal_i_error_deg"]),
                    "a_error_km": float(details["terminal_a_error_km"]),
                    "e_error": float(details["terminal_e_error"]),
                    "max_burn_duration_min": float(details["max_burn_duration_min"]),
                }
            )
    best = candidates[0] if candidates else {}
    best_burns = best.get("burns", [])
    _score, _error, best_details = _phase_score_from_burns(config, best_burns, [])
    tolerance = config["terminal_tolerance"]
    duration_limit = float(config["burn_limit"]["max_total_burn_time_min"])
    return {
        "q_total_candidates": len(candidates),
        "q_tested_fast": len(candidates),
        "feasible_solutions": feasible,
        "best_q_sequence": list(best.get("q_sequence", [])),
        "optimizer_method": optimizer_method,
        "optimizer_converged": str(best.get("method", "")) == "SLSQP" and bool(best.get("slsqp_success", False)),
        "active_constraints": _active_phase_constraints(config, best_details),
        "alpha_at_bounds": _detect_alpha_at_bounds(config, best_burns),
        "terminal_error_margins": {
            "lon_deg": float(tolerance["lon_deg"]) - abs(float(best_details["terminal_lon_error_deg"])),
            "i_deg": float(tolerance["i_deg"]) - abs(float(best_details["terminal_i_error_deg"])),
            "a_km": float(tolerance["a_km"]) - abs(float(best_details["terminal_a_error_km"])),
            "e": float(tolerance["e"]) - abs(float(best_details["terminal_e_error"])),
        },
        "max_burn_duration_margin_min": duration_limit - float(best_details["max_burn_duration_min"]),
        "top_candidates": top_candidates,
    }


def _active_phase_constraints(config: dict[str, Any], details: dict[str, float | bool]) -> list[str]:
    tolerance = config["terminal_tolerance"]
    duration_limit = float(config["burn_limit"]["max_total_burn_time_min"])
    active: list[str] = []
    if abs(float(details["terminal_lon_error_deg"])) >= 0.8 * float(tolerance["lon_deg"]):
        active.append("terminal_lon")
    if abs(float(details["terminal_i_error_deg"])) >= 0.8 * float(tolerance["i_deg"]):
        active.append("terminal_i")
    if abs(float(details["terminal_a_error_km"])) >= 0.8 * float(tolerance["a_km"]):
        active.append("terminal_a")
    if abs(float(details["terminal_e_error"])) >= 0.8 * float(tolerance["e"]):
        active.append("terminal_e")
    if duration_limit - float(details["max_burn_duration_min"]) <= 1.0:
        active.append("burn_duration")
    return active


def _detect_alpha_at_bounds(config: dict[str, Any], burns: list[DesignManeuverBurn]) -> list[dict[str, float | int]]:
    if not burns:
        return []
    orbit_type = _classify_orbit(
        config,
        float(config["initial"]["a_km"]) * (1.0 + float(config["initial"]["e"])),
        float(config["target"]["a_km"]),
    )
    bounds = _alpha_search_bounds(config, orbit_type, [burn.apsis for burn in burns])
    hits: list[dict[str, float | int]] = []
    for index, burn in enumerate(burns):
        low, high = bounds[index]
        if abs(burn.alpha_deg - low) <= 1.0e-6 or abs(burn.alpha_deg - high) <= 1.0e-6:
            hits.append({"index": index + 1, "alpha_deg": burn.alpha_deg, "low": low, "high": high})
    return hits


def _phase_score(
    config: dict[str, Any],
    apsis_pattern: list[str],
    delta_vs: list[float | None],
    alpha_values: list[float],
    q_sequence: list[int],
    target_post_a_values: list[float | None] | None = None,
) -> tuple[tuple[float, ...], float, list[DesignManeuverBurn]]:
    warnings: list[str] = []
    burns = _build_burns(
        config,
        apsis_pattern=apsis_pattern,
        delta_vs=delta_vs,
        alpha_values=alpha_values,
        warnings=warnings,
        q_sequence_override=q_sequence,
        target_post_a_values=target_post_a_values,
    )
    score, signed_error, _details = _phase_score_from_burns(config, burns, warnings)
    return score, signed_error, burns


def _phase_score_from_burns(
    config: dict[str, Any],
    burns: list[DesignManeuverBurn],
    warnings: list[str],
) -> tuple[tuple[float, ...], float, dict[str, float | bool]]:
    if not burns:
        details: dict[str, float | bool] = {
            "invalid": True,
            "terminal_lon_error_deg": float("inf"),
            "terminal_i_error_deg": float("inf"),
            "terminal_a_error_km": float("inf"),
            "terminal_e_error": float("inf"),
            "terminal_lon_excess": float("inf"),
            "terminal_i_excess": float("inf"),
            "terminal_a_excess": float("inf"),
            "terminal_e_excess": float("inf"),
            "terminal_raan_excess": float("inf"),
            "total_propellant_kg": float("inf"),
            "max_burn_duration_min": float("inf"),
            "max_burn_duration_excess_min": float("inf"),
            "uniform_spread_mps": float("inf"),
            "duration_penalty": float("inf"),
            "warning_penalty": float("inf"),
        }
        return (1.0, float("inf"), float("inf"), float("inf"), float("inf"), float("inf"), float("inf"), float("inf"), float("inf"), float("inf"), float("inf")), float("inf"), details
    signed_lon_error = _wrap180(burns[-1].longitude_deg_e - float(config["target"]["lon_degE"]))
    lon_error = abs(signed_lon_error)
    target = config["target"]
    tolerance = config["terminal_tolerance"]
    terminal_i_signed = burns[-1].post_i_deg - float(target["i_deg"])
    terminal_a_signed = burns[-1].post_a_km - float(target["a_km"])
    terminal_e_signed = burns[-1].post_e - float(target["e"])
    terminal_i_error = abs(terminal_i_signed)
    terminal_a_error = abs(terminal_a_signed)
    terminal_e_error = abs(terminal_e_signed)
    terminal_lon_excess = max(0.0, lon_error - float(tolerance["lon_deg"]))
    terminal_i_excess = max(0.0, terminal_i_error - float(tolerance["i_deg"]))
    terminal_a_excess = max(0.0, terminal_a_error - float(tolerance["a_km"]))
    terminal_e_excess = max(0.0, terminal_e_error - float(tolerance["e"]))
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    terminal_raan_excess = _window_distance(burns[-1].post_raan_deg, raan_window) if raan_enabled else 0.0
    max_duration = max(burn.total_burn_time_min for burn in burns)
    duration_limit = float(config["burn_limit"]["max_total_burn_time_min"])
    duration_excess = max(0.0, max_duration - duration_limit)
    duration_penalty = duration_excess * 1000.0
    warning_penalty = 1000.0 if warnings else 0.0
    invalid = bool(warnings) or duration_excess > 0.0 or not all(
        math.isfinite(value)
        for burn in burns
        for value in (
            burn.delta_v_mps,
            burn.alpha_deg,
            burn.post_a_km,
            burn.post_e,
            burn.post_i_deg,
            burn.total_burn_time_min,
            burn.propellant_kg,
        )
    )
    propellant = sum(burn.propellant_kg for burn in burns)
    spread = _uniform_spread([burn.delta_v_mps for burn in burns if burn.burn_type != "tail_fixed"])
    details = {
        "invalid": invalid,
        "terminal_lon_error_deg": signed_lon_error,
        "terminal_i_error_deg": terminal_i_signed,
        "terminal_a_error_km": terminal_a_signed,
        "terminal_e_error": terminal_e_signed,
        "terminal_lon_excess": terminal_lon_excess,
        "terminal_i_excess": terminal_i_excess,
        "terminal_a_excess": terminal_a_excess,
        "terminal_e_excess": terminal_e_excess,
        "terminal_raan_excess": terminal_raan_excess,
        "total_propellant_kg": propellant,
        "max_burn_duration_min": max_duration,
        "max_burn_duration_excess_min": duration_excess,
        "uniform_spread_mps": spread,
        "duration_penalty": duration_penalty,
        "warning_penalty": warning_penalty,
    }
    score = (
        1.0 if invalid else 0.0,
        terminal_lon_excess,
        terminal_i_excess,
        terminal_a_excess,
        terminal_e_excess,
        terminal_raan_excess,
        duration_excess,
        propellant,
        lon_error,
        max_duration,
        spread,
    )
    return score, signed_lon_error, details


def _build_burns(
    config: dict[str, Any],
    *,
    apsis_pattern: list[str],
    delta_vs: list[float | None],
    alpha_values: list[float],
    warnings: list[str],
    q_sequence_override: list[int] | None = None,
    target_post_a_values: list[float | None] | None = None,
) -> list[DesignManeuverBurn]:
    initial = config["initial"]
    apsis_cfg = config["apsis"]
    supersync = config["supersynchronous_transfer"]
    t0 = parse_utc(str(initial["t0_epoch"]))
    mass = float(initial["m0_kg"])
    manual_first_control_km = _first_post_a_control_km(config)
    burns: list[DesignManeuverBurn] = []
    r, v = _initial_state_km(config)
    elapsed_s, r, v, longitude = _find_initial_burn_event(config, r, v, apsis_pattern[0])
    q_sequence = q_sequence_override or _q_sequence(
        config,
        len(apsis_pattern),
        _classify_orbit(
            config,
            float(initial["a_km"]) * (1.0 + float(initial["e"])),
            float(config["target"]["a_km"]),
        ),
    )
    flight_revolution = 2
    pre_a: float | None = None

    for index, apsis in enumerate(apsis_pattern):
        burn_index = index + 1
        planning_window = _burn_longitude_window(config, burn_index, kind="planning")
        raw_window = _burn_longitude_window(config, burn_index, kind="raw")
        longitude_ok = _in_window(longitude, planning_window)
        if not longitude_ok and _in_window(longitude, raw_window):
            warnings.append(f"第 {index + 1} 次点火经度只满足原始窗口，未满足规划收缩窗口。")
        elif not longitude_ok:
            warnings.append(f"第 {index + 1} 次点火经度未满足规划窗口。")

        if pre_a is None:
            pre_a, *_ = _rv_to_coe(r, v)
        target_post_a = None
        burn_type = "normal"
        fixed_tail = (
            bool(supersync["tail_fixed_enabled"])
            and len(apsis_pattern) >= 2
            and index >= len(apsis_pattern) - 2
            and apsis_pattern[-1] == "P"
        )
        if target_post_a_values is not None and index < len(target_post_a_values):
            target_post_a = target_post_a_values[index]
            if index < max(0, len(apsis_pattern) - 2):
                burn_type = "front"
            elif fixed_tail:
                burn_type = "tail_fixed"
        elif fixed_tail:
            burn_type = "tail_fixed"
            target_post_a = (
                float(supersync["a_tail_apogee_plus_fixed_km"])
                if index == len(apsis_pattern) - 2
                else float(supersync["a_tail_perigee_plus_fixed_km"])
            )
        elif index == 0 and manual_first_control_km is not None:
            target_post_a = pre_a + manual_first_control_km
        elif index < max(0, len(apsis_pattern) - 2):
            burn_type = "front"

        alpha_deg = float(alpha_values[index])
        if index == len(apsis_pattern) - 1 and apsis == "P":
            alpha_deg = _alpha_from_local_horizontal_vector(r, -v)
        solve_target_a = target_post_a is not None
        if solve_target_a:
            solved_dv = _solve_dv_for_target_a(r, v, alpha_deg, target_post_a)
            if solved_dv is None:
                warnings.append(f"第 {index + 1} 次固定尾段半长轴反解 Δv 失败，已置为 0。")
                dv_mps = 0.0
            else:
                dv_mps = solved_dv
        else:
            raw_dv = delta_vs[index]
            dv_mps = 0.0 if raw_dv is None else max(0.0, float(raw_dv))
        burn_time = _burn_time_for_delta_v(config, mass, dv_mps)
        mass_after = max(1.0, mass - burn_time["propellant_kg"])
        v = v + (dv_mps / 1000.0) * _local_horizontal_direction(r, alpha_deg)
        current_a, current_e, current_i_rad, current_raan_rad, *_ = _rv_to_coe(r, v)
        current_i = math.degrees(current_i_rad)
        current_raan = math.degrees(current_raan_rad) % 360.0
        if index == len(apsis_pattern) - 1 and apsis != "P":
            inclination_trim = _terminal_inclination_trim_delta_v_mps(config, v, current_i)
            if inclination_trim > 0.0:
                dv_mps += inclination_trim
                burn_time = _burn_time_for_delta_v(config, mass, dv_mps)
                mass_after = max(1.0, mass - burn_time["propellant_kg"])
                current_i = float(config["target"]["i_deg"])
        timestamp = t0 + timedelta(seconds=elapsed_s)
        beijing_time = (timestamp + BEIJING_OFFSET).strftime("%Y-%m-%d %H:%M:%S.%f")
        duration_ok = burn_time["total_burn_time_min"] <= float(config["burn_limit"]["max_total_burn_time_min"]) + 1.0e-9
        burns.append(
            DesignManeuverBurn(
                index=index + 1,
                burn_type=burn_type,
                apsis=apsis,
                elapsed_min=elapsed_s / 60.0,
                beijing_time=beijing_time,
                longitude_deg_e=longitude,
                delta_v_mps=dv_mps,
                alpha_deg=alpha_deg,
                target_post_a_km=target_post_a,
                total_burn_time_min=burn_time["total_burn_time_min"],
                propellant_kg=burn_time["propellant_kg"],
                post_a_km=current_a,
                post_e=current_e,
                post_i_deg=current_i,
                duration_ok=duration_ok,
                longitude_ok=longitude_ok,
                flight_revolution=flight_revolution,
                position_label="远地点" if apsis == "A" else "近地点",
                orbit_period_min=_orbit_period_min(config, current_a),
                post_mass_kg=mass_after,
                semi_major_axis_control_km=current_a - pre_a,
                post_raan_deg=current_raan,
            )
        )
        mass = mass_after
        pre_a = current_a
        if index < len(apsis_pattern) - 1:
            next_apsis_name = apsis_pattern[index + 1]
            q = q_sequence[index] if index < len(q_sequence) else int(apsis_cfg["q_AA_default"])
            target_longitude = None
            if apsis == "A" and next_apsis_name == "P":
                q = 1
            if index == len(apsis_pattern) - 2:
                target_longitude = float(config["target"]["lon_degE"])
            next_flight_revolution = flight_revolution + q
            elapsed_s, r, v, longitude = _find_next_burn_event(
                config,
                r,
                v,
                elapsed_s,
                next_apsis_name,
                q,
                target_longitude_deg_e=target_longitude,
                burn_index=index + 2,
            )
            flight_revolution = next_flight_revolution
    return burns
