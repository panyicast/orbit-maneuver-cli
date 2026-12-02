"""Standard transfer 4-burn (4A: A,A,A,A) continuous-thrust chain optimizer.

Algorithm rules:
- MV1-MV2 follow the pulse planner q sequence, event timing, yaw seeds, and target post-a.
- MV3 acts as the phasing lever: adjusting MV3 target post-a shifts MV4 apogee arrival
  longitude smoothly without sacrificing MV4 circularization eccentricity.
- MV4 burns near apogee, adjusting start-time offset within ±3 min to minimize post-burn
  eccentricity while tuning yaw to close target inclination and cutting off at target
  semi-major axis.
"""

from __future__ import annotations

import copy
from dataclasses import replace
import math
from typing import Any, Callable

import numpy as np

from smart.services.maneuver_strategy.config import (
    MISSION_MODE_STANDARD_4BURN,
    _per_burn_apsis_offset_min,
    apply_user_q_sequence_override,
    normalize_design_maneuver_strategy_payload,
    parse_q_sequence,
)
from smart.services.maneuver_strategy.constraints import (
    evaluate_continuous_hard_constraints,
)
from smart.services.maneuver_strategy.ct_common import (
    _evaluate_apogee_candidate,
    _final_candidate,
    _parameter_from_candidate,
    _plan_result_from_q_entry,
    _summarize_q_evaluation,
    run_global_q_competition,
)
from smart.services.maneuver_strategy.low_thrust import (
    _build_continuous_orbit_history_and_burn_states,
    _integrate_low_thrust_to_target_metric,
)
from smart.services.maneuver_strategy.models import (
    ContinuousThrustManeuverParameter,
    ContinuousThrustOptimizationResult,
    DesignManeuverResult,
)
from smart.services.maneuver_strategy.propagator import (
    _initial_state_km,
    _next_apsis,
    _propagate_state_to_elapsed,
    _require_j2_enabled,
    _wrap180,
)

MV4_NEAR_APOGEE_START_WINDOW_MIN = 3.0


def _standard_q_sequence(result: DesignManeuverResult) -> tuple[int, int, int]:
    raw = str(result.summary.get("q_sequence", "") or "")
    parts = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if len(parts) >= 3:
        return (max(1, parts[0]), max(1, parts[1]), max(1, parts[2]))
    return (3, 3, 3)


def _solve_mv4_apogee_burn(
    config: dict[str, Any],
    r_pre4: np.ndarray,
    v_pre4: np.ndarray,
    elapsed_pre4_s: float,
    mass_pre4_kg: float,
    burn4: Any,
    event4_s: float,
    *,
    integration_step_s: float,
    refine_start_offset: bool = True,
) -> dict[str, Any] | None:
    """Optimize MV4 yaw (for target inclination) and near-apogee start offset (for min e), cutting off at target a."""
    target_a_km = float(config["target"]["a_km"])
    target_i_deg = float(config["target"]["i_deg"])
    seed_yaw = float(burn4.alpha_deg)
    seed_offset_min = float(getattr(burn4, "apsis_offset_min", 0.0))
    center_start_s = max(
        float(elapsed_pre4_s),
        float(event4_s) + seed_offset_min * 60.0 - 0.5 * float(burn4.total_burn_time_min) * 60.0,
    )
    equatorial_mode = target_i_deg <= 0.1
    win = 20.0 if equatorial_mode else MV4_NEAR_APOGEE_START_WINDOW_MIN

    anchor_s = max(float(elapsed_pre4_s), center_start_s)
    r_anchor, v_anchor = _propagate_state_to_elapsed(config, r_pre4, v_pre4, elapsed_pre4_s, anchor_s)
    state_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {round(anchor_s, 4): (r_anchor, v_anchor)}

    def _state_at(t_s: float) -> tuple[np.ndarray, np.ndarray]:
        t_clamped = max(float(elapsed_pre4_s), float(t_s))
        key = round(t_clamped, 4)
        cached = state_cache.get(key)
        if cached is None:
            cached = _propagate_state_to_elapsed(config, r_anchor, v_anchor, anchor_s, t_clamped)
            state_cache[key] = cached
        return cached

    def _eval_mv4(offset_min: float, yaw_deg: float) -> dict[str, Any] | None:
        clamped_off = max(-win, min(win, float(offset_min)))
        start_s = max(float(elapsed_pre4_s), center_start_s + clamped_off * 60.0)
        r_start, v_start = _state_at(start_s)
        burn_res = _integrate_low_thrust_to_target_metric(
            config,
            r_start,
            v_start,
            mass_pre4_kg,
            start_s,
            "a",
            target_a_km,
            float(yaw_deg),
            integration_step_s=integration_step_s,
        )
        if burn_res is None:
            return None
        cand = _final_candidate(
            config,
            burn_res,
            r_start,
            v_start,
            start_s,
            mass_pre4_kg,
            float(yaw_deg),
            burn_index=4,
        )
        cand["mv4_offset_min"] = seed_offset_min + clamped_off
        cand["mv4_rel_offset_min"] = clamped_off
        return cand

    if equatorial_mode:
        # Equatorial GEO (i_target ≈ 0): solve 2D Newton on (offset_min, yaw_deg) driving
        # specific angular momentum equatorial components (h_x/|h|, h_y/|h|) -> (0, 0).
        def _h_xy(cand: dict[str, Any]) -> tuple[float, float]:
            rc = np.asarray(cand["r_cutoff"], dtype=float)
            vc = np.asarray(cand["v_cutoff"], dtype=float)
            h = np.cross(rc, vc)
            hn = max(1.0e-12, float(np.linalg.norm(h)))
            return float(h[0]) / hn, float(h[1]) / hn

        off_cur, yaw_cur = 0.0, seed_yaw
        c_cur = _eval_mv4(off_cur, yaw_cur)
        if c_cur is None:
            return None
        best_eq = c_cur
        max_iters = 6 if refine_start_offset else 3
        for _ in range(max_iters):
            if float(best_eq["post_i_deg"]) <= 0.002:
                break
            hx0, hy0 = _h_xy(c_cur)
            d_off = 0.5
            d_yaw = 0.25
            c_do = _eval_mv4(off_cur + d_off, yaw_cur)
            c_dy = _eval_mv4(off_cur, yaw_cur + d_yaw)
            if c_do is None or c_dy is None:
                break
            hxo, hyo = _h_xy(c_do)
            hxy, hyy = _h_xy(c_dy)
            j11 = (hxo - hx0) / d_off
            j21 = (hyo - hy0) / d_off
            j12 = (hxy - hx0) / d_yaw
            j22 = (hyy - hy0) / d_yaw
            det = j11 * j22 - j12 * j21
            if abs(det) <= 1.0e-14:
                break
            step_off = -(j22 * hx0 - j12 * hy0) / det
            step_yaw = -(-j21 * hx0 + j11 * hy0) / det
            step_off = max(-8.0, min(8.0, step_off))
            step_yaw = max(-8.0, min(8.0, step_yaw))
            next_off = max(-win, min(win, off_cur + step_off))
            next_yaw = yaw_cur + step_yaw
            c_next = _eval_mv4(next_off, next_yaw)
            if c_next is None:
                break
            if float(c_next["post_i_deg"]) < float(best_eq["post_i_deg"]):
                best_eq = c_next
            off_cur, yaw_cur, c_cur = next_off, next_yaw, c_next
        return best_eq

    def _solve_yaw_for_offset(offset_min: float, yaw_guess: float) -> dict[str, Any] | None:
        y0 = float(yaw_guess)
        c0 = _eval_mv4(offset_min, y0)
        if c0 is None:
            return None
        f0 = float(c0["post_i_deg"]) - target_i_deg
        if abs(f0) <= 0.002:
            return c0
        y1 = y0 + (0.5 if f0 > 0.0 else -0.5)
        c1 = _eval_mv4(offset_min, y1)
        if c1 is None:
            return c0
        f1 = float(c1["post_i_deg"]) - target_i_deg
        best_c = c1 if abs(f1) < abs(f0) else c0
        for _ in range(5):
            if abs(f1) <= 0.002 or abs(f1 - f0) <= 1.0e-9:
                break
            y2 = y1 - f1 * (y1 - y0) / (f1 - f0)
            y2 = max(y1 - 8.0, min(y1 + 8.0, y2))
            c2 = _eval_mv4(offset_min, y2)
            if c2 is None:
                break
            f2 = float(c2["post_i_deg"]) - target_i_deg
            if abs(f2) < abs(float(best_c["post_i_deg"]) - target_i_deg):
                best_c = c2
            y0, f0, y1, f1 = y1, f1, y2, f2
        return best_c

    best = _solve_yaw_for_offset(0.0, seed_yaw)
    if best is None:
        return None
    if not refine_start_offset:
        return best

    # Refine MV4 near-apogee start offset within [-3, +3] min to minimize post_e
    best_yaw = float(best["yaw_angle_deg"])
    grid = (-2.0, -1.0, 0.0, 1.0, 2.0)
    scored: list[tuple[float, float, dict[str, Any]]] = []
    for off in grid:
        cand = _eval_mv4(off, best_yaw) if abs(off) > 1.0e-9 else best
        if cand is not None:
            scored.append((float(cand["post_e"]), float(off), cand))
    if not scored:
        return best
    scored.sort(key=lambda item: item[0])
    lo = max(-win, scored[0][1] - 1.0)
    hi = min(win, scored[0][1] + 1.0)
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    c1 = _eval_mv4(x1, best_yaw)
    c2 = _eval_mv4(x2, best_yaw)
    best_e_cand = scored[0][2]
    for cand in (c1, c2):
        if cand is not None and float(cand["post_e"]) < float(best_e_cand["post_e"]):
            best_e_cand = cand
    for _ in range(5):
        if hi - lo <= 0.05:
            break
        e1 = float(c1["post_e"]) if c1 is not None else 1.0e9
        e2 = float(c2["post_e"]) if c2 is not None else 1.0e9
        if e1 < e2:
            hi, x2, c2 = x2, x1, c1
            x1 = hi - phi * (hi - lo)
            c1 = _eval_mv4(x1, best_yaw)
            if c1 is not None and float(c1["post_e"]) < float(best_e_cand["post_e"]):
                best_e_cand = c1
        else:
            lo, x1, c1 = x1, x2, c2
            x2 = lo + phi * (hi - lo)
            c2 = _eval_mv4(x2, best_yaw)
            if c2 is not None and float(c2["post_e"]) < float(best_e_cand["post_e"]):
                best_e_cand = c2

    # Final yaw polish at optimal eccentricity offset
    polished = _solve_yaw_for_offset(float(best_e_cand["mv4_offset_min"]), best_yaw)
    return polished or best_e_cand


def optimize_standard_4burn_continuous_chain(
    result: DesignManeuverResult,
    *,
    include_orbit_history: bool = True,
    final_step_override_s: float | None = None,
    optimization_scope: str = "single_q",
) -> ContinuousThrustOptimizationResult:
    """Optimize a 4-apogee (A,A,A,A) continuous-thrust burn chain from a pulse seed."""
    config = normalize_design_maneuver_strategy_payload(result.config)
    config["planner"]["mission_mode"] = MISSION_MODE_STANDARD_4BURN
    _require_j2_enabled(config)
    if len(result.burns) != 4:
        raise ValueError(f"标准转移 4A 连续推力优化需要 4 次脉冲变轨初值，实际收到 {len(result.burns)} 次。")

    q1, q2, q3 = _standard_q_sequence(result)
    burns = list(result.burns)
    ct_cfg = config["continuous_thrust_optimizer"]
    search_step_s = max(30.0, float(ct_cfg.get("search_integration_step_s", 120.0)))
    final_step_s = (
        max(1.0, float(final_step_override_s))
        if final_step_override_s is not None
        else max(1.0, float(ct_cfg.get("final_integration_step_s", 10.0)))
    )
    target_lon_deg = float(config["target"]["lon_degE"])

    # Step 1: Propagate MV1 and MV2 at final_step_s
    r, v = _initial_state_km(config)
    elapsed_s = 0.0
    mass_kg = float(config["initial"]["m0_kg"])
    front_params: list[ContinuousThrustManeuverParameter] = []
    prev_pre_apsis = False

    for pos in (0, 1):
        burn = burns[pos]
        burn_idx = int(burn.index)
        if pos == 0:
            event_s = float(burn.elapsed_min) * 60.0 - float(getattr(burn, "apsis_offset_min", 0.0)) * 60.0
        else:
            q_step = q1 + (1 if prev_pre_apsis else 0)
            event_s, _, _ = _next_apsis(config, r, v, elapsed_s, "A", q_step)
        cfg_off = _per_burn_apsis_offset_min(config, burn_idx)
        offset_min = cfg_off if abs(cfg_off) > 1.0e-9 else float(getattr(burn, "apsis_offset_min", 0.0))
        nominal_start_s = max(elapsed_s, event_s - 0.5 * float(burn.total_burn_time_min) * 60.0 + offset_min * 60.0)
        target_a_km = float(burn.target_post_a_km if burn.target_post_a_km is not None else burn.post_a_km)
        cand = _evaluate_apogee_candidate(
            config,
            r,
            v,
            elapsed_s,
            mass_kg,
            burn,
            target_a_km,
            nominal_start_s,
            float(burn.alpha_deg),
            integration_step_s=final_step_s,
        )
        if cand is None:
            raise ValueError(f"标准转移 4A 连续推力 MV{burn_idx} 积分失败。")
        front_params.append(
            _parameter_from_candidate(
                config,
                burn,
                cand,
                target_a_km,
                nominal_start_s,
                float(burn.alpha_deg),
                mode="standard_4burn_front",
                objective_formula="mv1_mv2_pulse_seed",
                apsis_offset_min=offset_min,
            )
        )
        r = np.asarray(cand["r_cutoff"], dtype=float)
        v = np.asarray(cand["v_cutoff"], dtype=float)
        elapsed_s = float(cand["cutoff_s"])
        mass_kg = float(cand["post_mass_kg"])
        prev_pre_apsis = offset_min < -1.0e-6

    # Step 2: Locate MV3 apogee once
    burn3 = burns[2]
    burn4 = burns[3]
    q_step2 = q2 + (1 if prev_pre_apsis else 0)
    event3_s, _, _ = _next_apsis(config, r, v, elapsed_s, "A", q_step2)
    off3 = _per_burn_apsis_offset_min(config, 3)
    offset3_min = off3 if abs(off3) > 1.0e-9 else float(getattr(burn3, "apsis_offset_min", 0.0))
    nom_start3_s = max(elapsed_s, event3_s - 0.5 * float(burn3.total_burn_time_min) * 60.0 + offset3_min * 60.0)
    base_a3_km = float(burn3.target_post_a_km if burn3.target_post_a_km is not None else burn3.post_a_km)
    min_a3_km = float(front_params[-1].post_a_km) + 300.0
    max_a3_km = float(config["target"]["a_km"]) - 300.0

    r3_start, v3_start = _propagate_state_to_elapsed(config, r, v, elapsed_s, nom_start3_s)

    def _eval_tail_for_a3(
        target_a3_km: float,
        *,
        step_s: float,
        refine_mv4: bool,
    ) -> tuple[dict[str, Any], dict[str, Any], float] | None:
        a3_clamped = max(min_a3_km, min(max_a3_km, float(target_a3_km)))
        burn3_res = _integrate_low_thrust_to_target_metric(
            config,
            r3_start,
            v3_start,
            mass_kg,
            nom_start3_s,
            "a",
            a3_clamped,
            float(burn3.alpha_deg),
            integration_step_s=step_s,
        )
        if burn3_res is None:
            return None
        c3 = _final_candidate(
            config,
            burn3_res,
            r3_start,
            v3_start,
            nom_start3_s,
            mass_kg,
            float(burn3.alpha_deg),
            burn_index=3,
        )
        r3_cut = np.asarray(c3["r_cutoff"], dtype=float)
        v3_cut = np.asarray(c3["v_cutoff"], dtype=float)
        t3_cut = float(c3["cutoff_s"])
        m3_cut = float(c3["post_mass_kg"])
        q_step3 = q3 + (1 if offset3_min < -1.0e-6 else 0)
        event4_s, _, _ = _next_apsis(config, r3_cut, v3_cut, t3_cut, "A", q_step3)
        c4 = _solve_mv4_apogee_burn(
            config,
            r3_cut,
            v3_cut,
            t3_cut,
            m3_cut,
            burn4,
            event4_s,
            integration_step_s=step_s,
            refine_start_offset=refine_mv4,
        )
        if c4 is None:
            return None
        lon_err = _wrap180(float(c4["cutoff_longitude_deg_e"]) - target_lon_deg)
        return c3, c4, lon_err

    # Step 3: 1D secant + bracket on MV3 target_post_a_km to close MV4 cutoff longitude
    coarse_step = max(final_step_s, min(search_step_s, 60.0))
    a3_curr = max(min_a3_km, min(max_a3_km, base_a3_km))
    res0 = _eval_tail_for_a3(a3_curr, step_s=coarse_step, refine_mv4=False)
    if res0 is None:
        raise ValueError("标准转移 4A 连续推力 MV3/MV4 初始评估失败。")

    best_a3 = a3_curr
    best_abs_err = abs(res0[2])
    a3_prev, err_prev = a3_curr, res0[2]

    # Probe nearby point to establish local d(lon)/d(a3) sensitivity
    delta_probe = 80.0 if (a3_curr + 80.0 <= max_a3_km) else -80.0
    a3_next = max(min_a3_km, min(max_a3_km, a3_curr + delta_probe))
    res1 = _eval_tail_for_a3(a3_next, step_s=coarse_step, refine_mv4=False)
    if res1 is not None:
        if abs(res1[2]) < best_abs_err:
            best_abs_err = abs(res1[2])
            best_a3 = a3_next
        a_prev, f_prev = a3_prev, err_prev
        a_cur, f_cur = a3_next, res1[2]
        for _ in range(7):
            if abs(f_cur) <= 0.005:
                break
            df = f_cur - f_prev
            if abs(df) <= 1.0e-7 or abs(df) > 150.0:
                break
            step_a = -f_cur * (a_cur - a_prev) / df
            step_a = max(-600.0, min(600.0, step_a))
            a_new = max(min_a3_km, min(max_a3_km, a_cur + step_a))
            if abs(a_new - a_cur) <= 0.01:
                break
            res_new = _eval_tail_for_a3(a_new, step_s=coarse_step, refine_mv4=False)
            if res_new is None:
                break
            f_new = res_new[2]
            if abs(f_new) < best_abs_err:
                best_abs_err = abs(f_new)
                best_a3 = a_new
            a_prev, f_prev, a_cur, f_cur = a_cur, f_cur, a_new, f_new

    # Step 4: Final polish at final_step_s with MV4 near-apogee eccentricity minimization
    final_pair = _eval_tail_for_a3(best_a3, step_s=final_step_s, refine_mv4=True)
    if final_pair is None:
        raise ValueError("标准转移 4A 连续推力 MV3/MV4 高精度复算失败。")
    c3_f, c4_f, err_f = final_pair

    # One or two fine secant steps at final_step_s if residual longitude error > 0.005 deg
    if abs(err_f) > 0.005:
        a_p, f_p = best_a3, err_f
        probe_fine = 10.0 if (best_a3 + 10.0 <= max_a3_km) else -10.0
        pair_p = _eval_tail_for_a3(best_a3 + probe_fine, step_s=final_step_s, refine_mv4=True)
        if pair_p is not None:
            a_c, f_c = best_a3 + probe_fine, pair_p[2]
            if abs(f_c) < abs(err_f):
                best_a3, c3_f, c4_f, err_f = a_c, pair_p[0], pair_p[1], f_c
            for _ in range(3):
                if abs(err_f) <= 0.004 or abs(f_c - f_p) <= 1.0e-7:
                    break
                step_a = max(-120.0, min(120.0, -f_c * (a_c - a_p) / (f_c - f_p)))
                a_n = max(min_a3_km, min(max_a3_km, a_c + step_a))
                pair_n = _eval_tail_for_a3(a_n, step_s=final_step_s, refine_mv4=True)
                if pair_n is None:
                    break
                f_n = pair_n[2]
                if abs(f_n) < abs(err_f):
                    best_a3, c3_f, c4_f, err_f = a_n, pair_n[0], pair_n[1], f_n
                a_p, f_p, a_c, f_c = a_c, f_c, a_n, f_n

    param3 = _parameter_from_candidate(
        config,
        burn3,
        c3_f,
        best_a3,
        nom_start3_s,
        float(burn3.alpha_deg),
        mode="standard_4burn_phasing",
        objective_formula="mv3_post_a_longitude_closure",
        apsis_offset_min=offset3_min,
    )
    param4 = _parameter_from_candidate(
        config,
        burn4,
        c4_f,
        float(config["target"]["a_km"]),
        float(c4_f["burn_start_s"]),
        float(burn4.alpha_deg),
        mode="standard_4burn_terminal_apogee",
        objective_formula="mv4_apogee_circularization_i_e_closure",
        apsis_offset_min=float(c4_f.get("mv4_offset_min", 0.0)),
    )
    parameters = front_params + [param3, param4]
    hc = evaluate_continuous_hard_constraints(config, parameters, mission_mode=MISSION_MODE_STANDARD_4BURN)

    orbit_history_rows: list[dict[str, Any]] = []
    burn_states: dict[int, dict[str, Any]] = {}
    if include_orbit_history:
        orbit_history_rows, burn_states = _build_continuous_orbit_history_and_burn_states(
            config,
            parameters,
        )

    total_prop = sum(float(p.propellant_kg) for p in parameters)
    return ContinuousThrustOptimizationResult(
        parameters=parameters,
        total_propellant_kg=total_prop,
        objective_delta_g_kg=total_prop,
        time_step_s=float(ct_cfg.get("time_step_s", 10.0)),
        yaw_step_deg=float(ct_cfg.get("yaw_step_deg", 0.05)),
        hard_constraint_passed=bool(hc["passed"]),
        failed_constraints=list(hc["failed_constraints"]),
        orbit_history_rows=orbit_history_rows,
        burn_states=burn_states,
        selected_q_sequence=[q1, q2, q3],
        optimization_scope=str(optimization_scope or "single_q"),
        mission_mode=MISSION_MODE_STANDARD_4BURN,
    )


def optimize_standard_4burn_continuous_strategy(
    config: dict[str, Any] | None,
    *,
    q_sequence: list[int] | tuple[int, ...] | str | None = None,
    plan_result: DesignManeuverResult | None = None,
    optimize_mode: str = "auto",
    max_candidates: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[DesignManeuverResult, ContinuousThrustOptimizationResult]:
    """Global-optimal or user-q continuous-thrust orchestrator for standard 4A mode."""
    from smart.services.maneuver_strategy.standard_pulse_planner import (
        find_standard_4burn_feasible_q_sequences,
        plan_standard_4burn_pulse,
    )

    if config is not None:
        cfg = normalize_design_maneuver_strategy_payload(config)
    elif plan_result is not None:
        cfg = normalize_design_maneuver_strategy_payload(plan_result.config)
    else:
        cfg = normalize_design_maneuver_strategy_payload({})
    cfg["planner"]["mission_mode"] = MISSION_MODE_STANDARD_4BURN

    mode_norm = str(optimize_mode or "auto").strip().lower()
    explicit_q = parse_q_sequence(q_sequence) if q_sequence not in (None, "", []) else []

    is_user_pattern = str(cfg["apsis"].get("pattern_mode", "auto")) == "user"
    cfg_q_aa = [int(v) for v in cfg["hard_constraint_planner"].get("q_AA_user", [])]
    config_user_q = list(cfg_q_aa) if (is_user_pattern and len(cfg_q_aa) == 3) else []

    use_single_mode = (
        bool(explicit_q)
        or mode_norm in ("single_plan", "user_q")
        or (mode_norm == "auto" and bool(config_user_q))
    )

    if use_single_mode:
        target_q = explicit_q or config_user_q
        if mode_norm == "single_plan" and not explicit_q and plan_result is not None and len(plan_result.burns) == 4:
            scope = "single_q"
            selected_plan = DesignManeuverResult(
                config=copy.deepcopy(cfg),
                summary=copy.deepcopy(plan_result.summary),
                burns=list(plan_result.burns),
                checks=list(plan_result.checks),
                warnings=list(plan_result.warnings),
            )
            target_q = list(_standard_q_sequence(selected_plan))
        else:
            scope = "user_q"
            user_cfg = apply_user_q_sequence_override(cfg, target_q, mission_mode=MISSION_MODE_STANDARD_4BURN)
            selected_plan = None
            if plan_result is not None:
                if list(_standard_q_sequence(plan_result)) == target_q and len(plan_result.burns) == 4:
                    selected_plan = DesignManeuverResult(
                        config=user_cfg,
                        summary=copy.deepcopy(plan_result.summary),
                        burns=list(plan_result.burns),
                        checks=list(plan_result.checks),
                        warnings=list(plan_result.warnings),
                    )
                else:
                    diag = plan_result.summary.get("phase_diagnostics", {})
                    for entry in diag.get("feasible_q_sequences", []) if isinstance(diag, dict) else []:
                        if isinstance(entry, dict) and [int(v) for v in entry.get("q_sequence", [])] == target_q:
                            selected_plan = _plan_result_from_q_entry(user_cfg, entry, plan_result, min_burns=4)
                            if selected_plan is not None:
                                break
            if selected_plan is None:
                if progress_callback is not None:
                    progress_callback(1, 3, f"正在生成标准转移 4A 指定 q 序列 {target_q} 脉冲初值...")
                selected_plan = plan_standard_4burn_pulse(user_cfg)
                target_q = list(_standard_q_sequence(selected_plan))

        if progress_callback is not None:
            progress_callback(2, 3, f"正在执行标准转移 4A 指定 q 序列 {target_q} 连续推力高精度优化...")
        opt_res = optimize_standard_4burn_continuous_chain(
            selected_plan,
            include_orbit_history=True,
            optimization_scope=scope,
        )
        hc = evaluate_continuous_hard_constraints(
            selected_plan.config,
            opt_res.parameters,
            mission_mode=MISSION_MODE_STANDARD_4BURN,
        )
        eval_row = _summarize_q_evaluation(
            selected_plan.config,
            target_q,
            opt_res,
            violation_score=hc["violation_score"],
            selected=True,
            fine_verified=True,
        )
        opt_res = replace(
            opt_res,
            selected_q_sequence=list(target_q),
            optimization_scope=scope,
            q_sequence_evaluations=[eval_row],
            mission_mode=MISSION_MODE_STANDARD_4BURN,
        )
        return selected_plan, opt_res

    # Mode A: Global optimal across all continuous-eligible 3-item q sequences
    candidates: list[tuple[list[int], DesignManeuverResult]] = []
    seen_q: set[tuple[int, ...]] = set()

    if plan_result is not None:
        diag = plan_result.summary.get("phase_diagnostics", {})
        raw_q_list = diag.get("feasible_q_sequences", []) if isinstance(diag, dict) else []
        for entry in raw_q_list:
            if not isinstance(entry, dict):
                continue
            if not bool(entry.get("continuous_eligible", entry.get("feasible", True))):
                continue
            q_seq = [int(v) for v in entry.get("q_sequence", [])]
            q_key = tuple(q_seq)
            if len(q_seq) != 3 or q_key in seen_q:
                continue
            cand_plan = _plan_result_from_q_entry(cfg, entry, plan_result, min_burns=4)
            if cand_plan is not None:
                seen_q.add(q_key)
                candidates.append((q_seq, cand_plan))

    if not candidates:
        if progress_callback is not None:
            progress_callback(1, 5, "正在扫描标准转移 4A 全部可行 q 序列脉冲初值...")
        q_entries = find_standard_4burn_feasible_q_sequences(cfg, include_burns=True)
        for entry in q_entries:
            q_seq = [int(v) for v in entry.get("q_sequence", [])]
            q_key = tuple(q_seq)
            if len(q_seq) != 3 or q_key in seen_q:
                continue
            cand_plan = _plan_result_from_q_entry(cfg, entry, plan_result, min_burns=4)
            if cand_plan is not None:
                seen_q.add(q_key)
                candidates.append((q_seq, cand_plan))

    if plan_result is not None and len(plan_result.burns) == 4:
        base_q = list(_standard_q_sequence(plan_result))
        if tuple(base_q) not in seen_q:
            base_copy = DesignManeuverResult(
                config=copy.deepcopy(cfg),
                summary=copy.deepcopy(plan_result.summary),
                burns=list(plan_result.burns),
                checks=list(plan_result.checks),
                warnings=list(plan_result.warnings),
            )
            seen_q.add(tuple(base_q))
            candidates.insert(0, (base_q, base_copy))

    if not candidates:
        fallback_plan = (
            plan_result
            if (plan_result is not None and len(plan_result.burns) == 4)
            else plan_standard_4burn_pulse(cfg)
        )
        base_q = list(_standard_q_sequence(fallback_plan))
        candidates = [(base_q, fallback_plan)]

    return run_global_q_competition(
        cfg,
        candidates,
        optimize_standard_4burn_continuous_chain,
        mission_mode=MISSION_MODE_STANDARD_4BURN,
        max_candidates=max_candidates,
        progress_callback=progress_callback,
    )
