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

from smart.services.thrust_direction import (
    ATTITUDE_MODE_INERTIAL_FIXED,
    seed_yaw_for_attitude_mode,
)
from smart.services.maneuver_strategy.config import (
    MISSION_MODE_STANDARD_4BURN,
    MISSION_MODE_STANDARD_NA,
    _burn_longitude_window,
    _per_burn_apsis_offset_min,
    apply_user_q_sequence_override,
    is_standard_mode,
    normalize_design_maneuver_strategy_payload,
    parse_q_sequence,
    resolve_mission_mode,
)
from smart.services.maneuver_strategy.constants import G0_M_S2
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
    _rk4_low_thrust_scalar_step,
)
from smart.services.maneuver_strategy.models import (
    ContinuousThrustManeuverParameter,
    ContinuousThrustOptimizationResult,
    DesignManeuverResult,
)
from smart.services.maneuver_strategy.propagator import (
    _in_window,
    _initial_state_km,
    _longitude_deg,
    _next_apsis,
    _propagate_state_to_elapsed,
    _require_j2_enabled,
    _rv_to_coe,
    _wrap180,
)

MV4_NEAR_APOGEE_START_WINDOW_MIN = 3.0


def _standard_q_sequence(result: DesignManeuverResult) -> tuple[int, ...]:
    raw = str(result.summary.get("q_sequence", "") or "")
    parts = [int(item.strip()) for item in raw.split(",") if item.strip()]
    expected = max(1, len(result.burns) - 1) if result.burns else 3
    if len(parts) >= expected:
        return tuple(max(1, parts[i]) for i in range(expected))
    return tuple(max(1, parts[i]) if i < len(parts) else 3 for i in range(expected))


def _equatorial_trim_enabled(config: dict[str, Any]) -> tuple[bool, float]:
    std_cfg = config.get("standard_transfer", {})
    flag = std_cfg.get("allow_equatorial_trim_burn", False)
    enabled = (flag is True) or (isinstance(flag, str) and flag.strip().lower() == "auto")
    threshold = max(1.0e-5, float(std_cfg.get("equatorial_trim_e_threshold", 5.0e-3)))
    return enabled, threshold


def _find_next_radius_crossing_j2(
    config: dict[str, Any],
    r0_km: np.ndarray,
    v0_km_s: np.ndarray,
    t0_s: float,
    target_r_km: float,
    *,
    max_search_s: float = 90000.0,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Locate the next crossing of |r(t)| == target_r_km under J2 coast."""
    t_prev = float(t0_s) + 600.0
    r_prev, v_prev = _propagate_state_to_elapsed(config, r0_km, v0_km_s, t0_s, t_prev)
    f_prev = float(np.linalg.norm(r_prev)) - float(target_r_km)
    dt_scan = 600.0
    t_cur = t_prev
    r_cur, v_cur = r_prev, v_prev

    while t_cur - t0_s < max_search_s:
        t_next = t_cur + dt_scan
        r_next, v_next = _propagate_state_to_elapsed(config, r_cur, v_cur, t_cur, t_next)
        f_next = float(np.linalg.norm(r_next)) - float(target_r_km)
        if f_prev * f_next <= 0.0:
            lo_t, hi_t = t_cur, t_next
            flo, fhi = f_prev, f_next
            r_lo, v_lo = r_cur, v_cur
            best_t, best_r, best_v = t_next, r_next, v_next
            for _ in range(14):
                span = hi_t - lo_t
                if span <= 0.05:
                    break
                mid_t = (
                    lo_t - flo * span / (fhi - flo)
                    if abs(fhi - flo) > 1.0e-12
                    else 0.5 * (lo_t + hi_t)
                )
                if not (lo_t + 0.05 * span < mid_t < hi_t - 0.05 * span):
                    mid_t = 0.5 * (lo_t + hi_t)
                r_m, v_m = _propagate_state_to_elapsed(config, r_lo, v_lo, lo_t, mid_t)
                fm = float(np.linalg.norm(r_m)) - float(target_r_km)
                best_t, best_r, best_v = mid_t, r_m, v_m
                if abs(fm) <= 1.0e-3:
                    break
                if flo * fm <= 0.0:
                    hi_t, fhi = mid_t, fm
                else:
                    lo_t, flo, r_lo, v_lo = mid_t, fm, r_m, v_m
            return best_t, best_r, best_v
        t_cur, r_cur, v_cur, f_prev = t_next, r_next, v_next, f_next
    return None


def _integrate_fixed_duration_inertial_j2(
    config: dict[str, Any],
    r_start: np.ndarray,
    v_start: np.ndarray,
    mass_kg: float,
    burn_start_s: float,
    main_duration_s: float,
    fixed_dir: tuple[float, float, float],
    *,
    step_s: float,
) -> dict[str, Any]:
    earth = config["earth"]
    engine = config["engine"]
    burn_limit = config["burn_limit"]
    mu = float(earth["mu_km3_s2"])
    j2_mu_re2 = float(earth["J2"]) * mu * float(earth["Re_km"]) ** 2
    use_settling = bool(engine.get("use_settling", True))
    include_settling = bool(burn_limit.get("include_settling_in_burn_time", True))
    settle_s = float(engine.get("tau_set_s", 0.0)) if (use_settling and include_settling) else 0.0
    settle_thrust_n = max(0.0, float(engine["F_set_N"]))
    settle_isp_s = max(1.0, float(engine["Isp_set_s"]))
    main_thrust_n = max(0.0, float(engine["F_main_N"]))
    main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))

    st = (
        float(r_start[0]), float(r_start[1]), float(r_start[2]),
        float(v_start[0]), float(v_start[1]), float(v_start[2]),
        max(1.0, float(mass_kg)),
    )
    t_cur = float(burn_start_s)
    if settle_s > 0.0 and settle_thrust_n > 0.0:
        mdot_s = -settle_thrust_n / (settle_isp_s * G0_M_S2)
        rem = settle_s
        while rem > 1.0e-9:
            dt = min(step_s, rem)
            st = _rk4_low_thrust_scalar_step(
                st, dt, 1.0, 0.0, settle_thrust_n, mdot_s, mu, j2_mu_re2,
                attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED, fixed_dir=fixed_dir,
            )
            t_cur += dt
            rem -= dt
    m_after_settle = float(st[6])
    settle_end_s = t_cur
    main_dur = max(0.0, float(main_duration_s))
    if main_dur > 0.0 and main_thrust_n > 0.0:
        mdot_m = -main_thrust_n / (main_isp_s * G0_M_S2)
        rem = main_dur
        while rem > 1.0e-9:
            dt = min(step_s, rem)
            st = _rk4_low_thrust_scalar_step(
                st, dt, 1.0, 0.0, main_thrust_n, mdot_m, mu, j2_mu_re2,
                attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED, fixed_dir=fixed_dir,
            )
            t_cur += dt
            rem -= dt
    m_cut = max(1.0, float(st[6]))
    dv_set = settle_isp_s * G0_M_S2 * math.log(max(1.0, float(mass_kg)) / max(1.0, m_after_settle)) if settle_s > 0.0 else 0.0
    dv_main = main_isp_s * G0_M_S2 * math.log(max(1.0, m_after_settle) / m_cut) if m_after_settle > m_cut else 0.0
    return {
        "burn_start_s": float(burn_start_s),
        "settle_end_s": float(settle_end_s),
        "cutoff_s": float(t_cur),
        "total_burn_time_s": float(t_cur - burn_start_s),
        "settle_duration_s": float(settle_end_s - burn_start_s),
        "orbit_control_duration_s": float(t_cur - settle_end_s),
        "delta_v_mps": float(dv_set + dv_main),
        "post_mass_kg": m_cut,
        "r_cutoff": np.asarray(st[:3], dtype=float),
        "v_cutoff": np.asarray(st[3:6], dtype=float),
        "attitude_mode": ATTITUDE_MODE_INERTIAL_FIXED,
        "inertial_thrust_unit_j2000": [float(fixed_dir[0]), float(fixed_dir[1]), float(fixed_dir[2])],
    }


def _solve_equatorial_trim_burn_j2(
    config: dict[str, Any],
    r_pre: np.ndarray,
    v_pre: np.ndarray,
    t_pre_s: float,
    m_pre_kg: float,
    *,
    trim_burn_index: int,
    step_s: float,
) -> dict[str, Any] | None:
    """Solve an in-plane/equatorial circularization Trim burn at the next r == target_a crossing."""
    mu = float(config["earth"]["mu_km3_s2"])
    target_a_km = float(config["target"]["a_km"])
    target_i_deg = float(config["target"]["i_deg"])
    engine = config["engine"]
    burn_limit = config["burn_limit"]
    use_settling = bool(engine.get("use_settling", True))
    include_settling = bool(burn_limit.get("include_settling_in_burn_time", True))
    settle_s = float(engine.get("tau_set_s", 0.0)) if (use_settling and include_settling) else 0.0
    settle_thrust_n = max(0.0, float(engine["F_set_N"]))
    settle_isp_s = max(1.0, float(engine["Isp_set_s"]))
    main_thrust_n = max(1.0, float(engine["F_main_N"]))
    main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))

    crossing = _find_next_radius_crossing_j2(config, r_pre, v_pre, t_pre_s, target_a_km)
    if crossing is None:
        return None
    t_cross, r_cross, v_cross = crossing

    def _target_circular_vel(r_vec: np.ndarray, v_ref: np.ndarray) -> np.ndarray:
        r_hat = r_vec / max(1.0e-12, float(np.linalg.norm(r_vec)))
        if target_i_deg <= 0.05:
            h_hat = np.asarray([0.0, 0.0, 1.0], dtype=float)
            # Project r_hat into equatorial plane for tangent
            t_raw = np.cross(h_hat, r_hat)
        else:
            h = np.cross(r_vec, v_ref)
            hn = max(1.0e-12, float(np.linalg.norm(h)))
            h_hat = h / hn
            t_raw = np.cross(h_hat, r_hat)
        tn = max(1.0e-12, float(np.linalg.norm(t_raw)))
        return math.sqrt(mu / target_a_km) * (t_raw / tn)

    def _main_dur_for_dv_mps(dv_mps: float) -> float:
        mdot_s = settle_thrust_n / (settle_isp_s * G0_M_S2) if settle_s > 0.0 else 0.0
        m_as = max(1.0, float(m_pre_kg) - mdot_s * settle_s)
        dv_set = settle_isp_s * G0_M_S2 * math.log(max(1.0, float(m_pre_kg)) / m_as) if settle_s > 0.0 else 0.0
        dv_main = max(0.0, float(dv_mps) - dv_set)
        m_end = m_as * math.exp(-dv_main / (main_isp_s * G0_M_S2))
        mdot_m = main_thrust_n / (main_isp_s * G0_M_S2)
        return max(0.0, (m_as - m_end) / mdot_m)

    v_circ0 = _target_circular_vel(r_cross, v_cross)
    dv_vec = v_circ0 - v_cross
    dv_norm = float(np.linalg.norm(dv_vec))
    if dv_norm <= 1.0e-6:
        return None
    main_dur = _main_dur_for_dv_mps(dv_norm * 1000.0)
    if t_cross - t_pre_s < settle_s + 0.65 * main_dur + 300.0:
        r_after, v_after = _propagate_state_to_elapsed(config, r_cross, v_cross, t_cross, t_cross + 1200.0)
        next_cross = _find_next_radius_crossing_j2(config, r_after, v_after, t_cross + 1200.0, target_a_km)
        if next_cross is not None:
            t_cross, r_cross, v_cross = next_cross
            v_circ0 = _target_circular_vel(r_cross, v_cross)
            dv_vec = v_circ0 - v_cross
            dv_norm = float(np.linalg.norm(dv_vec))
            if dv_norm <= 1.0e-6:
                return None
            main_dur = _main_dur_for_dv_mps(dv_norm * 1000.0)
    t_start = max(t_pre_s + 60.0, t_cross - settle_s - 0.5 * main_dur)
    vr_cross = float(np.dot(r_cross, v_cross)) / max(1.0e-9, float(np.linalg.norm(r_cross)))

    best_cand: dict[str, Any] | None = None
    for _ in range(12):
        dv_norm = float(np.linalg.norm(dv_vec))
        if dv_norm <= 1.0e-6:
            break
        u_arr = dv_vec / dv_norm
        fixed_dir = (float(u_arr[0]), float(u_arr[1]), float(u_arr[2]))
        main_dur = _main_dur_for_dv_mps(dv_norm * 1000.0)
        r_s, v_s = _propagate_state_to_elapsed(config, r_pre, v_pre, t_pre_s, t_start)
        bres = _integrate_fixed_duration_inertial_j2(
            config, r_s, v_s, m_pre_kg, t_start, main_dur, fixed_dir, step_s=step_s
        )
        r_c = bres["r_cutoff"]
        v_c = bres["v_cutoff"]
        cand = _final_candidate(
            config, bres, r_s, v_s, t_start, m_pre_kg, 0.0, burn_index=trim_burn_index
        )
        if best_cand is None or (
            float(cand["post_e"]) + abs(float(cand["post_a_km"]) - target_a_km) / 1.0e4
            < float(best_cand["post_e"]) + abs(float(best_cand["post_a_km"]) - target_a_km) / 1.0e4
        ):
            best_cand = cand
        r_err_km = float(np.linalg.norm(r_c)) - target_a_km
        v_tgt_c = _target_circular_vel(r_c, v_c)
        dv_corr = v_tgt_c - v_c
        if abs(r_err_km) < 0.05 and float(cand["post_e"]) < 1.0e-4 and abs(float(cand["post_a_km"]) - target_a_km) < 0.1:
            break
        # Update start time to center radial crossing so |r_cutoff| -> target_a_km, and update dv_vec
        if abs(vr_cross) > 1.0e-4:
            dt_shift = max(-2400.0, min(2400.0, -r_err_km / vr_cross))
            t_start = max(t_pre_s + 60.0, t_start + 0.8 * dt_shift)
        dv_vec = dv_vec + 0.9 * dv_corr

    if best_cand is not None:
        best_cand["is_equatorial_trim"] = True
    return best_cand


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
    seed_yaw = seed_yaw_for_attitude_mode(config, int(burn4.index), r_anchor, v_anchor, float(burn4.alpha_deg))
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
            burn_index=int(burn4.index),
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
            burn_index=int(burn4.index),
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
    """Optimize a standard transfer N-apogee (N=2..8, optional +1 equatorial Trim) continuous-thrust burn chain."""
    config = normalize_design_maneuver_strategy_payload(result.config)
    resolved_mode = resolve_mission_mode(config)
    if not is_standard_mode(resolved_mode):
        resolved_mode = MISSION_MODE_STANDARD_NA if len(result.burns) != 4 else MISSION_MODE_STANDARD_4BURN
    config["planner"]["mission_mode"] = resolved_mode
    _require_j2_enabled(config)
    if len(result.burns) < 2:
        raise ValueError(f"标准转移 NA 连续推力优化需要至少 2 次脉冲变轨初值，实际收到 {len(result.burns)} 次。")

    burns = sorted(result.burns, key=lambda item: item.index)
    n_burns = len(burns)
    q_seq = _standard_q_sequence(result)
    ct_cfg = config["continuous_thrust_optimizer"]
    search_step_s = max(30.0, float(ct_cfg.get("search_integration_step_s", 120.0)))
    final_step_s = (
        max(1.0, float(final_step_override_s))
        if final_step_override_s is not None
        else max(1.0, float(ct_cfg.get("final_integration_step_s", 10.0)))
    )
    target_lon_deg = float(config["target"]["lon_degE"])
    target_i_deg = float(config["target"]["i_deg"])
    allow_trim, trim_e_threshold = _equatorial_trim_enabled(config)
    equatorial_trim_eligible = allow_trim and (target_i_deg <= 0.5)

    # Step 1: Propagate front burns MV1 .. MV_{N-2} at final_step_s
    r, v = _initial_state_km(config)
    elapsed_s = 0.0
    mass_kg = float(config["initial"]["m0_kg"])
    front_params: list[ContinuousThrustManeuverParameter] = []
    prev_pre_apsis = False
    front_count = max(0, n_burns - 2)

    for pos in range(front_count):
        burn = burns[pos]
        burn_idx = int(burn.index)
        if pos == 0:
            event_s = float(burn.elapsed_min) * 60.0 - float(getattr(burn, "apsis_offset_min", 0.0)) * 60.0
        else:
            q_step = int(q_seq[pos - 1]) + (1 if prev_pre_apsis else 0)
            event_s, _, _ = _next_apsis(config, r, v, elapsed_s, "A", q_step)
        cfg_off = _per_burn_apsis_offset_min(config, burn_idx)
        offset_min = cfg_off if abs(cfg_off) > 1.0e-9 else float(getattr(burn, "apsis_offset_min", 0.0))
        nominal_start_s = max(elapsed_s, event_s - 0.5 * float(burn.total_burn_time_min) * 60.0 + offset_min * 60.0)
        target_a_km = float(burn.target_post_a_km if burn.target_post_a_km is not None else burn.post_a_km)
        r_seed_s, v_seed_s = _propagate_state_to_elapsed(config, r, v, elapsed_s, event_s)
        seed_yaw_deg = seed_yaw_for_attitude_mode(config, burn_idx, r_seed_s, v_seed_s, float(burn.alpha_deg))
        cand = _evaluate_apogee_candidate(
            config,
            r,
            v,
            elapsed_s,
            mass_kg,
            burn,
            target_a_km,
            nominal_start_s,
            seed_yaw_deg,
            integration_step_s=final_step_s,
        )
        if cand is None:
            raise ValueError(f"标准转移 NA 连续推力 MV{burn_idx} 积分失败。")
        front_params.append(
            _parameter_from_candidate(
                config,
                burn,
                cand,
                target_a_km,
                nominal_start_s,
                seed_yaw_deg,
                mode="standard_front",
                objective_formula="front_pulse_seed",
                apsis_offset_min=offset_min,
            )
        )
        r = np.asarray(cand["r_cutoff"], dtype=float)
        v = np.asarray(cand["v_cutoff"], dtype=float)
        elapsed_s = float(cand["cutoff_s"])
        mass_kg = float(cand["post_mass_kg"])
        prev_pre_apsis = offset_min < -1.0e-6

    # Step 2: Locate penultimate apogee burn MV_{N-1} (phasing lever) & terminal apogee burn MV_N
    burn3 = burns[-2]
    burn4 = burns[-1]
    penult_idx = int(burn3.index)
    last_idx = int(burn4.index)
    if front_count == 0:
        event3_s = float(burn3.elapsed_min) * 60.0 - float(getattr(burn3, "apsis_offset_min", 0.0)) * 60.0
        r_ev3, v_ev3 = _propagate_state_to_elapsed(config, r, v, elapsed_s, event3_s)
        min_a3_km = float(config["initial"]["a_km"]) + 300.0
    else:
        q_step2 = int(q_seq[front_count - 1]) + (1 if prev_pre_apsis else 0)
        event3_s, r_ev3, v_ev3 = _next_apsis(config, r, v, elapsed_s, "A", q_step2)
        min_a3_km = float(front_params[-1].post_a_km) + 300.0
    q3 = int(q_seq[-1])
    off3 = _per_burn_apsis_offset_min(config, penult_idx)
    offset3_min = off3 if abs(off3) > 1.0e-9 else float(getattr(burn3, "apsis_offset_min", 0.0))
    nom_start3_s = max(elapsed_s, event3_s - 0.5 * float(burn3.total_burn_time_min) * 60.0 + offset3_min * 60.0)
    base_a3_km = float(burn3.target_post_a_km if burn3.target_post_a_km is not None else burn3.post_a_km)
    max_a3_km = float(config["target"]["a_km"]) - 300.0

    r3_start, v3_start = _propagate_state_to_elapsed(config, r, v, elapsed_s, nom_start3_s)
    burn3_seed_yaw_deg = seed_yaw_for_attitude_mode(config, penult_idx, r_ev3, v_ev3, float(burn3.alpha_deg))

    def _eval_tail_for_a3(
        target_a3_km: float,
        *,
        step_s: float,
        refine_mv4: bool,
        with_trim: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], float, dict[str, Any] | None] | None:
        a3_clamped = max(min_a3_km, min(max_a3_km, float(target_a3_km)))
        burn3_res = _integrate_low_thrust_to_target_metric(
            config,
            r3_start,
            v3_start,
            mass_kg,
            nom_start3_s,
            "a",
            a3_clamped,
            burn3_seed_yaw_deg,
            integration_step_s=step_s,
            burn_index=penult_idx,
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
            burn3_seed_yaw_deg,
            burn_index=penult_idx,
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
        c_trim: dict[str, Any] | None = None
        if with_trim:
            c_trim = _solve_equatorial_trim_burn_j2(
                config,
                np.asarray(c4["r_cutoff"], dtype=float),
                np.asarray(c4["v_cutoff"], dtype=float),
                float(c4["cutoff_s"]),
                float(c4["post_mass_kg"]),
                trim_burn_index=last_idx + 1,
                step_s=step_s,
            )
            if c_trim is None:
                return None
            lon_err = _wrap180(float(c_trim["cutoff_longitude_deg_e"]) - target_lon_deg)
        else:
            lon_err = _wrap180(float(c4["cutoff_longitude_deg_e"]) - target_lon_deg)
        return c3, c4, lon_err, c_trim

    def _run_a3_secant(
        seed_a3: float,
        *,
        with_trim: bool,
    ) -> tuple[float, dict[str, Any], dict[str, Any], float, dict[str, Any] | None]:
        coarse_step = max(final_step_s, min(search_step_s, 60.0))
        a3_curr = max(min_a3_km, min(max_a3_km, seed_a3))
        res0 = _eval_tail_for_a3(a3_curr, step_s=coarse_step, refine_mv4=False, with_trim=with_trim)
        if res0 is None:
            raise ValueError("标准转移 NA 连续推力尾段初始评估失败。")
        best_a = a3_curr
        best_abs = abs(res0[2])
        a_prev_s, err_prev_s = a3_curr, res0[2]

        delta_probe = 80.0 if (a3_curr + 80.0 <= max_a3_km) else -80.0
        a3_next = max(min_a3_km, min(max_a3_km, a3_curr + delta_probe))
        res1 = _eval_tail_for_a3(a3_next, step_s=coarse_step, refine_mv4=False, with_trim=with_trim)
        if res1 is not None:
            if abs(res1[2]) < best_abs:
                best_abs, best_a = abs(res1[2]), a3_next
            ap, fp = a_prev_s, err_prev_s
            ac, fc = a3_next, res1[2]
            for _ in range(7):
                if abs(fc) <= 0.005:
                    break
                df = fc - fp
                if abs(df) <= 1.0e-7 or abs(df) > 150.0:
                    break
                step_a = max(-600.0, min(600.0, -fc * (ac - ap) / df))
                a_new = max(min_a3_km, min(max_a3_km, ac + step_a))
                if abs(a_new - ac) <= 0.01:
                    break
                res_new = _eval_tail_for_a3(a_new, step_s=coarse_step, refine_mv4=False, with_trim=with_trim)
                if res_new is None:
                    break
                f_new = res_new[2]
                if abs(f_new) < best_abs:
                    best_abs, best_a = abs(f_new), a_new
                ap, fp, ac, fc = ac, fc, a_new, f_new

        final_quad = _eval_tail_for_a3(best_a, step_s=final_step_s, refine_mv4=True, with_trim=with_trim)
        if final_quad is None:
            raise ValueError("标准转移 NA 连续推力尾段高精度复算失败。")
        c3_out, c4_out, err_out, ctrim_out = final_quad

        if abs(err_out) > 0.005:
            a_p, f_p = best_a, err_out
            probe_fine = 10.0 if (best_a + 10.0 <= max_a3_km) else -10.0
            quad_p = _eval_tail_for_a3(best_a + probe_fine, step_s=final_step_s, refine_mv4=True, with_trim=with_trim)
            if quad_p is not None:
                a_c, f_c = best_a + probe_fine, quad_p[2]
                if abs(f_c) < abs(err_out):
                    best_a, c3_out, c4_out, err_out, ctrim_out = a_c, quad_p[0], quad_p[1], f_c, quad_p[3]
                for _ in range(3):
                    if abs(err_out) <= 0.004 or abs(f_c - f_p) <= 1.0e-7:
                        break
                    step_a = max(-120.0, min(120.0, -f_c * (a_c - a_p) / (f_c - f_p)))
                    a_n = max(min_a3_km, min(max_a3_km, a_c + step_a))
                    quad_n = _eval_tail_for_a3(a_n, step_s=final_step_s, refine_mv4=True, with_trim=with_trim)
                    if quad_n is None:
                        break
                    f_n = quad_n[2]
                    if abs(f_n) < abs(err_out):
                        best_a, c3_out, c4_out, err_out, ctrim_out = a_n, quad_n[0], quad_n[1], f_n, quad_n[3]
                    a_p, f_p, a_c, f_c = a_c, f_c, a_n, f_n
        return best_a, c3_out, c4_out, err_out, ctrim_out

    # Step 3 & 4: Solve NA tail; if equatorial trim enabled & residual e > threshold, re-close NA+1Trim
    best_a3, c3_f, c4_f, err_f, c_trim_f = _run_a3_secant(base_a3_km, with_trim=False)
    if equatorial_trim_eligible and float(c4_f["post_e"]) > trim_e_threshold:
        try:
            best_a3_t, c3_t, c4_t, err_t, c_trim_t = _run_a3_secant(best_a3, with_trim=True)
            if c_trim_t is not None and float(c_trim_t["post_e"]) < float(c4_f["post_e"]):
                best_a3, c3_f, c4_f, err_f, c_trim_f = best_a3_t, c3_t, c4_t, err_t, c_trim_t
        except Exception:
            pass

    param3 = _parameter_from_candidate(
        config,
        burn3,
        c3_f,
        best_a3,
        nom_start3_s,
        burn3_seed_yaw_deg,
        mode="standard_phasing",
        objective_formula="penultimate_post_a_longitude_closure",
        apsis_offset_min=offset3_min,
    )
    param4 = _parameter_from_candidate(
        config,
        burn4,
        c4_f,
        float(config["target"]["a_km"]),
        float(c4_f["burn_start_s"]),
        float(burn4.alpha_deg),
        mode="standard_terminal_apogee",
        objective_formula="terminal_apogee_circularization_i_e_closure",
        apsis_offset_min=float(c4_f.get("mv4_offset_min", 0.0)),
    )
    parameters = front_params + [param3, param4]
    if c_trim_f is not None:
        trim_idx = last_idx + 1
        trim_param = ContinuousThrustManeuverParameter(
            maneuver_index=trim_idx,
            flight_revolution=int(burn4.flight_revolution) + 1,
            position_label="赤道面修圆",
            initial_burn_start_min=float(c_trim_f["burn_start_s"]) / 60.0,
            initial_yaw_angle_deg=0.0,
            burn_start_min=float(c_trim_f["burn_start_s"]) / 60.0,
            settle_end_min=float(c_trim_f["settle_end_s"]) / 60.0,
            cutoff_min=float(c_trim_f["cutoff_s"]) / 60.0,
            yaw_angle_deg=0.0,
            ignition_longitude_deg_e=float(c_trim_f["ignition_longitude_deg_e"]),
            cutoff_longitude_deg_e=float(c_trim_f["cutoff_longitude_deg_e"]),
            delta_v_mps=float(c_trim_f["delta_v_mps"]),
            target_post_a_km=float(config["target"]["a_km"]),
            total_burn_time_min=float(c_trim_f["total_burn_time_s"]) / 60.0,
            settle_duration_min=float(c_trim_f["settle_duration_s"]) / 60.0,
            orbit_control_duration_min=float(c_trim_f["orbit_control_duration_s"]) / 60.0,
            propellant_kg=float(c_trim_f["propellant_kg"]),
            future_apogee_raise_propellant_kg=0.0,
            future_perigee_lower_propellant_kg=0.0,
            trim_propellant_kg=float(c_trim_f["propellant_kg"]),
            objective_delta_g_kg=float(c_trim_f["propellant_kg"]),
            objective_formula="equatorial_trim_circularization",
            post_a_km=float(c_trim_f["post_a_km"]),
            post_e=float(c_trim_f["post_e"]),
            post_i_deg=float(c_trim_f["post_i_deg"]),
            post_mass_kg=float(c_trim_f["post_mass_kg"]),
            duration_ok=bool(c_trim_f["duration_ok"]),
            longitude_ok=bool(c_trim_f["longitude_ok"]),
            search_evaluations=1,
            optimization_mode="equatorial_trim",
            post_raan_deg=float(c_trim_f.get("post_raan_deg", 0.0)),
            apsis_offset_min=0.0,
            attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED,
            inertial_thrust_unit_j2000=list(c_trim_f["inertial_thrust_unit_j2000"]),
        )
        parameters.append(trim_param)

    hc = evaluate_continuous_hard_constraints(config, parameters, mission_mode=resolved_mode)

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
        selected_q_sequence=[int(v) for v in q_seq],
        optimization_scope=str(optimization_scope or "single_q"),
        mission_mode=resolved_mode,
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
    resolved_mode = resolve_mission_mode(cfg)
    if not is_standard_mode(resolved_mode):
        resolved_mode = MISSION_MODE_STANDARD_4BURN
    cfg["planner"]["mission_mode"] = resolved_mode

    mode_norm = str(optimize_mode or "auto").strip().lower()
    explicit_q = parse_q_sequence(q_sequence) if q_sequence not in (None, "", []) else []

    is_user_pattern = str(cfg["apsis"].get("pattern_mode", "auto")) == "user"
    cfg_q_aa = [int(v) for v in cfg["hard_constraint_planner"].get("q_AA_user", [])]
    config_user_q = (
        list(cfg_q_aa)
        if (
            is_user_pattern
            and ((resolved_mode == MISSION_MODE_STANDARD_4BURN and len(cfg_q_aa) == 3) or (resolved_mode == MISSION_MODE_STANDARD_NA and 1 <= len(cfg_q_aa) <= 7))
        )
        else []
    )

    use_single_mode = (
        bool(explicit_q)
        or mode_norm in ("single_plan", "user_q")
        or (mode_norm == "auto" and bool(config_user_q))
    )

    if use_single_mode:
        target_q = explicit_q or config_user_q
        if mode_norm == "single_plan" and not explicit_q and plan_result is not None and len(plan_result.burns) >= 2:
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
            user_cfg = apply_user_q_sequence_override(cfg, target_q, mission_mode=resolved_mode)
            min_b = len(target_q) + 1
            selected_plan = None
            if plan_result is not None:
                if list(_standard_q_sequence(plan_result)) == target_q and len(plan_result.burns) == min_b:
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
                            selected_plan = _plan_result_from_q_entry(user_cfg, entry, plan_result, min_burns=min_b)
                            if selected_plan is not None:
                                break
            if selected_plan is None:
                if progress_callback is not None:
                    progress_callback(1, 3, f"正在生成标准转移 NA 指定 q 序列 {target_q} 脉冲初值...")
                selected_plan = plan_standard_4burn_pulse(user_cfg, actual_count=min_b)
                target_q = list(_standard_q_sequence(selected_plan))

        if progress_callback is not None:
            progress_callback(2, 3, f"正在执行标准转移 NA 指定 q 序列 {target_q} 连续推力高精度优化...")
        opt_res = optimize_standard_4burn_continuous_chain(
            selected_plan,
            include_orbit_history=True,
            optimization_scope=scope,
        )
        hc = evaluate_continuous_hard_constraints(
            selected_plan.config,
            opt_res.parameters,
            mission_mode=resolved_mode,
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
            mission_mode=resolved_mode,
        )
        return selected_plan, opt_res

    # Mode A: Global optimal across all continuous-eligible q sequences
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
            if not (1 <= len(q_seq) <= 7) or q_key in seen_q:
                continue
            cand_plan = _plan_result_from_q_entry(cfg, entry, plan_result, min_burns=len(q_seq) + 1)
            if cand_plan is not None:
                seen_q.add(q_key)
                candidates.append((q_seq, cand_plan))

    if not candidates:
        if progress_callback is not None:
            progress_callback(1, 5, "正在扫描标准转移 NA 全部可行 q 序列脉冲初值...")
        q_entries = find_standard_4burn_feasible_q_sequences(cfg, include_burns=True)
        for entry in q_entries:
            q_seq = [int(v) for v in entry.get("q_sequence", [])]
            q_key = tuple(q_seq)
            if not (1 <= len(q_seq) <= 7) or q_key in seen_q:
                continue
            cand_plan = _plan_result_from_q_entry(cfg, entry, plan_result, min_burns=len(q_seq) + 1)
            if cand_plan is not None:
                seen_q.add(q_key)
                candidates.append((q_seq, cand_plan))

    if plan_result is not None and len(plan_result.burns) >= 2:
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
            if (plan_result is not None and len(plan_result.burns) >= 2)
            else plan_standard_4burn_pulse(cfg)
        )
        base_q = list(_standard_q_sequence(fallback_plan))
        candidates = [(base_q, fallback_plan)]

    return run_global_q_competition(
        cfg,
        candidates,
        optimize_standard_4burn_continuous_chain,
        mission_mode=resolved_mode,
        max_candidates=max_candidates,
        progress_callback=progress_callback,
    )
