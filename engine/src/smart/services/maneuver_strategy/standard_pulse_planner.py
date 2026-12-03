"""Standard transfer 4-burn (4A: A,A,A,A) hard-constrained pulse maneuver planner."""

from __future__ import annotations

import copy
from dataclasses import asdict
from datetime import timedelta
from itertools import product
import math
from typing import Any

import numpy as np

from .config import (
    MISSION_MODE_STANDARD_4BURN,
    MISSION_MODE_STANDARD_NA,
    _burn_longitude_window,
    _first_post_a_control_km,
    _linear_range_excess,
    _per_burn_apsis_offset_min,
    _terminal_raan_constraint,
    _terminal_raan_delta_constraint,
    is_standard_mode,
    normalize_design_maneuver_strategy_payload,
    resolve_mission_mode,
    resolve_standard_burn_count,
)
from .constants import BEIJING_OFFSET
from .constraints import pulse_raan_eligibility_margin_deg
from .models import DesignManeuverBurn, DesignManeuverResult
from .propagator import (
    _build_checks,
    _burn_time_for_delta_v,
    _cached_t0_and_gmst,
    _find_initial_burn_event,
    _in_window,
    _initial_raan_deg,
    _initial_state_km,
    _local_horizontal_direction,
    _longitude_deg,
    _orbit_period_min,
    _propagate_state_to_elapsed,
    _require_j2_enabled,
    _rv_to_coe,
    _uniform_spread,
    _window_distance,
    _wrap180,
)
from .pulse_common import (
    _v51_apogee_to_fixed_a_i,
    _v51_apogee_to_rp_i,
    _v51_apogee_to_rp_i_failure_message,
    _v51_build_feasible_q_sequences,
    _v51_burn_lon_grid,
    _v51_feasibility_violations,
    _v51_is_feasible,
    _v51_next_apsis_cached,
    _v51_optimize_front_alpha,
    _v51_phase_chain_rp_for_step,
    _v51_q_aa_candidates,
    _v51_rank_record,
    _v51_rp_from_x,
    _v51_template_points,
    _v51_unique_record_summaries,
    _v51_validate_fixed_rp,
    _v51_variable_bounds,
)


def _find_near_apsis_equatorial_node(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    *,
    min_elapsed_s: float,
    max_offset_min: float = 45.0,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Locate the equatorial crossing (z = 0) nearest to apogee within ±max_offset_min."""
    z0 = float(r[2])
    vz0 = float(v[2])
    if abs(z0) <= 1.0e-3:
        return elapsed_s, r, v
    if abs(vz0) <= 1.0e-9:
        return None
    max_dt_s = float(max_offset_min) * 60.0
    dt_est = max(-max_dt_s, min(max_dt_s, -z0 / vz0))
    if abs(dt_est) < 5.0:
        dt_est = -60.0 if z0 * vz0 > 0.0 else 60.0

    def _eval_z(dt_s: float) -> tuple[float, float, np.ndarray, np.ndarray]:
        t_cand = max(float(min_elapsed_s), float(elapsed_s) + float(dt_s))
        rr, vv = _propagate_state_to_elapsed(config, r, v, elapsed_s, t_cand)
        return float(rr[2]), t_cand, rr, vv

    dt_a, za = 0.0, z0
    dt_b = dt_est
    zb, t_b, r_b, v_b = _eval_z(dt_b)
    if abs(zb) <= 1.0e-3:
        return t_b, r_b, v_b
    for _ in range(8):
        if abs(zb - za) <= 1.0e-12:
            break
        dt_c = dt_b - zb * (dt_b - dt_a) / (zb - za)
        dt_c = max(-max_dt_s, min(max_dt_s, dt_c))
        if abs(dt_c - dt_b) <= 0.05:
            break
        zc, t_c, r_c, v_c = _eval_z(dt_c)
        dt_a, za = dt_b, zb
        dt_b, zb, t_b, r_b, v_b = dt_c, zc, t_c, r_c, v_c
        if abs(zb) <= 1.0e-3:
            break
    if abs(zb) < abs(z0) and abs(zb) <= 2.0:
        return t_b, r_b, v_b
    return None


def _standard_4burn_simulate_candidate(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    x: np.ndarray,
    q_aa: tuple[int, ...],
    front_alpha_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], float, int, int], tuple[float, float]] | None = None,
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
    burn_offsets_min: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Propagate a 4-apogee (A,A,A,A) pulse candidate with 3 front apogee burns + 1 terminal apogee burn."""
    _require_j2_enabled(config)
    if front_alpha_cache is None:
        front_alpha_cache = {}
    if apsis_cache is None:
        apsis_cache = {}
    n_front = len(q_aa)
    n_term = n_front + 1
    rp_list = _v51_rp_from_x(config, n_front, fixed_rp, variable_indices, x)
    rp_map = {idx + 1: float(val) for idx, val in enumerate(rp_list)}
    mu = float(config["earth"]["mu_km3_s2"])
    a_target = float(config["target"]["a_km"])
    i_target = float(config["target"]["i_deg"])
    target_lon = float(config["target"]["lon_degE"])
    t0, _ = _cached_t0_and_gmst(str(config["initial"]["t0_epoch"]))
    mass_kg = float(config["initial"]["m0_kg"])
    duration_limit = float(config["burn_limit"]["max_total_burn_time_min"])

    first_elapsed, first_r, first_v, _first_lon = first
    elapsed_s = float(first_elapsed)
    r = np.asarray(first_r, dtype=float)
    v = np.asarray(first_v, dtype=float)

    def _burn_offset(idx: int) -> float:
        if burn_offsets_min is not None and idx in burn_offsets_min:
            return float(burn_offsets_min[idx])
        return _per_burn_apsis_offset_min(config, idx)

    first_offset_min = _burn_offset(1)
    if abs(first_offset_min) > 1.0e-9:
        target_first_s = max(0.0, elapsed_s + first_offset_min * 60.0)
        r, v = _propagate_state_to_elapsed(config, r, v, elapsed_s, target_first_s)
        elapsed_s = target_first_s
    lon_deg = _longitude_deg(config, r, elapsed_s)
    prev_pre_apsis = first_offset_min < -1.0e-6

    burns: list[DesignManeuverBurn] = []
    flight_rev = 0
    total_dv = 0.0
    total_prop = 0.0
    max_burn_time = 0.0
    raw_lon_excess = 0.0
    plan_lon_excess = 0.0
    a_cur, e_cur, i_cur, *_ = _rv_to_coe(r, v, mu=mu)

    for burn_idx in range(1, n_front + 1):
        rp_next = float(rp_map[burn_idx])
        dv_mps, alpha_deg = _v51_optimize_front_alpha(
            config,
            r,
            v,
            elapsed_s,
            rp_next,
            int(q_aa[burn_idx - 1]),
            burn_idx,
            front_alpha_cache,
            apsis_cache,
        )
        if not math.isfinite(dv_mps) or dv_mps <= 0.0:
            return {"success": False, "reason": f"MV{burn_idx} front solve infeasible", "q_aa": q_aa, "q_ap": 0}
        u_dir = _local_horizontal_direction(r, alpha_deg)
        v_post = v + (dv_mps / 1000.0) * u_dir
        a_post, e_post, i_post, raan_post, *_ = _rv_to_coe(r, v_post, mu=mu)
        if a_post <= 0.0 or e_post >= 0.999:
            return {"success": False, "reason": f"MV{burn_idx} post-burn orbit unbound", "q_aa": q_aa, "q_ap": 0}
        bt = _burn_time_for_delta_v(config, mass_kg, dv_mps)
        burn_time_min = float(bt['total_burn_time_min'])
        prop_kg = float(bt['propellant_kg'])
        post_mass = max(1.0, mass_kg - prop_kg)
        raw_win = _burn_longitude_window(config, burn_idx, kind="raw")
        plan_win = _burn_longitude_window(config, burn_idx, kind="planning")
        raw_lon_excess += _window_distance(lon_deg, raw_win)
        plan_lon_excess += _window_distance(lon_deg, plan_win)
        max_burn_time = max(max_burn_time, burn_time_min)
        total_dv += dv_mps
        total_prop += prop_kg

        burns.append(
            DesignManeuverBurn(
                index=burn_idx,
                burn_type="front_apogee",
                apsis="A",
                elapsed_min=elapsed_s / 60.0,
                beijing_time=(t0 + timedelta(seconds=elapsed_s) + BEIJING_OFFSET).strftime("%Y-%m-%d %H:%M:%S"),
                longitude_deg_e=lon_deg,
                delta_v_mps=dv_mps,
                alpha_deg=alpha_deg,
                target_post_a_km=a_post,
                total_burn_time_min=burn_time_min,
                propellant_kg=prop_kg,
                post_a_km=a_post,
                post_e=e_post,
                post_i_deg=math.degrees(i_post),
                duration_ok=burn_time_min <= duration_limit + 1.0e-9,
                longitude_ok=_in_window(lon_deg, plan_win),
                flight_revolution=flight_rev,
                position_label="远地点",
                orbit_period_min=_orbit_period_min(config, a_post),
                post_mass_kg=post_mass,
                semi_major_axis_control_km=a_post - a_cur,
                post_raan_deg=math.degrees(raan_post) % 360.0,
                apsis_offset_min=first_offset_min if burn_idx == 1 else _burn_offset(burn_idx),
            )
        )
        mass_kg = post_mass
        v = v_post
        a_cur, e_cur, i_cur = a_post, e_post, i_post

        # Propagate to next apogee (MV2, MV3, or MV4)
        q_step = int(q_aa[burn_idx - 1])
        flight_rev += q_step
        apsis_q_step = q_step + (1 if prev_pre_apsis else 0)
        elapsed_s, r, v = _v51_next_apsis_cached(config, r, v, elapsed_s, "A", apsis_q_step, apsis_cache)
        next_idx = burn_idx + 1
        next_offset_min = _burn_offset(next_idx)
        if abs(next_offset_min) > 1.0e-9:
            target_next_s = max(elapsed_s + next_offset_min * 60.0, burns[-1].elapsed_min * 60.0 + 60.0)
            r, v = _propagate_state_to_elapsed(config, r, v, elapsed_s, target_next_s)
            elapsed_s = target_next_s
        prev_pre_apsis = next_offset_min < -1.0e-6
        lon_deg = _longitude_deg(config, r, elapsed_s)

    # Terminal apogee burn (MV_{n_term}) -> circularize at target a_km and close target i_deg
    # If target inclination is below geocentric latitude at exact apogee (e.g., equatorial GEO i=0
    # after J2 apsidal drift), shift terminal burn to the nearby equatorial node so i_target is reachable.
    mv4_offset_min = _burn_offset(n_term)
    r_norm4 = float(np.linalg.norm(r))
    lat4_abs_deg = abs(math.degrees(math.asin(float(np.clip(r[2] / max(r_norm4, 1.0e-9), -1.0, 1.0)))))
    if i_target < lat4_abs_deg - 1.0e-4 and abs(mv4_offset_min) <= 1.0e-9:
        trim_enabled = bool(config.get("standard_transfer", {}).get("allow_equatorial_trim_burn", False))
        node_state = _find_near_apsis_equatorial_node(
            config,
            r,
            v,
            elapsed_s,
            min_elapsed_s=burns[-1].elapsed_min * 60.0 + 60.0,
            max_offset_min=150.0 if trim_enabled else 45.0,
        )
        if node_state is not None:
            node_elapsed_s, node_r, node_v = node_state
            mv4_offset_min = (node_elapsed_s - elapsed_s) / 60.0
            elapsed_s, r, v = node_elapsed_s, node_r, node_v
            lon_deg = _longitude_deg(config, r, elapsed_s)

    term = _v51_apogee_to_fixed_a_i(config, r, v, a_target, i_target, allow_min_i_clamp=True)
    if term is None:
        return {"success": False, "reason": f"MV{n_term} terminal apogee solve infeasible", "q_aa": q_aa, "q_ap": 0}
    dv4 = float(term["dv_mps"])
    alpha4 = float(term["alpha_deg"])
    v_post4 = np.asarray(term["v_plus"], dtype=float) if "v_plus" in term else (v + (dv4 / 1000.0) * _local_horizontal_direction(r, alpha4))
    a4, e4, i4, raan4, *_ = _rv_to_coe(r, v_post4, mu=mu)
    bt4 = _burn_time_for_delta_v(config, mass_kg, dv4)
    burn_time4 = float(bt4['total_burn_time_min'])
    prop4 = float(bt4['propellant_kg'])
    post_mass4 = max(1.0, mass_kg - prop4)
    raw_win4 = _burn_longitude_window(config, n_term, kind="raw")
    plan_win4 = _burn_longitude_window(config, n_term, kind="planning")
    raw_lon_excess += _window_distance(lon_deg, raw_win4)
    plan_lon_excess += _window_distance(lon_deg, plan_win4)
    max_burn_time = max(max_burn_time, burn_time4)
    total_dv += dv4
    total_prop += prop4

    burns.append(
        DesignManeuverBurn(
            index=n_term,
            burn_type="terminal_apogee",
            apsis="A",
            elapsed_min=elapsed_s / 60.0,
            beijing_time=(t0 + timedelta(seconds=elapsed_s) + BEIJING_OFFSET).strftime("%Y-%m-%d %H:%M:%S"),
            longitude_deg_e=lon_deg,
            delta_v_mps=dv4,
            alpha_deg=alpha4,
            target_post_a_km=a_target,
            total_burn_time_min=burn_time4,
            propellant_kg=prop4,
            post_a_km=a4,
            post_e=e4,
            post_i_deg=math.degrees(i4),
            duration_ok=burn_time4 <= duration_limit + 1.0e-9,
            longitude_ok=_in_window(lon_deg, plan_win4),
            flight_revolution=flight_rev,
            position_label="远地点",
            orbit_period_min=_orbit_period_min(config, a4),
            post_mass_kg=post_mass4,
            semi_major_axis_control_km=a4 - a_cur,
            post_raan_deg=math.degrees(raan4) % 360.0,
            apsis_offset_min=mv4_offset_min,
        )
    )

    lon_err_deg = abs(_wrap180(lon_deg - target_lon))
    signed_lon_err_deg = _wrap180(lon_deg - target_lon)
    terminal_raan_deg = math.degrees(raan4) % 360.0
    terminal_raan_delta_deg = _wrap180(terminal_raan_deg - _initial_raan_deg(config))
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    raan_excess_deg = _window_distance(terminal_raan_deg, raan_window) if raan_enabled else 0.0
    raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
    raan_delta_excess_deg = (
        _linear_range_excess(terminal_raan_delta_deg, raan_delta_window) if raan_delta_enabled else 0.0
    )
    std_e_tol = max(
        float(config["terminal_tolerance"]["e"]),
        float(config["continuous_thrust_optimizer"].get("standard_terminal_e_tolerance", 5.0e-3)),
    )
    e_excess_for_tol = max(0.0, float(e4) - std_e_tol)

    return {
        "success": True,
        "q_aa": tuple(int(v) for v in q_aa),
        "q_ap": None,
        "q_sequence": [int(v) for v in q_aa],
        "x": np.asarray(x, dtype=float),
        "rp_map": rp_map,
        "burns": burns,
        "total_dv_mps": float(total_dv),
        "propellant_kg": float(total_prop),
        "max_burn_time_min": float(max_burn_time),
        "raw_lon_excess_deg": float(raw_lon_excess),
        "plan_lon_excess_deg": float(plan_lon_excess),
        "lon_error_deg": float(lon_err_deg),
        "signed_lon_error_deg": float(signed_lon_err_deg),
        "terminal_a_err_km": abs(a4 - a_target),
        "terminal_e": float(e4),
        "terminal_i_err_deg": abs(math.degrees(i4) - i_target),
        "terminal_raan_deg": float(terminal_raan_deg),
        "terminal_raan_delta_deg": float(terminal_raan_delta_deg),
        "apsis_offsets_min": dict(burn_offsets_min or {}),
        "terminal": {
            "max_raw_window_excess_deg": float(raw_lon_excess),
            "max_planning_window_excess_deg": float(plan_lon_excess),
            "max_total_burn_min": float(max_burn_time),
            "lon_error_deg": float(signed_lon_err_deg),
            "a_error_km": float(a4 - a_target),
            "e_error": float(e_excess_for_tol),
            "i_error_deg": float(math.degrees(i4) - i_target),
            "raan_deg": float(terminal_raan_deg),
            "raan_delta_deg": float(terminal_raan_delta_deg),
            "raan_excess_deg": float(raan_excess_deg),
            "raan_delta_excess_deg": float(raan_delta_excess_deg),
            "total_propellant_kg": float(total_prop),
            "total_dv_mps": float(total_dv),
        },
    }


def _standard_4burn_phase_chain_starts(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    bounds: list[tuple[float, float]],
    q_aa: tuple[int, ...],
    limit: int = 3,
) -> list[np.ndarray]:
    """Analytically generate balanced [rp1, rp2, rp3] seeds landing MV2/MV3 inside their
    longitude windows and MV4 near target.lon_degE."""
    if len(q_aa) != 3 or not variable_indices:
        return []
    _elapsed, first_r, _first_v, first_lon = first
    apogee_radius = float(np.linalg.norm(first_r))
    rp0 = float(config["initial"]["a_km"]) * (1.0 - float(config["initial"]["e"]))
    target_rp = float(config["target"]["a_km"]) * (1.0 - float(config["target"]["e"]))
    span = max(1.0, target_rp - rp0)
    pref_fracs = (0.10, 0.28, 0.56)
    pref_rp = [rp0 + f * span for f in pref_fracs]
    duration_limit = float(config["burn_limit"]["max_total_burn_time_min"])
    m0_kg = float(config["initial"]["m0_kg"])
    i0_deg = float(config["initial"]["i_deg"])
    i_tgt_deg = float(config["target"]["i_deg"])
    di_per_burn_rad = math.radians(abs(i0_deg - i_tgt_deg) / 4.0)

    def _est_burn_durations_ok(rp1_v: float, rp2_v: float, rp3_v: float) -> tuple[float, float]:
        """Fast vis-viva + Tsiolkovsky duration estimate for 4 apogee burns."""
        rps = (rp0, rp1_v, rp2_v, rp3_v, target_rp)
        m_cur = m0_kg
        max_dur = 0.0
        excess = 0.0
        for k in range(4):
            a_pre = 0.5 * (apogee_radius + rps[k])
            a_post = 0.5 * (apogee_radius + rps[k + 1])
            v_pre = math.sqrt(max(1.0e-9, mu * (2.0 / apogee_radius - 1.0 / a_pre)))
            v_post = math.sqrt(max(1.0e-9, mu * (2.0 / apogee_radius - 1.0 / a_post)))
            dv_mps = math.sqrt(max(0.0, v_pre * v_pre + v_post * v_post - 2.0 * v_pre * v_post * math.cos(di_per_burn_rad))) * 1000.0
            bt = _burn_time_for_delta_v(config, m_cur, dv_mps)
            dur = float(bt["total_burn_time_min"])
            m_cur = max(1.0, m_cur - float(bt["propellant_kg"]))
            if dur > max_dur:
                max_dur = dur
            if dur > duration_limit - 3.0:
                excess += (dur - (duration_limit - 3.0)) ** 2
        return max_dur, excess

    grid2 = _v51_burn_lon_grid(config, 2, 17)
    grid3 = _v51_burn_lon_grid(config, 3, 17)
    win2 = _burn_longitude_window(config, 2, kind="planning")
    win3 = _burn_longitude_window(config, 3, kind="planning")
    target_lon = float(config["target"]["lon_degE"]) % 360.0

    mu = float(config["earth"]["mu_km3_s2"])
    earth_rot_deg_per_min = math.degrees(float(config["earth"]["omega_e_rad_s"]) * 60.0)
    if 1 in fixed_rp:
        rp1_fixed = float(fixed_rp[1])
        a1 = 0.5 * (apogee_radius + rp1_fixed)
        t1_min = 2.0 * math.pi * math.sqrt(max(1.0, a1**3 / mu)) / 60.0
        lon2_grid = [(first_lon - earth_rot_deg_per_min * float(q_aa[0]) * t1_min) % 360.0]
        rp1_by_lon2: list[float | None] = [rp1_fixed]
    else:
        lon2_grid = grid2
        rp1_by_lon2 = [
            _v51_phase_chain_rp_for_step(
                config, first_lon, lon2, int(q_aa[0]), apogee_radius, preferred_rp_km=pref_rp[0]
            )
            for lon2 in lon2_grid
        ]

    rp2_by_lons = [
        [
            _v51_phase_chain_rp_for_step(
                config, lon2, lon3, int(q_aa[1]), apogee_radius, preferred_rp_km=pref_rp[1]
            )
            for lon3 in grid3
        ]
        for lon2 in lon2_grid
    ]
    rp3_by_lon3 = [
        _v51_phase_chain_rp_for_step(
            config, lon3, target_lon, int(q_aa[2]), apogee_radius, preferred_rp_km=pref_rp[2]
        )
        for lon3 in grid3
    ]

    scored: list[tuple[float, np.ndarray]] = []
    for i2, lon2 in enumerate(lon2_grid):
        rp1 = rp1_by_lon2[i2]
        if rp1 is None:
            continue
        for i3, lon3 in enumerate(grid3):
            rp2 = rp2_by_lons[i2][i3]
            rp3 = rp3_by_lon3[i3]
            if rp2 is None or rp3 is None:
                continue
            full = [rp1, rp2, rp3]
            for idx_fix, val_fix in fixed_rp.items():
                full[idx_fix - 1] = val_fix
            if not (rp0 + 100.0 < full[0] < full[1] - 200.0 and full[1] < full[2] - 200.0 and full[2] < target_rp - 200.0):
                continue
            x = np.asarray([full[idx - 1] for idx in variable_indices], dtype=float)
            if any(float(val) < lo - 1.0e-6 or float(val) > hi + 1.0e-6 for val, (lo, hi) in zip(x, bounds)):
                continue
            fracs = [(val - rp0) / span for val in full]
            frac_pen = sum((val - tgt) ** 2 for val, tgt in zip(fracs, pref_fracs))
            _est_max_dur, dur_pen = _est_burn_durations_ok(full[0], full[1], full[2])
            win_pen = (_window_distance(lon2, win2) ** 2 + _window_distance(lon3, win3) ** 2) / 1.0e4
            scored.append((10.0 * dur_pen + frac_pen + win_pen, x))

    scored.sort(key=lambda item: item[0])
    out: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    for _sc, x in scored:
        key = tuple(int(round(float(v) / 250.0)) for v in x)
        if key in seen:
            continue
        seen.add(key)
        out.append(x)
        if len(out) >= limit:
            break
    return out


def _standard_4burn_optimize_sequence(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    bounds: list[tuple[float, float]],
    starts: list[np.ndarray],
    q_aa: tuple[int, ...],
    front_alpha_cache: dict[Any, Any] | None = None,
    apsis_cache: dict[Any, Any] | None = None,
    ignore_terminal_i: bool = False,
    ignore_raan: bool = False,
) -> list[dict[str, Any]]:
    """Optimize [rp1, rp2, rp3] for a given 3-item q_aa sequence to close MV4 longitude."""
    records: list[dict[str, Any]] = []
    if not variable_indices:
        rec = _standard_4burn_simulate_candidate(
            config,
            first=first,
            fixed_rp=fixed_rp,
            variable_indices=variable_indices,
            x=np.zeros(0, dtype=float),
            q_aa=q_aa,
            front_alpha_cache=front_alpha_cache,
            apsis_cache=apsis_cache,
        )
        records.append(rec)
        return records

    phase_starts = _standard_4burn_phase_chain_starts(
        config,
        first=first,
        fixed_rp=fixed_rp,
        variable_indices=variable_indices,
        bounds=bounds,
        q_aa=q_aa,
        limit=3,
    )
    eval_starts = phase_starts + list(starts[:2]) if phase_starts else list(starts)
    for x0 in eval_starts:
        rec = _standard_4burn_simulate_candidate(
            config,
            first=first,
            fixed_rp=fixed_rp,
            variable_indices=variable_indices,
            x=x0,
            q_aa=q_aa,
            front_alpha_cache=front_alpha_cache,
            apsis_cache=apsis_cache,
        )
        if rec.get("success"):
            records.append(rec)

    if not records:
        return records

    # Refine last variable (rp3) around best template starts via coarse sweep + secant root finding
    records.sort(key=lambda r: _v51_rank_record(config, r))
    last_var_pos = len(variable_indices) - 1
    lo_last, hi_last = bounds[last_var_pos]
    top_seeds = records[: min(3, len(records))]

    for seed in top_seeds:
        base_x = np.asarray(seed["x"], dtype=float).copy()
        # Ensure monotonicity ordering with previous variable if applicable
        low_eff = lo_last
        if last_var_pos > 0:
            low_eff = max(low_eff, float(base_x[last_var_pos - 1]) + 200.0)
        if hi_last <= low_eff + 50.0:
            continue

        grid_vals = np.linspace(low_eff, hi_last, 15)
        grid_evals: list[tuple[float, dict[str, Any]]] = []
        for val in grid_vals:
            x_try = base_x.copy()
            x_try[last_var_pos] = float(val)
            rec_try = _standard_4burn_simulate_candidate(
                config,
                first=first,
                fixed_rp=fixed_rp,
                variable_indices=variable_indices,
                x=x_try,
                q_aa=q_aa,
                front_alpha_cache=front_alpha_cache,
                apsis_cache=apsis_cache,
            )
            if rec_try.get("success"):
                records.append(rec_try)
                grid_evals.append((float(val), rec_try))

        # Bracket sign changes in signed_lon_error_deg (excluding 180-deg wrap jumps)
        for idx in range(len(grid_evals) - 1):
            v1, r1 = grid_evals[idx]
            v2, r2 = grid_evals[idx + 1]
            e1 = float(r1["signed_lon_error_deg"])
            e2 = float(r2["signed_lon_error_deg"])
            if abs(e2 - e1) > 150.0:
                continue
            if e1 * e2 <= 0.0:
                # Illinois / bisection-secant root polish on rp3
                a_v, b_v = v1, v2
                fa, fb = e1, e2
                for _ in range(10):
                    if abs(fb - fa) > 1.0e-9:
                        mid = b_v - fb * (b_v - a_v) / (fb - fa)
                        if not (min(a_v, b_v) < mid < max(a_v, b_v)):
                            mid = 0.5 * (a_v + b_v)
                    else:
                        mid = 0.5 * (a_v + b_v)
                    x_mid = base_x.copy()
                    x_mid[last_var_pos] = float(mid)
                    rec_mid = _standard_4burn_simulate_candidate(
                        config,
                        first=first,
                        fixed_rp=fixed_rp,
                        variable_indices=variable_indices,
                        x=x_mid,
                        q_aa=q_aa,
                        front_alpha_cache=front_alpha_cache,
                        apsis_cache=apsis_cache,
                    )
                    if not rec_mid.get("success"):
                        break
                    records.append(rec_mid)
                    fm = float(rec_mid["signed_lon_error_deg"])
                    if abs(fm) <= 0.005:
                        break
                    if fa * fm <= 0.0:
                        b_v, fb = mid, fm
                    else:
                        a_v, fa = mid, fm

    return records


def _standard_4burn_build_feasible_q_sequences(
    config: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    include_burns: bool = True,
) -> list[dict[str, Any]]:
    raan_margin = pulse_raan_eligibility_margin_deg(config)
    by_q: dict[tuple[int, ...], dict[str, Any]] = {}
    for rec in records:
        if not rec.get("success"):
            continue
        q_seq = tuple(int(v) for v in rec["q_aa"])
        prev = by_q.get(q_seq)
        if prev is None or _v51_rank_record(config, rec) < _v51_rank_record(config, prev):
            by_q[q_seq] = rec

    entries: list[dict[str, Any]] = []
    for q_seq, rec in by_q.items():
        strict_feasible = _v51_is_feasible(config, rec)
        continuous_eligible = strict_feasible or (
            raan_margin > 0.0 and _v51_is_feasible(config, rec, raan_margin_deg=raan_margin)
        )
        if not continuous_eligible:
            continue
        re_km = float(config["earth"]["Re_km"])
        rp_map = rec.get("rp_map", {})
        entry: dict[str, Any] = {
            "q_sequence": list(q_seq),
            "feasible": bool(strict_feasible),
            "pulse_feasible": bool(strict_feasible),
            "continuous_eligible": bool(continuous_eligible),
            "propellant_kg": float(rec["propellant_kg"]),
            "total_dv_mps": float(rec["total_dv_mps"]),
            "lon_error_deg": float(rec["lon_error_deg"]),
            "max_burn_duration_min": float(rec["max_burn_time_min"]),
            "terminal_raan_deg": float(rec["terminal_raan_deg"]),
            "terminal_raan_delta_deg": float(rec["terminal_raan_delta_deg"]),
            "hp_targets_km": {str(k): round(float(v) - re_km, 3) for k, v in sorted(rp_map.items())},
        }
        if include_burns:
            entry["burns"] = [asdict(burn) for burn in rec["burns"]]
        entries.append(entry)

    entries.sort(
        key=lambda e: (
            0 if e["feasible"] else 1,
            float(e["propellant_kg"]),
            float(e["lon_error_deg"]),
            tuple(e["q_sequence"]),
        )
    )
    return entries


def _standard_4burn_prepare_problem(
    config: dict[str, Any],
) -> tuple[
    tuple[float, np.ndarray, np.ndarray, float],
    dict[int, float],
    list[int],
    list[tuple[float, float]],
    list[np.ndarray],
    list[tuple[int, ...]],
]:
    earth = config["earth"]
    hard_cfg = config["hard_constraint_planner"]
    re_km = float(earth["Re_km"])
    resolved_mode = resolve_mission_mode(config)
    total_n = resolve_standard_burn_count(config, resolved_mode)
    front_count = max(1, total_n - 1)

    first_elapsed, first_r, first_v, first_lon = _find_initial_burn_event(config, *_initial_state_km(config), "A")
    first = (first_elapsed, first_r, first_v, first_lon)

    fixed_rp: dict[int, float] = {}
    for key, hp in hard_cfg.get("fixed_hp_targets_km", {}).items():
        index = int(key)
        if 1 <= index <= front_count:
            fixed_rp[index] = re_km + float(hp)
    manual_first_control = _first_post_a_control_km(config)
    if manual_first_control is not None:
        pre_a_first, *_ = _rv_to_coe(first_r, first_v, mu=float(earth["mu_km3_s2"]))
        target_post_a_first = pre_a_first + manual_first_control
        fixed_rp[1] = 2.0 * target_post_a_first - float(np.linalg.norm(first_r))
    _v51_validate_fixed_rp(config, fixed_rp, front_count)

    q_aa_user = [int(v) for v in hard_cfg.get("q_AA_user", [])]
    if str(config["apsis"].get("pattern_mode", "auto")) == "user" and len(q_aa_user) == front_count:
        q_aa_candidates = [tuple(max(1, v) for v in q_aa_user)]
    else:
        q_aa_candidates = _v51_q_aa_candidates(config, front_count)

    starts = _v51_template_points(config, front_count, fixed_rp)
    bounds = _v51_variable_bounds(config, front_count, fixed_rp)
    variable_indices = [idx for idx in range(1, front_count + 1) if idx not in fixed_rp]
    return first, fixed_rp, variable_indices, bounds, starts, q_aa_candidates


def find_standard_4burn_feasible_q_sequences(
    payload: dict[str, Any] | None,
    *,
    include_burns: bool = False,
) -> list[dict[str, Any]]:
    """Two-body full scan + J2 validation for standard transfer 4-apogee (A,A,A,A) q sequences."""
    source_config = copy.deepcopy(normalize_design_maneuver_strategy_payload(payload))
    cur_mode = resolve_mission_mode(source_config)
    if not is_standard_mode(cur_mode):
        cur_mode = MISSION_MODE_STANDARD_4BURN
    source_config["planner"]["mission_mode"] = cur_mode
    q_aa_user_for_count = [int(v) for v in source_config["hard_constraint_planner"].get("q_AA_user", [])]
    if str(source_config["apsis"].get("pattern_mode", "auto")) == "user" and q_aa_user_for_count:
        n_from_q = len(q_aa_user_for_count) + 1
        source_config["maneuver_count"]["user"] = n_from_q
        source_config["planner"]["maneuver_count_user"] = n_from_q
    source_config["apsis"]["pattern_mode"] = "auto"
    source_config["hard_constraint_planner"]["q_AA_user"] = []
    source_config["hard_constraint_planner"]["q_AP_user"] = None

    # Stage 1: Fast two-body full scan (ignore J2-dependent inclination/RAAN)
    tb_cfg = copy.deepcopy(source_config)
    tb_cfg["_q_sequence_search_two_body"] = True
    first_tb, fixed_rp, variable_indices, bounds, starts, all_q_aa = _standard_4burn_prepare_problem(tb_cfg)
    tb_alpha_cache: dict[Any, Any] = {}
    tb_apsis_cache: dict[Any, Any] = {}

    passed_q_aa: list[tuple[int, ...]] = []
    for q_aa in all_q_aa:
        recs = _standard_4burn_optimize_sequence(
            tb_cfg,
            first=first_tb,
            fixed_rp=fixed_rp,
            variable_indices=variable_indices,
            bounds=bounds,
            starts=starts[:3],
            q_aa=q_aa,
            front_alpha_cache=tb_alpha_cache,
            apsis_cache=tb_apsis_cache,
            ignore_terminal_i=True,
            ignore_raan=True,
        )
        if any(
            r.get("success") and _v51_is_feasible(tb_cfg, r, ignore_terminal_i=True, ignore_raan=True)
            for r in recs
        ):
            passed_q_aa.append(q_aa)

    # Fallback: if two-body filtered everything, validate full q set in J2
    j2_q_list = passed_q_aa if passed_q_aa else all_q_aa

    # Stage 2: Full J2 validation
    first_j2, fixed_rp_j2, var_idx_j2, bounds_j2, starts_j2, _ = _standard_4burn_prepare_problem(source_config)
    j2_alpha_cache: dict[Any, Any] = {}
    j2_apsis_cache: dict[Any, Any] = {}
    j2_records: list[dict[str, Any]] = []
    for q_aa in j2_q_list:
        j2_records.extend(
            _standard_4burn_optimize_sequence(
                source_config,
                first=first_j2,
                fixed_rp=fixed_rp_j2,
                variable_indices=var_idx_j2,
                bounds=bounds_j2,
                starts=starts_j2,
                q_aa=q_aa,
                front_alpha_cache=j2_alpha_cache,
                apsis_cache=j2_apsis_cache,
            )
        )
    return _standard_4burn_build_feasible_q_sequences(source_config, j2_records, include_burns=include_burns)


def plan_standard_4burn_pulse(
    config: dict[str, Any],
    *,
    orbit_type: str = "standard_transfer",
    dv_total_est: float = 0.0,
    design_dv: float = 350.0,
    recommended_count: int = 4,
    actual_count: int = 4,
    user_count: int = 0,
    warnings: list[str] | None = None,
    feasibility_only: bool = False,
) -> DesignManeuverResult:
    """Hard-constrained pulse planner for standard transfer N-apogee (N=2..8) mode."""
    cfg = copy.deepcopy(normalize_design_maneuver_strategy_payload(config))
    resolved_mode = resolve_mission_mode(cfg)
    if not is_standard_mode(resolved_mode):
        resolved_mode = MISSION_MODE_STANDARD_NA if actual_count != 4 else MISSION_MODE_STANDARD_4BURN
    cfg["planner"]["mission_mode"] = resolved_mode
    if actual_count >= 2 and resolved_mode == MISSION_MODE_STANDARD_NA and int(cfg["maneuver_count"].get("user", 0)) <= 0:
        cfg["maneuver_count"]["user"] = int(actual_count)
        cfg["planner"]["maneuver_count_user"] = int(actual_count)
    warnings = list(warnings or [])

    initial = cfg["initial"]
    target = cfg["target"]
    earth = cfg["earth"]
    re_km = float(earth["Re_km"])
    a0 = float(initial["a_km"])
    e0 = float(initial["e"])
    a_target = float(target["a_km"])
    h_a0 = a0 * (1.0 + e0) - re_km
    h_sync = a_target - re_km

    first, fixed_rp, variable_indices, bounds, starts, q_aa_candidates = _standard_4burn_prepare_problem(cfg)

    # In auto mode, use two-body pre-filter to quickly prioritize promising q sequences
    is_user_mode = str(cfg["apsis"].get("pattern_mode", "auto")) == "user" and len(q_aa_candidates) == 1
    q_to_test = list(q_aa_candidates)
    if not is_user_mode and not feasibility_only and len(q_aa_candidates) > 1:
        tb_cfg = copy.deepcopy(cfg)
        tb_cfg["_q_sequence_search_two_body"] = True
        first_tb, _, _, _, _, _ = _standard_4burn_prepare_problem(tb_cfg)
        tb_alpha_cache: dict[Any, Any] = {}
        tb_apsis_cache: dict[Any, Any] = {}
        tb_hits: list[tuple[int, ...]] = []
        for q_aa in q_aa_candidates:
            recs = _standard_4burn_optimize_sequence(
                tb_cfg,
                first=first_tb,
                fixed_rp=fixed_rp,
                variable_indices=variable_indices,
                bounds=bounds,
                starts=starts[:3],
                q_aa=q_aa,
                front_alpha_cache=tb_alpha_cache,
                apsis_cache=tb_apsis_cache,
                ignore_terminal_i=True,
                ignore_raan=True,
            )
            if any(
                r.get("success") and _v51_is_feasible(tb_cfg, r, ignore_terminal_i=True, ignore_raan=True)
                for r in recs
            ):
                tb_hits.append(q_aa)
        if tb_hits:
            q_to_test = tb_hits

    alpha_cache: dict[Any, Any] = {}
    apsis_cache: dict[Any, Any] = {}
    records: list[dict[str, Any]] = []
    for q_aa in q_to_test:
        records.extend(
            _standard_4burn_optimize_sequence(
                cfg,
                first=first,
                fixed_rp=fixed_rp,
                variable_indices=variable_indices,
                bounds=bounds,
                starts=starts,
                q_aa=q_aa,
                front_alpha_cache=alpha_cache,
                apsis_cache=apsis_cache,
            )
        )

    if not records:
        err = RuntimeError(
            f"标准转移脉冲规划未生成可传播候选（已搜索 {len(q_to_test)} 组 q 候选，均无法建立有效轨道传播链）。"
        )
        setattr(
            err,
            "failure_details",
            {
                "phase": "standard_pulse_search",
                "q_candidates_tested": int(len(q_to_test)),
                "records_count": 0,
            },
        )
        raise err

    records.sort(key=lambda r: _v51_rank_record(cfg, r))
    best = records[0]
    if not best.get("success"):
        reason_counts: dict[str, int] = {}
        for rec in records:
            if not rec.get("success"):
                r_txt = str(rec.get("reason") or "unknown")
                reason_counts[r_txt] = reason_counts.get(r_txt, 0) + 1
        top_reasons = sorted(reason_counts.items(), key=lambda kv: kv[1], reverse=True)
        breakdown = "；".join(f"{r} ({c}次)" for r, c in top_reasons[:5])
        primary_reason = str(best.get("reason") or "标准转移脉冲规划失败")
        err = RuntimeError(
            f"标准转移脉冲规划失败：{primary_reason}（共评估 {len(records)} 个候选，无可行解；失败分布：{breakdown}）"
        )
        setattr(
            err,
            "failure_details",
            {
                "phase": "standard_pulse_search",
                "q_candidates_tested": int(len(q_to_test)),
                "records_count": int(len(records)),
                "primary_reason": primary_reason,
                "reason_counts": reason_counts,
            },
        )
        raise err

    best_violations = _v51_feasibility_violations(cfg, best)
    feasible = _v51_is_feasible(cfg, best)
    if not feasible:
        warnings.append(f"标准转移 4A 脉冲规划未找到完全满足硬约束的候选；已返回最小违约量候选: {best_violations}")

    feasible_q_sequences = _standard_4burn_build_feasible_q_sequences(cfg, records, include_burns=True)
    burns: list[DesignManeuverBurn] = list(best["burns"])
    checks = _build_checks(cfg, burns, ignore_uniform=True)
    duration_limit = float(cfg["burn_limit"]["max_total_burn_time_min"])
    duration_ok = all(b.total_burn_time_min <= duration_limit + 1.0e-9 for b in burns)
    longitude_ok = all(b.longitude_ok for b in burns)
    last_burn = burns[-1]
    q_seq_list = [int(v) for v in best["q_aa"]]

    total_burns = len(burns)
    summary: dict[str, Any] = {
        "mission_mode": resolved_mode,
        "orbit_type": orbit_type,
        "initial_apogee_altitude_km": h_a0,
        "sync_altitude_km": h_sync,
        "estimated_total_delta_v_mps": float(dv_total_est or best["total_dv_mps"]),
        "design_single_burn_dv_mps": float(design_dv),
        "recommended_maneuver_count": int(total_burns),
        "actual_maneuver_count": int(total_burns),
        "user_maneuver_count": int(user_count),
        "apsis_pattern": ",".join(["A"] * total_burns),
        "q_sequence": ",".join(str(v) for v in q_seq_list),
        "total_delta_v_mps": float(best["total_dv_mps"]),
        "total_propellant_kg": float(best["propellant_kg"]),
        "optimized_propellant_kg": float(best["propellant_kg"]),
        "max_burn_time_min": float(best["max_burn_time_min"]),
        "duration_ok": bool(duration_ok),
        "longitude_ok": bool(longitude_ok),
        "uniform_spread_mps": _uniform_spread([b.delta_v_mps for b in burns]),
        "final_a_km": float(last_burn.post_a_km),
        "final_e": float(last_burn.post_e),
        "final_i_deg": float(last_burn.post_i_deg),
        "final_raan_deg": float(last_burn.post_raan_deg),
        "final_longitude_deg_e": float(last_burn.longitude_deg_e),
        "phase_diagnostics": {
            "mission_mode": resolved_mode,
            "best_q_sequence": q_seq_list,
            "hard_constraint_feasible": bool(feasible),
            "best_violations": dict(best_violations),
            "feasible_q_sequences": feasible_q_sequences,
            "unique_candidates_evaluated": len(_v51_unique_record_summaries(cfg, records)),
        },
    }

    return DesignManeuverResult(
        config=cfg,
        summary=summary,
        burns=burns,
        checks=checks,
        warnings=warnings,
    )
