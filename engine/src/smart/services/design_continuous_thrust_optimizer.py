"""Continuous-thrust expansion for the design maneuver strategy.

Frozen algorithm rules:
- MV1-MV3 follow the pulse planner q sequence, event timing, yaw seeds, and perigee targets.
- MV4 is the only tail phasing lever: optimize its start time and yaw to close target longitude
  while satisfying target inclination.
- MV5 must remain near perigee and may only make a small start-time adjustment. It minimizes
  post-control eccentricity while cutting off at target semi-major axis. Do not use MV5 as a
  large longitude phasing burn.

Update the regression tests and `doc/design_continuous_thrust_parameter_optimization_algorithm.md`
before changing these invariants.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from smart.services.maneuver_strategy.config import (
    _burn_longitude_window,
    _has_per_burn_longitude_window,
    _linear_range_excess,
    _per_burn_apsis_offset_min,
    _terminal_raan_constraint,
    _terminal_raan_delta_constraint,
    normalize_design_maneuver_strategy_payload,
)
from smart.services.maneuver_strategy.low_thrust import (
    _append_continuous_orbit_history_row,
    _build_continuous_orbit_history_and_burn_states,
    _evaluate_first_continuous_thrust_candidate,
    _integrate_low_thrust_to_target_metric,
)
from smart.services.maneuver_strategy.models import (
    ContinuousThrustManeuverParameter,
    ContinuousThrustOptimizationResult,
    DesignManeuverResult,
)
from smart.services.maneuver_strategy.propagator import (
    _in_window,
    _initial_raan_deg,
    _initial_state_km,
    _longitude_deg,
    _next_apsis,
    _propagate_state_to_elapsed,
    _require_j2_enabled,
    _rv_to_coe,
    _window_distance,
    _wrap180,
)

FALLBACK_APOGEE_Q_SEQUENCE = (3, 3, 3)
MV5_NEAR_PERIGEE_START_WINDOW_MIN = 3.0
MV5_LOCKED_MAX_ECCENTRICITY = 1.0e-3
TAIL_FULL_REFINEMENT_CANDIDATES = 4


def _evaluate_continuous_chain(
    config: dict[str, Any],
    burns: list[Any],
    apogee_q_sequence: tuple[int, int, int],
    q_ap: int,
    offsets_min: dict[int, float] | None = None,
    *,
    search_integration_step_s: float,
    final_integration_step_s: float,
) -> tuple[list[ContinuousThrustManeuverParameter], list[str], float]:
    sync_a_km = float(config["target"]["a_km"])
    target_lon_deg = float(config["target"]["lon_degE"])
    target_i_deg = float(config["target"]["i_deg"])

    r, v = _initial_state_km(config)
    elapsed_s = 0.0
    mass_kg = float(config["initial"]["m0_kg"])
    parameters: list[ContinuousThrustManeuverParameter] = []
    prev_pre_apsis = False

    for burn_position in range(3):
        burn = burns[burn_position]
        burn_idx = int(burn.index)
        if burn_position == 0:
            event_s = float(burn.elapsed_min) * 60.0 - float(getattr(burn, "apsis_offset_min", 0.0)) * 60.0
        else:
            q_step = apogee_q_sequence[burn_position - 1] + (1 if prev_pre_apsis else 0)
            event_s, _event_r, _event_v = _next_apsis(
                config,
                r,
                v,
                elapsed_s,
                "A",
                q_step,
            )
        if offsets_min is not None and burn_idx in offsets_min:
            offset_min = float(offsets_min[burn_idx])
        else:
            cfg_off = _per_burn_apsis_offset_min(config, burn_idx)
            offset_min = cfg_off if abs(cfg_off) > 1.0e-9 else float(getattr(burn, "apsis_offset_min", 0.0))
        nominal_start_s = max(
            elapsed_s,
            event_s - 0.5 * float(burn.total_burn_time_min) * 60.0 + offset_min * 60.0,
        )
        target_a_km = float(
            burn.target_post_a_km if burn.target_post_a_km is not None else burn.post_a_km
        )
        candidate = _evaluate_apogee_candidate(
            config,
            r,
            v,
            elapsed_s,
            mass_kg,
            burn,
            target_a_km,
            nominal_start_s,
            float(burn.alpha_deg),
            integration_step_s=final_integration_step_s,
        )
        if candidate is None:
            raise ValueError(f"MV{burn_position + 1} 连续推力积分未到达熄火目标。")
        actual_mid_offset_min = (
            0.5 * (float(candidate["burn_start_s"]) + float(candidate["cutoff_s"])) - event_s
        ) / 60.0
        parameters.append(
            _parameter_from_candidate(
                config,
                burn,
                candidate,
                target_a_km,
                nominal_start_s,
                float(burn.alpha_deg),
                mode="偏拱点链路优化" if abs(offset_min) > 1.0e-6 else "固定链路优化",
                objective_formula="m",
                apsis_offset_min=actual_mid_offset_min,
            )
        )
        r = np.asarray(candidate["r_cutoff"], dtype=float)
        v = np.asarray(candidate["v_cutoff"], dtype=float)
        elapsed_s = float(candidate["cutoff_s"])
        mass_kg = float(candidate["post_mass_kg"])
        prev_pre_apsis = elapsed_s < event_s and float(np.dot(r, v)) > 0.0

    mv4_burn = burns[3]
    final_burn = burns[-1]
    q_step4 = apogee_q_sequence[2] + (1 if prev_pre_apsis else 0)
    mv4_event_s, _mv4_event_r, _mv4_event_v = _next_apsis(
        config,
        r,
        v,
        elapsed_s,
        "A",
        q_step4,
    )
    mv4_nominal_start_s = mv4_event_s - 0.5 * float(mv4_burn.total_burn_time_min) * 60.0
    mv4_candidate, final_candidate, nominal_final_start_s = _optimize_tail_for_longitude_and_eccentricity(
        config,
        r,
        v,
        elapsed_s,
        mass_kg,
        mv4_burn,
        final_burn,
        mv4_nominal_start_s,
        target_lon_deg,
        target_i_deg,
        search_integration_step_s=search_integration_step_s,
        final_integration_step_s=final_integration_step_s,
        q_ap=q_ap,
    )
    if mv4_candidate is None or final_candidate is None:
        raise ValueError("连续推力尾段优化未能生成 MV4/MV5 目标解。")
    mv4_mid_offset_min = (
        0.5 * (float(mv4_candidate["burn_start_s"]) + float(mv4_candidate["cutoff_s"])) - mv4_event_s
    ) / 60.0
    parameters.append(
        _parameter_from_candidate(
            config,
            mv4_burn,
            mv4_candidate,
            sync_a_km,
            mv4_nominal_start_s,
            float(mv4_burn.alpha_deg),
            mode="终端经度/倾角联合优化",
            objective_formula="m",
            apsis_offset_min=mv4_mid_offset_min,
        )
    )
    parameters.append(
        _parameter_from_candidate(
            config,
            final_burn,
            final_candidate,
            sync_a_km,
            nominal_final_start_s,
            float(final_burn.alpha_deg),
            mode="近地点面内减速",
            objective_formula="m",
            apsis_offset_min=0.0,
        )
    )
    failed = _failed_constraints(config, parameters)
    total_propellant = sum(item.propellant_kg for item in parameters)
    return parameters, failed, total_propellant


def _continuous_raan_violation_and_signed(
    config: dict[str, Any],
    parameters: list[ContinuousThrustManeuverParameter],
) -> tuple[float, float]:
    mv5 = parameters[-1]
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
    violation = 0.0
    signed = 0.0
    if raan_delta_enabled:
        delta_val = _wrap180(mv5.post_raan_deg - _initial_raan_deg(config))
        low = min(float(raan_delta_window[0]), float(raan_delta_window[1]))
        high = max(float(raan_delta_window[0]), float(raan_delta_window[1]))
        excess = _linear_range_excess(delta_val, raan_delta_window)
        violation += excess
        if delta_val < low:
            signed = delta_val - low
        elif delta_val > high:
            signed = delta_val - high
    if raan_enabled:
        excess = _window_distance(mv5.post_raan_deg, raan_window)
        violation += excess
        if not raan_delta_enabled and excess > 0.0:
            center = (float(raan_window[0]) + 0.5 * ((float(raan_window[1]) - float(raan_window[0])) % 360.0)) % 360.0
            signed = _wrap180(mv5.post_raan_deg - center)
    return violation, signed


def optimize_continuous_thrust_chain_parameters(
    result: DesignManeuverResult,
) -> ContinuousThrustOptimizationResult:
    config = normalize_design_maneuver_strategy_payload(result.config)
    _require_j2_enabled(config)
    burns = sorted(result.burns, key=lambda item: item.index)
    if len(burns) < 5:
        raise ValueError("连续推力链路优化需要至少 5 次脉冲规划点火。")

    continuous_cfg = config["continuous_thrust_optimizer"]
    time_step_s = max(1.0, float(continuous_cfg["time_step_s"]))
    yaw_step_deg = max(0.001, float(continuous_cfg["yaw_step_deg"]))
    search_integration_step_s = max(1.0, float(continuous_cfg["search_integration_step_s"]))
    final_integration_step_s = max(0.5, float(continuous_cfg["final_integration_step_s"]))
    apogee_q_sequence = _apogee_q_sequence(result)
    q_ap = _phase_q_sequence(result)[3]

    parameters, failed, total_propellant = _evaluate_continuous_chain(
        config,
        burns,
        apogee_q_sequence,
        q_ap,
        None,
        search_integration_step_s=search_integration_step_s,
        final_integration_step_s=final_integration_step_s,
    )

    raan_enabled, _ = _terminal_raan_constraint(config)
    raan_delta_enabled, _ = _terminal_raan_delta_constraint(config)
    need_off_apsis = (
        bool(config["apsis"].get("allow_off_apsis_burn", False))
        and (raan_enabled or raan_delta_enabled)
        and ("末次点火后升交点赤经" in failed or "末次点火后RAAN变化量" in failed)
    )
    if need_off_apsis:
        max_offset = max(0.0, float(config["apsis"].get("off_apsis_max_offset_min", 45.0)))
        candidate_indices = [
            int(idx)
            for idx in config["apsis"].get("off_apsis_burn_indices", [1, 2, 3])
            if 1 <= int(idx) <= 3
        ]
        if max_offset > 1.0e-6 and candidate_indices:
            coarse_final_step_s = max(final_integration_step_s, 60.0)

            def rank_tuple(
                cand: tuple[list[ContinuousThrustManeuverParameter], list[str], float]
            ) -> tuple[float, float, float]:
                p_list, f_list, prop = cand
                raan_viol, _ = _continuous_raan_violation_and_signed(config, p_list)
                return (
                    0.0 if not f_list else 1.0,
                    len(f_list) + raan_viol,
                    prop,
                )

            best_cand = (parameters, failed, total_propellant)
            winning_offsets: dict[int, float] | None = None

            for burn_idx in candidate_indices:
                base_offsets = {1: 0.0, 2: 0.0, 3: 0.0}
                eval_cache: dict[float, tuple[list[ContinuousThrustManeuverParameter], list[str], float] | None] = {}

                def eval_off(off_min: float) -> tuple[list[ContinuousThrustManeuverParameter], list[str], float] | None:
                    key = round(float(off_min), 4)
                    if key in eval_cache:
                        return eval_cache[key]
                    omap = dict(base_offsets)
                    omap[burn_idx] = float(off_min)
                    try:
                        res_tuple = _evaluate_continuous_chain(
                            config,
                            burns,
                            apogee_q_sequence,
                            q_ap,
                            omap,
                            search_integration_step_s=search_integration_step_s,
                            final_integration_step_s=coarse_final_step_s,
                        )
                    except Exception:
                        res_tuple = None
                    eval_cache[key] = res_tuple
                    return res_tuple

                step = 15.0 if max_offset >= 15.0 else max(2.0, max_offset / 3.0)
                grid_offs = sorted(
                    {
                        round(min(max(float(v), -max_offset), max_offset), 4)
                        for v in list(np.arange(-max_offset, max_offset + 0.5 * step, step)) + [0.0]
                    }
                )
                coarse_results: list[tuple[float, float, float, tuple[list[ContinuousThrustManeuverParameter], list[str], float]]] = []
                for off in grid_offs:
                    res_t = eval_off(off)
                    if res_t is None:
                        continue
                    viol, signed = _continuous_raan_violation_and_signed(config, res_t[0])
                    coarse_results.append((off, viol, signed, res_t))

                if not coarse_results:
                    continue

                local_best_off, _v, _s, local_best = min(coarse_results, key=lambda item: rank_tuple(item[3]))

                # Bracket sign change if no coarse point is already RAAN-feasible (or refine around best bracket)
                for a_item, b_item in zip(coarse_results, coarse_results[1:]):
                    off_a, _va, sig_a, _ra = a_item
                    off_b, _vb, sig_b, _rb = b_item
                    if sig_a * sig_b <= 0.0 and (sig_a != 0.0 or sig_b != 0.0):
                        xa, sa = off_a, sig_a
                        xb, sb = off_b, sig_b
                        for _ in range(6):
                            denom = sb - sa
                            if abs(denom) > 1.0e-9:
                                xc = xa - sa * (xb - xa) / denom
                                margin = 0.1 * (xb - xa)
                                if not (xa + margin <= xc <= xb - margin):
                                    xc = 0.5 * (xa + xb)
                            else:
                                xc = 0.5 * (xa + xb)
                            res_c = eval_off(xc)
                            if res_c is None:
                                break
                            vc, sc = _continuous_raan_violation_and_signed(config, res_c[0])
                            if rank_tuple(res_c) < rank_tuple(local_best):
                                local_best = res_c
                                local_best_off = xc
                            if not res_c[1] and vc <= 1.0e-9:
                                break
                            if sa * sc <= 0.0:
                                xb, sb = xc, sc
                            else:
                                xa, sa = xc, sc
                            if abs(xb - xa) <= 0.25:
                                break

                # Re-verify winning offset at full final_integration_step_s
                omap_final = dict(base_offsets)
                omap_final[burn_idx] = float(local_best_off)
                try:
                    full_cand = _evaluate_continuous_chain(
                        config,
                        burns,
                        apogee_q_sequence,
                        q_ap,
                        omap_final,
                        search_integration_step_s=search_integration_step_s,
                        final_integration_step_s=final_integration_step_s,
                    )
                    if rank_tuple(full_cand) < rank_tuple(best_cand):
                        best_cand = full_cand
                        winning_offsets = omap_final
                except Exception:
                    pass

            if winning_offsets is not None:
                parameters, failed, total_propellant = best_cand

    history_rows, burn_states = _build_continuous_orbit_history_and_burn_states(config, parameters)
    return ContinuousThrustOptimizationResult(
        parameters=parameters,
        total_propellant_kg=total_propellant,
        objective_delta_g_kg=total_propellant,
        time_step_s=time_step_s,
        yaw_step_deg=yaw_step_deg,
        hard_constraint_passed=not failed,
        failed_constraints=failed,
        orbit_history_rows=history_rows,
        burn_states=burn_states,
    )


def _phase_q_sequence(result: DesignManeuverResult) -> tuple[int, int, int, int]:
    raw = str(result.summary.get("q_sequence", "") or "")
    values: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(int(part))
        except ValueError:
            continue
    q0 = max(1, values[0]) if len(values) >= 1 else FALLBACK_APOGEE_Q_SEQUENCE[0]
    q1 = max(1, values[1]) if len(values) >= 2 else FALLBACK_APOGEE_Q_SEQUENCE[1]
    q2 = max(1, values[2]) if len(values) >= 3 else FALLBACK_APOGEE_Q_SEQUENCE[2]
    q_ap = max(0, values[3]) if len(values) >= 4 else 0
    return (q0, q1, q2, q_ap)


def _apogee_q_sequence(result: DesignManeuverResult) -> tuple[int, int, int]:
    q0, q1, q2, _q_ap = _phase_q_sequence(result)
    return (q0, q1, q2)


def _evaluate_apogee_candidate(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    mass_kg: float,
    burn: Any,
    target_a_km: float,
    burn_start_s: float,
    yaw_angle_deg: float,
    *,
    integration_step_s: float,
) -> dict[str, Any] | None:
    r_start, v_start = _propagate_state_to_elapsed(config, r, v, elapsed_s, burn_start_s)
    return _evaluate_first_continuous_thrust_candidate(
        config,
        r_start,
        v_start,
        burn_start_s,
        mass_kg,
        burn,
        target_a_km,
        yaw_angle_deg,
        "m",
        integration_step_s=integration_step_s,
    )


def _optimize_tail_for_longitude_and_eccentricity(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    mass_kg: float,
    mv4_burn: Any,
    final_burn: Any,
    mv4_center_start_s: float,
    target_lon_deg: float,
    target_i_deg: float,
    *,
    search_integration_step_s: float,
    final_integration_step_s: float,
    q_ap: int = 0,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, float]:
    pair_cache: dict[
        tuple[float, float, float, bool, float | None],
        tuple[dict[str, Any], dict[str, Any], float] | None,
    ] = {}
    mv4_cache: dict[tuple[float, float, float], dict[str, Any] | None] = {}
    target_a_km = float(config["target"]["a_km"])
    coarse_step_s = max(1.0, float(search_integration_step_s))
    final_step_s = max(0.5, float(final_integration_step_s))
    coarse_newton_step_s = max(final_step_s, min(coarse_step_s, 60.0))
    lon_tol = _continuous_terminal_lon_tolerance_deg(config)
    i_tol = float(config["terminal_tolerance"]["i_deg"])
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
    initial_raan_deg = _initial_raan_deg(config) if raan_delta_enabled else 0.0
    perigee_count = max(1, int(q_ap) + 1)

    center_s = max(float(elapsed_s), float(mv4_center_start_s))
    r_center, v_center = _propagate_state_to_elapsed(config, r, v, elapsed_s, center_s)
    mv4_start_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {round(center_s, 4): (r_center, v_center)}

    def get_mv4_start(offset_min: float) -> tuple[float, np.ndarray, np.ndarray]:
        mv4_start_s = max(float(elapsed_s), float(mv4_center_start_s) + float(offset_min) * 60.0)
        t_key = round(mv4_start_s, 4)
        cached = mv4_start_cache.get(t_key)
        if cached is not None:
            return mv4_start_s, cached[0], cached[1]
        r_s, v_s = _propagate_state_to_elapsed(config, r_center, v_center, center_s, mv4_start_s)
        mv4_start_cache[t_key] = (r_s, v_s)
        return mv4_start_s, r_s, v_s

    def evaluate(
        offset_min: float,
        yaw_delta_deg: float,
        *,
        step_s: float = coarse_step_s,
        refine_final_burn: bool = True,
        fixed_mv5_offset_min: float | None = None,
        hint_mv5_offset_min: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], float] | None:
        mv4_key = (
            round(float(offset_min), 4),
            round(float(yaw_delta_deg), 4),
            round(float(step_s), 4),
        )
        fixed_key = round(float(fixed_mv5_offset_min), 4) if fixed_mv5_offset_min is not None else None
        key = (*mv4_key, bool(refine_final_burn), fixed_key)
        if key in pair_cache:
            return pair_cache[key]
        if mv4_key in mv4_cache:
            mv4_candidate = mv4_cache[mv4_key]
        else:
            mv4_start_s, r_mv4_start, v_mv4_start = get_mv4_start(offset_min)
            mv4_candidate = _evaluate_first_continuous_thrust_candidate(
                config,
                r_mv4_start,
                v_mv4_start,
                mv4_start_s,
                mass_kg,
                mv4_burn,
                target_a_km,
                float(mv4_burn.alpha_deg) + float(yaw_delta_deg),
                "m",
                integration_step_s=step_s,
            )
            mv4_cache[mv4_key] = mv4_candidate
        if mv4_candidate is None:
            pair_cache[key] = None
            return None
        mv4_r = np.asarray(mv4_candidate["r_cutoff"], dtype=float)
        mv4_v = np.asarray(mv4_candidate["v_cutoff"], dtype=float)
        mv4_elapsed_s = float(mv4_candidate["cutoff_s"])
        perigee_s, _perigee_r, _perigee_v = _next_apsis(config, mv4_r, mv4_v, mv4_elapsed_s, "P", perigee_count)
        final_center_start_s = perigee_s - 0.5 * float(final_burn.total_burn_time_min) * 60.0
        final_candidate = _optimize_final_perigee_burn_for_eccentricity(
            config,
            mv4_r,
            mv4_v,
            mv4_elapsed_s,
            float(mv4_candidate["post_mass_kg"]),
            final_burn,
            final_center_start_s,
            integration_step_s=step_s,
            refine_offsets=refine_final_burn,
            fixed_offset_min=fixed_mv5_offset_min,
            hint_offset_min=hint_mv5_offset_min,
        )
        if final_candidate is None:
            pair_cache[key] = None
            return None
        result = (mv4_candidate, final_candidate, final_center_start_s)
        pair_cache[key] = result
        return result

    def score_item(item: tuple[dict[str, Any], dict[str, Any], float] | None, offset_min: float) -> float:
        if item is None:
            return 1.0e12
        mv4_candidate, final_candidate, _final_center_start_s = item
        tolerance = config["terminal_tolerance"]
        lon_error = abs(_wrap180(float(final_candidate["cutoff_longitude_deg_e"]) - float(target_lon_deg)))
        mv4_i_error = abs(float(mv4_candidate["post_i_deg"]) - float(target_i_deg))
        final_i_error = abs(float(final_candidate["post_i_deg"]) - float(target_i_deg))
        lon_excess = max(0.0, lon_error - lon_tol)
        mv4_i_excess = max(0.0, mv4_i_error - float(tolerance["i_deg"]))
        post_raan_deg = float(final_candidate.get("post_raan_deg", 0.0))
        raan_excess = _window_distance(post_raan_deg, raan_window) if raan_enabled else 0.0
        raan_delta_excess = (
            _linear_range_excess(_wrap180(post_raan_deg - initial_raan_deg), raan_delta_window)
            if raan_delta_enabled
            else 0.0
        )
        return (
            1.0e8 * lon_excess * lon_excess
            + 1.0e8 * mv4_i_excess * mv4_i_excess
            + 1.0e8 * raan_excess * raan_excess
            + 1.0e8 * raan_delta_excess * raan_delta_excess
            + 2.0e3 * float(final_candidate["post_e"])
            + 50.0 * final_i_error
            + lon_error
            + 100.0 * mv4_i_error
            + 0.02 * abs(float(offset_min))
        )

    def solve_from_start(start_x: tuple[float, float]) -> tuple[tuple[float, float], tuple[dict[str, Any], dict[str, Any], float] | None]:
        coarse_x, _ = _solve_tail_constraints_2d_newton(
            lambda off_min, yaw_deg: evaluate(off_min, yaw_deg, step_s=coarse_newton_step_s, refine_final_burn=False),
            start_x,
            target_lon_deg=target_lon_deg,
            target_i_deg=target_i_deg,
            lon_tolerance_deg=lon_tol,
            i_tolerance_deg=i_tol,
            max_iters=7,
            max_doff=8.0,
            max_dyaw=3.0,
            offset_fd=0.25,
            yaw_fd=0.1,
            stop_tol_factor=2.0,
        )
        best_mv5_off: float | None = None

        def eval_final(off_min: float, yaw_deg: float, *, fd_probe: bool = False) -> tuple[dict[str, Any], dict[str, Any], float] | None:
            nonlocal best_mv5_off
            if fd_probe and best_mv5_off is not None:
                return evaluate(
                    off_min,
                    yaw_deg,
                    step_s=final_step_s,
                    refine_final_burn=True,
                    fixed_mv5_offset_min=best_mv5_off,
                )
            res_item = evaluate(
                off_min,
                yaw_deg,
                step_s=final_step_s,
                refine_final_burn=True,
                hint_mv5_offset_min=best_mv5_off,
            )
            if res_item is not None and "mv5_offset_min" in res_item[1]:
                best_mv5_off = float(res_item[1]["mv5_offset_min"])
            return res_item

        final_x, final_item = _solve_tail_constraints_2d_newton(
            eval_final,
            coarse_x,
            target_lon_deg=target_lon_deg,
            target_i_deg=target_i_deg,
            lon_tolerance_deg=lon_tol,
            i_tolerance_deg=i_tol,
            max_iters=6,
            max_doff=3.0,
            max_dyaw=1.5,
            offset_fd=0.05,
            yaw_fd=0.025,
            stop_tol_factor=0.3,
            supports_fd_probe=True,
        )
        if final_item is None:
            final_item = evaluate(final_x[0], final_x[1], step_s=final_step_s, refine_final_burn=True)
        return final_x, final_item

    best_x, best = solve_from_start((0.0, 0.0))
    if not _tail_constraints_satisfied(config, best, target_lon_deg=target_lon_deg, target_i_deg=target_i_deg):
        best_score = score_item(best, best_x[0])
        for fallback_start in ((-6.0, -1.0), (6.0, 1.0), (0.0, -2.0), (0.0, 2.0)):
            cand_x, cand_item = solve_from_start(fallback_start)
            if _tail_constraints_satisfied(config, cand_item, target_lon_deg=target_lon_deg, target_i_deg=target_i_deg):
                best_x, best = cand_x, cand_item
                break
            cand_score = score_item(cand_item, cand_x[0])
            if cand_score < best_score:
                best_x, best, best_score = cand_x, cand_item, cand_score

    if best is None:
        return None, None, 0.0
    return best


def _tail_constraints_satisfied(
    config: dict[str, Any],
    item: tuple[dict[str, Any], dict[str, Any], float] | None,
    *,
    target_lon_deg: float,
    target_i_deg: float,
) -> bool:
    if item is None:
        return False
    mv4_candidate, final_candidate, _final_center_start_s = item
    return (
        abs(float(mv4_candidate["post_i_deg"]) - float(target_i_deg))
        <= float(config["terminal_tolerance"]["i_deg"])
        and abs(_wrap180(float(final_candidate["cutoff_longitude_deg_e"]) - float(target_lon_deg)))
        <= _continuous_terminal_lon_tolerance_deg(config)
        and float(final_candidate["post_e"]) <= MV5_LOCKED_MAX_ECCENTRICITY
        and bool(mv4_candidate.get("duration_ok", False))
        and bool(final_candidate.get("duration_ok", False))
    )


def _solve_tail_constraints_2d_newton(
    evaluate: Any,
    start_x: tuple[float, float],
    *,
    target_lon_deg: float,
    target_i_deg: float,
    lon_tolerance_deg: float,
    i_tolerance_deg: float,
    max_iters: int = 6,
    max_doff: float = 3.0,
    max_dyaw: float = 1.5,
    offset_fd: float = 0.05,
    yaw_fd: float = 0.025,
    stop_tol_factor: float = 0.3,
    supports_fd_probe: bool = False,
) -> tuple[tuple[float, float], tuple[dict[str, Any], dict[str, Any], float] | None]:
    best_offset, best_yaw_delta = float(start_x[0]), float(start_x[1])
    lon_scale = max(1.0e-9, float(lon_tolerance_deg))
    i_scale = max(1.0e-9, float(i_tolerance_deg))

    def residual(
        offset_min: float,
        yaw_delta_deg: float,
        *,
        fd_probe: bool = False,
    ) -> tuple[np.ndarray, tuple[dict[str, Any], dict[str, Any], float]] | tuple[None, None]:
        item = evaluate(offset_min, yaw_delta_deg, fd_probe=fd_probe) if supports_fd_probe else evaluate(offset_min, yaw_delta_deg)
        if item is None:
            return None, None
        mv4_candidate, final_candidate, _final_center_start_s = item
        vec = np.asarray(
            [
                _wrap180(float(final_candidate["cutoff_longitude_deg_e"]) - float(target_lon_deg)) / lon_scale,
                (float(mv4_candidate["post_i_deg"]) - float(target_i_deg)) / i_scale,
            ],
            dtype=float,
        )
        return vec, item

    best_residual, best_item = residual(best_offset, best_yaw_delta, fd_probe=False)
    if best_residual is None:
        return (best_offset, best_yaw_delta), None
    best_norm = float(np.dot(best_residual, best_residual))
    for _ in range(max_iters):
        if float(np.max(np.abs(best_residual))) <= stop_tol_factor:
            break
        offset_residual, _ = residual(best_offset + offset_fd, best_yaw_delta, fd_probe=True)
        yaw_residual, _ = residual(best_offset, best_yaw_delta + yaw_fd, fd_probe=True)
        if offset_residual is None or yaw_residual is None:
            break
        base_for_jac = best_residual
        if supports_fd_probe:
            probe_base, _ = residual(best_offset, best_yaw_delta, fd_probe=True)
            if probe_base is not None:
                base_for_jac = probe_base
        jacobian = np.column_stack(
            (
                (offset_residual - base_for_jac) / offset_fd,
                (yaw_residual - base_for_jac) / yaw_fd,
            )
        )
        try:
            delta, *_ = np.linalg.lstsq(jacobian, -best_residual, rcond=None)
        except np.linalg.LinAlgError:
            break
        trust_scale = max(
            1.0,
            abs(float(delta[0])) / max(1.0e-9, max_doff),
            abs(float(delta[1])) / max(1.0e-9, max_dyaw),
        )
        delta = delta / trust_scale
        improved = False
        for scale in (1.0, 0.5, 0.25, 0.1):
            candidate_offset = max(-30.0, min(30.0, best_offset + float(delta[0]) * scale))
            candidate_yaw = max(-15.0, min(15.0, best_yaw_delta + float(delta[1]) * scale))
            candidate_residual, cand_item = residual(candidate_offset, candidate_yaw, fd_probe=True)
            if candidate_residual is None:
                continue
            candidate_norm = float(np.dot(candidate_residual, candidate_residual))
            if candidate_norm < best_norm:
                if supports_fd_probe:
                    refined_res, refined_item = residual(candidate_offset, candidate_yaw, fd_probe=False)
                    if refined_res is not None and refined_item is not None:
                        candidate_residual = refined_res
                        cand_item = refined_item
                        candidate_norm = float(np.dot(candidate_residual, candidate_residual))
                best_offset = candidate_offset
                best_yaw_delta = candidate_yaw
                best_residual = candidate_residual
                best_norm = candidate_norm
                best_item = cand_item
                improved = True
                break
        if not improved:
            break
    return (best_offset, best_yaw_delta), best_item


def _solve_tail_constraints_with_final_step(
    evaluate: Any,
    best_x: tuple[float, float],
    *,
    target_lon_deg: float,
    target_i_deg: float,
    lon_tolerance_deg: float,
    i_tolerance_deg: float,
) -> tuple[float, float]:
    solved_x, _item = _solve_tail_constraints_2d_newton(
        evaluate,
        best_x,
        target_lon_deg=target_lon_deg,
        target_i_deg=target_i_deg,
        lon_tolerance_deg=lon_tolerance_deg,
        i_tolerance_deg=i_tolerance_deg,
    )
    return solved_x


def _optimize_final_perigee_burn_for_eccentricity(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    mass_kg: float,
    burn: Any,
    center_start_s: float,
    *,
    integration_step_s: float,
    refine_offsets: bool = True,
    fixed_offset_min: float | None = None,
    hint_offset_min: float | None = None,
) -> dict[str, Any] | None:
    target_a_km = float(config["target"]["a_km"])
    yaw_angle_deg = float(burn.alpha_deg)
    win = MV5_NEAR_PERIGEE_START_WINDOW_MIN
    engine = config["engine"]
    burn_limit = config["burn_limit"]
    use_settling = bool(engine.get("use_settling", True))
    include_settling = bool(burn_limit.get("include_settling_in_burn_time", True))
    settle_s = float(engine.get("tau_set_s", 0.0)) if (use_settling and include_settling) else 0.0
    nominal_est_off = -min(win, 0.5 * settle_s / 60.0) if settle_s > 0.0 else 0.0

    anchor_s = max(float(elapsed_s), float(center_start_s))
    r_anchor, v_anchor = _propagate_state_to_elapsed(config, r, v, elapsed_s, anchor_s)
    state_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {round(anchor_s, 4): (r_anchor, v_anchor)}
    cand_cache: dict[float, dict[str, Any] | None] = {}

    def evaluate(offset_min: float) -> dict[str, Any] | None:
        clamped_off = max(-win, min(win, float(offset_min)))
        off_key = round(clamped_off, 5)
        if off_key in cand_cache:
            return cand_cache[off_key]
        burn_start_s = max(float(elapsed_s), float(center_start_s) + clamped_off * 60.0)
        t_key = round(burn_start_s, 4)
        cached_rv = state_cache.get(t_key)
        if cached_rv is None:
            cached_rv = _propagate_state_to_elapsed(config, r_anchor, v_anchor, anchor_s, burn_start_s)
            state_cache[t_key] = cached_rv
        r_start, v_start = cached_rv
        burn_result = _integrate_low_thrust_to_target_metric(
            config,
            r_start,
            v_start,
            mass_kg,
            burn_start_s,
            "a",
            target_a_km,
            yaw_angle_deg,
            integration_step_s=integration_step_s,
        )
        if burn_result is None:
            cand_cache[off_key] = None
            return None
        candidate = _final_candidate(
            config,
            burn_result,
            r_start,
            v_start,
            burn_start_s,
            mass_kg,
            yaw_angle_deg,
            burn_index=int(burn.index),
        )
        candidate["search_evaluations"] = len(cand_cache) + 1
        candidate["seed_time_offset_s"] = abs(clamped_off) * 60.0
        candidate["mv5_offset_min"] = clamped_off
        cand_cache[off_key] = candidate
        return candidate

    def run_golden(lo_val: float, hi_val: float, initial_best: dict[str, Any] | None, max_iter: int = 7) -> dict[str, Any] | None:
        lo = max(-win, float(lo_val))
        hi = min(win, float(hi_val))
        best_cand = initial_best
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        x1 = hi - phi * (hi - lo)
        x2 = lo + phi * (hi - lo)
        c1 = evaluate(x1)
        c2 = evaluate(x2)
        s1 = _final_eccentricity_score(c1, config) if c1 is not None else (1.0e9, 1.0e9, 1.0e9)
        s2 = _final_eccentricity_score(c2, config) if c2 is not None else (1.0e9, 1.0e9, 1.0e9)
        for cand in (c1, c2):
            if cand is not None and (best_cand is None or _final_eccentricity_score(cand, config) < _final_eccentricity_score(best_cand, config)):
                best_cand = cand
        for _ in range(max_iter):
            if hi - lo <= 0.02:
                break
            if s1 < s2:
                hi, x2, c2, s2 = x2, x1, c1, s1
                x1 = hi - phi * (hi - lo)
                c1 = evaluate(x1)
                s1 = _final_eccentricity_score(c1, config) if c1 is not None else (1.0e9, 1.0e9, 1.0e9)
                if c1 is not None and (best_cand is None or s1 < _final_eccentricity_score(best_cand, config)):
                    best_cand = c1
            else:
                lo, x1, c1, s1 = x1, x2, c2, s2
                x2 = lo + phi * (hi - lo)
                c2 = evaluate(x2)
                s2 = _final_eccentricity_score(c2, config) if c2 is not None else (1.0e9, 1.0e9, 1.0e9)
                if c2 is not None and (best_cand is None or s2 < _final_eccentricity_score(best_cand, config)):
                    best_cand = c2
        return best_cand

    if fixed_offset_min is not None:
        return evaluate(fixed_offset_min) or evaluate(0.0)
    if not refine_offsets:
        return evaluate(nominal_est_off) or evaluate(0.0)

    if hint_offset_min is not None:
        h = max(-win, min(win, float(hint_offset_min)))
        local_grid = [max(-win, h - 0.5), h, min(win, h + 0.5)]
        scored_local: list[tuple[tuple[float, float, float], int, dict[str, Any]]] = []
        for idx, val in enumerate(local_grid):
            cand = evaluate(val)
            if cand is not None:
                scored_local.append((_final_eccentricity_score(cand, config), idx, cand))
        if scored_local:
            scored_local.sort(key=lambda item: item[0])
            best_idx = scored_local[0][1]
            best_cand = scored_local[0][2]
            if best_idx == 1:
                return run_golden(local_grid[0], local_grid[2], best_cand, max_iter=6)
            # If minimum hits local bracket edge (or win boundary), fall through when not at win boundary
            if (best_idx == 0 and local_grid[0] <= -win + 1e-6) or (best_idx == 2 and local_grid[2] >= win - 1e-6):
                return run_golden(local_grid[0], local_grid[2], best_cand, max_iter=6)

    grid = sorted({max(-win, min(win, x)) for x in (-3.0, -2.0, -1.0, 0.0, 1.5, 3.0)})
    scored_grid: list[tuple[tuple[float, float, float], int, dict[str, Any]]] = []
    for idx, val in enumerate(grid):
        cand = evaluate(val)
        if cand is not None:
            scored_grid.append((_final_eccentricity_score(cand, config), idx, cand))
    if not scored_grid:
        return None
    scored_grid.sort(key=lambda item: item[0])
    best_idx = scored_grid[0][1]
    best_cand = scored_grid[0][2]
    lo_b = grid[max(0, best_idx - 1)]
    hi_b = grid[min(len(grid) - 1, best_idx + 1)]
    return run_golden(lo_b, hi_b, best_cand, max_iter=7)


def _final_eccentricity_score(candidate: dict[str, Any], config: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(candidate["post_e"]),
        abs(float(candidate["post_a_km"]) - float(config["target"]["a_km"])),
        abs(float(candidate.get("seed_time_offset_s", 0.0))),
    )


def _best_from_grid(
    values: list[float],
    evaluate: Any,
    score: Any,
    *,
    initial: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    best = initial
    for value in values:
        candidate = evaluate(float(value))
        if candidate is None:
            continue
        if best is None or score(candidate) < score(best):
            best = candidate
    return best


def _grid_values(center: float, span: float, step: float) -> list[float]:
    if step <= 0.0:
        return [float(center)]
    count = max(0, int(math.ceil(float(span) / float(step))))
    return [float(center) + index * float(step) for index in range(-count, count + 1)]


def _parameter_from_candidate(
    config: dict[str, Any],
    burn: Any,
    candidate: dict[str, Any],
    target_a_km: float,
    initial_start_s: float,
    initial_yaw_deg: float,
    *,
    mode: str,
    objective_formula: str,
    apsis_offset_min: float = 0.0,
) -> ContinuousThrustManeuverParameter:
    total_burn_s = float(candidate["total_burn_time_s"])
    return ContinuousThrustManeuverParameter(
        maneuver_index=int(burn.index),
        flight_revolution=int(burn.flight_revolution),
        position_label=burn.position_label or ("远地点" if burn.apsis == "A" else "近地点"),
        initial_burn_start_min=float(initial_start_s) / 60.0,
        initial_yaw_angle_deg=float(initial_yaw_deg),
        burn_start_min=float(candidate["burn_start_s"]) / 60.0,
        settle_end_min=float(candidate["settle_end_s"]) / 60.0,
        cutoff_min=float(candidate["cutoff_s"]) / 60.0,
        yaw_angle_deg=float(candidate["yaw_angle_deg"]),
        ignition_longitude_deg_e=float(candidate["ignition_longitude_deg_e"]),
        cutoff_longitude_deg_e=float(candidate["cutoff_longitude_deg_e"]),
        delta_v_mps=float(candidate["delta_v_mps"]),
        target_post_a_km=float(target_a_km),
        total_burn_time_min=total_burn_s / 60.0,
        settle_duration_min=float(candidate["settle_duration_s"]) / 60.0,
        orbit_control_duration_min=float(candidate["orbit_control_duration_s"]) / 60.0,
        propellant_kg=float(candidate["propellant_kg"]),
        future_apogee_raise_propellant_kg=0.0,
        future_perigee_lower_propellant_kg=0.0,
        trim_propellant_kg=0.0,
        objective_delta_g_kg=float(candidate["propellant_kg"]),
        objective_formula=objective_formula,
        post_a_km=float(candidate["post_a_km"]),
        post_e=float(candidate["post_e"]),
        post_i_deg=float(candidate["post_i_deg"]),
        post_mass_kg=float(candidate["post_mass_kg"]),
        duration_ok=bool(candidate["duration_ok"]),
        longitude_ok=bool(candidate["longitude_ok"]),
        search_evaluations=1,
        optimization_mode=mode,
        post_raan_deg=float(candidate.get("post_raan_deg", 0.0)),
        apsis_offset_min=float(apsis_offset_min),
    )


def _final_candidate(
    config: dict[str, Any],
    burn_result: dict[str, Any],
    r_start: np.ndarray,
    v_start: np.ndarray,
    burn_start_s: float,
    mass_kg: float,
    yaw_angle_deg: float,
    *,
    burn_index: int = 5,
) -> dict[str, Any]:
    r_cutoff = np.asarray(burn_result["r_cutoff"], dtype=float)
    v_cutoff = np.asarray(burn_result["v_cutoff"], dtype=float)
    post_a, post_e, post_i_rad, post_raan_rad, *_ = _rv_to_coe(r_cutoff, v_cutoff, mu=float(config["earth"]["mu_km3_s2"]))
    cutoff_s = float(burn_result["cutoff_s"])
    cutoff_longitude = _longitude_deg(config, r_cutoff, cutoff_s)
    return {
        "burn_start_s": float(burn_start_s),
        "settle_end_s": float(burn_start_s) + float(burn_result["settle_duration_s"]),
        "cutoff_s": cutoff_s,
        "yaw_angle_deg": float(yaw_angle_deg),
        "ignition_longitude_deg_e": _longitude_deg(config, r_start, burn_start_s),
        "cutoff_longitude_deg_e": cutoff_longitude,
        "delta_v_mps": float(burn_result["delta_v_mps"]),
        "total_burn_time_s": float(burn_result["total_burn_time_s"]),
        "settle_duration_s": float(burn_result["settle_duration_s"]),
        "orbit_control_duration_s": float(burn_result["orbit_control_duration_s"]),
        "propellant_kg": max(0.0, float(mass_kg) - float(burn_result["post_mass_kg"])),
        "post_a_km": float(post_a),
        "post_e": float(post_e),
        "post_i_deg": math.degrees(post_i_rad),
        "post_raan_deg": math.degrees(post_raan_rad) % 360.0,
        "post_mass_kg": max(1.0, float(burn_result["post_mass_kg"])),
        "duration_ok": float(burn_result["total_burn_time_s"]) <= float(config["burn_limit"]["max_total_burn_time_min"]) * 60.0 + 1.0e-9,
        "longitude_ok": _in_window(cutoff_longitude, _burn_longitude_window(config, burn_index, kind="planning")),
        "r_cutoff": r_cutoff,
        "v_cutoff": v_cutoff,
    }


def _append_history(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    elapsed_s: float,
    r: np.ndarray,
    v: np.ndarray,
    mass_kg: float,
    phase: str,
    is_event_point: bool,
) -> None:
    _append_continuous_orbit_history_row(
        config,
        rows,
        elapsed_s,
        np.asarray(r, dtype=float),
        np.asarray(v, dtype=float),
        float(mass_kg),
        phase=phase,
        is_event_point=is_event_point,
    )


def _failed_constraints(config: dict[str, Any], parameters: list[ContinuousThrustManeuverParameter]) -> list[str]:
    if len(parameters) < 5:
        return ["连续推力参数"]
    failed: list[str] = []
    mv4 = parameters[3]
    mv5 = parameters[4]
    re_km = float(config["earth"]["Re_km"])
    sync_a_km = float(config["target"]["a_km"])
    target_i_deg = float(config["target"]["i_deg"])
    tolerance = config["terminal_tolerance"]
    if abs(mv4.post_a_km * (1.0 - mv4.post_e) - re_km - (sync_a_km - re_km)) > 0.05:
        failed.append("MV4近地点高度")
    if abs(mv4.post_i_deg - target_i_deg) > float(tolerance["i_deg"]):
        failed.append("MV4倾角")
    if abs(mv5.post_a_km - sync_a_km) > float(tolerance["a_km"]):
        failed.append("MV5半长轴")
    lon_tolerance_deg = _continuous_terminal_lon_tolerance_deg(config)
    if abs(_wrap180(mv5.cutoff_longitude_deg_e - float(config["target"]["lon_degE"]))) > lon_tolerance_deg:
        failed.append("MV5熄火经度")
    if not all(item.duration_ok for item in parameters):
        failed.append("总点火时长")
    for item in parameters:
        if _has_per_burn_longitude_window(config, item.maneuver_index) and not item.longitude_ok:
            failed.append(f"MV{item.maneuver_index}经度窗口")
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    if raan_enabled and not _in_window(mv5.post_raan_deg, raan_window):
        failed.append("末次点火后升交点赤经")
    raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
    if raan_delta_enabled:
        raan_delta = _wrap180(mv5.post_raan_deg - _initial_raan_deg(config))
        if _linear_range_excess(raan_delta, raan_delta_window) > 1.0e-9:
            failed.append("末次点火后RAAN变化量")
    return failed


def _continuous_terminal_lon_tolerance_deg(config: dict[str, Any]) -> float:
    continuous_cfg = config.get("continuous_thrust_optimizer", {})
    if isinstance(continuous_cfg, dict):
        value = continuous_cfg.get("terminal_lon_tolerance_deg")
        if value is not None:
            return max(0.0, float(value))
    return 0.01
