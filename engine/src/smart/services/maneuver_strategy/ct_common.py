"""Shared continuous-thrust optimization primitives for supersync (4A+1P) and standard (4A) modes."""

from __future__ import annotations

import copy
from dataclasses import replace
import math
from typing import Any, Callable

import numpy as np

from smart.services.maneuver_strategy.config import (
    _burn_longitude_window,
    _has_per_burn_longitude_window,
    _linear_range_excess,
    _per_burn_apsis_offset_min,
    _terminal_raan_constraint,
    _terminal_raan_delta_constraint,
    apply_user_q_sequence_override,
    normalize_design_maneuver_strategy_payload,
    parse_q_sequence,
)
from smart.services.maneuver_strategy.constraints import (
    continuous_candidate_rank_key,
    continuous_terminal_lon_tolerance_deg,
    evaluate_continuous_hard_constraints,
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
    DesignManeuverBurn,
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


def _plan_result_from_q_entry(
    config: dict[str, Any],
    entry: dict[str, Any],
    base_plan: DesignManeuverResult | None = None,
    *,
    min_burns: int = 5,
) -> DesignManeuverResult | None:
    raw_burns = entry.get("burns")
    if not isinstance(raw_burns, list) or len(raw_burns) < min_burns:
        return None
    burns = [
        item if isinstance(item, DesignManeuverBurn) else DesignManeuverBurn(**dict(item))
        for item in raw_burns
        if isinstance(item, (dict, DesignManeuverBurn))
    ]
    if len(burns) < min_burns:
        return None
    q_seq = [int(v) for v in entry.get("q_sequence", [])]
    summary = copy.deepcopy(base_plan.summary) if base_plan is not None else {}
    summary["q_sequence"] = ",".join(str(v) for v in q_seq)
    summary["optimized_propellant_kg"] = float(
        entry.get("propellant_kg", sum(float(b.propellant_kg) for b in burns))
    )
    diag = dict(summary.get("phase_diagnostics", {})) if isinstance(summary.get("phase_diagnostics"), dict) else {}
    diag["best_q_sequence"] = list(q_seq)
    if "feasible" in entry:
        diag["hard_constraint_feasible"] = bool(entry["feasible"])
    summary["phase_diagnostics"] = diag
    return DesignManeuverResult(
        config=copy.deepcopy(config),
        summary=summary,
        burns=burns,
        checks=list(base_plan.checks) if base_plan is not None else [],
        warnings=list(base_plan.warnings) if base_plan is not None else [],
    )


def _summarize_q_evaluation(
    config: dict[str, Any],
    q_seq: list[int],
    opt_res: ContinuousThrustOptimizationResult,
    *,
    violation_score: float,
    selected: bool = False,
    fine_verified: bool = False,
) -> dict[str, Any]:
    mv5 = opt_res.parameters[-1] if opt_res.parameters else None
    raan_deg = float(mv5.post_raan_deg) if mv5 is not None else 0.0
    raan_delta_deg = _wrap180(raan_deg - _initial_raan_deg(config)) if mv5 is not None else 0.0
    max_dur = max((float(p.total_burn_time_min) for p in opt_res.parameters), default=0.0)
    apsis_offsets = {
        str(int(p.maneuver_index)): round(float(p.apsis_offset_min), 4)
        for p in opt_res.parameters
        if abs(float(p.apsis_offset_min)) > 1.0e-4
    }
    return {
        "q_sequence": [int(v) for v in q_seq],
        "hard_constraint_passed": bool(opt_res.hard_constraint_passed),
        "failed_constraints": list(opt_res.failed_constraints),
        "violation_score": float(violation_score),
        "total_propellant_kg": float(opt_res.total_propellant_kg),
        "terminal_raan_deg": raan_deg,
        "terminal_raan_delta_deg": raan_delta_deg,
        "max_burn_duration_min": max_dur,
        "apsis_offsets_min": apsis_offsets,
        "fine_verified": bool(fine_verified),
        "selected": bool(selected),
    }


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
        attitude_mode=str(candidate.get("attitude_mode", "local_horizontal_yaw")),
        inertial_thrust_unit_j2000=(
            [float(v) for v in candidate["inertial_thrust_unit_j2000"]]
            if isinstance(candidate.get("inertial_thrust_unit_j2000"), (list, tuple))
            and len(candidate["inertial_thrust_unit_j2000"]) == 3
            else None
        ),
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
        "attitude_mode": str(burn_result.get("attitude_mode", "local_horizontal_yaw")),
        "inertial_thrust_unit_j2000": burn_result.get("inertial_thrust_unit_j2000"),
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
    return list(evaluate_continuous_hard_constraints(config, parameters)["failed_constraints"])


def _continuous_terminal_lon_tolerance_deg(config: dict[str, Any]) -> float:
    return continuous_terminal_lon_tolerance_deg(config)


def run_global_q_competition(
    cfg: dict[str, Any],
    candidates: list[tuple[list[int], DesignManeuverResult]],
    chain_optimizer: Callable[..., ContinuousThrustOptimizationResult],
    *,
    mission_mode: str,
    max_candidates: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[DesignManeuverResult, ContinuousThrustOptimizationResult]:
    """Shared global multi-q continuous-thrust competition skeleton.

    Evaluates all candidates at coarse step (60s, no orbit history), ranks them
    via unified hard constraints, optionally refines Top-2 at 10s when their
    propellant gap is within ``global_top_k_refine_margin_kg``, and performs the
    final 10s high-precision pass with full orbit history for the winner.
    """
    cand_limit = (
        max(0, int(max_candidates))
        if max_candidates is not None
        else max(0, int(cfg["continuous_thrust_optimizer"].get("max_global_q_candidates", 12)))
    )
    if cand_limit > 0 and len(candidates) > cand_limit:
        candidates = candidates[:cand_limit]

    if len(candidates) == 1:
        only_q, only_plan = candidates[0]
        if progress_callback is not None:
            progress_callback(2, 5, f"正在执行 q 序列 {only_q} 连续推力高精度优化...")
        opt_res = chain_optimizer(
            only_plan,
            include_orbit_history=True,
            optimization_scope="global_all_q",
        )
        hc = evaluate_continuous_hard_constraints(cfg, opt_res.parameters, mission_mode=mission_mode)
        eval_row = _summarize_q_evaluation(
            cfg,
            only_q,
            opt_res,
            violation_score=hc["violation_score"],
            selected=True,
            fine_verified=True,
        )
        opt_res = replace(
            opt_res,
            selected_q_sequence=list(only_q),
            optimization_scope="global_all_q",
            q_sequence_evaluations=[eval_row],
            mission_mode=mission_mode,
        )
        return only_plan, opt_res

    evaluated: list[
        tuple[
            tuple[float, float, float, float],
            list[int],
            DesignManeuverResult,
            ContinuousThrustOptimizationResult,
            dict[str, Any],
        ]
    ] = []
    failed_candidates: list[dict[str, Any]] = []
    total_cands = len(candidates)
    for idx, (q_seq, cand_plan) in enumerate(candidates, start=1):
        if progress_callback is not None:
            progress_callback(
                idx,
                total_cands + 2,
                f"正在快速评估候选 q 序列 {q_seq} ({idx}/{total_cands})...",
            )
        try:
            fast_opt = chain_optimizer(
                cand_plan,
                include_orbit_history=False,
                final_step_override_s=60.0,
                optimization_scope="global_all_q",
            )
        except Exception as exc:
            failed_candidates.append(
                {
                    "q_sequence": [int(v) for v in q_seq],
                    "stage": "coarse_60s",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue
        hc = evaluate_continuous_hard_constraints(cfg, fast_opt.parameters, mission_mode=mission_mode)
        term_e = float(fast_opt.parameters[-1].post_e) if fast_opt.parameters else 0.0
        rank_key = continuous_candidate_rank_key(
            hc["passed"],
            hc["violation_score"],
            fast_opt.total_propellant_kg,
            terminal_e=term_e,
        )
        evaluated.append((rank_key, q_seq, cand_plan, fast_opt, hc))

    if not evaluated:
        sample_summary = "; ".join(
            f"q={item['q_sequence']}: {item['error']}" for item in failed_candidates[:5]
        )
        msg = (
            f"全局连续推力优化未能对任何候选 q 序列生成有效解"
            f"（共尝试 {total_cands} 组候选，全部失败）。"
            + (f" 失败明细: {sample_summary}" if sample_summary else "")
        )
        err = ValueError(msg)
        setattr(
            err,
            "failure_details",
            {
                "phase": "global_continuous_optimization",
                "mission_mode": str(mission_mode),
                "total_candidates": int(total_cands),
                "failed_candidates": failed_candidates,
            },
        )
        raise err

    evaluated.sort(key=lambda item: item[0])

    # Optional Top-2 10s tie-breaker when coarse-step (60s) propellant gap is small
    close_margin_kg = max(
        0.0,
        float(
            cfg["continuous_thrust_optimizer"].get(
                "close_candidate_propellant_margin_kg",
                cfg["continuous_thrust_optimizer"].get("global_top_k_refine_margin_kg", 2.0),
            )
        ),
    )
    need_close_recheck = (
        close_margin_kg > 0.0
        and len(evaluated) >= 2
        and bool(evaluated[0][4]["passed"])
        and bool(evaluated[1][4]["passed"])
        and (float(evaluated[1][3].total_propellant_kg) - float(evaluated[0][3].total_propellant_kg))
        < close_margin_kg
    )

    fine_verified_by_q: dict[
        tuple[int, ...],
        tuple[
            tuple[float, float, float, float],
            list[int],
            DesignManeuverResult,
            ContinuousThrustOptimizationResult,
            dict[str, Any],
        ],
    ] = {}

    if need_close_recheck:
        recheck_entries = evaluated[:2]
        fine_candidates: list[
            tuple[
                tuple[float, float, float, float],
                list[int],
                DesignManeuverResult,
                ContinuousThrustOptimizationResult,
                dict[str, Any],
            ]
        ] = []
        for idx, (_r_key, q_seq, c_plan, _f_opt, _f_hc) in enumerate(recheck_entries, start=1):
            if progress_callback is not None:
                progress_callback(
                    total_cands + idx,
                    total_cands + 3,
                    f"近距候选 10s 精算复核 {q_seq} ({idx}/2)...",
                )
            fine_opt = chain_optimizer(
                c_plan,
                include_orbit_history=False,
                optimization_scope="global_all_q",
            )
            fine_hc = evaluate_continuous_hard_constraints(
                cfg,
                fine_opt.parameters,
                mission_mode=mission_mode,
            )
            fine_e = float(fine_opt.parameters[-1].post_e) if fine_opt.parameters else 0.0
            fine_rank = continuous_candidate_rank_key(
                fine_hc["passed"],
                fine_hc["violation_score"],
                fine_opt.total_propellant_kg,
                terminal_e=fine_e,
            )
            entry = (fine_rank, q_seq, c_plan, fine_opt, fine_hc)
            fine_candidates.append(entry)
            fine_verified_by_q[tuple(q_seq)] = entry

        fine_candidates.sort(key=lambda item: item[0])
        _win_rank, win_q, win_plan, win_fine_opt, _win_fine_hc = fine_candidates[0]
        if progress_callback is not None:
            progress_callback(
                total_cands + 3,
                total_cands + 3,
                f"正在为最终胜出 q 序列 {win_q} 生成完整 10s 轨道历史...",
            )
        history_rows, burn_states = _build_continuous_orbit_history_and_burn_states(
            cfg,
            win_fine_opt.parameters,
        )
        final_opt = replace(
            win_fine_opt,
            orbit_history_rows=history_rows,
            burn_states=burn_states,
        )
    else:
        _win_rank, win_q, win_plan, _win_fast_opt, _win_fast_hc = evaluated[0]
        if progress_callback is not None:
            progress_callback(
                total_cands + 1,
                total_cands + 2,
                f"正在对全局最优 q 序列 {win_q} 执行 10s 高精度复算...",
            )
        final_opt = chain_optimizer(
            win_plan,
            include_orbit_history=True,
            optimization_scope="global_all_q",
        )
        final_hc = evaluate_continuous_hard_constraints(
            cfg,
            final_opt.parameters,
            mission_mode=mission_mode,
        )
        final_e = float(final_opt.parameters[-1].post_e) if final_opt.parameters else 0.0
        final_rank = continuous_candidate_rank_key(
            final_hc["passed"],
            final_hc["violation_score"],
            final_opt.total_propellant_kg,
            terminal_e=final_e,
        )
        fine_verified_by_q[tuple(win_q)] = (final_rank, win_q, win_plan, final_opt, final_hc)

    final_ranked_rows: list[tuple[tuple[float, float, float, float], dict[str, Any]]] = []
    for fast_rank, q_seq, _c_plan, fast_opt, hc in evaluated:
        q_key = tuple(q_seq)
        if q_key in fine_verified_by_q:
            f_rank, _fq, _fp, f_opt, f_hc = fine_verified_by_q[q_key]
            row = _summarize_q_evaluation(
                cfg,
                q_seq,
                f_opt,
                violation_score=f_hc["violation_score"],
                selected=(q_seq == win_q),
                fine_verified=True,
            )
            final_ranked_rows.append((f_rank, row))
        else:
            row = _summarize_q_evaluation(
                cfg,
                q_seq,
                fast_opt,
                violation_score=hc["violation_score"],
                selected=False,
                fine_verified=False,
            )
            final_ranked_rows.append((fast_rank, row))

    final_ranked_rows.sort(key=lambda item: (0 if item[1]["selected"] else 1, item[0]))
    q_evals = [row for _rank, row in final_ranked_rows]

    final_opt = replace(
        final_opt,
        selected_q_sequence=list(win_q),
        optimization_scope="global_all_q",
        q_sequence_evaluations=q_evals,
        mission_mode=mission_mode,
    )
    return win_plan, final_opt
