"""Supersynchronous 5-burn (4A+1P) continuous-thrust chain optimizer."""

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



from smart.services.thrust_direction import seed_yaw_for_attitude_mode
from smart.services.maneuver_strategy.config import (
    MISSION_MODE_SUPERSYNC_5BURN,
    MISSION_MODE_SUPERSYNC_NA1P,
    is_supersync_mode,
    resolve_mission_mode,
)
from smart.services.maneuver_strategy.ct_common import (
    _append_history,
    _best_from_grid,
    _continuous_raan_violation_and_signed,
    _continuous_terminal_lon_tolerance_deg,
    _evaluate_apogee_candidate,
    _failed_constraints,
    _final_candidate,
    _grid_values,
    _parameter_from_candidate,
    _plan_result_from_q_entry,
    _summarize_q_evaluation,
    run_global_q_competition,
)


def _evaluate_continuous_chain(
    config: dict[str, Any],
    burns: list[Any],
    apogee_q_sequence: tuple[int, ...],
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
    front_count = max(1, len(burns) - 2)

    for burn_position in range(front_count):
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
        r_seed_s, v_seed_s = _propagate_state_to_elapsed(config, r, v, elapsed_s, event_s)
        seed_yaw_deg = seed_yaw_for_attitude_mode(config, burn_idx, r_seed_s, v_seed_s, float(burn.alpha_deg))
        candidate = _evaluate_apogee_candidate(
            config,
            r,
            v,
            elapsed_s,
            mass_kg,
            burn,
            target_a_km,
            nominal_start_s,
            seed_yaw_deg,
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
                seed_yaw_deg,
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

    mv4_burn = burns[-2]
    final_burn = burns[-1]
    q_step4 = apogee_q_sequence[front_count - 1] + (1 if prev_pre_apsis else 0)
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


def optimize_continuous_thrust_chain_parameters(
    result: DesignManeuverResult,
    *,
    include_orbit_history: bool = True,
    final_step_override_s: float | None = None,
    optimization_scope: str = "single_q",
) -> ContinuousThrustOptimizationResult:
    config = normalize_design_maneuver_strategy_payload(result.config)
    _require_j2_enabled(config)
    burns = sorted(result.burns, key=lambda item: item.index)
    if len(burns) < 3:
        raise ValueError("超同步连续推力链路优化需要至少 3 次脉冲规划点火。")

    continuous_cfg = config["continuous_thrust_optimizer"]
    time_step_s = max(1.0, float(continuous_cfg["time_step_s"]))
    yaw_step_deg = max(0.001, float(continuous_cfg["yaw_step_deg"]))
    search_integration_step_s = max(1.0, float(continuous_cfg["search_integration_step_s"]))
    final_integration_step_s = max(
        0.5,
        float(final_step_override_s)
        if final_step_override_s is not None
        else float(continuous_cfg["final_integration_step_s"]),
    )
    front_count = len(burns) - 2
    phase_q = _phase_q_sequence(result, expected_front_count=front_count)
    apogee_q_sequence = tuple(phase_q[:-1])
    q_ap = int(phase_q[-1])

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
            for idx in config["apsis"].get("off_apsis_burn_indices", list(range(1, front_count + 1)))
            if 1 <= int(idx) <= front_count
        ]
        if max_offset > 1.0e-6 and candidate_indices:
            coarse_final_step_s = max(final_integration_step_s, 60.0)

            def rank_tuple(
                cand: tuple[list[ContinuousThrustManeuverParameter], list[str], float]
            ) -> tuple[float, float, float, float]:
                p_list, _f_list, prop = cand
                hc = evaluate_continuous_hard_constraints(config, p_list)
                term_e = float(p_list[-1].post_e) if p_list else 0.0
                return continuous_candidate_rank_key(
                    hc["passed"],
                    hc["violation_score"],
                    prop,
                    terminal_e=term_e,
                )

            best_cand = (parameters, failed, total_propellant)
            winning_offsets: dict[int, float] | None = None

            for burn_idx in candidate_indices:
                base_offsets = {idx_i: 0.0 for idx_i in range(1, front_count + 1)}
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
                if abs(coarse_final_step_s - final_integration_step_s) <= 1.0e-9:
                    full_cand = local_best
                    if rank_tuple(full_cand) < rank_tuple(best_cand):
                        best_cand = full_cand
                        winning_offsets = omap_final
                else:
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

    if include_orbit_history:
        history_rows, burn_states = _build_continuous_orbit_history_and_burn_states(config, parameters)
    else:
        history_rows, burn_states = [], {}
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
        selected_q_sequence=list(phase_q),
        optimization_scope=str(optimization_scope or "single_q"),
        mission_mode=MISSION_MODE_SUPERSYNC_5BURN,
    )


def optimize_supersync_5burn_continuous_strategy(
    config: dict[str, Any] | None,
    *,
    q_sequence: list[int] | tuple[int, ...] | str | None = None,
    plan_result: DesignManeuverResult | None = None,
    optimize_mode: str = "auto",
    max_candidates: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[DesignManeuverResult, ContinuousThrustOptimizationResult]:
    """Unified continuous-thrust optimization orchestrator.

    Supports two modes:
      - Mode A (Global Optimal across all feasible/eligible q sequences):
        when ``optimize_mode`` is ``"auto"`` or ``"global"`` and no explicit
        ``q_sequence`` or user pattern is specified.
      - Mode B (User-specified q sequence or single_plan):
        when ``q_sequence`` is provided, ``config["apsis"]["pattern_mode"] == "user"``,
        or ``optimize_mode`` is ``"user_q"`` / ``"single_plan"``.
    """
    from smart.services.maneuver_strategy.phase_planner import plan_design_maneuver_strategy
    from smart.services.maneuver_strategy.q_search import find_feasible_q_sequences

    if config is not None:
        cfg = normalize_design_maneuver_strategy_payload(config)
    elif plan_result is not None:
        cfg = normalize_design_maneuver_strategy_payload(plan_result.config)
    else:
        cfg = normalize_design_maneuver_strategy_payload({})

    mode_norm = str(optimize_mode or "auto").strip().lower()
    explicit_q = parse_q_sequence(q_sequence) if q_sequence not in (None, "", []) else []

    is_user_pattern = str(cfg["apsis"].get("pattern_mode", "auto")) == "user"
    cfg_q_aa = [int(v) for v in cfg["hard_constraint_planner"].get("q_AA_user", [])]
    cfg_q_ap = cfg["hard_constraint_planner"].get("q_AP_user")
    if is_user_pattern and cfg_q_aa and cfg_q_ap is not None:
        config_user_q = list(cfg_q_aa) + [int(cfg_q_ap)]
    elif is_user_pattern and cfg["apsis"].get("q_sequence_user"):
        seq_u = [int(v) for v in cfg["apsis"]["q_sequence_user"]]
        config_user_q = seq_u if len(seq_u) >= 2 else []
    else:
        config_user_q = []

    use_single_mode = (
        bool(explicit_q)
        or mode_norm in ("single_plan", "user_q")
        or (mode_norm == "auto" and is_user_pattern and (bool(config_user_q) or bool(cfg_q_aa)))
    )

    resolved_mode = resolve_mission_mode(cfg)
    if not is_supersync_mode(resolved_mode):
        resolved_mode = MISSION_MODE_SUPERSYNC_5BURN
    if use_single_mode:
        target_q = explicit_q or config_user_q
        if mode_norm == "single_plan" and not explicit_q and plan_result is not None:
            scope = "single_q"
            selected_plan = DesignManeuverResult(
                config=copy.deepcopy(cfg),
                summary=copy.deepcopy(plan_result.summary),
                burns=list(plan_result.burns),
                checks=list(plan_result.checks),
                warnings=list(plan_result.warnings),
            )
            target_q = list(_phase_q_sequence(selected_plan))
        else:
            scope = "user_q"
            user_cfg = apply_user_q_sequence_override(cfg, target_q, mission_mode=resolved_mode) if len(target_q) >= 2 else copy.deepcopy(cfg)
            selected_plan = None
            if plan_result is not None and target_q:
                if list(_phase_q_sequence(plan_result)) == target_q and len(plan_result.burns) >= 3:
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
                            selected_plan = _plan_result_from_q_entry(user_cfg, entry, plan_result, min_burns=3)
                            if selected_plan is not None:
                                break
            if selected_plan is None:
                if progress_callback is not None:
                    progress_callback(1, 3, f"正在生成指定 q 序列 {target_q} 脉冲初值...")
                selected_plan = plan_design_maneuver_strategy(user_cfg, mission_mode=resolved_mode)
                target_q = list(_phase_q_sequence(selected_plan))

        if progress_callback is not None:
            progress_callback(2, 3, f"正在执行指定 q 序列 {target_q} 连续推力高精度优化...")
        opt_res = optimize_continuous_thrust_chain_parameters(
            selected_plan,
            include_orbit_history=True,
            optimization_scope=scope,
        )
        hc = evaluate_continuous_hard_constraints(selected_plan.config, opt_res.parameters, mission_mode=resolved_mode)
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
            if len(q_seq) < 2 or q_key in seen_q:
                continue
            cand_plan = _plan_result_from_q_entry(cfg, entry, plan_result, min_burns=3)
            if cand_plan is not None:
                seen_q.add(q_key)
                candidates.append((q_seq, cand_plan))
        if not candidates and len(plan_result.burns) >= 3:
            pass

    if not candidates:
        if progress_callback is not None:
            progress_callback(1, 5, "正在扫描全部可行 q 序列脉冲初值...")
        q_entries = find_feasible_q_sequences(cfg, include_burns=True, mission_mode=resolved_mode)
        for entry in q_entries:
            q_seq = [int(v) for v in entry.get("q_sequence", [])]
            q_key = tuple(q_seq)
            if len(q_seq) < 2 or q_key in seen_q:
                continue
            cand_plan = _plan_result_from_q_entry(cfg, entry, plan_result, min_burns=3)
            if cand_plan is not None:
                seen_q.add(q_key)
                candidates.append((q_seq, cand_plan))

    if plan_result is not None and len(plan_result.burns) >= 3:
        base_q = list(_phase_q_sequence(plan_result))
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
        fallback_plan = plan_result if (plan_result is not None and len(plan_result.burns) >= 3) else plan_design_maneuver_strategy(cfg, mission_mode=resolved_mode)
        base_q = list(_phase_q_sequence(fallback_plan))
        candidates = [(base_q, fallback_plan)]

    return run_global_q_competition(
        cfg,
        candidates,
        optimize_continuous_thrust_chain_parameters,
        mission_mode=resolved_mode,
        max_candidates=max_candidates,
        progress_callback=progress_callback,
    )


def _phase_q_sequence(result: DesignManeuverResult, *, expected_front_count: int | None = None) -> tuple[int, ...]:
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
    front_n = expected_front_count if expected_front_count is not None else max(1, len(result.burns) - 2) if result.burns else 3
    if len(values) >= front_n + 1:
        q_aa = [max(1, v) for v in values[:front_n]]
        q_ap = max(0, values[front_n])
        return tuple(q_aa + [q_ap])
    q_aa = [max(1, values[i]) if i < len(values) else 3 for i in range(front_n)]
    q_ap = max(0, values[front_n]) if len(values) > front_n else 0
    return tuple(q_aa + [q_ap])


def _apogee_q_sequence(result: DesignManeuverResult) -> tuple[int, ...]:
    pq = _phase_q_sequence(result)
    return tuple(pq[:-1])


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
    mv4_seed_yaw_deg = seed_yaw_for_attitude_mode(config, int(mv4_burn.index), r_center, v_center, float(mv4_burn.alpha_deg))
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
                mv4_seed_yaw_deg + float(yaw_delta_deg),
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
            max_iters=9,
            max_doff=12.0,
            max_dyaw=4.0,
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
            candidate_offset = max(-60.0, min(60.0, best_offset + float(delta[0]) * scale))
            candidate_yaw = max(-25.0, min(25.0, best_yaw_delta + float(delta[1]) * scale))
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
    yaw_angle_deg = seed_yaw_for_attitude_mode(config, int(burn.index), r_anchor, v_anchor, float(burn.alpha_deg))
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
            burn_index=int(burn.index),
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


optimize_supersync_5burn_continuous_chain = optimize_continuous_thrust_chain_parameters
