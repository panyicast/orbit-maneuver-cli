"""Supersynchronous 5-burn (4A+1P) hard-constrained pulse maneuver planner."""

from __future__ import annotations

import copy
from dataclasses import asdict
import math
from datetime import timedelta
from itertools import product
from typing import Any

import numpy as np

try:
    from scipy.optimize import minimize, minimize_scalar
except Exception:  # pragma: no cover - optional runtime fallback
    minimize = None
    minimize_scalar = None

from .constants import BEIJING_OFFSET
from .config import (
    _burn_longitude_window,
    _first_post_a_control_km,
    _has_per_burn_longitude_window,
    _linear_range_excess,
    _number_pair,
    _per_burn_apsis_offset_min,
    _terminal_raan_constraint,
    _terminal_raan_delta_constraint,
)
from .constraints import pulse_raan_eligibility_margin_deg
from .models import DesignManeuverBurn, DesignManeuverResult
from .propagator import _alpha_from_local_horizontal_vector, _build_checks, _burn_time_for_delta_v, _cached_t0_and_gmst, _find_initial_burn_event, _in_window, _initial_raan_deg, _initial_state_km, _local_horizontal_basis, _local_horizontal_direction, _longitude_deg, _next_apsis, _next_apsis_numerical_j2_with_harvest, _orbit_period_min, _propagate_state_to_elapsed, _require_j2_enabled, _rv_to_coe, _solve_dv_for_target_a, _uniform_spread, _v51_state_fingerprint, _window_distance, _wrap180


from .pulse_common import (
    _v51_alpha_refinement_bounds,
    _v51_apogee_to_fixed_a_i,
    _v51_apogee_to_rp_i,
    _v51_apogee_to_rp_i_failure_message,
    _v51_build_feasible_q_sequences,
    _v51_burn_lon_grid,
    _v51_feasibility_violations,
    _v51_front_alpha_bounds,
    _v51_hard_objective,
    _v51_is_feasible,
    _v51_next_apsis_cached,
    _v51_optimize_front_alpha,
    _v51_phase_chain_rp_for_step,
    _v51_q_aa_candidates,
    _v51_rank_record,
    _v51_rp_from_x,
    _v51_template_points,
    _v51_unique_record_summaries,
    _v51_use_template_only_fast_path,
    _v51_validate_fixed_rp,
    _v51_variable_bounds,
)


def _plan_v51_hard_constrained(
    config: dict[str, Any],
    *,
    orbit_type: str,
    dv_total_est: float,
    design_dv: float,
    recommended_count: int,
    actual_count: int,
    user_count: int,
    warnings: list[str],
    feasibility_only: bool = False,
) -> DesignManeuverResult:
    initial = config["initial"]
    target = config["target"]
    earth = config["earth"]
    hard_cfg = config["hard_constraint_planner"]
    a0 = float(initial["a_km"])
    e0 = float(initial["e"])
    i0 = float(initial["i_deg"])
    a_target = float(target["a_km"])
    e_target = float(target["e"])
    i_target = float(target["i_deg"])
    re_km = float(earth["Re_km"])
    r_a0 = a0 * (1.0 + e0)
    h_a0 = r_a0 - re_km
    h_sync = a_target - re_km

    first_elapsed, first_r, first_v, first_lon = _find_initial_burn_event(config, *_initial_state_km(config), "A")
    reference = _v51_apogee_to_rp_i(config, first_r, first_v, a_target, i_target)
    if reference is None:
        raise RuntimeError(_v51_apogee_to_rp_i_failure_message(config, first_r, first_v, a_target, i_target))

    raw_design_dv = max(1.0, float(config["burn_limit"]["design_dv_per_burn_mps"]))
    v51_recommended_total = max(2, int(math.ceil(float(reference["dv_mps"]) / raw_design_dv)) + 1)
    q_aa_user = [int(value) for value in hard_cfg.get("q_AA_user", [])]
    sequence_drives_count = str(config["apsis"].get("pattern_mode", "auto")) == "user" and bool(q_aa_user)
    if sequence_drives_count:
        total_count = len(q_aa_user) + 2
        if user_count > 0 and user_count != total_count:
            warnings.append(f"用户 q 序列定义 {total_count} 次点火，已覆盖用户指定次数 {user_count}。")
    else:
        total_count = actual_count if user_count > 0 else v51_recommended_total
    total_count = max(2, total_count)
    n_apogee = total_count - 1
    front_count = max(0, n_apogee - 1)
    apsis_pattern = ["A"] * n_apogee + ["P"]

    fixed_rp: dict[int, float] = {}
    for key, hp in hard_cfg.get("fixed_hp_targets_km", {}).items():
        index = int(key)
        if 1 <= index <= front_count:
            fixed_rp[index] = re_km + float(hp)
    manual_first_control = _first_post_a_control_km(config)
    if manual_first_control is not None and front_count >= 1:
        pre_a_first, *_ = _rv_to_coe(first_r, first_v)
        target_post_a_first = pre_a_first + manual_first_control
        fixed_rp[1] = 2.0 * target_post_a_first - float(np.linalg.norm(first_r))
    _v51_validate_fixed_rp(config, fixed_rp, front_count)

    q_aa_candidates = _v51_q_aa_candidates(config, front_count)
    q_ap_candidates = (
        [int(hard_cfg["q_AP_user"])]
        if hard_cfg.get("q_AP_user") is not None
        else [int(value) for value in hard_cfg.get("q_AP_candidates", [0, 1, 2])]
    )
    starts = _v51_template_points(config, front_count, fixed_rp)
    bounds = _v51_variable_bounds(config, front_count, fixed_rp)
    variable_indices = [index for index in range(1, front_count + 1) if index not in fixed_rp]

    phase_starts_by_q: dict[tuple[tuple[int, ...], int], list[np.ndarray]] = {}
    is_user_pattern = str(config["apsis"].get("pattern_mode", "auto")) == "user"
    if is_user_pattern and q_aa_candidates:
        q_aa_to_test = q_aa_candidates[: max(1, int(hard_cfg["prefilter_top_k"]))]
        q_pairs_to_test: list[tuple[tuple[int, ...], int]] = [
            (q_aa, int(q_ap))
            for q_aa in q_aa_to_test
            for q_ap in sorted(q_ap_candidates, reverse=True)
        ]
    else:
        q_ranked: list[tuple[float, tuple[int, ...]]] = []
        for q_aa in q_aa_candidates:
            q_ranked.append(
                (
                    _v51_phase_chain_q_score(
                        config,
                        first=(first_elapsed, first_r, first_v, first_lon),
                        fixed_rp=fixed_rp,
                        q_aa=q_aa,
                    ),
                    q_aa,
                )
            )
        q_ranked.sort(key=lambda item: item[0])
        q_cap = 10 if fixed_rp else 5
        q_prefilter = min(q_cap, max(2, int(hard_cfg["prefilter_top_k"])))
        q_aa_to_test = [q_aa for _score, q_aa in q_ranked[:q_prefilter]]
        q_pairs_to_test = [
            (q_aa, int(q_ap))
            for q_aa in q_aa_to_test
            for q_ap in sorted(q_ap_candidates, reverse=True)
        ]
        if not feasibility_only:
            two_body_cfg = copy.deepcopy(config)
            two_body_cfg["_q_sequence_search_two_body"] = True
            two_body_hits = _v51_scan_feasible_q_sequences(
                two_body_cfg,
                first=(first_elapsed, first_r, first_v, first_lon),
                fixed_rp=fixed_rp,
                variable_indices=variable_indices,
                bounds=bounds,
                starts=starts,
                q_aa_candidates=q_aa_candidates,
                q_ap_candidates=q_ap_candidates,
                front_count=front_count,
                scan_all_q=True,
                ignore_terminal_i=True,
                ignore_raan=True,
            )
            seen_pairs = set(q_pairs_to_test)
            for hit in two_body_hits:
                seq = [int(v) for v in hit.get("q_sequence", [])]
                if len(seq) == front_count + 1:
                    pair = (tuple(seq[:-1]), int(seq[-1]))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        q_pairs_to_test.append(pair)

    def search_sequences(search_config: dict[str, Any]) -> tuple[
        list[dict[str, Any]],
        dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]],
    ]:
        search_records: list[dict[str, Any]] = []
        seq_front_alpha_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], float, int, int], tuple[float, float]] = {}
        seq_apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] = {}
        for q_aa, q_ap in q_pairs_to_test:
            q_pair_key = (q_aa, int(q_ap))
            if q_pair_key in phase_starts_by_q:
                phase_starts = phase_starts_by_q[q_pair_key]
            else:
                phase_starts = _v51_phase_chain_template_points(
                    search_config,
                    first=(first_elapsed, first_r, first_v, first_lon),
                    front_count=front_count,
                    fixed_rp=fixed_rp,
                    variable_indices=variable_indices,
                    bounds=bounds,
                    q_aa=q_aa,
                    q_ap=int(q_ap),
                )
                phase_starts_by_q[q_pair_key] = phase_starts
            search_records.extend(
                _v51_optimize_sequence(
                    search_config,
                    first=(first_elapsed, first_r, first_v, first_lon),
                    fixed_rp=fixed_rp,
                    variable_indices=variable_indices,
                    bounds=bounds,
                    starts=phase_starts or starts,
                    q_aa=q_aa,
                    q_ap=q_ap,
                    front_alpha_cache=seq_front_alpha_cache,
                    apsis_cache=seq_apsis_cache,
                )
            )
        return search_records, seq_apsis_cache

    expanded_front_alpha_search = False
    records, active_apsis_cache = search_sequences(config)
    failure_reasons = {str(rec.get("reason", "")) for rec in records if not rec.get("success")}
    if records and not any(rec.get("success") for rec in records) and failure_reasons == {"terminal apogee solve infeasible"}:
        expanded_config = copy.deepcopy(config)
        expanded_config["_expanded_front_alpha_search"] = True
        records, active_apsis_cache = search_sequences(expanded_config)
        expanded_front_alpha_search = True
    if not records:
        err = RuntimeError(
            f"超同步脉冲规划未生成可传播候选（已搜索 {len(q_pairs_to_test)} 组 q 候选，均无法建立有效轨道传播链）。"
        )
        setattr(
            err,
            "failure_details",
            {
                "phase": "supersync_pulse_search",
                "q_candidates_tested": int(len(q_pairs_to_test)),
                "records_count": 0,
                "expanded_front_alpha_search": bool(expanded_front_alpha_search),
            },
        )
        raise err
    records.sort(key=lambda rec: _v51_rank_record(config, rec))
    best = records[0]
    if not best.get("success"):
        reason_counts: dict[str, int] = {}
        for rec in records:
            if not rec.get("success"):
                r_txt = str(rec.get("reason") or "unknown")
                reason_counts[r_txt] = reason_counts.get(r_txt, 0) + 1
        top_reasons = sorted(reason_counts.items(), key=lambda kv: kv[1], reverse=True)
        breakdown = "；".join(f"{r} ({c}次)" for r, c in top_reasons[:5])
        primary_reason = str(best.get("reason") or "没有成功候选")
        err = RuntimeError(
            f"超同步脉冲规划失败：{primary_reason}（共评估 {len(records)} 个候选，无可行解；失败分布：{breakdown}）"
        )
        setattr(
            err,
            "failure_details",
            {
                "phase": "supersync_pulse_search",
                "q_candidates_tested": int(len(q_pairs_to_test)),
                "records_count": int(len(records)),
                "expanded_front_alpha_search": bool(expanded_front_alpha_search),
                "primary_reason": primary_reason,
                "reason_counts": reason_counts,
            },
        )
        raise err
    off_apsis_search: dict[str, Any] = {"enabled": False}
    best_violations = _v51_feasibility_violations(config, best)
    raan_enabled, _ = _terminal_raan_constraint(config)
    raan_delta_enabled, _ = _terminal_raan_delta_constraint(config)
    need_off_apsis = (
        not feasibility_only
        and bool(config["apsis"].get("allow_off_apsis_burn", False))
        and (raan_enabled or raan_delta_enabled)
        and (
            best_violations.get("terminal_raan_excess_deg", 0.0) > 1.0e-9
            or best_violations.get("terminal_raan_delta_excess_deg", 0.0) > 1.0e-9
        )
    )
    if need_off_apsis:
        off_apsis_best, off_apsis_search = _v51_optimize_single_burn_off_apsis(
            config,
            first=(first_elapsed, first_r, first_v, first_lon),
            fixed_rp=fixed_rp,
            variable_indices=variable_indices,
            bounds=bounds,
            front_count=front_count,
            records=records,
            apsis_cache=active_apsis_cache,
        )
        if off_apsis_best is not None:
            records.insert(0, off_apsis_best)
            records.sort(key=lambda rec: _v51_rank_record(config, rec))
            best = records[0]

    if not feasibility_only:
        yaw_refined = _v51_refine_yaw_fixed_post_a(
            config,
            first=(first_elapsed, first_r, first_v, first_lon),
            best=best,
            apsis_cache=active_apsis_cache,
        )
        if yaw_refined is not None:
            best = yaw_refined
            records.insert(0, yaw_refined)

    best_violations = _v51_feasibility_violations(config, best)
    feasible = _v51_is_feasible(config, best)
    feasible_count = sum(1 for rec in records if rec.get("success") and _v51_is_feasible(config, rec))
    if not feasible:
        warnings.append(f"V5.1 完整 J2 数值传播未找到完全满足硬约束的候选；已返回最小违约量候选: {best_violations}")
    unique_records = _v51_unique_record_summaries(config, records)
    feasible_q_sequences = _v51_build_feasible_q_sequences(
        config,
        records,
        include_infeasible_user=is_user_pattern,
    )

    burns = list(best["burns"])
    checks = _build_checks(config, burns, ignore_uniform=True)
    terminal_a = burns[-1].post_a_km if burns else a0
    terminal_e = burns[-1].post_e if burns else e0
    terminal_i = burns[-1].post_i_deg if burns else i0
    terminal_raan = float(burns[-1].post_raan_deg) if burns else 0.0
    terminal_raan_delta = _wrap180(terminal_raan - _initial_raan_deg(config)) if burns else 0.0
    terminal_errors = {
        "a_km": terminal_a - a_target,
        "e": terminal_e - e_target,
        "i_deg": terminal_i - i_target,
        "lon_deg": _wrap180((burns[-1].longitude_deg_e if burns else 0.0) - float(target["lon_degE"])),
        "raan_excess_deg": float(best_violations.get("terminal_raan_excess_deg", 0.0)),
        "raan_delta_excess_deg": float(best_violations.get("terminal_raan_delta_excess_deg", 0.0)),
    }
    max_duration = max((burn.total_burn_time_min for burn in burns), default=0.0)
    summary = {
        "initial_apogee_altitude_km": h_a0,
        "sync_altitude_km": h_sync,
        "orbit_type": orbit_type,
        "estimated_total_delta_v_mps": dv_total_est,
        "design_single_burn_delta_v_mps": design_dv,
        "reference_apogee_delta_v_mps": float(reference["dv_mps"]),
        "recommended_count": v51_recommended_total if user_count <= 0 else recommended_count,
        "user_count": user_count,
        "actual_count": total_count,
        "apsis_pattern": ",".join(apsis_pattern),
        "q_sequence": ",".join([str(value) for value in best["q_AA"]] + [str(best["q_AP"])]),
        "phase_optimized": True,
        "phase_delta_v_optimized": True,
        "phase_alpha_optimized": True,
        "optimized_propellant_kg": sum(burn.propellant_kg for burn in burns),
        "phase_lon_error_before_deg": None,
        "duration_ok": max_duration <= float(config["burn_limit"]["max_total_burn_time_min"]) + 1.0e-9,
        "longitude_ok": all(burn.longitude_ok for burn in burns),
        "terminal_raan_deg": terminal_raan,
        "raan_ok": float(best_violations.get("terminal_raan_excess_deg", 0.0)) <= 1.0e-9,
        "terminal_raan_delta_deg": terminal_raan_delta,
        "raan_delta_ok": float(best_violations.get("terminal_raan_delta_excess_deg", 0.0)) <= 1.0e-9,
        "uniform_spread_mps": _uniform_spread([burn.delta_v_mps for burn in burns if burn.apsis == "A"]),
        "uniform_ok": True,
        "terminal_errors": terminal_errors,
        "phase_diagnostics": {
            "optimizer_method": "V5.1 hard-constrained",
            "hard_constraint_feasible": feasible,
            "hard_constraint_violations": best_violations,
            "q_total_candidates": len(q_aa_candidates) * len(q_ap_candidates),
            "q_tested_fast": len(q_pairs_to_test),
            "q_tested_slsqp": 0,
            "expanded_front_alpha_search": expanded_front_alpha_search,
            "feasible_solutions": feasible_count,
            "best_q_sequence": list(best["q_AA"]) + [int(best["q_AP"])],
            "fixed_hp_targets_km": {
                str(index): fixed_rp[index] - re_km for index in sorted(fixed_rp)
            },
            "optimized_hp_targets_km": [float(value) - re_km for value in best["rp_targets_km"]],
            "yaw_refinement": best.get(
                "yaw_refinement",
                {
                    "enabled": False,
                    "method": None,
                    "saved_propellant_kg": 0.0,
                },
            ),
            "off_apsis_search": off_apsis_search,
            "top_candidates": unique_records,
            "feasible_q_sequences": feasible_q_sequences,
        },
    }
    return DesignManeuverResult(config=config, summary=summary, burns=burns, checks=checks, warnings=warnings)


def _v51_preferred_rp_schedule(
    config: dict[str, Any],
    front_count: int,
    fixed_rp: dict[int, float],
    apogee_radius: float,
) -> list[float]:
    rp0 = float(config["initial"]["a_km"]) * (1.0 - float(config["initial"]["e"]))
    target_rp = float(config["target"]["a_km"]) * (1.0 - float(config["target"]["e"]))
    if front_count == 3:
        span = max(1.0, target_rp - rp0)
        return [rp0 + f * span for f in (0.105, 0.229, 0.491)]
    mu = float(config["earth"]["mu_km3_s2"])
    ra_eff = max(apogee_radius, target_rp + 1.0)

    def _v_at_rp(rp_val: float) -> float:
        return math.sqrt(max(1.0e-9, mu * (2.0 / ra_eff - 2.0 / (ra_eff + rp_val))))

    anchors: list[tuple[int, float]] = [(0, rp0)]
    for k_fix in sorted(fixed_rp):
        if 1 <= k_fix <= front_count:
            anchors.append((k_fix, float(fixed_rp[k_fix])))
    anchors.append((front_count + 1, target_rp))

    pref = [0.0] * front_count
    for seg_i in range(len(anchors) - 1):
        i_lo, rp_lo = anchors[seg_i]
        i_hi, rp_hi = anchors[seg_i + 1]
        if 1 <= i_lo <= front_count:
            pref[i_lo - 1] = rp_lo
        v_lo = _v_at_rp(rp_lo)
        v_hi = _v_at_rp(rp_hi)
        span_steps = max(1, i_hi - i_lo)
        for step_k in range(1, span_steps):
            idx_burn = i_lo + step_k
            if not (1 <= idx_burn <= front_count):
                continue
            vk = v_lo + (step_k / float(span_steps)) * (v_hi - v_lo)
            denom = 2.0 / ra_eff - (vk * vk) / mu
            if denom > 1.0e-12:
                rpk = 2.0 / denom - ra_eff
            else:
                rpk = rp_lo + (rp_hi - rp_lo) * (step_k / float(span_steps))
            pref[idx_burn - 1] = max(rp_lo + 100.0, min(rp_hi - 100.0, rpk))
    return pref


def _v51_phase_chain_template_points(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    front_count: int,
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    bounds: list[tuple[float, float]],
    q_aa: tuple[int, ...],
    q_ap: int,
) -> list[np.ndarray]:
    if front_count < 1 or len(q_aa) != front_count or not variable_indices:
        return []
    _elapsed, first_r, _first_v, first_lon = first
    apogee_radius = float(np.linalg.norm(first_r))
    rp0 = float(config["initial"]["a_km"]) * (1.0 - float(config["initial"]["e"]))
    target_rp = float(config["target"]["a_km"]) * (1.0 - float(config["target"]["e"]))
    span = max(1.0, target_rp - rp0)
    mu = float(config["earth"]["mu_km3_s2"])
    earth_rot_deg_per_min = math.degrees(float(config["earth"]["omega_e_rad_s"]) * 60.0)
    supersync_cfg = config.get("supersynchronous_transfer", {})
    if bool(supersync_cfg.get("tail_fixed_enabled", True)) and float(supersync_cfg.get("a_tail_apogee_plus_fixed_km", 0.0)) > 0.0:
        a_tail_est = float(supersync_cfg["a_tail_apogee_plus_fixed_km"])
    else:
        a_tail_est = 0.5 * (apogee_radius + target_rp)
    t_tail_min = 2.0 * math.pi * math.sqrt(max(1.0, a_tail_est**3 / mu)) / 60.0
    target_lon_deg = float(config["target"]["lon_degE"])
    lon_last_ideal = (target_lon_deg - 180.0 + earth_rot_deg_per_min * (float(q_ap) + 0.5) * t_tail_min) % 360.0

    if front_count != 3:
        pref_rps = _v51_preferred_rp_schedule(config, front_count, fixed_rp, apogee_radius)
        pref_fracs = [(val - rp0) / span for val in pref_rps]
        grid_n = 25 if front_count <= 2 else 17
        wins = [_burn_longitude_window(config, burn_idx, kind="planning") for burn_idx in range(2, front_count + 2)]
        grids = [_v51_burn_lon_grid(config, burn_idx, grid_n) for burn_idx in range(2, front_count + 2)]
        if _in_window(lon_last_ideal, wins[-1]):
            grids[-1] = [lon_last_ideal] + [val for val in grids[-1] if abs(_wrap180(val - lon_last_ideal)) > 0.5]

        # Beam search over front_count phase steps: state = (score, prev_lon, rp_list, lon_list)
        beam: list[tuple[float, float, list[float], list[float]]] = [(0.0, float(first_lon), [], [])]
        beam_width = 60 if front_count <= 3 else 40
        for step_idx in range(front_count):
            burn_num = step_idx + 1
            q_step = int(q_aa[step_idx])
            win_next = wins[step_idx]
            next_grid = grids[step_idx]
            pref_rp = pref_rps[step_idx]
            pref_f = pref_fracs[step_idx]
            is_last = step_idx == front_count - 1
            next_beam: list[tuple[float, float, list[float], list[float]]] = []
            for acc_score, prev_lon, rp_list, lon_list in beam:
                prev_rp = rp_list[-1] if rp_list else rp0
                if burn_num in fixed_rp:
                    rp_val = float(fixed_rp[burn_num])
                    if not (prev_rp + 1.0 <= rp_val <= target_rp - 1.0):
                        continue
                    a_step = 0.5 * (apogee_radius + rp_val)
                    p_min = 2.0 * math.pi * math.sqrt(max(1.0, a_step**3 / mu)) / 60.0
                    lon_next = (prev_lon - earth_rot_deg_per_min * float(q_step) * p_min) % 360.0
                    step_pen = (_window_distance(lon_next, win_next) ** 2) / 1.0e4
                    if is_last:
                        step_pen += (_wrap180(lon_next - lon_last_ideal) / 45.0) ** 2
                    next_beam.append((acc_score + step_pen, lon_next, rp_list + [rp_val], lon_list + [lon_next]))
                else:
                    for lon_next in next_grid:
                        rp_val = _v51_phase_chain_rp_for_step(
                            config,
                            prev_lon,
                            lon_next,
                            q_step,
                            apogee_radius,
                            preferred_rp_km=pref_rp,
                        )
                        if rp_val is None or rp_val <= prev_rp + 50.0 or rp_val >= target_rp - 50.0:
                            continue
                        frac = (rp_val - rp0) / span
                        step_pen = (frac - pref_f) ** 2 + (_window_distance(lon_next, win_next) ** 2) / 1.0e4
                        if is_last:
                            step_pen += (_wrap180(lon_next - lon_last_ideal) / 45.0) ** 2
                        next_beam.append((acc_score + step_pen, lon_next, rp_list + [rp_val], lon_list + [lon_next]))
            if not next_beam:
                return []
            next_beam.sort(key=lambda item: item[0])
            beam = next_beam[:beam_width]

        result_gen: list[np.ndarray] = []
        seen_gen: set[tuple[float, ...]] = set()
        limit_gen = min(3, max(1, int(config["hard_constraint_planner"]["max_local_starts_per_sequence"])))
        for _sc, _ln, rp_full, _lons in beam:
            x = np.asarray([rp_full[index - 1] for index in variable_indices], dtype=float)
            if any(float(val) < low - 1.0e-6 or float(val) > high + 1.0e-6 for val, (low, high) in zip(x, bounds)):
                continue
            key = tuple(round(float(val), 1) for val in x)
            if key in seen_gen:
                continue
            seen_gen.add(key)
            result_gen.append(x)
            if len(result_gen) >= limit_gen:
                break
        return result_gen

    grid2 = _v51_burn_lon_grid(config, 2, 25)
    grid3 = _v51_burn_lon_grid(config, 3, 25)
    grid4 = _v51_burn_lon_grid(config, 4, 25)
    win2 = _burn_longitude_window(config, 2, kind="planning")
    win3 = _burn_longitude_window(config, 3, kind="planning")
    win4 = _burn_longitude_window(config, 4, kind="planning")

    lon4_ideal = lon_last_ideal
    if _in_window(lon4_ideal, win4):
        grid4 = [lon4_ideal] + [val for val in grid4 if abs(_wrap180(val - lon4_ideal)) > 0.5]

    pref_rp1 = rp0 + 0.105 * span
    pref_rp2 = rp0 + 0.229 * span
    pref_rp3 = rp0 + 0.491 * span

    if 1 in fixed_rp:
        rp1_fixed = float(fixed_rp[1])
        a1 = 0.5 * (apogee_radius + rp1_fixed)
        period1_min = 2.0 * math.pi * math.sqrt(max(1.0, a1**3 / mu)) / 60.0
        lon2_fixed = (first_lon - earth_rot_deg_per_min * float(q_aa[0]) * period1_min) % 360.0
        lon2_grid = [lon2_fixed]
        rp1_by_lon2 = [rp1_fixed]
    else:
        lon2_grid = grid2
        rp1_by_lon2 = [
            _v51_phase_chain_rp_for_step(
                config,
                first_lon,
                lon2,
                int(q_aa[0]),
                apogee_radius,
                preferred_rp_km=pref_rp1,
            )
            for lon2 in lon2_grid
        ]

    rp2_by_lons = [
        [
            _v51_phase_chain_rp_for_step(
                config,
                lon2,
                lon3,
                int(q_aa[1]),
                apogee_radius,
                preferred_rp_km=pref_rp2,
            )
            for lon3 in grid3
        ]
        for lon2 in lon2_grid
    ]
    rp3_by_lons = [
        [
            _v51_phase_chain_rp_for_step(
                config,
                lon3,
                lon4,
                int(q_aa[2]),
                apogee_radius,
                preferred_rp_km=pref_rp3,
            )
            for lon4 in grid4
        ]
        for lon3 in grid3
    ]

    candidates: list[tuple[float, np.ndarray]] = []
    for lon2_index, lon2 in enumerate(lon2_grid):
        rp1 = rp1_by_lon2[lon2_index]
        if rp1 is None:
            continue
        for lon3_index, lon3 in enumerate(grid3):
            rp2 = rp2_by_lons[lon2_index][lon3_index]
            if rp2 is None:
                continue
            for lon4_index, lon4 in enumerate(grid4):
                rp3 = rp3_by_lons[lon3_index][lon4_index]
                if rp3 is None:
                    continue
                full = [rp1, rp2, rp3]
                for index, value in fixed_rp.items():
                    full[index - 1] = value
                rp_full: list[float] = []
                previous = rp0 + 50.0
                rejected = False
                for index, raw in enumerate(full, start=1):
                    low = max(previous + 50.0, rp0 + 50.0)
                    high = target_rp - 50.0
                    if index in fixed_rp:
                        value = float(raw)
                        if not (low - 50.0 <= value <= high + 50.0):
                            rejected = True
                            break
                    else:
                        value = min(max(float(raw), low), high)
                    rp_full.append(value)
                    previous = value
                if rejected:
                    continue
                x = np.asarray([rp_full[index - 1] for index in variable_indices], dtype=float)
                if any(float(value) < low - 1.0e-6 or float(value) > high + 1.0e-6 for value, (low, high) in zip(x, bounds)):
                    continue
                fractions = [(value - rp0) / span for value in rp_full]
                fraction_penalty = sum((value - target) ** 2 for value, target in zip(fractions, (0.105, 0.229, 0.491)))
                terminal_lon_penalty = (_wrap180(lon4 - lon4_ideal) / 45.0) ** 2
                window_penalty = (
                    _window_distance(lon2, win2) ** 2
                    + _window_distance(lon3, win3) ** 2
                    + _window_distance(lon4, win4) ** 2
                ) / 1.0e4
                candidates.append((fraction_penalty + terminal_lon_penalty + window_penalty, x))
    candidates.sort(key=lambda item: item[0])
    result: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    limit = min(2, max(1, int(config["hard_constraint_planner"]["max_local_starts_per_sequence"])))
    for _score, x in candidates:
        key = tuple(round(float(value), 1) for value in x)
        if key in seen:
            continue
        seen.add(key)
        result.append(x)
        if len(result) >= limit:
            break
    return result


def _v51_phase_chain_q_score(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    fixed_rp: dict[int, float],
    q_aa: tuple[int, ...],
) -> float:
    if len(q_aa) < 1:
        return 1.0e9
    _elapsed, first_r, _first_v, first_lon = first
    rp0 = float(config["initial"]["a_km"]) * (1.0 - float(config["initial"]["e"]))
    apogee_radius = float(np.linalg.norm(first_r))
    mu = float(config["earth"]["mu_km3_s2"])
    earth_rot_deg_per_min = math.degrees(float(config["earth"]["omega_e_rad_s"]) * 60.0)
    pref_rps = _v51_preferred_rp_schedule(config, len(q_aa), fixed_rp, apogee_radius)
    lon = float(first_lon)
    previous_rp = rp0
    score = 0.0
    for index, (pref_rp, q) in enumerate(zip(pref_rps, q_aa), start=1):
        rp = float(fixed_rp.get(index, pref_rp))
        if rp <= previous_rp + 1.0:
            score += 1.0e6
        previous_rp = rp
        a_km = 0.5 * (apogee_radius + rp)
        period_min = 2.0 * math.pi * math.sqrt(max(1.0, a_km**3 / mu)) / 60.0
        lon = (lon - earth_rot_deg_per_min * float(q) * period_min) % 360.0
        score += _window_distance(lon, _burn_longitude_window(config, index + 1, kind="planning")) ** 2
    return score


def _v51_terminal_perigee_burn(config: dict[str, Any], r: np.ndarray, v: np.ndarray) -> dict[str, Any]:
    radius = float(np.linalg.norm(r))
    speed = float(np.linalg.norm(v))
    if speed <= 0.0:
        raise RuntimeError("终端近地点速度无效，无法反解 Δv。")
    target_a_km = float(config["target"]["a_km"])
    retrograde = -v / speed
    alpha_deg = _alpha_from_local_horizontal_vector(r, retrograde)
    dv_mps = _solve_dv_for_target_a(r, v, alpha_deg, target_a_km)
    if dv_mps is None:
        v_required = math.sqrt(float(config["earth"]["mu_km3_s2"]) / radius)
        dv_vec = (v_required / speed - 1.0) * v
    else:
        dv_vec = (dv_mps / 1000.0) * _local_horizontal_direction(r, alpha_deg)
    return {
        "dv_mps": float(np.linalg.norm(dv_vec) * 1000.0),
        "alpha_deg": _alpha_from_local_horizontal_vector(r, dv_vec),
        "v_plus": v + dv_vec,
    }


def _v51_simulate_candidate(
    config: dict[str, Any],
    first: tuple[float, np.ndarray, np.ndarray, float],
    rp_targets_km: list[float],
    q_aa: tuple[int, ...],
    q_ap: int,
    front_alpha_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], float, int, int], tuple[float, float]] | None = None,
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
    apsis_offsets_min: dict[int, float] | None = None,
) -> dict[str, Any]:
    elapsed_s, r, v, _lon = first
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    mass = float(config["initial"]["m0_kg"])
    burns: list[DesignManeuverBurn] = []
    cache = front_alpha_cache if front_alpha_cache is not None else {}

    def append_burn(
        *,
        index: int,
        burn_type: str,
        apsis: str,
        elapsed: float,
        r_pre: np.ndarray,
        v_pre: np.ndarray,
        dv_mps: float,
        alpha_deg: float,
        v_plus: np.ndarray,
        target_post_a: float | None,
        flight_revolution: int,
        apsis_offset_min: float = 0.0,
    ) -> None:
        nonlocal mass
        pre_a, *_ = _rv_to_coe(r_pre, v_pre)
        post_a, post_e, post_i_rad, post_raan_rad, *_ = _rv_to_coe(r_pre, v_plus)
        burn_time = _burn_time_for_delta_v(config, mass, dv_mps)
        mass = max(1.0, mass - burn_time["propellant_kg"])
        lon = _longitude_deg(config, r_pre, elapsed)
        t0_dt, _theta0 = _cached_t0_and_gmst(str(config["initial"]["t0_epoch"]))
        timestamp = t0_dt + timedelta(seconds=elapsed)
        longitude_ok = _in_window(lon, _burn_longitude_window(config, index, kind="planning"))
        burns.append(
            DesignManeuverBurn(
                index=index,
                burn_type=burn_type,
                apsis=apsis,
                elapsed_min=elapsed / 60.0,
                beijing_time=(timestamp + BEIJING_OFFSET).strftime("%Y-%m-%d %H:%M:%S.%f"),
                longitude_deg_e=lon,
                delta_v_mps=dv_mps,
                alpha_deg=alpha_deg,
                target_post_a_km=target_post_a,
                total_burn_time_min=burn_time["total_burn_time_min"],
                propellant_kg=burn_time["propellant_kg"],
                post_a_km=post_a,
                post_e=post_e,
                post_i_deg=math.degrees(post_i_rad),
                duration_ok=burn_time["total_burn_time_min"] <= float(config["burn_limit"]["max_total_burn_time_min"]) + 1.0e-9,
                longitude_ok=longitude_ok,
                flight_revolution=flight_revolution,
                position_label="远地点" if apsis == "A" else "近地点",
                orbit_period_min=_orbit_period_min(config, post_a),
                post_mass_kg=mass,
                semi_major_axis_control_km=post_a - pre_a,
                post_raan_deg=math.degrees(post_raan_rad) % 360.0,
                apsis_offset_min=float(apsis_offset_min),
            )
        )

    flight_revolution = 2
    for index, rp_target in enumerate(rp_targets_km, start=1):
        q_next = int(q_aa[index - 1])
        offset_min = (
            float(apsis_offsets_min[index])
            if (apsis_offsets_min is not None and index in apsis_offsets_min)
            else _per_burn_apsis_offset_min(config, index)
        )
        if abs(offset_min) > 1.0e-9:
            burn_elapsed = max(60.0, elapsed_s + offset_min * 60.0)
            r_burn, v_burn = _propagate_state_to_elapsed(config, r, v, elapsed_s, burn_elapsed)
            actual_offset_min = (burn_elapsed - elapsed_s) / 60.0
        else:
            burn_elapsed, r_burn, v_burn = elapsed_s, r, v
            actual_offset_min = 0.0
        dv_mps, alpha_deg = _v51_optimize_front_alpha(
            config,
            r_burn,
            v_burn,
            burn_elapsed,
            rp_target,
            q_next,
            index,
            cache,
            apsis_cache=apsis_cache,
        )
        v_after = v_burn + (dv_mps / 1000.0) * _local_horizontal_direction(r_burn, alpha_deg)
        append_burn(
            index=index,
            burn_type="front",
            apsis="A",
            elapsed=burn_elapsed,
            r_pre=r_burn,
            v_pre=v_burn,
            dv_mps=dv_mps,
            alpha_deg=alpha_deg,
            v_plus=v_after,
            target_post_a=0.5 * (float(np.linalg.norm(r_burn)) + rp_target),
            flight_revolution=flight_revolution,
            apsis_offset_min=actual_offset_min,
        )
        q_step = q_next + 1 if (actual_offset_min < -1.0e-6 and float(np.dot(r_burn, v_after)) > 0.0) else q_next
        elapsed_s, r, v = _v51_next_apsis_cached(config, r_burn, v_after, burn_elapsed, "A", q_step, apsis_cache)
        flight_revolution += q_next

    terminal = _v51_apogee_to_rp_i(config, r, v, float(config["target"]["a_km"]), float(config["target"]["i_deg"]))
    if terminal is None:
        return {"success": False, "reason": "terminal apogee solve infeasible"}
    terminal_index = len(rp_targets_km) + 1
    append_burn(
        index=terminal_index,
        burn_type="terminal_apogee",
        apsis="A",
        elapsed=elapsed_s,
        r_pre=r,
        v_pre=v,
        dv_mps=float(terminal["dv_mps"]),
        alpha_deg=float(terminal["alpha_deg"]),
        v_plus=np.asarray(terminal["v_plus"], dtype=float),
        target_post_a=float(terminal["post_a_km"]),
        flight_revolution=flight_revolution,
    )
    r_after = r.copy()
    v_after = np.asarray(terminal["v_plus"], dtype=float)
    elapsed_p, r_p, v_p = _v51_next_apsis_cached(config, r_after, v_after, elapsed_s, "P", int(q_ap) + 1, apsis_cache)
    circ = _v51_terminal_perigee_burn(config, r_p, v_p)
    append_burn(
        index=terminal_index + 1,
        burn_type="terminal_perigee",
        apsis="P",
        elapsed=elapsed_p,
        r_pre=r_p,
        v_pre=v_p,
        dv_mps=float(circ["dv_mps"]),
        alpha_deg=float(circ["alpha_deg"]),
        v_plus=np.asarray(circ["v_plus"], dtype=float),
        target_post_a=float(config["target"]["a_km"]),
        flight_revolution=flight_revolution + int(q_ap),
    )

    final = burns[-1]
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
    raan_delta_deg = _wrap180(final.post_raan_deg - _initial_raan_deg(config))
    return {
        "success": True,
        "q_AA": list(q_aa),
        "q_AP": int(q_ap),
        "rp_targets_km": [float(value) for value in rp_targets_km],
        "burns": burns,
        "terminal": {
            "a_error_km": final.post_a_km - float(config["target"]["a_km"]),
            "e_error": final.post_e - float(config["target"]["e"]),
            "i_error_deg": final.post_i_deg - float(config["target"]["i_deg"]),
            "lon_error_deg": _wrap180(final.longitude_deg_e - float(config["target"]["lon_degE"])),
            "post_raan_deg": float(final.post_raan_deg),
            "raan_excess_deg": _window_distance(final.post_raan_deg, raan_window) if raan_enabled else 0.0,
            "raan_delta_deg": raan_delta_deg,
            "raan_delta_excess_deg": _linear_range_excess(raan_delta_deg, raan_delta_window) if raan_delta_enabled else 0.0,
            "total_dv_mps": sum(burn.delta_v_mps for burn in burns),
            "total_propellant_kg": sum(burn.propellant_kg for burn in burns),
            "max_total_burn_min": max(burn.total_burn_time_min for burn in burns),
            "max_raw_window_excess_deg": max(
                _window_distance(burn.longitude_deg_e, _burn_longitude_window(config, burn.index, kind="raw"))
                for burn in burns
            ),
            "max_planning_window_excess_deg": max(
                _window_distance(burn.longitude_deg_e, _burn_longitude_window(config, burn.index, kind="planning"))
                for burn in burns
            ),
        },
    }


def _v51_simulate_fixed_post_a_alpha_candidate(
    config: dict[str, Any],
    first: tuple[float, np.ndarray, np.ndarray, float],
    target_post_a_values: list[float],
    alpha_values: list[float],
    q_aa: tuple[int, ...],
    q_ap: int,
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
    apsis_offsets_min: dict[int, float] | None = None,
) -> dict[str, Any]:
    if len(target_post_a_values) < 2 or len(alpha_values) != len(target_post_a_values) - 2:
        return {"success": False, "reason": "fixed post-a alpha candidate dimension mismatch"}
    elapsed_s, r, v, _lon = first
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    mass = float(config["initial"]["m0_kg"])
    burns: list[DesignManeuverBurn] = []
    n_burns = len(alpha_values)
    n_front = len(alpha_values)
    n_burns = len(target_post_a_values)
    n_apogee = n_burns - 1

    def append_burn(
        *,
        index: int,
        burn_type: str,
        apsis: str,
        elapsed: float,
        r_pre: np.ndarray,
        v_pre: np.ndarray,
        dv_mps: float,
        alpha_deg: float,
        v_plus: np.ndarray,
        target_post_a: float,
        flight_revolution: int,
        apsis_offset_min: float = 0.0,
    ) -> None:
        nonlocal mass
        pre_a, *_ = _rv_to_coe(r_pre, v_pre)
        post_a, post_e, post_i_rad, post_raan_rad, *_ = _rv_to_coe(r_pre, v_plus)
        burn_time = _burn_time_for_delta_v(config, mass, dv_mps)
        mass = max(1.0, mass - burn_time["propellant_kg"])
        lon = _longitude_deg(config, r_pre, elapsed)
        t0_dt, _theta0 = _cached_t0_and_gmst(str(config["initial"]["t0_epoch"]))
        timestamp = t0_dt + timedelta(seconds=elapsed)
        burns.append(
            DesignManeuverBurn(
                index=index,
                burn_type=burn_type,
                apsis=apsis,
                elapsed_min=elapsed / 60.0,
                beijing_time=(timestamp + BEIJING_OFFSET).strftime("%Y-%m-%d %H:%M:%S.%f"),
                longitude_deg_e=lon,
                delta_v_mps=dv_mps,
                alpha_deg=alpha_deg,
                target_post_a_km=target_post_a,
                total_burn_time_min=burn_time["total_burn_time_min"],
                propellant_kg=burn_time["propellant_kg"],
                post_a_km=post_a,
                post_e=post_e,
                post_i_deg=math.degrees(post_i_rad),
                duration_ok=burn_time["total_burn_time_min"] <= float(config["burn_limit"]["max_total_burn_time_min"]) + 1.0e-9,
                longitude_ok=_in_window(lon, _burn_longitude_window(config, index, kind="planning")),
                flight_revolution=flight_revolution,
                position_label="远地点" if apsis == "A" else "近地点",
                orbit_period_min=_orbit_period_min(config, post_a),
                post_mass_kg=mass,
                semi_major_axis_control_km=post_a - pre_a,
                post_raan_deg=math.degrees(post_raan_rad) % 360.0,
                apsis_offset_min=float(apsis_offset_min),
            )
        )

    flight_revolution = 2
    for index, target_post_a in enumerate(target_post_a_values, start=1):
        actual_offset_min = 0.0
        if index <= n_front:
            apsis = "A"
            burn_type = "front"
            alpha_deg = float(alpha_values[index - 1])
            offset_min = (
                float(apsis_offsets_min[index])
                if (apsis_offsets_min is not None and index in apsis_offsets_min)
                else _per_burn_apsis_offset_min(config, index)
            )
            if abs(offset_min) > 1.0e-9:
                burn_elapsed = max(60.0, elapsed_s + offset_min * 60.0)
                r_burn, v_burn = _propagate_state_to_elapsed(config, r, v, elapsed_s, burn_elapsed)
                actual_offset_min = (burn_elapsed - elapsed_s) / 60.0
            else:
                burn_elapsed, r_burn, v_burn = elapsed_s, r, v
            dv_mps = _solve_dv_for_target_a(r_burn, v_burn, alpha_deg, float(target_post_a))
            if dv_mps is None:
                return {"success": False, "reason": f"fixed post-a yaw solve failed at burn {index}"}
            v_after = v_burn + (float(dv_mps) / 1000.0) * _local_horizontal_direction(r_burn, alpha_deg)
        elif index == n_apogee:
            apsis = "A"
            burn_type = "terminal_apogee"
            burn_elapsed, r_burn, v_burn = elapsed_s, r, v
            terminal = _v51_apogee_to_fixed_a_i(config, r_burn, v_burn, float(target_post_a), float(config["target"]["i_deg"]))
            if terminal is None:
                return {"success": False, "reason": "fixed post-a terminal inclination solve failed"}
            dv_mps = float(terminal["dv_mps"])
            alpha_deg = float(terminal["alpha_deg"])
            v_after = np.asarray(terminal["v_plus"], dtype=float)
        else:
            apsis = "P"
            burn_type = "terminal_perigee"
            burn_elapsed, r_burn, v_burn = elapsed_s, r, v
            circ = _v51_terminal_perigee_burn(config, r_burn, v_burn)
            dv_mps = float(circ["dv_mps"])
            alpha_deg = float(circ["alpha_deg"])
            v_after = np.asarray(circ["v_plus"], dtype=float)
        append_burn(
            index=index,
            burn_type=burn_type,
            apsis=apsis,
            elapsed=burn_elapsed,
            r_pre=r_burn,
            v_pre=v_burn,
            dv_mps=float(dv_mps),
            alpha_deg=float(alpha_deg),
            v_plus=v_after,
            target_post_a=float(target_post_a),
            flight_revolution=flight_revolution,
            apsis_offset_min=actual_offset_min,
        )
        if index < n_apogee:
            q_next = int(q_aa[index - 1])
            q_step = q_next + 1 if (actual_offset_min < -1.0e-6 and float(np.dot(r_burn, v_after)) > 0.0) else q_next
            elapsed_s, r, v = _v51_next_apsis_cached(config, r_burn, v_after, burn_elapsed, "A", q_step, apsis_cache)
            flight_revolution += q_next
        elif index == n_apogee:
            elapsed_s, r, v = _v51_next_apsis_cached(config, r_burn, v_after, burn_elapsed, "P", int(q_ap) + 1, apsis_cache)
            flight_revolution += int(q_ap)

    final = burns[-1]
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
    raan_delta_deg = _wrap180(final.post_raan_deg - _initial_raan_deg(config))
    return {
        "success": True,
        "q_AA": list(q_aa),
        "q_AP": int(q_ap),
        "rp_targets_km": [
            float(burn.post_a_km * (1.0 - burn.post_e))
            for burn in burns
            if burn.burn_type == "front"
        ],
        "burns": burns,
        "terminal": {
            "a_error_km": final.post_a_km - float(config["target"]["a_km"]),
            "e_error": final.post_e - float(config["target"]["e"]),
            "i_error_deg": final.post_i_deg - float(config["target"]["i_deg"]),
            "lon_error_deg": _wrap180(final.longitude_deg_e - float(config["target"]["lon_degE"])),
            "post_raan_deg": float(final.post_raan_deg),
            "raan_excess_deg": _window_distance(final.post_raan_deg, raan_window) if raan_enabled else 0.0,
            "raan_delta_deg": raan_delta_deg,
            "raan_delta_excess_deg": _linear_range_excess(raan_delta_deg, raan_delta_window) if raan_delta_enabled else 0.0,
            "total_dv_mps": sum(burn.delta_v_mps for burn in burns),
            "total_propellant_kg": sum(burn.propellant_kg for burn in burns),
            "max_total_burn_min": max(burn.total_burn_time_min for burn in burns),
            "max_raw_window_excess_deg": max(
                _window_distance(burn.longitude_deg_e, _burn_longitude_window(config, burn.index, kind="raw"))
                for burn in burns
            ),
            "max_planning_window_excess_deg": max(
                _window_distance(burn.longitude_deg_e, _burn_longitude_window(config, burn.index, kind="planning"))
                for burn in burns
            ),
        },
    }


def _v51_refine_yaw_fixed_post_a(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    best: dict[str, Any],
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any] | None:
    if minimize is None or not best.get("success") or not _v51_is_feasible(config, best):
        return None
    base_burns = list(best.get("burns") or [])
    if len(base_burns) < 2:
        return None
    q_aa = tuple(int(value) for value in best.get("q_AA", []))
    q_ap = int(best.get("q_AP", 0))
    if len(q_aa) != max(0, len(base_burns) - 2):
        return None
    seed = [float(burn.alpha_deg) for burn in base_burns if burn.burn_type == "front"]
    target_post_a_values = [float(burn.post_a_km) for burn in base_burns]
    bounds = _v51_alpha_refinement_bounds(config, base_burns)
    if len(seed) != len(bounds):
        return None
    shared_apsis_cache = apsis_cache if apsis_cache is not None else {}
    apsis_offsets = {
        int(burn.index): float(burn.apsis_offset_min)
        for burn in base_burns
        if abs(float(burn.apsis_offset_min)) > 1.0e-9
    }

    def clipped(values: list[float] | np.ndarray) -> list[float]:
        return [
            min(max(float(value), low), high)
            for value, (low, high) in zip(values, bounds)
        ]

    eval_cache: dict[tuple[float, ...], dict[str, Any]] = {}

    def evaluate(values: list[float] | np.ndarray) -> dict[str, Any]:
        alphas = clipped(values)
        key = tuple(round(value, 6) for value in alphas)
        cached = eval_cache.get(key)
        if cached is not None:
            return cached
        rec = _v51_simulate_fixed_post_a_alpha_candidate(
            config,
            first,
            target_post_a_values,
            alphas,
            q_aa,
            q_ap,
            apsis_cache=shared_apsis_cache,
            apsis_offsets_min=apsis_offsets or None,
        )
        eval_cache[key] = rec
        return rec

    def score(values: list[float] | np.ndarray) -> float:
        rec = evaluate(values)
        if not rec.get("success"):
            return 1.0e18
        violations = _v51_feasibility_violations(config, rec)
        violation_sum = sum(value * value for value in violations.values())
        terminal = rec["terminal"]
        if violation_sum > 0.0:
            return 1.0e12 * violation_sum + 1.0e9 + float(terminal["total_propellant_kg"])
        return float(terminal["total_propellant_kg"])

    current = clipped(seed)
    current_score = score(current)
    # Upgraded Fortran DOP853 apsis propagation (~10 ms/segment) plus shared cache
    # allows fine coordinate steps (1.0 -> 0.05 deg) to converge within ~0.5 s.
    max_evaluations = max(1, min(40, int(config["hard_constraint_planner"]["local_maxiter"])))
    for step in (2.0, 1.0, 0.5, 0.25, 0.1, 0.05):
        improved = True
        while improved and len(eval_cache) < max_evaluations:
            improved = False
            for index in range(len(current)):
                if len(eval_cache) >= max_evaluations:
                    break
                best_trial = current
                best_score = current_score
                for direction in (-1.0, 1.0):
                    trial = list(current)
                    trial[index] += direction * step
                    trial = clipped(trial)
                    trial_score = score(trial)
                    if trial_score + 1.0e-7 < best_score:
                        best_score = trial_score
                        best_trial = trial
                if best_trial != current:
                    current = list(best_trial)
                    current_score = best_score
                    improved = True
    refined = evaluate(current)
    refined["optimizer"] = {
        "method": "fixed_post_a_yaw_coordinate",
        "success": True,
        "nfev": len(eval_cache),
    }
    if not refined.get("success") or not _v51_is_feasible(config, refined):
        return None
    base_propellant = float(best["terminal"]["total_propellant_kg"])
    refined_propellant = float(refined["terminal"]["total_propellant_kg"])
    if refined_propellant >= base_propellant - 1.0e-6:
        return None
    refined["yaw_refinement"] = {
        "enabled": True,
        "method": "fixed_post_a_yaw_coordinate",
        "base_propellant_kg": base_propellant,
        "refined_propellant_kg": refined_propellant,
        "saved_propellant_kg": base_propellant - refined_propellant,
        "base_alpha_deg": [float(burn.alpha_deg) for burn in base_burns],
        "refined_alpha_deg": [float(burn.alpha_deg) for burn in refined["burns"]],
        "target_post_a_km": target_post_a_values,
        "nfev": len(eval_cache),
    }
    return refined


def _v51_refine_last_variable_from_best_template(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    bounds: list[tuple[float, float]],
    front_count: int,
    records: list[dict[str, Any]],
    q_aa: tuple[int, ...],
    q_ap: int,
    front_alpha_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], float, int, int], tuple[float, float]] | None = None,
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
    ignore_terminal_i: bool = False,
    ignore_raan: bool = False,
) -> list[dict[str, Any]]:
    if minimize_scalar is None or not _v51_use_template_only_fast_path(config, front_count, fixed_rp, variable_indices):
        return []
    successful = [rec for rec in records if rec.get("success")]
    if not successful:
        return []
    best = min(successful, key=lambda rec: _v51_rank_record(config, rec))
    violations = _v51_feasibility_violations(config, best)
    if violations["duration_excess_min"] > 1.0e-9 or violations["raw_window_excess_deg"] > 1.0e-9 or violations["planning_window_excess_deg"] > 1.0e-9:
        return []
    if violations["terminal_lon_excess_deg"] <= 1.0e-9:
        return []
    rp_targets = [float(value) for value in best["rp_targets_km"]]
    x_values = [rp_targets[index - 1] for index in variable_indices]
    variable_offset = len(variable_indices) - 1
    low, high = bounds[variable_offset]
    rp_0 = float(x_values[variable_offset])

    sim_cache: dict[float, dict[str, Any]] = {}

    def simulate_rp(rp_value: float) -> dict[str, Any]:
        clamped = min(max(float(rp_value), low), high)
        cache_key = round(clamped, 5)
        cached = sim_cache.get(cache_key)
        if cached is not None:
            return cached
        trial = list(x_values)
        trial[variable_offset] = clamped
        try:
            rp_full = _v51_rp_from_x(config, front_count, fixed_rp, variable_indices, trial)
            rec = _v51_simulate_candidate(
                config,
                first,
                rp_full,
                q_aa,
                q_ap,
                front_alpha_cache=front_alpha_cache,
                apsis_cache=apsis_cache,
            )
        except Exception as exc:
            rec = {"success": False, "reason": str(exc)}
        sim_cache[cache_key] = rec
        return rec

    def score_record(rec: dict[str, Any]) -> float:
        if not rec.get("success"):
            return 1.0e18
        rec_violations = _v51_feasibility_violations(config, rec)
        if ignore_terminal_i or ignore_raan:
            rec_violations = dict(rec_violations)
            if ignore_terminal_i:
                rec_violations["terminal_i_excess_deg"] = 0.0
            if ignore_raan:
                rec_violations["terminal_raan_excess_deg"] = 0.0
                rec_violations["terminal_raan_delta_excess_deg"] = 0.0
        violation_sum = sum(v * v for v in rec_violations.values())
        if violation_sum > 0.0:
            return 1.0e12 * violation_sum + 1.0e9
        terminal = rec["terminal"]
        return float(terminal["total_propellant_kg"]) + 1.0e-4 * float(terminal["total_dv_mps"])

    # Phase-jump analytical predictions + safeguarded 1D signed longitude-residual root finder
    all_candidates: list[dict[str, Any]] = []
    feasible_candidates: list[dict[str, Any]] = []
    non_raan_feasible_candidates: list[dict[str, Any]] = []
    target_burn_index = variable_indices[variable_offset]
    burns_0 = best.get("burns") or []
    tol_lon = float(config["terminal_tolerance"]["lon_deg"])
    early_tol = min(1.0e-3, 0.25 * tol_lon)

    if 1 <= target_burn_index <= len(burns_0) and target_burn_index - 1 < len(q_aa):
        burn_last = burns_0[target_burn_index - 1]
        a_0 = float(burn_last.post_a_km)
        ra_last = max(rp_0 + 100.0, 2.0 * a_0 - rp_0)
        mu = float(config["earth"]["mu_km3_s2"])
        omega_deg_s = math.degrees(float(config["earth"]["omega_e_rad_s"]))
        T_0 = 2.0 * math.pi * math.sqrt(max(1.0, (a_0 ** 3) / mu))
        lon_err_0 = float(best["terminal"]["lon_error_deg"])
        q_last = max(1, int(q_aa[target_burn_index - 1]))

        jump_targets: list[float] = []
        for wrap in (0, -1, 1):
            T_cand = T_0 + (lon_err_0 + 360.0 * wrap) / (omega_deg_s * q_last)
            if T_cand <= 600.0:
                continue
            a_cand = (mu * (T_cand / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
            rp_cand = 2.0 * a_cand - ra_last
            if low <= rp_cand <= high:
                jump_targets.append(rp_cand)
        jump_targets.sort(key=lambda val: abs(val - rp_0))

        for rp_cand in jump_targets:
            x_prev, err_prev = rp_0, lon_err_0
            x_cur = rp_cand
            br_lo: tuple[float, float] | None = None
            br_hi: tuple[float, float] | None = None
            for _step in range(6):
                rec = simulate_rp(x_cur)
                all_candidates.append(rec)
                if not rec.get("success"):
                    break
                err_cur = float(rec["terminal"]["lon_error_deg"])
                if _v51_is_feasible(
                    config,
                    rec,
                    ignore_terminal_i=ignore_terminal_i,
                    ignore_raan=ignore_raan,
                ):
                    feasible_candidates.append(rec)
                    if abs(err_cur) <= early_tol:
                        break
                elif not ignore_raan and _v51_is_feasible(
                    config,
                    rec,
                    ignore_terminal_i=ignore_terminal_i,
                    ignore_raan=True,
                ):
                    non_raan_feasible_candidates.append(rec)
                    if abs(err_cur) <= early_tol:
                        break
                continuous = abs(err_cur - err_prev) < 180.0
                if continuous and err_prev * err_cur < 0.0:
                    if x_prev <= x_cur:
                        br_lo, br_hi = (x_prev, err_prev), (x_cur, err_cur)
                    else:
                        br_lo, br_hi = (x_cur, err_cur), (x_prev, err_prev)
                elif br_lo is not None and br_hi is not None:
                    if br_lo[1] * err_cur <= 0.0:
                        br_hi = (x_cur, err_cur)
                    else:
                        br_lo = (x_cur, err_cur)

                if br_lo is not None and br_hi is not None and abs(br_hi[0] - br_lo[0]) > 1.0e-4:
                    denom = br_hi[1] - br_lo[1]
                    if abs(denom) > 1.0e-12:
                        sec = br_lo[0] - br_lo[1] * (br_hi[0] - br_lo[0]) / denom
                        margin = 0.05 * (br_hi[0] - br_lo[0])
                        if br_lo[0] + margin <= sec <= br_hi[0] - margin:
                            x_next = sec
                        else:
                            x_next = 0.5 * (br_lo[0] + br_hi[0])
                    else:
                        x_next = 0.5 * (br_lo[0] + br_hi[0])
                elif continuous and abs(err_cur - err_prev) > 1.0e-9 and abs(x_cur - x_prev) > 1.0e-6:
                    x_next = x_cur - err_cur * (x_cur - x_prev) / (err_cur - err_prev)
                    x_next = min(max(x_next, low), high)
                else:
                    break
                if abs(x_next - x_cur) < 1.0e-4:
                    break
                x_prev, err_prev = x_cur, err_cur
                x_cur = x_next

    if feasible_candidates:
        best_feasible = min(feasible_candidates, key=lambda rec: _v51_rank_record(config, rec))
        best_feasible["optimizer"] = {
            "method": "template_x3_phase_root",
            "success": True,
            "nfev": len(sim_cache),
        }
        return [best_feasible]

    if non_raan_feasible_candidates:
        best_non_raan = min(non_raan_feasible_candidates, key=lambda rec: _v51_rank_record(config, rec))
        best_non_raan["optimizer"] = {
            "method": "template_x3_phase_root_non_raan",
            "success": True,
            "nfev": len(sim_cache),
        }
        return [best_non_raan]

    # Single fallback bounded scalar optimization when analytical phase-root did not find a feasible point
    max_full_iter = min(24, int(config["hard_constraint_planner"]["local_maxiter"]))
    try:
        result = minimize_scalar(
            lambda value: score_record(simulate_rp(float(value))),
            bounds=(low, high),
            method="bounded",
            options={"xatol": 1.0e-3, "maxiter": max_full_iter},
        )
        refined = dict(simulate_rp(float(result.x)))
        refined["optimizer"] = {
            "method": "template_x3_scalar",
            "success": bool(result.success),
            "nfev": len(sim_cache),
        }
        return [refined]
    except Exception as exc:
        if all_candidates:
            best_any = min(all_candidates, key=lambda rec: _v51_rank_record(config, rec))
            return [best_any]
        return [{"success": False, "reason": str(exc), "optimizer": {"method": "template_x3_scalar", "success": False}}]


def _v51_optimize_single_burn_off_apsis(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    bounds: list[tuple[float, float]],
    front_count: int,
    records: list[dict[str, Any]],
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    max_offset = max(0.0, float(config["apsis"].get("off_apsis_max_offset_min", 45.0)))
    candidate_indices = [
        int(idx)
        for idx in config["apsis"].get("off_apsis_burn_indices", [1, 2, 3])
        if 1 <= int(idx) <= front_count
    ]
    if max_offset <= 1.0e-6 or not candidate_indices:
        return None, {"enabled": False, "reason": "no eligible burn indices or zero offset limit"}

    # Choose top 1-2 distinct q sequences from successful records (lowest non-RAAN violation first)
    successful = [rec for rec in records if rec.get("success")]
    if not successful:
        return None, {"enabled": True, "selected_burn_index": None, "reason": "no successful base record"}

    def base_key_score(rec: dict[str, Any]) -> tuple[float, float, float]:
        v = _v51_feasibility_violations(config, rec)
        non_raan_v = (
            v["raw_window_excess_deg"] ** 2
            + v["planning_window_excess_deg"] ** 2
            + v["duration_excess_min"] ** 2
            + v["terminal_a_excess_km"] ** 2
            + v["terminal_e_excess"] ** 2
            + v["terminal_i_excess_deg"] ** 2
        )
        return (non_raan_v, v["terminal_lon_excess_deg"], float(rec["terminal"]["total_propellant_kg"]))

    by_seq: dict[tuple[int, ...], dict[str, Any]] = {}
    for rec in successful:
        seq_key = tuple(list(rec.get("q_AA", [])) + [int(rec.get("q_AP", 0))])
        prev = by_seq.get(seq_key)
        if prev is None or base_key_score(rec) < base_key_score(prev):
            by_seq[seq_key] = rec
    base_records = sorted(by_seq.values(), key=base_key_score)[:2]

    shared_apsis_cache = apsis_cache if apsis_cache is not None else {}
    shared_front_alpha_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], float, int, int], tuple[float, float]] = {}
    lon_tol = float(config["terminal_tolerance"]["lon_deg"])
    per_burn_summary: list[dict[str, Any]] = []
    overall_best: dict[str, Any] | None = None

    for base_rec in base_records:
        q_aa = tuple(int(v) for v in base_rec.get("q_AA", []))
        q_ap = int(base_rec.get("q_AP", 0))
        base_rp_targets = [float(v) for v in base_rec.get("rp_targets_km", [])]
        if len(base_rp_targets) != front_count:
            continue

        for burn_idx in candidate_indices:
            eval_cache: dict[float, dict[str, Any]] = {}
            last_rp_seed = base_rp_targets[variable_indices[-1] - 1] if variable_indices else None

            def eval_offset(offset_min: float) -> dict[str, Any]:
                nonlocal last_rp_seed
                off_key = round(float(offset_min), 4)
                if off_key in eval_cache:
                    return eval_cache[off_key]
                rp_cur = list(base_rp_targets)
                if variable_indices and last_rp_seed is not None:
                    rp_cur[variable_indices[-1] - 1] = float(last_rp_seed)
                offsets_map = {burn_idx: float(offset_min)}

                def sim_with_rp(rp_list: list[float]) -> dict[str, Any]:
                    try:
                        return _v51_simulate_candidate(
                            config,
                            first,
                            rp_list,
                            q_aa,
                            q_ap,
                            front_alpha_cache=shared_front_alpha_cache,
                            apsis_cache=shared_apsis_cache,
                            apsis_offsets_min=offsets_map,
                        )
                    except Exception as exc:
                        return {"success": False, "reason": str(exc)}

                rec = sim_with_rp(rp_cur)
                if rec.get("success") and variable_indices and abs(float(rec["terminal"]["lon_error_deg"])) > lon_tol:
                    last_idx = variable_indices[-1] - 1
                    low_rp, high_rp = bounds[-1]
                    x0 = float(rp_cur[last_idx])
                    e0 = float(rec["terminal"]["lon_error_deg"])
                    step_rp = 40.0 if (x0 + 40.0 <= high_rp) else -40.0
                    x1 = min(max(x0 + step_rp, low_rp), high_rp)
                    if abs(x1 - x0) > 1.0e-3:
                        rp_try = list(rp_cur)
                        rp_try[last_idx] = x1
                        rec1 = sim_with_rp(rp_try)
                        if rec1.get("success"):
                            e1 = float(rec1["terminal"]["lon_error_deg"])
                            if abs(e1) < abs(e0):
                                rec = rec1
                            for _ in range(5):
                                denom = e1 - e0
                                if abs(denom) <= 1.0e-9:
                                    break
                                x_next = min(max(x1 - e1 * (x1 - x0) / denom, low_rp), high_rp)
                                if abs(x_next - x1) <= 1.0e-3:
                                    break
                                rp_try = list(rp_cur)
                                rp_try[last_idx] = x_next
                                rec_next = sim_with_rp(rp_try)
                                if not rec_next.get("success"):
                                    break
                                e_next = float(rec_next["terminal"]["lon_error_deg"])
                                if abs(e_next) < abs(float(rec["terminal"]["lon_error_deg"])):
                                    rec = rec_next
                                x0, e0 = x1, e1
                                x1, e1 = x_next, e_next
                                if abs(e1) <= 0.5 * lon_tol:
                                    break
                if rec.get("success") and variable_indices:
                    last_rp_seed = float(rec["rp_targets_km"][variable_indices[-1] - 1])
                eval_cache[off_key] = rec
                return rec

            def obj(offset_min: float) -> float:
                rec = eval_offset(float(offset_min))
                if not rec.get("success"):
                    return 1.0e18
                v = _v51_feasibility_violations(config, rec)
                v_sum = sum(val * val for val in v.values())
                prop = float(rec["terminal"]["total_propellant_kg"])
                if v_sum > 0.0:
                    return 1.0e12 * v_sum + 1.0e9 + prop
                return prop

            step = 10.0 if max_offset >= 10.0 else max(1.0, max_offset / 4.0)
            grid_vals = list(np.arange(-max_offset, max_offset + 0.5 * step, step))
            if 0.0 not in grid_vals:
                grid_vals.append(0.0)
            grid_vals = sorted({round(min(max(float(v), -max_offset), max_offset), 4) for v in grid_vals})

            scored_grid: list[tuple[float, float, dict[str, Any]]] = []
            for off in grid_vals:
                rec = eval_offset(off)
                scored_grid.append((obj(off), off, rec))
            scored_grid.sort(key=lambda item: item[0])
            best_local_rec = scored_grid[0][2]
            best_local_off = scored_grid[0][1]

            if minimize_scalar is not None and len(scored_grid) >= 2:
                # Bracket around the best coarse offset
                lo_ref = max(-max_offset, best_local_off - step)
                hi_ref = min(max_offset, best_local_off + step)
                if hi_ref - lo_ref > 0.5:
                    res_opt = minimize_scalar(
                        obj,
                        bounds=(lo_ref, hi_ref),
                        method="bounded",
                        options={"xatol": 0.2, "maxiter": 12},
                    )
                    cand_opt = eval_offset(float(res_opt.x))
                    if cand_opt.get("success") and _v51_rank_record(config, cand_opt) < _v51_rank_record(config, best_local_rec):
                        best_local_rec = cand_opt
                        best_local_off = float(res_opt.x)

            if best_local_rec.get("success"):
                best_local_rec["off_apsis_burn_index"] = burn_idx
                best_local_rec["off_apsis_offset_min"] = best_local_off
                per_burn_summary.append(
                    {
                        "q_sequence": list(q_aa) + [q_ap],
                        "burn_index": burn_idx,
                        "offset_min": best_local_off,
                        "feasible": _v51_is_feasible(config, best_local_rec),
                        "propellant_kg": float(best_local_rec["terminal"]["total_propellant_kg"]),
                        "raan_delta_deg": float(best_local_rec["terminal"].get("raan_delta_deg", 0.0)),
                        "post_raan_deg": float(best_local_rec["terminal"].get("post_raan_deg", 0.0)),
                    }
                )
                if overall_best is None or _v51_rank_record(config, best_local_rec) < _v51_rank_record(config, overall_best):
                    overall_best = best_local_rec

    meta = {
        "enabled": True,
        "selected_burn_index": overall_best.get("off_apsis_burn_index") if overall_best else None,
        "selected_offset_min": overall_best.get("off_apsis_offset_min") if overall_best else 0.0,
        "candidates": per_burn_summary,
    }
    return overall_best, meta


def _v51_optimize_sequence(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    bounds: list[tuple[float, float]],
    starts: list[np.ndarray],
    q_aa: tuple[int, ...],
    q_ap: int,
    front_alpha_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], float, int, int], tuple[float, float]] | None = None,
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> list[dict[str, Any]]:
    front_count = len(q_aa)
    records: list[dict[str, Any]] = []
    if front_alpha_cache is None:
        front_alpha_cache = {}
    if apsis_cache is None:
        apsis_cache = {}
    if not variable_indices:
        try:
            rp_targets = _v51_rp_from_x(config, front_count, fixed_rp, variable_indices, [])
            rec = _v51_simulate_candidate(
                config,
                first,
                rp_targets,
                q_aa,
                q_ap,
                front_alpha_cache=front_alpha_cache,
                apsis_cache=apsis_cache,
            )
            records.append(rec)
        except Exception as exc:
            records.append({"success": False, "reason": str(exc)})
        return records

    def append_record(x_values: list[float], optimizer: dict[str, Any]) -> None:
        try:
            rp_targets = _v51_rp_from_x(config, front_count, fixed_rp, variable_indices, x_values)
            rec = _v51_simulate_candidate(
                config,
                first,
                rp_targets,
                q_aa,
                q_ap,
                front_alpha_cache=front_alpha_cache,
                apsis_cache=apsis_cache,
            )
            rec["optimizer"] = optimizer
            records.append(rec)
        except Exception as exc:
            records.append({"success": False, "reason": str(exc), "optimizer": optimizer})

    for start in starts:
        append_record([float(value) for value in start], {"method": "template", "success": True, "nfev": 1})

    if _v51_use_template_only_fast_path(config, front_count, fixed_rp, variable_indices):
        records.extend(
            _v51_refine_last_variable_from_best_template(
                config,
                first=first,
                fixed_rp=fixed_rp,
                variable_indices=variable_indices,
                bounds=bounds,
                front_count=front_count,
                records=records,
                q_aa=q_aa,
                q_ap=q_ap,
                front_alpha_cache=front_alpha_cache,
                apsis_cache=apsis_cache,
            )
        )
        return records

    if len(variable_indices) == 1 and minimize_scalar is not None:
        low, high = bounds[0]
        result = minimize_scalar(
            lambda value: _v51_hard_objective(
                config,
                first,
                fixed_rp,
                variable_indices,
                front_count,
                [float(value)],
                q_aa,
                q_ap,
                front_alpha_cache=front_alpha_cache,
                apsis_cache=apsis_cache,
            ),
            bounds=(low, high),
            method="bounded",
            options={"xatol": 1.0e-3, "maxiter": int(config["hard_constraint_planner"]["local_maxiter"])},
        )
        append_record([float(result.x)], {"method": "bounded_scalar", "success": bool(result.success), "nfev": int(getattr(result, "nfev", -1))})
        return records
    if minimize is not None:
        for start in starts:
            result = minimize(
                lambda values: _v51_hard_objective(
                    config,
                    first,
                    fixed_rp,
                    variable_indices,
                    front_count,
                    [float(value) for value in values],
                    q_aa,
                    q_ap,
                    front_alpha_cache=front_alpha_cache,
                    apsis_cache=apsis_cache,
                ),
                np.asarray(start, dtype=float),
                method="Powell",
                bounds=bounds,
                options={"maxiter": int(config["hard_constraint_planner"]["local_maxiter"]), "xtol": 1.0e-2, "ftol": 1.0e-3, "disp": False},
            )
            append_record([float(value) for value in result.x], {"method": "Powell_barrier", "success": bool(result.success), "nfev": int(getattr(result, "nfev", -1))})
    return records


def _v51_scan_feasible_q_sequences(
    config: dict[str, Any],
    *,
    first: tuple[float, np.ndarray, np.ndarray, float],
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    bounds: list[tuple[float, float]],
    starts: list[np.ndarray],
    q_aa_candidates: list[tuple[int, ...]],
    q_ap_candidates: list[int],
    front_count: int,
    scan_all_q: bool = False,
    ignore_terminal_i: bool = False,
    ignore_raan: bool = False,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    phase_starts_by_q: dict[tuple[tuple[int, ...], int], list[np.ndarray]] = {}
    shared_front_alpha_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], float, int, int], tuple[float, float]] = {}
    shared_apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] = {}
    seen: set[tuple[int, ...]] = set()
    q_ranked = sorted(
        (
            _v51_phase_chain_q_score(config, first=first, fixed_rp=fixed_rp, q_aa=q_aa),
            q_aa,
        )
        for q_aa in q_aa_candidates
    )
    if scan_all_q:
        q_aa_to_scan = [q_aa for _score, q_aa in q_ranked]
    else:
        q_score_limit = 4000.0
        q_scan_limit = max(10, int(config["hard_constraint_planner"]["prefilter_top_k"]))
        q_aa_to_scan = [
            q_aa
            for score, q_aa in q_ranked
            if score <= q_score_limit
        ][:q_scan_limit]
        if not q_aa_to_scan:
            q_aa_to_scan = [q_aa for _score, q_aa in q_ranked[:q_scan_limit]]
    sorted_q_ap = sorted(q_ap_candidates, reverse=True)
    for q_aa in q_aa_to_scan:
        for q_ap in sorted_q_ap:
            key = tuple([*q_aa, int(q_ap)])
            if key in seen:
                continue
            q_pair_key = (q_aa, int(q_ap))
            phase_starts = phase_starts_by_q.get(q_pair_key)
            if phase_starts is None:
                phase_starts = _v51_phase_chain_template_points(
                    config,
                    first=first,
                    front_count=front_count,
                    fixed_rp=fixed_rp,
                    variable_indices=variable_indices,
                    bounds=bounds,
                    q_aa=q_aa,
                    q_ap=int(q_ap),
                )
                phase_starts_by_q[q_pair_key] = phase_starts
            candidate_starts = phase_starts or starts
            records: list[dict[str, Any]] = []
            if not variable_indices:
                try:
                    rp_targets = _v51_rp_from_x(config, front_count, fixed_rp, variable_indices, [])
                    records.append(
                        _v51_simulate_candidate(
                            config,
                            first,
                            rp_targets,
                            q_aa,
                            q_ap,
                            front_alpha_cache=shared_front_alpha_cache,
                            apsis_cache=shared_apsis_cache,
                        )
                    )
                except Exception as exc:
                    records.append({"success": False, "reason": str(exc)})
            else:
                for start in candidate_starts:
                    try:
                        x_values = [float(value) for value in start]
                        rp_targets = _v51_rp_from_x(config, front_count, fixed_rp, variable_indices, x_values)
                        records.append(
                            _v51_simulate_candidate(
                                config,
                                first,
                                rp_targets,
                                q_aa,
                                q_ap,
                                front_alpha_cache=shared_front_alpha_cache,
                                apsis_cache=shared_apsis_cache,
                            )
                        )
                    except Exception as exc:
                        records.append({"success": False, "reason": str(exc)})
                successful = [rec for rec in records if rec.get("success")]
                if successful:
                    best_template = min(successful, key=lambda rec: _v51_rank_record(config, rec))
                    violations = _v51_feasibility_violations(config, best_template)
                    if (
                        violations["duration_excess_min"] <= 1.0e-9
                        and violations["raw_window_excess_deg"] <= 1.0e-9
                        and violations["planning_window_excess_deg"] <= 1.0e-9
                        and violations["terminal_lon_excess_deg"] <= 180.0
                    ):
                        records.extend(
                            _v51_refine_last_variable_from_best_template(
                                config,
                                first=first,
                                fixed_rp=fixed_rp,
                                variable_indices=variable_indices,
                                bounds=bounds,
                                front_count=front_count,
                                records=records,
                                q_aa=q_aa,
                                q_ap=q_ap,
                                front_alpha_cache=shared_front_alpha_cache,
                                apsis_cache=shared_apsis_cache,
                                ignore_terminal_i=ignore_terminal_i,
                                ignore_raan=ignore_raan,
                            )
                        )
            feasible_records = [
                rec
                for rec in records
                if rec.get("success")
                and _v51_is_feasible(
                    config,
                    rec,
                    ignore_terminal_i=ignore_terminal_i,
                    ignore_raan=ignore_raan,
                )
            ]
            if not feasible_records:
                continue
            seen.add(key)
            best = min(feasible_records, key=lambda rec: abs(float(rec["terminal"]["lon_error_deg"])))
            terminal = best["terminal"]
            result.append(
                {
                    "q_sequence": list(best.get("q_AA", [])) + [int(best.get("q_AP", 0))],
                    "lon_error_deg": float(terminal["lon_error_deg"]),
                    "max_burn_duration_min": float(terminal["max_total_burn_min"]),
                    "hp_targets_km": [
                        float(value) - float(config["earth"]["Re_km"])
                        for value in best.get("rp_targets_km", [])
                    ],
                }
            )
    result.sort(key=lambda item: tuple(int(value) for value in item["q_sequence"]))
    return result


# Canonical public alias for mission-mode router
plan_supersync_5burn_pulse = _plan_v51_hard_constrained
