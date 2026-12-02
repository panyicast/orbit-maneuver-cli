from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from smart.logging import get_logger
from .config import _classify_orbit, _first_post_a_control_km, normalize_design_maneuver_strategy_payload
from .phase_planner import _estimate_design_single_burn_dv, _estimate_tail_delta_v, _estimate_total_delta_v, _recommend_count, plan_design_maneuver_strategy
from .propagator import _find_initial_burn_event, _initial_state_km, _rv_to_coe
from .v51_planner import _v51_apogee_to_rp_i, _v51_apogee_to_rp_i_failure_message, _v51_q_aa_candidates, _v51_scan_feasible_q_sequences, _v51_template_points, _v51_validate_fixed_rp, _v51_variable_bounds

_log = get_logger(__name__)

def find_feasible_q_sequences(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    source_config = copy.deepcopy(normalize_design_maneuver_strategy_payload(payload))
    fast_candidates = _find_feasible_q_sequences_two_body(source_config)
    return _j2_validate_q_sequence_candidates(source_config, fast_candidates)


def _find_feasible_q_sequences_two_body(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    config = copy.deepcopy(normalize_design_maneuver_strategy_payload(payload))
    config["_q_sequence_search_two_body"] = True
    q_aa_user_for_count = [int(value) for value in config["hard_constraint_planner"].get("q_AA_user", [])]
    if str(config["apsis"].get("pattern_mode", "auto")) == "user" and q_aa_user_for_count:
        config["maneuver_count"]["user"] = len(q_aa_user_for_count) + 2
        config["planner"]["maneuver_count_user"] = len(q_aa_user_for_count) + 2
    config["apsis"]["pattern_mode"] = "auto"
    config["hard_constraint_planner"]["q_AA_user"] = []
    config["hard_constraint_planner"]["q_AP_user"] = None
    initial = config["initial"]
    earth = config["earth"]
    target = config["target"]
    hard_cfg = config["hard_constraint_planner"]
    count_cfg = config["maneuver_count"]
    supersync = config["supersynchronous_transfer"]

    a0 = float(initial["a_km"])
    e0 = float(initial["e"])
    i_target = float(target["i_deg"])
    a_target = float(target["a_km"])
    re_km = float(earth["Re_km"])
    r_a0 = a0 * (1.0 + e0)
    orbit_type = _classify_orbit(config, r_a0, a_target)
    if orbit_type != "supersynchronous_transfer" or not bool(hard_cfg["enabled"]):
        raise RuntimeError("独立 q 序列扫描仅支持 V5.1 超同步硬约束规划。")

    _dv_tail_apogee_est, _dv_tail_perigee_est = _estimate_tail_delta_v(config, orbit_type)
    dv_total_est = _estimate_total_delta_v(
        config,
        orbit_type,
        dv_tail_apogee_est=_dv_tail_apogee_est,
        dv_tail_perigee_est=_dv_tail_perigee_est,
    )
    design_dv = _estimate_design_single_burn_dv(config, float(initial["m0_kg"]))
    recommended_count = _recommend_count(config, orbit_type, dv_total_est, design_dv)
    user_count = int(count_cfg["user"])
    actual_count = user_count if user_count > 0 else recommended_count
    actual_count = max(2, actual_count)
    if bool(supersync["tail_fixed_enabled"]):
        actual_count = max(actual_count, int(supersync["tail_fixed_count"]))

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
    else:
        total_count = actual_count if user_count > 0 else v51_recommended_total
    total_count = max(2, total_count)
    front_count = max(0, total_count - 2)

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
    return _v51_scan_feasible_q_sequences(
        config,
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
    )


def _j2_validate_q_sequence_candidates(config: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    validated: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    for candidate in candidates:
        q_sequence = [int(value) for value in candidate.get("q_sequence", [])]
        if len(q_sequence) < 2:
            continue
        key = tuple(q_sequence)
        if key in seen:
            continue
        seen.add(key)
        trial_config = copy.deepcopy(config)
        q_aa = q_sequence[:-1]
        q_ap = q_sequence[-1]
        trial_config["apsis"]["pattern_mode"] = "user"
        trial_config["hard_constraint_planner"]["q_AA_user"] = list(q_aa)
        trial_config["hard_constraint_planner"]["q_AP_user"] = int(q_ap)
        trial_config["maneuver_count"]["user"] = len(q_aa) + 2
        trial_config["planner"]["maneuver_count_user"] = len(q_aa) + 2
        try:
            result = plan_design_maneuver_strategy(trial_config, feasibility_only=True)
        except Exception as exc:
            _log.debug("J2 q-sequence validation rejected %s: %s", q_sequence, exc)
            continue
        diagnostics = result.summary.get("phase_diagnostics", {})
        if not bool(diagnostics.get("hard_constraint_feasible", False)):
            continue
        terminal_errors = result.summary.get("terminal_errors", {})
        hp_targets = diagnostics.get("optimized_hp_targets_km", [])
        validated.append(
            {
                "q_sequence": q_sequence,
                "lon_error_deg": float(terminal_errors.get("lon_deg", 0.0)),
                "max_burn_duration_min": max((float(burn.total_burn_time_min) for burn in result.burns), default=0.0),
                "hp_targets_km": [float(value) for value in hp_targets] if isinstance(hp_targets, list) else [],
                "j2_validated": True,
                "two_body_lon_error_deg": float(candidate.get("lon_error_deg", 0.0)),
                "two_body_max_burn_duration_min": float(candidate.get("max_burn_duration_min", 0.0)),
            }
        )
    validated.sort(key=lambda item: tuple(int(value) for value in item["q_sequence"]))
    return validated
