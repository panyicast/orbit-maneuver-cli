from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import math
from typing import Any

from smart.domain.models import OrbitalElements
from smart.services.earth_orientation import format_utc, utc_now_iso_z
from smart.services.thrust_direction import (
    ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    INERTIAL_ANCHOR_MIDPOINT,
    normalize_attitude_mode,
    normalize_inertial_anchor,
)
from .hpop_force_model import DEFAULT_HPOP_CONFIG, normalize_hpop_config
from .initial_state import normalize_initial_section

def default_design_maneuver_strategy_payload() -> dict[str, Any]:
    return {
        "planner": {
            "version": "V5.1_hard_constrained_phase_search",
            "mission_mode": "auto",
            "auto_recommend_count": True,
            "maneuver_count_user": 0,
            "force_user_count": True,
        },
        "initial": {
            "t0_epoch": "2026-04-24T13:54:27Z",
            "m0_kg": 6515.0,
            "state_input_type": "keplerian",
            "a_km": 29478.137,
            "e": 0.77684692,
            "i_deg": 16.5,
            "lon_node_deg": 8.53237,
            "argp_deg": 200.0,
            "mean_anomaly_deg": 1.85437,
        },
        "orbit_type": {
            "mode": "auto",
            "supersync_transfer_margin_km": 500.0,
            "standard_transfer_apogee_margin_km": 500.0,
        },
        "target": {
            "a_km": 42164.2,
            "e": 0.0,
            "i_deg": 6.0,
            "lon_degE": 120.0,
            "dv_lon_margin_mps": 50.0,
            "raan_constraint_enabled": False,
            "raan_window_deg": [0.0, 360.0],
            "raan_delta_constraint_enabled": False,
            "raan_delta_window_deg": [-180.0, 180.0],
        },
        "earth": {
            "mu_km3_s2": 398600.4418,
            "Re_km": 6378.137,
            "J2": 1.08262668e-3,
            "omega_e_rad_s": 7.2921158553e-5,
            "use_J2": True,
            "numerical_propagation_step_s": 120.0,
        },
        "engine": {
            "F_main_N": 490.0,
            "Isp_main_s": 314.1,
            "attitude_control_efficiency": 0.0173,
            "F_set_N": 20.0,
            "Isp_set_s": 290.0,
            "tau_set_s": 240.0,
            "use_settling": True,
            "attitude_mode": ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
            "per_burn_attitude_modes": {},
            "inertial_anchor": INERTIAL_ANCHOR_MIDPOINT,
        },
        "burn_limit": {
            "include_settling_in_burn_time": True,
            "max_total_burn_time_min": 90.0,
            "preferred_total_burn_time_min": 80.0,
            "burn_utilization": 0.75,
            "design_dv_per_burn_mps": 350.0,
        },
        "longitude": {
            "raw_window_degE": [40.0, 180.0],
            "planning_window_degE": [45.0, 175.0],
            "finite_margin_window_degE": [50.0, 170.0],
            "per_burn_windows_degE": {},
            "constraint_mode": "impulse_point",
        },
        "maneuver_count": {
            "min": 1,
            "max": 10,
            "user": 0,
            "engineering_min_count": 5,
            "engineering_min_count_supersync": 5,
            "engineering_min_count_standard": 3,
            "total_dv_est_user_mps": 1539.0,
        },
        "distribution": {
            "mode": "auto",
            "max_uniform_dv_spread_mps": 70.0,
            "dv_min_per_burn_mps": 20.0,
            "front_dv_total_user_mps": 0.0,
            "first_post_a_control_km": None,
            "tail_dv_est_user_mps": 625.0,
            "standard_terminal_reserve_mps": 0.0,
            "allow_small_dv_correction": True,
            "small_dv_correction_bound_mps": 25.0,
            "user_dv_template_mps": [],
            "weights": [],
        },
        "supersynchronous_transfer": {
            "strategy": "n_apogee_plus_1_perigee",
            "tail_fixed_enabled": True,
            "tail_fixed_count": 2,
            "tail_control_mode": "fixed_post_a",
            "a_tail_apogee_plus_fixed_km": 47271.168509,
            "a_tail_perigee_plus_fixed_km": 42164.2,
            "dv_tail_apogee_fixed_mps": None,
            "dv_tail_perigee_fixed_mps": None,
        },
        "standard_transfer": {
            "strategy": "n_apogee",
            "use_fixed_tail": False,
            "terminal_reserve_mps": 0.0,
            "allow_equatorial_trim_burn": False,
            "equatorial_trim_e_threshold": 5.0e-3,
        },
        "apsis": {
            "pattern_mode": "auto",
            "pattern_user": "",
            "q_AA_default": 3,
            "q_sequence_user": [],
            "search_revolutions_max": 40,
            "search_initial_apogees": 20,
            "max_event_search": 30,
            "q_count_eligible_only": True,
            "allow_off_apsis_burn": False,
            "off_apsis_burn_indices": [1, 2, 3],
            "off_apsis_max_offset_min": 45.0,
            "per_burn_apsis_offset_min": {},
        },
        "alpha": {
            "optimize_alpha": True,
            "alpha_default_deg": 10.0,
            "front_bounds_deg": [-20.0, 40.0],
            "tail_apogee_bounds_deg": [-20.0, 40.0],
            "tail_perigee_bounds_deg": [-180.0, 180.0],
            "standard_bounds_deg": [-30.0, 40.0],
            "smooth_alpha_weight": 0.01,
            "initial_template_deg": [15.0, 10.0, 9.0, 11.37, -176.29],
        },
        "terminal_tolerance": {
            "a_km": 1.0,
            "e": 1.0e-4,
            "i_deg": 0.01,
            "lon_deg": 0.02,
        },
        "optimizer": {
            "enabled": True,
            "method": "SLSQP",
            "maxiter": 900,
            "maxfev": 25000,
            "q_fast_optimize_top_k": 10,
            "slsqp_top_k": 6,
            "slsqp_multistart_top_k": 2,
            "slsqp_maxiter": 120,
            "time_budget_sec": 30.0,
            "terminal_weight": 1.0e6,
            "longitude_weight": 1.0e8,
            "inclination_weight": 1.0e7,
            "eccentricity_weight": 1.0e8,
            "semi_major_axis_weight": 1.0e5,
            "duration_weight": 1.0e7,
            "uniform_weight": 1.0e3,
            "tail_weight": 1.0e9,
            "correction_weight": 1.0e2,
            "random_seed": 7,
        },
        "continuous_thrust_optimizer": {
            "time_step_s": 10.0,
            "yaw_step_deg": 0.05,
            "time_window_min": 40.0,
            "yaw_window_deg": 10.0,
            "coarse_time_step_s": 600.0,
            "coarse_yaw_step_deg": 5.0,
            "fine_time_window_min": 1.0,
            "fine_yaw_window_deg": 0.15,
            "search_integration_step_s": 300.0,
            "final_integration_step_s": 10.0,
            "history_sample_interval_s": 60.0,
            "terminal_lon_tolerance_deg": 0.01,
            "max_global_q_candidates": 12,
            "pulse_raan_margin_deg": 2.5,
            "close_candidate_propellant_margin_kg": 2.0,
            "standard_terminal_e_tolerance": 5.0e-3,
        },
        "hard_constraint_planner": {
            "enabled": True,
            "q_AA_user": [],
            "q_AP_user": None,
            "q_AP_candidates": [0, 1, 2],
            "fixed_hp_targets_km": {},
            "hard_raw_window": True,
            "hard_planning_window": True,
            "prefilter_top_k": 1,
            "max_local_starts_per_sequence": 1,
            "local_maxiter": 45,
        },
        "hpop": copy.deepcopy(DEFAULT_HPOP_CONFIG),
    }


def normalize_design_maneuver_strategy_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    defaults = default_design_maneuver_strategy_payload()
    source = payload if isinstance(payload, dict) else {}
    source = _reference_config_to_internal(source)
    explicit_fixed_hp_targets = None
    source_hard_cfg = source.get("hard_constraint_planner")
    if isinstance(source_hard_cfg, dict) and "fixed_hp_targets_km" in source_hard_cfg:
        explicit_fixed_hp_targets = _parse_index_float_map(source_hard_cfg.get("fixed_hp_targets_km"))
    explicit_per_burn_windows = None
    source_lon_cfg = source.get("longitude")
    if isinstance(source_lon_cfg, dict) and "per_burn_windows_degE" in source_lon_cfg:
        explicit_per_burn_windows = _parse_per_burn_longitude_windows(source_lon_cfg.get("per_burn_windows_degE"))
    explicit_per_burn_offsets = None
    source_apsis_cfg = source.get("apsis")
    if isinstance(source_apsis_cfg, dict) and "per_burn_apsis_offset_min" in source_apsis_cfg:
        explicit_per_burn_offsets = _parse_index_float_map(source_apsis_cfg.get("per_burn_apsis_offset_min"))
    explicit_per_burn_attitudes = None
    source_engine_cfg = source.get("engine")
    if isinstance(source_engine_cfg, dict) and "per_burn_attitude_modes" in source_engine_cfg:
        explicit_per_burn_attitudes = _parse_per_burn_attitude_modes(source_engine_cfg.get("per_burn_attitude_modes"))
    source = _coerce_hard_constraint_source(source)
    result = _merge_dict(defaults, source)

    result["planner"]["auto_recommend_count"] = bool(result["planner"].get("auto_recommend_count", True))
    result["planner"]["force_user_count"] = bool(result["planner"].get("force_user_count", True))
    result["planner"]["maneuver_count_user"] = max(0, int(result["planner"].get("maneuver_count_user", 0)))
    result["planner"]["mission_mode"] = normalize_mission_mode(result["planner"].get("mission_mode", "auto"))

    for key in ("mu_km3_s2", "Re_km", "J2", "omega_e_rad_s", "numerical_propagation_step_s"):
        result["earth"][key] = float(result["earth"].get(key, defaults["earth"][key]))

    source_initial = source.get("initial") if isinstance(source.get("initial"), dict) else None
    normalize_initial_section(result, source_initial)

    for section, keys in {
        "initial": ("m0_kg", "a_km", "e", "i_deg", "lon_node_deg", "argp_deg", "mean_anomaly_deg"),
        "orbit_type": ("supersync_transfer_margin_km", "standard_transfer_apogee_margin_km"),
        "target": ("a_km", "e", "i_deg", "lon_degE", "dv_lon_margin_mps"),
        "earth": ("mu_km3_s2", "Re_km", "J2", "omega_e_rad_s", "numerical_propagation_step_s"),
        "engine": ("F_main_N", "Isp_main_s", "attitude_control_efficiency", "F_set_N", "Isp_set_s", "tau_set_s"),
        "burn_limit": (
            "max_total_burn_time_min",
            "preferred_total_burn_time_min",
            "burn_utilization",
            "design_dv_per_burn_mps",
        ),
        "distribution": (
            "max_uniform_dv_spread_mps",
            "dv_min_per_burn_mps",
            "front_dv_total_user_mps",
            "tail_dv_est_user_mps",
            "standard_terminal_reserve_mps",
            "small_dv_correction_bound_mps",
        ),
        "supersynchronous_transfer": (
            "a_tail_apogee_plus_fixed_km",
            "a_tail_perigee_plus_fixed_km",
        ),
        "standard_transfer": ("terminal_reserve_mps",),
        "alpha": ("alpha_default_deg", "smooth_alpha_weight"),
        "terminal_tolerance": ("a_km", "e", "i_deg", "lon_deg"),
        "optimizer": (
            "terminal_weight",
            "longitude_weight",
            "inclination_weight",
            "eccentricity_weight",
            "semi_major_axis_weight",
            "duration_weight",
            "uniform_weight",
            "tail_weight",
            "correction_weight",
            "time_budget_sec",
        ),
        "continuous_thrust_optimizer": (
            "time_step_s",
            "yaw_step_deg",
            "time_window_min",
            "yaw_window_deg",
            "coarse_time_step_s",
            "coarse_yaw_step_deg",
            "fine_time_window_min",
            "fine_yaw_window_deg",
            "search_integration_step_s",
            "final_integration_step_s",
            "history_sample_interval_s",
            "terminal_lon_tolerance_deg",
            "pulse_raan_margin_deg",
            "close_candidate_propellant_margin_kg",
            "standard_terminal_e_tolerance",
        ),
    }.items():
        for key in keys:
            result[section][key] = float(result[section].get(key, defaults[section][key]))

    cont_opt_cfg = result["continuous_thrust_optimizer"]
    source_cont_cfg = source.get("continuous_thrust_optimizer") if isinstance(source, dict) else None
    if (
        isinstance(source_cont_cfg, dict)
        and "close_candidate_propellant_margin_kg" not in source_cont_cfg
        and source_cont_cfg.get("global_top_k_refine_margin_kg") is not None
    ):
        cont_opt_cfg["close_candidate_propellant_margin_kg"] = float(
            source_cont_cfg["global_top_k_refine_margin_kg"]
        )
    cont_opt_cfg["pulse_raan_margin_deg"] = max(0.0, float(cont_opt_cfg.get("pulse_raan_margin_deg", 2.5)))
    cont_opt_cfg["close_candidate_propellant_margin_kg"] = max(
        0.0, float(cont_opt_cfg.get("close_candidate_propellant_margin_kg", 2.0))
    )
    cont_opt_cfg["standard_terminal_e_tolerance"] = max(
        1.0e-5, float(cont_opt_cfg.get("standard_terminal_e_tolerance", 5.0e-3))
    )
    cont_opt_cfg["max_global_q_candidates"] = max(
        0,
        int(cont_opt_cfg.get("max_global_q_candidates", defaults["continuous_thrust_optimizer"]["max_global_q_candidates"])),
    )

    hard_cfg = result["hard_constraint_planner"]
    hard_defaults = defaults["hard_constraint_planner"]
    hard_cfg["enabled"] = bool(hard_cfg.get("enabled", hard_defaults["enabled"]))
    hard_cfg["hard_raw_window"] = bool(hard_cfg.get("hard_raw_window", hard_defaults["hard_raw_window"]))
    hard_cfg["hard_planning_window"] = bool(
        hard_cfg.get("hard_planning_window", hard_defaults["hard_planning_window"])
    )
    hard_cfg["prefilter_top_k"] = max(1, int(hard_cfg.get("prefilter_top_k", hard_defaults["prefilter_top_k"])))
    hard_cfg["max_local_starts_per_sequence"] = max(
        1,
        int(hard_cfg.get("max_local_starts_per_sequence", hard_defaults["max_local_starts_per_sequence"])),
    )
    hard_cfg["local_maxiter"] = max(1, int(hard_cfg.get("local_maxiter", hard_defaults["local_maxiter"])))
    hard_cfg["q_AA_user"] = _parse_int_list(hard_cfg.get("q_AA_user", []), minimum=1)
    q_ap_user = hard_cfg.get("q_AP_user")
    hard_cfg["q_AP_user"] = None if q_ap_user in (None, "") else max(0, int(float(str(q_ap_user).strip())))
    q_ap_candidates = hard_cfg.get("q_AP_candidates", hard_defaults["q_AP_candidates"])
    parsed_q_ap = _parse_int_list(q_ap_candidates, minimum=0)
    hard_cfg["q_AP_candidates"] = parsed_q_ap or [0, 1, 2]
    if explicit_fixed_hp_targets is not None:
        hard_cfg["fixed_hp_targets_km"] = explicit_fixed_hp_targets
    hard_cfg["fixed_hp_targets_km"] = _parse_index_float_map(hard_cfg.get("fixed_hp_targets_km", {}))

    for key in ("dv_tail_apogee_fixed_mps", "dv_tail_perigee_fixed_mps"):
        result["supersynchronous_transfer"][key] = _optional_float(result["supersynchronous_transfer"].get(key))

    result["earth"]["use_J2"] = True
    result["engine"]["use_settling"] = bool(result["engine"].get("use_settling", True))
    result["engine"]["attitude_mode"] = normalize_attitude_mode(
        result["engine"].get("attitude_mode", ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW)
    )
    result["engine"]["inertial_anchor"] = normalize_inertial_anchor(
        result["engine"].get("inertial_anchor", INERTIAL_ANCHOR_MIDPOINT)
    )
    if explicit_per_burn_attitudes is not None:
        result["engine"]["per_burn_attitude_modes"] = explicit_per_burn_attitudes
    else:
        result["engine"]["per_burn_attitude_modes"] = _parse_per_burn_attitude_modes(
            result["engine"].get("per_burn_attitude_modes", {})
        )
    result["burn_limit"]["include_settling_in_burn_time"] = bool(
        result["burn_limit"].get("include_settling_in_burn_time", True)
    )
    result["supersynchronous_transfer"]["tail_fixed_enabled"] = bool(
        result["supersynchronous_transfer"].get("tail_fixed_enabled", True)
    )
    result["supersynchronous_transfer"]["tail_fixed_count"] = max(
        0,
        int(result["supersynchronous_transfer"].get("tail_fixed_count", 2)),
    )
    raw_trim_flag = result["standard_transfer"].get("allow_equatorial_trim_burn", False)
    if isinstance(raw_trim_flag, str) and raw_trim_flag.strip().lower() == "auto":
        result["standard_transfer"]["allow_equatorial_trim_burn"] = "auto"
    else:
        result["standard_transfer"]["allow_equatorial_trim_burn"] = bool(raw_trim_flag)
    result["standard_transfer"]["equatorial_trim_e_threshold"] = max(
        1.0e-5, float(result["standard_transfer"].get("equatorial_trim_e_threshold", 5.0e-3))
    )
    result["distribution"]["allow_small_dv_correction"] = bool(
        result["distribution"].get("allow_small_dv_correction", True)
    )
    result["alpha"]["optimize_alpha"] = bool(result["alpha"].get("optimize_alpha", False))
    result["optimizer"]["enabled"] = bool(result["optimizer"].get("enabled", True))
    result["optimizer"]["method"] = str(result["optimizer"].get("method", defaults["optimizer"]["method"])).upper()
    result["optimizer"]["maxiter"] = max(1, int(result["optimizer"].get("maxiter", 900)))
    result["optimizer"]["maxfev"] = max(1, int(result["optimizer"].get("maxfev", 25000)))
    result["optimizer"]["q_fast_optimize_top_k"] = max(1, int(result["optimizer"].get("q_fast_optimize_top_k", 10)))
    result["optimizer"]["slsqp_top_k"] = max(0, int(result["optimizer"].get("slsqp_top_k", 6)))
    result["optimizer"]["slsqp_multistart_top_k"] = max(0, int(result["optimizer"].get("slsqp_multistart_top_k", 2)))
    result["optimizer"]["slsqp_maxiter"] = max(1, int(result["optimizer"].get("slsqp_maxiter", 120)))
    result["optimizer"]["random_seed"] = int(result["optimizer"].get("random_seed", 7))
    result["maneuver_count"]["min"] = max(1, int(result["maneuver_count"].get("min", 1)))
    result["maneuver_count"]["max"] = max(result["maneuver_count"]["min"], int(result["maneuver_count"].get("max", 10)))
    result["maneuver_count"]["user"] = max(0, int(result["maneuver_count"].get("user", 0)))
    result["maneuver_count"]["engineering_min_count"] = max(
        1,
        int(result["maneuver_count"].get("engineering_min_count", 1)),
    )
    result["maneuver_count"]["engineering_min_count_supersync"] = max(
        1,
        int(result["maneuver_count"].get("engineering_min_count_supersync", result["maneuver_count"]["engineering_min_count"])),
    )
    result["maneuver_count"]["engineering_min_count_standard"] = max(
        1,
        int(result["maneuver_count"].get("engineering_min_count_standard", result["maneuver_count"]["engineering_min_count"])),
    )
    if result["planner"]["maneuver_count_user"] > 0:
        result["maneuver_count"]["user"] = result["planner"]["maneuver_count_user"]
    else:
        result["planner"]["maneuver_count_user"] = result["maneuver_count"]["user"]
    result["apsis"]["q_AA_default"] = max(1, int(result["apsis"].get("q_AA_default", 3)))
    result["apsis"]["search_revolutions_max"] = max(1, int(result["apsis"].get("search_revolutions_max", 40)))
    result["apsis"]["search_initial_apogees"] = max(1, int(result["apsis"].get("search_initial_apogees", 20)))
    result["apsis"]["max_event_search"] = max(1, int(result["apsis"].get("max_event_search", 30)))
    result["apsis"]["q_count_eligible_only"] = bool(result["apsis"].get("q_count_eligible_only", True))
    result["apsis"]["allow_off_apsis_burn"] = bool(result["apsis"].get("allow_off_apsis_burn", False))
    parsed_off_indices = _parse_int_list(result["apsis"].get("off_apsis_burn_indices", [1, 2, 3]), minimum=1)
    result["apsis"]["off_apsis_burn_indices"] = parsed_off_indices or [1, 2, 3]
    result["apsis"]["off_apsis_max_offset_min"] = max(
        0.0, float(result["apsis"].get("off_apsis_max_offset_min", 45.0))
    )
    if explicit_per_burn_offsets is not None:
        result["apsis"]["per_burn_apsis_offset_min"] = explicit_per_burn_offsets
    else:
        result["apsis"]["per_burn_apsis_offset_min"] = _parse_index_float_map(
            result["apsis"].get("per_burn_apsis_offset_min", {})
        )

    for section, key in (
        ("target", "raan_window_deg"),
        ("target", "raan_delta_window_deg"),
        ("longitude", "raw_window_degE"),
        ("longitude", "planning_window_degE"),
        ("longitude", "finite_margin_window_degE"),
        ("alpha", "front_bounds_deg"),
        ("alpha", "tail_apogee_bounds_deg"),
        ("alpha", "tail_perigee_bounds_deg"),
        ("alpha", "standard_bounds_deg"),
    ):
        result[section][key] = _number_pair(result[section].get(key), defaults[section][key])
    result["target"]["raan_constraint_enabled"] = bool(result["target"].get("raan_constraint_enabled", False))
    result["target"]["raan_delta_constraint_enabled"] = bool(
        result["target"].get("raan_delta_constraint_enabled", False)
    )
    if explicit_per_burn_windows is not None:
        result["longitude"]["per_burn_windows_degE"] = explicit_per_burn_windows
    else:
        result["longitude"]["per_burn_windows_degE"] = _parse_per_burn_longitude_windows(
            result["longitude"].get("per_burn_windows_degE", {})
        )

    result["apsis"]["q_sequence_user"] = _parse_int_list(result["apsis"].get("q_sequence_user", []), minimum=1)
    alpha_template = result["alpha"].get("initial_template_deg", [])
    result["alpha"]["initial_template_deg"] = [float(value) for value in alpha_template] if isinstance(alpha_template, list) else []
    for key in ("user_dv_template_mps", "weights"):
        values = result["distribution"].get(key, [])
        result["distribution"][key] = [float(value) for value in values] if isinstance(values, list) else []
    result["distribution"]["first_post_a_control_km"] = _optional_float(
        result["distribution"].get("first_post_a_control_km")
    )
    result["hpop"] = normalize_hpop_config(result.get("hpop"))
    return result


def _merge_dict(defaults: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, default_value in defaults.items():
        source_value = source.get(key)
        if isinstance(default_value, dict):
            result[key] = _merge_dict(default_value, source_value if isinstance(source_value, dict) else {})
        else:
            result[key] = source_value if source_value is not None else default_value
    for key, value in source.items():
        if key not in result:
            result[key] = value
    return result


def _reference_config_to_internal(source: dict[str, Any]) -> dict[str, Any]:
    if "initial_orbit" not in source and "initial_mass_kg" not in source and "t0_bj" not in source:
        return source
    result = dict(source)
    initial_orbit = source.get("initial_orbit", {})
    if isinstance(initial_orbit, dict):
        initial = dict(result.get("initial", {})) if isinstance(result.get("initial"), dict) else {}
        initial["m0_kg"] = source.get("initial_mass_kg", initial.get("m0_kg", 6515.0))
        if source.get("t0_bj"):
            t0_bj = datetime.strptime(str(source["t0_bj"]), "%Y-%m-%d %H:%M:%S")
            initial["t0_epoch"] = format_utc(t0_bj.replace(tzinfo=timezone(timedelta(hours=8))).astimezone(timezone.utc))
        initial["a_km"] = initial_orbit.get("a_km", initial.get("a_km"))
        initial["e"] = initial_orbit.get("e", initial.get("e"))
        initial["i_deg"] = initial_orbit.get("i_deg", initial.get("i_deg"))
        initial["lon_node_deg"] = initial_orbit.get(
            "ascending_node_longitude_deg",
            initial_orbit.get("raan_deg", initial.get("lon_node_deg")),
        )
        initial["argp_deg"] = initial_orbit.get("argp_deg", initial.get("argp_deg"))
        initial["mean_anomaly_deg"] = initial_orbit.get("M_deg", initial.get("mean_anomaly_deg"))
        result["initial"] = initial
    planner = dict(result.get("planner", {})) if isinstance(result.get("planner"), dict) else {}
    planner["version"] = source.get("version", planner.get("version", "V4.2_simplified_transfer_type"))
    if isinstance(source.get("maneuver_count"), dict):
        planner["auto_recommend_count"] = source["maneuver_count"].get("auto_recommend_count", planner.get("auto_recommend_count", True))
        planner["force_user_count"] = source["maneuver_count"].get("force_user_count", planner.get("force_user_count", True))
        planner["maneuver_count_user"] = source["maneuver_count"].get("user", planner.get("maneuver_count_user", 0))
    result["planner"] = planner
    result.pop("initial_orbit", None)
    result.pop("initial_mass_kg", None)
    result.pop("t0_bj", None)
    result.pop("version", None)
    return result


def _coerce_hard_constraint_source(source: dict[str, Any]) -> dict[str, Any]:
    hard_cfg = source.get("hard_constraint_planner")
    if not isinstance(hard_cfg, dict):
        return source
    fixed_hp = hard_cfg.get("fixed_hp_targets_km")
    if isinstance(fixed_hp, str):
        result = dict(source)
        result["hard_constraint_planner"] = dict(hard_cfg)
        result["hard_constraint_planner"]["fixed_hp_targets_km"] = _parse_index_float_map(fixed_hp)
        return result
    return source


def _optional_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _parse_int_list(value: object, *, minimum: int) -> list[int]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        raw_items = value.replace(";", ",").split(",")
    elif isinstance(value, (list, tuple)):
        raw_items = list(value)
    else:
        raw_items = [value]
    result: list[int] = []
    for raw in raw_items:
        if raw in (None, ""):
            continue
        text = str(raw).strip()
        if not text:
            continue
        result.append(max(minimum, int(float(text))))
    return result


def _parse_index_float_map(value: object) -> dict[str, float]:
    if value in (None, ""):
        return {}
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, str):
        pairs: list[tuple[str, str]] = []
        for chunk in value.replace(";", ",").split(","):
            text = chunk.strip()
            if not text:
                continue
            if ":" in text:
                key, raw_value = text.split(":", 1)
            elif "=" in text:
                key, raw_value = text.split("=", 1)
            else:
                continue
            pairs.append((key, raw_value))
        items = pairs
    else:
        return {}
    result: dict[str, float] = {}
    for key, raw_value in items:
        index = max(1, int(float(str(key).strip())))
        result[str(index)] = float(str(raw_value).strip())
    return dict(sorted(result.items(), key=lambda item: int(item[0])))


def _number_pair(value: object, default: list[float]) -> list[float]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return [float(value[0]), float(value[1])]
    return [float(default[0]), float(default[1])]


def _parse_per_burn_attitude_modes(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    parsed: dict[str, str] = {}
    for raw_key, raw_mode in value.items():
        key_text = str(raw_key).strip()
        if key_text.upper().startswith("MV"):
            key_text = key_text[2:].strip()
        if not key_text or raw_mode in (None, ""):
            continue
        try:
            burn_index = int(float(key_text))
        except (TypeError, ValueError):
            continue
        if burn_index < 1:
            continue
        parsed[str(burn_index)] = normalize_attitude_mode(raw_mode)
    return dict(sorted(parsed.items(), key=lambda item: int(item[0])))


def _parse_per_burn_longitude_windows(value: object) -> dict[str, list[float]]:
    if not isinstance(value, dict):
        return {}
    parsed: dict[str, list[float]] = {}
    for raw_key, raw_window in value.items():
        key_text = str(raw_key).strip()
        if key_text.upper().startswith("MV"):
            key_text = key_text[2:].strip()
        if not key_text:
            continue
        try:
            burn_index = int(float(key_text))
        except (TypeError, ValueError):
            continue
        if burn_index < 1:
            continue
        low: float | None = None
        high: float | None = None
        if isinstance(raw_window, (list, tuple)) and len(raw_window) >= 2:
            try:
                low = float(raw_window[0])
                high = float(raw_window[1])
            except (TypeError, ValueError):
                low, high = None, None
        elif isinstance(raw_window, dict):
            raw_low = raw_window.get("min_degE", raw_window.get("min"))
            raw_high = raw_window.get("max_degE", raw_window.get("max"))
            if raw_low is not None and raw_high is not None:
                try:
                    low = float(raw_low)
                    high = float(raw_high)
                except (TypeError, ValueError):
                    low, high = None, None
        if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)):
            continue
        parsed[str(burn_index)] = [low, high]
    return dict(sorted(parsed.items(), key=lambda item: int(item[0])))


def _has_per_burn_longitude_window(config: dict[str, Any], burn_index: int) -> bool:
    per_burn = config.get("longitude", {}).get("per_burn_windows_degE")
    return isinstance(per_burn, dict) and str(int(burn_index)) in per_burn


def _terminal_raan_constraint(config: dict[str, Any]) -> tuple[bool, list[float]]:
    target = config.get("target", {})
    enabled = bool(target.get("raan_constraint_enabled", False))
    raw_window = target.get("raan_window_deg", [0.0, 360.0])
    window = _number_pair(raw_window, [0.0, 360.0])
    return enabled, window


def _terminal_raan_delta_constraint(config: dict[str, Any]) -> tuple[bool, list[float]]:
    target = config.get("target", {})
    enabled = bool(target.get("raan_delta_constraint_enabled", False))
    raw_window = target.get("raan_delta_window_deg", [-180.0, 180.0])
    window = _number_pair(raw_window, [-180.0, 180.0])
    return enabled, window


def _linear_range_excess(value: float, bounds: list[float]) -> float:
    low = min(float(bounds[0]), float(bounds[1]))
    high = max(float(bounds[0]), float(bounds[1]))
    if low <= float(value) <= high:
        return 0.0
    return min(abs(float(value) - low), abs(float(value) - high))


def _per_burn_apsis_offset_min(config: dict[str, Any], burn_index: int) -> float:
    offsets = config.get("apsis", {}).get("per_burn_apsis_offset_min")
    if isinstance(offsets, dict):
        key = str(int(burn_index))
        if key in offsets:
            return float(offsets[key])
    return 0.0


def _burn_longitude_window(config: dict[str, Any], burn_index: int, *, kind: str = "planning") -> list[float]:
    longitude_cfg = config.get("longitude", {})
    per_burn = longitude_cfg.get("per_burn_windows_degE")
    key = str(int(burn_index))
    if isinstance(per_burn, dict) and key in per_burn:
        entry = per_burn[key]
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            return [float(entry[0]), float(entry[1])]
    if kind == "raw":
        return list(longitude_cfg["raw_window_degE"])
    if kind == "finite_margin":
        return list(longitude_cfg["finite_margin_window_degE"])
    return list(longitude_cfg["planning_window_degE"])


def _classify_orbit(config: dict[str, Any], r_a0: float, a_target: float) -> str:
    orbit_cfg = config["orbit_type"]
    mode = str(orbit_cfg.get("mode", "auto"))
    if mode in {"supersynchronous_transfer", "standard_transfer", "general_transfer"}:
        return mode
    if r_a0 > a_target + float(orbit_cfg["supersync_transfer_margin_km"]):
        return "supersynchronous_transfer"
    if abs(r_a0 - a_target) <= float(orbit_cfg["standard_transfer_apogee_margin_km"]):
        return "standard_transfer"
    return "general_transfer"


def _first_post_a_control_km(config: dict[str, Any]) -> float | None:
    return _optional_float(config.get("distribution", {}).get("first_post_a_control_km"))


def config_from_orbital_elements(
    payload: dict[str, Any],
    elements: OrbitalElements,
    *,
    epoch_utc: str,
    mass_kg: float | None = None,
) -> dict[str, Any]:
    config = normalize_design_maneuver_strategy_payload(payload)
    for key in (
        "hp_km",
        "ha_km",
        "raan_deg",
        "true_anomaly_deg",
        "r_km",
        "v_km_s",
        "r_m",
        "v_m_s",
        "r_ecef_km",
        "v_ecef_km_s",
        "r_ecef_m",
        "v_ecef_m_s",
        "tle_line1",
        "tle_line2",
        "tle",
        "use_tle_epoch",
        "_tle_epoch_resolved",
    ):
        config["initial"].pop(key, None)
    config["initial"]["state_input_type"] = "keplerian"
    config["initial"]["t0_epoch"] = format_utc(epoch_utc)
    config["initial"]["a_km"] = float(elements.semi_major_axis_km)
    config["initial"]["e"] = float(elements.eccentricity)
    config["initial"]["i_deg"] = float(elements.inclination_deg)
    config["initial"]["lon_node_deg"] = float(elements.raan_deg)
    config["initial"]["argp_deg"] = float(elements.argument_of_periapsis_deg)
    config["initial"]["mean_anomaly_deg"] = float(elements.true_anomaly_deg)
    if mass_kg is not None:
        config["initial"]["m0_kg"] = float(mass_kg)
    return normalize_design_maneuver_strategy_payload(config)


def parse_q_sequence(q_sequence: Any) -> list[int]:
    """Parse a q-sequence from list/tuple/comma-separated string into ints.

    For V5.1 supersynchronous transfer with N burns (N >= 3), q_sequence has
    length N - 1: the first N - 2 entries are apogee-to-apogee revolutions (>= 1),
    and the last entry is apogee-to-perigee revolutions (>= 0).
    """
    if q_sequence in (None, ""):
        return []
    if isinstance(q_sequence, str):
        raw_items = q_sequence.replace(";", ",").split(",")
    elif isinstance(q_sequence, (list, tuple)):
        raw_items = list(q_sequence)
    else:
        raise ValueError(f"Invalid q_sequence format: {q_sequence!r}")
    values: list[int] = []
    for raw in raw_items:
        if raw in (None, ""):
            continue
        text = str(raw).strip()
        if not text:
            continue
        values.append(int(float(text)))
    return values


MISSION_MODE_AUTO = "auto"
MISSION_MODE_SUPERSYNC_5BURN = "supersync_5burn"
MISSION_MODE_STANDARD_4BURN = "standard_4burn"
MISSION_MODE_SUPERSYNC_NA1P = "supersync_na1p"
MISSION_MODE_STANDARD_NA = "standard_na"
_MISSION_MODE_ALIASES = {
    "": MISSION_MODE_AUTO,
    "auto": MISSION_MODE_AUTO,
    "supersync_5burn": MISSION_MODE_SUPERSYNC_5BURN,
    "supersync": MISSION_MODE_SUPERSYNC_5BURN,
    "supersynchronous": MISSION_MODE_SUPERSYNC_5BURN,
    "supersynchronous_transfer": MISSION_MODE_SUPERSYNC_5BURN,
    "4a1p": MISSION_MODE_SUPERSYNC_5BURN,
    "5burn": MISSION_MODE_SUPERSYNC_5BURN,
    "supersync_na1p": MISSION_MODE_SUPERSYNC_NA1P,
    "supersync_nburn": MISSION_MODE_SUPERSYNC_NA1P,
    "na1p": MISSION_MODE_SUPERSYNC_NA1P,
    "(n-1)a+1p": MISSION_MODE_SUPERSYNC_NA1P,
    "standard_4burn": MISSION_MODE_STANDARD_4BURN,
    "standard": MISSION_MODE_STANDARD_4BURN,
    "standard_transfer": MISSION_MODE_STANDARD_4BURN,
    "4a": MISSION_MODE_STANDARD_4BURN,
    "4burn": MISSION_MODE_STANDARD_4BURN,
    "standard_na": MISSION_MODE_STANDARD_NA,
    "standard_nburn": MISSION_MODE_STANDARD_NA,
    "na": MISSION_MODE_STANDARD_NA,
}


def is_supersync_mode(mode: Any) -> bool:
    return str(mode or "").strip().lower() in (MISSION_MODE_SUPERSYNC_5BURN, MISSION_MODE_SUPERSYNC_NA1P)


def is_standard_mode(mode: Any) -> bool:
    return str(mode or "").strip().lower() in (MISSION_MODE_STANDARD_4BURN, MISSION_MODE_STANDARD_NA)


def normalize_mission_mode(mode: Any) -> str:
    raw = str(mode or "auto").strip().lower()
    if raw in _MISSION_MODE_ALIASES:
        return _MISSION_MODE_ALIASES[raw]
    raise ValueError(
        f"不支持的 mission_mode: {mode!r}（仅支持 'auto'、'supersync_5burn'、'supersync_na1p'、'standard_4burn'、'standard_na'）"
    )


def resolve_mission_mode(
    config: dict[str, Any] | None,
    *,
    mission_mode: str | None = None,
) -> str:
    """Resolve concrete mission mode ('supersync_5burn', 'supersync_na1p', 'standard_4burn', or 'standard_na')."""
    cfg = normalize_design_maneuver_strategy_payload(config)
    if mission_mode not in (None, ""):
        explicit = normalize_mission_mode(mission_mode)
        if explicit != MISSION_MODE_AUTO:
            return explicit
    configured = normalize_mission_mode(cfg["planner"].get("mission_mode", "auto"))
    if configured != MISSION_MODE_AUTO:
        return configured
    initial = cfg["initial"]
    r_a0 = float(initial["a_km"]) * (1.0 + float(initial["e"]))
    a_target = float(cfg["target"]["a_km"])
    orbit_type = _classify_orbit(cfg, r_a0, a_target)
    user_n = int(cfg["maneuver_count"].get("user", 0))
    if orbit_type == "standard_transfer":
        if user_n >= 2 and user_n != 4:
            return MISSION_MODE_STANDARD_NA
        return MISSION_MODE_STANDARD_4BURN
    if user_n >= 3 and user_n != 5:
        return MISSION_MODE_SUPERSYNC_NA1P
    return MISSION_MODE_SUPERSYNC_5BURN


def resolve_standard_burn_count(config: dict[str, Any], resolved_mode: str) -> int:
    if resolved_mode == MISSION_MODE_STANDARD_4BURN:
        return 4
    hard_cfg = config.get("hard_constraint_planner", {})
    q_aa_user = [int(v) for v in hard_cfg.get("q_AA_user", [])]
    if str(config.get("apsis", {}).get("pattern_mode", "auto")) == "user" and 1 <= len(q_aa_user) <= 7:
        return len(q_aa_user) + 1
    user_n = int(config.get("maneuver_count", {}).get("user", 0))
    if user_n >= 2:
        return max(2, min(8, user_n))
    return 4


def resolve_supersync_burn_count(config: dict[str, Any], resolved_mode: str, *, recommended_count: int = 5) -> int:
    if resolved_mode == MISSION_MODE_SUPERSYNC_5BURN:
        return 5
    hard_cfg = config.get("hard_constraint_planner", {})
    q_aa_user = [int(v) for v in hard_cfg.get("q_AA_user", [])]
    if str(config.get("apsis", {}).get("pattern_mode", "auto")) == "user" and 1 <= len(q_aa_user) <= 6:
        return len(q_aa_user) + 2
    user_n = int(config.get("maneuver_count", {}).get("user", 0))
    if user_n >= 3:
        return max(3, min(8, user_n))
    return max(3, min(8, int(recommended_count)))


def apply_mission_mode_override(
    config: dict[str, Any] | None,
    mission_mode: str | None,
) -> dict[str, Any]:
    updated = copy.deepcopy(normalize_design_maneuver_strategy_payload(config))
    if mission_mode not in (None, ""):
        updated["planner"]["mission_mode"] = normalize_mission_mode(mission_mode)
    return normalize_design_maneuver_strategy_payload(updated)


def apply_user_q_sequence_override(
    config: dict[str, Any] | None,
    q_sequence: Any,
    *,
    mission_mode: str | None = None,
) -> dict[str, Any]:
    """Return a normalized copy of ``config`` pinned to the given ``q_sequence``."""
    parsed = parse_q_sequence(q_sequence)
    updated = apply_mission_mode_override(config, mission_mode)
    resolved_mode = resolve_mission_mode(updated, mission_mode=mission_mode)

    if resolved_mode == MISSION_MODE_STANDARD_4BURN:
        if len(parsed) != 3:
            raise ValueError(
                f"标准转移 4 次远地点（standard_4burn）的 q_sequence 必须包含 3 个元素（例如 [3, 3, 2]），实际收到: {q_sequence!r}"
            )
        q_aa = [max(1, int(v)) for v in parsed]
        updated["apsis"]["pattern_mode"] = "user"
        updated["apsis"]["pattern_user"] = "A,A,A,A"
        updated["apsis"]["q_sequence_user"] = list(q_aa)
        updated["hard_constraint_planner"]["q_AA_user"] = list(q_aa)
        updated["hard_constraint_planner"]["q_AP_user"] = None
        updated["maneuver_count"]["user"] = 4
        updated["planner"]["maneuver_count_user"] = 4
        return normalize_design_maneuver_strategy_payload(updated)

    if resolved_mode == MISSION_MODE_STANDARD_NA:
        if not (1 <= len(parsed) <= 7):
            raise ValueError(
                f"标准转移 N 次远地点（standard_na, N=2~8）的 q_sequence 必须包含 1~7 个元素，实际收到: {q_sequence!r}"
            )
        q_aa = [max(1, int(v)) for v in parsed]
        total_count = len(q_aa) + 1
        updated["apsis"]["pattern_mode"] = "user"
        updated["apsis"]["pattern_user"] = ",".join(["A"] * total_count)
        updated["apsis"]["q_sequence_user"] = list(q_aa)
        updated["hard_constraint_planner"]["q_AA_user"] = list(q_aa)
        updated["hard_constraint_planner"]["q_AP_user"] = None
        updated["maneuver_count"]["user"] = total_count
        updated["planner"]["maneuver_count_user"] = total_count
        return normalize_design_maneuver_strategy_payload(updated)

    if resolved_mode == MISSION_MODE_SUPERSYNC_NA1P:
        if not (2 <= len(parsed) <= 7):
            raise ValueError(
                f"超同步 N 次变轨（supersync_na1p, N=3~8）的 q_sequence 必须包含 2~7 个元素（前 N-2 个远地点间隔 + 1 个近地点间隔），实际收到: {q_sequence!r}"
            )
        q_aa = [max(1, int(v)) for v in parsed[:-1]]
        q_ap = max(0, int(parsed[-1]))
        total_count = len(q_aa) + 2
        updated["apsis"]["pattern_mode"] = "user"
        updated["apsis"]["pattern_user"] = ",".join(["A"] * (total_count - 1) + ["P"])
        updated["apsis"]["q_sequence_user"] = list(q_aa)
        updated["hard_constraint_planner"]["q_AA_user"] = list(q_aa)
        updated["hard_constraint_planner"]["q_AP_user"] = int(q_ap)
        updated["maneuver_count"]["user"] = total_count
        updated["planner"]["maneuver_count_user"] = total_count
        return normalize_design_maneuver_strategy_payload(updated)

    if len(parsed) != 4:
        raise ValueError(
            f"超同步 5 次变轨（supersync_5burn）的 q_sequence 必须包含 4 个元素（例如 [3, 3, 2, 0]），实际收到: {q_sequence!r}"
        )
    q_aa = [max(1, int(v)) for v in parsed[:-1]]
    q_ap = max(0, int(parsed[-1]))
    updated["apsis"]["pattern_mode"] = "user"
    updated["apsis"]["pattern_user"] = "A,A,A,A,P"
    updated["apsis"]["q_sequence_user"] = list(q_aa)
    updated["hard_constraint_planner"]["q_AA_user"] = list(q_aa)
    updated["hard_constraint_planner"]["q_AP_user"] = int(q_ap)
    total_count = len(q_aa) + 2
    updated["maneuver_count"]["user"] = total_count
    updated["planner"]["maneuver_count_user"] = total_count
    return normalize_design_maneuver_strategy_payload(updated)
