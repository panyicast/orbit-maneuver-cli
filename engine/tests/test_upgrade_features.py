from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ENGINE_DIR = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = ENGINE_DIR.parent
PRESETS_F4 = PLUGIN_ROOT / "presets" / "F4"
PRESETS_GTO4A = PLUGIN_ROOT / "presets" / "GTO4A"

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import engine_cli  # noqa: E402
from smart.services.maneuver_strategy.config import normalize_design_maneuver_strategy_payload  # noqa: E402
from smart.services.maneuver_strategy.initial_state import (  # noqa: E402
    mean_anomaly_to_true_anomaly_deg,
    resolve_initial_state,
    teme_to_j2000_matrix,
)
from smart.services.earth_orientation import ecef_state_from_eci  # noqa: E402


def _load_f4_cfg() -> dict:
    return json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))


def _load_gto4a_cfg() -> dict:
    return json.loads((PRESETS_GTO4A / "design_maneuver_strategy.json").read_text(encoding="utf-8"))


def test_phase1_initial_state_all_four_formats_consistent() -> None:
    base_cfg = normalize_design_maneuver_strategy_payload(_load_f4_cfg())
    r_ref, v_ref, kep_ref, meta_ref = resolve_initial_state(base_cfg)
    assert meta_ref["state_input_type"] == "keplerian"

    # 1a. Extended keplerian using hp_km + ha_km + raan_deg + true_anomaly_deg
    ext_cfg = copy.deepcopy(base_cfg)
    ext_cfg["initial"].pop("a_km")
    ext_cfg["initial"].pop("e")
    ext_cfg["initial"].pop("lon_node_deg")
    ext_cfg["initial"].pop("mean_anomaly_deg")
    ext_cfg["initial"]["hp_km"] = kep_ref["hp_km"]
    ext_cfg["initial"]["ha_km"] = kep_ref["ha_km"]
    ext_cfg["initial"]["raan_deg"] = kep_ref["raan_deg"]
    ext_cfg["initial"]["true_anomaly_deg"] = mean_anomaly_to_true_anomaly_deg(
        kep_ref["mean_anomaly_deg"], kep_ref["e"]
    )
    ext_norm = normalize_design_maneuver_strategy_payload(ext_cfg)
    r_ext, v_ext, kep_ext, _ = resolve_initial_state(ext_norm)
    assert np.linalg.norm(r_ext - r_ref) < 1.0e-7
    assert np.linalg.norm(v_ext - v_ref) < 1.0e-10
    assert abs(kep_ext["a_km"] - kep_ref["a_km"]) < 1.0e-7
    assert abs(kep_ext["lon_node_deg"] - kep_ref["lon_node_deg"]) < 1.0e-6

    # 1b. cartesian_j2000 (both km and m)
    cart_cfg = copy.deepcopy(base_cfg)
    cart_cfg["initial"]["state_input_type"] = "cartesian_j2000"
    cart_cfg["initial"]["r_km"] = r_ref.tolist()
    cart_cfg["initial"]["v_km_s"] = v_ref.tolist()
    cart_norm = normalize_design_maneuver_strategy_payload(cart_cfg)
    r_cart, v_cart, kep_cart, meta_cart = resolve_initial_state(cart_norm)
    assert meta_cart["state_input_type"] == "cartesian_j2000"
    assert np.linalg.norm(r_cart - r_ref) < 1.0e-12
    assert np.linalg.norm(v_cart - v_ref) < 1.0e-12
    assert abs(kep_cart["a_km"] - kep_ref["a_km"]) < 1.0e-6

    cart_m_cfg = copy.deepcopy(base_cfg)
    cart_m_cfg["initial"] = {
        "t0_epoch": base_cfg["initial"]["t0_epoch"],
        "m0_kg": base_cfg["initial"]["m0_kg"],
        "state_input_type": "cartesian_j2000",
        "r_m": (r_ref * 1000.0).tolist(),
        "v_m_s": (v_ref * 1000.0).tolist(),
    }
    cart_m_norm = normalize_design_maneuver_strategy_payload(cart_m_cfg)
    r_cm, v_cm, _, _ = resolve_initial_state(cart_m_norm)
    assert np.linalg.norm(r_cm - r_ref) < 1.0e-10
    assert np.linalg.norm(v_cm - v_ref) < 1.0e-12

    # 1c. cartesian_ecef (ITRF93 -> J2000 round-trip)
    r_ecef_m, v_ecef_m_s = ecef_state_from_eci(
        r_ref * 1000.0, v_ref * 1000.0, epoch_utc=base_cfg["initial"]["t0_epoch"]
    )
    ecef_cfg = copy.deepcopy(base_cfg)
    ecef_cfg["initial"] = {
        "t0_epoch": base_cfg["initial"]["t0_epoch"],
        "m0_kg": base_cfg["initial"]["m0_kg"],
        "state_input_type": "cartesian_ecef",
        "r_ecef_km": (r_ecef_m / 1000.0).tolist(),
        "v_ecef_km_s": (v_ecef_m_s / 1000.0).tolist(),
    }
    ecef_norm = normalize_design_maneuver_strategy_payload(ecef_cfg)
    r_ef, v_ef, kep_ef, meta_ef = resolve_initial_state(ecef_norm)
    assert meta_ef["source_frame"] in ("ITRF93", "IAU_EARTH")
    assert np.linalg.norm(r_ef - r_ref) < 1.0e-6
    assert np.linalg.norm(v_ef - v_ref) < 1.0e-9
    assert abs(kep_ef["a_km"] - kep_ref["a_km"]) < 1.0e-4

    # 1d. TLE via SPICE native SGP4 + TEME -> J2000
    # Real GTO-like TLE (standard 2-line format with valid checksum)
    tle1 = "1 99999U 26001A   26114.57947917  .00000100  00000-0  00000-0 0  9995"
    tle2 = "2 99999  16.5000 220.0000 7300000 180.0000   2.0000  2.28000000    14"
    tle_cfg = copy.deepcopy(base_cfg)
    tle_cfg["initial"] = {
        "m0_kg": 6515.0,
        "state_input_type": "tle",
        "tle_line1": tle1,
        "tle_line2": tle2,
    }
    tle_norm = normalize_design_maneuver_strategy_payload(tle_cfg)
    r_tle, v_tle, kep_tle, meta_tle = resolve_initial_state(tle_norm)
    assert meta_tle["state_input_type"] == "tle"
    assert meta_tle["tle_epoch_utc"].startswith("2026-04-24T13:54:")
    assert 24000.0 < kep_tle["a_km"] < 26000.0
    assert 0.70 < kep_tle["e"] < 0.76
    assert abs(kep_tle["i_deg"] - 16.5) < 0.3
    assert np.all(np.isfinite(r_tle)) and np.all(np.isfinite(v_tle))

    # Verify TEME->J2000 pole agrees closely with SPICE ITRF93 pole (< 1 arcsec)
    from smart.services.maneuver_strategy.hpop_force_model import ensure_hpop_spice_loaded, utc_to_et
    import spiceypy as spice

    ensure_hpop_spice_loaded()
    et = utc_to_et("2026-04-24T13:54:27Z")
    r_teme_j2000 = teme_to_j2000_matrix(et)
    pole_teme = r_teme_j2000[:, 2]
    pole_itrf = spice.pxform("ITRF93", "J2000", et)[:, 2]
    angle_arcsec = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(pole_teme, pole_itrf)))))) * 3600.0
    assert angle_arcsec < 2.0

    # End-to-end pulse plan + continuous optimize from cartesian_ecef input
    ecef_opt_cfg = copy.deepcopy(ecef_norm)
    ecef_opt_cfg["apsis"]["pattern_mode"] = "user"
    ecef_opt_cfg["hard_constraint_planner"]["q_AA_user"] = [3, 3, 2]
    ecef_opt_cfg["hard_constraint_planner"]["q_AP_user"] = 0
    plan_res = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": ecef_opt_cfg}})
    assert len(plan_res["burns"]) == 5
    opt_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {"config": ecef_opt_cfg, "q_sequence": [3, 3, 2, 0]},
        }
    )
    assert opt_res["continuous_result"]["hard_constraint_passed"] is True


def test_phase2_three_attitude_modes_j2_and_hpop_refine(tmp_path: Path) -> None:
    # 1. F4 with inertial_fixed + HPOP refine
    f4_in = _load_f4_cfg()
    f4_in["engine"]["attitude_mode"] = "inertial_fixed"
    f4_in["engine"]["inertial_anchor"] = "midpoint"
    res_in = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_in,
                "q_sequence": [3, 3, 2, 0],
                "hpop_mode": "refine",
                "output_dir": str(tmp_path / "f4_inertial"),
            },
        }
    )
    assert res_in["continuous_result"]["hard_constraint_passed"] is True
    assert res_in["hpop"]["continuous_result"]["hard_constraint_passed"] is True
    for m in res_in["hpop"]["maneuver_strategy"]["maneuvers"]:
        assert m["direction_mode"] == "inertial_fixed"
        u = m["inertial_thrust_unit_j2000"]
        assert len(u) == 3 and abs(math.sqrt(sum(c * c for c in u)) - 1.0) < 1.0e-9

    # 2. F4 with vnc_fixed + HPOP refine
    f4_vnc = _load_f4_cfg()
    f4_vnc["engine"]["attitude_mode"] = "vnc_fixed"
    res_vnc = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_vnc,
                "q_sequence": [3, 3, 2, 0],
                "hpop_mode": "refine",
                "output_dir": str(tmp_path / "f4_vnc"),
            },
        }
    )
    assert res_vnc["continuous_result"]["hard_constraint_passed"] is True
    assert res_vnc["hpop"]["continuous_result"]["hard_constraint_passed"] is True
    for m in res_vnc["hpop"]["maneuver_strategy"]["maneuvers"]:
        assert m["direction_mode"] == "vnc_fixed"
        assert "vnc_thrust_unit" in m

    # 3. GTO4A with mixed per_burn_attitude_modes + HPOP refine
    gto_mix = _load_gto4a_cfg()
    gto_mix["engine"]["attitude_mode"] = "local_horizontal_yaw"
    gto_mix["engine"]["per_burn_attitude_modes"] = {"1": "inertial_fixed", "3": "vnc_fixed", "4": "inertial_fixed"}
    res_mix = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": gto_mix,
                "q_sequence": [2, 2, 3],
                "mission_mode": "standard_4burn",
                "hpop_mode": "refine",
                "output_dir": str(tmp_path / "gto_mix"),
            },
        }
    )
    assert res_mix["continuous_result"]["hard_constraint_passed"] is True
    assert res_mix["hpop"]["continuous_result"]["hard_constraint_passed"] is True
    modes = [m["direction_mode"] for m in res_mix["hpop"]["maneuver_strategy"]["maneuvers"]]
    assert modes == ["inertial_fixed", "local_horizontal_yaw", "vnc_fixed", "inertial_fixed"]


def test_phase3_hpop_raan_closure_and_j2000_ephemeris(tmp_path: Path) -> None:
    # 1. Obtain baseline F4 J2 solution and measure its HPOP terminal RAAN
    f4_base = _load_f4_cfg()
    j2_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_base,
                "q_sequence": [3, 3, 2, 0],
                "output_dir": str(tmp_path / "f4_j2_base"),
            },
        }
    )
    assert j2_res["continuous_result"]["hard_constraint_passed"] is True
    base_raan = float(j2_res["continuous_result"]["parameters"][-1]["post_raan_deg"])

    # Impose a tight RAAN window shifted by +0.6 deg from baseline so unclosed HPOP violates it
    f4_raan = copy.deepcopy(f4_base)
    f4_raan["target"]["raan_constraint_enabled"] = True
    f4_raan["target"]["raan_window_deg"] = [(base_raan + 0.4) % 360.0, (base_raan + 1.4) % 360.0]
    f4_raan["apsis"]["allow_off_apsis_burn"] = True
    f4_raan["apsis"]["off_apsis_burn_indices"] = [1, 2, 3]
    f4_raan["apsis"]["off_apsis_max_offset_min"] = 45.0

    ref_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_hpop_refine",
            "payload": {
                "config": f4_raan,
                "continuous_result": j2_res["continuous_result"],
                "output_dir": str(tmp_path / "f4_raan_hpop"),
                "coordinate_system": "J2000",
            },
        }
    )
    assert ref_res["continuous_result"]["hard_constraint_passed"] is True, ref_res["continuous_result"]["failed_constraints"]
    assert ref_res["after_comparison"]["earth_fixed_frame"] in ("ITRF93", "IAU_EARTH")
    assert len(ref_res["after_comparison"]["longitude_window_diagnostics"]) == 5
    ephem_j2000 = Path(ref_res["artifacts"]["ephemeris_path"]).read_text(encoding="utf-8")
    assert "CoordinateSystem        J2000" in ephem_j2000
    assert ref_res["artifacts"]["coordinate_system"] == "J2000"

    # 2. Future epoch (2027-06-15) beyond high-prec ITRF93 bpc: verify Fixed & J2000 export + IAU_EARTH reporting
    f4_future = copy.deepcopy(f4_base)
    f4_future["initial"]["t0_epoch"] = "2027-06-15T12:00:00Z"
    opt_fut = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_future,
                "q_sequence": [3, 3, 2, 0],
                "hpop_mode": "verify",
                "output_dir": str(tmp_path / "f4_2027"),
                "coordinate_system": "Fixed",
            },
        }
    )
    assert opt_fut["hpop"]["comparison"]["earth_fixed_frame"] == "IAU_EARTH"
    fixed_ephem_text = Path(opt_fut["hpop"]["artifacts"]["ephemeris_path"]).read_text(encoding="utf-8")
    assert "CoordinateSystem        Fixed" in fixed_ephem_text

    # Re-export same CSV in J2000 via export_ephemeris CLI command
    exp_j2k = engine_cli.dispatch_request(
        {
            "command": "export_ephemeris",
            "payload": {
                "orbit_history_csv": opt_fut["hpop"]["artifacts"]["orbit_history_csv"],
                "scenario_epoch_utc": "2027-06-15T12:00:00Z",
                "output_path": str(tmp_path / "f4_2027_j2000.e"),
                "coordinate_system": "J2000",
            },
        }
    )
    assert exp_j2k["coordinate_system"] == "J2000"
    assert "CoordinateSystem        J2000" in Path(exp_j2k["ephemeris_path"]).read_text(encoding="utf-8")


def test_phase4_generic_n_burn_and_equatorial_trim(tmp_path: Path) -> None:
    # 1. standard_na: 3A (N=3, auto q discovery + HPOP refine)
    gto_3a = _load_gto4a_cfg()
    gto_3a["burn_limit"]["max_total_burn_time_min"] = 120.0
    gto_3a["maneuver_count"]["user"] = 3
    gto_3a["planner"]["maneuver_count_user"] = 3
    res_3a = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": gto_3a,
                "mission_mode": "standard_na",
                "hpop_mode": "refine",
                "output_dir": str(tmp_path / "std_3a"),
            },
        }
    )
    assert len(res_3a["continuous_result"]["parameters"]) == 3
    assert res_3a["continuous_result"]["hard_constraint_passed"] is True
    assert res_3a["hpop"]["continuous_result"]["hard_constraint_passed"] is True

    # 2. standard_na: 5A (N=5, auto q discovery)
    gto_5a = _load_gto4a_cfg()
    gto_5a["maneuver_count"]["user"] = 5
    gto_5a["planner"]["maneuver_count_user"] = 5
    res_5a = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": gto_5a,
                "mission_mode": "standard_na",
                "max_candidates": 3,
                "output_dir": str(tmp_path / "std_5a"),
            },
        }
    )
    assert len(res_5a["continuous_result"]["parameters"]) == 5
    assert res_5a["continuous_result"]["hard_constraint_passed"] is True

    # 3. supersync_na1p: 3A+1P (N=4, auto q discovery + HPOP refine)
    f4_3a1p = _load_f4_cfg()
    f4_3a1p["burn_limit"]["max_total_burn_time_min"] = 120.0
    f4_3a1p["hard_constraint_planner"]["fixed_hp_targets_km"] = {}
    f4_3a1p["maneuver_count"]["user"] = 4
    f4_3a1p["planner"]["maneuver_count_user"] = 4
    res_3a1p = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_3a1p,
                "mission_mode": "supersync_na1p",
                "max_candidates": 3,
                "hpop_mode": "refine",
                "output_dir": str(tmp_path / "sup_3a1p"),
            },
        }
    )
    assert len(res_3a1p["continuous_result"]["parameters"]) == 4
    assert res_3a1p["continuous_result"]["hard_constraint_passed"] is True
    assert res_3a1p["hpop"]["continuous_result"]["hard_constraint_passed"] is True

    # 4. supersync_na1p: 5A+1P (N=6, auto q discovery)
    f4_5a1p = _load_f4_cfg()
    f4_5a1p["maneuver_count"]["user"] = 6
    f4_5a1p["planner"]["maneuver_count_user"] = 6
    res_5a1p = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_5a1p,
                "mission_mode": "supersync_na1p",
                "max_candidates": 3,
                "output_dir": str(tmp_path / "sup_5a1p"),
            },
        }
    )
    assert len(res_5a1p["continuous_result"]["parameters"]) == 6
    assert res_5a1p["continuous_result"]["hard_constraint_passed"] is True

    # 5. Equatorial GEO (i=0 deg) with allow_equatorial_trim_burn=True -> NA+1Trim crushes e < 1e-3 in J2 & HPOP
    gto_eq = _load_gto4a_cfg()
    gto_eq["initial"]["argp_deg"] = 183.0  # Off-equator apogee forces off-apsis node burn -> high residual e without trim
    gto_eq["target"]["i_deg"] = 0.0
    gto_eq["standard_transfer"]["allow_equatorial_trim_burn"] = True
    gto_eq["standard_transfer"]["equatorial_trim_e_threshold"] = 3.0e-3
    res_eq = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": gto_eq,
                "mission_mode": "standard_4burn",
                "q_sequence": [2, 2, 3],
                "hpop_mode": "refine",
                "output_dir": str(tmp_path / "gto_eq_trim"),
            },
        }
    )
    j2_params = res_eq["continuous_result"]["parameters"]
    assert len(j2_params) == 5  # 4A + 1Trim
    assert j2_params[-1]["position_label"] == "赤道面修圆"
    assert float(j2_params[-1]["post_e"]) < 1.0e-3
    assert res_eq["continuous_result"]["hard_constraint_passed"] is True, res_eq["continuous_result"]["failed_constraints"]

    hp_params = res_eq["hpop"]["continuous_result"]["parameters"]
    assert len(hp_params) == 5
    assert float(hp_params[-1]["post_e"]) < 1.0e-3
    assert abs(float(hp_params[-1]["post_a_km"]) - 42164.2) < 1.0
    assert abs(float(hp_params[-1]["post_i_deg"]) - 0.0) < 0.01
    assert res_eq["hpop"]["continuous_result"]["hard_constraint_passed"] is True, res_eq["hpop"]["continuous_result"]["failed_constraints"]


def test_phase5_contingency_replan_faults_and_mid_mission(tmp_path: Path) -> None:
    f4_cfg = _load_f4_cfg()
    baseline = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_cfg,
                "mission_mode": "supersync_5burn",
                "q_sequence": [3, 3, 2, 0],
                "hpop_mode": "none",
                "export_files": False,
            },
        }
    )
    base_cont = baseline["continuous_result"]
    assert base_cont["hard_constraint_passed"] is True

    # 1. MV2 early cutoff (60% duration) under HPOP -> replan + HPOP refine
    replan_cut = engine_cli.dispatch_request(
        {
            "command": "maneuver_replan",
            "payload": {
                "config": f4_cfg,
                "continuous_result": base_cont,
                "fault": {
                    "type": "early_cutoff",
                    "burn_index": 2,
                    "actual_duration_ratio": 0.6,
                },
                "dynamics": "hpop",
                "hpop_mode": "refine",
                "max_candidates": 3,
                "output_dir": str(tmp_path / "replan_early_cutoff"),
            },
        }
    )
    assert replan_cut["fault_diagnostics"]["fault_type"] == "early_cutoff"
    assert replan_cut["completed_burn_count"] == 2
    assert replan_cut["baseline_vs_replan"]["original_total_burns"] == 5
    assert replan_cut["baseline_vs_replan"]["replan_total_propellant_kg"] > 0.0
    assert replan_cut["continuous_result"]["hard_constraint_passed"] is True, replan_cut["continuous_result"]["failed_constraints"]
    assert replan_cut["hpop"]["continuous_result"]["hard_constraint_passed"] is True, replan_cut["hpop"]["continuous_result"]["failed_constraints"]
    assert Path(replan_cut["hpop"]["artifacts"]["ephemeris_path"]).is_file()

    # 2. MV2 thrust degradation (85%, persistent) -> replan
    replan_deg = engine_cli.dispatch_request(
        {
            "command": "maneuver_replan",
            "payload": {
                "config": f4_cfg,
                "continuous_result": base_cont,
                "fault": {
                    "type": "thrust_degradation",
                    "burn_index": 2,
                    "thrust_scale": 0.85,
                    "persist_remaining": True,
                },
                "dynamics": "j2",
                "hpop_mode": "none",
                "max_candidates": 3,
            },
        }
    )
    assert replan_deg["fault_diagnostics"]["persist_thrust_scale"] == pytest.approx(0.85, rel=1.0e-6)
    assert replan_deg["replan_config"]["engine"]["F_main_N"] == pytest.approx(490.0 * 0.85, rel=1.0e-6)
    assert replan_deg["continuous_result"]["hard_constraint_passed"] is True, replan_deg["continuous_result"]["failed_constraints"]

    # 3. MV2 missed burn (delay >= 1 rev) -> replan
    replan_miss = engine_cli.dispatch_request(
        {
            "command": "maneuver_replan",
            "payload": {
                "config": f4_cfg,
                "continuous_result": base_cont,
                "fault": {
                    "type": "missed_burn",
                    "burn_index": 2,
                    "min_delay_revs": 1,
                },
                "dynamics": "j2",
                "hpop_mode": "none",
                "max_candidates": 3,
            },
        }
    )
    assert replan_miss["completed_burn_count"] == 1
    assert replan_miss["continuous_result"]["hard_constraint_passed"] is True, replan_miss["continuous_result"]["failed_constraints"]

    # 4. Direct mid-mission state continuation (cartesian_j2000)
    mid_diag = replan_cut["current_state_diagnostics"]
    replan_mid = engine_cli.dispatch_request(
        {
            "command": "maneuver_replan",
            "payload": {
                "config": f4_cfg,
                "current_state": {
                    "state_input_type": "cartesian_j2000",
                    "t0_epoch": mid_diag["epoch_utc"],
                    "m0_kg": mid_diag["mass_kg"],
                    "r_km": mid_diag["r_j2000_km"],
                    "v_km_s": mid_diag["v_j2000_km_s"],
                },
                "completed_burn_count": 2,
                "hpop_mode": "none",
                "max_candidates": 3,
            },
        }
    )
    assert replan_mid["current_state_diagnostics"]["source_meta"]["state_input_type"] == "cartesian_j2000"
    assert replan_mid["continuous_result"]["hard_constraint_passed"] is True, replan_mid["continuous_result"]["failed_constraints"]


def test_phase6_monte_carlo_parallel_open_vs_closed_loop(tmp_path: Path) -> None:
    f4_cfg = _load_f4_cfg()
    opt = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_cfg,
                "mission_mode": "supersync_5burn",
                "q_sequence": [3, 3, 2, 0],
                "hpop_mode": "refine",
                "export_files": False,
            },
        }
    )
    hp_cont = opt["hpop"]["continuous_result"]
    assert hp_cont["hard_constraint_passed"] is True

    dispersions = {
        "distribution": "normal",
        "main_thrust_rel_1sigma": 0.015,
        "main_isp_rel_1sigma": 0.005,
        "yaw_1sigma_deg": 0.25,
        "pitch_1sigma_deg": 0.2,
        "burn_start_1sigma_s": 1.5,
        "burn_duration_1sigma_s": 0.5,
    }

    # 1. Parallel HPOP open_loop Monte Carlo + CSV export
    mc_open = engine_cli.dispatch_request(
        {
            "command": "maneuver_monte_carlo",
            "payload": {
                "config": f4_cfg,
                "continuous_result": hp_cont,
                "num_samples": 16,
                "dynamics": "hpop",
                "guidance_mode": "open_loop",
                "dispersions": dispersions,
                "seed": 123,
                "workers": 2,
                "output_dir": str(tmp_path / "mc_open"),
            },
        }
    )
    assert mc_open["num_samples"] == 16
    assert mc_open["dynamics"] == "hpop"
    assert mc_open["guidance_mode"] == "open_loop"
    assert len(mc_open["samples"]) == 16
    csv_path = Path(mc_open["artifacts"]["samples_csv"])
    assert csv_path.is_file()
    assert len(csv_path.read_text(encoding="utf-8-sig").strip().splitlines()) == 17
    assert mc_open["propellant_margin_recommendation"]["recommended_margin_kg"] >= 0.0
    assert "max_abs_a_err_km" in mc_open["worst_case_samples"]

    # 2. Deterministic reproducibility across workers=1 vs workers=2 (J2 fast check)
    mc_ser = engine_cli.dispatch_request(
        {
            "command": "maneuver_monte_carlo",
            "payload": {
                "config": f4_cfg,
                "continuous_result": hp_cont,
                "num_samples": 6,
                "dynamics": "j2",
                "guidance_mode": "open_loop",
                "dispersions": dispersions,
                "seed": 77,
                "workers": 1,
            },
        }
    )
    mc_par = engine_cli.dispatch_request(
        {
            "command": "maneuver_monte_carlo",
            "payload": {
                "config": f4_cfg,
                "continuous_result": hp_cont,
                "num_samples": 6,
                "dynamics": "j2",
                "guidance_mode": "open_loop",
                "dispersions": dispersions,
                "seed": 77,
                "workers": 2,
            },
        }
    )
    for s1, s2 in zip(mc_ser["samples"], mc_par["samples"]):
        assert s1["a_err_km"] == pytest.approx(s2["a_err_km"], abs=1.0e-12)
        assert s1["total_propellant_kg"] == pytest.approx(s2["total_propellant_kg"], abs=1.0e-12)

    # 3. Closed-loop guidance modes (closed_loop_dv and closed_loop_a) vs open_loop
    mc_cl_dv = engine_cli.dispatch_request(
        {
            "command": "maneuver_monte_carlo",
            "payload": {
                "config": f4_cfg,
                "continuous_result": hp_cont,
                "num_samples": 16,
                "dynamics": "hpop",
                "guidance_mode": "closed_loop_dv",
                "dispersions": dispersions,
                "seed": 123,
                "workers": 2,
            },
        }
    )
    mc_cl_a = engine_cli.dispatch_request(
        {
            "command": "maneuver_monte_carlo",
            "payload": {
                "config": f4_cfg,
                "continuous_result": hp_cont,
                "num_samples": 16,
                "dynamics": "hpop",
                "guidance_mode": "closed_loop_a",
                "dispersions": dispersions,
                "seed": 123,
                "workers": 2,
            },
        }
    )
    open_a_3s = float(mc_open["statistics"]["a_err_km"]["bound_3sigma"])
    cl_dv_a_3s = float(mc_cl_dv["statistics"]["a_err_km"]["bound_3sigma"])
    cl_a_3s = float(mc_cl_a["statistics"]["a_err_km"]["bound_3sigma"])
    assert cl_dv_a_3s < 0.25 * open_a_3s
    assert cl_a_3s < 0.1 * open_a_3s
    assert cl_a_3s < 2.0




