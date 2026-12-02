from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

ENGINE_DIR = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = ENGINE_DIR.parent
PRESETS_F4 = PLUGIN_ROOT / "presets" / "F4"

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import engine_cli  # noqa: E402


def _run_cli_subprocess(tmp_path: Path, command: str, payload: dict) -> tuple[list[dict], dict]:
    req_file = tmp_path / f"req_{command}.json"
    req_file.write_text(json.dumps({"command": command, "payload": payload}, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ENGINE_DIR / "engine_cli.py"), "--request-file", str(req_file)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    progress = [ev for ev in events if ev.get("type") == "progress"]
    results = [ev for ev in events if ev.get("type") == "result"]
    assert len(results) == 1
    assert results[0]["ok"] is True, results[0]
    return progress, results[0]["data"]


def test_health_and_defaults(tmp_path: Path) -> None:
    _, health = _run_cli_subprocess(tmp_path, "health", {})
    assert health["numpy_version"]
    assert health["scipy_version"]
    assert health["presets_available"] is True
    assert len(health["spice_kernels_found"]) == 5

    _, defaults = _run_cli_subprocess(tmp_path, "defaults", {})
    assert "design_maneuver_strategy" in defaults
    assert "launch_window" not in defaults
    assert defaults["f4_preset"] is not None
    assert "launch_window" not in defaults["f4_preset"]
    assert defaults["f4_preset"]["design_maneuver_strategy"]["target"]["lon_degE"] == 120.0


def test_f4_maneuver_plan_optimize_and_ephemeris_e2e(tmp_path: Path) -> None:
    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    # Pin known optimal F4 phase sequence [3,3,2],0 (matching SMART_WIN7 fast regression test)
    f4_cfg["apsis"]["pattern_mode"] = "user"
    f4_cfg["hard_constraint_planner"]["q_AA_user"] = [3, 3, 2]
    f4_cfg["hard_constraint_planner"]["q_AP_user"] = 0

    # 1. q sequences
    q_res = engine_cli.dispatch_request({"command": "maneuver_q_sequences", "payload": {"config": f4_cfg}})
    assert len(q_res["sequences"]) >= 1

    # 2. pulse planning
    plan_res = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": f4_cfg}})
    assert len(plan_res["burns"]) == 5

    # 3. continuous thrust optimization + ephemeris + xlsx
    opt_dir = tmp_path / "opt_out"
    opt_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "plan_result": plan_res,
                "output_dir": str(opt_dir),
                "satellite_name": "F4_Sat",
                "export_xlsx": True,
            },
        }
    )
    params = opt_res["continuous_result"]["parameters"]
    assert len(params) == 5
    mv5 = params[-1]
    assert abs(mv5["post_a_km"] - 42164.2) < 1.0
    assert mv5["post_e"] < 2.0e-4
    assert abs(mv5["post_i_deg"] - 6.0) < 0.05
    assert abs(mv5["cutoff_longitude_deg_e"] - 120.0) < 0.05

    artifacts = opt_res["artifacts"]
    orbit_csv = Path(artifacts["orbit_history_csv"])
    ephem_path = Path(artifacts["ephemeris_path"])
    xlsx_path = Path(artifacts["xlsx_path"])
    assert orbit_csv.is_file()
    assert ephem_path.is_file()
    assert xlsx_path.is_file()
    assert artifacts["sample_count"] > 5000

    # Verify cached Excel fast export command works without re-running optimizer
    t_xlsx0 = time.perf_counter()
    fast_xlsx = engine_cli.dispatch_request(
        {
            "command": "maneuver_export_xlsx",
            "payload": {
                "config": f4_cfg,
                "continuous_result": opt_res["continuous_result"],
                "output_dir": str(opt_dir / "fast_xlsx"),
                "satellite_name": "F4_Sat_Fast",
            },
        }
    )
    assert time.perf_counter() - t_xlsx0 < 0.5
    assert Path(fast_xlsx["xlsx_path"]).is_file()

    ephem_text = ephem_path.read_text(encoding="utf-8")
    assert "stk.v.11.0" in ephem_text
    assert "CoordinateSystem        Fixed" in ephem_text
    assert "BEGIN Ephemeris" in ephem_text
    ephem_times = []
    in_ephem = False
    for line in ephem_text.splitlines():
        s = line.strip()
        if s == "EphemerisTimePosVel":
            in_ephem = True
            continue
        if s == "END Ephemeris":
            break
        if in_ephem and s:
            ephem_times.append(float(s.split()[0]))
    assert len(ephem_times) == artifacts["sample_count"]
    assert all(ephem_times[i] < ephem_times[i + 1] for i in range(len(ephem_times) - 1))

    # Astrogator burn descriptors must supply unit VNC thrust vectors and unified Isp formula
    astro_burns = opt_res["astrogator_burns"]
    assert len(astro_burns) == 5
    assert astro_burns[0]["effective_main_isp_s"] == pytest.approx(314.1 / 1.0173, rel=1.0e-6)
    for burn in astro_burns:
        vec = burn["vnc_thrust_vector"]
        norm = math.sqrt(sum(c * c for c in vec))
        assert abs(norm - 1.0) < 1e-9
        assert burn["main_burn_duration_s"] > 0.0

    # 4. Verify launch_window command is decoupled from maneuver CLI
    with pytest.raises(ValueError, match="Unsupported engine command"):
        engine_cli.dispatch_request({"command": "launch_window", "payload": {}})

    # 5. Re-export ephemeris shifted to a custom scenario epoch
    target_epoch = "2026-05-15T07:50:00Z"
    shifted = engine_cli.dispatch_request(
        {
            "command": "export_ephemeris",
            "payload": {
                "orbit_history_csv": str(orbit_csv),
                "scenario_epoch_utc": target_epoch,
                "output_path": str(tmp_path / "window1_preview.e"),
            },
        }
    )
    assert Path(shifted["ephemeris_path"]).is_file()
    assert engine_cli.parse_utc(shifted["scenario_epoch_utc"]) == engine_cli.parse_utc(target_epoch)


def test_f4_full_auto_pulse_plan_speed_and_accuracy() -> None:
    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    plan_res = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": f4_cfg}})
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 15.0, f"Expected F4 full auto pulse plan < 15s, took {elapsed_s:.2f}s"
    assert len(plan_res["burns"]) == 5
    summary = plan_res["summary"]
    diag = summary["phase_diagnostics"]
    assert diag["hard_constraint_feasible"] is True
    assert summary["duration_ok"] is True
    assert summary["longitude_ok"] is True
    assert float(summary["optimized_propellant_kg"]) <= 2597.0

    term = summary["terminal_errors"]
    tol = f4_cfg["terminal_tolerance"]
    assert abs(float(term["a_km"])) <= float(tol["a_km"])
    assert abs(float(term["e"])) <= float(tol["e"])
    assert abs(float(term["i_deg"])) <= float(tol["i_deg"])
    assert abs(float(term["lon_deg"])) <= float(tol["lon_deg"])


def test_f4_auto_continuous_thrust_and_target_corners(tmp_path: Path) -> None:
    f4_base = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))

    for idx, (target_lon, target_i) in enumerate([(120.0, 6.0), (100.0, 6.0), (140.0, 6.0), (120.0, 7.0)]):
        cfg = json.loads(json.dumps(f4_base))
        cfg["target"]["lon_degE"] = target_lon
        cfg["target"]["i_deg"] = target_i
        plan_res = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": cfg}})
        assert plan_res["summary"]["phase_diagnostics"]["hard_constraint_feasible"] is True

        t0 = time.perf_counter()
        opt_res = engine_cli.dispatch_request(
            {
                "command": "maneuver_optimize",
                "payload": {
                    "plan_result": plan_res,
                    "output_dir": str(tmp_path / f"corner_{idx}"),
                    "satellite_name": f"F4_C{idx}",
                    "export_xlsx": False,
                },
            }
        )
        opt_elapsed = time.perf_counter() - t0
        cont = opt_res["continuous_result"]
        assert cont["hard_constraint_passed"] is True, f"({target_lon},{target_i}) failed: {cont['failed_constraints']}"
        mv4 = cont["parameters"][3]
        mv5 = cont["parameters"][4]
        lon_err = ((mv5["cutoff_longitude_deg_e"] - target_lon + 180.0) % 360.0) - 180.0
        assert abs(mv4["post_i_deg"] - target_i) <= 0.01
        assert abs(lon_err) <= 0.01
        assert mv5["post_e"] <= 2.0e-4
        if (target_lon, target_i) == (120.0, 6.0):
            assert opt_elapsed < 8.0, f"Default F4 maneuver_optimize took {opt_elapsed:.2f}s"
            assert opt_res["artifacts"]["sample_count"] > 5000
            # Verify MV4 VNC thrust vector uses true MV4 midpoint state (< 0.05 deg from exact midpoint)
            bs4 = cont["burn_states"]["4"]
            expected_vnc4 = np.asarray(
                engine_cli._compute_vnc_thrust_vector(
                    np.asarray(bs4["r_mid"], dtype=float),
                    np.asarray(bs4["v_mid"], dtype=float),
                    float(mv4["yaw_angle_deg"]),
                ),
                dtype=float,
            )
            actual_vnc4 = np.asarray(opt_res["astrogator_burns"][3]["vnc_thrust_vector"], dtype=float)
            dot = max(-1.0, min(1.0, float(np.dot(expected_vnc4, actual_vnc4))))
            assert math.degrees(math.acos(dot)) < 0.05


def test_serve_mode_persistent_ndjson() -> None:
    proc = subprocess.Popen(
        [sys.executable, str(ENGINE_DIR / "engine_cli.py"), "--serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdin is not None and proc.stdout is not None
    requests = [
        {"id": "1", "command": "health", "payload": {}},
        {"id": "2", "command": "defaults", "payload": {}},
        {"id": "3", "command": "shutdown", "payload": {}},
    ]
    for req in requests:
        proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    proc.stdin.close()

    stdout_text = proc.stdout.read()
    stderr_text = proc.stderr.read() if proc.stderr is not None else ""
    rc = proc.wait(timeout=30)
    assert rc == 0, f"--serve exited {rc}: {stderr_text}"

    results = [
        json.loads(line)
        for line in stdout_text.splitlines()
        if line.strip() and json.loads(line).get("type") == "result"
    ]
    assert [r["id"] for r in results] == ["1", "2", "3"]
    assert all(r["ok"] is True for r in results)
    assert results[1]["data"]["f4_preset"]["design_maneuver_strategy"]["target"]["lon_degE"] == 120.0
    assert results[2]["data"]["shutdown"] is True


def test_per_burn_independent_longitude_windows(tmp_path: Path) -> None:
    src_dir = ENGINE_DIR / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from smart.services.design_maneuver_strategy import (
        normalize_design_maneuver_strategy_payload,
        plan_design_maneuver_strategy,
    )

    # 1. Normalization & wraparound preservation & explicit clear
    norm = normalize_design_maneuver_strategy_payload(
        {
            "longitude": {
                "per_burn_windows_degE": {
                    "MV2": [350.0, 20.0],
                    1: {"min_degE": 60.0, "max_degE": 150.0},
                }
            }
        }
    )
    assert norm["longitude"]["per_burn_windows_degE"] == {
        "1": [60.0, 150.0],
        "2": [350.0, 20.0],
    }
    cleared = normalize_design_maneuver_strategy_payload({"longitude": {"per_burn_windows_degE": {}}})
    assert cleared["longitude"]["per_burn_windows_degE"] == {}

    # 2. V5.1 pulse planning with valid vs violated per-burn override on MV2
    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    f4_cfg["apsis"]["pattern_mode"] = "user"
    f4_cfg["hard_constraint_planner"]["q_AA_user"] = [3, 3, 2]
    f4_cfg["hard_constraint_planner"]["q_AP_user"] = 0

    base_plan = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": f4_cfg}})
    assert base_plan["summary"]["phase_diagnostics"]["hard_constraint_feasible"] is True
    mv2_lon = float(base_plan["burns"][1]["longitude_deg_e"])

    valid_cfg = json.loads(json.dumps(f4_cfg))
    valid_cfg["longitude"]["per_burn_windows_degE"] = {
        "2": [round(mv2_lon - 8.0, 2), round(mv2_lon + 8.0, 2)],
    }
    valid_plan = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": valid_cfg}})
    assert valid_plan["summary"]["phase_diagnostics"]["hard_constraint_feasible"] is True
    assert valid_plan["summary"]["longitude_ok"] is True
    assert all(b["longitude_ok"] for b in valid_plan["burns"])
    lon_check = next(c for c in valid_plan["checks"] if c["item"] == "点火经度")
    assert "MV2[" in lon_check["requirement"]

    bad_low = (mv2_lon + 30.0) % 360.0
    bad_high = (mv2_lon + 35.0) % 360.0
    invalid_cfg = json.loads(json.dumps(f4_cfg))
    invalid_cfg["longitude"]["per_burn_windows_degE"] = {"2": [bad_low, bad_high]}
    invalid_plan = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": invalid_cfg}})
    assert invalid_plan["burns"][1]["longitude_ok"] is False
    assert invalid_plan["summary"]["longitude_ok"] is False
    assert invalid_plan["summary"]["phase_diagnostics"]["hard_constraint_feasible"] is False

    # 3. Continuous thrust optimization enforces explicit per-burn longitude overrides
    opt_valid = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "plan_result": valid_plan,
                "output_dir": str(tmp_path / "per_burn_valid"),
                "satellite_name": "PB_Valid",
                "export_xlsx": False,
            },
        }
    )
    assert opt_valid["continuous_result"]["hard_constraint_passed"] is True
    assert opt_valid["continuous_result"]["parameters"][1]["longitude_ok"] is True

    opt_invalid_cfg = json.loads(json.dumps(f4_cfg))
    mv1_lon = float(base_plan["burns"][0]["longitude_deg_e"])
    opt_invalid_cfg["longitude"]["per_burn_windows_degE"] = {
        "1": [(mv1_lon + 30.0) % 360.0, (mv1_lon + 35.0) % 360.0],
    }
    opt_invalid_plan = json.loads(json.dumps(base_plan))
    opt_invalid_plan["config"] = opt_invalid_cfg
    opt_invalid = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "plan_result": opt_invalid_plan,
                "config": opt_invalid_cfg,
                "output_dir": str(tmp_path / "per_burn_invalid"),
                "satellite_name": "PB_Invalid",
                "export_xlsx": False,
            },
        }
    )
    assert opt_invalid["continuous_result"]["hard_constraint_passed"] is False
    assert "MV1经度窗口" in opt_invalid["continuous_result"]["failed_constraints"]

    # 4. Non-V5.1 phase_planner path respects per-burn windows without optimization overhead
    phase_cfg = json.loads(json.dumps(f4_cfg))
    phase_cfg["hard_constraint_planner"]["enabled"] = False
    phase_cfg["optimizer"]["enabled"] = False
    phase_cfg["apsis"]["pattern_mode"] = "user"
    phase_cfg["apsis"]["q_sequence_user"] = [3, 3, 2, 1]
    phase_cfg["longitude"]["per_burn_windows_degE"] = {"2": [bad_low, bad_high]}
    phase_res = plan_design_maneuver_strategy(phase_cfg)
    assert len(phase_res.burns) == 5
    assert phase_res.burns[1].longitude_ok is False
    assert phase_res.summary["longitude_ok"] is False


def test_optional_terminal_raan_range_constraint(tmp_path: Path) -> None:
    src_dir = ENGINE_DIR / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from smart.services.design_maneuver_strategy import (
        normalize_design_maneuver_strategy_payload,
        plan_design_maneuver_strategy,
    )
    from smart.services.maneuver_strategy.propagator import _in_window

    # 1. Normalization defaults & full-circle / wraparound window semantics
    defaults = normalize_design_maneuver_strategy_payload({})
    assert defaults["target"]["raan_constraint_enabled"] is False
    assert defaults["target"]["raan_window_deg"] == [0.0, 360.0]
    assert _in_window(123.45, [0.0, 360.0]) is True
    assert _in_window(0.0, [0.0, 360.0]) is True
    assert _in_window(355.0, [350.0, 20.0]) is True
    assert _in_window(15.0, [350.0, 20.0]) is True
    assert _in_window(180.0, [350.0, 20.0]) is False

    # 2. Baseline F4 plan (constraint disabled): post_raan_deg recorded, no RAAN check row
    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    f4_cfg["apsis"]["pattern_mode"] = "user"
    f4_cfg["hard_constraint_planner"]["q_AA_user"] = [3, 3, 2]
    f4_cfg["hard_constraint_planner"]["q_AP_user"] = 0

    base_plan = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": f4_cfg}})
    assert base_plan["summary"]["phase_diagnostics"]["hard_constraint_feasible"] is True
    base_raan = float(base_plan["burns"][-1]["post_raan_deg"])
    assert 0.0 <= base_raan < 360.0
    assert base_plan["summary"]["terminal_raan_deg"] == pytest.approx(base_raan, abs=1.0e-9)
    assert base_plan["summary"]["raan_ok"] is True
    assert not any(c["item"] == "终端升交点赤经" for c in base_plan["checks"])

    # 3. Valid enabled RAAN window around base_raan (wraparound-safe bounds)
    valid_cfg = json.loads(json.dumps(f4_cfg))
    valid_cfg["target"]["raan_constraint_enabled"] = True
    valid_cfg["target"]["raan_window_deg"] = [(base_raan - 5.0) % 360.0, (base_raan + 5.0) % 360.0]
    valid_plan = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": valid_cfg}})
    assert valid_plan["summary"]["phase_diagnostics"]["hard_constraint_feasible"] is True
    assert valid_plan["summary"]["raan_ok"] is True
    raan_check_ok = next(c for c in valid_plan["checks"] if c["item"] == "终端升交点赤经")
    assert raan_check_ok["passed"] is True

    opt_valid = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "plan_result": valid_plan,
                "output_dir": str(tmp_path / "raan_valid"),
                "satellite_name": "RAAN_Valid",
                "export_xlsx": False,
            },
        }
    )
    assert opt_valid["continuous_result"]["hard_constraint_passed"] is True
    mv5_raan = float(opt_valid["continuous_result"]["parameters"][-1]["post_raan_deg"])
    assert _in_window(mv5_raan, valid_cfg["target"]["raan_window_deg"]) is True

    # 4. Excluded enabled RAAN window flags pulse plan & continuous optimization failure
    bad_cfg = json.loads(json.dumps(f4_cfg))
    bad_cfg["target"]["raan_constraint_enabled"] = True
    bad_cfg["target"]["raan_window_deg"] = [(base_raan + 90.0) % 360.0, (base_raan + 120.0) % 360.0]
    bad_plan = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": bad_cfg}})
    assert bad_plan["summary"]["phase_diagnostics"]["hard_constraint_feasible"] is False
    assert bad_plan["summary"]["raan_ok"] is False
    raan_check_bad = next(c for c in bad_plan["checks"] if c["item"] == "终端升交点赤经")
    assert raan_check_bad["passed"] is False

    bad_opt_plan = json.loads(json.dumps(base_plan))
    bad_opt_plan["config"] = bad_cfg
    opt_bad = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "plan_result": bad_opt_plan,
                "config": bad_cfg,
                "output_dir": str(tmp_path / "raan_invalid"),
                "satellite_name": "RAAN_Invalid",
                "export_xlsx": False,
            },
        }
    )
    assert opt_bad["continuous_result"]["hard_constraint_passed"] is False
    assert "末次点火后升交点赤经" in opt_bad["continuous_result"]["failed_constraints"]

    # 5. Non-V5.1 phase_planner path records post_raan_deg and evaluates raan_ok
    phase_cfg = json.loads(json.dumps(f4_cfg))
    phase_cfg["hard_constraint_planner"]["enabled"] = False
    phase_cfg["optimizer"]["enabled"] = False
    phase_cfg["apsis"]["pattern_mode"] = "user"
    phase_cfg["apsis"]["q_sequence_user"] = [3, 3, 2, 1]
    phase_cfg["target"]["raan_constraint_enabled"] = True
    phase_cfg["target"]["raan_window_deg"] = [(base_raan + 90.0) % 360.0, (base_raan + 120.0) % 360.0]
    phase_res = plan_design_maneuver_strategy(phase_cfg)
    assert 0.0 <= phase_res.burns[-1].post_raan_deg < 360.0
    assert phase_res.summary["raan_ok"] is False
    assert any(c["item"] == "终端升交点赤经" and not c["passed"] for c in phase_res.checks)


def test_single_burn_off_apsis_raan_delta_constraint(tmp_path: Path) -> None:
    src_dir = ENGINE_DIR / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from smart.services.maneuver_strategy.propagator import _initial_raan_deg, _wrap180

    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    f4_cfg["apsis"]["pattern_mode"] = "user"
    f4_cfg["hard_constraint_planner"]["q_AA_user"] = [3, 3, 2]
    f4_cfg["hard_constraint_planner"]["q_AP_user"] = 0

    # 1. Pulse planner: ΔRAAN in [-57.8, -57.2] fails on-apsis, succeeds with single-burn off-apsis
    pulse_cfg = json.loads(json.dumps(f4_cfg))
    pulse_cfg["target"]["raan_delta_constraint_enabled"] = True
    pulse_cfg["target"]["raan_delta_window_deg"] = [-57.8, -57.2]

    pulse_on = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": pulse_cfg}})
    assert pulse_on["summary"]["raan_delta_ok"] is False
    assert pulse_on["summary"]["phase_diagnostics"]["hard_constraint_feasible"] is False

    pulse_off_cfg = json.loads(json.dumps(pulse_cfg))
    pulse_off_cfg["apsis"]["allow_off_apsis_burn"] = True
    pulse_off_cfg["apsis"]["off_apsis_burn_indices"] = [1]
    pulse_off_cfg["apsis"]["off_apsis_max_offset_min"] = 45.0
    pulse_off = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": pulse_off_cfg}})
    assert pulse_off["summary"]["phase_diagnostics"]["hard_constraint_feasible"] is True
    assert pulse_off["summary"]["raan_delta_ok"] is True
    assert -57.8 <= float(pulse_off["summary"]["terminal_raan_delta_deg"]) <= -57.2
    off_burns_p = [b for b in pulse_off["burns"] if abs(float(b["apsis_offset_min"])) > 1.0e-3]
    assert len(off_burns_p) == 1 and off_burns_p[0]["index"] == 1

    # 2. Continuous thrust: ΔRAAN = -60.0 +- 0.5 fails on-apsis, succeeds with single-burn off-apsis
    base_plan = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": f4_cfg}})
    cont_cfg = json.loads(json.dumps(f4_cfg))
    cont_cfg["target"]["raan_delta_constraint_enabled"] = True
    cont_cfg["target"]["raan_delta_window_deg"] = [-60.5, -59.5]

    cont_fail_plan = json.loads(json.dumps(base_plan))
    cont_fail_plan["config"] = cont_cfg
    opt_fail = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "plan_result": cont_fail_plan,
                "config": cont_cfg,
                "output_dir": str(tmp_path / "raan_delta_fail"),
                "satellite_name": "RD_Fail",
                "export_xlsx": False,
            },
        }
    )
    assert opt_fail["continuous_result"]["hard_constraint_passed"] is False
    assert "末次点火后RAAN变化量" in opt_fail["continuous_result"]["failed_constraints"]

    cont_ok_cfg = json.loads(json.dumps(cont_cfg))
    cont_ok_cfg["apsis"]["allow_off_apsis_burn"] = True
    cont_ok_cfg["apsis"]["off_apsis_burn_indices"] = [3]
    cont_ok_cfg["apsis"]["off_apsis_max_offset_min"] = 45.0
    cont_ok_plan = json.loads(json.dumps(base_plan))
    cont_ok_plan["config"] = cont_ok_cfg
    opt_ok = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "plan_result": cont_ok_plan,
                "config": cont_ok_cfg,
                "output_dir": str(tmp_path / "raan_delta_ok"),
                "satellite_name": "RD_OK",
                "export_xlsx": False,
            },
        }
    )
    cont_res = opt_ok["continuous_result"]
    assert cont_res["hard_constraint_passed"] is True, cont_res["failed_constraints"]
    raan0 = _initial_raan_deg(cont_ok_cfg)
    mv5 = cont_res["parameters"][-1]
    draan = _wrap180(float(mv5["post_raan_deg"]) - raan0)
    assert -60.5 <= draan <= -59.5
    assert abs(float(mv5["post_a_km"]) - 42164.2) <= 1.0
    assert float(mv5["post_e"]) <= 2.0e-4
    assert abs(float(mv5["post_i_deg"]) - 6.0) <= 0.01
    assert abs(_wrap180(float(mv5["cutoff_longitude_deg_e"]) - 120.0)) <= 0.01
    assert abs(float(cont_res["parameters"][2]["apsis_offset_min"])) > 1.0


def test_pulse_all_feasible_q_sequences_and_raan_delta_no_false_rejection() -> None:
    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))

    # 1. Default F4 auto pulse plan enumerates all feasible q sequences (including [3,3,2,0] and [3,3,3,0])
    plan_res = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": f4_cfg}})
    diag = plan_res["summary"]["phase_diagnostics"]
    plan_q_list = diag["feasible_q_sequences"]
    plan_q_seqs = [entry["q_sequence"] for entry in plan_q_list]
    assert [3, 3, 2, 0] in plan_q_seqs
    assert [3, 3, 3, 0] in plan_q_seqs
    for entry in plan_q_list:
        assert "propellant_kg" in entry
        assert "terminal_raan_deg" in entry
        assert "terminal_raan_delta_deg" in entry
        assert "continuous_eligible" in entry
        assert len(entry["burns"]) == 5

    # 2. Standalone maneuver_q_sequences matches and returns enriched metadata
    q_res = engine_cli.dispatch_request({"command": "maneuver_q_sequences", "payload": {"config": f4_cfg}})
    q_seqs = [entry["q_sequence"] for entry in q_res["sequences"]]
    assert [3, 3, 2, 0] in q_seqs
    assert [3, 3, 3, 0] in q_seqs
    assert all("propellant_kg" in item and "continuous_eligible" in item for item in q_res["sequences"])

    # 3. RAAN-delta constraint + allow_off_apsis_burn must NOT be falsely rejected in two-body scan
    raan_cfg = json.loads(json.dumps(f4_cfg))
    raan_cfg["target"]["raan_delta_constraint_enabled"] = True
    raan_cfg["target"]["raan_delta_window_deg"] = [-60.5, -59.5]
    raan_cfg["apsis"]["allow_off_apsis_burn"] = True
    raan_cfg["apsis"]["off_apsis_burn_indices"] = [1, 2, 3]
    raan_cfg["apsis"]["off_apsis_max_offset_min"] = 45.0

    raan_q_res = engine_cli.dispatch_request({"command": "maneuver_q_sequences", "payload": {"config": raan_cfg}})
    raan_q_seqs = [entry["q_sequence"] for entry in raan_q_res["sequences"]]
    assert len(raan_q_seqs) >= 1, "Expected continuous-eligible q sequences under ΔRAAN + off-apsis"
    assert [3, 3, 2, 0] in raan_q_seqs


def test_continuous_thrust_global_optimal_across_all_q(tmp_path: Path) -> None:
    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    # Ensure auto mode with no user q pinned
    f4_cfg["apsis"]["pattern_mode"] = "auto"

    opt_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_cfg,
                "output_dir": str(tmp_path / "global_opt"),
                "satellite_name": "F4_Global",
                "export_xlsx": False,
            },
        }
    )
    assert opt_res["optimization_scope"] == "global_all_q"
    cont = opt_res["continuous_result"]
    assert cont["optimization_scope"] == "global_all_q"
    assert cont["hard_constraint_passed"] is True, cont["failed_constraints"]

    evals = opt_res["q_sequence_evaluations"]
    assert len(evals) >= 2
    selected_rows = [row for row in evals if row["selected"]]
    assert len(selected_rows) == 1
    winner = selected_rows[0]
    assert winner["q_sequence"] == opt_res["selected_q_sequence"]
    assert winner["q_sequence"] == cont["selected_q_sequence"]
    assert winner["hard_constraint_passed"] is True

    # Winner must have <= propellant of every other feasible candidate
    for row in evals:
        if row["hard_constraint_passed"] and not row["selected"]:
            assert winner["total_propellant_kg"] <= row["total_propellant_kg"] + 1.0e-3

    # F4 Top-1 vs Top-2 gap at 60s (~1.7 kg) is below default 2.0 kg margin, so both must be 10s fine-verified
    assert evals[0]["fine_verified"] is True
    assert evals[1]["fine_verified"] is True
    assert opt_res["artifacts"]["sample_count"] > 5000

    # Setting close_candidate_propellant_margin_kg=0.0 disables Top-2 10s re-verification
    no_recheck_cfg = json.loads(json.dumps(f4_cfg))
    no_recheck_cfg["continuous_thrust_optimizer"]["close_candidate_propellant_margin_kg"] = 0.0
    opt_no_recheck = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "plan_result": opt_res["plan_result"],
                "config": no_recheck_cfg,
                "output_dir": str(tmp_path / "global_no_recheck"),
                "satellite_name": "F4_GlobalNoRecheck",
                "export_xlsx": False,
            },
        }
    )
    evals_nr = opt_no_recheck["q_sequence_evaluations"]
    assert len(evals_nr) >= 2
    assert evals_nr[0]["fine_verified"] is True
    assert evals_nr[1]["fine_verified"] is False


def test_continuous_thrust_user_specified_q_sequence_optimal(tmp_path: Path) -> None:
    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    f4_cfg["apsis"]["pattern_mode"] = "auto"

    prop_by_q: dict[tuple[int, ...], float] = {}
    for target_q in ([3, 3, 2, 0], [3, 3, 3, 0]):
        opt_res = engine_cli.dispatch_request(
            {
                "command": "maneuver_optimize",
                "payload": {
                    "config": f4_cfg,
                    "q_sequence": target_q,
                    "output_dir": str(tmp_path / f"user_{'_'.join(map(str, target_q))}"),
                    "satellite_name": "F4_UserQ",
                    "export_xlsx": False,
                },
            }
        )
        assert opt_res["optimization_scope"] == "user_q"
        assert opt_res["selected_q_sequence"] == target_q
        cont = opt_res["continuous_result"]
        assert cont["optimization_scope"] == "user_q"
        assert cont["selected_q_sequence"] == target_q
        assert cont["hard_constraint_passed"] is True, f"{target_q} failed: {cont['failed_constraints']}"
        assert len(opt_res["q_sequence_evaluations"]) == 1
        assert opt_res["q_sequence_evaluations"][0]["q_sequence"] == target_q
        assert opt_res["q_sequence_evaluations"][0]["selected"] is True

        mv4 = cont["parameters"][3]
        mv5 = cont["parameters"][4]
        assert abs(float(mv5["post_a_km"]) - 42164.2) <= 1.0
        assert float(mv5["post_e"]) <= 2.0e-4
        assert abs(float(mv4["post_i_deg"]) - 6.0) <= 0.01
        lon_err = ((float(mv5["cutoff_longitude_deg_e"]) - 120.0 + 180.0) % 360.0) - 180.0
        assert abs(lon_err) <= 0.01
        prop_by_q[tuple(target_q)] = float(cont["total_propellant_kg"])

    assert prop_by_q[(3, 3, 2, 0)] > 0.0
    assert prop_by_q[(3, 3, 3, 0)] > 0.0


def test_mission_mode_routing_and_q_length_validation() -> None:
    from smart.services.maneuver_strategy.config import (
        MISSION_MODE_STANDARD_4BURN,
        MISSION_MODE_SUPERSYNC_5BURN,
        apply_user_q_sequence_override,
        resolve_mission_mode,
    )

    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    gto4a_cfg = json.loads((PRESETS_F4.parent / "GTO4A" / "design_maneuver_strategy.json").read_text(encoding="utf-8"))

    f4_auto = json.loads(json.dumps(f4_cfg))
    f4_auto["planner"]["mission_mode"] = "auto"
    assert resolve_mission_mode(f4_auto) == MISSION_MODE_SUPERSYNC_5BURN

    gto_auto = json.loads(json.dumps(gto4a_cfg))
    gto_auto["planner"]["mission_mode"] = "auto"
    assert resolve_mission_mode(gto_auto) == MISSION_MODE_STANDARD_4BURN

    # Explicit override beats auto classification
    assert resolve_mission_mode(f4_auto, mission_mode="standard_4burn") == MISSION_MODE_STANDARD_4BURN
    assert resolve_mission_mode(gto_auto, mission_mode="supersync_5burn") == MISSION_MODE_SUPERSYNC_5BURN

    # q_sequence length validation per mission mode
    with pytest.raises(ValueError):
        apply_user_q_sequence_override(gto4a_cfg, [3, 3, 2, 0], mission_mode="standard_4burn")
    with pytest.raises(ValueError):
        apply_user_q_sequence_override(f4_cfg, [3, 3, 2], mission_mode="supersync_5burn")


def test_standard_4burn_pulse_all_q_sequences() -> None:
    gto4a_cfg = json.loads((PRESETS_F4.parent / "GTO4A" / "design_maneuver_strategy.json").read_text(encoding="utf-8"))

    plan_res = engine_cli.dispatch_request({"command": "maneuver_plan", "payload": {"config": gto4a_cfg}})
    assert plan_res["mission_mode"] == "standard_4burn"
    assert plan_res["summary"]["apsis_pattern"] == "A,A,A,A"
    assert len(plan_res["burns"]) == 4
    q_list = plan_res["summary"]["phase_diagnostics"]["feasible_q_sequences"]
    assert len(q_list) >= 1
    assert all(len(entry["q_sequence"]) == 3 for entry in q_list)
    assert all(len(entry["burns"]) == 4 for entry in q_list)

    q_res = engine_cli.dispatch_request({"command": "maneuver_q_sequences", "payload": {"config": gto4a_cfg}})
    assert q_res["mission_mode"] == "standard_4burn"
    assert len(q_res["sequences"]) >= 1
    assert all(len(entry["q_sequence"]) == 3 for entry in q_res["sequences"])


def test_standard_4burn_continuous_global_optimal(tmp_path: Path) -> None:
    gto4a_cfg = json.loads((PRESETS_F4.parent / "GTO4A" / "design_maneuver_strategy.json").read_text(encoding="utf-8"))

    opt_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": gto4a_cfg,
                "output_dir": str(tmp_path / "gto4a_global"),
                "satellite_name": "GTO4A_Global",
                "export_xlsx": False,
            },
        }
    )
    assert opt_res["mission_mode"] == "standard_4burn"
    assert opt_res["optimization_scope"] == "global_all_q"
    cont = opt_res["continuous_result"]
    assert cont["mission_mode"] == "standard_4burn"
    assert len(cont["parameters"]) == 4
    assert len(opt_res["selected_q_sequence"]) == 3
    assert cont["hard_constraint_passed"] is True, cont["failed_constraints"]

    evals = opt_res["q_sequence_evaluations"]
    selected_rows = [row for row in evals if row["selected"]]
    assert len(selected_rows) == 1
    winner = selected_rows[0]
    for row in evals:
        if row["hard_constraint_passed"] and not row["selected"]:
            assert winner["total_propellant_kg"] <= row["total_propellant_kg"] + 1.0e-3


def test_standard_4burn_continuous_user_q_sequence(tmp_path: Path) -> None:
    gto4a_cfg = json.loads((PRESETS_F4.parent / "GTO4A" / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    target_q = [2, 2, 3]

    opt_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": gto4a_cfg,
                "mission_mode": "standard_4burn",
                "q_sequence": target_q,
                "output_dir": str(tmp_path / "gto4a_user"),
                "satellite_name": "GTO4A_UserQ",
                "export_xlsx": False,
            },
        }
    )
    assert opt_res["mission_mode"] == "standard_4burn"
    assert opt_res["optimization_scope"] == "user_q"
    assert opt_res["selected_q_sequence"] == target_q
    cont = opt_res["continuous_result"]
    assert cont["hard_constraint_passed"] is True, cont["failed_constraints"]
    assert len(cont["parameters"]) == 4

    mv4 = cont["parameters"][-1]
    assert abs(float(mv4["post_a_km"]) - 42164.2) <= 1.0
    assert float(mv4["post_e"]) <= 5.0e-3
    assert abs(float(mv4["post_i_deg"]) - 6.0) <= 0.01
    lon_err = ((float(mv4["cutoff_longitude_deg_e"]) - 120.0 + 180.0) % 360.0) - 180.0
    assert abs(lon_err) <= 0.01


def test_hpop_force_model_gravity_and_perturbations() -> None:
    import numpy as np

    health = engine_cli.dispatch_request({"command": "health", "payload": {}})
    assert health["hpop_available"] is True

    from smart.services.maneuver_strategy.hpop_force_model import (
        MU_EARTH_M3_S2,
        egm2008_accel_itrf_m_s2,
        hpop_accel_km_s2,
        normalize_hpop_config,
        utc_to_et,
    )

    # 1. lmax=0 matches exact Keplerian two-body gravity
    r_geo_m = np.array([42164000.0, 0.0, 0.0], dtype=np.float64)
    a_two_body = egm2008_accel_itrf_m_s2(r_geo_m, lmax=0)
    expected_x = -MU_EARTH_M3_S2 / (42164000.0 ** 2)
    assert abs(float(a_two_body[0]) - expected_x) <= 1.0e-15
    assert abs(float(a_two_body[1])) <= 1.0e-18
    assert abs(float(a_two_body[2])) <= 1.0e-18

    # 2. EGM2008 8x8 at GTO perigee includes strong J2 + tesseral perturbation vs two-body
    r_gto_m = np.array([6600000.0, 1200000.0, 1500000.0], dtype=np.float64)
    a_0 = egm2008_accel_itrf_m_s2(r_gto_m, lmax=0)
    a_8 = egm2008_accel_itrf_m_s2(r_gto_m, lmax=8)
    diff_norm = float(np.linalg.norm(a_8 - a_0))
    assert 1.0e-3 < diff_norm < 5.0e-2

    # 3. Third-body + SRP toggles produce physical perturbations at GEO
    et = utc_to_et("2026-04-24T13:54:27Z")
    r_km = np.array([42164.2, 0.0, 0.0], dtype=np.float64)
    v_km = np.array([0.0, 3.07466, 0.0], dtype=np.float64)
    cfg_grav_only = normalize_hpop_config({"third_body_enabled": False, "srp_enabled": False})
    cfg_tb = normalize_hpop_config({"third_body_enabled": True, "srp_enabled": False})
    cfg_full = normalize_hpop_config({"third_body_enabled": True, "srp_enabled": True, "srp_area_m2": 20.0, "srp_cr": 1.0})

    acc_g = hpop_accel_km_s2(r_km, v_km, et, mass_kg=4000.0, hpop_cfg=cfg_grav_only)
    acc_tb = hpop_accel_km_s2(r_km, v_km, et, mass_kg=4000.0, hpop_cfg=cfg_tb)
    acc_full = hpop_accel_km_s2(r_km, v_km, et, mass_kg=4000.0, hpop_cfg=cfg_full)
    tb_diff_m_s2 = float(np.linalg.norm(acc_tb - acc_g)) * 1000.0
    srp_diff_m_s2 = float(np.linalg.norm(acc_full - acc_tb)) * 1000.0
    assert 1.0e-7 < tb_diff_m_s2 < 5.0e-5
    assert 1.0e-9 < srp_diff_m_s2 < 1.0e-6

    # 4. Future epoch beyond earth_latest_high_prec.bpc falls back gracefully to IAU_EARTH
    et_future = utc_to_et("2027-06-15T12:00:00Z")
    acc_future = hpop_accel_km_s2(r_km, v_km, et_future, mass_kg=4000.0, hpop_cfg=cfg_full)
    assert np.all(np.isfinite(acc_future))
    assert 2.0e-4 < float(np.linalg.norm(acc_future)) < 2.5e-4


def test_f4_5burn_hpop_verify_and_refine(tmp_path: Path) -> None:
    f4_cfg = json.loads((PRESETS_F4 / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    opt_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": f4_cfg,
                "mission_mode": "supersync_5burn",
                "q_sequence": [3, 3, 2, 0],
                "output_dir": str(tmp_path / "f4_j2"),
                "satellite_name": "F4_J2",
                "export_xlsx": False,
            },
        }
    )
    assert opt_res["continuous_result"]["hard_constraint_passed"] is True

    ver_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_hpop_verify",
            "payload": {
                "config": f4_cfg,
                "continuous_result": opt_res["continuous_result"],
                "mission_mode": "supersync_5burn",
                "include_orbit_history": False,
            },
        }
    )
    assert ver_res["mission_mode"] == "supersync_5burn"
    assert len(ver_res["comparison"]["per_burn_diffs"]) == 5
    # Under HPOP perturbations, unrefined J2 schedule drifts noticeably in longitude/SMA
    assert abs(float(ver_res["comparison"]["hpop_terminal"]["a_err_km"])) > 1.0

    ref_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_hpop_refine",
            "payload": {
                "config": f4_cfg,
                "continuous_result": opt_res["continuous_result"],
                "mission_mode": "supersync_5burn",
                "output_dir": str(tmp_path / "f4_hpop"),
                "satellite_name": "F4_HPOP",
                "export_xlsx": False,
            },
        }
    )
    cont_hp = ref_res["continuous_result"]
    assert cont_hp["hard_constraint_passed"] is True, cont_hp["failed_constraints"]
    assert len(cont_hp["parameters"]) == 5

    mv4 = cont_hp["parameters"][3]
    mv5 = cont_hp["parameters"][4]
    re_km = float(f4_cfg["earth"]["Re_km"])
    mv4_hp_err = abs(float(mv4["post_a_km"]) * (1.0 - float(mv4["post_e"])) - re_km - (42164.2 - re_km))
    assert mv4_hp_err <= 0.05
    assert abs(float(mv4["post_i_deg"]) - 6.0) <= 0.01
    assert abs(float(mv5["post_a_km"]) - 42164.2) <= 1.0
    assert float(mv5["post_e"]) <= 1.0e-3
    lon_err = ((float(mv5["cutoff_longitude_deg_e"]) - 120.0 + 180.0) % 360.0) - 180.0
    assert abs(lon_err) <= 0.01
    assert Path(ref_res["artifacts"]["ephemeris_path"]).is_file()
    assert Path(ref_res["artifacts"]["orbit_history_csv"]).is_file()


def test_gto4a_4burn_hpop_chained_refine(tmp_path: Path) -> None:
    gto4a_cfg = json.loads((PRESETS_F4.parent / "GTO4A" / "design_maneuver_strategy.json").read_text(encoding="utf-8"))
    opt_res = engine_cli.dispatch_request(
        {
            "command": "maneuver_optimize",
            "payload": {
                "config": gto4a_cfg,
                "mission_mode": "standard_4burn",
                "q_sequence": [2, 2, 3],
                "hpop_mode": "refine",
                "output_dir": str(tmp_path / "gto4a_hpop"),
                "satellite_name": "GTO4A_HPOP",
                "export_xlsx": False,
            },
        }
    )
    assert opt_res["continuous_result"]["hard_constraint_passed"] is True
    assert "hpop" in opt_res
    hpop_block = opt_res["hpop"]
    assert hpop_block["mode"] == "refine"
    cont_hp = hpop_block["continuous_result"]
    assert cont_hp["hard_constraint_passed"] is True, cont_hp["failed_constraints"]
    assert len(cont_hp["parameters"]) == 4

    mv4 = cont_hp["parameters"][-1]
    assert abs(float(mv4["post_a_km"]) - 42164.2) <= 1.0
    assert float(mv4["post_e"]) <= 5.0e-3
    assert abs(float(mv4["post_i_deg"]) - 6.0) <= 0.01
    lon_err = ((float(mv4["cutoff_longitude_deg_e"]) - 120.0 + 180.0) % 360.0) - 180.0
    assert abs(lon_err) <= 0.01
    assert Path(hpop_block["artifacts"]["ephemeris_path"]).is_file()
    assert Path(hpop_block["artifacts"]["orbit_history_csv"]).is_file()
