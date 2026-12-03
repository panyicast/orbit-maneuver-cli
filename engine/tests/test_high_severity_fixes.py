from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_SRC = REPO_ROOT / "engine" / "src"
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from smart.services.earth_orientation import ecef_state_from_eci, format_utc, parse_utc
from smart.services.stk_ephemeris import load_orbit_history_rows, write_stk_ephemeris
from webui import server as web_server


class TestHighSeverityFixes(unittest.TestCase):
    def test_fixed_ephemeris_uses_exact_eci_to_ecef_not_spherical_geodetic(self) -> None:
        epoch_utc = "2026-05-14T13:09:19Z"
        # High-latitude (~45 deg) curved orbit samples with uneven spacing
        samples = [
            (0.0, np.array([10_000_000.0, 0.0, 10_000_000.0]), np.array([-2500.0, 5200.0, 1800.0])),
            (60.0, np.array([9_845_000.0, 311_000.0, 10_105_000.0]), np.array([-2650.0, 5150.0, 1700.0])),
            (72.0, np.array([9_813_000.0, 372_500.0, 10_125_000.0]), np.array([-2680.0, 5138.0, 1678.0])),
            (180.0, np.array([9_510_000.0, 920_000.0, 10_290_000.0]), np.array([-2920.0, 5010.0, 1480.0])),
        ]

        rows = []
        expected_ecef = []
        base_dt = parse_utc(epoch_utc)
        for t_s, r_m, v_m_s in samples:
            from datetime import timedelta

            sample_utc = format_utc(base_dt + timedelta(seconds=t_s), timespec="microseconds")
            r_ecef, v_ecef = ecef_state_from_eci(r_m, v_m_s, epoch_utc=sample_utc)
            expected_ecef.append((r_ecef, v_ecef))

            # Populate spherical subsatellite columns exactly as low_thrust.py does
            r_norm = float(np.linalg.norm(r_ecef))
            lat_sph = math.degrees(math.atan2(float(r_ecef[2]), math.hypot(float(r_ecef[0]), float(r_ecef[1]))))
            lon_sph = math.degrees(math.atan2(float(r_ecef[1]), float(r_ecef[0])))
            alt_sph = r_norm - 6_378_137.0
            rows.append(
                {
                    "elapsed_time_s": t_s,
                    "position_x_m": float(r_m[0]),
                    "position_y_m": float(r_m[1]),
                    "position_z_m": float(r_m[2]),
                    "velocity_x_m_s": float(v_m_s[0]),
                    "velocity_y_m_s": float(v_m_s[1]),
                    "velocity_z_m_s": float(v_m_s[2]),
                    "subsatellite_longitude_deg": lon_sph,
                    "subsatellite_latitude_deg": lat_sph,
                    "subsatellite_altitude_m": alt_sph,
                }
            )

        with tempfile.TemporaryDirectory() as td:
            ephem_path = Path(td) / "fixed_test.e"
            write_stk_ephemeris(rows, ephem_path, scenario_epoch_utc=epoch_utc, coordinate_system="Fixed")
            text = ephem_path.read_text(encoding="utf-8")

        parsed_rows = []
        in_block = False
        for line in text.splitlines():
            s = line.strip()
            if s == "EphemerisTimePosVel":
                in_block = True
                continue
            if s == "END Ephemeris":
                break
            if in_block and s:
                parsed_rows.append([float(x) for x in s.split()])

        self.assertEqual(len(parsed_rows), len(expected_ecef))
        for vals, (exp_r, exp_v) in zip(parsed_rows, expected_ecef):
            got_r = np.asarray(vals[1:4], dtype=np.float64)
            got_v = np.asarray(vals[4:7], dtype=np.float64)
            self.assertLess(float(np.linalg.norm(got_r - exp_r)), 1.0e-6)
            self.assertLess(float(np.linalg.norm(got_v - exp_v)), 1.0e-6)

    def test_load_orbit_history_rows_strips_utf8_bom(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "bom_history.csv"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["elapsed_time_s", "phase", "position_x_m"])
                writer.writerow([0.0, "coast", 7000000.0])
            rows = load_orbit_history_rows(csv_path)
            self.assertEqual(len(rows), 1)
            self.assertIn("elapsed_time_s", rows[0])
            self.assertNotIn("\ufeffelapsed_time_s", rows[0])
            self.assertEqual(rows[0]["phase"], "coast")

    def test_webui_path_containment_blocks_sibling_prefix_bypass(self) -> None:
        runs_root = web_server.RUNS_DIR.resolve()
        presets_root = (web_server.ROOT_DIR / "presets").resolve()
        static_root = web_server.STATIC_DIR.resolve()

        # Legitimate descendants
        self.assertTrue(web_server._is_safe_artifact_path(runs_root / "job1" / "out.csv"))
        self.assertTrue(web_server._is_safe_artifact_path(presets_root / "F4" / "design_maneuver_strategy.json"))
        self.assertTrue(web_server._is_safe_output_path(runs_root / "job1"))

        # Sibling prefix-bypass attempts MUST be rejected
        self.assertFalse(web_server._is_safe_artifact_path(runs_root.parent / "runs_evil" / "secret.txt"))
        self.assertFalse(web_server._is_safe_artifact_path(presets_root.parent / "presets_backup" / "secret.json"))
        self.assertFalse(web_server._is_path_within(static_root.parent / "static_secret" / "a.js", static_root))

        # Writing to presets/ or outside webui/runs MUST be rejected
        self.assertFalse(web_server._is_safe_output_path(presets_root / "F4"))
        self.assertFalse(web_server._is_safe_output_path(web_server.ROOT_DIR / "engine"))

    def test_webui_prepare_command_payload_enforces_allowlist_and_sandbox(self) -> None:
        # 1. Disallowed commands (including shutdown) rejected
        with self.assertRaises(ValueError):
            web_server._prepare_command_payload("shutdown", {})
        with self.assertRaises(ValueError):
            web_server._prepare_command_payload("unknown_cmd", {})

        # 2. Out-of-sandbox output_dir rejected
        with self.assertRaises(PermissionError):
            web_server._prepare_command_payload("maneuver_optimize", {"output_dir": "/tmp/escape_dir"})
        with self.assertRaises(PermissionError):
            web_server._prepare_command_payload(
                "maneuver_optimize",
                {"output_dir": str(web_server.ROOT_DIR / "presets" / "F4")},
            )

        # 3. Out-of-sandbox export_ephemeris paths rejected
        with self.assertRaises(PermissionError):
            web_server._prepare_command_payload(
                "export_ephemeris",
                {"orbit_history_csv": "/etc/passwd"},
            )
        with self.assertRaises(PermissionError):
            web_server._prepare_command_payload(
                "export_ephemeris",
                {
                    "orbit_history_csv": str(web_server.RUNS_DIR / "demo" / "full_orbit_history.csv"),
                    "output_path": "/tmp/evil.e",
                },
            )

        # 4. Out-of-sandbox monte carlo JSON input rejected
        with self.assertRaises(PermissionError):
            web_server._prepare_command_payload(
                "maneuver_monte_carlo",
                {"continuous_result_json": "/etc/hosts"},
            )

        # 5. Path traversal tokens in satellite_name / coordinate_system sanitized
        prepared = web_server._prepare_command_payload(
            "export_ephemeris",
            {
                "orbit_history_csv": str(web_server.RUNS_DIR / "demo" / "full_orbit_history.csv"),
                "satellite_name": "../../evil/sat",
                "coordinate_system": "../../Fixed",
            },
        )
        self.assertNotIn("..", prepared["satellite_name"])
        self.assertNotIn("/", prepared["satellite_name"])
        self.assertTrue(web_server._is_safe_output_path(Path(prepared["output_path"])))


if __name__ == "__main__":
    unittest.main()
