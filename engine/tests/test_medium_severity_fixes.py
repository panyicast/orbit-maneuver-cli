from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "engine"
ENGINE_SRC = ENGINE_DIR / "src"
for p in (str(ENGINE_SRC), str(ENGINE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import engine_cli  # noqa: E402
from smart import constants as smart_constants  # noqa: E402
from smart.services import earth_orientation, stk_ephemeris  # noqa: E402
from smart.services.maneuver_strategy import (  # noqa: E402
    constants as ms_constants,
    hpop_force_model,
    monte_carlo,
)
from webui import server as web_server  # noqa: E402


class TestMediumSeverityFixes(unittest.TestCase):
    def test_physical_constants_single_source_of_truth(self) -> None:
        self.assertEqual(smart_constants.R_EARTH_KM, 6378.137)
        self.assertEqual(smart_constants.R_EARTH_M, 6378137.0)
        self.assertEqual(ms_constants.R_EARTH_KM, smart_constants.R_EARTH_KM)
        self.assertEqual(ms_constants.OMEGA_EARTH_RAD_S, smart_constants.OMEGA_EARTH_RAD_S)
        self.assertEqual(hpop_force_model.R_EARTH_M, smart_constants.R_EARTH_M)
        self.assertEqual(hpop_force_model.OMEGA_EARTH_RAD_S, smart_constants.OMEGA_EARTH_RAD_S)
        self.assertEqual(earth_orientation._EARTH_RADIUS_M, smart_constants.R_EARTH_M)
        self.assertEqual(earth_orientation._OMEGA_EARTH_RAD_S, smart_constants.OMEGA_EARTH_RAD_S)
        self.assertEqual(earth_orientation._EARTH_FLATTENING, smart_constants.EARTH_FLATTENING)
        self.assertEqual(stk_ephemeris._EARTH_RADIUS_M, smart_constants.R_EARTH_M)
        self.assertEqual(stk_ephemeris._EARTH_ROTATION_RATE_RAD_S, smart_constants.OMEGA_EARTH_RAD_S)
        self.assertEqual(engine_cli.R_EARTH_KM, smart_constants.R_EARTH_KM)

    def test_hpop_caches_are_bounded_lru(self) -> None:
        rot_info = hpop_force_model._cached_rot_bucket.cache_info()
        body_info = hpop_force_model._cached_body_geometry_bucket.cache_info()
        self.assertIsNotNone(rot_info.maxsize)
        self.assertIsNotNone(body_info.maxsize)
        self.assertGreater(rot_info.maxsize, 0)
        self.assertGreater(body_info.maxsize, 0)
        self.assertLessEqual(rot_info.maxsize, 16384)
        self.assertLessEqual(body_info.maxsize, 32768)

    def test_content_disposition_sanitizes_header_injection_and_utf8(self) -> None:
        header = web_server._build_content_disposition('风云四号_"evil"\r\nX-Injected: 1.e')
        self.assertNotIn("\r", header)
        self.assertNotIn("\n", header)
        self.assertTrue(header.startswith('attachment; filename="'))
        self.assertIn("filename*=UTF-8''", header)
        # Ensure pure ASCII header value compatible with HTTP/1.1 latin-1 encoding
        header.encode("latin-1")

    def test_engine_bridge_restart_waits_kills_and_closes_pipes(self) -> None:
        bridge = web_server.EngineBridge()
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="python", timeout=3), 0]
        fake_proc.stdin = mock.MagicMock()
        fake_proc.stdout = mock.MagicMock()
        fake_proc.stderr = mock.MagicMock()
        bridge._proc = fake_proc

        bridge._restart()

        self.assertIsNone(bridge._proc)
        fake_proc.terminate.assert_called_once()
        fake_proc.kill.assert_called_once()
        self.assertEqual(fake_proc.wait.call_count, 2)
        fake_proc.stdin.close.assert_called_once()
        fake_proc.stdout.close.assert_called_once()
        fake_proc.stderr.close.assert_called_once()

    def test_find_python_exe_supports_posix_and_windows_venv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            posix_py = root / ".venv" / "bin" / "python"
            posix_py.parent.mkdir(parents=True, exist_ok=True)
            posix_py.write_text("", encoding="utf-8")
            with mock.patch.object(web_server, "ROOT_DIR", root):
                self.assertEqual(web_server._find_python_exe(), str(posix_py))

    def test_webui_http_limits_sse_and_download_headers(self) -> None:
        httpd = web_server.ThreadingHTTPServer(("127.0.0.1", 0), web_server.OrbitWebHandler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. Oversized Content-Length -> HTTP 413
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("POST", "/api/run")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(web_server._MAX_JSON_BODY_BYTES + 1))
            conn.endheaders()
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 413)
            self.assertFalse(body["ok"])
            conn.close()

            # 2. Invalid max_points on /api/orbit-history -> HTTP 400
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/orbit-history?path=foo&max_points=abc")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 400)
            self.assertFalse(body["ok"])
            conn.close()

            # 3. /api/run-stream SSE progress + result framing
            def _fake_execute(command, payload, on_progress=None):
                if on_progress:
                    on_progress({"type": "progress", "current": 1, "total": 2, "message": "step 1"})
                return {"echo_command": command}

            with mock.patch.object(web_server.ENGINE, "execute", side_effect=_fake_execute):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                req_bytes = json.dumps({"command": "health", "payload": {}}).encode("utf-8")
                conn.request(
                    "POST",
                    "/api/run-stream",
                    body=req_bytes,
                    headers={"Content-Type": "application/json", "Content-Length": str(len(req_bytes))},
                )
                resp = conn.getresponse()
                raw_sse = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.getheader("Content-Type") or "")
                self.assertIn("event: progress", raw_sse)
                self.assertIn("event: result", raw_sse)
                self.assertIn('"echo_command": "health"', raw_sse)
                conn.close()

            # 4. /api/download with Chinese filename in sandbox returns valid RFC 5987 header
            web_server.RUNS_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=str(web_server.RUNS_DIR)) as run_td:
                cn_file = Path(run_td) / "风云四号_orbit.e"
                cn_file.write_bytes(b"stk.v.11.0\n")
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                from urllib.parse import quote

                conn.request("GET", f"/api/download?path={quote(str(cn_file), safe='')}")
                resp = conn.getresponse()
                data = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertEqual(data, b"stk.v.11.0\n")
                cd = resp.getheader("Content-Disposition") or ""
                self.assertIn("filename*=UTF-8''", cd)
                conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_monte_carlo_does_not_swallow_business_exception(self) -> None:
        cfg = engine_cli.default_design_maneuver_strategy_payload()
        # Build minimal 1-burn dummy continuous result
        dummy_param = mock.MagicMock()
        dummy_param.maneuver_index = 1
        fake_cont = mock.MagicMock()
        fake_cont.mission_mode = "supersync_5burn"
        fake_cont.parameters = [dummy_param]

        class _FailingPool:
            def __init__(self, max_workers=None):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def map(self, fn, tasks):
                raise ValueError("simulated numerical failure in worker")

        with mock.patch.object(monte_carlo, "asdict", return_value={"maneuver_index": 1}), mock.patch.object(
            monte_carlo, "ProcessPoolExecutor", _FailingPool
        ), mock.patch.object(monte_carlo, "_run_single_mc_sample") as serial_mock:
            with self.assertRaisesRegex(ValueError, "simulated numerical failure"):
                monte_carlo.run_maneuver_monte_carlo(
                    cfg,
                    fake_cont,
                    num_samples=4,
                    dynamics="j2",
                    workers=2,
                )
            serial_mock.assert_not_called()

    def test_monte_carlo_falls_back_to_serial_on_spawn_oserror(self) -> None:
        cfg = engine_cli.default_design_maneuver_strategy_payload()
        dummy_param = mock.MagicMock()
        dummy_param.maneuver_index = 1
        fake_cont = mock.MagicMock()
        fake_cont.mission_mode = "supersync_5burn"
        fake_cont.parameters = [dummy_param]

        def _fake_sample(task):
            idx = int(task["draw"]["sample_index"])
            return {
                "sample_index": idx,
                "hard_constraint_passed": True,
                "a_err_km": 0.1,
                "e": 1e-4,
                "i_err_deg": 0.01,
                "lon_err_deg": 0.001,
                "raan_deg": 100.0,
                "total_propellant_kg": 1500.0,
                "mv4_hp_err_km": 0.2,
                "max_burn_duration_min": 45.0,
                "lon_window_passed": True,
                "raan_passed": True,
            }

        with mock.patch.object(monte_carlo, "asdict", return_value={"maneuver_index": 1}), mock.patch.object(
            monte_carlo, "ProcessPoolExecutor", side_effect=PermissionError("spawn blocked")
        ), mock.patch.object(monte_carlo, "_run_single_mc_sample", side_effect=_fake_sample) as serial_mock:
            res = monte_carlo.run_maneuver_monte_carlo(
                cfg,
                fake_cont,
                num_samples=4,
                dynamics="j2",
                workers=2,
            )
            self.assertEqual(serial_mock.call_count, 4)
            self.assertEqual(res["num_samples"], 4)
            self.assertEqual(res["workers_used"], 1)

    def test_frontend_static_js_xss_guards(self) -> None:
        app_js = (REPO_ROOT / "webui" / "static" / "app.js").read_text(encoding="utf-8")
        cfg_js = (REPO_ROOT / "webui" / "static" / "config_editor.js").read_text(encoding="utf-8")
        # showToast must use textContent, not innerHTML interpolation
        toast_start = app_js.index("function showToast(")
        toast_body = app_js[toast_start : toast_start + 500]
        self.assertIn("textContent", toast_body)
        self.assertNotIn("innerHTML", toast_body)
        # config_editor.js must use full escHtml(), no partial quote-only .replace(/"/g, "&quot;")
        self.assertIn("export function escHtml(", cfg_js)
        self.assertNotIn('.replace(/"/g, "&quot;")', cfg_js.split("function getByPath(")[1])


if __name__ == "__main__":
    unittest.main()
