"""Local WebUI HTTP/SSE bridge server for SMART Orbit Transfer Strategy CLI.

Zero external Python dependencies (uses stdlib http.server + subprocess).
Manages a persistent `engine/engine_cli.py --serve` worker process and streams
real-time NDJSON progress events to the browser over Server-Sent Events (SSE).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
import mimetypes
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Callable
from urllib.parse import parse_qs, quote, urlparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT_DIR = Path(__file__).resolve().parent.parent
ENGINE_CLI = ROOT_DIR / "engine" / "engine_cli.py"
STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNS_DIR = Path(__file__).resolve().parent / "runs"

_MAX_JSON_BODY_BYTES = 32 * 1024 * 1024
_MAX_ORBIT_HISTORY_POINTS = 20000


class PayloadTooLargeError(ValueError):
    """Raised when an HTTP request body exceeds _MAX_JSON_BODY_BYTES."""


def _find_python_exe() -> str:
    for candidate in (
        ROOT_DIR / ".venv" / "Scripts" / "python.exe",
        ROOT_DIR / ".venv" / "bin" / "python",
        ROOT_DIR / ".venv" / "bin" / "python3",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


class EngineBridge:
    """Thread-safe persistent client for `engine_cli.py --serve`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._req_seq = 0

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [_find_python_exe(), "-u", str(ENGINE_CLI), "--serve"]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(ROOT_DIR),
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        # Drain stderr asynchronously so engine diagnostics never block pipe buffers
        def _drain_stderr(pipe: Any) -> None:
            if pipe is None:
                return
            for line in pipe:
                sys.stderr.write(f"[engine] {line}")
            try:
                pipe.close()
            except Exception:
                pass

        t = threading.Thread(target=_drain_stderr, args=(self._proc.stderr,), daemon=True)
        t.start()
        return self._proc

    def execute(
        self,
        command: str,
        payload: dict[str, Any] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._req_seq += 1
            req_id = f"web-{self._req_seq}"
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None

            request_obj = {
                "id": req_id,
                "command": command,
                "payload": payload or {},
            }
            try:
                proc.stdin.write(json.dumps(request_obj, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except Exception:
                self._restart()
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(request_obj, ensure_ascii=False) + "\n")
                proc.stdin.flush()

            while True:
                line = proc.stdout.readline()
                if not line:
                    rc = proc.poll()
                    self._restart()
                    raise RuntimeError(f"计算引擎进程意外退出 (code={rc})，已重置引擎会话，请重试。")
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg_type = msg.get("type")
                if msg_type == "progress":
                    if on_progress is not None:
                        on_progress(msg)
                    continue
                if msg_type == "result":
                    if msg.get("ok"):
                        return msg.get("data") or {}
                    err = msg.get("error") or "未知计算错误"
                    tb = msg.get("traceback") or ""
                    diag = msg.get("diagnostics") if isinstance(msg.get("diagnostics"), dict) else None
                    raise EngineCallError(str(err), str(tb), diag)

    @staticmethod
    def _close_proc_pipes(proc: subprocess.Popen[str]) -> None:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def _restart(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=2)
                        except Exception:
                            pass
            except Exception:
                pass
            finally:
                self._close_proc_pipes(proc)

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is not None:
                try:
                    if proc.poll() is None:
                        assert proc.stdin is not None
                        proc.stdin.write(json.dumps({"command": "shutdown", "payload": {}}) + "\n")
                        proc.stdin.flush()
                        proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=2)
                        except Exception:
                            pass
                finally:
                    self._close_proc_pipes(proc)


class EngineCallError(RuntimeError):
    def __init__(
        self,
        message: str,
        traceback_text: str = "",
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.traceback_text = traceback_text
        self.diagnostics = diagnostics


ENGINE = EngineBridge()


def _create_run_dir(prefix: str) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
    safe_prefix = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in prefix)[:32]
    out_dir = (RUNS_DIR / f"{stamp}_{safe_prefix}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


_ALLOWED_WEB_COMMANDS = frozenset(
    {
        "health",
        "defaults",
        "maneuver_q_sequences",
        "maneuver_plan",
        "maneuver_optimize",
        "maneuver_hpop_verify",
        "maneuver_hpop_refine",
        "maneuver_replan",
        "maneuver_monte_carlo",
        "maneuver_export_xlsx",
        "export_ephemeris",
    }
)


def _is_path_within(target: Path, root: Path) -> bool:
    """Return True iff ``target`` resolves to ``root`` or a descendant of ``root`` (Python 3.8+ safe)."""
    try:
        norm_target = os.path.normcase(str(target.expanduser().resolve()))
        norm_root = os.path.normcase(str(root.expanduser().resolve()))
        return os.path.commonpath([norm_target, norm_root]) == norm_root
    except (OSError, ValueError):
        return False


def _is_safe_artifact_path(target: Path) -> bool:
    # Allow read/download access only inside webui/runs or presets under the project root.
    presets_root = ROOT_DIR / "presets"
    return _is_path_within(target, RUNS_DIR) or _is_path_within(target, presets_root)


def _is_safe_output_path(target: Path) -> bool:
    # Allow write access strictly inside webui/runs.
    return _is_path_within(target, RUNS_DIR)


def _sanitize_filename_token(value: Any, default: str) -> str:
    raw = str(value or "").strip()
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in raw)
    cleaned = cleaned.strip(".")
    if not cleaned or ".." in cleaned:
        return default
    return cleaned[:64]


def _build_content_disposition(filename: str) -> str:
    """Build an RFC 6266 / RFC 5987 safe Content-Disposition attachment header."""
    clean = str(filename or "download").replace("\r", "").replace("\n", "").strip()
    if not clean:
        clean = "download"
    ascii_fallback = "".join(
        ch if (32 <= ord(ch) < 127 and ch not in ('"', "\\", ";", "/")) else "_"
        for ch in clean
    ).strip(" .")
    if not ascii_fallback:
        ascii_fallback = "download"
    encoded_utf8 = quote(clean, safe="")
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded_utf8}"


def _read_orbit_history_compact(csv_path: Path, max_points: int = 1200) -> dict[str, Any]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"轨道历史 CSV 不存在: {csv_path}")

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    total = len(rows)
    if total == 0:
        return {"total_rows": 0, "returned_rows": 0, "points": []}

    # Keep all non-coast (burn/settle) and event points, plus evenly strided coast points
    keep_indices: set[int] = {0, total - 1}
    coast_indices: list[int] = []
    for idx, row in enumerate(rows):
        phase = str(row.get("phase") or "coast").strip().lower()
        is_ev = str(row.get("is_event_point") or "").strip().lower() in ("true", "1", "yes")
        if phase != "coast" or is_ev:
            keep_indices.add(idx)
        else:
            coast_indices.append(idx)

    # Cap burn points too if extremely dense, while prioritizing keeping total <= max_points
    budget = max(200, int(max_points))
    if len(keep_indices) > budget // 2:
        sorted_key = sorted(keep_indices)
        step = max(1, len(sorted_key) // (budget // 2))
        keep_indices = {sorted_key[i] for i in range(0, len(sorted_key), step)}
        keep_indices.add(0)
        keep_indices.add(total - 1)

    remaining_budget = max(100, budget - len(keep_indices))
    if coast_indices:
        stride = max(1, len(coast_indices) // remaining_budget)
        for i in range(0, len(coast_indices), stride):
            keep_indices.add(coast_indices[i])

    selected = sorted(keep_indices)

    def _f(row: dict[str, Any], key: str, scale: float = 1.0) -> float:
        try:
            v = float(row.get(key) or 0.0)
            if not math.isfinite(v):
                return 0.0
            out_v = v * scale
            return out_v if math.isfinite(out_v) else 0.0
        except (TypeError, ValueError):
            return 0.0

    points: list[dict[str, Any]] = []
    for idx in selected:
        r = rows[idx]
        points.append(
            {
                "t_s": round(_f(r, "elapsed_time_s"), 2),
                "t_min": round(_f(r, "elapsed_time_min"), 3),
                "phase": str(r.get("phase") or "coast"),
                "a_km": round(_f(r, "semi_major_axis_m", 1e-3), 3),
                "e": round(_f(r, "eccentricity"), 6),
                "i_deg": round(_f(r, "inclination_deg"), 4),
                "raan_deg": round(_f(r, "raan_deg"), 4),
                "argp_deg": round(_f(r, "argument_of_perigee_deg"), 4),
                "ta_deg": round(_f(r, "true_anomaly_deg"), 3),
                "x_km": round(_f(r, "position_x_m", 1e-3), 2),
                "y_km": round(_f(r, "position_y_m", 1e-3), 2),
                "z_km": round(_f(r, "position_z_m", 1e-3), 2),
                "vx": round(_f(r, "velocity_x_m_s", 1e-3), 4),
                "vy": round(_f(r, "velocity_y_m_s", 1e-3), 4),
                "vz": round(_f(r, "velocity_z_m_s", 1e-3), 4),
                "lon": round(_f(r, "subsatellite_longitude_deg"), 3),
                "lat": round(_f(r, "subsatellite_latitude_deg"), 3),
                "alt_km": round(_f(r, "subsatellite_altitude_m", 1e-3), 2),
                "mass_kg": round(_f(r, "mass_kg"), 2),
                "yaw_deg": round(_f(r, "thrust_alpha_deg"), 3),
            }
        )

    return {
        "total_rows": total,
        "returned_rows": len(points),
        "csv_path": str(csv_path),
        "points": points,
    }


def _list_recent_runs(limit: int = 30) -> list[dict[str, Any]]:
    if not RUNS_DIR.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    dirs = sorted(
        (p for p in RUNS_DIR.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for d in dirs[:limit]:
        files = []
        for f in sorted(d.iterdir()):
            if f.is_file():
                files.append(
                    {
                        "name": f.name,
                        "path": str(f.resolve()),
                        "size_bytes": f.stat().st_size,
                        "ext": f.suffix.lower(),
                    }
                )
        if files:
            entries.append(
                {
                    "run_id": d.name,
                    "modified": datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "dir": str(d.resolve()),
                    "files": files,
                }
            )
    return entries


def _prepare_command_payload(command: str, payload: dict[str, Any]) -> dict[str, Any]:
    if command not in _ALLOWED_WEB_COMMANDS:
        raise ValueError(f"不允许通过 WebUI 调用命令: {command!r}")

    out = dict(payload)

    if "satellite_name" in out and out["satellite_name"] not in (None, ""):
        out["satellite_name"] = _sanitize_filename_token(out["satellite_name"], "SMART_Sat")

    if command in (
        "maneuver_optimize",
        "maneuver_hpop_verify",
        "maneuver_hpop_refine",
        "maneuver_replan",
        "maneuver_monte_carlo",
        "maneuver_export_xlsx",
    ):
        if not out.get("output_dir"):
            out["output_dir"] = str(_create_run_dir(command))
        else:
            out_dir = Path(str(out["output_dir"])).expanduser().resolve()
            if not _is_safe_output_path(out_dir):
                raise PermissionError("拒绝写入工作区 webui/runs 之外的 output_dir 路径")
            out["output_dir"] = str(out_dir)

        if command in ("maneuver_hpop_verify", "maneuver_hpop_refine", "maneuver_replan"):
            out.setdefault("export_artifacts", True)
        if command == "maneuver_monte_carlo":
            out.setdefault("export_csv", True)
            if out.get("continuous_result_json") not in (None, ""):
                mc_in = Path(str(out["continuous_result_json"])).expanduser().resolve()
                if not _is_safe_artifact_path(mc_in):
                    raise PermissionError("拒绝读取工作区之外的 continuous_result_json 路径")
                out["continuous_result_json"] = str(mc_in)
    elif command == "export_ephemeris":
        if out.get("orbit_history_csv") not in (None, ""):
            csv_in = Path(str(out["orbit_history_csv"])).expanduser().resolve()
            if not _is_safe_artifact_path(csv_in):
                raise PermissionError("拒绝读取工作区之外的 orbit_history_csv 路径")
            out["orbit_history_csv"] = str(csv_in)
        if not out.get("output_path"):
            run_dir = _create_run_dir("ephemeris")
            coord = _sanitize_filename_token(out.get("coordinate_system") or "Fixed", "Fixed")
            out["output_path"] = str(run_dir / f"SMART_Sat_{coord}_orbit.e")
        else:
            out_path = Path(str(out["output_path"])).expanduser().resolve()
            if not _is_safe_output_path(out_path):
                raise PermissionError("拒绝写入工作区 webui/runs 之外的 output_path 路径")
            out["output_path"] = str(out_path)
    return out


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


class OrbitWebHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[http] {self.address_string()} - {format % args}\n")

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(_sanitize_json(data), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = (self.headers.get("Content-Length") or "0").strip()
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length header: {raw_len!r}") from exc
        if length < 0:
            raise ValueError("Content-Length cannot be negative.")
        if length > _MAX_JSON_BODY_BYTES:
            raise PayloadTooLargeError(
                f"请求体过大 ({length} bytes)，超过最大限制 {_MAX_JSON_BODY_BYTES} bytes。"
            )
        raw = self.rfile.read(length) if length > 0 else b"{}"
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object.")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path == "/api/health":
                data = ENGINE.execute("health", {})
                self._send_json({"ok": True, "data": data})
                return

            if path == "/api/defaults":
                data = ENGINE.execute("defaults", {})
                self._send_json({"ok": True, "data": data})
                return

            if path == "/api/runs":
                self._send_json({"ok": True, "data": {"runs": _list_recent_runs()}})
                return

            if path == "/api/orbit-history":
                raw_path = (qs.get("path") or [""])[0]
                raw_max_pts = (qs.get("max_points") or ["1200"])[0]
                try:
                    max_pts = max(200, min(_MAX_ORBIT_HISTORY_POINTS, int(raw_max_pts)))
                except ValueError:
                    self._send_json({"ok": False, "error": f"无效的 max_points 参数: {raw_max_pts!r}"}, status=400)
                    return
                csv_p = Path(raw_path).expanduser().resolve()
                if not _is_safe_artifact_path(csv_p):
                    self._send_json({"ok": False, "error": "拒绝访问工作区外的路径"}, status=403)
                    return
                data = _read_orbit_history_compact(csv_p, max_points=max_pts)
                self._send_json({"ok": True, "data": data})
                return

            if path == "/api/download":
                raw_path = (qs.get("path") or [""])[0]
                target = Path(raw_path).expanduser().resolve()
                if not _is_safe_artifact_path(target) or not target.is_file():
                    self._send_json({"ok": False, "error": "文件不存在或无权下载"}, status=404)
                    return
                content = target.read_bytes()
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", _build_content_disposition(target.name))
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            # Static files
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            static_file = (STATIC_DIR / rel).resolve()
            if not _is_path_within(static_file, STATIC_DIR) or not static_file.is_file():
                static_file = STATIC_DIR / "index.html"
            content = static_file.read_bytes()
            ctype = mimetypes.guess_type(static_file.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, status=500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/run":
            self._handle_api_run(stream=False)
            return
        if path == "/api/run-stream":
            self._handle_api_run(stream=True)
            return
        self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)

    def _handle_api_run(self, *, stream: bool) -> None:
        try:
            body = self._read_json_body()
            command = str(body.get("command") or "").strip()
            payload = body.get("payload") or {}
            if not command:
                self._send_json({"ok": False, "error": "Missing command"}, status=400)
                return
            prepared = _prepare_command_payload(command, payload)
        except PayloadTooLargeError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=413)
            return
        except PermissionError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=403)
            return
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if not stream:
            try:
                t0 = time.perf_counter()
                data = ENGINE.execute(command, prepared)
                elapsed_s = round(time.perf_counter() - t0, 3)
                self._send_json({"ok": True, "elapsed_s": elapsed_s, "data": data})
            except EngineCallError as exc:
                self._send_json(
                    {"ok": False, "error": str(exc), "traceback": exc.traceback_text, "diagnostics": exc.diagnostics},
                    status=400,
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, status=500)
            return

        # SSE streaming mode for long-running optimizations / HPOP / Monte Carlo
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def _write_sse(event_name: str, obj: dict[str, Any]) -> None:
            chunk = f"event: {event_name}\ndata: {json.dumps(_sanitize_json(obj), ensure_ascii=False, allow_nan=False)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        ev_q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                data = ENGINE.execute(
                    command,
                    prepared,
                    on_progress=lambda p: ev_q.put(("progress", p)),
                )
                elapsed_s = round(time.perf_counter() - t0, 3)
                ev_q.put(("result", {"ok": True, "elapsed_s": elapsed_s, "data": data}))
            except EngineCallError as exc:
                elapsed_s = round(time.perf_counter() - t0, 3)
                ev_q.put(
                    (
                        "result",
                        {
                            "ok": False,
                            "elapsed_s": elapsed_s,
                            "error": str(exc),
                            "traceback": exc.traceback_text,
                            "diagnostics": exc.diagnostics,
                        },
                    )
                )
            except Exception as exc:
                elapsed_s = round(time.perf_counter() - t0, 3)
                ev_q.put(("result", {"ok": False, "elapsed_s": elapsed_s, "error": str(exc), "traceback": traceback.format_exc()}))

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        try:
            while True:
                try:
                    ev_name, ev_data = ev_q.get(timeout=5.0)
                    _write_sse(ev_name, ev_data)
                    if ev_name == "result":
                        break
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SMART Orbit Transfer Strategy WebUI Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args(argv)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), OrbitWebHandler)
    print(f"SMART Orbit Strategy WebUI running at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
