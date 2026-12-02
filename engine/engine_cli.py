"""Headless calculation CLI for the SMART STK 11.6 UI Plugin.

All progress and final responses are emitted as UTF-8 NDJSON lines on stdout.
Diagnostic logs go exclusively to stderr so stdout stays machine-parseable.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from typing import Any

# Ensure engine/src is importable when invoked from source checkout.
_ENGINE_DIR = Path(__file__).resolve().parent
_SRC_DIR = _ENGINE_DIR / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# Guarantee relative ASCII paths (e.g. data/kernels) work with CSPICE even when
# the plugin sits inside a non-ASCII directory on Windows.
from smart.runtime_paths import app_dir, bundle_dir, is_frozen, resource_path  # noqa: E402

try:
    os.chdir(str(app_dir()))
except OSError:
    pass

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from smart.services.design_maneuver_strategy import (  # noqa: E402
    ContinuousThrustOptimizationResult,
    apply_mission_mode_override,
    apply_user_q_sequence_override,
    resolve_mission_mode,
    continuous_thrust_result_from_payload,
    continuous_thrust_result_to_maneuver_strategy_payload,
    continuous_thrust_result_to_payload,
    default_design_maneuver_strategy_payload,
    design_maneuver_result_from_payload,
    design_maneuver_result_to_payload,
    export_continuous_thrust_maneuver_strategy_xlsx,
    export_continuous_thrust_orbit_history_csv,
    find_feasible_q_sequences,
    normalize_design_maneuver_strategy_payload,
    optimize_continuous_thrust_model_parameters,
    optimize_continuous_thrust_strategy,
    plan_design_maneuver_strategy,
)
from smart.services.earth_orientation import format_utc, greenwich_angle_at_utc, parse_utc  # noqa: E402

BEIJING_TZ = timezone(timedelta(hours=8))

LAUNCH_WINDOW_RESULT_HEADERS = [
    "窗口前沿 (北京时间)",
    "窗口后沿 (北京时间)",
    "长度/min",
    "入轨 T0 前沿 (北京时间)",
    "第一圈地影/min",
    "窗口前沿轨道最长地影/min",
    "窗口后沿轨道最长地影/min",
    "窗口前沿限制条件",
    "窗口后沿限制条件",
]


def _configure_utf8_stdio() -> None:
    for attr in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, attr, None)
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
                continue
            except Exception:
                pass
        buf = getattr(stream, "buffer", None)
        if buf is not None:
            try:
                wrapped = io.TextIOWrapper(buf, encoding="utf-8", errors="replace", line_buffering=(attr != "stdin"))
                setattr(sys, attr, wrapped)
            except Exception:
                pass


_ACTIVE_REQUEST_ID: str | None = None


def _emit(event: dict[str, Any]) -> None:
    if _ACTIVE_REQUEST_ID is not None and "id" not in event:
        event["id"] = _ACTIVE_REQUEST_ID
    line = json.dumps(event, ensure_ascii=False, allow_nan=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _emit_progress(done: int, total: int, message: str) -> None:
    _emit({"type": "progress", "done": int(done), "total": int(total), "message": str(message)})


def _preset_dir() -> Path | None:
    for candidate in (
        app_dir().parent / "presets" / "F4",
        app_dir() / "presets" / "F4",
        bundle_dir() / "presets" / "F4",
        _ENGINE_DIR.parent / "presets" / "F4",
    ):
        if candidate.is_dir():
            return candidate
    return None


def _list_spice_kernels() -> tuple[list[str], str]:
    from smart.services.spice_service import SUPPORTED_KERNEL_PATTERNS, default_local_kernel_roots

    for root in default_local_kernel_roots():
        if root.is_dir():
            files: list[str] = []
            for pattern in SUPPORTED_KERNEL_PATTERNS:
                files.extend(p.name for p in root.glob(pattern) if p.is_file())
            return sorted(set(files)), str(root)
    fallback = resource_path("data", "kernels")
    return [], str(fallback)


def _handle_health(_payload: dict[str, Any]) -> dict[str, Any]:
    kernels, kernel_root = _list_spice_kernels()
    try:
        import spiceypy as spice  # noqa: F401
        spice_pkg = True
    except Exception:
        spice_pkg = False

    preset_dir = _preset_dir()
    return {
        "python_version": sys.version.split()[0],
        "numpy_version": getattr(np, "__version__", "unknown"),
        "scipy_version": getattr(scipy, "__version__", "unknown"),
        "spice_available": spice_pkg,
        "spice_kernels_found": kernels,
        "spice_kernel_dir": kernel_root,
        "frozen": is_frozen(),
        "app_dir": str(app_dir()),
        "cwd": os.getcwd(),
        "presets_available": preset_dir is not None,
        "presets_dir": str(preset_dir) if preset_dir is not None else "",
    }


def _handle_defaults(_payload: dict[str, Any]) -> dict[str, Any]:
    from smart.services.launch_window import default_launch_window_config

    data: dict[str, Any] = {
        "design_maneuver_strategy": default_design_maneuver_strategy_payload(),
        "launch_window": default_launch_window_config(),
        "f4_preset": None,
    }
    preset_dir = _preset_dir()
    if preset_dir is not None:
        f4: dict[str, Any] = {}
        for key, filename in (
            ("design_maneuver_strategy", "design_maneuver_strategy.json"),
            ("launch_window", "launch_window.json"),
            ("maneuver_strategy", "maneuver_strategy.json"),
        ):
            fp = preset_dir / filename
            if fp.is_file():
                f4[key] = json.loads(fp.read_text(encoding="utf-8"))
        data["f4_preset"] = f4
        gto4a_dir = preset_dir.parent / "GTO4A"
        if gto4a_dir.is_dir():
            gto4a_fp = gto4a_dir / "design_maneuver_strategy.json"
            if gto4a_fp.is_file():
                data["gto4a_preset"] = {
                    "design_maneuver_strategy": json.loads(gto4a_fp.read_text(encoding="utf-8")),
                }
    return data


def _handle_q_sequences(payload: dict[str, Any]) -> dict[str, Any]:
    mission_mode = payload.get("mission_mode")
    config = apply_mission_mode_override(payload.get("config"), mission_mode)
    resolved_mode = resolve_mission_mode(config, mission_mode=mission_mode)
    _emit_progress(1, 3, f"正在筛选可行 q 序列（{resolved_mode}）...")
    sequences = find_feasible_q_sequences(config, mission_mode=resolved_mode)
    _emit_progress(3, 3, f"筛选完成，共 {len(sequences)} 个候选序列")
    return {"sequences": sequences, "mission_mode": resolved_mode}


def _handle_maneuver_plan(payload: dict[str, Any]) -> dict[str, Any]:
    mission_mode = payload.get("mission_mode")
    config = apply_mission_mode_override(payload.get("config"), mission_mode)
    resolved_mode = resolve_mission_mode(config, mission_mode=mission_mode)
    if payload.get("q_sequence") not in (None, "", []):
        config = apply_user_q_sequence_override(config, payload["q_sequence"], mission_mode=resolved_mode)
    feasibility_only = bool(payload.get("feasibility_only", False))
    _emit_progress(1, 3, f"正在执行脉冲变轨策略规划（{resolved_mode}）...")
    result = plan_design_maneuver_strategy(config, feasibility_only=feasibility_only, mission_mode=resolved_mode)
    _emit_progress(3, 3, f"脉冲规划完成（{len(result.burns)} 次变轨）")
    out = design_maneuver_result_to_payload(result)
    out["mission_mode"] = resolved_mode
    return out


def _compute_vnc_thrust_vector(r_km: np.ndarray, v_km_s: np.ndarray, yaw_deg: float) -> list[float]:
    from smart.services.thrust_direction import local_horizontal_yaw_direction

    r_vec = np.asarray(r_km, dtype=float)
    v_vec = np.asarray(v_km_s, dtype=float)
    u_eci = local_horizontal_yaw_direction(r_vec, yaw_deg)
    u_norm = float(np.linalg.norm(u_eci))
    if u_norm <= 1e-12:
        return [1.0, 0.0, 0.0]
    u_eci = u_eci / u_norm

    v_norm = float(np.linalg.norm(v_vec))
    if v_norm <= 1e-12:
        return [1.0, 0.0, 0.0]
    v_hat = v_vec / v_norm
    h_vec = np.cross(r_vec, v_vec)
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm <= 1e-12:
        return [1.0, 0.0, 0.0]
    n_hat = h_vec / h_norm
    c_hat = np.cross(v_hat, n_hat)
    c_hat = c_hat / max(1e-12, float(np.linalg.norm(c_hat)))

    vec = np.asarray(
        [
            float(np.dot(u_eci, v_hat)),
            float(np.dot(u_eci, n_hat)),
            float(np.dot(u_eci, c_hat)),
        ],
        dtype=float,
    )
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm <= 1e-12:
        return [1.0, 0.0, 0.0]
    vec = vec / vec_norm
    return [float(vec[0]), float(vec[1]), float(vec[2])]


def _build_astrogator_burn_descriptors(
    opt_result: ContinuousThrustOptimizationResult,
    config: dict[str, Any],
    strategy_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = opt_result.orbit_history_rows
    elapsed_arr = np.asarray([float(row["elapsed_time_s"]) for row in rows], dtype=float) if rows else np.zeros(0)
    maneuvers_by_idx = {int(m["maneuver_index"]): m for m in strategy_payload.get("maneuvers", [])}

    initial = config["initial"]
    engine = config["engine"]
    t0_epoch_utc = format_utc(initial["t0_epoch"])
    gmst_deg = math.degrees(greenwich_angle_at_utc(t0_epoch_utc))
    raan_deg = (float(initial["lon_node_deg"]) + gmst_deg) % 360.0

    descriptors: list[dict[str, Any]] = []
    prev_end_s = 0.0
    for param in sorted(opt_result.parameters, key=lambda p: p.maneuver_index):
        idx = int(param.maneuver_index)
        start_s = float(param.burn_start_min) * 60.0
        settle_s = float(param.settle_duration_min) * 60.0
        main_s = float(param.orbit_control_duration_min) * 60.0
        cutoff_s = float(param.cutoff_min) * 60.0
        coast_s = max(0.0, start_s - prev_end_s)
        mid_s = 0.5 * (start_s + settle_s + cutoff_s)
        burn_states = opt_result.burn_states if isinstance(opt_result.burn_states, dict) else {}
        cached_state = burn_states.get(idx)

        if isinstance(cached_state, dict) and "r_mid" in cached_state and "v_mid" in cached_state:
            r_km = np.asarray(cached_state["r_mid"], dtype=float)
            v_km_s = np.asarray(cached_state["v_mid"], dtype=float)
            vnc_vec = _compute_vnc_thrust_vector(r_km, v_km_s, float(param.yaw_angle_deg))
        elif elapsed_arr.size > 0:
            nearest_idx = int(np.argmin(np.abs(elapsed_arr - mid_s)))
            row = rows[nearest_idx]
            r_km = np.asarray(
                [float(row["position_x_m"]), float(row["position_y_m"]), float(row["position_z_m"])],
                dtype=float,
            ) / 1000.0
            v_km_s = np.asarray(
                [float(row["velocity_x_m_s"]), float(row["velocity_y_m_s"]), float(row["velocity_z_m_s"])],
                dtype=float,
            ) / 1000.0
            vnc_vec = _compute_vnc_thrust_vector(r_km, v_km_s, float(param.yaw_angle_deg))
        else:
            yaw_rad = math.radians(float(param.yaw_angle_deg))
            vnc_vec = [math.cos(yaw_rad), math.sin(yaw_rad), 0.0]

        m_info = maneuvers_by_idx.get(idx, {})
        att_eff = float(engine.get("attitude_control_efficiency", 0.0))
        effective_main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + att_eff))

        descriptors.append(
            {
                "maneuver_index": idx,
                "position_label": param.position_label,
                "coast_duration_s": coast_s,
                "burn_start_elapsed_s": start_s,
                "settle_duration_s": settle_s,
                "main_burn_duration_s": main_s,
                "cutoff_elapsed_s": cutoff_s,
                "yaw_angle_deg": float(param.yaw_angle_deg),
                "delta_deg": float(m_info.get("delta_deg", 0.0)),
                "dv_direction": int(m_info.get("dv_direction", 1)),
                "main_thrust_n": float(engine["F_main_N"]),
                "main_isp_s": float(engine["Isp_main_s"]),
                "effective_main_isp_s": effective_main_isp_s,
                "settle_thrust_n": float(engine["F_set_N"]),
                "settle_isp_s": float(engine["Isp_set_s"]),
                "vnc_thrust_vector": vnc_vec,
                "initial_raan_deg": raan_deg,
                "post_a_km": float(param.post_a_km),
                "post_e": float(param.post_e),
                "post_i_deg": float(param.post_i_deg),
                "cutoff_longitude_deg_e": float(param.cutoff_longitude_deg_e),
                "post_mass_kg": float(param.post_mass_kg),
            }
        )
        prev_end_s = cutoff_s

    return descriptors


def _handle_maneuver_optimize(payload: dict[str, Any]) -> dict[str, Any]:
    from smart.services.stk_ephemeris import derive_stk_time_bounds, write_stk_ephemeris

    out_dir = Path(payload.get("output_dir") or tempfile.mkdtemp(prefix="smart_stk_")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sat_name = str(payload.get("satellite_name") or "SMART_Sat").strip() or "SMART_Sat"
    export_xlsx = bool(payload.get("export_xlsx", False))

    q_sequence = payload.get("q_sequence")
    optimize_mode = str(payload.get("optimize_mode") or "auto")
    max_candidates = payload.get("max_candidates")
    mission_mode = payload.get("mission_mode")

    base_plan = None
    if payload.get("plan_result"):
        _emit_progress(1, 5, "正在载入脉冲规划结果...")
        base_plan = design_maneuver_result_from_payload(payload["plan_result"])
        config = (
            normalize_design_maneuver_strategy_payload(payload["config"])
            if payload.get("config")
            else normalize_design_maneuver_strategy_payload(base_plan.config)
        )
    else:
        config = normalize_design_maneuver_strategy_payload(payload.get("config"))

    config = apply_mission_mode_override(config, mission_mode)
    resolved_mode = resolve_mission_mode(config, mission_mode=mission_mode)
    _emit_progress(2, 5, f"正在执行连续推力变轨策略优化（{resolved_mode}）...")
    plan_result, opt_result = optimize_continuous_thrust_strategy(
        config,
        q_sequence=q_sequence,
        plan_result=base_plan,
        optimize_mode=optimize_mode,
        max_candidates=max_candidates,
        mission_mode=resolved_mode,
        progress_callback=_emit_progress,
    )
    config = normalize_design_maneuver_strategy_payload(plan_result.config)

    _emit_progress(4, 5, "正在导出轨迹历史、策略配置与 STK .e 星历...")
    orbit_csv_path = export_continuous_thrust_orbit_history_csv(opt_result, out_dir / "full_orbit_history.csv")
    strategy_payload = continuous_thrust_result_to_maneuver_strategy_payload(opt_result, config)
    strategy_json_path = out_dir / "maneuver_strategy.json"
    strategy_json_path.write_text(json.dumps(strategy_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    scenario_epoch_utc = format_utc(config["initial"]["t0_epoch"])
    ephemeris_meta = write_stk_ephemeris(
        opt_result.orbit_history_rows,
        out_dir / f"{sat_name}_orbit.e",
        scenario_epoch_utc=scenario_epoch_utc,
    )
    stk_start, stk_stop = derive_stk_time_bounds(
        opt_result.orbit_history_rows,
        scenario_epoch_utc=ephemeris_meta.scenario_epoch_utc,
    )

    xlsx_path_str = ""
    if export_xlsx:
        xlsx_path = export_continuous_thrust_maneuver_strategy_xlsx(
            opt_result,
            config,
            out_dir / f"{sat_name}_maneuver_strategy.xlsx",
        )
        xlsx_path_str = str(xlsx_path)

    astrogator_burns = _build_astrogator_burn_descriptors(opt_result, config, strategy_payload)
    gmst_deg = math.degrees(greenwich_angle_at_utc(scenario_epoch_utc))
    initial = config["initial"]
    initial_raan_deg = (float(initial["lon_node_deg"]) + gmst_deg) % 360.0

    _emit_progress(5, 5, "连续推力优化与文件导出完成")
    return {
        "plan_result": design_maneuver_result_to_payload(plan_result),
        "continuous_result": continuous_thrust_result_to_payload(opt_result),
        "selected_q_sequence": [int(v) for v in opt_result.selected_q_sequence],
        "optimization_scope": str(opt_result.optimization_scope),
        "q_sequence_evaluations": [dict(item) for item in opt_result.q_sequence_evaluations],
        "mission_mode": str(opt_result.mission_mode or resolved_mode),
        "maneuver_strategy": strategy_payload,
        "initial_raan_deg": initial_raan_deg,
        "astrogator_burns": astrogator_burns,
        "artifacts": {
            "output_dir": str(out_dir),
            "orbit_history_csv": str(orbit_csv_path),
            "maneuver_strategy_json": str(strategy_json_path),
            "ephemeris_path": str(ephemeris_meta.output_path),
            "xlsx_path": xlsx_path_str,
            "scenario_epoch_utc": ephemeris_meta.scenario_epoch_utc,
            "stk_start_time": stk_start,
            "stk_stop_time": stk_stop,
            "sample_count": ephemeris_meta.sample_count,
        },
    }


def _to_bj_str(utc_value: Any, fmt: str = "%Y-%m-%d %H:%M") -> str:
    if not utc_value:
        return ""
    return parse_utc(str(utc_value)).astimezone(BEIJING_TZ).strftime(fmt)


def _merge_gantt_rows(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not samples:
        return []

    parsed_epochs = [parse_utc(str(item["launch_utc"])) for item in samples]
    if len(parsed_epochs) >= 2:
        diffs = [
            (parsed_epochs[i + 1] - parsed_epochs[i]).total_seconds()
            for i in range(len(parsed_epochs) - 1)
            if (parsed_epochs[i + 1] - parsed_epochs[i]).total_seconds() > 0
        ]
        step_s = min(diffs) if diffs else 600.0
    else:
        step_s = 600.0

    constraint_names: list[str] = []
    seen_names: set[str] = set()
    for sample in samples:
        raw_crs = sample.get("constraint_results") or []
        if isinstance(raw_crs, str):
            raw_crs = json.loads(raw_crs) if raw_crs.strip() else []
        for entry in raw_crs:
            if not isinstance(entry, dict) or not entry.get("enabled", True):
                continue
            cname = str(entry.get("name") or "").strip()
            if cname and cname not in seen_names:
                seen_names.add(cname)
                constraint_names.append(cname)

    rows: list[dict[str, Any]] = []

    def _collect_segments(label: str, status: str, predicate: Any) -> dict[str, Any]:
        segs: list[dict[str, Any]] = []
        run_start = None
        run_last = None
        for idx, sample in enumerate(samples):
            passed = bool(predicate(sample))
            ep = parsed_epochs[idx]
            if passed:
                if run_start is None:
                    run_start = ep
                run_last = ep
            elif run_start is not None and run_last is not None:
                run_end = run_last + timedelta(seconds=step_s)
                segs.append(
                    {
                        "start_utc": format_utc(run_start),
                        "end_utc": format_utc(run_end),
                        "start_bj": run_start.astimezone(BEIJING_TZ).strftime("%m-%d %H:%M"),
                        "end_bj": run_end.astimezone(BEIJING_TZ).strftime("%m-%d %H:%M"),
                        "duration_min": round((run_end - run_start).total_seconds() / 60.0, 2),
                    }
                )
                run_start = None
                run_last = None
        if run_start is not None and run_last is not None:
            run_end = run_last + timedelta(seconds=step_s)
            segs.append(
                {
                    "start_utc": format_utc(run_start),
                    "end_utc": format_utc(run_end),
                    "start_bj": run_start.astimezone(BEIJING_TZ).strftime("%m-%d %H:%M"),
                    "end_bj": run_end.astimezone(BEIJING_TZ).strftime("%m-%d %H:%M"),
                    "duration_min": round((run_end - run_start).total_seconds() / 60.0, 2),
                }
            )
        return {"label": label, "status": status, "segments": segs}

    rows.append(_collect_segments("发射窗口计算结果", "window", lambda s: bool(s.get("ok"))))
    for cname in constraint_names:
        def _pred(s: dict[str, Any], target: str = cname) -> bool:
            raw_crs = s.get("constraint_results") or []
            if isinstance(raw_crs, str):
                raw_crs = json.loads(raw_crs) if raw_crs.strip() else []
            for entry in raw_crs:
                if isinstance(entry, dict) and str(entry.get("name") or "").strip() == target:
                    return bool(entry.get("passed"))
            return False

        rows.append(_collect_segments(cname, "pass", _pred))

    return rows


def _handle_launch_window(payload: dict[str, Any]) -> dict[str, Any]:
    from smart.services.launch_window import (
        TrackingAsset,
        compute_launch_windows,
        config_from_payload,
        normalize_launch_window_config,
        tracking_assets_from_config,
    )

    out_dir = Path(payload.get("output_dir") or tempfile.mkdtemp(prefix="smart_lw_")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    orbit_csv = Path(payload["orbit_history_csv"]).expanduser().resolve()
    if not orbit_csv.is_file():
        raise FileNotFoundError(f"Orbit history CSV not found: {orbit_csv}")

    raw_strategy = payload.get("maneuver_strategy")
    if isinstance(raw_strategy, (str, Path)):
        maneuver_strategy = json.loads(Path(raw_strategy).expanduser().read_text(encoding="utf-8"))
    elif isinstance(raw_strategy, dict):
        maneuver_strategy = raw_strategy
    else:
        raise ValueError("maneuver_strategy is required for launch window computation.")

    cfg_dict = normalize_launch_window_config(payload.get("launch_window_config"))
    lw_cfg = config_from_payload(cfg_dict)

    assets: list[TrackingAsset] | None = None
    if isinstance(payload.get("assets"), list) and payload["assets"]:
        assets = [
            TrackingAsset(
                name=str(item["name"]),
                longitude_deg=float(item["longitude_deg"]),
                latitude_deg=float(item["latitude_deg"]),
                altitude_m=float(item.get("altitude_m", 0.0)),
                asset_type=str(item.get("asset_type", "ground")),
            )
            for item in payload["assets"]
        ]
    else:
        assets = tracking_assets_from_config(lw_cfg)

    last_emit = [0.0]

    def _on_progress(done: int, total: int) -> None:
        now = time.monotonic()
        if done == 0 or done >= total or (now - last_emit[0]) >= 0.15:
            last_emit[0] = now
            _emit_progress(done, total, f"发射窗口扫描中：{done} / {total}")

    _emit_progress(0, 100, "正在初始化发射窗口扫描...")
    windows, samples = compute_launch_windows(
        orbit_history_csv=orbit_csv,
        maneuver_strategy=maneuver_strategy,
        config=lw_cfg,
        assets=assets,
        progress_callback=_on_progress,
    )

    samples_csv = out_dir / "launch_window_samples.csv"
    sample_fields = [
        "launch_utc",
        "t0_utc",
        "ok",
        "failure",
        "first_orbit_shadow_min",
        "longest_shadow_min",
        "constraint_results",
    ]
    with samples_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sample_fields)
        writer.writeheader()
        for sample in samples:
            row = {k: sample.get(k, "") for k in sample_fields}
            if not isinstance(row["constraint_results"], str):
                row["constraint_results"] = json.dumps(row["constraint_results"], ensure_ascii=False)
            writer.writerow(row)

    results_csv = out_dir / "launch_window_results.csv"
    window_rows: list[dict[str, Any]] = []
    with results_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        csv_writer = csv.writer(handle)
        csv_writer.writerow(LAUNCH_WINDOW_RESULT_HEADERS)
        for win in windows:
            start_utc = str(win.window_start_utc)
            end_utc = str(win.window_end_utc)
            t0_start_utc = format_utc(parse_utc(start_utc) + timedelta(seconds=float(lw_cfg.rocket_flight_time_s)))
            row_dict = {
                "window_start_utc": start_utc,
                "window_end_utc": end_utc,
                "t0_start_utc": t0_start_utc,
                "window_start_bj": _to_bj_str(start_utc),
                "window_end_bj": _to_bj_str(end_utc),
                "duration_min": round(float(win.duration_min), 3),
                "t0_start_bj": _to_bj_str(t0_start_utc),
                "first_orbit_shadow_min": round(float(win.first_orbit_shadow_min), 3),
                "window_start_longest_shadow_min": round(float(win.window_start_longest_shadow_min), 3),
                "window_end_longest_shadow_min": round(float(win.window_end_longest_shadow_min), 3),
                "window_start_constraint": str(win.window_start_constraint or "--"),
                "window_end_constraint": str(win.window_end_constraint or "--"),
            }
            window_rows.append(row_dict)
            csv_writer.writerow(
                [
                    row_dict["window_start_bj"],
                    row_dict["window_end_bj"],
                    row_dict["duration_min"],
                    row_dict["t0_start_bj"],
                    row_dict["first_orbit_shadow_min"],
                    row_dict["window_start_longest_shadow_min"],
                    row_dict["window_end_longest_shadow_min"],
                    row_dict["window_start_constraint"],
                    row_dict["window_end_constraint"],
                ]
            )

    gantt_rows = _merge_gantt_rows(samples)
    scan_start_utc = samples[0]["launch_utc"] if samples else lw_cfg.start_utc
    scan_end_utc = (
        gantt_rows[0]["segments"][-1]["end_utc"]
        if gantt_rows and gantt_rows[0]["segments"]
        else lw_cfg.end_utc
    )
    if samples:
        last_ep = parse_utc(str(samples[-1]["launch_utc"]))
        if len(samples) >= 2:
            step_s = max(60.0, (parse_utc(str(samples[1]["launch_utc"])) - parse_utc(str(samples[0]["launch_utc"]))).total_seconds())
        else:
            step_s = float(lw_cfg.sample_step_min) * 60.0
        scan_end_utc = format_utc(last_ep + timedelta(seconds=step_s))

    _emit_progress(len(samples), max(1, len(samples)), f"扫描完成：共找到 {len(window_rows)} 个可行发射窗口")
    return {
        "windows": window_rows,
        "gantt_rows": gantt_rows,
        "scan_start_utc": format_utc(scan_start_utc),
        "scan_end_utc": format_utc(scan_end_utc),
        "samples_count": len(samples),
        "samples_csv": str(samples_csv),
        "results_csv": str(results_csv),
        "config_normalized": cfg_dict,
    }


def _handle_export_ephemeris(payload: dict[str, Any]) -> dict[str, Any]:
    from smart.services.launch_window import load_orbit_history_rows
    from smart.services.stk_ephemeris import (
        derive_scenario_epoch_utc,
        derive_stk_time_bounds,
        write_stk_ephemeris,
    )

    orbit_csv = Path(payload["orbit_history_csv"]).expanduser().resolve()
    if not orbit_csv.is_file():
        raise FileNotFoundError(f"Orbit history CSV not found: {orbit_csv}")

    rows = load_orbit_history_rows(orbit_csv)
    for row in rows:
        if "\ufeffelapsed_time_min" in row and "elapsed_time_min" not in row:
            row["elapsed_time_min"] = row.pop("\ufeffelapsed_time_min")
        if "\ufeffelapsed_time_s" in row and "elapsed_time_s" not in row:
            row["elapsed_time_s"] = row.pop("\ufeffelapsed_time_s")
        if "elapsed_time_s" not in row and "elapsed_time_min" in row:
            row["elapsed_time_s"] = float(row["elapsed_time_min"]) * 60.0
    scenario_epoch_utc = (
        format_utc(payload["scenario_epoch_utc"])
        if payload.get("scenario_epoch_utc")
        else derive_scenario_epoch_utc(rows)
    )
    output_path = Path(
        payload.get("output_path")
        or (Path(tempfile.mkdtemp(prefix="smart_ephem_")) / "SMART_Sat_orbit.e")
    ).expanduser().resolve()

    meta = write_stk_ephemeris(rows, output_path, scenario_epoch_utc=scenario_epoch_utc)
    stk_start, stk_stop = derive_stk_time_bounds(rows, scenario_epoch_utc=meta.scenario_epoch_utc)
    return {
        "ephemeris_path": str(meta.output_path),
        "scenario_epoch_utc": meta.scenario_epoch_utc,
        "stk_start_time": stk_start,
        "stk_stop_time": stk_stop,
        "sample_count": meta.sample_count,
    }


def _handle_maneuver_export_xlsx(payload: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(payload.get("output_dir") or tempfile.mkdtemp(prefix="smart_stk_")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sat_name = str(payload.get("satellite_name") or "SMART_Sat").strip() or "SMART_Sat"
    config = normalize_design_maneuver_strategy_payload(payload.get("config"))
    opt_result = continuous_thrust_result_from_payload(payload.get("continuous_result"))
    _emit_progress(1, 2, "正在生成连续推力变轨策略 Excel...")
    xlsx_path = export_continuous_thrust_maneuver_strategy_xlsx(
        opt_result,
        config,
        out_dir / f"{sat_name}_maneuver_strategy.xlsx",
    )
    _emit_progress(2, 2, "Excel 导出完成")
    return {"xlsx_path": str(xlsx_path)}


_HANDLERS = {
    "health": _handle_health,
    "defaults": _handle_defaults,
    "maneuver_q_sequences": _handle_q_sequences,
    "maneuver_plan": _handle_maneuver_plan,
    "maneuver_optimize": _handle_maneuver_optimize,
    "maneuver_export_xlsx": _handle_maneuver_export_xlsx,
    "launch_window": _handle_launch_window,
    "export_ephemeris": _handle_export_ephemeris,
}


def dispatch_request(request: dict[str, Any]) -> dict[str, Any]:
    command = str(request.get("command") or "").strip()
    if command not in _HANDLERS:
        raise ValueError(f"Unsupported engine command: {command!r}")
    payload = request.get("payload") or {}
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")
    return _HANDLERS[command](payload)


def _run_serve_loop() -> int:
    global _ACTIVE_REQUEST_ID
    while True:
        raw_line = sys.stdin.readline()
        if not raw_line:
            return 0
        raw_stripped = raw_line.strip().lstrip("\ufeff").strip()
        if not raw_stripped:
            continue
        _ACTIVE_REQUEST_ID = None
        try:
            request = json.loads(raw_stripped)
            if not isinstance(request, dict):
                raise ValueError("Top-level request must be a JSON object.")
            req_id = request.get("id")
            if req_id is not None:
                _ACTIVE_REQUEST_ID = str(req_id)
            command = str(request.get("command") or "").strip()
            if command == "shutdown":
                _emit({"type": "result", "ok": True, "data": {"shutdown": True}})
                return 0
            data = dispatch_request(request)
            _emit({"type": "result", "ok": True, "data": data})
        except Exception as exc:
            _emit(
                {
                    "type": "result",
                    "ok": False,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
        finally:
            _ACTIVE_REQUEST_ID = None


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="SMART STK 11.6 calculation engine CLI")
    parser.add_argument("--request-file", type=str, default="", help="Path to UTF-8 JSON request file")
    parser.add_argument("--serve", action="store_true", help="Run persistent NDJSON request loop over stdin/stdout")
    args = parser.parse_args(argv)

    if args.serve:
        return _run_serve_loop()

    try:
        if args.request_file:
            raw = Path(args.request_file).read_text(encoding="utf-8")
        else:
            raw = sys.stdin.read()
        if not raw.strip():
            raise ValueError("Empty JSON request.")
        request = json.loads(raw)
        if not isinstance(request, dict):
            raise ValueError("Top-level request must be a JSON object.")
        data = dispatch_request(request)
        _emit({"type": "result", "ok": True, "data": data})
        return 0
    except Exception as exc:
        _emit(
            {
                "type": "result",
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
