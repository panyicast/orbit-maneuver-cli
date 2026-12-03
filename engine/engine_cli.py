"""Headless calculation CLI for the SMART STK 11.6 UI Plugin.

All progress and final responses are emitted as UTF-8 NDJSON lines on stdout.
Diagnostic logs go exclusively to stderr so stdout stays machine-parseable.
"""

from __future__ import annotations

import argparse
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
    refine_continuous_thrust_in_hpop,
    replan_after_burn_fault,
    replan_from_mid_mission_state,
    run_maneuver_monte_carlo,
    verify_continuous_thrust_in_hpop,
    verify_hpop_kernels,
)
from smart.services.earth_orientation import format_utc, greenwich_angle_at_utc, parse_utc  # noqa: E402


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

    try:
        verify_hpop_kernels()
        hpop_ready = spice_pkg
    except Exception:
        hpop_ready = False

    preset_dir = _preset_dir()
    return {
        "python_version": sys.version.split()[0],
        "numpy_version": getattr(np, "__version__", "unknown"),
        "scipy_version": getattr(scipy, "__version__", "unknown"),
        "spice_available": spice_pkg,
        "hpop_available": hpop_ready,
        "spice_kernels_found": kernels,
        "spice_kernel_dir": kernel_root,
        "frozen": is_frozen(),
        "app_dir": str(app_dir()),
        "cwd": os.getcwd(),
        "presets_available": preset_dir is not None,
        "presets_dir": str(preset_dir) if preset_dir is not None else "",
    }


def _handle_defaults(_payload: dict[str, Any]) -> dict[str, Any]:
    data: dict[str, Any] = {
        "design_maneuver_strategy": default_design_maneuver_strategy_payload(),
        "f4_preset": None,
    }
    preset_dir = _preset_dir()
    if preset_dir is not None:
        f4: dict[str, Any] = {}
        for key, filename in (
            ("design_maneuver_strategy", "design_maneuver_strategy.json"),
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


def _compute_vnc_thrust_vector(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    yaw_deg: float,
    *,
    attitude_mode: str = "local_horizontal_yaw",
    inertial_unit_j2000: list[float] | None = None,
) -> list[float]:
    from smart.services.thrust_direction import (
        ATTITUDE_MODE_INERTIAL_FIXED,
        ATTITUDE_MODE_VNC_FIXED,
        local_horizontal_yaw_direction,
        normalize_attitude_mode,
    )

    mode = normalize_attitude_mode(attitude_mode)
    if mode == ATTITUDE_MODE_VNC_FIXED:
        yaw_rad = math.radians(float(yaw_deg))
        return [math.cos(yaw_rad), -math.sin(yaw_rad), 0.0]

    r_vec = np.asarray(r_km, dtype=float)
    v_vec = np.asarray(v_km_s, dtype=float)
    if mode == ATTITUDE_MODE_INERTIAL_FIXED and inertial_unit_j2000 is not None and len(inertial_unit_j2000) == 3:
        u_eci = np.asarray(inertial_unit_j2000, dtype=float)
    else:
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

        m_info = maneuvers_by_idx.get(idx, {})
        att_mode = str(m_info.get("direction_mode") or getattr(param, "attitude_mode", "local_horizontal_yaw"))
        u_inertial = m_info.get("inertial_thrust_unit_j2000") or getattr(param, "inertial_thrust_unit_j2000", None)

        if isinstance(cached_state, dict) and "r_mid" in cached_state and "v_mid" in cached_state:
            r_km = np.asarray(cached_state["r_mid"], dtype=float)
            v_km_s = np.asarray(cached_state["v_mid"], dtype=float)
            vnc_vec = _compute_vnc_thrust_vector(
                r_km, v_km_s, float(param.yaw_angle_deg),
                attitude_mode=att_mode, inertial_unit_j2000=u_inertial,
            )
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
            vnc_vec = _compute_vnc_thrust_vector(
                r_km, v_km_s, float(param.yaw_angle_deg),
                attitude_mode=att_mode, inertial_unit_j2000=u_inertial,
            )
        else:
            yaw_rad = math.radians(float(param.yaw_angle_deg))
            vnc_vec = [math.cos(yaw_rad), -math.sin(yaw_rad), 0.0]

        att_eff = float(engine.get("attitude_control_efficiency", 0.0))
        effective_main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + att_eff))

        desc: dict[str, Any] = {
            "maneuver_index": idx,
            "position_label": param.position_label,
            "attitude_mode": att_mode,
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
        if u_inertial is not None:
            desc["inertial_thrust_unit_j2000"] = [float(v) for v in u_inertial]
        descriptors.append(desc)
        prev_end_s = cutoff_s

    return descriptors


def _export_continuous_artifacts(
    opt_result: ContinuousThrustOptimizationResult,
    config: dict[str, Any],
    *,
    out_dir: Path,
    sat_name: str,
    export_xlsx: bool = False,
    file_prefix: str = "",
    coordinate_system: str = "Fixed",
) -> tuple[dict[str, Any], list[dict[str, Any]], float, dict[str, Any]]:
    from smart.services.stk_ephemeris import derive_stk_time_bounds, write_stk_ephemeris

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_name = f"{file_prefix}full_orbit_history.csv"
    json_name = f"{file_prefix}maneuver_strategy.json"
    ephem_name = f"{sat_name}_{file_prefix}orbit.e" if file_prefix else f"{sat_name}_orbit.e"
    xlsx_name = f"{sat_name}_{file_prefix}maneuver_strategy.xlsx" if file_prefix else f"{sat_name}_maneuver_strategy.xlsx"

    orbit_csv_path = export_continuous_thrust_orbit_history_csv(opt_result, out_dir / csv_name)
    strategy_payload = continuous_thrust_result_to_maneuver_strategy_payload(opt_result, config)
    strategy_json_path = out_dir / json_name
    strategy_json_path.write_text(json.dumps(strategy_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    scenario_epoch_utc = format_utc(config["initial"]["t0_epoch"])
    ephemeris_meta = write_stk_ephemeris(
        opt_result.orbit_history_rows,
        out_dir / ephem_name,
        scenario_epoch_utc=scenario_epoch_utc,
        coordinate_system=coordinate_system,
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
            out_dir / xlsx_name,
        )
        xlsx_path_str = str(xlsx_path)

    astrogator_burns = _build_astrogator_burn_descriptors(opt_result, config, strategy_payload)
    gmst_deg = math.degrees(greenwich_angle_at_utc(scenario_epoch_utc))
    initial = config["initial"]
    initial_raan_deg = (float(initial["lon_node_deg"]) + gmst_deg) % 360.0

    artifacts = {
        "output_dir": str(out_dir),
        "orbit_history_csv": str(orbit_csv_path),
        "maneuver_strategy_json": str(strategy_json_path),
        "ephemeris_path": str(ephemeris_meta.output_path),
        "coordinate_system": ephemeris_meta.coordinate_system,
        "xlsx_path": xlsx_path_str,
        "scenario_epoch_utc": ephemeris_meta.scenario_epoch_utc,
        "stk_start_time": stk_start,
        "stk_stop_time": stk_stop,
        "sample_count": ephemeris_meta.sample_count,
    }
    return strategy_payload, astrogator_burns, initial_raan_deg, artifacts


def _handle_maneuver_optimize(payload: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(payload.get("output_dir") or tempfile.mkdtemp(prefix="smart_stk_")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sat_name = str(payload.get("satellite_name") or "SMART_Sat").strip() or "SMART_Sat"
    export_xlsx = bool(payload.get("export_xlsx", False))
    coordinate_system = str(payload.get("coordinate_system") or "Fixed")

    q_sequence = payload.get("q_sequence")
    optimize_mode = str(payload.get("optimize_mode") or "auto")
    max_candidates = payload.get("max_candidates")
    mission_mode = payload.get("mission_mode")
    hpop_mode = str(payload.get("hpop_mode") or "none").strip().lower()
    if hpop_mode not in ("none", "", "verify", "refine"):
        raise ValueError(f"Unsupported hpop_mode: {hpop_mode!r} (expected 'none', 'verify', or 'refine').")
    hpop_config = payload.get("hpop_config")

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
    strategy_payload, astrogator_burns, initial_raan_deg, artifacts = _export_continuous_artifacts(
        opt_result,
        config,
        out_dir=out_dir,
        sat_name=sat_name,
        export_xlsx=export_xlsx,
        file_prefix="",
        coordinate_system=coordinate_system,
    )

    response: dict[str, Any] = {
        "plan_result": design_maneuver_result_to_payload(plan_result),
        "continuous_result": continuous_thrust_result_to_payload(opt_result),
        "selected_q_sequence": [int(v) for v in opt_result.selected_q_sequence],
        "optimization_scope": str(opt_result.optimization_scope),
        "q_sequence_evaluations": [dict(item) for item in opt_result.q_sequence_evaluations],
        "mission_mode": str(opt_result.mission_mode or resolved_mode),
        "maneuver_strategy": strategy_payload,
        "initial_raan_deg": initial_raan_deg,
        "astrogator_burns": astrogator_burns,
        "artifacts": artifacts,
    }

    if hpop_mode == "verify":
        ver = verify_continuous_thrust_in_hpop(
            config,
            opt_result,
            hpop_config=hpop_config,
            include_orbit_history=True,
            mission_mode=str(opt_result.mission_mode or resolved_mode),
            progress_callback=_emit_progress,
        )
        hpop_res = ver["hpop_result"]
        hpop_strat, hpop_astro, _, hpop_artifacts = _export_continuous_artifacts(
            hpop_res,
            config,
            out_dir=out_dir,
            sat_name=sat_name,
            export_xlsx=export_xlsx,
            file_prefix="hpop_",
            coordinate_system=coordinate_system,
        )
        response["hpop"] = {
            "mode": "verify",
            "hpop_config": ver["hpop_config"],
            "continuous_result": continuous_thrust_result_to_payload(hpop_res),
            "comparison": ver["comparison"],
            "maneuver_strategy": hpop_strat,
            "astrogator_burns": hpop_astro,
            "artifacts": hpop_artifacts,
        }
    elif hpop_mode == "refine":
        ref = refine_continuous_thrust_in_hpop(
            config,
            opt_result,
            hpop_config=hpop_config,
            include_orbit_history=True,
            mission_mode=str(opt_result.mission_mode or resolved_mode),
            progress_callback=_emit_progress,
        )
        hpop_res = ref["hpop_result"]
        hpop_strat, hpop_astro, _, hpop_artifacts = _export_continuous_artifacts(
            hpop_res,
            config,
            out_dir=out_dir,
            sat_name=sat_name,
            export_xlsx=export_xlsx,
            file_prefix="hpop_",
            coordinate_system=coordinate_system,
        )
        response["hpop"] = {
            "mode": "refine",
            "hpop_config": ref["hpop_config"],
            "continuous_result": continuous_thrust_result_to_payload(hpop_res),
            "before_continuous_result": continuous_thrust_result_to_payload(ref["before_hpop_result"]),
            "before_comparison": ref["before_comparison"],
            "after_comparison": ref["after_comparison"],
            "maneuver_strategy": hpop_strat,
            "astrogator_burns": hpop_astro,
            "artifacts": hpop_artifacts,
        }

    _emit_progress(5, 5, "连续推力优化与文件导出完成")
    return response


def _handle_maneuver_hpop_verify(payload: dict[str, Any]) -> dict[str, Any]:
    config = normalize_design_maneuver_strategy_payload(payload.get("config"))
    mission_mode = payload.get("mission_mode")
    if mission_mode not in (None, ""):
        config = apply_mission_mode_override(config, mission_mode)
    opt_result = continuous_thrust_result_from_payload(payload.get("continuous_result"))
    resolved_mode = (
        resolve_mission_mode(config, mission_mode=mission_mode)
        if mission_mode not in (None, "")
        else (opt_result.mission_mode or resolve_mission_mode(config))
    )
    export_artifacts = bool(payload.get("export_artifacts", payload.get("output_dir") is not None))
    include_orbit_history = bool(payload.get("include_orbit_history", True if export_artifacts else True))
    hpop_config = payload.get("hpop_config")

    ver = verify_continuous_thrust_in_hpop(
        config,
        opt_result,
        hpop_config=hpop_config,
        include_orbit_history=include_orbit_history,
        mission_mode=resolved_mode,
        progress_callback=_emit_progress,
    )
    hpop_res = ver["hpop_result"]
    strategy_payload = continuous_thrust_result_to_maneuver_strategy_payload(hpop_res, config)
    astrogator_burns = _build_astrogator_burn_descriptors(hpop_res, config, strategy_payload)
    artifacts: dict[str, Any] = {}
    if export_artifacts:
        out_dir = Path(payload.get("output_dir") or tempfile.mkdtemp(prefix="smart_hpop_")).expanduser().resolve()
        sat_name = str(payload.get("satellite_name") or "SMART_Sat").strip() or "SMART_Sat"
        export_xlsx = bool(payload.get("export_xlsx", False))
        coordinate_system = str(payload.get("coordinate_system") or "Fixed")
        strategy_payload, astrogator_burns, _, artifacts = _export_continuous_artifacts(
            hpop_res,
            config,
            out_dir=out_dir,
            sat_name=sat_name,
            export_xlsx=export_xlsx,
            file_prefix="hpop_",
            coordinate_system=coordinate_system,
        )

    return {
        "continuous_result": continuous_thrust_result_to_payload(hpop_res),
        "comparison": ver["comparison"],
        "hpop_config": ver["hpop_config"],
        "mission_mode": ver["mission_mode"],
        "maneuver_strategy": strategy_payload,
        "astrogator_burns": astrogator_burns,
        "artifacts": artifacts,
    }


def _handle_maneuver_hpop_refine(payload: dict[str, Any]) -> dict[str, Any]:
    config = normalize_design_maneuver_strategy_payload(payload.get("config"))
    mission_mode = payload.get("mission_mode")
    if mission_mode not in (None, ""):
        config = apply_mission_mode_override(config, mission_mode)
    opt_result = continuous_thrust_result_from_payload(payload.get("continuous_result"))
    resolved_mode = (
        resolve_mission_mode(config, mission_mode=mission_mode)
        if mission_mode not in (None, "")
        else (opt_result.mission_mode or resolve_mission_mode(config))
    )
    export_artifacts = bool(payload.get("export_artifacts", payload.get("output_dir") is not None))
    include_orbit_history = bool(payload.get("include_orbit_history", True))
    hpop_config = payload.get("hpop_config")

    ref = refine_continuous_thrust_in_hpop(
        config,
        opt_result,
        hpop_config=hpop_config,
        include_orbit_history=include_orbit_history,
        mission_mode=resolved_mode,
        progress_callback=_emit_progress,
    )
    hpop_res = ref["hpop_result"]
    strategy_payload = continuous_thrust_result_to_maneuver_strategy_payload(hpop_res, config)
    astrogator_burns = _build_astrogator_burn_descriptors(hpop_res, config, strategy_payload)
    artifacts: dict[str, Any] = {}
    if export_artifacts:
        out_dir = Path(payload.get("output_dir") or tempfile.mkdtemp(prefix="smart_hpop_")).expanduser().resolve()
        sat_name = str(payload.get("satellite_name") or "SMART_Sat").strip() or "SMART_Sat"
        export_xlsx = bool(payload.get("export_xlsx", False))
        coordinate_system = str(payload.get("coordinate_system") or "Fixed")
        strategy_payload, astrogator_burns, _, artifacts = _export_continuous_artifacts(
            hpop_res,
            config,
            out_dir=out_dir,
            sat_name=sat_name,
            export_xlsx=export_xlsx,
            file_prefix="hpop_",
            coordinate_system=coordinate_system,
        )

    return {
        "continuous_result": continuous_thrust_result_to_payload(hpop_res),
        "before_continuous_result": continuous_thrust_result_to_payload(ref["before_hpop_result"]),
        "before_comparison": ref["before_comparison"],
        "after_comparison": ref["after_comparison"],
        "hpop_config": ref["hpop_config"],
        "mission_mode": ref["mission_mode"],
        "maneuver_strategy": strategy_payload,
        "astrogator_burns": astrogator_burns,
        "artifacts": artifacts,
    }


def _handle_export_ephemeris(payload: dict[str, Any]) -> dict[str, Any]:
    from smart.services.stk_ephemeris import (
        derive_scenario_epoch_utc,
        derive_stk_time_bounds,
        load_orbit_history_rows,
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

    coordinate_system = str(payload.get("coordinate_system") or "Fixed")
    meta = write_stk_ephemeris(
        rows,
        output_path,
        scenario_epoch_utc=scenario_epoch_utc,
        coordinate_system=coordinate_system,
    )
    stk_start, stk_stop = derive_stk_time_bounds(rows, scenario_epoch_utc=meta.scenario_epoch_utc)
    return {
        "ephemeris_path": str(meta.output_path),
        "coordinate_system": meta.coordinate_system,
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


def _handle_maneuver_replan(payload: dict[str, Any]) -> dict[str, Any]:
    config = normalize_design_maneuver_strategy_payload(payload.get("config"))
    hpop_mode = str(payload.get("hpop_mode") or "none").strip().lower()
    if hpop_mode not in ("none", "", "verify", "refine"):
        raise ValueError(f"Unsupported hpop_mode: {hpop_mode!r} (expected 'none', 'verify', or 'refine').")
    hpop_config = payload.get("hpop_config")
    remaining_burn_count = payload.get("remaining_burn_count", "auto")
    mission_mode = payload.get("mission_mode")
    max_candidates = int(payload.get("max_candidates", 6))
    coordinate_system = str(payload.get("coordinate_system") or "Fixed")
    replan_planning_window = payload.get("replan_planning_window_degE")
    remaining_per_burn_windows = payload.get("remaining_per_burn_windows_degE")

    if isinstance(payload.get("fault"), dict) and payload.get("continuous_result") is not None:
        baseline_res = continuous_thrust_result_from_payload(payload.get("continuous_result"))
        dynamics = str(payload.get("dynamics") or "hpop")
        raw = replan_after_burn_fault(
            config,
            baseline_res,
            payload["fault"],
            dynamics=dynamics,
            hpop_mode=hpop_mode or "refine",
            hpop_config=hpop_config,
            remaining_burn_count=remaining_burn_count,
            mission_mode=mission_mode,
            max_candidates=max_candidates,
            replan_planning_window_degE=replan_planning_window,
            remaining_per_burn_windows_degE=remaining_per_burn_windows,
            progress_callback=_emit_progress,
        )
    elif isinstance(payload.get("current_state"), dict):
        raw = replan_from_mid_mission_state(
            config,
            payload["current_state"],
            t_current_utc=payload.get("t_current_utc"),
            remaining_mass_kg=payload.get("remaining_mass_kg"),
            completed_burn_count=int(payload.get("completed_burn_count", 0)),
            remaining_burn_count=remaining_burn_count,
            mission_mode=mission_mode,
            q_sequence=payload.get("q_sequence"),
            hpop_mode=hpop_mode,
            hpop_config=hpop_config,
            max_candidates=max_candidates,
            replan_planning_window_degE=replan_planning_window,
            remaining_per_burn_windows_degE=remaining_per_burn_windows,
            progress_callback=_emit_progress,
        )
    else:
        raise ValueError(
            "maneuver_replan requires either ('fault' + 'continuous_result') or 'current_state'."
        )

    replan_cfg = raw["replan_config"]
    opt_res = raw["continuous_result"]
    plan_res = raw["plan_result"]
    export_artifacts = bool(payload.get("export_artifacts", payload.get("output_dir") is not None))
    out_dir = Path(payload.get("output_dir") or tempfile.mkdtemp(prefix="smart_replan_")).expanduser().resolve() if export_artifacts else None
    sat_name = str(payload.get("satellite_name") or "SMART_Replan").strip() or "SMART_Replan"
    export_xlsx = bool(payload.get("export_xlsx", False))

    strategy_payload = continuous_thrust_result_to_maneuver_strategy_payload(opt_res, replan_cfg)
    astrogator_burns = _build_astrogator_burn_descriptors(opt_res, replan_cfg, strategy_payload)
    artifacts: dict[str, Any] = {}
    if out_dir is not None:
        strategy_payload, astrogator_burns, _, artifacts = _export_continuous_artifacts(
            opt_res,
            replan_cfg,
            out_dir=out_dir,
            sat_name=sat_name,
            export_xlsx=export_xlsx,
            file_prefix="replan_",
            coordinate_system=coordinate_system,
        )

    response: dict[str, Any] = {
        "mission_mode": raw["mission_mode"],
        "completed_burn_count": raw["completed_burn_count"],
        "remaining_burn_count": raw["remaining_burn_count"],
        "arrival_utc": raw["arrival_utc"],
        "current_state_diagnostics": raw["current_state_diagnostics"],
        "attempts": raw["attempts"],
        "replan_config": replan_cfg,
        "plan_result": design_maneuver_result_to_payload(plan_res),
        "continuous_result": continuous_thrust_result_to_payload(opt_res),
        "maneuver_strategy": strategy_payload,
        "astrogator_burns": astrogator_burns,
        "artifacts": artifacts,
    }
    if "fault_diagnostics" in raw:
        response["fault_diagnostics"] = raw["fault_diagnostics"]
    if "baseline_vs_replan" in raw:
        response["baseline_vs_replan"] = raw["baseline_vs_replan"]

    if raw.get("hpop") is not None:
        hp_raw = raw["hpop"]
        hp_res = hp_raw["hpop_result"]
        hp_strat = continuous_thrust_result_to_maneuver_strategy_payload(hp_res, replan_cfg)
        hp_astro = _build_astrogator_burn_descriptors(hp_res, replan_cfg, hp_strat)
        hp_artifacts: dict[str, Any] = {}
        if out_dir is not None:
            hp_strat, hp_astro, _, hp_artifacts = _export_continuous_artifacts(
                hp_res,
                replan_cfg,
                out_dir=out_dir,
                sat_name=sat_name,
                export_xlsx=export_xlsx,
                file_prefix="replan_hpop_",
                coordinate_system=coordinate_system,
            )
        hp_block: dict[str, Any] = {
            "mode": hpop_mode,
            "hpop_config": hp_raw["hpop_config"],
            "continuous_result": continuous_thrust_result_to_payload(hp_res),
            "maneuver_strategy": hp_strat,
            "astrogator_burns": hp_astro,
            "artifacts": hp_artifacts,
        }
        if "comparison" in hp_raw:
            hp_block["comparison"] = hp_raw["comparison"]
        if "before_comparison" in hp_raw:
            hp_block["before_comparison"] = hp_raw["before_comparison"]
        if "after_comparison" in hp_raw:
            hp_block["after_comparison"] = hp_raw["after_comparison"]
        response["hpop"] = hp_block

    return response


def _handle_maneuver_monte_carlo(payload: dict[str, Any]) -> dict[str, Any]:
    config = normalize_design_maneuver_strategy_payload(payload.get("config"))
    mission_mode_arg = payload.get("mission_mode")
    raw_cont = payload.get("continuous_result")
    if isinstance(raw_cont, dict) and raw_cont:
        cont_res = continuous_thrust_result_from_payload(raw_cont)
    elif isinstance(payload.get("continuous_result_json"), str) and str(payload.get("continuous_result_json")).strip():
        raw_path = Path(str(payload["continuous_result_json"])).expanduser().resolve()
        raw_loaded = json.loads(raw_path.read_text(encoding="utf-8"))
        if isinstance(raw_loaded, dict) and "continuous_result" in raw_loaded:
            raw_loaded = raw_loaded["continuous_result"]
        cont_res = continuous_thrust_result_from_payload(raw_loaded)
    else:
        raise ValueError("maneuver_monte_carlo requires 'continuous_result' payload (or 'continuous_result_json').")

    output_dir = Path(str(payload["output_dir"])).expanduser().resolve() if payload.get("output_dir") not in (None, "") else None
    export_csv = payload.get("export_csv")
    if export_csv is not None:
        export_csv = bool(export_csv)

    return run_maneuver_monte_carlo(
        config,
        cont_res,
        num_samples=int(payload.get("num_samples", 50)),
        dynamics=str(payload.get("dynamics") or "hpop"),
        guidance_mode=str(payload.get("guidance_mode") or "open_loop"),
        dispersions=payload.get("dispersions") if isinstance(payload.get("dispersions"), dict) else None,
        seed=int(payload.get("seed", 42)),
        workers=int(payload["workers"]) if payload.get("workers") not in (None, "") else None,
        hpop_config=payload.get("hpop_config") if isinstance(payload.get("hpop_config"), dict) else None,
        mission_mode=str(mission_mode_arg) if mission_mode_arg not in (None, "") else None,
        output_dir=output_dir,
        export_csv=export_csv,
        include_samples=bool(payload.get("include_samples", True)),
        progress_callback=_emit_progress,
    )


_HANDLERS = {
    "health": _handle_health,
    "defaults": _handle_defaults,
    "maneuver_q_sequences": _handle_q_sequences,
    "maneuver_plan": _handle_maneuver_plan,
    "maneuver_optimize": _handle_maneuver_optimize,
    "maneuver_hpop_verify": _handle_maneuver_hpop_verify,
    "maneuver_hpop_refine": _handle_maneuver_hpop_refine,
    "maneuver_replan": _handle_maneuver_replan,
    "maneuver_monte_carlo": _handle_maneuver_monte_carlo,
    "maneuver_export_xlsx": _handle_maneuver_export_xlsx,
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
