"""In-orbit contingency replanning and mid-mission state continuation.

Provides two layers:
  1. ``replan_from_mid_mission_state``: accepts any of the 4 Phase-1 initial-state
     formats (Keplerian / J2000 / ECEF / TLE), auto-classifies supersync vs standard
     transfer, auto-estimates required remaining burn count (including +1 recovery burn),
     optimizes remaining burns via the generic N-burn engine, and optionally refines in HPOP.
  2. ``replan_after_burn_fault``: simulates a burn fault on a baseline continuous-thrust
     plan (``early_cutoff``, ``thrust_degradation``, ``missed_burn``) under HPOP or J2,
     diagnoses the post-fault orbit, and calls ``replan_from_mid_mission_state`` to produce
     a full recovery plan with baseline-vs-recovery comparison metrics.
"""

from __future__ import annotations

import copy
from datetime import timedelta
import math
from typing import Any, Callable

import numpy as np

from smart.services.earth_orientation import format_utc, parse_utc
from smart.services.thrust_direction import (
    ATTITUDE_MODE_INERTIAL_FIXED,
    local_horizontal_yaw_direction,
    normalize_attitude_mode,
    resolve_burn_attitude_mode,
)
from .config import (
    MISSION_MODE_STANDARD_NA,
    MISSION_MODE_SUPERSYNC_NA1P,
    _classify_orbit,
    normalize_design_maneuver_strategy_payload,
)
from .constants import G0_M_S2
from .hpop_force_model import ensure_hpop_spice_loaded, normalize_hpop_config, utc_to_et
from .hpop_verifier import (
    _hpop_propagate_coast,
    _hpop_rk4_low_thrust_step,
    _unpack_hpop_params,
    refine_continuous_thrust_in_hpop,
    verify_continuous_thrust_in_hpop,
)
from .initial_state import resolve_initial_state
from .low_thrust import _resolve_param_attitude, _rk4_low_thrust_scalar_step
from .models import ContinuousThrustManeuverParameter, ContinuousThrustOptimizationResult, DesignManeuverResult
from .propagator import (
    _burn_time_for_delta_v,
    _initial_state_km,
    _propagate_state_to_elapsed,
    _rv_to_coe,
)


def _estimate_remaining_burns(
    cfg: dict[str, Any],
    kep_now: dict[str, float],
    m_now_kg: float,
    *,
    is_supersync: bool,
) -> int:
    """Estimate the minimum number of remaining burns needed to satisfy max_total_burn_time_min."""
    mu = float(cfg["earth"]["mu_km3_s2"])
    a_now = float(kep_now["a_km"])
    e_now = float(kep_now["e"])
    i_now = float(kep_now["i_deg"])
    a_tgt = float(cfg["target"]["a_km"])
    i_tgt = float(cfg["target"]["i_deg"])
    r_a = max(a_now * (1.0 + e_now), a_tgt)

    v_ap_cur = math.sqrt(max(1.0e-9, mu * (2.0 / r_a - 1.0 / max(1.0, a_now))))
    a_trans = 0.5 * (r_a + a_tgt)
    v_ap_tgt = math.sqrt(max(1.0e-9, mu * (2.0 / r_a - 1.0 / max(1.0, a_trans))))
    di_rad = math.radians(abs(i_now - i_tgt))
    dv_ap_mps = math.sqrt(
        max(0.0, v_ap_cur * v_ap_cur + v_ap_tgt * v_ap_tgt - 2.0 * v_ap_cur * v_ap_tgt * math.cos(di_rad))
    ) * 1000.0

    # Account for settling overhead per burn iteratively
    max_dur = float(cfg["burn_limit"]["max_total_burn_time_min"])
    eff_limit = max(12.0, 0.85 * max_dur)
    bt_all = _burn_time_for_delta_v(cfg, m_now_kg, dv_ap_mps)
    total_ap_min = float(bt_all["total_burn_time_min"])
    n_ap = max(2, int(math.ceil(total_ap_min / eff_limit)))
    if is_supersync:
        return max(3, min(8, n_ap + 1))
    return max(2, min(8, n_ap))


def _prepare_replan_config(
    base_config: dict[str, Any],
    current_state: dict[str, Any],
    *,
    t_current_utc: str | None = None,
    remaining_mass_kg: float | None = None,
    thrust_scale_override: float | None = None,
    replan_planning_window_degE: list[float] | tuple[float, float] | None = None,
    remaining_per_burn_windows_degE: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(normalize_design_maneuver_strategy_payload(base_config))
    init_in = copy.deepcopy(current_state) if isinstance(current_state, dict) else {}
    if t_current_utc not in (None, ""):
        init_in["t0_epoch"] = format_utc(str(t_current_utc))
    elif "t_current_utc" in init_in and init_in["t_current_utc"]:
        init_in["t0_epoch"] = format_utc(str(init_in.pop("t_current_utc")))
    if remaining_mass_kg is not None:
        init_in["m0_kg"] = float(remaining_mass_kg)
    elif "remaining_mass_kg" in init_in and init_in["remaining_mass_kg"] is not None:
        init_in["m0_kg"] = float(init_in.pop("remaining_mass_kg"))
    elif "m0_kg" not in init_in:
        init_in["m0_kg"] = float(cfg["initial"]["m0_kg"])

    cfg["initial"] = init_in
    # Clear stale mission-start-specific pins so replanner solves freely from current state
    cfg["apsis"]["pattern_mode"] = "auto"
    cfg["apsis"]["pattern_user"] = ""
    cfg["apsis"]["q_sequence_user"] = []
    cfg["apsis"]["per_burn_apsis_offset_min"] = {}
    cfg["hard_constraint_planner"]["q_AA_user"] = []
    cfg["hard_constraint_planner"]["q_AP_user"] = None
    cfg["hard_constraint_planner"]["fixed_hp_targets_km"] = {}
    cfg["distribution"]["first_post_a_control_km"] = None
    cfg["longitude"]["per_burn_windows_degE"] = {}
    cfg["engine"]["per_burn_attitude_modes"] = {}
    if isinstance(replan_planning_window_degE, (list, tuple)) and len(replan_planning_window_degE) >= 2:
        lo_p = float(replan_planning_window_degE[0])
        hi_p = float(replan_planning_window_degE[1])
        cfg["longitude"]["planning_window_degE"] = [lo_p, hi_p]
        raw_w = cfg["longitude"].get("raw_window_degE", [lo_p, hi_p])
        if isinstance(raw_w, (list, tuple)) and len(raw_w) >= 2 and lo_p <= hi_p and float(raw_w[0]) <= float(raw_w[1]):
            cfg["longitude"]["raw_window_degE"] = [min(float(raw_w[0]), lo_p), max(float(raw_w[1]), hi_p)]
    if isinstance(remaining_per_burn_windows_degE, dict) and remaining_per_burn_windows_degE:
        cfg["longitude"]["per_burn_windows_degE"] = copy.deepcopy(remaining_per_burn_windows_degE)
    if thrust_scale_override is not None:
        scale = max(0.1, float(thrust_scale_override))
        cfg["engine"]["F_main_N"] = float(cfg["engine"]["F_main_N"]) * scale
    return normalize_design_maneuver_strategy_payload(cfg)


def replan_from_mid_mission_state(
    base_config: dict[str, Any],
    current_state: dict[str, Any],
    *,
    t_current_utc: str | None = None,
    remaining_mass_kg: float | None = None,
    completed_burn_count: int = 0,
    remaining_burn_count: int | str = "auto",
    mission_mode: str | None = None,
    q_sequence: list[int] | tuple[int, ...] | str | None = None,
    hpop_mode: str = "none",
    hpop_config: dict[str, Any] | None = None,
    max_candidates: int = 6,
    thrust_scale_override: float | None = None,
    replan_planning_window_degE: list[float] | tuple[float, float] | None = None,
    remaining_per_burn_windows_degE: dict[str, Any] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Replan remaining maneuvers from an arbitrary measured mid-mission state (all 4 input formats)."""
    from smart.services.design_continuous_thrust_optimizer import optimize_continuous_thrust_strategy

    if progress_callback is not None:
        progress_callback(1, 5, "正在解析当前实测轨道状态并评估剩余 ΔV...")

    cfg = _prepare_replan_config(
        base_config,
        current_state,
        t_current_utc=t_current_utc,
        remaining_mass_kg=remaining_mass_kg,
        thrust_scale_override=thrust_scale_override,
        replan_planning_window_degE=replan_planning_window_degE,
        remaining_per_burn_windows_degE=remaining_per_burn_windows_degE,
    )
    r_now, v_now, kep_now, state_meta = resolve_initial_state(cfg)
    m_now = float(cfg["initial"]["m0_kg"])
    t_now_utc = format_utc(str(cfg["initial"]["t0_epoch"]))

    r_a_now = float(kep_now["a_km"]) * (1.0 + float(kep_now["e"]))
    a_target = float(cfg["target"]["a_km"])
    orbit_type = _classify_orbit(cfg, r_a_now, a_target)

    if mission_mode in (MISSION_MODE_SUPERSYNC_NA1P, MISSION_MODE_STANDARD_NA):
        resolved_mode = str(mission_mode)
    elif mission_mode in ("supersync_5burn", "supersync", "supersynchronous"):
        resolved_mode = MISSION_MODE_SUPERSYNC_NA1P
    elif mission_mode in ("standard_4burn", "standard", "standard_transfer"):
        resolved_mode = MISSION_MODE_STANDARD_NA
    else:
        resolved_mode = (
            MISSION_MODE_SUPERSYNC_NA1P
            if orbit_type == "supersynchronous_transfer"
            else MISSION_MODE_STANDARD_NA
        )
    is_supersync = resolved_mode == MISSION_MODE_SUPERSYNC_NA1P
    min_n = 3 if is_supersync else 2

    if isinstance(remaining_burn_count, str):
        raw_rc = remaining_burn_count.strip().lower()
        explicit_n = 0 if raw_rc in ("", "auto", "0") else int(float(raw_rc))
    else:
        explicit_n = int(remaining_burn_count or 0)

    if q_sequence not in (None, "", []):
        n_est = explicit_n if explicit_n >= min_n else _estimate_remaining_burns(cfg, kep_now, m_now, is_supersync=is_supersync)
        n_trials = [n_est]
    elif explicit_n >= min_n:
        n_trials = [max(min_n, min(8, explicit_n))]
    else:
        n_est = _estimate_remaining_burns(cfg, kep_now, m_now, is_supersync=is_supersync)
        n_trials = [n_est]
        if n_est + 1 <= 8:
            n_trials.append(n_est + 1)
        if n_est - 1 >= min_n:
            n_trials.append(n_est - 1)

    best_bundle: tuple[dict[str, Any], DesignManeuverResult, ContinuousThrustOptimizationResult] | None = None
    attempted: list[dict[str, Any]] = []

    for idx_try, n_burns in enumerate(n_trials, start=1):
        if progress_callback is not None:
            progress_callback(
                2,
                5,
                f"正在重规划剩余 {n_burns} 次变轨（{resolved_mode}，尝试 {idx_try}/{len(n_trials)}）...",
            )
        trial_cfg = copy.deepcopy(cfg)
        trial_cfg["planner"]["mission_mode"] = resolved_mode
        trial_cfg["planner"]["maneuver_count_user"] = int(n_burns)
        trial_cfg["maneuver_count"]["user"] = int(n_burns)
        trial_cfg["maneuver_count"]["max"] = max(int(trial_cfg["maneuver_count"]["max"]), int(n_burns))
        try:
            plan_res, opt_res = optimize_continuous_thrust_strategy(
                trial_cfg,
                q_sequence=q_sequence,
                optimize_mode="auto",
                max_candidates=max_candidates,
                mission_mode=resolved_mode,
            )
        except Exception as exc:
            attempted.append({"remaining_burns": int(n_burns), "ok": False, "error": str(exc)})
            continue

        attempted.append(
            {
                "remaining_burns": int(n_burns),
                "ok": True,
                "hard_constraint_passed": bool(opt_res.hard_constraint_passed),
                "failed_constraints": list(opt_res.failed_constraints),
                "propellant_kg": float(opt_res.total_propellant_kg),
                "selected_q_sequence": list(opt_res.selected_q_sequence),
            }
        )
        if best_bundle is None:
            best_bundle = (trial_cfg, plan_res, opt_res)
        elif opt_res.hard_constraint_passed and not best_bundle[2].hard_constraint_passed:
            best_bundle = (trial_cfg, plan_res, opt_res)
        elif (
            opt_res.hard_constraint_passed == best_bundle[2].hard_constraint_passed
            and len(opt_res.failed_constraints) < len(best_bundle[2].failed_constraints)
        ):
            best_bundle = (trial_cfg, plan_res, opt_res)

        if opt_res.hard_constraint_passed:
            break

    if best_bundle is None:
        raise RuntimeError(f"在轨应急重规划未能生成有效剩余变轨方案: {attempted}")

    win_cfg, win_plan, win_opt = best_bundle
    hpop_mode_norm = str(hpop_mode or "none").strip().lower()
    hpop_block: dict[str, Any] | None = None
    if hpop_mode_norm == "verify":
        if progress_callback is not None:
            progress_callback(4, 5, "正在执行重规划方案 HPOP 验算...")
        hpop_block = verify_continuous_thrust_in_hpop(
            win_cfg,
            win_opt,
            hpop_config=hpop_config,
            include_orbit_history=True,
            mission_mode=resolved_mode,
        )
    elif hpop_mode_norm == "refine":
        if progress_callback is not None:
            progress_callback(4, 5, "正在执行重规划方案 HPOP 差分修正微调...")
        hpop_block = refine_continuous_thrust_in_hpop(
            win_cfg,
            win_opt,
            hpop_config=hpop_config,
            include_orbit_history=True,
            mission_mode=resolved_mode,
        )

    final_opt = hpop_block["hpop_result"] if hpop_block is not None else win_opt
    arrival_utc = format_utc(
        parse_utc(t_now_utc) + timedelta(minutes=float(final_opt.parameters[-1].cutoff_min))
    )
    if progress_callback is not None:
        progress_callback(5, 5, "在轨应急重规划完成")

    return {
        "replan_config": win_cfg,
        "mission_mode": resolved_mode,
        "completed_burn_count": int(completed_burn_count),
        "remaining_burn_count": len(final_opt.parameters),
        "current_state_diagnostics": {
            "epoch_utc": t_now_utc,
            "mass_kg": m_now,
            "orbit_type": orbit_type,
            "keplerian": kep_now,
            "r_j2000_km": [float(v) for v in r_now],
            "v_j2000_km_s": [float(v) for v in v_now],
            "source_meta": state_meta,
        },
        "attempts": attempted,
        "plan_result": win_plan,
        "continuous_result": win_opt,
        "hpop": hpop_block,
        "arrival_utc": arrival_utc,
    }


def _simulate_to_fault_state(
    cfg: dict[str, Any],
    baseline_result: ContinuousThrustOptimizationResult,
    fault: dict[str, Any],
    *,
    dynamics: str = "hpop",
    hpop_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Propagate nominal burns 1..k-1 and execute the faulted burn k to obtain post-fault J2000 state."""
    fault_type = str(fault.get("type") or "").strip().lower()
    if fault_type not in ("early_cutoff", "thrust_degradation", "missed_burn"):
        raise ValueError(
            f"Unsupported fault type: {fault_type!r} (expected 'early_cutoff', 'thrust_degradation', 'missed_burn')."
        )
    params = sorted(baseline_result.parameters, key=lambda p: p.maneuver_index)
    if not params:
        raise ValueError("Baseline continuous_result has no maneuver parameters.")
    burn_idx_target = int(fault.get("burn_index", 1))
    matching = [i for i, p in enumerate(params) if int(p.maneuver_index) == burn_idx_target]
    if not matching:
        raise ValueError(f"Fault burn_index={burn_idx_target} not found in baseline parameters.")
    fault_pos = matching[0]

    use_hpop = str(dynamics or "hpop").strip().lower() == "hpop"
    hpop_cfg = normalize_hpop_config(hpop_config if hpop_config is not None else cfg.get("hpop"))
    t0_utc = format_utc(str(cfg["initial"]["t0_epoch"]))
    t0_dt = parse_utc(t0_utc)
    t0_et = 0.0
    if use_hpop:
        ensure_hpop_spice_loaded()
        t0_et = utc_to_et(t0_utc)

    earth = cfg["earth"]
    engine = cfg["engine"]
    mu = float(earth["mu_km3_s2"])
    re_km = float(earth["Re_km"])
    j2_mu_re2 = float(earth["J2"]) * mu * re_km * re_km
    settle_thrust_n = max(0.0, float(engine["F_set_N"]))
    settle_isp_s = max(1.0, float(engine["Isp_set_s"]))
    main_thrust_n = max(0.0, float(engine["F_main_N"]))
    main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))
    hp_kw = _unpack_hpop_params(hpop_cfg, mu, re_km) if use_hpop else None
    step_lim_s = max(1.0, float(cfg["continuous_thrust_optimizer"].get("final_integration_step_s", 10.0)))

    def _coast(r_in: np.ndarray, v_in: np.ndarray, t_a: float, t_b: float, m_in: float) -> tuple[np.ndarray, np.ndarray]:
        if abs(t_b - t_a) <= 1.0e-6:
            return r_in.copy(), v_in.copy()
        if use_hpop:
            return _hpop_propagate_coast(cfg, r_in, v_in, t_a, t_b, m_in, t0_et=t0_et, hpop_cfg=hpop_cfg)
        return _propagate_state_to_elapsed(cfg, r_in, v_in, t_a, t_b)

    def _exec_burn(
        r_in: np.ndarray,
        v_in: np.ndarray,
        m_in: float,
        param: ContinuousThrustManeuverParameter,
        *,
        duration_override_s: float | None = None,
        main_thrust_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        b_start_s = float(param.burn_start_min) * 60.0
        nom_dur_s = max(0.0, (float(param.cutoff_min) - float(param.burn_start_min)) * 60.0)
        act_dur_s = nom_dur_s if duration_override_s is None else max(0.0, float(duration_override_s))
        settle_s = min(max(0.0, float(param.settle_duration_min) * 60.0), act_dur_s)
        main_s = max(0.0, act_dur_s - settle_s)
        yaw_rad = math.radians(float(param.yaw_angle_deg))
        yc, ys = math.cos(yaw_rad), math.sin(yaw_rad)
        att_mode, fixed_dir = _resolve_param_attitude(cfg, param, r_in, v_in)

        st = (float(r_in[0]), float(r_in[1]), float(r_in[2]), float(v_in[0]), float(v_in[1]), float(v_in[2]), max(1.0, float(m_in)))
        tc = b_start_s
        f_main_eff = main_thrust_n * max(0.0, float(main_thrust_scale))
        phases = (
            (settle_s, settle_thrust_n, settle_isp_s),
            (main_s, f_main_eff, main_isp_s),
        )
        for dur_s, thrust_n, isp_s in phases:
            if dur_s <= 1.0e-9:
                continue
            mdot = -thrust_n / (max(1.0, isp_s) * G0_M_S2) if thrust_n > 0.0 else 0.0
            rem = dur_s
            while rem > 1.0e-9:
                dt = min(step_lim_s, rem)
                if use_hpop:
                    st = _hpop_rk4_low_thrust_step(
                        st, tc, dt, yc, ys, thrust_n, mdot,
                        t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km, hp_kw=hp_kw,
                        attitude_mode=att_mode, fixed_dir=fixed_dir,
                    )
                else:
                    st = _rk4_low_thrust_scalar_step(
                        st, dt, yc, ys, thrust_n, mdot, mu, j2_mu_re2,
                        attitude_mode=att_mode, fixed_dir=fixed_dir,
                    )
                tc += dt
                rem -= dt
        return np.array(st[:3], dtype=np.float64), np.array(st[3:6], dtype=np.float64), max(1.0, float(st[6])), tc

    r_cur, v_cur = _initial_state_km(cfg)
    t_cur = 0.0
    m0 = float(cfg["initial"]["m0_kg"])
    m_cur = m0

    # 1. Execute nominal burns 1 .. k-1
    for pos in range(fault_pos):
        p = params[pos]
        b_start_s = float(p.burn_start_min) * 60.0
        r_cur, v_cur = _coast(r_cur, v_cur, t_cur, b_start_s, m_cur)
        t_cur = b_start_s
        r_cur, v_cur, m_cur, t_cur = _exec_burn(r_cur, v_cur, m_cur, p)

    # 2. Execute faulted burn k
    p_fault = params[fault_pos]
    b_fault_start_s = float(p_fault.burn_start_min) * 60.0
    r_cur, v_cur = _coast(r_cur, v_cur, t_cur, b_fault_start_s, m_cur)
    t_cur = b_fault_start_s
    persist_thrust_scale: float | None = None

    if fault_type == "early_cutoff":
        nom_dur_s = max(0.0, (float(p_fault.cutoff_min) - float(p_fault.burn_start_min)) * 60.0)
        if fault.get("actual_duration_min") is not None:
            act_dur_s = max(0.0, float(fault["actual_duration_min"]) * 60.0)
        else:
            ratio = max(0.0, min(1.0, float(fault.get("actual_duration_ratio", 0.6))))
            act_dur_s = nom_dur_s * ratio
        r_cur, v_cur, m_cur, t_cur = _exec_burn(r_cur, v_cur, m_cur, p_fault, duration_override_s=act_dur_s)
        completed_count = fault_pos + 1
    elif fault_type == "thrust_degradation":
        t_scale = max(0.1, float(fault.get("thrust_scale", 0.85)))
        r_cur, v_cur, m_cur, t_cur = _exec_burn(r_cur, v_cur, m_cur, p_fault, main_thrust_scale=t_scale)
        if bool(fault.get("persist_remaining", True)):
            persist_thrust_scale = t_scale
        completed_count = fault_pos + 1
    else:  # missed_burn
        min_delay_revs = max(1, int(fault.get("min_delay_revs", 1)))
        a_now, *_ = _rv_to_coe(r_cur, v_cur, mu=mu)
        period_s = 2.0 * math.pi * math.sqrt(max(1.0, a_now) ** 3 / mu)
        # Advance past the missed apogee plus (min_delay_revs - 0.35) revs so the next apogee is >= min_delay_revs later
        delay_s = max(1800.0, (float(min_delay_revs) - 0.35) * period_s)
        t_target_s = t_cur + delay_s
        r_cur, v_cur = _coast(r_cur, v_cur, t_cur, t_target_s, m_cur)
        t_cur = t_target_s
        completed_count = fault_pos

    fault_epoch_utc = format_utc(t0_dt + timedelta(seconds=t_cur))
    a_f, e_f, i_f_rad, raan_f_rad, *_ = _rv_to_coe(r_cur, v_cur, mu=mu)
    return {
        "fault_type": fault_type,
        "fault_burn_index": burn_idx_target,
        "completed_burn_count": completed_count,
        "fault_elapsed_s": float(t_cur),
        "fault_epoch_utc": fault_epoch_utc,
        "r_j2000_km": r_cur,
        "v_j2000_km_s": v_cur,
        "mass_kg": float(m_cur),
        "propellant_used_before_fault_kg": max(0.0, m0 - m_cur),
        "persist_thrust_scale": persist_thrust_scale,
        "post_fault_orbit": {
            "a_km": float(a_f),
            "e": float(e_f),
            "i_deg": math.degrees(i_f_rad),
            "hp_km": float(a_f * (1.0 - e_f) - re_km),
            "ha_km": float(a_f * (1.0 + e_f) - re_km),
            "raan_deg": math.degrees(raan_f_rad) % 360.0,
            "mass_kg": float(m_cur),
        },
    }


def replan_after_burn_fault(
    base_config: dict[str, Any],
    baseline_result: ContinuousThrustOptimizationResult,
    fault: dict[str, Any],
    *,
    dynamics: str = "hpop",
    hpop_mode: str = "refine",
    hpop_config: dict[str, Any] | None = None,
    remaining_burn_count: int | str = "auto",
    mission_mode: str | None = None,
    max_candidates: int = 6,
    replan_planning_window_degE: list[float] | tuple[float, float] | None = None,
    remaining_per_burn_windows_degE: dict[str, Any] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Simulate a burn fault on a baseline strategy and generate a full recovery replan."""
    cfg = normalize_design_maneuver_strategy_payload(base_config)
    if progress_callback is not None:
        progress_callback(1, 5, f"正在仿真故障事件（{fault.get('type')}，MV{fault.get('burn_index')}）...")

    sim = _simulate_to_fault_state(
        cfg,
        baseline_result,
        fault,
        dynamics=dynamics,
        hpop_config=hpop_config,
    )
    current_state = {
        "state_input_type": "cartesian_j2000",
        "t0_epoch": sim["fault_epoch_utc"],
        "m0_kg": sim["mass_kg"],
        "r_km": [float(v) for v in sim["r_j2000_km"]],
        "v_km_s": [float(v) for v in sim["v_j2000_km_s"]],
    }
    replan_out = replan_from_mid_mission_state(
        cfg,
        current_state,
        completed_burn_count=sim["completed_burn_count"],
        remaining_burn_count=remaining_burn_count,
        mission_mode=mission_mode,
        hpop_mode=hpop_mode,
        hpop_config=hpop_config,
        max_candidates=max_candidates,
        thrust_scale_override=sim["persist_thrust_scale"],
        replan_planning_window_degE=replan_planning_window_degE,
        remaining_per_burn_windows_degE=remaining_per_burn_windows_degE,
        progress_callback=progress_callback,
    )

    t0_dt = parse_utc(str(cfg["initial"]["t0_epoch"]))
    base_params = sorted(baseline_result.parameters, key=lambda p: p.maneuver_index)
    base_arrival_dt = t0_dt + timedelta(minutes=float(base_params[-1].cutoff_min))
    replan_arrival_dt = parse_utc(replan_out["arrival_utc"])
    delta_arrival_hours = (replan_arrival_dt - base_arrival_dt).total_seconds() / 3600.0

    final_opt = replan_out["hpop"]["hpop_result"] if replan_out.get("hpop") is not None else replan_out["continuous_result"]
    replan_total_prop = sim["propellant_used_before_fault_kg"] + float(final_opt.total_propellant_kg)
    base_total_prop = float(baseline_result.total_propellant_kg)

    replan_out["fault_diagnostics"] = {
        "fault_type": sim["fault_type"],
        "fault_burn_index": sim["fault_burn_index"],
        "fault_epoch_utc": sim["fault_epoch_utc"],
        "fault_elapsed_min": sim["fault_elapsed_s"] / 60.0,
        "dynamics": str(dynamics),
        "persist_thrust_scale": sim["persist_thrust_scale"],
        "propellant_used_before_fault_kg": sim["propellant_used_before_fault_kg"],
        "post_fault_orbit": sim["post_fault_orbit"],
    }
    replan_out["baseline_vs_replan"] = {
        "original_total_burns": len(base_params),
        "completed_burns": int(sim["completed_burn_count"]),
        "replanned_remaining_burns": len(final_opt.parameters),
        "total_burns_after_recovery": int(sim["completed_burn_count"]) + len(final_opt.parameters),
        "added_burns": int(sim["completed_burn_count"]) + len(final_opt.parameters) - len(base_params),
        "baseline_total_propellant_kg": base_total_prop,
        "replan_remaining_propellant_kg": float(final_opt.total_propellant_kg),
        "replan_total_propellant_kg": replan_total_prop,
        "delta_propellant_kg": replan_total_prop - base_total_prop,
        "baseline_arrival_utc": format_utc(base_arrival_dt),
        "replan_arrival_utc": format_utc(replan_arrival_dt),
        "delta_arrival_hours": round(delta_arrival_hours, 4),
    }
    return replan_out
