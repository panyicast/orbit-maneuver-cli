"""Parallel Monte Carlo dispersion and error-envelope analysis for continuous-thrust strategies.

Supports:
  - Dynamics backends: ``"hpop"`` (default) and ``"j2"``
  - Guidance/cutoff modes:
      * ``"open_loop"``: fixed nominal burn duration (+ timing dispersion)
      * ``"closed_loop_dv"``: accelerometer-integrated ΔV cutoff
      * ``"closed_loop_a"``: onboard navigation target semi-major axis / perigee-radius cutoff
  - 5 dispersion sources (Gaussian or uniform, 1σ/3σ configuration, deterministic seed):
      1. Initial orbit (Keplerian or Cartesian pos/vel) + initial mass
      2. Main & settling thrust magnitude
      3. Main & settling specific impulse (Isp)
      4. Attitude pointing (yaw & pitch; per-burn independent, systematic, or combined)
      5. Burn start time & burn duration / cutoff jitter
  - Multi-process parallel execution via ``ProcessPoolExecutor`` with safe serial fallback
    in PyInstaller frozen builds, plus bit-for-bit identical seeding across worker counts.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import copy
import csv
from dataclasses import asdict
import math
import os
from pathlib import Path
import pickle
from typing import Any, Callable

import numpy as np

from smart.logging import get_logger
from smart.runtime_paths import is_frozen
from smart.services.earth_orientation import format_utc, greenwich_angle_at_utc
from smart.services.thrust_direction import (
    ATTITUDE_MODE_INERTIAL_FIXED,
    ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    ATTITUDE_MODE_VNC_FIXED,
    normalize_attitude_mode,
    resolve_burn_attitude_mode,
)
from .config import (
    _burn_longitude_window,
    is_standard_mode,
    normalize_design_maneuver_strategy_payload,
    resolve_mission_mode,
)
from .constants import G0_M_S2
from .constraints import evaluate_continuous_hard_constraints
from .hpop_force_model import ensure_hpop_spice_loaded, normalize_hpop_config, utc_to_et
from .hpop_verifier import (
    _hpop_longitude_deg_e,
    _hpop_propagate_coast,
    _hpop_rk4_low_thrust_step,
    _unpack_hpop_params,
)
from .initial_state import _coe_to_rv_km, resolve_initial_state
from .low_thrust import _low_thrust_metric_scalar, _resolve_param_attitude, _rk4_low_thrust_scalar_step
from .models import ContinuousThrustManeuverParameter, ContinuousThrustOptimizationResult
from .propagator import _in_window, _longitude_deg, _propagate_state_to_elapsed, _rv_to_coe, _wrap180

DEFAULT_MONTE_CARLO_DISPERSIONS: dict[str, Any] = {
    "distribution": "normal",  # "normal" | "uniform"
    # 1. Initial orbit & mass
    "a_1sigma_km": 0.0,
    "e_1sigma": 0.0,
    "i_1sigma_deg": 0.0,
    "raan_1sigma_deg": 0.0,
    "argp_1sigma_deg": 0.0,
    "mean_anomaly_1sigma_deg": 0.0,
    "pos_1sigma_km": 0.0,
    "vel_1sigma_mps": 0.0,
    "m0_1sigma_kg": 0.0,
    # 2. Engine thrust (relative 1-sigma)
    "main_thrust_rel_1sigma": 0.01,
    "settle_thrust_rel_1sigma": 0.02,
    # 3. Specific impulse (relative 1-sigma)
    "main_isp_rel_1sigma": 0.005,
    "settle_isp_rel_1sigma": 0.01,
    # 4. Attitude pointing (deg 1-sigma)
    "yaw_1sigma_deg": 0.2,
    "pitch_1sigma_deg": 0.2,
    "attitude_bias_mode": "per_burn",  # "per_burn" | "systematic" | "combined"
    # 5. Burn timing (seconds 1-sigma)
    "burn_start_1sigma_s": 1.0,
    "burn_duration_1sigma_s": 0.5,
}

_SIGMA3_TO_SIGMA1_MAP: dict[str, str] = {
    "a_3sigma_km": "a_1sigma_km",
    "e_3sigma": "e_1sigma",
    "i_3sigma_deg": "i_1sigma_deg",
    "raan_3sigma_deg": "raan_1sigma_deg",
    "argp_3sigma_deg": "argp_1sigma_deg",
    "mean_anomaly_3sigma_deg": "mean_anomaly_1sigma_deg",
    "pos_3sigma_km": "pos_1sigma_km",
    "vel_3sigma_mps": "vel_1sigma_mps",
    "m0_3sigma_kg": "m0_1sigma_kg",
    "main_thrust_rel_3sigma": "main_thrust_rel_1sigma",
    "settle_thrust_rel_3sigma": "settle_thrust_rel_1sigma",
    "main_isp_rel_3sigma": "main_isp_rel_1sigma",
    "settle_isp_rel_3sigma": "settle_isp_rel_1sigma",
    "yaw_3sigma_deg": "yaw_1sigma_deg",
    "pitch_3sigma_deg": "pitch_1sigma_deg",
    "burn_start_3sigma_s": "burn_start_1sigma_s",
    "burn_duration_3sigma_s": "burn_duration_1sigma_s",
}

_MC_CSV_COLUMNS = [
    "sample_index",
    "hard_constraint_passed",
    "a_err_km",
    "e",
    "i_err_deg",
    "lon_err_deg",
    "raan_deg",
    "total_propellant_kg",
    "mv4_hp_err_km",
    "max_burn_duration_min",
    "main_thrust_scale",
    "main_isp_scale",
    "failed_constraints",
]


def normalize_monte_carlo_dispersions(raw: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULT_MONTE_CARLO_DISPERSIONS)
    src = raw if isinstance(raw, dict) else {}
    for k3, k1 in _SIGMA3_TO_SIGMA1_MAP.items():
        if k3 in src and src[k3] is not None and k1 not in src:
            out[k1] = max(0.0, float(src[k3]) / 3.0)
    for k, default_v in DEFAULT_MONTE_CARLO_DISPERSIONS.items():
        if k in src and src[k] is not None:
            if isinstance(default_v, str):
                out[k] = str(src[k]).strip().lower()
            else:
                out[k] = max(0.0, float(src[k]))
    if out["distribution"] not in ("normal", "uniform"):
        raise ValueError(f"Unsupported dispersion distribution: {out['distribution']!r} (expected 'normal' or 'uniform').")
    if out["attitude_bias_mode"] not in ("per_burn", "systematic", "combined"):
        raise ValueError(
            f"Unsupported attitude_bias_mode: {out['attitude_bias_mode']!r} "
            "(expected 'per_burn', 'systematic', or 'combined')."
        )
    return out


def _draw_scalar(rng: np.random.Generator, sigma: float, dist: str) -> float:
    if sigma <= 0.0:
        return 0.0
    if dist == "uniform":
        half = math.sqrt(3.0) * sigma  # uniform [-sqrt(3)*sigma, +sqrt(3)*sigma] has std == sigma
        return float(rng.uniform(-half, half))
    return float(rng.normal(0.0, sigma))


def _rotate_unit_vec_yaw_pitch(
    u: tuple[float, float, float],
    yaw_err_deg: float,
    pitch_err_deg: float,
) -> tuple[float, float, float]:
    """Perturb an inertial unit thrust vector by small yaw/pitch pointing errors."""
    if abs(yaw_err_deg) <= 1.0e-12 and abs(pitch_err_deg) <= 1.0e-12:
        return u
    u_vec = np.asarray(u, dtype=float)
    z_ref = np.asarray([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(u_vec, z_ref))) > 0.98:
        z_ref = np.asarray([0.0, 1.0, 0.0], dtype=float)
    e1 = np.cross(z_ref, u_vec)
    e1 = e1 / max(1.0e-12, float(np.linalg.norm(e1)))
    e2 = np.cross(u_vec, e1)
    e2 = e2 / max(1.0e-12, float(np.linalg.norm(e2)))
    yr = math.radians(yaw_err_deg)
    pr = math.radians(pitch_err_deg)
    u_pert = math.cos(pr) * math.cos(yr) * u_vec + math.cos(pr) * math.sin(yr) * e1 + math.sin(pr) * e2
    un = float(np.linalg.norm(u_pert))
    if un <= 1.0e-12:
        return u
    u_pert = u_pert / un
    return float(u_pert[0]), float(u_pert[1]), float(u_pert[2])


def _generate_sample_draws(
    num_samples: int,
    num_burns: int,
    disp: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    dist = str(disp["distribution"])
    att_bias_mode = str(disp["attitude_bias_mode"])
    draws: list[dict[str, Any]] = []

    for s_idx in range(num_samples):
        sys_yaw = _draw_scalar(rng, disp["yaw_1sigma_deg"], dist) if att_bias_mode in ("systematic", "combined") else 0.0
        sys_pitch = _draw_scalar(rng, disp["pitch_1sigma_deg"], dist) if att_bias_mode in ("systematic", "combined") else 0.0
        per_burn_draws: list[dict[str, float]] = []
        for _ in range(num_burns):
            if att_bias_mode == "systematic":
                dyaw, dpitch = sys_yaw, sys_pitch
            elif att_bias_mode == "combined":
                dyaw = sys_yaw + _draw_scalar(rng, disp["yaw_1sigma_deg"], dist)
                dpitch = sys_pitch + _draw_scalar(rng, disp["pitch_1sigma_deg"], dist)
            else:
                dyaw = _draw_scalar(rng, disp["yaw_1sigma_deg"], dist)
                dpitch = _draw_scalar(rng, disp["pitch_1sigma_deg"], dist)
            per_burn_draws.append(
                {
                    "dyaw_deg": dyaw,
                    "dpitch_deg": dpitch,
                    "dstart_s": _draw_scalar(rng, disp["burn_start_1sigma_s"], dist),
                    "ddur_s": _draw_scalar(rng, disp["burn_duration_1sigma_s"], dist),
                }
            )
        draws.append(
            {
                "sample_index": s_idx,
                "da_km": _draw_scalar(rng, disp["a_1sigma_km"], dist),
                "de": _draw_scalar(rng, disp["e_1sigma"], dist),
                "di_deg": _draw_scalar(rng, disp["i_1sigma_deg"], dist),
                "draan_deg": _draw_scalar(rng, disp["raan_1sigma_deg"], dist),
                "dargp_deg": _draw_scalar(rng, disp["argp_1sigma_deg"], dist),
                "dma_deg": _draw_scalar(rng, disp["mean_anomaly_1sigma_deg"], dist),
                "dpos_km": [
                    _draw_scalar(rng, disp["pos_1sigma_km"], dist),
                    _draw_scalar(rng, disp["pos_1sigma_km"], dist),
                    _draw_scalar(rng, disp["pos_1sigma_km"], dist),
                ],
                "dvel_km_s": [
                    _draw_scalar(rng, disp["vel_1sigma_mps"], dist) * 1.0e-3,
                    _draw_scalar(rng, disp["vel_1sigma_mps"], dist) * 1.0e-3,
                    _draw_scalar(rng, disp["vel_1sigma_mps"], dist) * 1.0e-3,
                ],
                "dm0_kg": _draw_scalar(rng, disp["m0_1sigma_kg"], dist),
                "main_thrust_scale": max(0.5, 1.0 + _draw_scalar(rng, disp["main_thrust_rel_1sigma"], dist)),
                "settle_thrust_scale": max(0.5, 1.0 + _draw_scalar(rng, disp["settle_thrust_rel_1sigma"], dist)),
                "main_isp_scale": max(0.5, 1.0 + _draw_scalar(rng, disp["main_isp_rel_1sigma"], dist)),
                "settle_isp_scale": max(0.5, 1.0 + _draw_scalar(rng, disp["settle_isp_rel_1sigma"], dist)),
                "burns": per_burn_draws,
            }
        )
    return draws


def _run_single_mc_sample(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker executing a single Monte Carlo trajectory sample."""
    cfg: dict[str, Any] = task["config"]
    params_dicts: list[dict[str, Any]] = task["parameters"]
    draw: dict[str, Any] = task["draw"]
    dynamics: str = task["dynamics"]
    guidance_mode: str = task["guidance_mode"]
    hpop_cfg: dict[str, Any] = task["hpop_cfg"]
    resolved_mode: str = task["mission_mode"]
    r0_nom = np.asarray(task["r0_nom"], dtype=np.float64)
    v0_nom = np.asarray(task["v0_nom"], dtype=np.float64)
    kep0_nom: dict[str, float] = task["kep0_nom"]

    use_hpop = dynamics == "hpop"
    earth = cfg["earth"]
    engine = cfg["engine"]
    burn_limit = cfg["burn_limit"]
    mu = float(earth["mu_km3_s2"])
    re_km = float(earth["Re_km"])
    j2_mu_re2 = float(earth["J2"]) * mu * re_km * re_km
    t0_utc = str(cfg["initial"]["t0_epoch"])
    t0_et = 0.0
    hp_kw: dict[str, Any] | None = None
    if use_hpop:
        ensure_hpop_spice_loaded()
        t0_et = utc_to_et(t0_utc)
        hp_kw = _unpack_hpop_params(hpop_cfg, mu, re_km)

    # 1. Perturb initial state (Keplerian perturbations if any non-zero, plus Cartesian perturbations)
    has_kep_disp = any(
        abs(float(draw[k])) > 1.0e-15
        for k in ("da_km", "de", "di_deg", "draan_deg", "dargp_deg", "dma_deg")
    )
    if has_kep_disp:
        a_s = max(re_km + 150.0, float(kep0_nom["a_km"]) + float(draw["da_km"]))
        e_s = max(1.0e-6, min(0.99, float(kep0_nom["e"]) + float(draw["de"])))
        i_s = max(0.0, min(180.0, float(kep0_nom["i_deg"]) + float(draw["di_deg"])))
        raan_s = (float(kep0_nom["raan_deg"]) + float(draw["draan_deg"])) % 360.0
        argp_s = (float(kep0_nom["argp_deg"]) + float(draw["dargp_deg"])) % 360.0
        ma_s = (float(kep0_nom["mean_anomaly_deg"]) + float(draw["dma_deg"])) % 360.0
        r_cur, v_cur = _coe_to_rv_km(
            a_s, e_s, math.radians(i_s), math.radians(raan_s), math.radians(argp_s), math.radians(ma_s),
            mu_km3_s2=mu,
        )
    else:
        r_cur = r0_nom.copy()
        v_cur = v0_nom.copy()
    r_cur = r_cur + np.asarray(draw["dpos_km"], dtype=np.float64)
    v_cur = v_cur + np.asarray(draw["dvel_km_s"], dtype=np.float64)

    m0_sample = max(50.0, float(cfg["initial"]["m0_kg"]) + float(draw["dm0_kg"]))
    m_cur = m0_sample
    t_cur = 0.0

    settle_thrust_n = max(0.0, float(engine["F_set_N"])) * float(draw["settle_thrust_scale"])
    settle_isp_s = max(1.0, float(engine["Isp_set_s"])) * float(draw["settle_isp_scale"])
    main_thrust_n = max(0.0, float(engine["F_main_N"])) * float(draw["main_thrust_scale"])
    main_isp_nom = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))
    main_isp_s = main_isp_nom * float(draw["main_isp_scale"])
    max_burn_s_cap = max(float(burn_limit["max_total_burn_time_min"]) * 60.0 * 1.4, 7200.0)
    final_step_s = max(1.0, float(cfg["continuous_thrust_optimizer"].get("final_integration_step_s", 10.0)))

    # Nominal Isp for computing nominal burn main ΔV target in closed_loop_dv
    nom_settle_isp_s = max(1.0, float(engine["Isp_set_s"]))
    nom_settle_f = max(0.0, float(engine["F_set_N"]))

    is_std = is_standard_mode(resolved_mode)
    n_burns = len(params_dicts)
    sim_params: list[ContinuousThrustManeuverParameter] = []

    def _step_burn(
        st_in: tuple[float, ...],
        tc: float,
        dt: float,
        yc: float,
        ys: float,
        pc: float,
        ps: float,
        f_n: float,
        mdot: float,
        att_m: str,
        fdir: tuple[float, float, float] | None,
    ) -> tuple[float, float, float, float, float, float, float]:
        if use_hpop:
            return _hpop_rk4_low_thrust_step(
                st_in, tc, dt, yc, ys, f_n, mdot,
                t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km, hp_kw=hp_kw,
                attitude_mode=att_m, fixed_dir=fdir, pitch_cos=pc, pitch_sin=ps,
            )
        return _rk4_low_thrust_scalar_step(
            st_in, dt, yc, ys, f_n, mdot, mu, j2_mu_re2,
            attitude_mode=att_m, fixed_dir=fdir, pitch_cos=pc, pitch_sin=ps,
        )

    for b_pos, p_dict in enumerate(params_dicts):
        param = ContinuousThrustManeuverParameter(**p_dict)
        b_draw = draw["burns"][b_pos]
        idx = int(param.maneuver_index)

        burn_start_s = max(t_cur + 1.0, float(param.burn_start_min) * 60.0 + float(b_draw["dstart_s"]))
        if burn_start_s > t_cur + 1.0e-6:
            if use_hpop:
                r_cur, v_cur = _hpop_propagate_coast(
                    cfg, r_cur, v_cur, t_cur, burn_start_s, m_cur, t0_et=t0_et, hpop_cfg=hpop_cfg
                )
            else:
                r_cur, v_cur = _propagate_state_to_elapsed(cfg, r_cur, v_cur, t_cur, burn_start_s)
            t_cur = burn_start_s

        mass_start = m_cur
        ig_lon = _hpop_longitude_deg_e(r_cur, t0_et + t_cur) if use_hpop else _longitude_deg(cfg, r_cur, t_cur)

        yaw_deg = float(param.yaw_angle_deg) + float(b_draw["dyaw_deg"])
        pitch_deg = float(b_draw["dpitch_deg"])
        yr, pr = math.radians(yaw_deg), math.radians(pitch_deg)
        yc, ys = math.cos(yr), math.sin(yr)
        pc, ps = math.cos(pr), math.sin(pr)

        att_mode, fixed_dir_nom = _resolve_param_attitude(cfg, param, r_cur, v_cur)
        fixed_dir = (
            _rotate_unit_vec_yaw_pitch(fixed_dir_nom, float(b_draw["dyaw_deg"]), float(b_draw["dpitch_deg"]))
            if fixed_dir_nom is not None
            else None
        )

        settle_nom_s = max(0.0, float(param.settle_duration_min) * 60.0)
        nom_main_s = max(0.0, float(param.orbit_control_duration_min) * 60.0)
        r_start_norm = float(np.linalg.norm(r_cur))
        burn_step_s = max(final_step_s, 30.0) if r_start_norm >= 20000.0 else final_step_s

        st = (float(r_cur[0]), float(r_cur[1]), float(r_cur[2]), float(v_cur[0]), float(v_cur[1]), float(v_cur[2]), max(1.0, mass_start))
        tc = t_cur
        dv_sensed = 0.0

        # Settle phase
        if settle_nom_s > 0.0:
            mdot_set = -settle_thrust_n / (settle_isp_s * G0_M_S2) if settle_thrust_n > 0.0 else 0.0
            rem = settle_nom_s
            while rem > 1.0e-9:
                dt = min(burn_step_s, rem)
                m_before = st[6]
                st = _step_burn(st, tc, dt, yc, ys, pc, ps, settle_thrust_n, mdot_set, att_mode, fixed_dir)
                if settle_thrust_n > 0.0:
                    dv_sensed += settle_isp_s * G0_M_S2 * math.log(max(1.0, m_before) / max(1.0, st[6]))
                tc += dt
                rem -= dt
        settle_end_s = tc
        m_after_settle = float(st[6])
        mdot_main = -main_thrust_n / (main_isp_s * G0_M_S2) if main_thrust_n > 0.0 else 0.0

        if guidance_mode == "open_loop":
            act_main_s = max(0.0, nom_main_s + float(b_draw["ddur_s"]))
            rem = act_main_s
            while rem > 1.0e-9:
                dt = min(burn_step_s, rem)
                st = _step_burn(st, tc, dt, yc, ys, pc, ps, main_thrust_n, mdot_main, att_mode, fixed_dir)
                tc += dt
                rem -= dt
        elif guidance_mode == "closed_loop_dv":
            # Target total sensed ΔV matches nominal parameter ΔV (+ small valve jitter)
            target_dv_mps = max(0.0, float(param.delta_v_mps))
            elapsed_m = 0.0
            while dv_sensed < target_dv_mps - 1.0e-6 and elapsed_m < max_burn_s_cap:
                dt = min(burn_step_s, max_burn_s_cap - elapsed_m)
                m_before = st[6]
                st_nxt = _step_burn(st, tc, dt, yc, ys, pc, ps, main_thrust_n, mdot_main, att_mode, fixed_dir)
                dv_step = main_isp_s * G0_M_S2 * math.log(max(1.0, m_before) / max(1.0, st_nxt[6])) if main_thrust_n > 0.0 else 0.0
                if dv_sensed + dv_step >= target_dv_mps and dv_step > 1.0e-9:
                    rem_dv = max(0.0, target_dv_mps - dv_sensed)
                    m_tgt = m_before * math.exp(-rem_dv / (main_isp_s * G0_M_S2))
                    dt_exact = min(dt, max(0.0, (m_before - m_tgt) / max(1.0e-12, abs(mdot_main))))
                    st = _step_burn(st, tc, dt_exact, yc, ys, pc, ps, main_thrust_n, mdot_main, att_mode, fixed_dir)
                    tc += dt_exact
                    dv_sensed = target_dv_mps
                    break
                st = st_nxt
                tc += dt
                elapsed_m += dt
                dv_sensed += dv_step
        else:  # closed_loop_a
            # Track nominal post-burn semi-major axis (or rp for supersync penultimate apogee burn)
            is_sup_penult = (not is_std) and (b_pos == n_burns - 2)
            metric_name = "rp" if is_sup_penult else "a"
            target_val = (
                float(param.post_a_km) * (1.0 - float(param.post_e))
                if is_sup_penult
                else float(param.post_a_km)
            )
            m0_val = _low_thrust_metric_scalar(st[0], st[1], st[2], st[3], st[4], st[5], mu, metric_name)
            increasing = target_val >= m0_val
            elapsed_m = 0.0
            crossed = (m0_val >= target_val) if increasing else (m0_val <= target_val)
            while not crossed and elapsed_m < max_burn_s_cap:
                dt = min(burn_step_s, max_burn_s_cap - elapsed_m)
                prev_st, prev_t = st, tc
                st_nxt = _step_burn(st, tc, dt, yc, ys, pc, ps, main_thrust_n, mdot_main, att_mode, fixed_dir)
                m_nxt = _low_thrust_metric_scalar(st_nxt[0], st_nxt[1], st_nxt[2], st_nxt[3], st_nxt[4], st_nxt[5], mu, metric_name)
                hit = (m_nxt >= target_val) if increasing else (m_nxt <= target_val)
                if hit:
                    lo, hi = 0.0, dt
                    best_st, best_dt = st_nxt, dt
                    for _ in range(12):
                        mid = 0.5 * (lo + hi)
                        ms = _step_burn(prev_st, prev_t, mid, yc, ys, pc, ps, main_thrust_n, mdot_main, att_mode, fixed_dir)
                        mv = _low_thrust_metric_scalar(ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], mu, metric_name)
                        if abs(mv - target_val) <= 1.0e-4:
                            best_st, best_dt = ms, mid
                            break
                        if (mv >= target_val) == increasing:
                            hi, best_st, best_dt = mid, ms, mid
                        else:
                            lo = mid
                    st = best_st
                    tc = prev_t + best_dt
                    crossed = True
                    break
                st = st_nxt
                tc += dt
                elapsed_m += dt

        r_cur = np.array(st[:3], dtype=np.float64)
        v_cur = np.array(st[3:6], dtype=np.float64)
        m_cur = max(1.0, float(st[6]))
        t_cur = tc
        post_a, post_e, post_i_rad, post_raan_rad, *_ = _rv_to_coe(r_cur, v_cur, mu=mu)
        cut_lon = _hpop_longitude_deg_e(r_cur, t0_et + t_cur) if use_hpop else _longitude_deg(cfg, r_cur, t_cur)
        dv_set_act = settle_isp_s * G0_M_S2 * math.log(max(1.0, mass_start) / max(1.0, m_after_settle)) if settle_nom_s > 0.0 else 0.0
        dv_main_act = main_isp_s * G0_M_S2 * math.log(max(1.0, m_after_settle) / m_cur) if m_after_settle > m_cur else 0.0
        prop_kg = max(0.0, mass_start - m_cur)
        dur_s = max(0.0, t_cur - burn_start_s)

        sim_params.append(
            ContinuousThrustManeuverParameter(
                maneuver_index=idx,
                flight_revolution=int(param.flight_revolution),
                position_label=param.position_label,
                initial_burn_start_min=param.initial_burn_start_min,
                initial_yaw_angle_deg=param.initial_yaw_angle_deg,
                burn_start_min=burn_start_s / 60.0,
                settle_end_min=settle_end_s / 60.0,
                cutoff_min=t_cur / 60.0,
                yaw_angle_deg=yaw_deg,
                ignition_longitude_deg_e=ig_lon,
                cutoff_longitude_deg_e=cut_lon,
                delta_v_mps=float(dv_set_act + dv_main_act),
                target_post_a_km=param.target_post_a_km,
                total_burn_time_min=dur_s / 60.0,
                settle_duration_min=(settle_end_s - burn_start_s) / 60.0,
                orbit_control_duration_min=max(0.0, (t_cur - settle_end_s) / 60.0),
                propellant_kg=prop_kg,
                future_apogee_raise_propellant_kg=0.0,
                future_perigee_lower_propellant_kg=0.0,
                trim_propellant_kg=0.0,
                objective_delta_g_kg=prop_kg,
                objective_formula=f"mc_{guidance_mode}",
                post_a_km=float(post_a),
                post_e=float(post_e),
                post_i_deg=math.degrees(post_i_rad),
                post_mass_kg=m_cur,
                duration_ok=dur_s <= float(burn_limit["max_total_burn_time_min"]) * 60.0 + 1.0e-9,
                longitude_ok=_in_window(cut_lon, _burn_longitude_window(cfg, idx, kind="planning")),
                search_evaluations=1,
                optimization_mode=f"mc_{dynamics}_{guidance_mode}",
                post_raan_deg=math.degrees(post_raan_rad) % 360.0,
                apsis_offset_min=param.apsis_offset_min,
                attitude_mode=att_mode,
                inertial_thrust_unit_j2000=list(fixed_dir) if fixed_dir is not None else None,
            )
        )

    hc = evaluate_continuous_hard_constraints(cfg, sim_params, mission_mode=resolved_mode)
    last = sim_params[-1]
    target = cfg["target"]
    target_a = float(target["a_km"])
    target_i = float(target["i_deg"])
    target_lon = float(target["lon_degE"])

    mv4_hp_err_km = 0.0
    if not is_std and len(sim_params) >= 2:
        pen = sim_params[-2]
        mv4_hp_err_km = float(pen.post_a_km * (1.0 - pen.post_e) - target_a)

    return {
        "sample_index": int(draw["sample_index"]),
        "hard_constraint_passed": bool(hc["passed"]),
        "failed_constraints": list(hc["failed_constraints"]),
        "a_err_km": float(last.post_a_km - target_a),
        "e": float(last.post_e),
        "i_err_deg": float(last.post_i_deg - target_i),
        "lon_err_deg": float(_wrap180(last.cutoff_longitude_deg_e - target_lon)),
        "raan_deg": float(last.post_raan_deg),
        "total_propellant_kg": float(sum(p.propellant_kg for p in sim_params)),
        "mv4_hp_err_km": float(mv4_hp_err_km),
        "max_burn_duration_min": float(max(p.total_burn_time_min for p in sim_params)),
        "main_thrust_scale": float(draw["main_thrust_scale"]),
        "main_isp_scale": float(draw["main_isp_scale"]),
        "details": hc["details"],
    }


def _compute_metric_stats(values: list[float], *, use_abs_for_percentiles: bool = False) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {k: 0.0 for k in ("mean", "std", "p50", "p95", "p99", "bound_3sigma", "min", "max")}
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    pct_arr = np.abs(arr) if use_abs_for_percentiles else arr
    p50 = float(np.percentile(pct_arr, 50))
    p95 = float(np.percentile(pct_arr, 95))
    p99 = float(np.percentile(pct_arr, 99))
    bound_3sigma = (abs(mean_v) + 3.0 * std_v) if use_abs_for_percentiles else (mean_v + 3.0 * std_v)
    return {
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "p50": round(p50, 6),
        "p95": round(p95, 6),
        "p99": round(p99, 6),
        "bound_3sigma": round(bound_3sigma, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def _export_mc_csv(samples: list[dict[str, Any]], csv_path: Path) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_MC_CSV_COLUMNS)
        for s in samples:
            writer.writerow(
                [
                    s["sample_index"],
                    int(bool(s["hard_constraint_passed"])),
                    f"{s['a_err_km']:.6f}",
                    f"{s['e']:.8f}",
                    f"{s['i_err_deg']:.6f}",
                    f"{s['lon_err_deg']:.6f}",
                    f"{s['raan_deg']:.6f}",
                    f"{s['total_propellant_kg']:.4f}",
                    f"{s['mv4_hp_err_km']:.6f}",
                    f"{s['max_burn_duration_min']:.4f}",
                    f"{s['main_thrust_scale']:.6f}",
                    f"{s['main_isp_scale']:.6f}",
                    ";".join(s["failed_constraints"]),
                ]
            )
    return csv_path


def run_maneuver_monte_carlo(
    config: dict[str, Any],
    continuous_result: ContinuousThrustOptimizationResult,
    *,
    num_samples: int = 50,
    dynamics: str = "hpop",
    guidance_mode: str = "open_loop",
    dispersions: dict[str, Any] | None = None,
    seed: int = 42,
    workers: int | None = None,
    hpop_config: dict[str, Any] | None = None,
    mission_mode: str | None = None,
    output_dir: str | Path | None = None,
    export_csv: bool | None = None,
    include_samples: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run Monte Carlo dispersion analysis on a continuous-thrust strategy."""
    n_samples = max(1, int(num_samples))
    dyn_norm = str(dynamics or "hpop").strip().lower()
    if dyn_norm not in ("hpop", "j2"):
        raise ValueError(f"Unsupported Monte Carlo dynamics: {dynamics!r} (expected 'hpop' or 'j2').")
    guid_norm = str(guidance_mode or "open_loop").strip().lower()
    if guid_norm not in ("open_loop", "closed_loop_dv", "closed_loop_a"):
        raise ValueError(
            f"Unsupported Monte Carlo guidance_mode: {guidance_mode!r} "
            "(expected 'open_loop', 'closed_loop_dv', or 'closed_loop_a')."
        )

    cfg = normalize_design_maneuver_strategy_payload(config)
    hpop_cfg = normalize_hpop_config(hpop_config if hpop_config is not None else cfg.get("hpop"))
    # Keep fast coast tolerance for MC throughput while maintaining sub-meter accuracy
    hpop_cfg["coast_rtol"] = max(float(hpop_cfg["coast_rtol"]), 1.0e-9)
    hpop_cfg["coast_atol"] = max(float(hpop_cfg["coast_atol"]), 1.0e-10)
    disp = normalize_monte_carlo_dispersions(dispersions)

    resolved_mode = (
        mission_mode
        if mission_mode not in (None, "")
        else (continuous_result.mission_mode or resolve_mission_mode(cfg))
    )
    sorted_params = sorted(continuous_result.parameters, key=lambda p: p.maneuver_index)
    if not sorted_params:
        raise ValueError("Monte Carlo analysis requires at least 1 maneuver parameter.")
    params_dicts = [asdict(p) for p in sorted_params]
    r0_nom, v0_nom, kep0_nom, _ = resolve_initial_state(cfg)

    draws = _generate_sample_draws(n_samples, len(sorted_params), disp, int(seed))
    tasks = [
        {
            "config": cfg,
            "parameters": params_dicts,
            "draw": draw,
            "dynamics": dyn_norm,
            "guidance_mode": guid_norm,
            "hpop_cfg": hpop_cfg,
            "mission_mode": resolved_mode,
            "r0_nom": [float(v) for v in r0_nom],
            "v0_nom": [float(v) for v in v0_nom],
            "kep0_nom": kep0_nom,
        }
        for draw in draws
    ]

    cpu_count = os.cpu_count() or 1
    req_workers = int(workers) if workers is not None else min(cpu_count, 4)
    effective_workers = 1 if (is_frozen() or req_workers <= 1 or n_samples < 4) else min(req_workers, n_samples)

    if progress_callback is not None:
        progress_callback(
            0,
            n_samples,
            f"启动蒙特卡洛打靶：{n_samples} 靶（{dyn_norm.upper()} / {guid_norm} / workers={effective_workers}）...",
        )

    _log = get_logger(__name__)
    samples: list[dict[str, Any]] = []
    if effective_workers > 1:
        # Ensure engine/src is on PYTHONPATH so spawned Windows workers import smart cleanly
        src_dir = str(Path(__file__).resolve().parents[3])
        prev_pp = os.environ.get("PYTHONPATH", "")
        if src_dir not in prev_pp.split(os.pathsep):
            os.environ["PYTHONPATH"] = f"{src_dir}{os.pathsep}{prev_pp}" if prev_pp else src_dir
        try:
            with ProcessPoolExecutor(max_workers=effective_workers) as pool:
                for done_i, res in enumerate(pool.map(_run_single_mc_sample, tasks), start=1):
                    samples.append(res)
                    if progress_callback is not None and (done_i == n_samples or done_i % max(1, n_samples // 10) == 0):
                        progress_callback(done_i, n_samples, f"蒙特卡洛进度：{done_i}/{n_samples}")
        except (BrokenProcessPool, OSError, pickle.PicklingError) as exc:
            # Safe serial fallback only for process-spawning/serialization failures
            _log.warning(
                "Monte Carlo ProcessPoolExecutor failed (%s: %s); falling back to serial execution.",
                type(exc).__name__,
                exc,
            )
            effective_workers = 1
            samples = []
        except RuntimeError as exc:
            # Only fall back for multiprocessing bootstrap errors before any sample completes;
            # propagate numerical/solver RuntimeErrors immediately instead of discarding work.
            err_lower = str(exc).lower()
            if not samples and ("bootstrap" in err_lower or "multiprocessing" in err_lower or "process" in err_lower):
                _log.warning(
                    "Monte Carlo worker startup error (%s); falling back to serial execution.",
                    exc,
                )
                effective_workers = 1
                samples = []
            else:
                raise

    if not samples:
        for done_i, task in enumerate(tasks, start=1):
            samples.append(_run_single_mc_sample(task))
            if progress_callback is not None and (done_i == n_samples or done_i % max(1, n_samples // 10) == 0):
                progress_callback(done_i, n_samples, f"蒙特卡洛进度：{done_i}/{n_samples}")

    samples.sort(key=lambda item: int(item["sample_index"]))

    statistics = {
        "a_err_km": _compute_metric_stats([s["a_err_km"] for s in samples], use_abs_for_percentiles=True),
        "e": _compute_metric_stats([s["e"] for s in samples], use_abs_for_percentiles=False),
        "i_err_deg": _compute_metric_stats([s["i_err_deg"] for s in samples], use_abs_for_percentiles=True),
        "lon_err_deg": _compute_metric_stats([s["lon_err_deg"] for s in samples], use_abs_for_percentiles=True),
        "raan_deg": _compute_metric_stats([s["raan_deg"] for s in samples], use_abs_for_percentiles=False),
        "total_propellant_kg": _compute_metric_stats([s["total_propellant_kg"] for s in samples], use_abs_for_percentiles=False),
        "mv4_hp_err_km": _compute_metric_stats([s["mv4_hp_err_km"] for s in samples], use_abs_for_percentiles=True),
    }

    tol = cfg["terminal_tolerance"]
    lon_tol = float(cfg["continuous_thrust_optimizer"].get("terminal_lon_tolerance_deg", 0.01))
    e_tol = (
        float(cfg["continuous_thrust_optimizer"].get("standard_terminal_e_tolerance", 5.0e-3))
        if is_standard_mode(resolved_mode)
        else 1.0e-3
    )
    max_dur_lim = float(cfg["burn_limit"]["max_total_burn_time_min"])

    pass_rates = {
        "overall_hard_constraint_pass_rate": round(sum(1 for s in samples if s["hard_constraint_passed"]) / float(n_samples), 4),
        "a_ok_rate": round(sum(1 for s in samples if abs(s["a_err_km"]) <= float(tol["a_km"])) / float(n_samples), 4),
        "e_ok_rate": round(sum(1 for s in samples if s["e"] <= e_tol) / float(n_samples), 4),
        "i_ok_rate": round(sum(1 for s in samples if abs(s["i_err_deg"]) <= float(tol["i_deg"])) / float(n_samples), 4),
        "lon_ok_rate": round(sum(1 for s in samples if abs(s["lon_err_deg"]) <= lon_tol) / float(n_samples), 4),
        "duration_ok_rate": round(sum(1 for s in samples if s["max_burn_duration_min"] <= max_dur_lim + 1.0e-6) / float(n_samples), 4),
    }

    nom_prop = float(continuous_result.total_propellant_kg)
    prop_stats = statistics["total_propellant_kg"]
    p99_margin = max(0.0, float(prop_stats["p99"]) - nom_prop)
    sigma3_margin = max(0.0, float(prop_stats["bound_3sigma"]) - nom_prop)
    propellant_margin_recommendation = {
        "nominal_propellant_kg": round(nom_prop, 4),
        "mean_propellant_kg": round(float(prop_stats["mean"]), 4),
        "std_propellant_kg": round(float(prop_stats["std"]), 4),
        "p99_propellant_kg": round(float(prop_stats["p99"]), 4),
        "p99_margin_kg": round(p99_margin, 4),
        "sigma3_propellant_kg": round(float(prop_stats["bound_3sigma"]), 4),
        "sigma3_margin_kg": round(sigma3_margin, 4),
        "recommended_margin_kg": round(max(p99_margin, sigma3_margin), 4),
    }

    def _worst_entry(key: str, *, use_abs: bool = True) -> dict[str, Any]:
        worst = max(samples, key=lambda s: abs(float(s[key])) if use_abs else float(s[key]))
        return {
            "sample_index": int(worst["sample_index"]),
            "value": round(float(worst[key]), 6),
            "hard_constraint_passed": bool(worst["hard_constraint_passed"]),
        }

    worst_case_samples = {
        "max_abs_a_err_km": _worst_entry("a_err_km", use_abs=True),
        "max_e": _worst_entry("e", use_abs=False),
        "max_abs_i_err_deg": _worst_entry("i_err_deg", use_abs=True),
        "max_abs_lon_err_deg": _worst_entry("lon_err_deg", use_abs=True),
        "max_total_propellant_kg": _worst_entry("total_propellant_kg", use_abs=False),
    }

    csv_path_str = ""
    do_csv = bool(export_csv) if export_csv is not None else (output_dir is not None)
    if do_csv and output_dir is not None:
        out_p = Path(output_dir).expanduser().resolve() / "monte_carlo_samples.csv"
        csv_path_str = str(_export_mc_csv(samples, out_p))

    out: dict[str, Any] = {
        "num_samples": n_samples,
        "dynamics": dyn_norm,
        "guidance_mode": guid_norm,
        "mission_mode": resolved_mode,
        "seed": int(seed),
        "workers_used": int(effective_workers),
        "dispersions": disp,
        "statistics": statistics,
        "pass_rates": pass_rates,
        "propellant_margin_recommendation": propellant_margin_recommendation,
        "worst_case_samples": worst_case_samples,
        "artifacts": {"samples_csv": csv_path_str},
    }
    if include_samples:
        out["samples"] = samples
    return out
