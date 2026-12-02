"""HPOP verification and differential-corrector fine-tuning for continuous-thrust strategies.

Supports both:
  - ``supersync_5burn`` (4A+1P): MV1~MV3 cutoff-to-target-a tracking, MV4 (start_s, yaw, target_a)
    phasing/inclination/perigee-altitude closure, MV5 near-perigee eccentricity minimization.
  - ``standard_4burn`` (4A): MV1~MV2 cutoff-to-target-a tracking, MV3 target-a longitude closure,
    MV4 apogee/equatorial-node circularization + inclination closure.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable

import numpy as np

try:
    from scipy.integrate import ode as scipy_ode
    from scipy.integrate import solve_ivp as scipy_solve_ivp
except Exception:  # pragma: no cover
    scipy_ode = None
    scipy_solve_ivp = None

from smart.services.maneuver_strategy.config import (
    MISSION_MODE_STANDARD_4BURN,
    MISSION_MODE_STANDARD_NA,
    MISSION_MODE_SUPERSYNC_5BURN,
    MISSION_MODE_SUPERSYNC_NA1P,
    _burn_longitude_window,
    _has_per_burn_longitude_window,
    _linear_range_excess,
    _terminal_raan_constraint,
    _terminal_raan_delta_constraint,
    is_standard_mode,
    is_supersync_mode,
    normalize_design_maneuver_strategy_payload,
    resolve_mission_mode,
)
from smart.services.maneuver_strategy.constants import G0_M_S2
from smart.services.maneuver_strategy.constraints import evaluate_continuous_hard_constraints
from smart.services.maneuver_strategy.hpop_force_model import (
    active_earth_fixed_frame_at_et,
    ensure_hpop_spice_loaded,
    hpop_accel_km_s2_fast,
    j2000_to_itrf93_rot_tuple,
    normalize_hpop_config,
    utc_to_et,
)
from smart.services.maneuver_strategy.models import (
    ContinuousThrustManeuverParameter,
    ContinuousThrustOptimizationResult,
)
from smart.services.maneuver_strategy.propagator import (
    _in_window,
    _initial_raan_deg,
    _initial_state_km,
    _rv_to_coe,
    _vis_viva_period_s,
    _window_distance,
    _wrap180,
)
from smart.services.thrust_direction import (
    ATTITUDE_MODE_INERTIAL_FIXED,
    ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    ATTITUDE_MODE_VNC_FIXED,
    INERTIAL_ANCHOR_IGNITION,
    local_horizontal_dir_tuple,
    local_horizontal_yaw_direction,
    normalize_attitude_mode,
    resolve_burn_attitude_mode,
    resolve_inertial_anchor,
    vnc_dir_tuple,
)


def _hpop_longitude_deg_e(r_icrf_km: np.ndarray, epoch_et: float) -> float:
    r00, r01, r02, r10, r11, r12, _r20, _r21, _r22 = j2000_to_itrf93_rot_tuple(float(epoch_et))
    rx, ry, rz = float(r_icrf_km[0]), float(r_icrf_km[1]), float(r_icrf_km[2])
    ix = r00 * rx + r01 * ry + r02 * rz
    iy = r10 * rx + r11 * ry + r12 * rz
    return math.degrees(math.atan2(iy, ix)) % 360.0


def _local_horizontal_dir_vec(rx: float, ry: float, rz: float, yaw_cos: float, yaw_sin: float) -> tuple[float, float, float]:
    r_xy = math.hypot(rx, ry)
    if r_xy > 1.0e-12:
        ex, ey, ez = -ry / r_xy, rx / r_xy, 0.0
    else:
        ex, ey, ez = 0.0, 1.0, 0.0
    r_norm = math.sqrt(rx * rx + ry * ry + rz * rz)
    inv_r = 1.0 / max(r_norm, 1.0e-12)
    rxh, ryh, rzh = rx * inv_r, ry * inv_r, rz * inv_r
    # south = east x r_hat
    sx = ey * rzh - ez * ryh
    sy = ez * rxh - ex * rzh
    sz = ex * ryh - ey * rxh
    sn = math.sqrt(sx * sx + sy * sy + sz * sz)
    if sn > 1.0e-12:
        inv_s = 1.0 / sn
        sx, sy, sz = sx * inv_s, sy * inv_s, sz * inv_s
    ux = yaw_cos * ex + yaw_sin * sx
    uy = yaw_cos * ey + yaw_sin * sy
    uz = yaw_cos * ez + yaw_sin * sz
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    if un > 1.0e-12:
        inv_u = 1.0 / un
        return ux * inv_u, uy * inv_u, uz * inv_u
    return ex, ey, ez


def _unpack_hpop_params(hpop_cfg: dict[str, Any], mu_km3_s2: float, re_km: float) -> dict[str, Any]:
    return {
        "lmax": int(hpop_cfg["gravity_lmax"]),
        "third_body_enabled": bool(hpop_cfg["third_body_enabled"]),
        "srp_enabled": bool(hpop_cfg["srp_enabled"]),
        "srp_shadow_enabled": bool(hpop_cfg["srp_shadow_enabled"]),
        "srp_area_m2": float(hpop_cfg["srp_area_m2"]),
        "srp_cr": float(hpop_cfg["srp_cr"]),
        "drag_enabled": bool(hpop_cfg["drag_enabled"]),
        "drag_area_m2": float(hpop_cfg["drag_area_m2"]),
        "drag_cd": float(hpop_cfg["drag_cd"]),
        "body_cache_step_s": float(hpop_cfg["body_cache_step_s"]),
        "mu_m3_s2": float(mu_km3_s2) * 1.0e9,
        "r_earth_m": float(re_km) * 1000.0,
    }


def _hpop_rk4_low_thrust_step(
    st: tuple[float, float, float, float, float, float, float],
    t_s: float,
    dt_s: float,
    yaw_cos: float,
    yaw_sin: float,
    thrust_n: float,
    mdot_kg_s: float,
    *,
    t0_et: float,
    hpop_cfg: dict[str, Any],
    mu_km3_s2: float,
    re_km: float,
    hp_kw: dict[str, Any] | None = None,
    attitude_mode: str = ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    fixed_dir: tuple[float, float, float] | None = None,
    pitch_cos: float = 1.0,
    pitch_sin: float = 0.0,
) -> tuple[float, float, float, float, float, float, float]:
    kw = hp_kw if hp_kw is not None else _unpack_hpop_params(hpop_cfg, mu_km3_s2, re_km)
    lmax = kw["lmax"]
    tb_en = kw["third_body_enabled"]
    srp_en = kw["srp_enabled"]
    srp_sh = kw["srp_shadow_enabled"]
    srp_a = kw["srp_area_m2"]
    srp_cr = kw["srp_cr"]
    drag_en = kw["drag_enabled"]
    drag_a = kw["drag_area_m2"]
    drag_cd = kw["drag_cd"]
    bc_step = kw["body_cache_step_s"]
    mu_m3 = kw["mu_m3_s2"]
    re_m = kw["r_earth_m"]

    def deriv(s: tuple[float, float, float, float, float, float, float], cur_t_s: float) -> tuple[float, float, float, float, float, float, float]:
        rx, ry, rz, vx, vy, vz, mk = s
        mk_safe = mk if mk > 1.0 else 1.0
        ax, ay, az = hpop_accel_km_s2_fast(
            rx,
            ry,
            rz,
            vx,
            vy,
            vz,
            t0_et + cur_t_s,
            mass_kg=mk_safe,
            lmax=lmax,
            third_body_enabled=tb_en,
            srp_enabled=srp_en,
            srp_shadow_enabled=srp_sh,
            srp_area_m2=srp_a,
            srp_cr=srp_cr,
            drag_enabled=drag_en,
            drag_area_m2=drag_a,
            drag_cd=drag_cd,
            body_cache_step_s=bc_step,
            mu_m3_s2=mu_m3,
            r_earth_m=re_m,
        )
        if thrust_n > 0.0 and mk > 1.0:
            if fixed_dir is not None:
                ux, uy, uz = fixed_dir
            elif attitude_mode == ATTITUDE_MODE_VNC_FIXED:
                ux, uy, uz = vnc_dir_tuple(rx, ry, rz, vx, vy, vz, yaw_cos, yaw_sin, pitch_cos, pitch_sin)
            elif pitch_sin != 0.0:
                ux, uy, uz = local_horizontal_dir_tuple(rx, ry, rz, yaw_cos, yaw_sin, pitch_cos, pitch_sin)
            else:
                ux, uy, uz = _local_horizontal_dir_vec(rx, ry, rz, yaw_cos, yaw_sin)
            a_th = thrust_n / (1000.0 * mk)
            ax += a_th * ux
            ay += a_th * uy
            az += a_th * uz
        return vx, vy, vz, ax, ay, az, mdot_kg_s

    k1 = deriv(st, t_s)
    h2 = 0.5 * dt_s
    s2 = (
        st[0] + h2 * k1[0],
        st[1] + h2 * k1[1],
        st[2] + h2 * k1[2],
        st[3] + h2 * k1[3],
        st[4] + h2 * k1[4],
        st[5] + h2 * k1[5],
        max(1.0, st[6] + h2 * k1[6]),
    )
    k2 = deriv(s2, t_s + h2)
    s3 = (
        st[0] + h2 * k2[0],
        st[1] + h2 * k2[1],
        st[2] + h2 * k2[2],
        st[3] + h2 * k2[3],
        st[4] + h2 * k2[4],
        st[5] + h2 * k2[5],
        max(1.0, st[6] + h2 * k2[6]),
    )
    k3 = deriv(s3, t_s + h2)
    s4 = (
        st[0] + dt_s * k3[0],
        st[1] + dt_s * k3[1],
        st[2] + dt_s * k3[2],
        st[3] + dt_s * k3[3],
        st[4] + dt_s * k3[4],
        st[5] + dt_s * k3[5],
        max(1.0, st[6] + dt_s * k3[6]),
    )
    k4 = deriv(s4, t_s + dt_s)
    c6 = dt_s / 6.0
    return (
        st[0] + c6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        st[1] + c6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        st[2] + c6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        st[3] + c6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]),
        st[4] + c6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4]),
        st[5] + c6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5]),
        max(1.0, st[6] + c6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6])),
    )


def _hpop_propagate_coast(
    config: dict[str, Any],
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    t_start_s: float,
    t_end_s: float,
    mass_kg: float,
    *,
    t0_et: float,
    hpop_cfg: dict[str, Any],
    sample_interval_s: float | None = None,
    sample_sink: Callable[[float, float, float, float, float, float, float, float, str, bool, float | None], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if abs(t_end_s - t_start_s) <= 1.0e-9:
        return np.asarray(r_km, dtype=np.float64).copy(), np.asarray(v_km_s, dtype=np.float64).copy()

    earth = config["earth"]
    mu = float(earth["mu_km3_s2"])
    re_km = float(earth["Re_km"])
    rtol = float(hpop_cfg["coast_rtol"])
    atol = float(hpop_cfg["coast_atol"])
    m_fixed = max(1.0, float(mass_kg))
    kw = _unpack_hpop_params(hpop_cfg, mu, re_km)
    lmax = kw["lmax"]
    tb_en = kw["third_body_enabled"]
    srp_en = kw["srp_enabled"]
    srp_sh = kw["srp_shadow_enabled"]
    srp_a = kw["srp_area_m2"]
    srp_cr = kw["srp_cr"]
    drag_en = kw["drag_enabled"]
    drag_a = kw["drag_area_m2"]
    drag_cd = kw["drag_cd"]
    bc_step = kw["body_cache_step_s"]
    mu_m3 = kw["mu_m3_s2"]
    re_m = kw["r_earth_m"]

    def rhs(t_cur: float, y: np.ndarray) -> list[float]:
        vx = float(y[3])
        vy = float(y[4])
        vz = float(y[5])
        ax, ay, az = hpop_accel_km_s2_fast(
            float(y[0]),
            float(y[1]),
            float(y[2]),
            vx,
            vy,
            vz,
            t0_et + float(t_cur),
            mass_kg=m_fixed,
            lmax=lmax,
            third_body_enabled=tb_en,
            srp_enabled=srp_en,
            srp_shadow_enabled=srp_sh,
            srp_area_m2=srp_a,
            srp_cr=srp_cr,
            drag_enabled=drag_en,
            drag_area_m2=drag_a,
            drag_cd=drag_cd,
            body_cache_step_s=bc_step,
            mu_m3_s2=mu_m3,
            r_earth_m=re_m,
        )
        return [vx, vy, vz, ax, ay, az]

    y0 = [
        float(r_km[0]),
        float(r_km[1]),
        float(r_km[2]),
        float(v_km_s[0]),
        float(v_km_s[1]),
        float(v_km_s[2]),
    ]
    period_s = _vis_viva_period_s(y0, mu)
    max_step = max(120.0, min(3600.0, period_s / 10.0)) if period_s is not None else 600.0

    # Use solve_ivp(DOP853) with dense-output t_eval when recording orbit history so DOP853 keeps full adaptive steps
    if sample_sink is not None and sample_interval_s is not None and t_end_s > t_start_s and scipy_solve_ivp is not None:
        next_s = math.ceil(float(t_start_s) / float(sample_interval_s)) * float(sample_interval_s)
        if next_s <= t_start_s + 1.0e-6:
            next_s += float(sample_interval_s)
        t_samples: list[float] = []
        t_cursor = next_s
        while t_cursor < t_end_s - 1.0e-6:
            t_samples.append(t_cursor)
            t_cursor += float(sample_interval_s)
        t_eval = np.asarray(t_samples + [float(t_end_s)], dtype=np.float64)
        sol = scipy_solve_ivp(
            rhs,
            (float(t_start_s), float(t_end_s)),
            y0,
            method="DOP853",
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )
        if not sol.success or sol.y.shape[1] != t_eval.size:
            raise RuntimeError(f"HPOP DOP853 coast integration failed: {sol.message}")
        y_mat = sol.y
        for idx_s, ts_val in enumerate(t_samples):
            sample_sink(
                ts_val,
                float(y_mat[0, idx_s]),
                float(y_mat[1, idx_s]),
                float(y_mat[2, idx_s]),
                float(y_mat[3, idx_s]),
                float(y_mat[4, idx_s]),
                float(y_mat[5, idx_s]),
                m_fixed,
                "coast",
                False,
                None,
            )
        return (
            np.array([float(y_mat[0, -1]), float(y_mat[1, -1]), float(y_mat[2, -1])], dtype=np.float64),
            np.array([float(y_mat[3, -1]), float(y_mat[4, -1]), float(y_mat[5, -1])], dtype=np.float64),
        )

    if scipy_ode is not None:
        solver = scipy_ode(rhs).set_integrator(
            "dop853",
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            nsteps=200000,
        )
        solver.set_initial_value(y0, float(t_start_s))
        if sample_sink is not None and sample_interval_s is not None and t_end_s > t_start_s:
            next_s = math.ceil(float(t_start_s) / float(sample_interval_s)) * float(sample_interval_s)
            if next_s <= t_start_s + 1.0e-6:
                next_s += float(sample_interval_s)
            while next_s < t_end_s - 1.0e-6:
                yv = solver.integrate(next_s)
                sample_sink(next_s, float(yv[0]), float(yv[1]), float(yv[2]), float(yv[3]), float(yv[4]), float(yv[5]), m_fixed, "coast", False, None)
                next_s += float(sample_interval_s)
        yv = solver.integrate(float(t_end_s))
        return np.array([float(yv[0]), float(yv[1]), float(yv[2])], dtype=np.float64), np.array([float(yv[3]), float(yv[4]), float(yv[5])], dtype=np.float64)

    # Pure-RK4 fallback
    st = (y0[0], y0[1], y0[2], y0[3], y0[4], y0[5], m_fixed)
    cur_t = float(t_start_s)
    direction = 1.0 if t_end_s >= t_start_s else -1.0
    step_mag = 60.0
    while direction * (t_end_s - cur_t) > 1.0e-9:
        dt = direction * min(step_mag, abs(t_end_s - cur_t))
        st = _hpop_rk4_low_thrust_step(
            st, cur_t, dt, 1.0, 0.0, 0.0, 0.0,
            t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km,
        )
        cur_t += dt
    return np.array(st[:3], dtype=np.float64), np.array(st[3:6], dtype=np.float64)


def _hpop_interp_r_from_traj(traj: list[tuple[float, float, float, float]], t_target: float) -> np.ndarray:
    if not traj:
        return np.asarray([1.0, 0.0, 0.0], dtype=float)
    if t_target <= traj[0][0]:
        return np.asarray(traj[0][1:4], dtype=float)
    if t_target >= traj[-1][0]:
        return np.asarray(traj[-1][1:4], dtype=float)
    for idx in range(len(traj) - 1):
        t0, x0, y0, z0 = traj[idx]
        t1, x1, y1, z1 = traj[idx + 1]
        if t0 <= t_target <= t1:
            dt = t1 - t0
            a = 0.0 if dt <= 1.0e-12 else (t_target - t0) / dt
            return np.asarray([x0 + a * (x1 - x0), y0 + a * (y1 - y0), z0 + a * (z1 - z0)], dtype=float)
    return np.asarray(traj[-1][1:4], dtype=float)


def _hpop_burn_to_target_metric_pass(
    config: dict[str, Any],
    r_start_km: np.ndarray,
    v_start_km_s: np.ndarray,
    mass_start_kg: float,
    burn_start_s: float,
    target_val_km: float,
    yaw_deg: float,
    *,
    metric: str = "a",
    t0_et: float,
    hpop_cfg: dict[str, Any],
    step_s: float,
    burn_index: int,
    attitude_mode: str,
    fixed_dir: tuple[float, float, float] | None,
    record_traj: bool = False,
) -> tuple[dict[str, Any] | None, list[tuple[float, float, float, float]]]:
    """Single-pass HPOP finite-thrust settle+main burn until osculating metric hits target_val_km."""
    earth = config["earth"]
    engine = config["engine"]
    burn_limit = config["burn_limit"]
    mu = float(earth["mu_km3_s2"])
    re_km = float(earth["Re_km"])
    hp_kw = _unpack_hpop_params(hpop_cfg, mu, re_km)

    use_settling = bool(engine.get("use_settling", True))
    settle_thrust_n = max(0.0, float(engine["F_set_N"]))
    settle_isp_s = max(1.0, float(engine["Isp_set_s"]))
    settle_s = float(engine["tau_set_s"]) if (use_settling and settle_thrust_n > 0.0) else 0.0
    main_thrust_n = max(0.0, float(engine["F_main_N"]))
    main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))

    max_burn_s = max(float(burn_limit["max_total_burn_time_min"]) * 60.0 * 1.45, 7200.0)
    yaw_rad = math.radians(float(yaw_deg))
    yaw_cos = math.cos(yaw_rad)
    yaw_sin = math.sin(yaw_rad)

    def _eval_metric(s: tuple[float, ...]) -> float:
        rx, ry, rz, vx, vy, vz = s[0], s[1], s[2], s[3], s[4], s[5]
        r_m = math.sqrt(rx * rx + ry * ry + rz * rz)
        v2 = vx * vx + vy * vy + vz * vz
        energy = 0.5 * v2 - mu / max(r_m, 1.0e-9)
        if energy >= -1.0e-12:
            return 1.0e12
        a_km = -mu / (2.0 * energy)
        if metric == "a":
            return a_km
        rv = rx * vx + ry * vy + rz * vz
        c1 = v2 - mu / max(r_m, 1.0e-9)
        ex = (c1 * rx - rv * vx) / mu
        ey = (c1 * ry - rv * vy) / mu
        ez = (c1 * rz - rv * vz) / mu
        e_val = math.sqrt(ex * ex + ey * ey + ez * ez)
        if metric == "rp":
            return a_km * (1.0 - e_val)
        return a_km * (1.0 + e_val)

    st = (
        float(r_start_km[0]),
        float(r_start_km[1]),
        float(r_start_km[2]),
        float(v_start_km_s[0]),
        float(v_start_km_s[1]),
        float(v_start_km_s[2]),
        max(1.0, float(mass_start_kg)),
    )
    m_init = _eval_metric(st)
    increasing = float(target_val_km) >= m_init
    t_cur = float(burn_start_s)
    elapsed_burn = 0.0
    traj: list[tuple[float, float, float, float]] = [(t_cur, st[0], st[1], st[2])] if record_traj else []

    # Settle phase
    if settle_s > 0.0:
        mdot_set = -settle_thrust_n / (settle_isp_s * G0_M_S2)
        rem_set = settle_s
        while rem_set > 1.0e-9:
            dt = min(step_s, rem_set)
            st = _hpop_rk4_low_thrust_step(
                st, t_cur, dt, yaw_cos, yaw_sin, settle_thrust_n, mdot_set,
                t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km, hp_kw=hp_kw,
                attitude_mode=attitude_mode, fixed_dir=fixed_dir,
            )
            t_cur += dt
            elapsed_burn += dt
            rem_set -= dt
            if record_traj:
                traj.append((t_cur, st[0], st[1], st[2]))
    settle_end_s = t_cur
    mass_after_settle = st[6]

    # Main burn phase until target_val_km crossing
    mdot_main = -main_thrust_n / (main_isp_s * G0_M_S2) if main_thrust_n > 0.0 else 0.0
    m_prev = _eval_metric(st)
    crossed = (m_prev >= target_val_km) if increasing else (m_prev <= target_val_km)

    while not crossed and elapsed_burn < max_burn_s:
        dt = min(step_s, max_burn_s - elapsed_burn)
        prev_st = st
        prev_t = t_cur
        nxt_st = _hpop_rk4_low_thrust_step(
            st, t_cur, dt, yaw_cos, yaw_sin, main_thrust_n, mdot_main,
            t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km, hp_kw=hp_kw,
            attitude_mode=attitude_mode, fixed_dir=fixed_dir,
        )
        m_nxt = _eval_metric(nxt_st)
        hit = (m_nxt >= target_val_km) if increasing else (m_nxt <= target_val_km)
        if hit:
            lo_dt, hi_dt = 0.0, dt
            best_st = nxt_st
            best_dt = dt
            for _ in range(14):
                mid_dt = 0.5 * (lo_dt + hi_dt)
                mid_st = _hpop_rk4_low_thrust_step(
                    prev_st, prev_t, mid_dt, yaw_cos, yaw_sin, main_thrust_n, mdot_main,
                    t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km, hp_kw=hp_kw,
                    attitude_mode=attitude_mode, fixed_dir=fixed_dir,
                )
                m_mid = _eval_metric(mid_st)
                if abs(m_mid - target_val_km) <= 1.0e-5:
                    best_st, best_dt = mid_st, mid_dt
                    break
                if (m_mid >= target_val_km) == increasing:
                    hi_dt = mid_dt
                    best_st, best_dt = mid_st, mid_dt
                else:
                    lo_dt = mid_dt
            st = best_st
            t_cur = prev_t + best_dt
            elapsed_burn += best_dt
            if record_traj:
                traj.append((t_cur, st[0], st[1], st[2]))
            crossed = True
            break
        st = nxt_st
        t_cur = prev_t + dt
        elapsed_burn += dt
        if record_traj:
            traj.append((t_cur, st[0], st[1], st[2]))
        m_prev = m_nxt

    if not crossed:
        return None, traj

    r_cut = np.array(st[:3], dtype=np.float64)
    v_cut = np.array(st[3:6], dtype=np.float64)
    m_cut = max(1.0, float(st[6]))
    post_a, post_e, post_i_rad, post_raan_rad, *_ = _rv_to_coe(r_cut, v_cut, mu=mu)
    ig_lon = _hpop_longitude_deg_e(r_start_km, t0_et + burn_start_s)
    cut_lon = _hpop_longitude_deg_e(r_cut, t0_et + t_cur)
    dv_set = settle_isp_s * G0_M_S2 * math.log(max(1.0, mass_start_kg) / max(1.0, mass_after_settle)) if settle_s > 0.0 else 0.0
    dv_main = main_isp_s * G0_M_S2 * math.log(max(1.0, mass_after_settle) / m_cut) if mass_after_settle > m_cut else 0.0
    return {
        "burn_start_s": float(burn_start_s),
        "settle_end_s": float(settle_end_s),
        "cutoff_s": float(t_cur),
        "yaw_angle_deg": float(yaw_deg),
        "ignition_longitude_deg_e": ig_lon,
        "cutoff_longitude_deg_e": cut_lon,
        "delta_v_mps": float(dv_set + dv_main),
        "total_burn_time_s": float(t_cur - burn_start_s),
        "settle_duration_s": float(settle_s),
        "orbit_control_duration_s": max(0.0, float(t_cur - settle_end_s)),
        "propellant_kg": max(0.0, float(mass_start_kg) - m_cut),
        "post_a_km": float(post_a),
        "post_e": float(post_e),
        "post_i_deg": math.degrees(post_i_rad),
        "post_raan_deg": math.degrees(post_raan_rad) % 360.0,
        "post_mass_kg": m_cut,
        "duration_ok": (t_cur - burn_start_s) <= float(burn_limit["max_total_burn_time_min"]) * 60.0 + 1.0e-9,
        "longitude_ok": _in_window(cut_lon, _burn_longitude_window(config, burn_index, kind="planning")),
        "r_cutoff": r_cut,
        "v_cutoff": v_cut,
        "attitude_mode": attitude_mode,
        "inertial_thrust_unit_j2000": list(fixed_dir) if fixed_dir is not None else None,
    }, traj


def _hpop_burn_to_target_metric(
    config: dict[str, Any],
    r_start_km: np.ndarray,
    v_start_km_s: np.ndarray,
    mass_start_kg: float,
    burn_start_s: float,
    target_val_km: float,
    yaw_deg: float,
    *,
    metric: str = "a",
    t0_et: float,
    hpop_cfg: dict[str, Any],
    step_s: float,
    burn_index: int,
    attitude_mode: str | None = None,
    inertial_thrust_unit_j2000: tuple[float, float, float] | list[float] | None = None,
) -> dict[str, Any] | None:
    """Integrate a finite-thrust settle+main burn under HPOP until osculating metric ('a'|'rp'|'ra') hits target_val_km."""
    att_mode = (
        normalize_attitude_mode(attitude_mode)
        if attitude_mode not in (None, "")
        else resolve_burn_attitude_mode(config, burn_index)
    )
    if att_mode != ATTITUDE_MODE_INERTIAL_FIXED:
        res, _ = _hpop_burn_to_target_metric_pass(
            config, r_start_km, v_start_km_s, mass_start_kg, burn_start_s, target_val_km, yaw_deg,
            metric=metric, t0_et=t0_et, hpop_cfg=hpop_cfg, step_s=step_s, burn_index=burn_index,
            attitude_mode=att_mode, fixed_dir=None, record_traj=False,
        )
        return res

    if inertial_thrust_unit_j2000 is not None and len(inertial_thrust_unit_j2000) == 3:
        ux, uy, uz = float(inertial_thrust_unit_j2000[0]), float(inertial_thrust_unit_j2000[1]), float(inertial_thrust_unit_j2000[2])
        un = math.sqrt(ux * ux + uy * uy + uz * uz)
        if un > 1.0e-12:
            res, _ = _hpop_burn_to_target_metric_pass(
                config, r_start_km, v_start_km_s, mass_start_kg, burn_start_s, target_val_km, yaw_deg,
                metric=metric, t0_et=t0_et, hpop_cfg=hpop_cfg, step_s=step_s, burn_index=burn_index,
                attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED, fixed_dir=(ux / un, uy / un, uz / un), record_traj=False,
            )
            return res

    anchor = resolve_inertial_anchor(config)
    if anchor == INERTIAL_ANCHOR_IGNITION:
        u0 = local_horizontal_yaw_direction(r_start_km, yaw_deg)
        u0n = float(np.linalg.norm(u0))
        fdir = (float(u0[0]) / u0n, float(u0[1]) / u0n, float(u0[2]) / u0n) if u0n > 1.0e-12 else (1.0, 0.0, 0.0)
        res, _ = _hpop_burn_to_target_metric_pass(
            config, r_start_km, v_start_km_s, mass_start_kg, burn_start_s, target_val_km, yaw_deg,
            metric=metric, t0_et=t0_et, hpop_cfg=hpop_cfg, step_s=step_s, burn_index=burn_index,
            attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED, fixed_dir=fdir, record_traj=False,
        )
        return res

    est, traj1 = _hpop_burn_to_target_metric_pass(
        config, r_start_km, v_start_km_s, mass_start_kg, burn_start_s, target_val_km, yaw_deg,
        metric=metric, t0_et=t0_et, hpop_cfg=hpop_cfg, step_s=max(float(step_s), 60.0), burn_index=burn_index,
        attitude_mode=ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW, fixed_dir=None, record_traj=True,
    )
    if est is None:
        return None
    mid_s = 0.5 * (float(burn_start_s) + float(est["settle_duration_s"]) + float(est["cutoff_s"]))
    r_mid = _hpop_interp_r_from_traj(traj1, mid_s)
    u1 = local_horizontal_yaw_direction(r_mid, yaw_deg)
    u1n = float(np.linalg.norm(u1))
    fdir = (float(u1[0]) / u1n, float(u1[1]) / u1n, float(u1[2]) / u1n) if u1n > 1.0e-12 else (1.0, 0.0, 0.0)
    res2, traj2 = _hpop_burn_to_target_metric_pass(
        config, r_start_km, v_start_km_s, mass_start_kg, burn_start_s, target_val_km, yaw_deg,
        metric=metric, t0_et=t0_et, hpop_cfg=hpop_cfg, step_s=step_s, burn_index=burn_index,
        attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED, fixed_dir=fdir, record_traj=True,
    )
    if res2 is None:
        return None
    mid_s2 = 0.5 * (float(burn_start_s) + float(res2["settle_duration_s"]) + float(res2["cutoff_s"]))
    r_mid2 = _hpop_interp_r_from_traj(traj2, mid_s2)
    u2 = local_horizontal_yaw_direction(r_mid2, yaw_deg)
    u2n = float(np.linalg.norm(u2))
    if u2n > 1.0e-12:
        fdir2 = (float(u2[0]) / u2n, float(u2[1]) / u2n, float(u2[2]) / u2n)
        dot_val = max(-1.0, min(1.0, fdir[0] * fdir2[0] + fdir[1] * fdir2[1] + fdir[2] * fdir2[2]))
        if math.degrees(math.acos(dot_val)) > 0.01:
            res3, _ = _hpop_burn_to_target_metric_pass(
                config, r_start_km, v_start_km_s, mass_start_kg, burn_start_s, target_val_km, yaw_deg,
                metric=metric, t0_et=t0_et, hpop_cfg=hpop_cfg, step_s=step_s, burn_index=burn_index,
                attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED, fixed_dir=fdir2, record_traj=False,
            )
            if res3 is not None:
                return res3
    return res2


def _hpop_burn_to_target_a(
    config: dict[str, Any],
    r_start_km: np.ndarray,
    v_start_km_s: np.ndarray,
    mass_start_kg: float,
    burn_start_s: float,
    target_a_km: float,
    yaw_deg: float,
    *,
    t0_et: float,
    hpop_cfg: dict[str, Any],
    step_s: float,
    burn_index: int,
) -> dict[str, Any] | None:
    return _hpop_burn_to_target_metric(
        config,
        r_start_km,
        v_start_km_s,
        mass_start_kg,
        burn_start_s,
        target_a_km,
        yaw_deg,
        metric="a",
        t0_et=t0_et,
        hpop_cfg=hpop_cfg,
        step_s=step_s,
        burn_index=burn_index,
    )


def _find_hpop_apsis_near(
    config: dict[str, Any],
    r_ref_km: np.ndarray,
    v_ref_km_s: np.ndarray,
    t_ref_s: float,
    t_guess_s: float,
    mass_kg: float,
    *,
    t0_et: float,
    hpop_cfg: dict[str, Any],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Find the exact apsis (r · v = 0) nearest to ``t_guess_s`` under HPOP."""
    r_g, v_g = _hpop_propagate_coast(
        config, r_ref_km, v_ref_km_s, t_ref_s, t_guess_s, mass_kg,
        t0_et=t0_et, hpop_cfg=hpop_cfg,
    )
    rv0 = float(np.dot(r_g, v_g))
    if abs(rv0) <= 1.0e-4:
        return t_guess_s, r_g, v_g

    t_a, rv_a = t_guess_s, rv0
    t_b = t_guess_s + 120.0
    r_b, v_b = _hpop_propagate_coast(
        config, r_g, v_g, t_guess_s, t_b, mass_kg,
        t0_et=t0_et, hpop_cfg=hpop_cfg,
    )
    rv_b = float(np.dot(r_b, v_b))
    for _ in range(8):
        if abs(rv_b - rv_a) <= 1.0e-12:
            break
        dt_step = -rv_b * (t_b - t_a) / (rv_b - rv_a)
        dt_step = max(-1800.0, min(1800.0, dt_step))
        t_c = max(t_ref_s + 10.0, t_b + dt_step)
        r_c, v_c = _hpop_propagate_coast(
            config, r_b, v_b, t_b, t_c, mass_kg,
            t0_et=t0_et, hpop_cfg=hpop_cfg,
        )
        rv_c = float(np.dot(r_c, v_c))
        t_a, rv_a = t_b, rv_b
        t_b, rv_b, r_b, v_b = t_c, rv_c, r_c, v_c
        if abs(rv_b) <= 1.0e-3 or abs(dt_step) <= 0.1:
            break
    return t_b, r_b, v_b


def _build_hpop_orbit_history_rows(
    config: dict[str, Any],
    raw_samples: list[
        tuple[float, float, float, float, float, float, float, float, str, bool, float | None, str, tuple[float, float, float] | None]
    ],
    *,
    t0_et: float,
) -> list[dict[str, Any]]:
    mu = float(config["earth"]["mu_km3_s2"])
    re_km = float(config["earth"]["Re_km"])
    ensure_hpop_spice_loaded()
    import spiceypy as spice

    nan_val = float("nan")
    rows: list[dict[str, Any]] = []
    for t_s, rx, ry, rz, vx, vy, vz, mk, phase, is_event, yaw_opt, att_mode_opt, fixed_dir_opt in raw_samples:
        r_arr = np.array([rx, ry, rz], dtype=np.float64)
        v_arr = np.array([vx, vy, vz], dtype=np.float64)
        a_km, e_val, inc_rad, raan_rad, argp_rad, _mean_rad, true_rad = _rv_to_coe(r_arr, v_arr, mu=mu)
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = j2000_to_itrf93_rot_tuple(t0_et + t_s)
        ix = r00 * rx + r01 * ry + r02 * rz
        iy = r10 * rx + r11 * ry + r12 * rz
        iz = r20 * rx + r21 * ry + r22 * rz
        lon_deg_e = math.degrees(math.atan2(iy, ix)) % 360.0
        sub_lon_deg = _wrap180(lon_deg_e)
        radius = math.sqrt(rx * rx + ry * ry + rz * rz)
        lat_deg = math.degrees(math.asin(max(-1.0, min(1.0, iz / max(radius, 1.0e-9)))))
        alt_km = radius - re_km

        if yaw_opt is not None:
            yaw_rad = math.radians(float(yaw_opt))
            if fixed_dir_opt is not None:
                ux, uy, uz = fixed_dir_opt
            elif att_mode_opt == ATTITUDE_MODE_VNC_FIXED:
                ux, uy, uz = vnc_dir_tuple(rx, ry, rz, vx, vy, vz, math.cos(yaw_rad), math.sin(yaw_rad))
            else:
                ux, uy, uz = _local_horizontal_dir_vec(rx, ry, rz, math.cos(yaw_rad), math.sin(yaw_rad))
            uix = r00 * ux + r01 * uy + r02 * uz
            uiy = r10 * ux + r11 * uy + r12 * uz
            uiz = r20 * ux + r21 * uy + r22 * uz
            u_norm = math.sqrt(uix * uix + uiy * uiy + uiz * uiz)
            if u_norm > 1.0e-12:
                thrust_lon = _wrap180(math.degrees(math.atan2(uiy, uix)))
                thrust_lat = math.degrees(math.asin(max(-1.0, min(1.0, uiz / u_norm))))
            else:
                thrust_lon = thrust_lat = nan_val
            alpha_out = float(yaw_opt)
            beta_out = 0.0
        else:
            thrust_lon = thrust_lat = nan_val
            alpha_out = beta_out = nan_val

        rows.append(
            {
                "elapsed_time_s": float(t_s),
                "elapsed_time_min": float(t_s) / 60.0,
                "phase": phase,
                "is_event_point": 1 if is_event else 0,
                "semi_major_axis_m": float(a_km) * 1000.0,
                "eccentricity": float(e_val),
                "inclination_deg": math.degrees(inc_rad),
                "raan_deg": math.degrees(raan_rad) % 360.0,
                "argument_of_perigee_deg": math.degrees(argp_rad) % 360.0,
                "true_anomaly_deg": math.degrees(true_rad) % 360.0,
                "position_x_m": rx * 1000.0,
                "position_y_m": ry * 1000.0,
                "position_z_m": rz * 1000.0,
                "velocity_x_m_s": vx * 1000.0,
                "velocity_y_m_s": vy * 1000.0,
                "velocity_z_m_s": vz * 1000.0,
                "thrust_alpha_deg": alpha_out,
                "thrust_beta_deg": beta_out,
                "thrust_longitude_deg": thrust_lon,
                "thrust_latitude_deg": thrust_lat,
                "subsatellite_longitude_deg": sub_lon_deg,
                "subsatellite_latitude_deg": lat_deg,
                "subsatellite_altitude_m": alt_km * 1000.0,
                "orbit_height_m": alt_km * 1000.0,
                "mass_kg": mk,
            }
        )
    return rows


def _hpop_raan_violation_and_signed(
    config: dict[str, Any],
    parameters: list[ContinuousThrustManeuverParameter],
) -> tuple[float, float]:
    last = parameters[-1]
    raan_enabled, raan_window = _terminal_raan_constraint(config)
    raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
    violation = 0.0
    signed = 0.0
    if raan_delta_enabled:
        delta_val = _wrap180(float(last.post_raan_deg) - _initial_raan_deg(config))
        low = min(float(raan_delta_window[0]), float(raan_delta_window[1]))
        high = max(float(raan_delta_window[0]), float(raan_delta_window[1]))
        excess = _linear_range_excess(delta_val, raan_delta_window)
        violation += excess
        if delta_val < low:
            signed = delta_val - low
        elif delta_val > high:
            signed = delta_val - high
    if raan_enabled:
        excess = _window_distance(float(last.post_raan_deg), raan_window)
        violation += excess
        if not raan_delta_enabled and excess > 0.0:
            span = (float(raan_window[1]) - float(raan_window[0])) % 360.0
            center = (float(raan_window[0]) + 0.5 * span) % 360.0
            signed = _wrap180(float(last.post_raan_deg) - center)
    return float(violation), float(signed)


def _longitude_window_diagnostics(
    config: dict[str, Any],
    parameters: list[ContinuousThrustManeuverParameter],
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for p in parameters:
        idx = int(p.maneuver_index)
        win = _burn_longitude_window(config, idx, kind="planning")
        lon = float(p.cutoff_longitude_deg_e)
        ok = _in_window(lon, win)
        dist = _window_distance(lon, win)
        low, high = float(win[0]) % 360.0, float(win[1]) % 360.0
        lon_mod = lon % 360.0
        if ok:
            margin = min(abs(_wrap180(lon_mod - low)), abs(_wrap180(high - lon_mod)))
        else:
            margin = -dist
        warning = ""
        if not ok:
            warning = f"MV{idx} HPOP熄火经度 {lon:.3f}°E 超出规划窗口 [{win[0]:.2f}, {win[1]:.2f}]°E（越界 {dist:.3f}°）"
        elif margin < 2.0 and _has_per_burn_longitude_window(config, idx):
            warning = f"MV{idx} HPOP熄火经度 {lon:.3f}°E 逼近窗口边界（裕度 {margin:.3f}°）"
        diagnostics.append(
            {
                "maneuver_index": idx,
                "cutoff_longitude_deg_e": round(lon, 5),
                "window_deg_e": [float(win[0]), float(win[1])],
                "per_burn_constrained": _has_per_burn_longitude_window(config, idx),
                "ok": bool(ok),
                "margin_deg": round(float(margin), 4),
                "warning": warning,
            }
        )
    return diagnostics


def _compare_results(
    config: dict[str, Any],
    ref_result: ContinuousThrustOptimizationResult,
    hpop_result: ContinuousThrustOptimizationResult,
    *,
    mission_mode: str,
    earth_fixed_frame: str | None = None,
) -> dict[str, Any]:
    target = config["target"]
    target_a = float(target["a_km"])
    target_i = float(target["i_deg"])
    target_lon = float(target["lon_degE"])

    ref_params = sorted(ref_result.parameters, key=lambda p: p.maneuver_index)
    hpop_params = sorted(hpop_result.parameters, key=lambda p: p.maneuver_index)
    per_burn: list[dict[str, Any]] = []
    for rp, hp in zip(ref_params, hpop_params):
        idx = int(hp.maneuver_index)
        r_diff_km = None
        v_diff_mps = None
        if idx in ref_result.burn_states and idx in hpop_result.burn_states:
            rc1 = np.asarray(ref_result.burn_states[idx]["r_cutoff"], dtype=float)
            rc2 = np.asarray(hpop_result.burn_states[idx]["r_cutoff"], dtype=float)
            vc1 = np.asarray(ref_result.burn_states[idx]["v_cutoff"], dtype=float)
            vc2 = np.asarray(hpop_result.burn_states[idx]["v_cutoff"], dtype=float)
            r_diff_km = float(np.linalg.norm(rc2 - rc1))
            v_diff_mps = float(np.linalg.norm(vc2 - vc1) * 1000.0)
        per_burn.append(
            {
                "maneuver_index": idx,
                "delta_burn_start_s": round((float(hp.burn_start_min) - float(rp.burn_start_min)) * 60.0, 3),
                "delta_cutoff_s": round((float(hp.cutoff_min) - float(rp.cutoff_min)) * 60.0, 3),
                "delta_duration_s": round((float(hp.total_burn_time_min) - float(rp.total_burn_time_min)) * 60.0, 3),
                "delta_yaw_deg": round(float(hp.yaw_angle_deg) - float(rp.yaw_angle_deg), 5),
                "delta_post_a_km": round(float(hp.post_a_km) - float(rp.post_a_km), 4),
                "delta_post_e": round(float(hp.post_e) - float(rp.post_e), 7),
                "delta_post_i_deg": round(float(hp.post_i_deg) - float(rp.post_i_deg), 5),
                "delta_cutoff_lon_deg": round(_wrap180(float(hp.cutoff_longitude_deg_e) - float(rp.cutoff_longitude_deg_e)), 5),
                "delta_post_raan_deg": round(_wrap180(float(hp.post_raan_deg) - float(rp.post_raan_deg)), 5),
                "delta_propellant_kg": round(float(hp.propellant_kg) - float(rp.propellant_kg), 4),
                "cutoff_position_diff_km": None if r_diff_km is None else round(r_diff_km, 4),
                "cutoff_velocity_diff_mps": None if v_diff_mps is None else round(v_diff_mps, 4),
            }
        )

    ref_last = ref_params[-1]
    hp_last = hpop_params[-1]
    ref_hc = evaluate_continuous_hard_constraints(config, ref_params, mission_mode=mission_mode)
    hp_hc = evaluate_continuous_hard_constraints(config, hpop_params, mission_mode=mission_mode)
    ef_frame = earth_fixed_frame
    if ef_frame is None:
        try:
            ef_frame = active_earth_fixed_frame_at_et(utc_to_et(str(config["initial"]["t0_epoch"])))
        except Exception:
            ef_frame = "IAU_EARTH"
    lon_diag = _longitude_window_diagnostics(config, hpop_params)
    lon_warnings = [item["warning"] for item in lon_diag if item["warning"]]
    return {
        "mission_mode": mission_mode,
        "earth_fixed_frame": ef_frame,
        "longitude_window_diagnostics": lon_diag,
        "longitude_window_warnings": lon_warnings,
        "j2_terminal": {
            "post_a_km": float(ref_last.post_a_km),
            "a_err_km": float(ref_last.post_a_km) - target_a,
            "post_e": float(ref_last.post_e),
            "post_i_deg": float(ref_last.post_i_deg),
            "i_err_deg": float(ref_last.post_i_deg) - target_i,
            "cutoff_lon_deg_e": float(ref_last.cutoff_longitude_deg_e),
            "lon_err_deg": _wrap180(float(ref_last.cutoff_longitude_deg_e) - target_lon),
            "post_raan_deg": float(ref_last.post_raan_deg),
            "total_propellant_kg": float(ref_result.total_propellant_kg),
            "hard_constraint_passed": bool(ref_hc["passed"]),
            "failed_constraints": list(ref_hc["failed_constraints"]),
        },
        "hpop_terminal": {
            "post_a_km": float(hp_last.post_a_km),
            "a_err_km": float(hp_last.post_a_km) - target_a,
            "post_e": float(hp_last.post_e),
            "post_i_deg": float(hp_last.post_i_deg),
            "i_err_deg": float(hp_last.post_i_deg) - target_i,
            "cutoff_lon_deg_e": float(hp_last.cutoff_longitude_deg_e),
            "lon_err_deg": _wrap180(float(hp_last.cutoff_longitude_deg_e) - target_lon),
            "post_raan_deg": float(hp_last.post_raan_deg),
            "total_propellant_kg": float(hpop_result.total_propellant_kg),
            "hard_constraint_passed": bool(hp_hc["passed"]),
            "failed_constraints": list(hp_hc["failed_constraints"]),
        },
        "per_burn_diffs": per_burn,
    }


def verify_continuous_thrust_in_hpop(
    config: dict[str, Any],
    continuous_result: ContinuousThrustOptimizationResult,
    *,
    hpop_config: dict[str, Any] | None = None,
    include_orbit_history: bool = True,
    mission_mode: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Replay an existing continuous-thrust burn schedule under full HPOP dynamics."""
    cfg = normalize_design_maneuver_strategy_payload(config)
    hpop_cfg = normalize_hpop_config(hpop_config if hpop_config is not None else cfg.get("hpop"))
    valid_modes = (
        MISSION_MODE_SUPERSYNC_5BURN,
        MISSION_MODE_SUPERSYNC_NA1P,
        MISSION_MODE_STANDARD_4BURN,
        MISSION_MODE_STANDARD_NA,
    )
    resolved_mode = (
        mission_mode
        if mission_mode in valid_modes
        else (
            continuous_result.mission_mode
            if continuous_result.mission_mode in valid_modes
            else resolve_mission_mode(cfg)
        )
    )
    ensure_hpop_spice_loaded()
    t0_et = utc_to_et(str(cfg["initial"]["t0_epoch"]))

    earth = cfg["earth"]
    engine = cfg["engine"]
    burn_limit = cfg["burn_limit"]
    mu = float(earth["mu_km3_s2"])
    re_km = float(earth["Re_km"])
    sample_interval_s = max(1.0, float(cfg["continuous_thrust_optimizer"].get("history_sample_interval_s", 60.0)))
    final_step_s = max(0.5, float(cfg["continuous_thrust_optimizer"].get("final_integration_step_s", 10.0)))
    settle_thrust_n = max(0.0, float(engine["F_set_N"]))
    settle_isp_s = max(1.0, float(engine["Isp_set_s"]))
    main_thrust_n = max(0.0, float(engine["F_main_N"]))
    main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))

    sorted_params = sorted(continuous_result.parameters, key=lambda p: p.maneuver_index)
    if not sorted_params:
        raise ValueError("HPOP 验算需要至少 1 次连续推力变轨参数。")

    raw_samples: list[
        tuple[float, float, float, float, float, float, float, float, str, bool, float | None, str, tuple[float, float, float] | None]
    ] = []

    def push_sample(
        t_s: float, rx: float, ry: float, rz: float, vx: float, vy: float, vz: float,
        mk: float, phase: str, is_event: bool, yaw_opt: float | None,
        att_mode_opt: str = ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
        fixed_dir_opt: tuple[float, float, float] | None = None,
    ) -> None:
        if not include_orbit_history:
            return
        if raw_samples and abs(raw_samples[-1][0] - t_s) <= 1.0e-6:
            if is_event or not raw_samples[-1][9]:
                raw_samples[-1] = (t_s, rx, ry, rz, vx, vy, vz, mk, phase, is_event, yaw_opt, att_mode_opt, fixed_dir_opt)
            return
        raw_samples.append((t_s, rx, ry, rz, vx, vy, vz, mk, phase, is_event, yaw_opt, att_mode_opt, fixed_dir_opt))

    r_cur, v_cur = _initial_state_km(cfg)
    t_cur = 0.0
    m_cur = float(cfg["initial"]["m0_kg"])
    push_sample(0.0, float(r_cur[0]), float(r_cur[1]), float(r_cur[2]), float(v_cur[0]), float(v_cur[1]), float(v_cur[2]), m_cur, "coast", True, None)

    hpop_params: list[ContinuousThrustManeuverParameter] = []
    burn_states: dict[int, dict[str, Any]] = {}
    total_burns = len(sorted_params)

    for b_pos, param in enumerate(sorted_params, start=1):
        idx = int(param.maneuver_index)
        if progress_callback is not None:
            progress_callback(b_pos, total_burns + 1, f"HPOP 验算中：MV{idx} ({b_pos}/{total_burns})...")

        burn_start_s = float(param.burn_start_min) * 60.0
        cutoff_s = float(param.cutoff_min) * 60.0
        yaw_deg = float(param.yaw_angle_deg)
        yaw_rad = math.radians(yaw_deg)
        yaw_cos = math.cos(yaw_rad)
        yaw_sin = math.sin(yaw_rad)

        if burn_start_s > t_cur + 1.0e-6:
            r_cur, v_cur = _hpop_propagate_coast(
                cfg,
                r_cur,
                v_cur,
                t_cur,
                burn_start_s,
                m_cur,
                t0_et=t0_et,
                hpop_cfg=hpop_cfg,
                sample_interval_s=sample_interval_s if include_orbit_history else None,
                sample_sink=push_sample if include_orbit_history else None,
            )
            t_cur = burn_start_s

        r_start_list = [float(r_cur[0]), float(r_cur[1]), float(r_cur[2])]
        v_start_list = [float(v_cur[0]), float(v_cur[1]), float(v_cur[2])]
        mass_start = float(m_cur)
        ig_lon = _hpop_longitude_deg_e(r_cur, t0_et + t_cur)

        settle_s = min(max(0.0, float(param.settle_duration_min) * 60.0), max(0.0, cutoff_s - burn_start_s))
        mid_s = 0.5 * (burn_start_s + settle_s + cutoff_s)
        mid_state: tuple[float, ...] | None = None

        att_mode = normalize_attitude_mode(
            getattr(param, "attitude_mode", None) or resolve_burn_attitude_mode(cfg, idx)
        )
        fixed_dir: tuple[float, float, float] | None = None
        if att_mode == ATTITUDE_MODE_INERTIAL_FIXED:
            raw_u = getattr(param, "inertial_thrust_unit_j2000", None)
            if isinstance(raw_u, (list, tuple)) and len(raw_u) == 3:
                ux, uy, uz = float(raw_u[0]), float(raw_u[1]), float(raw_u[2])
                un = math.sqrt(ux * ux + uy * uy + uz * uz)
                if un > 1.0e-12:
                    fixed_dir = (ux / un, uy / un, uz / un)
            if fixed_dir is None:
                anchor = resolve_inertial_anchor(cfg)
                if anchor == INERTIAL_ANCHOR_IGNITION or mid_s <= burn_start_s + 1.0e-6:
                    r_ref = r_cur
                else:
                    r_ref, _ = _hpop_propagate_coast(
                        cfg, r_cur, v_cur, burn_start_s, mid_s, mass_start,
                        t0_et=t0_et, hpop_cfg=hpop_cfg,
                    )
                u_est = local_horizontal_yaw_direction(r_ref, yaw_deg)
                un = float(np.linalg.norm(u_est))
                fixed_dir = (float(u_est[0]) / un, float(u_est[1]) / un, float(u_est[2]) / un) if un > 1.0e-12 else (1.0, 0.0, 0.0)

        st = (r_start_list[0], r_start_list[1], r_start_list[2], v_start_list[0], v_start_list[1], v_start_list[2], max(1.0, mass_start))
        push_sample(t_cur, st[0], st[1], st[2], st[3], st[4], st[5], st[6], "settle" if settle_s > 0.0 else "orbit_control", True, yaw_deg, att_mode, fixed_dir)
        if abs(mid_s - t_cur) <= 1.0e-9:
            mid_state = st

        phases = (
            ("settle", settle_s, settle_thrust_n, settle_isp_s),
            ("orbit_control", max(0.0, cutoff_s - t_cur - settle_s), main_thrust_n, main_isp_s),
        )
        next_s = math.ceil(t_cur / sample_interval_s) * sample_interval_s
        if next_s <= t_cur + 1.0e-6:
            next_s += sample_interval_s
        mass_after_settle = mass_start

        hp_kw = _unpack_hpop_params(hpop_cfg, mu, re_km)
        r_start_norm = math.sqrt(r_start_list[0] ** 2 + r_start_list[1] ** 2 + r_start_list[2] ** 2)
        burn_step_s = max(final_step_s, 30.0) if r_start_norm >= 20000.0 else final_step_s
        for phase_name, duration_s, thrust_n, isp_s in phases:
            phase_end_s = min(cutoff_s, t_cur + duration_s)
            mdot = -float(thrust_n) / (max(1.0, float(isp_s)) * G0_M_S2) if thrust_n > 0.0 else 0.0
            while t_cur < phase_end_s - 1.0e-12:
                step_s = min(burn_step_s, phase_end_s - t_cur)
                prev_st = st
                prev_t = t_cur
                st = _hpop_rk4_low_thrust_step(
                    st, t_cur, step_s, yaw_cos, yaw_sin, thrust_n, mdot,
                    t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km, hp_kw=hp_kw,
                    attitude_mode=att_mode, fixed_dir=fixed_dir,
                )
                t_cur += step_s
                if mid_state is None and prev_t <= mid_s <= t_cur + 1.0e-9:
                    dt_mid = max(0.0, min(step_s, mid_s - prev_t))
                    mid_state = (
                        _hpop_rk4_low_thrust_step(
                            prev_st, prev_t, dt_mid, yaw_cos, yaw_sin, thrust_n, mdot,
                            t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km, hp_kw=hp_kw,
                            attitude_mode=att_mode, fixed_dir=fixed_dir,
                        )
                        if dt_mid > 1.0e-9
                        else prev_st
                    )
                if include_orbit_history:
                    while next_s < cutoff_s - 1.0e-6 and next_s <= t_cur + 1.0e-9:
                        alpha = 0.0 if step_s <= 0.0 else max(0.0, min(1.0, (next_s - prev_t) / step_s))
                        push_sample(
                            next_s,
                            prev_st[0] + alpha * (st[0] - prev_st[0]),
                            prev_st[1] + alpha * (st[1] - prev_st[1]),
                            prev_st[2] + alpha * (st[2] - prev_st[2]),
                            prev_st[3] + alpha * (st[3] - prev_st[3]),
                            prev_st[4] + alpha * (st[4] - prev_st[4]),
                            prev_st[5] + alpha * (st[5] - prev_st[5]),
                            prev_st[6] + alpha * (st[6] - prev_st[6]),
                            phase_name,
                            False,
                            yaw_deg,
                            att_mode,
                            fixed_dir,
                        )
                        next_s += sample_interval_s
            if phase_name == "settle":
                mass_after_settle = float(st[6])

        if mid_state is None:
            mid_state = st
        last_phase = "orbit_control" if cutoff_s - burn_start_s > settle_s + 1.0e-9 else "settle"
        push_sample(t_cur, st[0], st[1], st[2], st[3], st[4], st[5], st[6], last_phase, True, yaw_deg, att_mode, fixed_dir)

        r_cur = np.array(st[:3], dtype=np.float64)
        v_cur = np.array(st[3:6], dtype=np.float64)
        m_cur = max(1.0, float(st[6]))
        post_a, post_e, post_i_rad, post_raan_rad, *_ = _rv_to_coe(r_cur, v_cur, mu=mu)
        cut_lon = _hpop_longitude_deg_e(r_cur, t0_et + t_cur)
        dv_set = settle_isp_s * G0_M_S2 * math.log(max(1.0, mass_start) / max(1.0, mass_after_settle)) if settle_s > 0.0 else 0.0
        dv_main = main_isp_s * G0_M_S2 * math.log(max(1.0, mass_after_settle) / m_cur) if mass_after_settle > m_cur else 0.0
        prop_kg = max(0.0, mass_start - m_cur)

        burn_states[idx] = {
            "r_start": r_start_list,
            "v_start": v_start_list,
            "mass_start": mass_start,
            "r_mid": [mid_state[0], mid_state[1], mid_state[2]],
            "v_mid": [mid_state[3], mid_state[4], mid_state[5]],
            "mid_s": mid_s,
            "r_cutoff": [float(r_cur[0]), float(r_cur[1]), float(r_cur[2])],
            "v_cutoff": [float(v_cur[0]), float(v_cur[1]), float(v_cur[2])],
            "mass_cutoff": m_cur,
        }
        hpop_params.append(
            replace(
                param,
                ignition_longitude_deg_e=ig_lon,
                cutoff_longitude_deg_e=cut_lon,
                delta_v_mps=float(dv_set + dv_main),
                propellant_kg=prop_kg,
                post_a_km=float(post_a),
                post_e=float(post_e),
                post_i_deg=math.degrees(post_i_rad),
                post_raan_deg=math.degrees(post_raan_rad) % 360.0,
                post_mass_kg=m_cur,
                duration_ok=(cutoff_s - burn_start_s) <= float(burn_limit["max_total_burn_time_min"]) * 60.0 + 1.0e-9,
                longitude_ok=_in_window(cut_lon, _burn_longitude_window(cfg, idx, kind="planning")),
                optimization_mode="HPOP验算",
                attitude_mode=att_mode,
                inertial_thrust_unit_j2000=list(fixed_dir) if fixed_dir is not None else None,
            )
        )

    hc = evaluate_continuous_hard_constraints(cfg, hpop_params, mission_mode=resolved_mode)
    history_rows = _build_hpop_orbit_history_rows(cfg, raw_samples, t0_et=t0_et) if include_orbit_history else []
    total_prop = sum(float(p.propellant_kg) for p in hpop_params)

    hpop_res = ContinuousThrustOptimizationResult(
        parameters=hpop_params,
        total_propellant_kg=total_prop,
        objective_delta_g_kg=total_prop,
        time_step_s=float(continuous_result.time_step_s),
        yaw_step_deg=float(continuous_result.yaw_step_deg),
        hard_constraint_passed=bool(hc["passed"]),
        failed_constraints=list(hc["failed_constraints"]),
        orbit_history_rows=history_rows,
        burn_states=burn_states,
        selected_q_sequence=list(continuous_result.selected_q_sequence),
        optimization_scope="hpop_verify",
        q_sequence_evaluations=list(continuous_result.q_sequence_evaluations),
        mission_mode=resolved_mode,
    )
    comparison = _compare_results(cfg, continuous_result, hpop_res, mission_mode=resolved_mode)
    if progress_callback is not None:
        progress_callback(total_burns + 1, total_burns + 1, "HPOP 验算完成")
    return {
        "hpop_result": hpop_res,
        "comparison": comparison,
        "hpop_config": hpop_cfg,
        "mission_mode": resolved_mode,
    }


def _param_from_hpop_cand(
    template: ContinuousThrustManeuverParameter,
    cand: dict[str, Any],
    *,
    target_a_km: float,
    mode: str,
) -> ContinuousThrustManeuverParameter:
    return replace(
        template,
        burn_start_min=float(cand["burn_start_s"]) / 60.0,
        settle_end_min=float(cand["settle_end_s"]) / 60.0,
        cutoff_min=float(cand["cutoff_s"]) / 60.0,
        yaw_angle_deg=float(cand["yaw_angle_deg"]),
        ignition_longitude_deg_e=float(cand["ignition_longitude_deg_e"]),
        cutoff_longitude_deg_e=float(cand["cutoff_longitude_deg_e"]),
        delta_v_mps=float(cand["delta_v_mps"]),
        target_post_a_km=float(target_a_km),
        total_burn_time_min=float(cand["total_burn_time_s"]) / 60.0,
        settle_duration_min=float(cand["settle_duration_s"]) / 60.0,
        orbit_control_duration_min=float(cand["orbit_control_duration_s"]) / 60.0,
        propellant_kg=float(cand["propellant_kg"]),
        objective_delta_g_kg=float(cand["propellant_kg"]),
        post_a_km=float(cand["post_a_km"]),
        post_e=float(cand["post_e"]),
        post_i_deg=float(cand["post_i_deg"]),
        post_raan_deg=float(cand["post_raan_deg"]),
        post_mass_kg=float(cand["post_mass_kg"]),
        duration_ok=bool(cand["duration_ok"]),
        longitude_ok=bool(cand["longitude_ok"]),
        optimization_mode=mode,
        attitude_mode=str(cand.get("attitude_mode", getattr(template, "attitude_mode", ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW))),
        inertial_thrust_unit_j2000=(
            [float(v) for v in cand["inertial_thrust_unit_j2000"]]
            if isinstance(cand.get("inertial_thrust_unit_j2000"), (list, tuple))
            and len(cand["inertial_thrust_unit_j2000"]) == 3
            else None
        ),
    )


def _refine_5burn_tail_in_hpop(
    cfg: dict[str, Any],
    front_params: list[ContinuousThrustManeuverParameter],
    r_front: np.ndarray,
    v_front: np.ndarray,
    t_front_s: float,
    m_front_kg: float,
    p4_seed: ContinuousThrustManeuverParameter,
    p5_seed: ContinuousThrustManeuverParameter,
    *,
    t0_et: float,
    hpop_cfg: dict[str, Any],
    search_hpop_cfg: dict[str, Any],
    search_step_s: float,
    final_step_s: float,
) -> tuple[ContinuousThrustManeuverParameter, ContinuousThrustManeuverParameter]:
    target_a_km = float(cfg["target"]["a_km"])
    target_i_deg = float(cfg["target"]["i_deg"])
    target_lon_deg = float(cfg["target"]["lon_degE"])

    # Anchor coast state near MV4 seed start time for fast local shifts
    anchor4_s = float(p4_seed.burn_start_min) * 60.0
    r_anc4, v_anc4 = _hpop_propagate_coast(
        cfg, r_front, v_front, t_front_s, anchor4_s, m_front_kg,
        t0_et=t0_et, hpop_cfg=hpop_cfg,
    )
    mv4_state_cache: dict[tuple[float, bool], tuple[np.ndarray, np.ndarray]] = {
        (round(anchor4_s, 3), True): (r_anc4, v_anc4),
        (round(anchor4_s, 3), False): (r_anc4, v_anc4),
    }

    def _mv4_state(t_s: float, *, fine: bool) -> tuple[np.ndarray, np.ndarray]:
        t_c = max(t_front_s + 10.0, float(t_s))
        key = (round(t_c, 3), bool(fine))
        cached = mv4_state_cache.get(key)
        if cached is None:
            cached = _hpop_propagate_coast(
                cfg, r_anc4, v_anc4, anchor4_s, t_c, m_front_kg,
                t0_et=t0_et, hpop_cfg=hpop_cfg if fine else search_hpop_cfg,
            )
            mv4_state_cache[key] = cached
        return cached

    j2_dt45_mid_s = 0.5 * (float(p5_seed.burn_start_min) + float(p5_seed.cutoff_min)) * 60.0 - float(p4_seed.cutoff_min) * 60.0
    mv5_half_dur_s = 0.5 * float(p5_seed.total_burn_time_min) * 60.0
    mv5_yaw = float(p5_seed.yaw_angle_deg)

    def _eval_tail(
        mv4_start_s: float,
        mv4_yaw_deg: float,
        *,
        step_s: float,
        fine: bool,
        refine_mv5: bool,
        fixed_mv5_off_min: float | None = None,
        hint_mv5_off_min: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        cur_hpop = hpop_cfg if fine else search_hpop_cfg
        r4_s, v4_s = _mv4_state(mv4_start_s, fine=fine)
        # MV4 in supersync_5burn targets perigee radius rp == target_a_km (synchronous altitude)
        c4 = _hpop_burn_to_target_metric(
            cfg, r4_s, v4_s, m_front_kg, mv4_start_s, target_a_km, mv4_yaw_deg,
            metric="rp", t0_et=t0_et, hpop_cfg=cur_hpop, step_s=step_s, burn_index=int(p4_seed.maneuver_index),
        )
        if c4 is None:
            return None
        r4_c, v4_c = c4["r_cutoff"], c4["v_cutoff"]
        t4_c, m4_c = float(c4["cutoff_s"]), float(c4["post_mass_kg"])

        t_per_guess = t4_c + max(600.0, j2_dt45_mid_s)
        t_per, r_per, v_per = _find_hpop_apsis_near(
            cfg, r4_c, v4_c, t4_c, t_per_guess, m4_c,
            t0_et=t0_et, hpop_cfg=cur_hpop,
        )
        center5_s = max(t4_c + 10.0, t_per - mv5_half_dur_s)

        def _eval_mv5(off_min: float) -> dict[str, Any] | None:
            t5_s = max(t4_c + 10.0, center5_s + float(off_min) * 60.0)
            r5_s, v5_s = _hpop_propagate_coast(
                cfg, r_per, v_per, t_per, t5_s, m4_c,
                t0_et=t0_et, hpop_cfg=cur_hpop,
            )
            cand = _hpop_burn_to_target_metric(
                cfg, r5_s, v5_s, m4_c, t5_s, target_a_km, mv5_yaw,
                metric="a", t0_et=t0_et, hpop_cfg=cur_hpop, step_s=step_s, burn_index=int(p5_seed.maneuver_index),
            )
            if cand is not None:
                cand["mv5_offset_min"] = float(off_min)
            return cand

        if fixed_mv5_off_min is not None:
            c5 = _eval_mv5(fixed_mv5_off_min)
            return (c4, c5) if c5 is not None else None

        if not refine_mv5:
            c5 = _eval_mv5(0.0 if hint_mv5_off_min is None else hint_mv5_off_min) or _eval_mv5(0.0)
            return (c4, c5) if c5 is not None else None

        # Near-perigee golden-section search: narrow bracket when warm-started from coarse stage
        if hint_mv5_off_min is not None:
            h_off = max(-3.0, min(3.0, float(hint_mv5_off_min)))
            lo = max(-3.0, h_off - 0.8)
            hi = min(3.0, h_off + 0.8)
            c_mid = _eval_mv5(h_off)
            if c_mid is None:
                return None
            best_c5 = c_mid
            n_gs = 4
        else:
            grid = (-3.0, -1.5, 0.0, 1.5, 3.0)
            scored: list[tuple[float, float, dict[str, Any]]] = []
            for off in grid:
                cand = _eval_mv5(off)
                if cand is not None:
                    scored.append((float(cand["post_e"]), off, cand))
            if not scored:
                return None
            scored.sort(key=lambda item: item[0])
            best_off, best_c5 = scored[0][1], scored[0][2]
            lo = max(-3.0, best_off - 1.5)
            hi = min(3.0, best_off + 1.5)
            n_gs = 5
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        x1 = hi - phi * (hi - lo)
        x2 = lo + phi * (hi - lo)
        c1 = _eval_mv5(x1)
        c2 = _eval_mv5(x2)
        for cand in (c1, c2):
            if cand is not None and float(cand["post_e"]) < float(best_c5["post_e"]):
                best_c5 = cand
        for _ in range(n_gs):
            if hi - lo <= 0.05:
                break
            e1 = float(c1["post_e"]) if c1 is not None else 1.0e9
            e2 = float(c2["post_e"]) if c2 is not None else 1.0e9
            if e1 < e2:
                hi, x2, c2 = x2, x1, c1
                x1 = hi - phi * (hi - lo)
                c1 = _eval_mv5(x1)
                if c1 is not None and float(c1["post_e"]) < float(best_c5["post_e"]):
                    best_c5 = c1
            else:
                lo, x1, c1 = x1, x2, c2
                x2 = lo + phi * (hi - lo)
                c2 = _eval_mv5(x2)
                if c2 is not None and float(c2["post_e"]) < float(best_c5["post_e"]):
                    best_c5 = c2
        return c4, best_c5

    mv4_start = float(p4_seed.burn_start_min) * 60.0
    mv4_yaw = float(p4_seed.yaw_angle_deg)
    lon_scale = 0.01
    i_scale = 0.01

    def _res_vec(pair: tuple[dict[str, Any], dict[str, Any]]) -> tuple[float, float, float]:
        c4_p, c5_p = pair
        f_lon = _wrap180(float(c5_p["cutoff_longitude_deg_e"]) - target_lon_deg)
        f_inc = float(c4_p["post_i_deg"]) - target_i_deg
        norm = (f_lon / lon_scale) ** 2 + (f_inc / i_scale) ** 2
        return f_lon, f_inc, norm

    # Two-stage 2D Newton with backtracking: coarse (fast) -> fine (full accuracy)
    best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
    best_mv5_off: float | None = None
    for stage in (0, 1):
        fine_stage = stage == 1
        step_cur = final_step_s if fine_stage else search_step_s
        pair0 = _eval_tail(
            mv4_start, mv4_yaw,
            step_s=step_cur, fine=fine_stage, refine_mv5=fine_stage,
            hint_mv5_off_min=best_mv5_off,
        )
        if pair0 is None:
            break
        best_pair = pair0
        if "mv5_offset_min" in pair0[1]:
            best_mv5_off = float(pair0[1]["mv5_offset_min"])

        for _ in range(5 if not fine_stage else 3):
            f_lon, f_inc, cur_norm = _res_vec(pair0)
            stop_tol = 0.004 if not fine_stage else 0.0015
            if abs(f_lon) <= stop_tol and abs(f_inc) <= stop_tol:
                break
            dt_p = 20.0 if not fine_stage else 6.0
            dy_p = 0.20 if not fine_stage else 0.05
            fd_off = best_mv5_off if fine_stage else None
            p_dt = _eval_tail(
                mv4_start + dt_p, mv4_yaw,
                step_s=step_cur, fine=fine_stage, refine_mv5=False, fixed_mv5_off_min=fd_off,
            )
            p_dy = _eval_tail(
                mv4_start, mv4_yaw + dy_p,
                step_s=step_cur, fine=fine_stage, refine_mv5=False, fixed_mv5_off_min=fd_off,
            )
            if p_dt is None or p_dy is None:
                break
            f_lon_dt, f_inc_dt, _ = _res_vec(p_dt)
            f_lon_dy, f_inc_dy, _ = _res_vec(p_dy)
            j11 = (f_lon_dt - f_lon) / dt_p
            j21 = (f_inc_dt - f_inc) / dt_p
            j12 = (f_lon_dy - f_lon) / dy_p
            j22 = (f_inc_dy - f_inc) / dy_p
            det = j11 * j22 - j12 * j21
            if abs(det) <= 1.0e-14:
                break
            d_t = -(j22 * f_lon - j12 * f_inc) / det
            d_y = -(-j21 * f_lon + j11 * f_inc) / det
            trust = max(1.0, abs(d_t) / (480.0 if not fine_stage else 180.0), abs(d_y) / (3.0 if not fine_stage else 1.5))
            d_t /= trust
            d_y /= trust
            improved = False
            for alpha in (1.0, 0.5, 0.25):
                cand_t = max(t_front_s + 60.0, mv4_start + alpha * d_t)
                cand_y = mv4_yaw + alpha * d_y
                pair_try = _eval_tail(
                    cand_t, cand_y,
                    step_s=step_cur, fine=fine_stage, refine_mv5=False, fixed_mv5_off_min=fd_off,
                )
                if pair_try is None:
                    continue
                _, _, try_norm = _res_vec(pair_try)
                if try_norm < cur_norm:
                    if fine_stage:
                        pair_ref = _eval_tail(
                            cand_t, cand_y,
                            step_s=step_cur, fine=True, refine_mv5=True,
                            hint_mv5_off_min=best_mv5_off,
                        )
                        if pair_ref is not None:
                            pair_try = pair_ref
                            if "mv5_offset_min" in pair_ref[1]:
                                best_mv5_off = float(pair_ref[1]["mv5_offset_min"])
                    mv4_start, mv4_yaw = cand_t, cand_y
                    pair0 = pair_try
                    best_pair = pair_try
                    improved = True
                    break
            if not improved:
                break

        # After coarse stage converges, warm-start best_mv5_off cheaply at search_step_s
        if not fine_stage and best_pair is not None:
            warm_pair = _eval_tail(
                mv4_start, mv4_yaw,
                step_s=search_step_s, fine=False, refine_mv5=True,
            )
            if warm_pair is not None and "mv5_offset_min" in warm_pair[1]:
                best_mv5_off = float(warm_pair[1]["mv5_offset_min"])

    if best_pair is None:
        raise RuntimeError("HPOP 5 次变轨尾段微调未能收敛。")

    c4_f, c5_f = best_pair
    return (
        _param_from_hpop_cand(p4_seed, c4_f, target_a_km=target_a_km, mode="HPOP微调"),
        _param_from_hpop_cand(p5_seed, c5_f, target_a_km=target_a_km, mode="HPOP微调"),
    )


def _is_equatorial_trim_param(param: ContinuousThrustManeuverParameter) -> bool:
    label = str(getattr(param, "position_label", "") or "")
    mode = str(getattr(param, "optimization_mode", "") or "").lower()
    return ("修圆" in label) or ("trim" in mode)


def _solve_equatorial_trim_burn_hpop(
    cfg: dict[str, Any],
    r_pre: np.ndarray,
    v_pre: np.ndarray,
    t_pre_s: float,
    m_pre_kg: float,
    p_trim_seed: ContinuousThrustManeuverParameter,
    *,
    t0_et: float,
    hpop_cfg: dict[str, Any],
    step_s: float,
) -> dict[str, Any] | None:
    """Solve equatorial circularization Trim burn under HPOP at the next r == target_a crossing."""
    mu = float(cfg["earth"]["mu_km3_s2"])
    re_km = float(cfg["earth"]["Re_km"])
    target_a_km = float(cfg["target"]["a_km"])
    target_i_deg = float(cfg["target"]["i_deg"])
    engine = cfg["engine"]
    burn_limit = cfg["burn_limit"]
    hp_kw = _unpack_hpop_params(hpop_cfg, mu, re_km)
    use_settling = bool(engine.get("use_settling", True))
    include_settling = bool(burn_limit.get("include_settling_in_burn_time", True))
    settle_s = float(engine.get("tau_set_s", 0.0)) if (use_settling and include_settling) else 0.0
    settle_thrust_n = max(0.0, float(engine["F_set_N"]))
    settle_isp_s = max(1.0, float(engine["Isp_set_s"]))
    main_thrust_n = max(0.0, float(engine["F_main_N"]))
    main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))

    def _find_crossing_hpop(r_in: np.ndarray, v_in: np.ndarray, t_in: float) -> tuple[float, np.ndarray, np.ndarray] | None:
        t_prev = float(t_in) + 600.0
        r_prev, v_prev = _hpop_propagate_coast(cfg, r_in, v_in, t_in, t_prev, m_pre_kg, t0_et=t0_et, hpop_cfg=hpop_cfg)
        f_prev = float(np.linalg.norm(r_prev)) - target_a_km
        t_cur, r_cur, v_cur = t_prev, r_prev, v_prev
        while t_cur - t_in < 90000.0:
            t_nxt = t_cur + 900.0
            r_nxt, v_nxt = _hpop_propagate_coast(cfg, r_cur, v_cur, t_cur, t_nxt, m_pre_kg, t0_et=t0_et, hpop_cfg=hpop_cfg)
            f_nxt = float(np.linalg.norm(r_nxt)) - target_a_km
            if f_prev * f_nxt <= 0.0:
                lo_t, hi_t, flo, fhi = t_cur, t_nxt, f_prev, f_nxt
                r_lo, v_lo = r_cur, v_cur
                best_c = (t_nxt, r_nxt, v_nxt)
                for _ in range(12):
                    span = hi_t - lo_t
                    if span <= 0.1:
                        break
                    mid_t = lo_t - flo * span / (fhi - flo) if abs(fhi - flo) > 1.0e-12 else 0.5 * (lo_t + hi_t)
                    if not (lo_t + 0.05 * span < mid_t < hi_t - 0.05 * span):
                        mid_t = 0.5 * (lo_t + hi_t)
                    r_m, v_m = _hpop_propagate_coast(cfg, r_lo, v_lo, lo_t, mid_t, m_pre_kg, t0_et=t0_et, hpop_cfg=hpop_cfg)
                    fm = float(np.linalg.norm(r_m)) - target_a_km
                    best_c = (mid_t, r_m, v_m)
                    if abs(fm) <= 1.0e-3:
                        break
                    if flo * fm <= 0.0:
                        hi_t, fhi = mid_t, fm
                    else:
                        lo_t, flo, r_lo, v_lo = mid_t, fm, r_m, v_m
                return best_c
            t_cur, r_cur, v_cur, f_prev = t_nxt, r_nxt, v_nxt, f_nxt
        return None

    cross0 = _find_crossing_hpop(r_pre, v_pre, t_pre_s)
    if cross0 is None:
        return None
    t_cross, r_cross, v_cross = cross0

    def _target_circ_vel(r_vec: np.ndarray, v_ref: np.ndarray) -> np.ndarray:
        r_hat = r_vec / max(1.0e-12, float(np.linalg.norm(r_vec)))
        if target_i_deg <= 0.05:
            h_hat = np.asarray([0.0, 0.0, 1.0], dtype=float)
        else:
            h = np.cross(r_vec, v_ref)
            h_hat = h / max(1.0e-12, float(np.linalg.norm(h)))
        t_raw = np.cross(h_hat, r_hat)
        return math.sqrt(mu / target_a_km) * (t_raw / max(1.0e-12, float(np.linalg.norm(t_raw))))

    def _main_dur_s(dv_mps: float) -> float:
        mdot_s = settle_thrust_n / (settle_isp_s * G0_M_S2) if settle_s > 0.0 else 0.0
        m_as = max(1.0, float(m_pre_kg) - mdot_s * settle_s)
        dv_set = settle_isp_s * G0_M_S2 * math.log(max(1.0, float(m_pre_kg)) / m_as) if settle_s > 0.0 else 0.0
        dv_main = max(0.0, float(dv_mps) - dv_set)
        m_end = m_as * math.exp(-dv_main / (main_isp_s * G0_M_S2))
        return max(0.0, (m_as - m_end) / (main_thrust_n / (main_isp_s * G0_M_S2)))

    dv_vec = _target_circ_vel(r_cross, v_cross) - v_cross
    dv_norm = float(np.linalg.norm(dv_vec))
    if dv_norm <= 1.0e-6:
        return None
    main_dur = _main_dur_s(dv_norm * 1000.0)
    if t_cross - t_pre_s < settle_s + 0.65 * main_dur + 300.0:
        r_after, v_after = _hpop_propagate_coast(
            cfg, r_cross, v_cross, t_cross, t_cross + 1200.0, m_pre_kg, t0_et=t0_et, hpop_cfg=hpop_cfg
        )
        cross1 = _find_crossing_hpop(r_after, v_after, t_cross + 1200.0)
        if cross1 is not None:
            t_cross, r_cross, v_cross = cross1
            dv_vec = _target_circ_vel(r_cross, v_cross) - v_cross
            dv_norm = float(np.linalg.norm(dv_vec))
            if dv_norm <= 1.0e-6:
                return None
            main_dur = _main_dur_s(dv_norm * 1000.0)
    t_start = max(t_pre_s + 60.0, t_cross - settle_s - 0.5 * main_dur)
    vr_cross = float(np.dot(r_cross, v_cross)) / max(1.0e-9, float(np.linalg.norm(r_cross)))
    burn_idx = int(p_trim_seed.maneuver_index)

    best_cand: dict[str, Any] | None = None
    for _ in range(12):
        dv_norm = float(np.linalg.norm(dv_vec))
        if dv_norm <= 1.0e-6:
            break
        u_arr = dv_vec / dv_norm
        fdir = (float(u_arr[0]), float(u_arr[1]), float(u_arr[2]))
        main_dur = _main_dur_s(dv_norm * 1000.0)
        r_s, v_s = _hpop_propagate_coast(cfg, r_cross, v_cross, t_cross, t_start, m_pre_kg, t0_et=t0_et, hpop_cfg=hpop_cfg)
        st = (float(r_s[0]), float(r_s[1]), float(r_s[2]), float(v_s[0]), float(v_s[1]), float(v_s[2]), max(1.0, float(m_pre_kg)))
        tc = float(t_start)
        if settle_s > 0.0 and settle_thrust_n > 0.0:
            mdot_set = -settle_thrust_n / (settle_isp_s * G0_M_S2)
            rem = settle_s
            while rem > 1.0e-9:
                dt = min(step_s, rem)
                st = _hpop_rk4_low_thrust_step(
                    st, tc, dt, 1.0, 0.0, settle_thrust_n, mdot_set,
                    t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km, hp_kw=hp_kw,
                    attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED, fixed_dir=fdir,
                )
                tc += dt
                rem -= dt
        settle_end_s = tc
        m_as = float(st[6])
        if main_dur > 0.0 and main_thrust_n > 0.0:
            mdot_m = -main_thrust_n / (main_isp_s * G0_M_S2)
            rem = main_dur
            while rem > 1.0e-9:
                dt = min(step_s, rem)
                st = _hpop_rk4_low_thrust_step(
                    st, tc, dt, 1.0, 0.0, main_thrust_n, mdot_m,
                    t0_et=t0_et, hpop_cfg=hpop_cfg, mu_km3_s2=mu, re_km=re_km, hp_kw=hp_kw,
                    attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED, fixed_dir=fdir,
                )
                tc += dt
                rem -= dt
        r_c = np.array(st[:3], dtype=np.float64)
        v_c = np.array(st[3:6], dtype=np.float64)
        m_c = max(1.0, float(st[6]))
        post_a, post_e, post_i_rad, post_raan_rad, *_ = _rv_to_coe(r_c, v_c, mu=mu)
        ig_lon = _hpop_longitude_deg_e(r_s, t0_et + t_start)
        cut_lon = _hpop_longitude_deg_e(r_c, t0_et + tc)
        dv_set = settle_isp_s * G0_M_S2 * math.log(max(1.0, m_pre_kg) / max(1.0, m_as)) if settle_s > 0.0 else 0.0
        dv_main = main_isp_s * G0_M_S2 * math.log(max(1.0, m_as) / m_c) if m_as > m_c else 0.0
        cand = {
            "burn_start_s": float(t_start),
            "settle_end_s": float(settle_end_s),
            "cutoff_s": float(tc),
            "yaw_angle_deg": 0.0,
            "ignition_longitude_deg_e": ig_lon,
            "cutoff_longitude_deg_e": cut_lon,
            "delta_v_mps": float(dv_set + dv_main),
            "total_burn_time_s": float(tc - t_start),
            "settle_duration_s": float(settle_end_s - t_start),
            "orbit_control_duration_s": max(0.0, float(tc - settle_end_s)),
            "propellant_kg": max(0.0, float(m_pre_kg) - m_c),
            "post_a_km": float(post_a),
            "post_e": float(post_e),
            "post_i_deg": math.degrees(post_i_rad),
            "post_raan_deg": math.degrees(post_raan_rad) % 360.0,
            "post_mass_kg": m_c,
            "duration_ok": (tc - t_start) <= float(burn_limit["max_total_burn_time_min"]) * 60.0 + 1.0e-9,
            "longitude_ok": _in_window(cut_lon, _burn_longitude_window(cfg, burn_idx, kind="planning")),
            "r_cutoff": r_c,
            "v_cutoff": v_c,
            "attitude_mode": ATTITUDE_MODE_INERTIAL_FIXED,
            "inertial_thrust_unit_j2000": [fdir[0], fdir[1], fdir[2]],
        }
        if best_cand is None or (
            float(cand["post_e"]) + abs(float(cand["post_a_km"]) - target_a_km) / 1.0e4
            < float(best_cand["post_e"]) + abs(float(best_cand["post_a_km"]) - target_a_km) / 1.0e4
        ):
            best_cand = cand
        r_err_km = float(np.linalg.norm(r_c)) - target_a_km
        dv_corr = _target_circ_vel(r_c, v_c) - v_c
        if abs(r_err_km) < 0.05 and float(cand["post_e"]) < 1.0e-4 and abs(float(cand["post_a_km"]) - target_a_km) < 0.1:
            break
        if abs(vr_cross) > 1.0e-4:
            dt_shift = max(-2400.0, min(2400.0, -r_err_km / vr_cross))
            t_start = max(t_pre_s + 60.0, t_start + 0.8 * dt_shift)
        dv_vec = dv_vec + 0.9 * dv_corr
    return best_cand


def _refine_4burn_tail_in_hpop(
    cfg: dict[str, Any],
    r_front: np.ndarray,
    v_front: np.ndarray,
    t_front_s: float,
    m_front_kg: float,
    p3_seed: ContinuousThrustManeuverParameter,
    p4_seed: ContinuousThrustManeuverParameter,
    *,
    t0_et: float,
    hpop_cfg: dict[str, Any],
    search_hpop_cfg: dict[str, Any],
    search_step_s: float,
    final_step_s: float,
    p_trim_seed: ContinuousThrustManeuverParameter | None = None,
) -> list[ContinuousThrustManeuverParameter]:
    target_a_km = float(cfg["target"]["a_km"])
    target_i_deg = float(cfg["target"]["i_deg"])
    target_lon_deg = float(cfg["target"]["lon_degE"])
    equatorial_mode = target_i_deg <= 0.1

    t3_start = float(p3_seed.burn_start_min) * 60.0
    r3_s, v3_s = _hpop_propagate_coast(
        cfg, r_front, v_front, t_front_s, t3_start, m_front_kg,
        t0_et=t0_et, hpop_cfg=hpop_cfg,
    )
    j2_dt34_mid_s = 0.5 * (float(p4_seed.burn_start_min) + float(p4_seed.cutoff_min)) * 60.0 - float(p3_seed.cutoff_min) * 60.0
    mv4_half_dur_s = 0.5 * float(p4_seed.total_burn_time_min) * 60.0
    mv3_yaw = float(p3_seed.yaw_angle_deg)
    mv4_seed_yaw = float(p4_seed.yaw_angle_deg)
    mv4_seed_off_min = float(p4_seed.apsis_offset_min)

    def _solve_mv4(
        r3_c: np.ndarray,
        v3_c: np.ndarray,
        t3_c: float,
        m3_c: float,
        *,
        step_s: float,
        cur_hpop: dict[str, Any],
        refine_off: bool,
    ) -> dict[str, Any] | None:
        t_ap_guess = t3_c + max(600.0, j2_dt34_mid_s - mv4_seed_off_min * 60.0)
        t_ap, r_ap, v_ap = _find_hpop_apsis_near(
            cfg, r3_c, v3_c, t3_c, t_ap_guess, m3_c,
            t0_et=t0_et, hpop_cfg=cur_hpop,
        )
        center4_s = max(t3_c + 10.0, t_ap + mv4_seed_off_min * 60.0 - mv4_half_dur_s)
        win = 15.0 if equatorial_mode else 3.0

        def _eval4(off_min: float, yaw_deg: float) -> dict[str, Any] | None:
            clamped = max(-win, min(win, float(off_min)))
            t4_s = max(t3_c + 10.0, center4_s + clamped * 60.0)
            r4_s, v4_s = _hpop_propagate_coast(
                cfg, r_ap, v_ap, t_ap, t4_s, m3_c,
                t0_et=t0_et, hpop_cfg=cur_hpop,
            )
            cand = _hpop_burn_to_target_a(
                cfg, r4_s, v4_s, m3_c, t4_s, target_a_km, yaw_deg,
                t0_et=t0_et, hpop_cfg=cur_hpop, step_s=step_s, burn_index=int(p4_seed.maneuver_index),
            )
            if cand is not None:
                cand["mv4_offset_min"] = mv4_seed_off_min + clamped
            return cand

        if equatorial_mode:
            def _h_xy(cand: dict[str, Any]) -> tuple[float, float]:
                h = np.cross(cand["r_cutoff"], cand["v_cutoff"])
                hn = max(1.0e-12, float(np.linalg.norm(h)))
                return float(h[0]) / hn, float(h[1]) / hn

            off_c, yaw_c = 0.0, mv4_seed_yaw
            c_c = _eval4(off_c, yaw_c)
            if c_c is None:
                return None
            best_eq = c_c
            for _ in range(5 if refine_off else 3):
                if float(best_eq["post_i_deg"]) <= 0.002:
                    break
                hx0, hy0 = _h_xy(c_c)
                c_do = _eval4(off_c + 0.5, yaw_c)
                c_dy = _eval4(off_c, yaw_c + 0.25)
                if c_do is None or c_dy is None:
                    break
                hxo, hyo = _h_xy(c_do)
                hxy, hyy = _h_xy(c_dy)
                j11, j21 = (hxo - hx0) / 0.5, (hyo - hy0) / 0.5
                j12, j22 = (hxy - hx0) / 0.25, (hyy - hy0) / 0.25
                det = j11 * j22 - j12 * j21
                if abs(det) <= 1.0e-14:
                    break
                d_o = max(-6.0, min(6.0, -(j22 * hx0 - j12 * hy0) / det))
                d_y = max(-6.0, min(6.0, -(-j21 * hx0 + j11 * hy0) / det))
                off_c = max(-win, min(win, off_c + d_o))
                yaw_c = yaw_c + d_y
                c_n = _eval4(off_c, yaw_c)
                if c_n is None:
                    break
                if float(c_n["post_i_deg"]) < float(best_eq["post_i_deg"]):
                    best_eq = c_n
                c_c = c_n
            return best_eq

        # Non-equatorial 4A: secant on yaw for target_i, small offset sweep for min e
        def _solve_yaw(off_min: float, y_guess: float) -> dict[str, Any] | None:
            y0 = float(y_guess)
            c0 = _eval4(off_min, y0)
            if c0 is None:
                return None
            f0 = float(c0["post_i_deg"]) - target_i_deg
            if abs(f0) <= 0.002:
                return c0
            y1 = y0 + (0.4 if f0 > 0.0 else -0.4)
            c1 = _eval4(off_min, y1)
            if c1 is None:
                return c0
            f1 = float(c1["post_i_deg"]) - target_i_deg
            best_c = c1 if abs(f1) < abs(f0) else c0
            for _ in range(4):
                if abs(f1) <= 0.002 or abs(f1 - f0) <= 1.0e-9:
                    break
                y2 = max(y1 - 6.0, min(y1 + 6.0, y1 - f1 * (y1 - y0) / (f1 - f0)))
                c2 = _eval4(off_min, y2)
                if c2 is None:
                    break
                f2 = float(c2["post_i_deg"]) - target_i_deg
                if abs(f2) < abs(float(best_c["post_i_deg"]) - target_i_deg):
                    best_c = c2
                y0, f0, y1, f1 = y1, f1, y2, f2
            return best_c

        best4 = _solve_yaw(0.0, mv4_seed_yaw)
        if best4 is None or not refine_off:
            return best4
        byaw = float(best4["yaw_angle_deg"])
        scored: list[tuple[float, float, dict[str, Any]]] = []
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            cand = _eval4(off, byaw) if abs(off) > 1.0e-9 else best4
            if cand is not None:
                scored.append((float(cand["post_e"]), off, cand))
        if not scored:
            return best4
        scored.sort(key=lambda item: item[0])
        return _solve_yaw(scored[0][1], byaw) or scored[0][2]

    def _eval_a3(target_a3: float, *, step_s: float, fine: bool, refine_off: bool) -> tuple[dict[str, Any], dict[str, Any], float, dict[str, Any] | None] | None:
        cur_hpop = hpop_cfg if fine else search_hpop_cfg
        c3 = _hpop_burn_to_target_a(
            cfg, r3_s, v3_s, m_front_kg, t3_start, target_a3, mv3_yaw,
            t0_et=t0_et, hpop_cfg=cur_hpop, step_s=step_s, burn_index=int(p3_seed.maneuver_index),
        )
        if c3 is None:
            return None
        c4 = _solve_mv4(
            c3["r_cutoff"], c3["v_cutoff"], float(c3["cutoff_s"]), float(c3["post_mass_kg"]),
            step_s=step_s, cur_hpop=cur_hpop, refine_off=refine_off,
        )
        if c4 is None:
            return None
        c_trim: dict[str, Any] | None = None
        if p_trim_seed is not None:
            c_trim = _solve_equatorial_trim_burn_hpop(
                cfg, c4["r_cutoff"], c4["v_cutoff"], float(c4["cutoff_s"]), float(c4["post_mass_kg"]),
                p_trim_seed, t0_et=t0_et, hpop_cfg=cur_hpop, step_s=step_s,
            )
            if c_trim is None:
                return None
            return c3, c4, _wrap180(float(c_trim["cutoff_longitude_deg_e"]) - target_lon_deg), c_trim
        return c3, c4, _wrap180(float(c4["cutoff_longitude_deg_e"]) - target_lon_deg), None

    # Seed from actual J2 achieved post_a_km (not stale pulse target_post_a_km)
    a3_cur = float(p3_seed.post_a_km)
    min_a3 = float(p3_seed.post_a_km) - 1500.0
    max_a3 = target_a_km - 300.0

    # Coarse secant on a3
    r0 = _eval_a3(a3_cur, step_s=search_step_s, fine=False, refine_off=False)
    if r0 is None:
        raise RuntimeError("HPOP NA 尾段初始评估失败。")
    best_a3, best_err = a3_cur, abs(r0[2])
    a_prev, f_prev = a3_cur, r0[2]
    if best_err > 0.005:
        a_next = max(min_a3, min(max_a3, a3_cur + 40.0))
        r1 = _eval_a3(a_next, step_s=search_step_s, fine=False, refine_off=False)
        if r1 is not None:
            a_c, f_c = a_next, r1[2]
            if abs(f_c) < best_err:
                best_a3, best_err = a_c, abs(f_c)
            for _ in range(5):
                if abs(f_c) <= 0.005 or abs(f_c - f_prev) <= 1.0e-7:
                    break
                step_a = max(-300.0, min(300.0, -f_c * (a_c - a_prev) / (f_c - f_prev)))
                a_n = max(min_a3, min(max_a3, a_c + step_a))
                rn = _eval_a3(a_n, step_s=search_step_s, fine=False, refine_off=False)
                if rn is None:
                    break
                if abs(rn[2]) < best_err:
                    best_a3, best_err = a_n, abs(rn[2])
                a_prev, f_prev, a_c, f_c = a_c, f_c, a_n, rn[2]

    # Fine polish at final_step_s + full hpop_cfg
    rf = _eval_a3(best_a3, step_s=final_step_s, fine=True, refine_off=True)
    if rf is None:
        raise RuntimeError("HPOP NA 尾段高精度复算失败。")
    c3_f, c4_f, err_f, c_trim_f = rf
    if abs(err_f) > 0.004:
        a_p, f_p = best_a3, err_f
        rp = _eval_a3(best_a3 + 8.0, step_s=final_step_s, fine=True, refine_off=False)
        if rp is not None:
            a_c, f_c = best_a3 + 8.0, rp[2]
            if abs(f_c) < abs(err_f):
                best_a3, c3_f, c4_f, err_f, c_trim_f = a_c, rp[0], rp[1], f_c, rp[3]
            for _ in range(2):
                if abs(err_f) <= 0.003 or abs(f_c - f_p) <= 1.0e-7:
                    break
                step_a = max(-80.0, min(80.0, -f_c * (a_c - a_p) / (f_c - f_p)))
                a_n = max(min_a3, min(max_a3, a_c + step_a))
                rn = _eval_a3(a_n, step_s=final_step_s, fine=True, refine_off=True)
                if rn is None:
                    break
                if abs(rn[2]) < abs(err_f):
                    best_a3, c3_f, c4_f, err_f, c_trim_f = a_n, rn[0], rn[1], rn[2], rn[3]
                a_p, f_p, a_c, f_c = a_c, f_c, a_n, rn[2]

    p3_out = _param_from_hpop_cand(p3_seed, c3_f, target_a_km=best_a3, mode="HPOP微调")
    p4_out = _param_from_hpop_cand(p4_seed, c4_f, target_a_km=target_a_km, mode="HPOP微调")
    p4_out = replace(p4_out, apsis_offset_min=float(c4_f.get("mv4_offset_min", p4_seed.apsis_offset_min)))
    out_list = [p3_out, p4_out]
    if p_trim_seed is not None and c_trim_f is not None:
        p_trim_out = _param_from_hpop_cand(p_trim_seed, c_trim_f, target_a_km=target_a_km, mode="HPOP微调(equatorial_trim)")
        out_list.append(p_trim_out)
    return out_list


def refine_continuous_thrust_in_hpop(
    config: dict[str, Any],
    continuous_result: ContinuousThrustOptimizationResult,
    *,
    hpop_config: dict[str, Any] | None = None,
    include_orbit_history: bool = True,
    mission_mode: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Verify and differentially refine a continuous-thrust solution under full HPOP dynamics."""
    cfg = normalize_design_maneuver_strategy_payload(config)
    hpop_cfg = normalize_hpop_config(hpop_config if hpop_config is not None else cfg.get("hpop"))
    valid_modes = (
        MISSION_MODE_SUPERSYNC_5BURN,
        MISSION_MODE_SUPERSYNC_NA1P,
        MISSION_MODE_STANDARD_4BURN,
        MISSION_MODE_STANDARD_NA,
    )
    resolved_mode = (
        mission_mode
        if mission_mode in valid_modes
        else (
            continuous_result.mission_mode
            if continuous_result.mission_mode in valid_modes
            else resolve_mission_mode(cfg)
        )
    )
    ensure_hpop_spice_loaded()
    t0_et = utc_to_et(str(cfg["initial"]["t0_epoch"]))

    if progress_callback is not None:
        progress_callback(1, 5, "步骤 1/5：正在执行微调前 HPOP 基准验算...")
    before_ver = verify_continuous_thrust_in_hpop(
        cfg,
        continuous_result,
        hpop_config=hpop_cfg,
        include_orbit_history=False,
        mission_mode=resolved_mode,
    )

    sorted_params = sorted(continuous_result.parameters, key=lambda p: p.maneuver_index)
    final_step_s = max(0.5, float(cfg["continuous_thrust_optimizer"].get("final_integration_step_s", 10.0)))
    # At GTO apogee / GEO altitudes (r >= 20,000 km), 30s RK4 steps keep truncation error < 1e-13 while cutting RHS calls 3x
    fine_burn_step_s = max(final_step_s, 30.0)
    search_step_s = max(fine_burn_step_s, 60.0)
    search_hpop_cfg = dict(hpop_cfg)
    search_hpop_cfg["coast_rtol"] = max(float(hpop_cfg["coast_rtol"]), 1.0e-8)
    search_hpop_cfg["coast_atol"] = max(float(hpop_cfg["coast_atol"]), 1.0e-9)

    is_standard = is_standard_mode(resolved_mode)
    has_trim_burn = is_standard and len(sorted_params) >= 3 and _is_equatorial_trim_param(sorted_params[-1])
    tail_count = 3 if has_trim_burn else 2
    front_count = max(0, len(sorted_params) - tail_count)

    if progress_callback is not None:
        progress_callback(2, 5, f"步骤 2/5：正在 HPOP 下对齐前段 MV1~MV{front_count} 关机目标...")

    def _run_hpop_front_and_tail(
        front_shifts_min: dict[int, float] | None = None,
    ) -> list[ContinuousThrustManeuverParameter]:
        r_c, v_c = _initial_state_km(cfg)
        t_c = 0.0
        m_c = float(cfg["initial"]["m0_kg"])
        front_out: list[ContinuousThrustManeuverParameter] = []

        for pos in range(front_count):
            param = sorted_params[pos]
            b_idx = int(param.maneuver_index)
            shift_min = float(front_shifts_min.get(b_idx, 0.0)) if front_shifts_min else 0.0
            burn_start_s = max(t_c + 10.0, float(param.burn_start_min) * 60.0 + shift_min * 60.0)
            if burn_start_s > t_c + 1.0e-6:
                r_c, v_c = _hpop_propagate_coast(
                    cfg, r_c, v_c, t_c, burn_start_s, m_c,
                    t0_et=t0_et, hpop_cfg=hpop_cfg,
                )
                t_c = burn_start_s
            target_a_km = float(param.post_a_km if param.post_a_km > 0.0 else param.target_post_a_km)
            r_norm_cur = float(np.linalg.norm(r_c))
            cur_burn_step_s = fine_burn_step_s if r_norm_cur >= 20000.0 else final_step_s
            cand = _hpop_burn_to_target_a(
                cfg, r_c, v_c, m_c, burn_start_s, target_a_km, float(param.yaw_angle_deg),
                t0_et=t0_et, hpop_cfg=hpop_cfg, step_s=cur_burn_step_s, burn_index=b_idx,
            )
            if cand is None:
                raise RuntimeError(f"HPOP 微调前段 MV{b_idx} 积分未能到达目标半长轴。")
            p_out = _param_from_hpop_cand(param, cand, target_a_km=target_a_km, mode="HPOP微调")
            if abs(shift_min) > 1.0e-6:
                p_out = replace(p_out, apsis_offset_min=float(param.apsis_offset_min) + shift_min)
            front_out.append(p_out)
            r_c, v_c = cand["r_cutoff"], cand["v_cutoff"]
            t_c, m_c = float(cand["cutoff_s"]), float(cand["post_mass_kg"])

        if is_standard:
            if has_trim_burn:
                tail_out = _refine_4burn_tail_in_hpop(
                    cfg, r_c, v_c, t_c, m_c,
                    sorted_params[-3], sorted_params[-2],
                    t0_et=t0_et, hpop_cfg=hpop_cfg, search_hpop_cfg=search_hpop_cfg,
                    search_step_s=search_step_s, final_step_s=fine_burn_step_s,
                    p_trim_seed=sorted_params[-1],
                )
            else:
                tail_out = _refine_4burn_tail_in_hpop(
                    cfg, r_c, v_c, t_c, m_c,
                    sorted_params[-2], sorted_params[-1],
                    t0_et=t0_et, hpop_cfg=hpop_cfg, search_hpop_cfg=search_hpop_cfg,
                    search_step_s=search_step_s, final_step_s=fine_burn_step_s,
                )
            return front_out + tail_out
        p_pen, p_last = _refine_5burn_tail_in_hpop(
            cfg, front_out, r_c, v_c, t_c, m_c,
            sorted_params[-2], sorted_params[-1],
            t0_et=t0_et, hpop_cfg=hpop_cfg, search_hpop_cfg=search_hpop_cfg,
            search_step_s=search_step_s, final_step_s=fine_burn_step_s,
        )
        return front_out + [p_pen, p_last]

    if progress_callback is not None:
        progress_callback(3, 5, "步骤 3/5：正在 HPOP 下执行末段差分修正微调...")

    refined_params = _run_hpop_front_and_tail()

    # Optional HPOP RAAN / ΔRAAN closed-loop off-apsis refinement when RAAN constraint is active and violated
    raan_enabled, _ = _terminal_raan_constraint(cfg)
    raan_delta_enabled, _ = _terminal_raan_delta_constraint(cfg)
    if (raan_enabled or raan_delta_enabled) and front_count >= 1:
        viol0, signed0 = _hpop_raan_violation_and_signed(cfg, refined_params)
        if viol0 > 1.0e-6:
            front_indices = [int(sorted_params[i].maneuver_index) for i in range(front_count)]
            cfg_off_indices = [int(v) for v in cfg["apsis"].get("off_apsis_burn_indices", [1, 2, 3])]
            ctrl_candidates = [idx for idx in cfg_off_indices if idx in front_indices]
            ctrl_idx = ctrl_candidates[0] if ctrl_candidates else front_indices[0]
            max_shift_min = max(30.0, float(cfg["apsis"].get("off_apsis_max_offset_min", 45.0)))

            best_params = refined_params
            best_viol = viol0
            cache_raan: dict[float, tuple[list[ContinuousThrustManeuverParameter], float, float]] = {
                0.0: (refined_params, viol0, signed0)
            }

            def _eval_raan_shift(shift_val: float) -> tuple[list[ContinuousThrustManeuverParameter], float, float] | None:
                s_clamped = max(-max_shift_min, min(max_shift_min, float(shift_val)))
                key = round(s_clamped, 3)
                if key in cache_raan:
                    return cache_raan[key]
                try:
                    p_try = _run_hpop_front_and_tail({ctrl_idx: s_clamped})
                except Exception:
                    return None
                v_try, sg_try = _hpop_raan_violation_and_signed(cfg, p_try)
                res_tuple = (p_try, v_try, sg_try)
                cache_raan[key] = res_tuple
                return res_tuple

            # Probe ±8 min to estimate sensitivity d(signed_raan)/d(shift_min)
            probe_best: tuple[float, float, float] | None = None
            for probe_shift in (8.0, -8.0):
                ev = _eval_raan_shift(probe_shift)
                if ev is None:
                    continue
                p_tr, v_tr, sg_tr = ev
                if v_tr < best_viol:
                    best_params, best_viol = p_tr, v_tr
                if best_viol <= 1.0e-6:
                    break
                if probe_best is None or v_tr < probe_best[1]:
                    probe_best = (probe_shift, v_tr, sg_tr)

            if best_viol > 1.0e-6 and probe_best is not None:
                x0, f0 = 0.0, signed0
                x1, _, f1 = probe_best
                for _ in range(5):
                    if best_viol <= 1.0e-6 or abs(f1 - f0) <= 1.0e-7:
                        break
                    # Aim slightly inside window (push 15% past boundary) to clear margin cleanly
                    step_s = -1.15 * f1 * (x1 - x0) / (f1 - f0)
                    step_s = max(-20.0, min(20.0, step_s))
                    x2 = max(-max_shift_min, min(max_shift_min, x1 + step_s))
                    if abs(x2 - x1) < 0.1:
                        break
                    ev2 = _eval_raan_shift(x2)
                    if ev2 is None:
                        break
                    p2, v2, f2 = ev2
                    if v2 < best_viol:
                        best_params, best_viol = p2, v2
                    x0, f0, x1, f1 = x1, f1, x2, f2
            refined_params = best_params

    if progress_callback is not None:
        progress_callback(4, 5, "步骤 4/5：正在生成微调后 HPOP 全程高精度轨迹与约束复核...")

    seed_for_verify = replace(
        continuous_result,
        parameters=refined_params,
        mission_mode=resolved_mode,
    )
    after_ver = verify_continuous_thrust_in_hpop(
        cfg,
        seed_for_verify,
        hpop_config=hpop_cfg,
        include_orbit_history=include_orbit_history,
        mission_mode=resolved_mode,
    )
    refined_hpop_res = replace(
        after_ver["hpop_result"],
        parameters=[replace(p, optimization_mode="HPOP微调") for p in after_ver["hpop_result"].parameters],
        optimization_scope="hpop_refine",
    )
    comparison_vs_j2 = _compare_results(cfg, continuous_result, refined_hpop_res, mission_mode=resolved_mode)
    if progress_callback is not None:
        progress_callback(5, 5, "HPOP 微调与复核完成")

    return {
        "hpop_result": refined_hpop_res,
        "before_hpop_result": before_ver["hpop_result"],
        "before_comparison": before_ver["comparison"],
        "after_comparison": comparison_vs_j2,
        "hpop_config": hpop_cfg,
        "mission_mode": resolved_mode,
    }
