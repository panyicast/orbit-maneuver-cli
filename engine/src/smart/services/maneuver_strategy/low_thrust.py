from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from scipy.integrate import ode as scipy_ode
except Exception:  # pragma: no cover - optional runtime fallback
    scipy_ode = None

from smart.logging import get_logger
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
from .constants import G0_M_S2
from .config import _burn_longitude_window
from .models import ContinuousThrustManeuverParameter, DesignManeuverBurn
from .propagator import _burn_time_for_delta_v, _cached_t0_and_gmst, _in_window, _initial_state_km, _local_horizontal_direction, _longitude_deg, _make_j2_rhs_list, _propagate_state_to_elapsed, _require_j2_enabled, _rv_to_coe, _vis_viva_period_s, _wrap180

_log = get_logger(__name__)

def _resolve_param_attitude(
    config: dict[str, Any],
    parameter: ContinuousThrustManeuverParameter,
    r_start_km: np.ndarray,
    v_start_km_s: np.ndarray,
) -> tuple[str, tuple[float, float, float] | None]:
    att_mode = normalize_attitude_mode(
        getattr(parameter, "attitude_mode", None) or resolve_burn_attitude_mode(config, int(parameter.maneuver_index))
    )
    if att_mode != ATTITUDE_MODE_INERTIAL_FIXED:
        return att_mode, None
    raw_u = getattr(parameter, "inertial_thrust_unit_j2000", None)
    if isinstance(raw_u, (list, tuple)) and len(raw_u) == 3:
        ux, uy, uz = float(raw_u[0]), float(raw_u[1]), float(raw_u[2])
        un = math.sqrt(ux * ux + uy * uy + uz * uz)
        if un > 1.0e-12:
            return att_mode, (ux / un, uy / un, uz / un)
    # Fallback: estimate from anchor position
    anchor = resolve_inertial_anchor(config)
    if anchor == INERTIAL_ANCHOR_IGNITION:
        r_ref = r_start_km
    else:
        burn_start_s = float(parameter.burn_start_min) * 60.0
        settle_s = max(0.0, float(parameter.settle_duration_min) * 60.0)
        cutoff_s = float(parameter.cutoff_min) * 60.0
        mid_s = 0.5 * (burn_start_s + settle_s + cutoff_s)
        if mid_s > burn_start_s + 1.0e-6:
            r_ref, _ = _propagate_state_to_elapsed(config, r_start_km, v_start_km_s, burn_start_s, mid_s)
        else:
            r_ref = r_start_km
    u = local_horizontal_yaw_direction(r_ref, float(parameter.yaw_angle_deg))
    un = float(np.linalg.norm(u))
    if un > 1.0e-12:
        return att_mode, (float(u[0]) / un, float(u[1]) / un, float(u[2]) / un)
    return att_mode, (1.0, 0.0, 0.0)


def _propagate_continuous_parameter_to_cutoff(
    config: dict[str, Any],
    r_start_km: np.ndarray,
    v_start_km_s: np.ndarray,
    mass_kg: float,
    parameter: ContinuousThrustManeuverParameter,
) -> tuple[np.ndarray, np.ndarray, float]:
    _require_j2_enabled(config)
    earth = config["earth"]
    engine = config["engine"]
    mu = float(earth["mu_km3_s2"])
    j2_mu_re2 = float(earth["J2"]) * mu * float(earth["Re_km"]) ** 2
    yaw_rad = math.radians(float(parameter.yaw_angle_deg))
    yaw_cos = math.cos(yaw_rad)
    yaw_sin = math.sin(yaw_rad)
    att_mode, fixed_dir = _resolve_param_attitude(config, parameter, r_start_km, v_start_km_s)

    state = (
        float(r_start_km[0]),
        float(r_start_km[1]),
        float(r_start_km[2]),
        float(v_start_km_s[0]),
        float(v_start_km_s[1]),
        float(v_start_km_s[2]),
        max(1.0, float(mass_kg)),
    )
    current_s = float(parameter.burn_start_min) * 60.0
    cutoff_s = float(parameter.cutoff_min) * 60.0
    if cutoff_s <= current_s:
        return np.asarray(state[:3], dtype=float), np.asarray(state[3:6], dtype=float), float(state[6])
    main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))
    phases = (
        (
            max(0.0, float(parameter.settle_duration_min) * 60.0),
            max(0.0, float(engine["F_set_N"])),
            max(1.0, float(engine["Isp_set_s"])),
        ),
        (
            max(0.0, cutoff_s - current_s - max(0.0, float(parameter.settle_duration_min) * 60.0)),
            max(0.0, float(engine["F_main_N"])),
            main_isp_s,
        ),
    )
    step_limit_s = max(0.5, float(config["continuous_thrust_optimizer"]["final_integration_step_s"]))
    for duration_s, thrust_n, isp_s in phases:
        phase_end_s = min(cutoff_s, current_s + duration_s)
        mdot = -float(thrust_n) / (max(1.0, float(isp_s)) * G0_M_S2) if thrust_n > 0.0 else 0.0
        while current_s < phase_end_s - 1.0e-12:
            step_s = min(step_limit_s, phase_end_s - current_s)
            state = _rk4_low_thrust_scalar_step(
                state, step_s, yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
                attitude_mode=att_mode, fixed_dir=fixed_dir,
            )
            current_s += step_s
    return np.asarray(state[:3], dtype=float), np.asarray(state[3:6], dtype=float), float(state[6])


def _build_continuous_orbit_history_and_burn_states(
    config: dict[str, Any],
    parameters: list[ContinuousThrustManeuverParameter],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    _require_j2_enabled(config)
    sorted_params = sorted(parameters, key=lambda item: item.maneuver_index)
    continuous_cfg = config["continuous_thrust_optimizer"]
    sample_interval_s = max(1.0, float(continuous_cfg.get("history_sample_interval_s", 60.0)))
    final_step_s = max(0.5, float(continuous_cfg["final_integration_step_s"]))
    earth = config["earth"]
    mu = float(earth["mu_km3_s2"])
    re_km = float(earth["Re_km"])
    j2_mu_re2 = float(earth["J2"]) * mu * re_km * re_km
    omega_e = float(earth["omega_e_rad_s"])
    _t0_dt, theta0 = _cached_t0_and_gmst(str(config["initial"]["t0_epoch"]))
    engine = config["engine"]
    burn_limit = config["burn_limit"]
    use_settling = bool(engine.get("use_settling", True))
    include_settling = bool(burn_limit.get("include_settling_in_burn_time", True))
    settle_thrust_n = max(0.0, float(engine["F_set_N"]))
    settle_isp_s = max(1.0, float(engine["Isp_set_s"]))
    main_thrust_n = max(0.0, float(engine["F_main_N"]))
    main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))

    raw_samples: list[
        tuple[float, float, float, float, float, float, float, float, str, bool, float | None, str, tuple[float, float, float] | None]
    ] = []

    def push_sample(
        t_s: float,
        rx: float,
        ry: float,
        rz: float,
        vx: float,
        vy: float,
        vz: float,
        mk: float,
        phase: str,
        is_event: bool,
        yaw_opt: float | None,
        att_mode_opt: str = ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
        fixed_dir_opt: tuple[float, float, float] | None = None,
    ) -> None:
        if raw_samples and abs(raw_samples[-1][0] - t_s) <= 1.0e-6:
            if is_event or not raw_samples[-1][9]:
                raw_samples[-1] = (t_s, rx, ry, rz, vx, vy, vz, mk, phase, is_event, yaw_opt, att_mode_opt, fixed_dir_opt)
            return
        raw_samples.append((t_s, rx, ry, rz, vx, vy, vz, mk, phase, is_event, yaw_opt, att_mode_opt, fixed_dir_opt))

    r_cur, v_cur = _initial_state_km(config)
    t_cur = 0.0
    m_cur = float(config["initial"]["m0_kg"])
    push_sample(0.0, float(r_cur[0]), float(r_cur[1]), float(r_cur[2]), float(v_cur[0]), float(v_cur[1]), float(v_cur[2]), m_cur, "coast", True, None)

    rhs = _make_j2_rhs_list(mu, True, j2_mu_re2)
    burn_states: dict[int, dict[str, Any]] = {}

    for param in sorted_params:
        idx = int(param.maneuver_index)
        burn_start_s = float(param.burn_start_min) * 60.0
        cutoff_s = float(param.cutoff_min) * 60.0
        yaw_deg = float(param.yaw_angle_deg)
        yaw_rad = math.radians(yaw_deg)
        yaw_cos = math.cos(yaw_rad)
        yaw_sin = math.sin(yaw_rad)

        if burn_start_s > t_cur + 1.0e-6:
            period_s = _vis_viva_period_s(
                [float(r_cur[0]), float(r_cur[1]), float(r_cur[2]), float(v_cur[0]), float(v_cur[1]), float(v_cur[2])],
                mu,
            )
            max_step = max(60.0, period_s / 16.0) if period_s is not None else 600.0
            next_s = math.ceil(t_cur / sample_interval_s) * sample_interval_s
            if next_s <= t_cur + 1.0e-6:
                next_s += sample_interval_s
            if scipy_ode is not None:
                solver = scipy_ode(rhs).set_integrator(
                    "dop853",
                    rtol=1.0e-10,
                    atol=1.0e-11,
                    max_step=max_step,
                    nsteps=200000,
                )
                solver.set_initial_value(
                    [float(r_cur[0]), float(r_cur[1]), float(r_cur[2]), float(v_cur[0]), float(v_cur[1]), float(v_cur[2])],
                    t_cur,
                )
                while next_s < burn_start_s - 1.0e-6:
                    yv = solver.integrate(next_s)
                    push_sample(next_s, float(yv[0]), float(yv[1]), float(yv[2]), float(yv[3]), float(yv[4]), float(yv[5]), m_cur, "coast", False, None)
                    next_s += sample_interval_s
                yv = solver.integrate(burn_start_s)
                r_cur = np.asarray([float(yv[0]), float(yv[1]), float(yv[2])], dtype=float)
                v_cur = np.asarray([float(yv[3]), float(yv[4]), float(yv[5])], dtype=float)
            else:
                while next_s < burn_start_s - 1.0e-6:
                    r_tmp, v_tmp = _propagate_state_to_elapsed(config, r_cur, v_cur, t_cur, next_s)
                    push_sample(next_s, float(r_tmp[0]), float(r_tmp[1]), float(r_tmp[2]), float(v_tmp[0]), float(v_tmp[1]), float(v_tmp[2]), m_cur, "coast", False, None)
                    r_cur, v_cur, t_cur = r_tmp, v_tmp, next_s
                    next_s += sample_interval_s
                r_cur, v_cur = _propagate_state_to_elapsed(config, r_cur, v_cur, t_cur, burn_start_s)
            t_cur = burn_start_s

        r_start_list = [float(r_cur[0]), float(r_cur[1]), float(r_cur[2])]
        v_start_list = [float(v_cur[0]), float(v_cur[1]), float(v_cur[2])]
        mass_start = float(m_cur)
        att_mode, fixed_dir = _resolve_param_attitude(config, param, r_cur, v_cur)

        settle_s = max(0.0, float(param.settle_duration_min) * 60.0) if (use_settling and include_settling) else max(0.0, float(param.settle_duration_min) * 60.0)
        settle_s = min(settle_s, max(0.0, cutoff_s - burn_start_s))
        mid_s = 0.5 * (burn_start_s + settle_s + cutoff_s)
        mid_state: tuple[float, ...] | None = None

        st: tuple[float, ...] = (
            r_start_list[0],
            r_start_list[1],
            r_start_list[2],
            v_start_list[0],
            v_start_list[1],
            v_start_list[2],
            max(1.0, mass_start),
        )
        push_sample(
            t_cur,
            st[0], st[1], st[2], st[3], st[4], st[5], st[6],
            "settle" if settle_s > 0.0 else "orbit_control",
            True,
            yaw_deg,
            att_mode,
            fixed_dir,
        )
        if abs(mid_s - t_cur) <= 1.0e-9:
            mid_state = st

        phases = (
            ("settle", settle_s, settle_thrust_n, settle_isp_s),
            ("orbit_control", max(0.0, cutoff_s - t_cur - settle_s), main_thrust_n, main_isp_s),
        )
        last_phase = "orbit_control" if cutoff_s - burn_start_s > settle_s + 1.0e-9 else ("settle" if settle_s > 0.0 else "orbit_control")
        next_s = math.ceil(t_cur / sample_interval_s) * sample_interval_s
        if next_s <= t_cur + 1.0e-6:
            next_s += sample_interval_s

        for phase_name, duration_s, thrust_n, isp_s in phases:
            phase_end_s = min(cutoff_s, t_cur + duration_s)
            mdot = -float(thrust_n) / (max(1.0, float(isp_s)) * G0_M_S2) if thrust_n > 0.0 else 0.0
            while t_cur < phase_end_s - 1.0e-12:
                step_s = min(final_step_s, phase_end_s - t_cur)
                prev_st = st
                prev_t = t_cur
                st = _rk4_low_thrust_scalar_step(
                    st, step_s, yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
                    attitude_mode=att_mode, fixed_dir=fixed_dir,
                )
                t_cur += step_s
                if mid_state is None and prev_t <= mid_s <= t_cur + 1.0e-9:
                    dt_mid = max(0.0, min(step_s, mid_s - prev_t))
                    mid_state = (
                        _rk4_low_thrust_scalar_step(
                            prev_st, dt_mid, yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
                            attitude_mode=att_mode, fixed_dir=fixed_dir,
                        )
                        if dt_mid > 1.0e-9
                        else prev_st
                    )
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

        if mid_state is None:
            mid_state = st
        push_sample(t_cur, st[0], st[1], st[2], st[3], st[4], st[5], st[6], last_phase, True, yaw_deg, att_mode, fixed_dir)
        burn_states[idx] = {
            "r_start": r_start_list,
            "v_start": v_start_list,
            "mass_start": mass_start,
            "r_mid": [mid_state[0], mid_state[1], mid_state[2]],
            "v_mid": [mid_state[3], mid_state[4], mid_state[5]],
            "mid_s": mid_s,
            "r_cutoff": [st[0], st[1], st[2]],
            "v_cutoff": [st[3], st[4], st[5]],
            "mass_cutoff": float(st[6]),
        }
        r_cur = np.asarray(st[:3], dtype=float)
        v_cur = np.asarray(st[3:6], dtype=float)
        m_cur = float(st[6])

    sqrt = math.sqrt
    atan2 = math.atan2
    acos = math.acos
    asin = math.asin
    sin = math.sin
    cos = math.cos
    hypot = math.hypot
    degrees = math.degrees
    two_pi = 2.0 * math.pi
    nan_val = float("nan")
    rows: list[dict[str, Any]] = []

    for t_s, rx, ry, rz, vx, vy, vz, mk, phase, is_event, yaw_opt, att_mode_opt, fixed_dir_opt in raw_samples:
        radius = sqrt(rx * rx + ry * ry + rz * rz)
        speed_sq = vx * vx + vy * vy + vz * vz
        hx = ry * vz - rz * vy
        hy = rz * vx - rx * vz
        hz = rx * vy - ry * vx
        h_norm = sqrt(hx * hx + hy * hy + hz * hz)
        nx, ny = -hy, hx
        n_norm = hypot(nx, ny)
        inv_mu = 1.0 / mu
        inv_r = 1.0 / radius
        evx = (vy * hz - vz * hy) * inv_mu - rx * inv_r
        evy = (vz * hx - vx * hz) * inv_mu - ry * inv_r
        evz = (vx * hy - vy * hx) * inv_mu - rz * inv_r
        e_val = sqrt(evx * evx + evy * evy + evz * evz)
        energy = 0.5 * speed_sq - mu * inv_r
        a_km = -mu / (2.0 * energy)
        inc_rad = acos(max(-1.0, min(1.0, hz / h_norm)))
        raan_rad = atan2(ny, nx) if n_norm > 1.0e-12 else 0.0
        if e_val > 1.0e-10 and n_norm > 1.0e-12:
            n_cross_e_x = ny * evz
            n_cross_e_y = -nx * evz
            n_cross_e_z = nx * evy - ny * evx
            e_cross_r_x = evy * rz - evz * ry
            e_cross_r_y = evz * rx - evx * rz
            e_cross_r_z = evx * ry - evy * rx
            argp_rad = atan2(
                (n_cross_e_x * hx + n_cross_e_y * hy + n_cross_e_z * hz) / (h_norm * n_norm * e_val),
                (nx * evx + ny * evy) / (n_norm * e_val),
            )
            true_rad = atan2(
                (e_cross_r_x * hx + e_cross_r_y * hy + e_cross_r_z * hz) / (h_norm * e_val * radius),
                (evx * rx + evy * ry + evz * rz) / (e_val * radius),
            )
        else:
            argp_rad = 0.0
            if n_norm > 1.0e-12:
                n_hat_x, n_hat_y = nx / n_norm, ny / n_norm
                hx_hat, hy_hat, hz_hat = hx / h_norm, hy / h_norm, hz / h_norm
                qx = -hz_hat * n_hat_y
                qy = hz_hat * n_hat_x
                qz = hx_hat * n_hat_y - hy_hat * n_hat_x
                true_rad = atan2(rx * qx + ry * qy + rz * qz, rx * n_hat_x + ry * n_hat_y)
            else:
                true_rad = atan2(ry, rx)

        theta = theta0 + omega_e * t_s
        cth = cos(theta)
        sth = sin(theta)
        x_ecef = cth * rx + sth * ry
        y_ecef = -sth * rx + cth * ry
        lon_deg = ((degrees(atan2(y_ecef, x_ecef)) + 180.0) % 360.0) - 180.0
        lat_deg = degrees(atan2(rz, hypot(x_ecef, y_ecef)))
        alt_km = radius - re_km

        if yaw_opt is not None:
            yr = math.radians(yaw_opt)
            yc = cos(yr)
            ys = sin(yr)
            if fixed_dir_opt is not None:
                dx, dy, dz = fixed_dir_opt
            elif att_mode_opt == ATTITUDE_MODE_VNC_FIXED:
                dx, dy, dz = vnc_dir_tuple(rx, ry, rz, vx, vy, vz, yc, ys)
            else:
                xy_n = hypot(rx, ry)
                if xy_n <= 1.0e-12:
                    ex_d, ey_d = 0.0, 1.0
                else:
                    ex_d, ey_d = -ry / xy_n, rx / xy_n
                ir2 = 1.0 / max(1.0e-24, radius * radius)
                dn_x = -rz * rx * ir2
                dn_y = -rz * ry * ir2
                dn_z = 1.0 - rz * rz * ir2
                dnn = sqrt(dn_x * dn_x + dn_y * dn_y + dn_z * dn_z)
                if dnn <= 1.0e-12:
                    dn_x, dn_y, dn_z = -ey_d, ex_d, 0.0
                    dnn = sqrt(dn_x * dn_x + dn_y * dn_y)
                idnn = 1.0 / dnn
                dx = yc * ex_d - ys * dn_x * idnn
                dy = yc * ey_d - ys * dn_y * idnn
                dz = -ys * dn_z * idnn
            dx_e = cth * dx + sth * dy
            dy_e = -sth * dx + cth * dy
            dn = sqrt(dx_e * dx_e + dy_e * dy_e + dz * dz)
            if dn > 0.0:
                thrust_lon = ((degrees(atan2(dy_e, dx_e)) + 180.0) % 360.0) - 180.0
                thrust_lat = degrees(asin(max(-1.0, min(1.0, dz / dn))))
            else:
                thrust_lon = thrust_lat = nan_val
            alpha_out = float(yaw_opt)
            beta_out = 0.0
        else:
            thrust_lon = thrust_lat = nan_val
            alpha_out = beta_out = nan_val

        rows.append(
            {
                "elapsed_time_s": t_s,
                "elapsed_time_min": t_s / 60.0,
                "phase": phase,
                "is_event_point": 1 if is_event else 0,
                "semi_major_axis_m": a_km * 1000.0,
                "eccentricity": e_val,
                "inclination_deg": degrees(inc_rad),
                "raan_deg": degrees(raan_rad % two_pi) % 360.0,
                "argument_of_perigee_deg": degrees(argp_rad % two_pi) % 360.0,
                "true_anomaly_deg": degrees(true_rad % two_pi) % 360.0,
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
                "subsatellite_longitude_deg": lon_deg,
                "subsatellite_latitude_deg": lat_deg,
                "subsatellite_altitude_m": alt_km * 1000.0,
                "orbit_height_m": alt_km * 1000.0,
                "mass_kg": mk,
            }
        )

    return rows, burn_states


def _evaluate_first_continuous_thrust_candidate(
    config: dict[str, Any],
    r_start: np.ndarray,
    v_start: np.ndarray,
    burn_start_s: float,
    mass_kg: float,
    burn: DesignManeuverBurn,
    target_post_a_km: float,
    yaw_angle_deg: float,
    objective_formula: str,
    *,
    integration_step_s: float,
) -> dict[str, Any] | None:
    target_control_metric, target_control_value_km = _continuous_control_target(config, burn, target_post_a_km)
    burn_result = _integrate_low_thrust_to_target_metric(
        config,
        r_start,
        v_start,
        mass_kg,
        burn_start_s,
        target_control_metric,
        target_control_value_km,
        yaw_angle_deg,
        integration_step_s=integration_step_s,
        burn_index=int(burn.index),
    )
    if burn_result is None:
        return None
    r_cutoff = np.asarray(burn_result["r_cutoff"], dtype=float)
    v_cutoff = np.asarray(burn_result["v_cutoff"], dtype=float)
    cutoff_s = float(burn_result["cutoff_s"])
    total_burn_s = float(burn_result["total_burn_time_s"])
    propellant_kg = max(0.0, float(mass_kg) - float(burn_result["post_mass_kg"]))
    post_a, post_e, post_i_rad, post_raan_rad, *_ = _rv_to_coe(r_cutoff, v_cutoff, mu=float(config["earth"]["mu_km3_s2"]))
    post_i_deg = math.degrees(post_i_rad)
    post_raan_deg = math.degrees(post_raan_rad) % 360.0
    future = _first_burn_future_impulse_propellant(config, post_a, post_e, post_i_deg, float(burn_result["post_mass_kg"]))
    future_apogee_propellant_kg = float(future["apogee_propellant_kg"])
    future_perigee_propellant_kg = float(future["perigee_propellant_kg"])
    objective_delta_g_kg = propellant_kg + future_apogee_propellant_kg + future_perigee_propellant_kg
    ignition_longitude = _longitude_deg(config, r_start, burn_start_s)
    cutoff_longitude = _longitude_deg(config, r_cutoff, cutoff_s)
    target_ra_km = float(burn.post_a_km) * (1.0 + float(burn.post_e))
    return {
        "burn_start_s": float(burn_start_s),
        "settle_end_s": float(burn_start_s) + float(burn_result["settle_duration_s"]),
        "cutoff_s": cutoff_s,
        "yaw_angle_deg": float(yaw_angle_deg),
        "ignition_longitude_deg_e": ignition_longitude,
        "cutoff_longitude_deg_e": cutoff_longitude,
        "delta_v_mps": float(burn_result["delta_v_mps"]),
        "total_burn_time_s": total_burn_s,
        "settle_duration_s": float(burn_result["settle_duration_s"]),
        "orbit_control_duration_s": float(burn_result["orbit_control_duration_s"]),
        "propellant_kg": propellant_kg,
        "trim_delta_v_mps": 0.0,
        "trim_propellant_kg": 0.0,
        "future_apogee_raise_propellant_kg": future_apogee_propellant_kg,
        "future_perigee_lower_propellant_kg": future_perigee_propellant_kg,
        "future_apogee_delta_v_mps": float(future["apogee_delta_v_mps"]),
        "future_perigee_delta_v_mps": float(future["perigee_delta_v_mps"]),
        "objective_delta_g_kg": objective_delta_g_kg,
        "terminal_lon_excess_deg": 0.0,
        "terminal_i_excess_deg": 0.0,
        "terminal_i_error_abs_deg": 0.0,
        "terminal_e_excess": 0.0,
        "terminal_e_error_abs": 0.0,
        "apsis_timing_error_s": 0.0,
        "apogee_radius_error_km": abs(float(post_a) * (1.0 + float(post_e)) - target_ra_km),
        "inclination_error_deg": 0.0,
        "inclination_excess_deg": 0.0,
        "post_a_km": float(post_a),
        "post_e": float(post_e),
        "post_i_deg": post_i_deg,
        "post_raan_deg": post_raan_deg,
        "post_mass_kg": max(1.0, float(burn_result["post_mass_kg"])),
        "duration_ok": total_burn_s <= float(config["burn_limit"]["max_total_burn_time_min"]) * 60.0 + 1.0e-9,
        "longitude_ok": _in_window(ignition_longitude, _burn_longitude_window(config, int(burn.index), kind="planning")),
        "r_cutoff": r_cutoff,
        "v_cutoff": v_cutoff,
        "pulse_time_offset_s": abs(float(burn_start_s) - float(burn.elapsed_min) * 60.0),
        "pulse_yaw_offset_deg": abs(float(yaw_angle_deg) - float(burn.alpha_deg)),
        "objective_formula": objective_formula,
        "attitude_mode": str(burn_result.get("attitude_mode", ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW)),
        "inertial_thrust_unit_j2000": burn_result.get("inertial_thrust_unit_j2000"),
    }


def _first_burn_future_impulse_propellant(
    config: dict[str, Any],
    post_a_km: float,
    post_e: float,
    post_i_deg: float,
    post_mass_kg: float,
) -> dict[str, float]:
    mu = float(config["earth"]["mu_km3_s2"])
    sync_radius_km = float(config["target"]["a_km"])
    ra_km = float(post_a_km) * (1.0 + float(post_e))
    if sync_radius_km <= 0.0 or ra_km <= sync_radius_km:
        return {
            "apogee_delta_v_mps": float("inf"),
            "perigee_delta_v_mps": float("inf"),
            "apogee_propellant_kg": float("inf"),
            "perigee_propellant_kg": float("inf"),
        }
    transfer_a_km = 0.5 * (ra_km + sync_radius_km)
    current_apogee_speed_km_s = math.sqrt(max(0.0, mu * (2.0 / ra_km - 1.0 / float(post_a_km))))
    transfer_apogee_speed_km_s = math.sqrt(max(0.0, mu * (2.0 / ra_km - 1.0 / transfer_a_km)))
    di_rad = math.radians(abs(float(post_i_deg) - float(config["target"]["i_deg"])))
    apogee_delta_v_km_s = math.sqrt(
        max(
            0.0,
            current_apogee_speed_km_s**2
            + transfer_apogee_speed_km_s**2
            - 2.0 * current_apogee_speed_km_s * transfer_apogee_speed_km_s * math.cos(di_rad),
        )
    )
    apogee_delta_v_mps = apogee_delta_v_km_s * 1000.0
    apogee_propellant_kg = _burn_time_for_delta_v(config, post_mass_kg, apogee_delta_v_mps)["propellant_kg"]
    mass_after_apogee = max(1.0, float(post_mass_kg) - apogee_propellant_kg)
    transfer_perigee_speed_km_s = math.sqrt(max(0.0, mu * (2.0 / sync_radius_km - 1.0 / transfer_a_km)))
    sync_speed_km_s = math.sqrt(max(0.0, mu / sync_radius_km))
    perigee_delta_v_mps = abs(transfer_perigee_speed_km_s - sync_speed_km_s) * 1000.0
    perigee_propellant_kg = _burn_time_for_delta_v(config, mass_after_apogee, perigee_delta_v_mps)["propellant_kg"]
    return {
        "apogee_delta_v_mps": apogee_delta_v_mps,
        "perigee_delta_v_mps": perigee_delta_v_mps,
        "apogee_propellant_kg": apogee_propellant_kg,
        "perigee_propellant_kg": perigee_propellant_kg,
    }


def _low_thrust_metric_scalar(
    rx: float,
    ry: float,
    rz: float,
    vx: float,
    vy: float,
    vz: float,
    mu: float,
    metric: str,
) -> float:
    rm = math.sqrt(rx * rx + ry * ry + rz * rz)
    v2 = vx * vx + vy * vy + vz * vz
    a_km = -mu / (v2 - 2.0 * mu / rm)
    if metric == "a":
        return a_km
    rv = rx * vx + ry * vy + rz * vz
    c1 = v2 - mu / rm
    ex = (c1 * rx - rv * vx) / mu
    ey = (c1 * ry - rv * vy) / mu
    ez = (c1 * rz - rv * vz) / mu
    e_val = math.sqrt(ex * ex + ey * ey + ez * ez)
    if metric == "rp":
        return a_km * (1.0 - e_val)
    if metric == "ra":
        return a_km * (1.0 + e_val)
    raise ValueError(f"Unsupported continuous target metric: {metric}")


def _low_thrust_deriv_scalar(
    rx: float,
    ry: float,
    rz: float,
    vx: float,
    vy: float,
    vz: float,
    mass_kg: float,
    yaw_cos: float,
    yaw_sin: float,
    thrust_n: float,
    mdot: float,
    mu: float,
    j2_mu_re2: float,
    attitude_mode: str = ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    fixed_dir: tuple[float, float, float] | None = None,
    pitch_cos: float = 1.0,
    pitch_sin: float = 0.0,
) -> tuple[float, float, float, float, float, float, float]:
    mk = 1.0 if mass_kg < 1.0 else mass_kg
    r2 = rx * rx + ry * ry + rz * rz
    if r2 <= 0.0:
        raise ValueError("Position norm must be positive.")
    rm = math.sqrt(r2)
    inv_r2 = 1.0 / r2
    inv_r3 = -mu * inv_r2 / rm
    zr2 = rz * rz * inv_r2
    jf = j2_mu_re2 * inv_r2 * inv_r2 / rm
    jxy = inv_r3 + jf * (-1.5 + 7.5 * zr2)
    accel_x = jxy * rx
    accel_y = jxy * ry
    accel_z = (inv_r3 + jf * (-4.5 + 7.5 * zr2)) * rz
    if thrust_n > 0.0:
        ta = thrust_n / (mk * 1000.0)
        if fixed_dir is not None:
            accel_x += ta * fixed_dir[0]
            accel_y += ta * fixed_dir[1]
            accel_z += ta * fixed_dir[2]
        elif attitude_mode == ATTITUDE_MODE_VNC_FIXED:
            ux, uy, uz = vnc_dir_tuple(rx, ry, rz, vx, vy, vz, yaw_cos, yaw_sin, pitch_cos, pitch_sin)
            accel_x += ta * ux
            accel_y += ta * uy
            accel_z += ta * uz
        else:
            if pitch_sin != 0.0:
                ux, uy, uz = local_horizontal_dir_tuple(rx, ry, rz, yaw_cos, yaw_sin, pitch_cos, pitch_sin)
                accel_x += ta * ux
                accel_y += ta * uy
                accel_z += ta * uz
            else:
                xy_norm = math.hypot(rx, ry)
                if xy_norm <= 1.0e-12:
                    east_x, east_y = 0.0, 1.0
                else:
                    inv_xy = 1.0 / xy_norm
                    east_x, east_y = -ry * inv_xy, rx * inv_xy
                north_x = -rz * rx * inv_r2
                north_y = -rz * ry * inv_r2
                north_z = 1.0 - zr2
                north_norm = math.sqrt(north_x * north_x + north_y * north_y + north_z * north_z)
                if north_norm <= 1.0e-12:
                    north_x, north_y, north_z = -east_y, east_x, 0.0
                    north_norm = math.sqrt(north_x * north_x + north_y * north_y)
                inv_nn = 1.0 / north_norm
                accel_x += ta * (yaw_cos * east_x - yaw_sin * north_x * inv_nn)
                accel_y += ta * (yaw_cos * east_y - yaw_sin * north_y * inv_nn)
                accel_z += ta * (-yaw_sin * north_z * inv_nn)
    return vx, vy, vz, accel_x, accel_y, accel_z, mdot


def _rk4_low_thrust_scalar_step(
    state: tuple[float, ...],
    step_s: float,
    yaw_cos: float,
    yaw_sin: float,
    thrust_n: float,
    mdot: float,
    mu: float,
    j2_mu_re2: float,
    attitude_mode: str = ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    fixed_dir: tuple[float, float, float] | None = None,
    pitch_cos: float = 1.0,
    pitch_sin: float = 0.0,
) -> tuple[float, float, float, float, float, float, float]:
    rx, ry, rz, vx, vy, vz, mk = state
    k1 = _low_thrust_deriv_scalar(
        rx, ry, rz, vx, vy, vz, mk, yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
        attitude_mode, fixed_dir, pitch_cos, pitch_sin,
    )
    h2 = 0.5 * step_s
    k2 = _low_thrust_deriv_scalar(
        rx + h2 * k1[0], ry + h2 * k1[1], rz + h2 * k1[2],
        vx + h2 * k1[3], vy + h2 * k1[4], vz + h2 * k1[5],
        max(1.0, mk + h2 * k1[6]),
        yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
        attitude_mode, fixed_dir, pitch_cos, pitch_sin,
    )
    k3 = _low_thrust_deriv_scalar(
        rx + h2 * k2[0], ry + h2 * k2[1], rz + h2 * k2[2],
        vx + h2 * k2[3], vy + h2 * k2[4], vz + h2 * k2[5],
        max(1.0, mk + h2 * k2[6]),
        yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
        attitude_mode, fixed_dir, pitch_cos, pitch_sin,
    )
    k4 = _low_thrust_deriv_scalar(
        rx + step_s * k3[0], ry + step_s * k3[1], rz + step_s * k3[2],
        vx + step_s * k3[3], vy + step_s * k3[4], vz + step_s * k3[5],
        max(1.0, mk + step_s * k3[6]),
        yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
        attitude_mode, fixed_dir, pitch_cos, pitch_sin,
    )
    h6 = step_s / 6.0
    next_mass = mk + h6 * (k1[6] + 2.0 * (k2[6] + k3[6]) + k4[6])
    return (
        rx + h6 * (k1[0] + 2.0 * (k2[0] + k3[0]) + k4[0]),
        ry + h6 * (k1[1] + 2.0 * (k2[1] + k3[1]) + k4[1]),
        rz + h6 * (k1[2] + 2.0 * (k2[2] + k3[2]) + k4[2]),
        vx + h6 * (k1[3] + 2.0 * (k2[3] + k3[3]) + k4[3]),
        vy + h6 * (k1[4] + 2.0 * (k2[4] + k3[4]) + k4[4]),
        vz + h6 * (k1[5] + 2.0 * (k2[5] + k3[5]) + k4[5]),
        1.0 if next_mass < 1.0 else next_mass,
    )


def _refine_low_thrust_metric_crossing_scalar(
    prev_state: tuple[float, ...],
    time_before_s: float,
    step_s: float,
    prev_err: float,
    curr_err: float,
    yaw_cos: float,
    yaw_sin: float,
    thrust_n: float,
    mdot: float,
    mu: float,
    j2_mu_re2: float,
    target_metric: str,
    target_value_km: float,
    target_sign: float,
    attitude_mode: str = ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    fixed_dir: tuple[float, float, float] | None = None,
) -> tuple[tuple[float, ...], float]:
    lo = 0.0
    hi = float(step_s)
    flo = float(prev_err)
    fhi = float(curr_err)
    best_state = prev_state
    best_time_s = float(time_before_s)
    if fhi >= 0.0:
        best_state = _rk4_low_thrust_scalar_step(
            prev_state, hi, yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
            attitude_mode=attitude_mode, fixed_dir=fixed_dir,
        )
        best_time_s = float(time_before_s) + hi
    last_side = 0
    for _ in range(10):
        span = hi - lo
        if span <= 1.0e-6:
            break
        if abs(fhi - flo) > 1.0e-15:
            mid = lo - flo * span / (fhi - flo)
        else:
            mid = 0.5 * (lo + hi)
        margin = 1.0e-12 * span
        if not (lo + margin < mid < hi - margin):
            mid = 0.5 * (lo + hi)
        sm = _rk4_low_thrust_scalar_step(
            prev_state, mid, yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
            attitude_mode=attitude_mode, fixed_dir=fixed_dir,
        )
        fm = target_sign * (_low_thrust_metric_scalar(sm[0], sm[1], sm[2], sm[3], sm[4], sm[5], mu, target_metric) - target_value_km)
        if fm >= 0.0:
            best_state = sm
            best_time_s = float(time_before_s) + mid
        if abs(fm) <= 1.0e-9:
            return sm, float(time_before_s) + mid
        if fm >= 0.0:
            hi = mid
            fhi = fm
            if last_side == 1:
                flo *= 0.5
            last_side = 1
        else:
            lo = mid
            flo = fm
            if last_side == -1:
                fhi *= 0.5
            last_side = -1
    return best_state, best_time_s


def _integrate_low_thrust_pass(
    config: dict[str, Any],
    r_start: np.ndarray,
    v_start: np.ndarray,
    mass_kg: float,
    burn_start_s: float,
    target_metric: str,
    target_value_km: float,
    yaw_angle_deg: float,
    *,
    integration_step_s: float,
    attitude_mode: str,
    fixed_dir: tuple[float, float, float] | None,
    record_trajectory: bool = False,
) -> tuple[dict[str, Any] | None, list[tuple[float, float, float, float]]]:
    engine = config["engine"]
    burn_limit = config["burn_limit"]
    max_burn_s = max(0.0, float(burn_limit["max_total_burn_time_min"]) * 60.0)
    if max_burn_s <= 0.0 or mass_kg <= 1.0:
        return None, []
    _require_j2_enabled(config)
    earth = config["earth"]
    mu = float(earth["mu_km3_s2"])
    j2_mu_re2 = float(earth["J2"]) * mu * float(earth["Re_km"]) ** 2
    yaw_rad = math.radians(float(yaw_angle_deg))
    yaw_cos = math.cos(yaw_rad)
    yaw_sin = math.sin(yaw_rad)
    target_val = float(target_value_km)

    use_settling = bool(engine.get("use_settling", True))
    include_settling = bool(burn_limit.get("include_settling_in_burn_time", True))
    settle_limit_s = float(engine.get("tau_set_s", 0.0)) if use_settling else 0.0
    if not include_settling:
        settle_limit_s = 0.0
    settle_limit_s = max(0.0, min(settle_limit_s, max_burn_s))
    main_isp_s = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))
    phases = (
        ("settle", settle_limit_s, max(0.0, float(engine["F_set_N"])), max(1.0, float(engine["Isp_set_s"]))),
        (
            "orbit_control",
            max_burn_s - settle_limit_s,
            max(0.0, float(engine["F_main_N"])),
            main_isp_s,
        ),
    )
    state: tuple[float, ...] = (
        float(r_start[0]),
        float(r_start[1]),
        float(r_start[2]),
        float(v_start[0]),
        float(v_start[1]),
        float(v_start[2]),
        float(mass_kg),
    )
    current_s = float(burn_start_s)
    elapsed_burn_s = 0.0
    traj: list[tuple[float, float, float, float]] = [(current_s, state[0], state[1], state[2])] if record_trajectory else []
    start_value = _low_thrust_metric_scalar(state[0], state[1], state[2], state[3], state[4], state[5], mu, target_metric)
    target_sign = 1.0 if target_val >= start_value else -1.0
    previous_state = state
    previous_s = current_s
    previous_error = target_sign * (start_value - target_val)
    reached = abs(previous_error) <= 1.0e-6
    active_phase = "settle" if settle_limit_s > 0.0 else "orbit_control"
    ideal_delta_v_mps = 0.0
    if reached:
        res = _low_thrust_result_from_state(
            config,
            np.asarray(state, dtype=float),
            burn_start_s,
            current_s,
            yaw_angle_deg,
            settle_duration_s=0.0,
            phase=active_phase,
        )
        res["attitude_mode"] = attitude_mode
        res["inertial_thrust_unit_j2000"] = list(fixed_dir) if fixed_dir is not None else None
        return res, traj
    step_lim = float(integration_step_s)
    for phase_name, phase_duration_s, thrust_n, isp_s in phases:
        phase_elapsed_s = 0.0
        mdot = -float(thrust_n) / (max(1.0, float(isp_s)) * G0_M_S2) if thrust_n > 0.0 else 0.0
        while phase_elapsed_s < phase_duration_s - 1.0e-9 and elapsed_burn_s < max_burn_s - 1.0e-9:
            step_s = min(step_lim, phase_duration_s - phase_elapsed_s, max_burn_s - elapsed_burn_s)
            previous_state = state
            previous_s = current_s
            state = _rk4_low_thrust_scalar_step(
                state, step_s, yaw_cos, yaw_sin, thrust_n, mdot, mu, j2_mu_re2,
                attitude_mode=attitude_mode, fixed_dir=fixed_dir,
            )
            current_s += step_s
            phase_elapsed_s += step_s
            elapsed_burn_s += step_s
            try:
                current_value = _low_thrust_metric_scalar(state[0], state[1], state[2], state[3], state[4], state[5], mu, target_metric)
            except Exception as exc:
                _log.debug("Continuous thrust target metric evaluation failed at s=%.1f: %s", current_s, exc)
                return None, traj
            current_error = target_sign * (current_value - target_val)
            if current_error >= 0.0 and previous_error <= 0.0:
                state, current_s = _refine_low_thrust_metric_crossing_scalar(
                    previous_state,
                    previous_s,
                    step_s,
                    previous_error,
                    current_error,
                    yaw_cos,
                    yaw_sin,
                    thrust_n,
                    mdot,
                    mu,
                    j2_mu_re2,
                    target_metric,
                    target_val,
                    target_sign,
                    attitude_mode=attitude_mode,
                    fixed_dir=fixed_dir,
                )
                elapsed_burn_s = current_s - float(burn_start_s)
                if record_trajectory:
                    traj.append((current_s, state[0], state[1], state[2]))
                if thrust_n > 0.0 and current_s > previous_s:
                    ideal_delta_v_mps += float(thrust_n) / float(previous_state[6]) * (current_s - previous_s)
                reached = True
                break
            if record_trajectory:
                traj.append((current_s, state[0], state[1], state[2]))
            if thrust_n > 0.0 and step_s > 0.0:
                ideal_delta_v_mps += float(thrust_n) / float(previous_state[6]) * step_s
            previous_error = current_error
        if reached:
            active_phase = phase_name
            break
    if not reached:
        return None, traj
    settle_duration_s = min(settle_limit_s, elapsed_burn_s)
    res = _low_thrust_result_from_state(
        config,
        np.asarray(state, dtype=float),
        burn_start_s,
        current_s,
        yaw_angle_deg,
        settle_duration_s=settle_duration_s,
        phase=active_phase,
        delta_v_mps=ideal_delta_v_mps,
    )
    res["attitude_mode"] = attitude_mode
    res["inertial_thrust_unit_j2000"] = list(fixed_dir) if fixed_dir is not None else None
    return res, traj


def _interpolate_r_from_traj(traj: list[tuple[float, float, float, float]], t_target: float) -> np.ndarray:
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


def _integrate_low_thrust_to_target_metric(
    config: dict[str, Any],
    r_start: np.ndarray,
    v_start: np.ndarray,
    mass_kg: float,
    burn_start_s: float,
    target_metric: str,
    target_value_km: float,
    yaw_angle_deg: float,
    *,
    integration_step_s: float,
    burn_index: int | None = None,
    attitude_mode: str | None = None,
    inertial_thrust_unit_j2000: tuple[float, float, float] | list[float] | None = None,
) -> dict[str, Any] | None:
    att_mode = (
        normalize_attitude_mode(attitude_mode)
        if attitude_mode not in (None, "")
        else resolve_burn_attitude_mode(config, burn_index)
    )
    if att_mode != ATTITUDE_MODE_INERTIAL_FIXED:
        res, _ = _integrate_low_thrust_pass(
            config,
            r_start,
            v_start,
            mass_kg,
            burn_start_s,
            target_metric,
            target_value_km,
            yaw_angle_deg,
            integration_step_s=integration_step_s,
            attitude_mode=att_mode,
            fixed_dir=None,
            record_trajectory=False,
        )
        return res

    # inertial_fixed mode
    if inertial_thrust_unit_j2000 is not None and len(inertial_thrust_unit_j2000) == 3:
        ux, uy, uz = (
            float(inertial_thrust_unit_j2000[0]),
            float(inertial_thrust_unit_j2000[1]),
            float(inertial_thrust_unit_j2000[2]),
        )
        un = math.sqrt(ux * ux + uy * uy + uz * uz)
        if un > 1.0e-12:
            fixed_dir = (ux / un, uy / un, uz / un)
            res, _ = _integrate_low_thrust_pass(
                config,
                r_start,
                v_start,
                mass_kg,
                burn_start_s,
                target_metric,
                target_value_km,
                yaw_angle_deg,
                integration_step_s=integration_step_s,
                attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED,
                fixed_dir=fixed_dir,
                record_trajectory=False,
            )
            return res

    anchor = resolve_inertial_anchor(config)
    if anchor == INERTIAL_ANCHOR_IGNITION:
        u0 = local_horizontal_yaw_direction(r_start, yaw_angle_deg)
        u0n = float(np.linalg.norm(u0))
        fixed_dir = (float(u0[0]) / u0n, float(u0[1]) / u0n, float(u0[2]) / u0n) if u0n > 1.0e-12 else (1.0, 0.0, 0.0)
        res, _ = _integrate_low_thrust_pass(
            config,
            r_start,
            v_start,
            mass_kg,
            burn_start_s,
            target_metric,
            target_value_km,
            yaw_angle_deg,
            integration_step_s=integration_step_s,
            attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED,
            fixed_dir=fixed_dir,
            record_trajectory=False,
        )
        return res

    # Default midpoint anchor: pass 1 estimates midpoint position, pass 2 locks inertial unit vector
    est_res, traj1 = _integrate_low_thrust_pass(
        config,
        r_start,
        v_start,
        mass_kg,
        burn_start_s,
        target_metric,
        target_value_km,
        yaw_angle_deg,
        integration_step_s=max(float(integration_step_s), 60.0),
        attitude_mode=ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
        fixed_dir=None,
        record_trajectory=True,
    )
    if est_res is None:
        return None
    mid_s = 0.5 * (float(burn_start_s) + float(est_res["settle_duration_s"]) + float(est_res["cutoff_s"]))
    r_mid = _interpolate_r_from_traj(traj1, mid_s)
    u1 = local_horizontal_yaw_direction(r_mid, yaw_angle_deg)
    u1n = float(np.linalg.norm(u1))
    fixed_dir = (float(u1[0]) / u1n, float(u1[1]) / u1n, float(u1[2]) / u1n) if u1n > 1.0e-12 else (1.0, 0.0, 0.0)
    res2, traj2 = _integrate_low_thrust_pass(
        config,
        r_start,
        v_start,
        mass_kg,
        burn_start_s,
        target_metric,
        target_value_km,
        yaw_angle_deg,
        integration_step_s=integration_step_s,
        attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED,
        fixed_dir=fixed_dir,
        record_trajectory=True,
    )
    if res2 is None:
        return None
    # One self-consistent refinement if midpoint direction shifted > 0.01 deg
    mid_s2 = 0.5 * (float(burn_start_s) + float(res2["settle_duration_s"]) + float(res2["cutoff_s"]))
    r_mid2 = _interpolate_r_from_traj(traj2, mid_s2)
    u2 = local_horizontal_yaw_direction(r_mid2, yaw_angle_deg)
    u2n = float(np.linalg.norm(u2))
    if u2n > 1.0e-12:
        fixed_dir2 = (float(u2[0]) / u2n, float(u2[1]) / u2n, float(u2[2]) / u2n)
        dot_val = max(-1.0, min(1.0, fixed_dir[0] * fixed_dir2[0] + fixed_dir[1] * fixed_dir2[1] + fixed_dir[2] * fixed_dir2[2]))
        if math.degrees(math.acos(dot_val)) > 0.01:
            res3, _ = _integrate_low_thrust_pass(
                config,
                r_start,
                v_start,
                mass_kg,
                burn_start_s,
                target_metric,
                target_value_km,
                yaw_angle_deg,
                integration_step_s=integration_step_s,
                attitude_mode=ATTITUDE_MODE_INERTIAL_FIXED,
                fixed_dir=fixed_dir2,
                record_trajectory=False,
            )
            if res3 is not None:
                return res3
    return res2


def _continuous_control_target(
    _config: dict[str, Any],
    burn: DesignManeuverBurn,
    target_post_a_km: float,
) -> tuple[str, float]:
    if str(burn.apsis).upper() == "A":
        return "rp", float(burn.post_a_km) * (1.0 - float(burn.post_e))
    if str(burn.apsis).upper() == "P":
        return "ra", float(burn.post_a_km) * (1.0 + float(burn.post_e))
    return "a", float(target_post_a_km)


def _low_thrust_result_from_state(
    config: dict[str, Any],
    state: np.ndarray,
    burn_start_s: float,
    cutoff_s: float,
    yaw_angle_deg: float,
    *,
    settle_duration_s: float,
    phase: str,
    delta_v_mps: float = 0.0,
) -> dict[str, Any]:
    del config, yaw_angle_deg, phase
    total_burn_s = max(0.0, float(cutoff_s) - float(burn_start_s))
    return {
        "cutoff_s": float(cutoff_s),
        "total_burn_time_s": total_burn_s,
        "settle_duration_s": max(0.0, min(float(settle_duration_s), total_burn_s)),
        "orbit_control_duration_s": max(0.0, total_burn_s - max(0.0, min(float(settle_duration_s), total_burn_s))),
        "post_mass_kg": float(state[6]),
        "r_cutoff": np.asarray(state[:3], dtype=float).copy(),
        "v_cutoff": np.asarray(state[3:6], dtype=float).copy(),
        "delta_v_mps": float(delta_v_mps),
    }


def _append_continuous_orbit_history_row(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    elapsed_time_s: float,
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    mass_kg: float,
    *,
    phase: str,
    is_event_point: bool,
    yaw_angle_deg: float | None = None,
) -> None:
    if rows and abs(float(rows[-1]["elapsed_time_s"]) - float(elapsed_time_s)) <= 1.0e-6:
        rows.pop()
    try:
        a_km, e_val, inc_rad, raan_rad, argp_rad, _mean_rad, true_rad = _rv_to_coe(
            np.asarray(r_km, dtype=float),
            np.asarray(v_km_s, dtype=float),
            mu=float(config["earth"]["mu_km3_s2"]),
        )
    except Exception as exc:
        _log.debug("Orbital element conversion failed at elapsed_time_s=%.1f, using NaN: %s", elapsed_time_s, exc)
        a_km = e_val = inc_rad = raan_rad = argp_rad = true_rad = float("nan")
    lon_deg_e = _longitude_deg(config, np.asarray(r_km, dtype=float), elapsed_time_s)
    lat_deg, alt_km = _spherical_latitude_altitude(config, np.asarray(r_km, dtype=float), elapsed_time_s)
    thrust_lon = thrust_lat = float("nan")
    if yaw_angle_deg is not None:
        thrust_direction = _local_horizontal_direction(np.asarray(r_km, dtype=float), yaw_angle_deg)
        thrust_lon, thrust_lat = _direction_longitude_latitude_deg(config, thrust_direction, elapsed_time_s)
    rows.append(
        {
            "elapsed_time_s": float(elapsed_time_s),
            "elapsed_time_min": float(elapsed_time_s) / 60.0,
            "phase": phase,
            "is_event_point": 1 if is_event_point else 0,
            "semi_major_axis_m": float(a_km) * 1000.0,
            "eccentricity": float(e_val),
            "inclination_deg": math.degrees(float(inc_rad)) if math.isfinite(float(inc_rad)) else float("nan"),
            "raan_deg": math.degrees(float(raan_rad)) % 360.0 if math.isfinite(float(raan_rad)) else float("nan"),
            "argument_of_perigee_deg": math.degrees(float(argp_rad)) % 360.0
            if math.isfinite(float(argp_rad))
            else float("nan"),
            "true_anomaly_deg": math.degrees(float(true_rad)) % 360.0 if math.isfinite(float(true_rad)) else float("nan"),
            "position_x_m": float(r_km[0]) * 1000.0,
            "position_y_m": float(r_km[1]) * 1000.0,
            "position_z_m": float(r_km[2]) * 1000.0,
            "velocity_x_m_s": float(v_km_s[0]) * 1000.0,
            "velocity_y_m_s": float(v_km_s[1]) * 1000.0,
            "velocity_z_m_s": float(v_km_s[2]) * 1000.0,
            "thrust_alpha_deg": float(yaw_angle_deg) if yaw_angle_deg is not None else float("nan"),
            "thrust_beta_deg": 0.0 if yaw_angle_deg is not None else float("nan"),
            "thrust_longitude_deg": thrust_lon,
            "thrust_latitude_deg": thrust_lat,
            "subsatellite_longitude_deg": _wrap180(lon_deg_e),
            "subsatellite_latitude_deg": lat_deg,
            "subsatellite_altitude_m": alt_km * 1000.0,
            "orbit_height_m": (float(np.linalg.norm(r_km)) - float(config["earth"]["Re_km"])) * 1000.0,
            "mass_kg": float(mass_kg),
        }
    )


def _spherical_latitude_altitude(config: dict[str, Any], r_eci_km: np.ndarray, elapsed_time_s: float) -> tuple[float, float]:
    _t0_dt, theta0_rad = _cached_t0_and_gmst(str(config["initial"]["t0_epoch"]))
    theta = theta0_rad + float(config["earth"]["omega_e_rad_s"]) * elapsed_time_s
    x, y, z = (float(value) for value in r_eci_km)
    x_ecef = math.cos(theta) * x + math.sin(theta) * y
    y_ecef = -math.sin(theta) * x + math.cos(theta) * y
    radius = math.sqrt(x_ecef * x_ecef + y_ecef * y_ecef + z * z)
    lat = math.degrees(math.atan2(z, math.hypot(x_ecef, y_ecef)))
    return lat, radius - float(config["earth"]["Re_km"])


def _direction_longitude_latitude_deg(
    config: dict[str, Any],
    direction_eci: np.ndarray,
    elapsed_time_s: float,
) -> tuple[float, float]:
    _t0_dt, theta0_rad = _cached_t0_and_gmst(str(config["initial"]["t0_epoch"]))
    theta = theta0_rad + float(config["earth"]["omega_e_rad_s"]) * elapsed_time_s
    x, y, z = (float(value) for value in direction_eci)
    x_ecef = math.cos(theta) * x + math.sin(theta) * y
    y_ecef = -math.sin(theta) * x + math.cos(theta) * y
    norm = math.sqrt(x_ecef * x_ecef + y_ecef * y_ecef + z * z)
    if norm <= 0.0:
        return float("nan"), float("nan")
    return _wrap180(math.degrees(math.atan2(y_ecef, x_ecef))), math.degrees(math.asin(max(-1.0, min(1.0, z / norm))))
