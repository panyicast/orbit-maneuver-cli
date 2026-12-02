from __future__ import annotations

import math
from datetime import datetime
from functools import lru_cache
from typing import Any

import numpy as np

try:
    from scipy.integrate import ode as scipy_ode, solve_ivp
except Exception:  # pragma: no cover - optional runtime fallback
    scipy_ode = None
    solve_ivp = None

from smart.logging import get_logger
from smart.services.earth_orientation import greenwich_angle_at_utc, parse_utc
from smart.services.thrust_direction import local_horizontal_yaw_direction
from .constants import G0_M_S2, MU_EARTH_KM3_S2
from .config import (
    _burn_longitude_window,
    _linear_range_excess,
    _terminal_raan_constraint,
    _terminal_raan_delta_constraint,
    normalize_design_maneuver_strategy_payload,
)
from .models import DesignManeuverBurn

_log = get_logger(__name__)

def initial_design_maneuver_subsatellite_longitude_deg_e(payload: dict[str, Any] | None) -> float:
    config = normalize_design_maneuver_strategy_payload(payload)
    r, _v = _initial_state_km(config)
    return _longitude_deg(config, r, 0.0)


def _v51_state_fingerprint(r: np.ndarray, v: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    return (
        tuple(round(float(value), 6) for value in np.asarray(r, dtype=float)),
        tuple(round(float(value), 9) for value in np.asarray(v, dtype=float)),
    )


@lru_cache(maxsize=128)
def _cached_t0_and_gmst(t0_epoch_str: str) -> tuple[datetime, float]:
    t0 = parse_utc(t0_epoch_str)
    return t0, greenwich_angle_at_utc(t0)


def _initial_state_km(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    initial = config["initial"]
    _t0_dt, theta0 = _cached_t0_and_gmst(str(initial["t0_epoch"]))
    lon_node = float(initial["lon_node_deg"])
    raan = math.radians((lon_node + math.degrees(theta0)) % 360.0)
    return _coe_to_rv(
        float(initial["a_km"]),
        float(initial["e"]),
        math.radians(float(initial["i_deg"])),
        raan,
        math.radians(float(initial["argp_deg"])),
        math.radians(float(initial["mean_anomaly_deg"])),
        mu=float(config["earth"]["mu_km3_s2"]),
    )


def _initial_raan_deg(config: dict[str, Any]) -> float:
    r0, v0 = _initial_state_km(config)
    _a0, _e0, _i0, raan0, *_ = _rv_to_coe(r0, v0, mu=float(config["earth"]["mu_km3_s2"]))
    return math.degrees(raan0) % 360.0


def _coe_to_rv(
    a: float,
    e: float,
    inc: float,
    raan: float,
    argp: float,
    mean_anomaly: float,
    *,
    mu: float = MU_EARTH_KM3_S2,
) -> tuple[np.ndarray, np.ndarray]:
    mean_anomaly = mean_anomaly % (2.0 * math.pi)
    eccentric_anomaly = mean_anomaly
    for _ in range(80):
        denominator = 1.0 - e * math.cos(eccentric_anomaly)
        delta = (eccentric_anomaly - e * math.sin(eccentric_anomaly) - mean_anomaly) / denominator
        eccentric_anomaly -= delta
        if abs(delta) < 1.0e-13:
            break
    true_anomaly = 2.0 * math.atan2(
        math.sqrt(1.0 + e) * math.sin(eccentric_anomaly / 2.0),
        math.sqrt(1.0 - e) * math.cos(eccentric_anomaly / 2.0),
    )
    p = a * (1.0 - e * e)
    radius = p / (1.0 + e * math.cos(true_anomaly))
    r_pf = np.asarray([radius * math.cos(true_anomaly), radius * math.sin(true_anomaly), 0.0], dtype=float)
    v_pf = np.asarray(
        [
            -math.sqrt(mu / p) * math.sin(true_anomaly),
            math.sqrt(mu / p) * (e + math.cos(true_anomaly)),
            0.0,
        ],
        dtype=float,
    )
    cos_o, sin_o = math.cos(raan), math.sin(raan)
    cos_i, sin_i = math.cos(inc), math.sin(inc)
    cos_w, sin_w = math.cos(argp), math.sin(argp)
    rotation = np.asarray(
        [
            [cos_o * cos_w - sin_o * sin_w * cos_i, -cos_o * sin_w - sin_o * cos_w * cos_i, sin_o * sin_i],
            [sin_o * cos_w + cos_o * sin_w * cos_i, -sin_o * sin_w + cos_o * cos_w * cos_i, -cos_o * sin_i],
            [sin_w * sin_i, cos_w * sin_i, cos_i],
        ],
        dtype=float,
    )
    return rotation @ r_pf, rotation @ v_pf


def _rv_to_coe(
    r: np.ndarray,
    v: np.ndarray,
    *,
    mu: float = MU_EARTH_KM3_S2,
) -> tuple[float, float, float, float, float, float, float]:
    rx, ry, rz = float(r[0]), float(r[1]), float(r[2])
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    radius = math.sqrt(rx * rx + ry * ry + rz * rz)
    speed_sq = vx * vx + vy * vy + vz * vz
    speed = math.sqrt(speed_sq)
    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    h_norm = math.sqrt(hx * hx + hy * hy + hz * hz)
    nx, ny = -hy, hx
    n_norm = math.hypot(nx, ny)
    evx = (vy * hz - vz * hy) / mu - rx / radius
    evy = (vz * hx - vx * hz) / mu - ry / radius
    evz = (vx * hy - vy * hx) / mu - rz / radius
    e = math.sqrt(evx * evx + evy * evy + evz * evz)
    energy = speed * speed / 2.0 - mu / radius
    a = -mu / (2.0 * energy)
    inc = math.acos(max(-1.0, min(1.0, hz / h_norm)))
    raan = math.atan2(ny, nx) if n_norm > 1.0e-12 else 0.0
    if e > 1.0e-10 and n_norm > 1.0e-12:
        n_cross_e_x = ny * evz
        n_cross_e_y = -nx * evz
        n_cross_e_z = nx * evy - ny * evx
        e_cross_r_x = evy * rz - evz * ry
        e_cross_r_y = evz * rx - evx * rz
        e_cross_r_z = evx * ry - evy * rx
        argp = math.atan2(
            (n_cross_e_x * hx + n_cross_e_y * hy + n_cross_e_z * hz) / (h_norm * n_norm * e),
            (nx * evx + ny * evy) / (n_norm * e),
        )
        true_anomaly = math.atan2(
            (e_cross_r_x * hx + e_cross_r_y * hy + e_cross_r_z * hz) / (h_norm * e * radius),
            (evx * rx + evy * ry + evz * rz) / (e * radius),
        )
    else:
        argp = 0.0
        if n_norm > 1.0e-12:
            n_hat_x, n_hat_y = nx / n_norm, ny / n_norm
            hx_hat, hy_hat, hz_hat = hx / h_norm, hy / h_norm, hz / h_norm
            qx = -hz_hat * n_hat_y
            qy = hz_hat * n_hat_x
            qz = hx_hat * n_hat_y - hy_hat * n_hat_x
            true_anomaly = math.atan2(rx * qx + ry * qy + rz * qz, rx * n_hat_x + ry * n_hat_y)
        else:
            true_anomaly = math.atan2(ry, rx)
    if e < 1.0:
        eccentric_anomaly = 2.0 * math.atan2(
            math.sqrt(max(0.0, 1.0 - e)) * math.sin(true_anomaly / 2.0),
            math.sqrt(1.0 + e) * math.cos(true_anomaly / 2.0),
        )
        mean_anomaly = eccentric_anomaly - e * math.sin(eccentric_anomaly)
    else:
        mean_anomaly = 0.0
    return (
        float(a),
        float(e),
        float(inc),
        raan % (2.0 * math.pi),
        argp % (2.0 * math.pi),
        mean_anomaly % (2.0 * math.pi),
        true_anomaly % (2.0 * math.pi),
    )


def _coast_numerical_step_s(config: dict[str, Any], r: np.ndarray | None = None, v: np.ndarray | None = None) -> float:
    earth = config["earth"]
    step_s = max(1.0, float(earth.get("numerical_propagation_step_s", 120.0)))
    if r is None or v is None:
        return step_s
    try:
        a_km, *_ = _rv_to_coe(np.asarray(r, dtype=float), np.asarray(v, dtype=float), mu=float(earth["mu_km3_s2"]))
        if math.isfinite(float(a_km)) and float(a_km) > 0.0:
            period_s = 2.0 * math.pi * math.sqrt(float(a_km) ** 3 / float(earth["mu_km3_s2"]))
            step_s = min(step_s, max(1.0, period_s / 300.0))
    except Exception as exc:
        _log.debug("Coast step orbital element conversion failed, using default step_s: %s", exc)
    return step_s


def _gravity_state_derivative(state: np.ndarray, mu: float, use_j2: bool, j2_mu_re2: float) -> np.ndarray:
    rx, ry, rz = float(state[0]), float(state[1]), float(state[2])
    vx, vy, vz = float(state[3]), float(state[4]), float(state[5])
    radius2 = rx * rx + ry * ry + rz * rz
    if radius2 <= 0.0:
        raise ValueError("Position norm must be positive.")
    inverse_radius = 1.0 / math.sqrt(radius2)
    inverse_radius2 = inverse_radius * inverse_radius
    inverse_radius3 = inverse_radius * inverse_radius2
    gravity_factor = -mu * inverse_radius3
    accel_x = gravity_factor * rx
    accel_y = gravity_factor * ry
    accel_z = gravity_factor * rz
    if use_j2:
        zr2 = rz * rz * inverse_radius2
        factor = j2_mu_re2 * inverse_radius3 * inverse_radius2
        accel_x += factor * rx * (-1.5 + 7.5 * zr2)
        accel_y += factor * ry * (-1.5 + 7.5 * zr2)
        accel_z += factor * rz * (-4.5 + 7.5 * zr2)
    return np.asarray([vx, vy, vz, accel_x, accel_y, accel_z], dtype=float)


def _gravity_state_derivative_ode(
    _time_s: float,
    state: np.ndarray,
    mu: float,
    use_j2: bool,
    j2_mu_re2: float,
) -> np.ndarray:
    return _gravity_state_derivative(state, mu, use_j2, j2_mu_re2)


def _require_j2_enabled(config: dict[str, Any]) -> None:
    if not bool(config.get("earth", {}).get("use_J2", True)):
        raise ValueError("J2 perturbation is mandatory for design maneuver dynamics.")


def _gravity_ode_params(config: dict[str, Any]) -> tuple[float, bool, float]:
    earth = config["earth"]
    mu = float(earth["mu_km3_s2"])
    _require_j2_enabled(config)
    j2_mu_re2 = float(earth["J2"]) * mu * float(earth["Re_km"]) ** 2
    return mu, True, j2_mu_re2


def _solve_ivp_gravity(
    config: dict[str, Any],
    state: np.ndarray,
    duration_s: float,
    *,
    max_step_s: float,
    events: Any = None,
    dense_output: bool = False,
    t_eval: np.ndarray | None = None,
) -> Any:
    if solve_ivp is None:
        return None
    mu, use_j2, j2_mu_re2 = _gravity_ode_params(config)
    return solve_ivp(
        lambda time_s, y: _gravity_state_derivative_ode(time_s, y, mu, use_j2, j2_mu_re2),
        (0.0, float(duration_s)),
        np.asarray(state, dtype=float),
        method="DOP853",
        rtol=1.0e-9,
        atol=1.0e-10,
        max_step=max(1.0e-6, abs(float(max_step_s))),
        events=events,
        dense_output=dense_output,
        t_eval=t_eval,
    )


def _rk4_gravity_step(config: dict[str, Any], state: np.ndarray, step_s: float) -> np.ndarray:
    mu, use_j2, j2_mu_re2 = _gravity_ode_params(config)
    h = float(step_s)
    k1 = _gravity_state_derivative(state, mu, use_j2, j2_mu_re2)
    k2 = _gravity_state_derivative(state + 0.5 * h * k1, mu, use_j2, j2_mu_re2)
    k3 = _gravity_state_derivative(state + 0.5 * h * k2, mu, use_j2, j2_mu_re2)
    k4 = _gravity_state_derivative(state + h * k3, mu, use_j2, j2_mu_re2)
    return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _make_j2_rhs_list(mu: float, use_j2: bool, j2_mu_re2: float) -> Any:
    def rhs(_time_s: float, y: Any) -> list[float]:
        rx, ry, rz, vx, vy, vz = y[0], y[1], y[2], y[3], y[4], y[5]
        radius2 = rx * rx + ry * ry + rz * rz
        inv_r = 1.0 / math.sqrt(radius2)
        inv_r2 = inv_r * inv_r
        inv_r3 = inv_r * inv_r2
        gf = -mu * inv_r3
        if use_j2:
            zr2 = rz * rz * inv_r2
            jf = j2_mu_re2 * inv_r3 * inv_r2
            c_xy = gf + jf * (-1.5 + 7.5 * zr2)
            c_z = gf + jf * (-4.5 + 7.5 * zr2)
            return [vx, vy, vz, c_xy * rx, c_xy * ry, c_z * rz]
        return [vx, vy, vz, gf * rx, gf * ry, gf * rz]

    return rhs


def _rk4_gravity_list_step(y: list[float], h: float, rhs: Any) -> list[float]:
    k1 = rhs(0.0, y)
    k2 = rhs(0.0, [y[i] + 0.5 * h * k1[i] for i in range(6)])
    k3 = rhs(0.0, [y[i] + 0.5 * h * k2[i] for i in range(6)])
    k4 = rhs(0.0, [y[i] + h * k3[i] for i in range(6)])
    return [y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(6)]


def _vis_viva_period_s(y: list[float] | np.ndarray, mu: float) -> float | None:
    rx, ry, rz, vx, vy, vz = float(y[0]), float(y[1]), float(y[2]), float(y[3]), float(y[4]), float(y[5])
    r_norm = math.sqrt(rx * rx + ry * ry + rz * rz)
    if r_norm <= 0.0:
        return None
    v2 = vx * vx + vy * vy + vz * vz
    energy = 0.5 * v2 - mu / r_norm
    if energy >= -1.0e-12:
        return None
    a_km = -mu / (2.0 * energy)
    return 2.0 * math.pi * math.sqrt(max(1.0, (a_km ** 3) / mu))


def _integrate_gravity_state(
    config: dict[str, Any],
    state: np.ndarray,
    duration_s: float,
    *,
    max_step_s: float | None = None,
) -> np.ndarray:
    remaining_s = abs(float(duration_s))
    if remaining_s <= 1.0e-12:
        return np.asarray(state, dtype=float).copy()
    direction = 1.0 if float(duration_s) >= 0.0 else -1.0
    current = np.asarray(state, dtype=float).copy()
    mu, use_j2, j2_mu_re2 = _gravity_ode_params(config)
    if max_step_s is not None:
        step_limit_s = max(1.0e-6, float(max_step_s))
    else:
        period_s = _vis_viva_period_s(current, mu)
        step_limit_s = max(60.0, period_s / 16.0) if period_s is not None else _coast_numerical_step_s(config, current[:3], current[3:6])
    if scipy_ode is not None:
        try:
            rhs_fwd = _make_j2_rhs_list(mu, use_j2, j2_mu_re2)
            rhs_ode = rhs_fwd if direction > 0.0 else (lambda _t, y: [-val for val in rhs_fwd(_t, y)])
            solver = scipy_ode(rhs_ode).set_integrator(
                "dop853",
                rtol=1.0e-10,
                atol=1.0e-11,
                max_step=step_limit_s,
                nsteps=200000,
            )
            solver.set_initial_value([float(val) for val in current], 0.0)
            y_end = solver.integrate(remaining_s)
            if solver.successful():
                return np.asarray(y_end, dtype=float)
        except Exception as exc:
            _log.debug("Fortran dop853 _integrate_gravity_state fallback to solve_ivp: %s", exc)
    if solve_ivp is not None:
        result = _solve_ivp_gravity(config, current, direction * remaining_s, max_step_s=step_limit_s)
        if result is not None and bool(getattr(result, "success", False)):
            return np.asarray(result.y[:, -1], dtype=float)
    while remaining_s > 1.0e-12:
        step_s = min(step_limit_s, remaining_s)
        current = _rk4_gravity_step(config, current, direction * step_s)
        remaining_s -= step_s
    return current


def _radial_velocity(state: np.ndarray) -> float:
    r = np.asarray(state[:3], dtype=float)
    v = np.asarray(state[3:6], dtype=float)
    radius = float(np.linalg.norm(r))
    if radius <= 0.0:
        raise ValueError("Position norm must be positive.")
    return float(np.dot(r, v) / radius)


def _refine_apsis_crossing(
    config: dict[str, Any],
    state_before: np.ndarray,
    time_before_s: float,
    step_s: float,
    apsis: str,
) -> tuple[float, np.ndarray]:
    low_s = 0.0
    high_s = float(step_s)
    best_s = high_s
    best_state = _integrate_gravity_state(config, state_before, high_s, max_step_s=high_s)
    target_apogee = apsis.upper() == "A"
    for _ in range(28):
        mid_s = 0.5 * (low_s + high_s)
        mid_state = _integrate_gravity_state(config, state_before, mid_s, max_step_s=max(1.0e-6, mid_s))
        rdot_mid = _radial_velocity(mid_state)
        crossed = rdot_mid <= 0.0 if target_apogee else rdot_mid >= 0.0
        if crossed:
            best_s = mid_s
            best_state = mid_state
            high_s = mid_s
        else:
            low_s = mid_s
    return float(time_before_s) + best_s, best_state


def _refine_apsis_bracket_ode(
    t_a: float,
    y_a: list[float],
    t_b: float,
    y_b: list[float],
    rd_a: float,
    rd_b: float,
    rhs: Any,
    rtol: float = 1.0e-10,
    atol: float = 1.0e-11,
) -> tuple[float, list[float]]:
    ra = math.sqrt(y_a[0] * y_a[0] + y_a[1] * y_a[1] + y_a[2] * y_a[2])
    rb = math.sqrt(y_b[0] * y_b[0] + y_b[1] * y_b[1] + y_b[2] * y_b[2])
    if abs(rd_a) <= 1.0e-12 * max(1.0, ra):
        return float(t_a), list(y_a)
    if abs(rd_b) <= 1.0e-12 * max(1.0, rb) or abs(t_b - t_a) <= 1.0e-9:
        return float(t_b), list(y_b)

    lo_t, hi_t = float(t_a), float(t_b)
    denom0 = rd_a - rd_b
    frac0 = (rd_a / denom0) if abs(denom0) > 1.0e-15 else 0.5
    frac0 = min(0.999999, max(1.0e-6, frac0))
    t_guess = lo_t + (hi_t - lo_t) * frac0

    sub = scipy_ode(rhs).set_integrator(
        "dop853",
        rtol=min(rtol, 1.0e-11),
        atol=min(atol, 1.0e-12),
        nsteps=2000,
    )
    y_cur = list(y_a)
    t_cur = lo_t

    for _ in range(10):
        if t_guess <= lo_t or t_guess >= hi_t:
            t_guess = 0.5 * (lo_t + hi_t)
        if t_guess - float(t_a) <= 1.0e-11:
            break
        sub.set_initial_value(y_a, float(t_a))
        y_cand = sub.integrate(t_guess)
        if not sub.successful():
            break
        y_cur = [float(val) for val in y_cand]
        t_cur = t_guess
        rn = math.sqrt(y_cur[0] * y_cur[0] + y_cur[1] * y_cur[1] + y_cur[2] * y_cur[2])
        f = y_cur[0] * y_cur[3] + y_cur[1] * y_cur[4] + y_cur[2] * y_cur[5]
        if abs(f) <= 1.0e-12 * max(1.0, rn) or (hi_t - lo_t) <= 1.0e-8:
            return t_cur, y_cur
        if (rd_a > 0.0 and f <= 0.0) or (rd_a < 0.0 and f >= 0.0):
            hi_t = t_cur
        else:
            lo_t = t_cur
        dy = rhs(t_cur, y_cur)
        fp = (
            y_cur[3] * y_cur[3]
            + y_cur[4] * y_cur[4]
            + y_cur[5] * y_cur[5]
            + y_cur[0] * dy[3]
            + y_cur[1] * dy[4]
            + y_cur[2] * dy[5]
        )
        if abs(fp) < 1.0e-15:
            t_guess = 0.5 * (lo_t + hi_t)
        else:
            t_newton = t_cur - f / fp
            t_guess = t_newton if (lo_t < t_newton < hi_t) else 0.5 * (lo_t + hi_t)

    return t_cur, y_cur


def _next_apsis_numerical_j2_with_harvest(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    apsis: str,
    index: int,
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    mu, use_j2, j2_mu_re2 = _gravity_ode_params(config)
    y0_arr = np.asarray([*np.asarray(r, dtype=float), *np.asarray(v, dtype=float)], dtype=float)
    y0 = [float(val) for val in y0_arr]
    target_count = max(1, int(index))
    apsis_upper = apsis.upper()
    target_apogee = apsis_upper == "A"
    period_s = _vis_viva_period_s(y0, mu)
    if period_s is None:
        period_s = _coast_numerical_step_s(config, y0_arr[:3], y0_arr[3:6]) * 1000.0
    max_step = max(60.0, period_s / 16.0)
    max_duration_s = max(600.0, period_s * (target_count + 1.5))

    rhs = _make_j2_rhs_list(mu, use_j2, j2_mu_re2)
    r_norm = math.sqrt(y0[0] * y0[0] + y0[1] * y0[1] + y0[2] * y0[2])
    rdot0 = y0[0] * y0[3] + y0[1] * y0[4] + y0[2] * y0[5]
    start_offset_s = 0.0
    y_start = y0
    if abs(rdot0) / max(1.0e-12, r_norm) <= 1.0e-10:
        escape_step_s = min(1.0, max_step * 0.01)
        y_start = _rk4_gravity_list_step(y0, escape_step_s, rhs)
        start_offset_s = escape_step_s

    min_crossing_t = min(30.0, 0.05 * period_s) if abs(rdot0) / max(1.0e-12, r_norm) <= 1.0e-3 else 0.0

    if scipy_ode is not None:
        crossings: list[tuple[float, list[float], float, list[float], float, float]] = []
        prev_t: float | None = None
        prev_y: list[float] | None = None
        prev_rd: float = 0.0

        def solout(t: float, y: Any) -> int:
            nonlocal prev_t, prev_y, prev_rd
            cur_t = float(t)
            cur_y = [float(val) for val in y]
            rd = cur_y[0] * cur_y[3] + cur_y[1] * cur_y[4] + cur_y[2] * cur_y[5]
            if prev_t is not None and prev_y is not None and cur_t > min_crossing_t:
                crossed = (
                    (prev_rd > 0.0 and rd <= 0.0)
                    if target_apogee
                    else (prev_rd < 0.0 and rd >= 0.0)
                )
                if crossed:
                    crossings.append((prev_t, prev_y, cur_t, cur_y, prev_rd, rd))
                    if len(crossings) >= target_count:
                        return -1
            prev_t = cur_t
            prev_y = cur_y
            prev_rd = rd
            return 0

        try:
            solver = scipy_ode(rhs).set_integrator(
                "dop853",
                rtol=1.0e-10,
                atol=1.0e-11,
                max_step=max_step,
                nsteps=200000,
            )
            solver.set_solout(solout)
            solver.set_initial_value(y_start, 0.0)
            solver.integrate(max_duration_s - start_offset_s)
            if len(crossings) >= target_count:
                r_key, v_key = _v51_state_fingerprint(y0_arr[:3], y0_arr[3:6])
                elapsed_key = round(float(elapsed_s), 3)
                target_result: tuple[float, np.ndarray, np.ndarray] | None = None
                for k_idx in range(target_count):
                    t_a, y_a, t_b, y_b, rd_a, rd_b = crossings[k_idx]
                    t_root, y_root = _refine_apsis_bracket_ode(
                        t_a, y_a, t_b, y_b, rd_a, rd_b, rhs, rtol=1.0e-10, atol=1.0e-11
                    )
                    ev_time_s = float(elapsed_s) + start_offset_s + t_root
                    ev_r = np.asarray(y_root[:3], dtype=float)
                    ev_v = np.asarray(y_root[3:6], dtype=float)
                    if apsis_cache is not None:
                        apsis_cache[(elapsed_key, r_key, v_key, apsis_upper, k_idx + 1)] = (
                            ev_time_s,
                            ev_r.copy(),
                            ev_v.copy(),
                        )
                    if k_idx == target_count - 1:
                        target_result = (ev_time_s, ev_r, ev_v)
                if target_result is not None:
                    return target_result
        except Exception as exc:
            _log.debug("Fortran dop853 apsis finder fallback to solve_ivp: %s", exc)

    # Fallback path (fixes SciPy 1.10 terminal=int bug by only setting terminal=True when target_count==1)
    step_s = _coast_numerical_step_s(config, y0_arr[:3], y0_arr[3:6])
    state0 = np.asarray(y_start, dtype=float)
    if solve_ivp is not None:
        def apsis_event(_time_s: float, y: np.ndarray) -> float:
            return _radial_velocity(np.asarray(y, dtype=float))

        apsis_event.direction = -1.0 if target_apogee else 1.0  # type: ignore[attr-defined]
        apsis_event.terminal = target_count == 1  # type: ignore[attr-defined]
        result = _solve_ivp_gravity(
            config,
            state0,
            max_duration_s - start_offset_s,
            max_step_s=max_step,
            events=apsis_event,
        )
        if (
            result is not None
            and bool(getattr(result, "success", False))
            and result.t_events
            and len(result.t_events[0]) >= target_count
        ):
            event_dt_s = float(result.t_events[0][target_count - 1])
            event_state = np.asarray(result.y_events[0][target_count - 1], dtype=float)
            event_time_s = float(elapsed_s) + start_offset_s + event_dt_s
            return event_time_s, event_state[:3].copy(), event_state[3:6].copy()

    current_time_s = float(elapsed_s) + start_offset_s
    current_state = state0
    current_rdot = _radial_velocity(current_state)
    found = 0
    end_time_s = current_time_s + max_duration_s
    while current_time_s < end_time_s - 1.0e-9:
        previous_time_s = current_time_s
        previous_state = current_state
        previous_rdot = current_rdot
        dt_s = min(step_s, end_time_s - current_time_s)
        current_state = _integrate_gravity_state(config, previous_state, dt_s, max_step_s=dt_s)
        current_time_s += dt_s
        current_rdot = _radial_velocity(current_state)
        crossed = (
            previous_rdot > 0.0 and current_rdot <= 0.0
            if target_apogee
            else previous_rdot < 0.0 and current_rdot >= 0.0
        )
        if not crossed:
            continue
        found += 1
        if found < target_count:
            continue
        event_time_s, event_state = _refine_apsis_crossing(
            config,
            previous_state,
            previous_time_s,
            current_time_s - previous_time_s,
            apsis,
        )
        return event_time_s, event_state[:3].copy(), event_state[3:6].copy()
    raise ValueError(f"Failed to find next {apsis} apsis event with numerical J2 propagation.")


def _next_apsis_numerical_j2(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    apsis: str,
    index: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    return _next_apsis_numerical_j2_with_harvest(config, r, v, elapsed_s, apsis, index, apsis_cache=None)


def _next_apsis(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    apsis: str,
    index: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    if bool(config.get("_q_sequence_search_two_body", False)):
        return _next_apsis_two_body(config, r, v, elapsed_s, apsis, index)
    _require_j2_enabled(config)
    return _next_apsis_numerical_j2(config, r, v, elapsed_s, apsis, index)


def _next_apsis_two_body(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    apsis: str,
    index: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    if apsis not in {"A", "P"}:
        raise ValueError("apsis must be 'A' or 'P'.")
    target_count = max(1, int(index))
    mu = float(config["earth"]["mu_km3_s2"])
    a_km, e, inc, raan, argp, mean_anomaly, _true_anomaly = _rv_to_coe(
        np.asarray(r, dtype=float),
        np.asarray(v, dtype=float),
        mu=mu,
    )
    if not math.isfinite(a_km) or a_km <= 0.0 or e >= 1.0:
        raise ValueError("Two-body apsis propagation requires a bound elliptical orbit.")
    target_mean = math.pi if apsis == "A" else 0.0
    delta_mean = (target_mean - mean_anomaly) % (2.0 * math.pi)
    if delta_mean <= 1.0e-9:
        delta_mean += 2.0 * math.pi
    delta_mean += 2.0 * math.pi * (target_count - 1)
    mean_motion = math.sqrt(mu / a_km**3)
    next_elapsed = float(elapsed_s) + delta_mean / mean_motion
    next_r, next_v = _coe_to_rv(
        a_km,
        e,
        inc,
        raan,
        argp,
        target_mean,
        mu=mu,
    )
    return next_elapsed, next_r, next_v


def _propagate_state_to_elapsed(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    from_elapsed_s: float,
    to_elapsed_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    dt = float(to_elapsed_s) - float(from_elapsed_s)
    if abs(dt) <= 1.0e-9:
        return np.asarray(r, dtype=float).copy(), np.asarray(v, dtype=float).copy()
    _require_j2_enabled(config)
    state0 = np.asarray([*np.asarray(r, dtype=float), *np.asarray(v, dtype=float)], dtype=float)
    state = _integrate_gravity_state(config, state0, dt)
    return state[:3].copy(), state[3:6].copy()


def _longitude_deg(config: dict[str, Any], r: np.ndarray, elapsed_s: float) -> float:
    _t0_dt, theta0 = _cached_t0_and_gmst(str(config["initial"]["t0_epoch"]))
    theta = theta0 + float(config["earth"]["omega_e_rad_s"]) * elapsed_s
    x, y, _z = (float(value) for value in r)
    x_ecef = math.cos(theta) * x + math.sin(theta) * y
    y_ecef = -math.sin(theta) * x + math.cos(theta) * y
    return math.degrees(math.atan2(y_ecef, x_ecef)) % 360.0


def _local_horizontal_direction(r: np.ndarray, alpha_deg: float) -> np.ndarray:
    return local_horizontal_yaw_direction(r, alpha_deg)


def _local_horizontal_basis(r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_hat = r / np.linalg.norm(r)
    k_hat = np.asarray([0.0, 0.0, 1.0], dtype=float)
    east = np.cross(k_hat, r_hat)
    east_norm = float(np.linalg.norm(east))
    if east_norm <= 1.0e-12:
        east = np.asarray([0.0, 1.0, 0.0], dtype=float)
    else:
        east = east / east_norm
    north = k_hat - np.dot(k_hat, r_hat) * r_hat
    north_norm = float(np.linalg.norm(north))
    if north_norm <= 1.0e-12:
        north = np.cross(r_hat, east)
        north = north / np.linalg.norm(north)
    else:
        north = north / north_norm
    south = -north
    return east, north, south


def _alpha_from_local_horizontal_vector(r: np.ndarray, vector: np.ndarray) -> float:
    r_hat = r / np.linalg.norm(r)
    east, _north, south = _local_horizontal_basis(r)
    horizontal = vector - np.dot(vector, r_hat) * r_hat
    norm = float(np.linalg.norm(horizontal))
    if norm <= 1.0e-12:
        horizontal = vector
        norm = float(np.linalg.norm(horizontal))
    if norm <= 1.0e-12:
        return 0.0
    horizontal = horizontal / norm
    return math.degrees(math.atan2(float(np.dot(horizontal, south)), float(np.dot(horizontal, east))))


def _solve_dv_for_target_a(r: np.ndarray, v: np.ndarray, alpha_deg: float, target_a_km: float) -> float | None:
    direction = _local_horizontal_direction(r, alpha_deg)
    radius = float(np.linalg.norm(r))
    b = float(np.dot(v, direction))
    c = float(np.dot(v, v)) - 2.0 * MU_EARTH_KM3_S2 / radius + MU_EARTH_KM3_S2 / target_a_km
    discriminant = b * b - c
    if discriminant < -1.0e-12:
        return None
    discriminant = max(0.0, discriminant)
    roots = [-b + math.sqrt(discriminant), -b - math.sqrt(discriminant)]
    positive_mps = [root * 1000.0 for root in roots if root > 1.0e-11 and math.isfinite(root)]
    return min(positive_mps) if positive_mps else None


def _find_initial_burn_event(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    apsis: str,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    raw_window = _burn_longitude_window(config, 1, kind="raw")
    planning_window = _burn_longitude_window(config, 1, kind="planning")
    candidates: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    cur_elapsed = 0.0
    cur_r = np.asarray(r, dtype=float)
    cur_v = np.asarray(v, dtype=float)
    for _event_index in range(1, int(config["apsis"]["search_initial_apogees"]) + 1):
        cur_elapsed, cur_r, cur_v = _next_apsis(config, cur_r, cur_v, cur_elapsed, apsis, 1)
        lon = _longitude_deg(config, cur_r, cur_elapsed)
        candidate = (cur_elapsed, cur_r, cur_v, lon)
        candidates.append(candidate)
        if _in_window(lon, planning_window):
            return candidate
    for candidate in candidates:
        if _in_window(candidate[3], raw_window):
            return candidate
    return candidates[0]


def _find_next_burn_event(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    apsis: str,
    q: int,
    *,
    target_longitude_deg_e: float | None = None,
    burn_index: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    if burn_index is not None:
        raw_window = _burn_longitude_window(config, burn_index, kind="raw")
        planning_window = _burn_longitude_window(config, burn_index, kind="planning")
    else:
        raw_window = config["longitude"]["raw_window_degE"]
        planning_window = config["longitude"]["planning_window_degE"]
    raw_events: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    eligible: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for event_index in range(1, int(config["apsis"]["max_event_search"]) + 1):
        next_elapsed, next_r, next_v = _next_apsis(config, r, v, elapsed_s, apsis, event_index)
        lon = _longitude_deg(config, next_r, next_elapsed)
        event = (next_elapsed, next_r, next_v, lon)
        raw_events.append(event)
        if _in_window(lon, planning_window):
            eligible.append(event)
            if target_longitude_deg_e is None and len(eligible) >= q:
                return eligible[q - 1]
    if target_longitude_deg_e is not None:
        if eligible:
            return min(eligible, key=lambda event: abs(_wrap180(event[3] - target_longitude_deg_e)))
        eligible_raw = [event for event in raw_events if _in_window(event[3], raw_window)]
        if eligible_raw:
            return min(eligible_raw, key=lambda event: abs(_wrap180(event[3] - target_longitude_deg_e)))
        return min(raw_events, key=lambda event: abs(_wrap180(event[3] - target_longitude_deg_e)))
    eligible_raw = [event for event in raw_events if _in_window(event[3], raw_window)]
    if len(eligible_raw) >= q:
        return eligible_raw[q - 1]
    if eligible_raw:
        return eligible_raw[-1]
    return raw_events[min(max(q, 1), len(raw_events)) - 1]


def _burn_time_for_delta_v(config: dict[str, Any], mass_kg: float, dv_mps: float) -> dict[str, float]:
    engine = config["engine"]
    limit = config["burn_limit"]
    use_settling = bool(engine["use_settling"])
    tau_set = float(engine["tau_set_s"]) if use_settling else 0.0
    isp_set = max(1.0, float(engine["Isp_set_s"]))
    f_set = max(0.0, float(engine["F_set_N"]))
    mdot_set = f_set / (isp_set * G0_M_S2) if use_settling else 0.0
    mp_set = min(max(0.0, mass_kg * 0.95), mdot_set * tau_set)
    m_after_set = max(1.0, mass_kg - mp_set)
    dv_set = isp_set * G0_M_S2 * math.log(mass_kg / m_after_set) if mp_set > 0.0 else 0.0
    dv_main = max(0.0, dv_mps - dv_set)
    isp_main_eff = max(1.0, float(engine["Isp_main_s"]) / (1.0 + float(engine["attitude_control_efficiency"])))
    c_main_eff = isp_main_eff * G0_M_S2
    mdot_main = max(1.0e-12, float(engine["F_main_N"]) / c_main_eff)
    mp_main = m_after_set * (1.0 - math.exp(-dv_main / c_main_eff)) if dv_main > 0.0 else 0.0
    tau_main = mp_main / mdot_main if mp_main > 0.0 else 0.0
    total_s = tau_set + tau_main if bool(limit["include_settling_in_burn_time"]) else tau_main
    return {
        "total_burn_time_min": total_s / 60.0,
        "propellant_kg": mp_set + mp_main,
    }


def _orbit_period_min(config: dict[str, Any], a_km: float) -> float:
    mu = float(config["earth"]["mu_km3_s2"])
    return 2.0 * math.pi * math.sqrt(max(1.0, a_km**3 / mu)) / 60.0


def _terminal_inclination_trim_delta_v_mps(config: dict[str, Any], v: np.ndarray, current_i_deg: float) -> float:
    return _inclination_trim_delta_v_mps(
        v,
        current_i_deg,
        float(config["target"]["i_deg"]),
        float(config["terminal_tolerance"]["i_deg"]),
    )


def _inclination_trim_delta_v_mps(v: np.ndarray, current_i_deg: float, target_i_deg: float, tolerance_deg: float) -> float:
    error_deg = float(current_i_deg) - float(target_i_deg)
    if abs(error_deg) <= float(tolerance_deg):
        return 0.0
    speed_mps = float(np.linalg.norm(v)) * 1000.0
    return 2.0 * speed_mps * math.sin(math.radians(abs(error_deg)) / 2.0)


def _build_checks(
    config: dict[str, Any],
    burns: list[DesignManeuverBurn],
    *,
    ignore_uniform: bool = False,
) -> list[dict[str, Any]]:
    tolerance = config["terminal_tolerance"]
    target = config["target"]
    max_duration = float(config["burn_limit"]["max_total_burn_time_min"])
    max_spread = float(config["distribution"]["max_uniform_dv_spread_mps"])
    spread = _uniform_spread([burn.delta_v_mps for burn in burns if burn.burn_type != "tail_fixed"])
    plan_win = config["longitude"]["planning_window_degE"]
    lon_req = f"{plan_win[0]:.1f}~{plan_win[1]:.1f} degE"
    per_burn = config["longitude"].get("per_burn_windows_degE")
    if isinstance(per_burn, dict) and per_burn:
        overrides = ", ".join(
            f"MV{k}[{float(v[0]):.1f}~{float(v[1]):.1f}]"
            for k, v in sorted(per_burn.items(), key=lambda item: int(item[0]))
        )
        lon_req = f"全局 {lon_req}; 独立: {overrides}"
    checks = [
        {
            "item": "点火经度",
            "requirement": lon_req,
            "result": "全部通过" if all(burn.longitude_ok for burn in burns) else "存在越界",
            "passed": all(burn.longitude_ok for burn in burns),
        },
        {
            "item": "总点火时长",
            "requirement": f"<= {max_duration:.1f} min",
            "result": f"最大 {max((burn.total_burn_time_min for burn in burns), default=0.0):.3f} min",
            "passed": all(burn.total_burn_time_min <= max_duration + 1.0e-9 for burn in burns),
        },
        {
            "item": "均匀性",
            "requirement": "不限制" if ignore_uniform else f"<= {max_spread:.1f} m/s",
            "result": f"{spread:.3f} m/s",
            "passed": ignore_uniform or spread <= max_spread + 1.0e-9,
        },
    ]
    if burns:
        final = burns[-1]
        checks.extend(
            [
                {
                    "item": "终端半长轴误差",
                    "requirement": f"<= {float(tolerance['a_km']):.3f} km",
                    "result": f"{final.post_a_km - float(target['a_km']):.3f} km",
                    "passed": abs(final.post_a_km - float(target["a_km"])) <= float(tolerance["a_km"]),
                },
                {
                    "item": "终端偏心率误差",
                    "requirement": f"<= {float(tolerance['e']):.6g}",
                    "result": f"{final.post_e - float(target['e']):.6g}",
                    "passed": abs(final.post_e - float(target["e"])) <= float(tolerance["e"]),
                },
                {
                    "item": "终端倾角误差",
                    "requirement": f"<= {float(tolerance['i_deg']):.3f} deg",
                    "result": f"{final.post_i_deg - float(target['i_deg']):.6f} deg",
                    "passed": abs(final.post_i_deg - float(target["i_deg"])) <= float(tolerance["i_deg"]),
                },
                {
                    "item": "终端经度误差",
                    "requirement": f"<= {float(tolerance['lon_deg']):.3f} deg",
                    "result": f"{_wrap180(final.longitude_deg_e - float(target['lon_degE'])):.6f} deg",
                    "passed": abs(_wrap180(final.longitude_deg_e - float(target["lon_degE"]))) <= float(
                        tolerance["lon_deg"]
                    ),
                },
            ]
        )
        raan_enabled, raan_window = _terminal_raan_constraint(config)
        if raan_enabled:
            checks.append(
                {
                    "item": "终端升交点赤经",
                    "requirement": f"{raan_window[0]:.1f}~{raan_window[1]:.1f} deg",
                    "result": f"{final.post_raan_deg:.4f} deg",
                    "passed": _in_window(final.post_raan_deg, raan_window),
                }
            )
        raan_delta_enabled, raan_delta_window = _terminal_raan_delta_constraint(config)
        if raan_delta_enabled:
            raan_delta = _wrap180(final.post_raan_deg - _initial_raan_deg(config))
            low = min(float(raan_delta_window[0]), float(raan_delta_window[1]))
            high = max(float(raan_delta_window[0]), float(raan_delta_window[1]))
            checks.append(
                {
                    "item": "终端RAAN变化量",
                    "requirement": f"{low:.2f}~{high:.2f} deg",
                    "result": f"{raan_delta:+.4f} deg",
                    "passed": _linear_range_excess(raan_delta, raan_delta_window) <= 1.0e-9,
                }
            )
    return checks


def _uniform_spread(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return max(abs(value - mean) for value in values)


def _in_window(longitude_deg_e: float, window: list[float]) -> bool:
    if float(window[1]) - float(window[0]) >= 360.0 - 1.0e-9:
        return True
    value = longitude_deg_e % 360.0
    start = window[0] % 360.0
    end = window[1] % 360.0
    if start <= end:
        return start <= value <= end
    return value >= start or value <= end


def _window_distance(longitude_deg_e: float, window: list[float]) -> float:
    if _in_window(longitude_deg_e, window):
        return 0.0
    value = longitude_deg_e % 360.0
    return min(abs(_wrap180(value - window[0])), abs(_wrap180(value - window[1])))


def _wrap180(value: float) -> float:
    return ((value + 180.0) % 360.0) - 180.0
