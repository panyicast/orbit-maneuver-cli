from __future__ import annotations

import math
from typing import Any

import numpy as np

ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW = "local_horizontal_yaw"
ATTITUDE_MODE_INERTIAL_FIXED = "inertial_fixed"
ATTITUDE_MODE_VNC_FIXED = "vnc_fixed"

INERTIAL_ANCHOR_MIDPOINT = "midpoint"
INERTIAL_ANCHOR_IGNITION = "ignition"

_ATTITUDE_MODE_ALIASES = {
    "": ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    "local_horizontal_yaw": ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    "local_horizontal": ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    "lhy": ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    "inertial_fixed": ATTITUDE_MODE_INERTIAL_FIXED,
    "inertial": ATTITUDE_MODE_INERTIAL_FIXED,
    "j2000_fixed": ATTITUDE_MODE_INERTIAL_FIXED,
    "fixed_inertial": ATTITUDE_MODE_INERTIAL_FIXED,
    "vnc_fixed": ATTITUDE_MODE_VNC_FIXED,
    "vnc": ATTITUDE_MODE_VNC_FIXED,
}

_INERTIAL_ANCHOR_ALIASES = {
    "": INERTIAL_ANCHOR_MIDPOINT,
    "midpoint": INERTIAL_ANCHOR_MIDPOINT,
    "mid": INERTIAL_ANCHOR_MIDPOINT,
    "center": INERTIAL_ANCHOR_MIDPOINT,
    "ignition": INERTIAL_ANCHOR_IGNITION,
    "start": INERTIAL_ANCHOR_IGNITION,
}


def normalize_attitude_mode(mode: Any) -> str:
    raw = str(mode or ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW).strip().lower()
    if raw in _ATTITUDE_MODE_ALIASES:
        return _ATTITUDE_MODE_ALIASES[raw]
    raise ValueError(
        f"Unsupported attitude_mode: {mode!r} "
        "(supported: 'local_horizontal_yaw', 'inertial_fixed', 'vnc_fixed')."
    )


def normalize_inertial_anchor(anchor: Any) -> str:
    raw = str(anchor or INERTIAL_ANCHOR_MIDPOINT).strip().lower()
    if raw in _INERTIAL_ANCHOR_ALIASES:
        return _INERTIAL_ANCHOR_ALIASES[raw]
    raise ValueError(
        f"Unsupported inertial_anchor: {anchor!r} (supported: 'midpoint', 'ignition')."
    )


def resolve_burn_attitude_mode(config: dict[str, Any], burn_index: int | None = None) -> str:
    engine = config.get("engine", {}) if isinstance(config, dict) else {}
    if burn_index is not None:
        per_burn = engine.get("per_burn_attitude_modes")
        if isinstance(per_burn, dict):
            key = str(int(burn_index))
            if key in per_burn and per_burn[key] not in (None, ""):
                return normalize_attitude_mode(per_burn[key])
            mv_key = f"MV{int(burn_index)}"
            if mv_key in per_burn and per_burn[mv_key] not in (None, ""):
                return normalize_attitude_mode(per_burn[mv_key])
    return normalize_attitude_mode(engine.get("attitude_mode", ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW))


def resolve_inertial_anchor(config: dict[str, Any]) -> str:
    engine = config.get("engine", {}) if isinstance(config, dict) else {}
    return normalize_inertial_anchor(engine.get("inertial_anchor", INERTIAL_ANCHOR_MIDPOINT))


def local_horizontal_yaw_direction(position: np.ndarray, yaw_angle_deg: float) -> np.ndarray:
    """Return fixed-yaw thrust direction in the local horizontal east/south basis."""

    r = np.asarray(position, dtype=float)
    x, y, z = float(r[0]), float(r[1]), float(r[2])
    xy_norm = math.hypot(x, y)
    if xy_norm <= 1.0e-12:
        east = np.asarray([0.0, 1.0, 0.0], dtype=float)
    else:
        east = np.asarray([-y / xy_norm, x / xy_norm, 0.0], dtype=float)

    r_norm = math.sqrt(x * x + y * y + z * z)
    inv_r2 = 1.0 / max(1.0e-24, r_norm * r_norm)
    north = np.asarray(
        [
            -z * x * inv_r2,
            -z * y * inv_r2,
            1.0 - z * z * inv_r2,
        ],
        dtype=float,
    )
    north_norm = float(np.linalg.norm(north))
    if north_norm <= 1.0e-12:
        north = np.asarray([-east[1], east[0], 0.0], dtype=float)
        north_norm = float(np.linalg.norm(north))
    north = north / north_norm

    yaw_rad = math.radians(float(yaw_angle_deg))
    return math.cos(yaw_rad) * east - math.sin(yaw_rad) * north


def local_horizontal_dir_tuple(
    rx: float,
    ry: float,
    rz: float,
    yaw_cos: float,
    yaw_sin: float,
    pitch_cos: float = 1.0,
    pitch_sin: float = 0.0,
) -> tuple[float, float, float]:
    """Allocation-free local horizontal yaw (+ optional radial pitch) unit vector."""
    r2 = rx * rx + ry * ry + rz * rz
    xy_norm = math.hypot(rx, ry)
    if xy_norm <= 1.0e-12:
        east_x, east_y = 0.0, 1.0
    else:
        inv_xy = 1.0 / xy_norm
        east_x, east_y = -ry * inv_xy, rx * inv_xy
    inv_r2 = 1.0 / max(1.0e-24, r2)
    north_x = -rz * rx * inv_r2
    north_y = -rz * ry * inv_r2
    north_z = 1.0 - rz * rz * inv_r2
    north_norm = math.sqrt(north_x * north_x + north_y * north_y + north_z * north_z)
    if north_norm <= 1.0e-12:
        north_x, north_y, north_z = -east_y, east_x, 0.0
        north_norm = math.sqrt(north_x * north_x + north_y * north_y)
    inv_nn = 1.0 / north_norm
    ux = yaw_cos * east_x - yaw_sin * north_x * inv_nn
    uy = yaw_cos * east_y - yaw_sin * north_y * inv_nn
    uz = -yaw_sin * north_z * inv_nn
    if pitch_sin != 0.0:
        rm = math.sqrt(max(1.0e-24, r2))
        inv_r = 1.0 / rm
        ux = pitch_cos * ux + pitch_sin * rx * inv_r
        uy = pitch_cos * uy + pitch_sin * ry * inv_r
        uz = pitch_cos * uz + pitch_sin * rz * inv_r
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    if un > 1.0e-12:
        inv_u = 1.0 / un
        return ux * inv_u, uy * inv_u, uz * inv_u
    return east_x, east_y, 0.0


def vnc_dir_tuple(
    rx: float,
    ry: float,
    rz: float,
    vx: float,
    vy: float,
    vz: float,
    yaw_cos: float,
    yaw_sin: float,
    pitch_cos: float = 1.0,
    pitch_sin: float = 0.0,
) -> tuple[float, float, float]:
    """Allocation-free VNC thrust unit vector in J2000.

    v_hat = v / |v|
    n_hat = (r x v) / |r x v|
    c_hat = v_hat x n_hat
    u_VNC = cos(beta)*cos(alpha)*v_hat - cos(beta)*sin(alpha)*n_hat + sin(beta)*c_hat
    """
    v_norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if v_norm <= 1.0e-12:
        return local_horizontal_dir_tuple(rx, ry, rz, yaw_cos, yaw_sin, pitch_cos, pitch_sin)
    inv_v = 1.0 / v_norm
    vhx, vhy, vhz = vx * inv_v, vy * inv_v, vz * inv_v

    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    h_norm = math.sqrt(hx * hx + hy * hy + hz * hz)
    if h_norm <= 1.0e-12:
        return vhx, vhy, vhz
    inv_h = 1.0 / h_norm
    nhx, nhy, nhz = hx * inv_h, hy * inv_h, hz * inv_h

    cv = pitch_cos * yaw_cos
    cn = -pitch_cos * yaw_sin
    if pitch_sin != 0.0:
        chx = vhy * nhz - vhz * nhy
        chy = vhz * nhx - vhx * nhz
        chz = vhx * nhy - vhy * nhx
        ux = cv * vhx + cn * nhx + pitch_sin * chx
        uy = cv * vhy + cn * nhy + pitch_sin * chy
        uz = cv * vhz + cn * nhz + pitch_sin * chz
    else:
        ux = cv * vhx + cn * nhx
        uy = cv * vhy + cn * nhy
        uz = cv * vhz + cn * nhz
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    if un > 1.0e-12:
        inv_u = 1.0 / un
        return ux * inv_u, uy * inv_u, uz * inv_u
    return vhx, vhy, vhz


def vnc_yaw_pitch_direction(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    yaw_deg: float,
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """Return thrust unit vector in J2000 for VNC (Velocity-Normal-Conormal) yaw/pitch."""
    r = np.asarray(r_km, dtype=float)
    v = np.asarray(v_km_s, dtype=float)
    yaw_rad = math.radians(float(yaw_deg))
    pitch_rad = math.radians(float(pitch_deg))
    ux, uy, uz = vnc_dir_tuple(
        float(r[0]), float(r[1]), float(r[2]),
        float(v[0]), float(v[1]), float(v[2]),
        math.cos(yaw_rad), math.sin(yaw_rad),
        math.cos(pitch_rad), math.sin(pitch_rad),
    )
    return np.asarray([ux, uy, uz], dtype=float)


def lhy_yaw_to_vnc_yaw_deg(r_km: np.ndarray, v_km_s: np.ndarray, lhy_yaw_deg: float) -> float:
    """Convert a local-horizontal East/South yaw angle into the equivalent VNC yaw angle at (r, v)."""
    r = np.asarray(r_km, dtype=float)
    v = np.asarray(v_km_s, dtype=float)
    u = local_horizontal_yaw_direction(r, float(lhy_yaw_deg))
    un = float(np.linalg.norm(u))
    vn = float(np.linalg.norm(v))
    if un <= 1.0e-12 or vn <= 1.0e-12:
        return float(lhy_yaw_deg)
    u_hat = u / un
    v_hat = v / vn
    h = np.cross(r, v)
    hn = float(np.linalg.norm(h))
    if hn <= 1.0e-12:
        return float(lhy_yaw_deg)
    n_hat = h / hn
    cv = float(np.dot(u_hat, v_hat))
    cn = -float(np.dot(u_hat, n_hat))
    return math.degrees(math.atan2(cn, cv))


def seed_yaw_for_attitude_mode(
    config: dict[str, Any],
    burn_index: int,
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    pulse_lhy_yaw_deg: float,
) -> float:
    """Convert a pulse-planner local-horizontal yaw seed to the active attitude mode's yaw basis."""
    if resolve_burn_attitude_mode(config, burn_index) == ATTITUDE_MODE_VNC_FIXED:
        return lhy_yaw_to_vnc_yaw_deg(r_km, v_km_s, pulse_lhy_yaw_deg)
    return float(pulse_lhy_yaw_deg)


def thrust_direction_vector(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    yaw_deg: float,
    *,
    attitude_mode: str = ATTITUDE_MODE_LOCAL_HORIZONTAL_YAW,
    inertial_unit_j2000: tuple[float, float, float] | list[float] | np.ndarray | None = None,
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """Compute J2000 unit thrust vector for any of the 3 supported attitude modes."""
    mode = normalize_attitude_mode(attitude_mode)
    if mode == ATTITUDE_MODE_INERTIAL_FIXED and inertial_unit_j2000 is not None:
        u = np.asarray(inertial_unit_j2000, dtype=float)
        un = float(np.linalg.norm(u))
        if un > 1.0e-12:
            return u / un
    if mode == ATTITUDE_MODE_VNC_FIXED:
        return vnc_yaw_pitch_direction(r_km, v_km_s, yaw_deg, pitch_deg=pitch_deg)
    if abs(float(pitch_deg)) > 1.0e-12:
        r = np.asarray(r_km, dtype=float)
        yaw_rad = math.radians(float(yaw_deg))
        pitch_rad = math.radians(float(pitch_deg))
        ux, uy, uz = local_horizontal_dir_tuple(
            float(r[0]), float(r[1]), float(r[2]),
            math.cos(yaw_rad), math.sin(yaw_rad),
            math.cos(pitch_rad), math.sin(pitch_rad),
        )
        return np.asarray([ux, uy, uz], dtype=float)
    u = local_horizontal_yaw_direction(r_km, yaw_deg)
    un = float(np.linalg.norm(u))
    return u / un if un > 1.0e-12 else u
