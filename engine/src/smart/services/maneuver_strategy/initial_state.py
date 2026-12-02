"""Multi-format initial orbit state ingestion and normalization.

Supports 4 initial state input formats (zero new third-party dependencies):
  1. ``keplerian`` (default, 100% backward compatible):
     - ``a_km`` + ``e`` OR ``hp_km`` + ``ha_km``
     - ``lon_node_deg`` (geographic ascending node longitude) OR ``raan_deg`` (J2000 RAAN)
     - ``mean_anomaly_deg`` OR ``true_anomaly_deg``
  2. ``cartesian_j2000``:
     - ``r_km`` + ``v_km_s`` (also accepts ``r_m`` + ``v_m_s``)
  3. ``cartesian_ecef``:
     - ``r_ecef_km`` + ``v_ecef_km_s`` (also accepts ``r_ecef_m`` + ``v_ecef_m_s`` or ``r_km``/``v_km_s``)
     - Uses SPICE ``sxform("ITRF93", "J2000", et)`` with ``IAU_EARTH`` fallback
  4. ``tle``:
     - ``tle_line1`` + ``tle_line2`` with optional ``t0_epoch`` (defaults to TLE epoch)
     - Uses SPICE native SGP4 (``getelm`` + ``evsgp4``) and IAU-76/FK5 TEME -> J2000
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from smart.logging import get_logger
from smart.services.earth_orientation import (
    format_utc,
    greenwich_angle_at_utc,
    parse_utc,
    utc_now_iso_z,
)
from .constants import MU_EARTH_KM3_S2, OMEGA_EARTH_RAD_S, R_EARTH_KM

_log = get_logger(__name__)

# WGS-72 constants required by NAIF CSPICE evsgp4_c
_WGS72_GEOPHS = np.asarray(
    [
        1.082616e-3,      # J2
        -2.53881e-6,      # J3
        -1.65597e-6,      # J4
        7.43669161e-2,    # KE (sqrt(GM) in er^(3/2)/min)
        120.0,            # QO (km)
        78.0,             # SO (km)
        6378.135,         # ER (km)
        1.0,              # AE
    ],
    dtype=np.float64,
)

# Leading IAU 1980 nutation series terms:
# (l, l', F, D, Omega, dpsi_0 (0.0001"), dpsi_1, deps_0 (0.0001"), deps_1)
# Covers > 99.99% of nutation amplitude (< 0.05 arcsec residual, < 10 m at GEO).
_IAU1980_NUTATION_TERMS: tuple[tuple[int, int, int, int, int, float, float, float, float], ...] = (
    (0, 0, 0, 0, 1, -171996.0, -174.2, 92025.0, 8.9),
    (0, 0, 2, -2, 2, -13187.0, -1.6, 5736.0, -3.1),
    (0, 0, 2, 0, 2, -2274.0, -0.2, 977.0, -0.5),
    (0, 0, 0, 0, 2, 2062.0, 0.2, -895.0, 0.5),
    (0, 1, 0, 0, 0, 1426.0, -3.4, 54.0, -0.1),
    (1, 0, 0, 0, 0, 712.0, 0.1, -7.0, 0.0),
    (0, 1, 2, -2, 2, -517.0, 1.2, 224.0, -0.6),
    (0, 0, 2, 0, 1, -386.0, -0.4, 200.0, 0.0),
    (1, 0, 2, 0, 2, -301.0, 0.0, 129.0, -0.1),
    (0, -1, 2, -2, 2, 217.0, -0.5, -95.0, 0.3),
    (1, 0, 0, -2, 0, -158.0, 0.0, -1.0, 0.0),
    (0, 0, 2, -2, 1, 129.0, 0.1, -70.0, 0.0),
    (-1, 0, 2, 0, 2, 123.0, 0.0, -53.0, 0.0),
    (1, 0, 0, 0, 1, 63.0, 0.1, -33.0, 0.0),
    (0, 0, 0, 2, 0, 63.0, 0.0, -2.0, 0.0),
    (-1, 0, 2, 2, 2, -59.0, 0.0, 26.0, 0.0),
    (-1, 0, 0, 0, 1, -58.0, -0.1, 32.0, 0.0),
    (1, 0, 2, 0, 1, -51.0, 0.0, 27.0, 0.0),
    (2, 0, 0, -2, 0, 48.0, 0.0, 1.0, 0.0),
    (-2, 0, 2, 0, 1, 46.0, 0.0, -24.0, 0.0),
    (0, 0, 2, 2, 2, -38.0, 0.0, 16.0, 0.0),
    (2, 0, 2, 0, 2, -31.0, 0.0, 13.0, 0.0),
    (2, 0, 0, 0, 0, 29.0, 0.0, -1.0, 0.0),
    (1, 0, 2, -2, 2, 29.0, 0.0, -12.0, 0.0),
    (0, 0, 2, 0, 0, 26.0, 0.0, -1.0, 0.0),
    (0, 0, 2, -2, 0, -22.0, 0.0, 0.0, 0.0),
    (-1, 0, 2, 0, 1, 21.0, 0.0, -10.0, 0.0),
    (0, 2, 0, 0, 0, 17.0, -0.1, 0.0, 0.0),
    (0, 2, 2, -2, 2, -16.0, 0.1, 7.0, 0.0),
    (-1, 0, 0, 2, 1, 16.0, 0.0, -8.0, 0.0),
    (0, 1, 0, 0, 1, -15.0, 0.0, 9.0, 0.0),
    (1, 0, 0, -2, 1, -13.0, 0.0, 7.0, 0.0),
    (0, -1, 0, 0, 1, -12.0, 0.0, 6.0, 0.0),
    (2, 0, -2, 0, 0, 11.0, 0.0, 0.0, 0.0),
    (-1, 0, 2, 2, 1, -10.0, 0.0, 5.0, 0.0),
    (1, 0, 2, 2, 2, -8.0, 0.0, 3.0, 0.0),
)

_STATE_INPUT_TYPE_ALIASES = {
    "": "keplerian",
    "keplerian": "keplerian",
    "coe": "keplerian",
    "orbital_elements": "keplerian",
    "cartesian_j2000": "cartesian_j2000",
    "j2000": "cartesian_j2000",
    "eci": "cartesian_j2000",
    "cartesian_eci": "cartesian_j2000",
    "cartesian": "cartesian_j2000",
    "cartesian_ecef": "cartesian_ecef",
    "ecef": "cartesian_ecef",
    "itrf93": "cartesian_ecef",
    "itrf": "cartesian_ecef",
    "fixed": "cartesian_ecef",
    "tle": "tle",
    "sgp4": "tle",
    "two_line_element": "tle",
}


def normalize_state_input_type(value: Any) -> str:
    raw = str(value or "keplerian").strip().lower()
    if raw in _STATE_INPUT_TYPE_ALIASES:
        return _STATE_INPUT_TYPE_ALIASES[raw]
    raise ValueError(
        f"Unsupported state_input_type: {value!r} "
        "(supported: 'keplerian', 'cartesian_j2000', 'cartesian_ecef', 'tle')."
    )


def true_anomaly_to_mean_anomaly_deg(true_anomaly_deg: float, eccentricity: float) -> float:
    e = float(eccentricity)
    if not (0.0 <= e < 1.0):
        raise ValueError(f"Eccentricity must be in [0, 1) for elliptical anomaly conversion, got {e}.")
    nu = math.radians(float(true_anomaly_deg) % 360.0)
    ecc_anom = 2.0 * math.atan2(
        math.sqrt(max(0.0, 1.0 - e)) * math.sin(nu / 2.0),
        math.sqrt(1.0 + e) * math.cos(nu / 2.0),
    )
    mean_anom = (ecc_anom - e * math.sin(ecc_anom)) % (2.0 * math.pi)
    return math.degrees(mean_anom)


def mean_anomaly_to_true_anomaly_deg(mean_anomaly_deg: float, eccentricity: float) -> float:
    e = float(eccentricity)
    if not (0.0 <= e < 1.0):
        raise ValueError(f"Eccentricity must be in [0, 1) for elliptical anomaly conversion, got {e}.")
    m_rad = math.radians(float(mean_anomaly_deg) % 360.0)
    ecc_anom = m_rad
    for _ in range(80):
        denom = 1.0 - e * math.cos(ecc_anom)
        delta = (ecc_anom - e * math.sin(ecc_anom) - m_rad) / denom
        ecc_anom -= delta
        if abs(delta) < 1.0e-13:
            break
    nu = 2.0 * math.atan2(
        math.sqrt(1.0 + e) * math.sin(ecc_anom / 2.0),
        math.sqrt(max(0.0, 1.0 - e)) * math.cos(ecc_anom / 2.0),
    )
    return math.degrees(nu % (2.0 * math.pi))


def _coe_to_rv_km(
    a_km: float,
    e: float,
    inc_rad: float,
    raan_rad: float,
    argp_rad: float,
    mean_anomaly_rad: float,
    *,
    mu_km3_s2: float = MU_EARTH_KM3_S2,
) -> tuple[np.ndarray, np.ndarray]:
    m = mean_anomaly_rad % (2.0 * math.pi)
    ecc_anom = m
    for _ in range(80):
        denom = 1.0 - e * math.cos(ecc_anom)
        delta = (ecc_anom - e * math.sin(ecc_anom) - m) / denom
        ecc_anom -= delta
        if abs(delta) < 1.0e-13:
            break
    nu = 2.0 * math.atan2(
        math.sqrt(1.0 + e) * math.sin(ecc_anom / 2.0),
        math.sqrt(max(0.0, 1.0 - e)) * math.cos(ecc_anom / 2.0),
    )
    p = a_km * (1.0 - e * e)
    radius = p / (1.0 + e * math.cos(nu))
    r_pf = np.asarray([radius * math.cos(nu), radius * math.sin(nu), 0.0], dtype=float)
    v_pf = np.asarray(
        [
            -math.sqrt(mu_km3_s2 / p) * math.sin(nu),
            math.sqrt(mu_km3_s2 / p) * (e + math.cos(nu)),
            0.0,
        ],
        dtype=float,
    )
    cos_o, sin_o = math.cos(raan_rad), math.sin(raan_rad)
    cos_i, sin_i = math.cos(inc_rad), math.sin(inc_rad)
    cos_w, sin_w = math.cos(argp_rad), math.sin(argp_rad)
    rot = np.asarray(
        [
            [cos_o * cos_w - sin_o * sin_w * cos_i, -cos_o * sin_w - sin_o * cos_w * cos_i, sin_o * sin_i],
            [sin_o * cos_w + cos_o * sin_w * cos_i, -sin_o * sin_w + cos_o * cos_w * cos_i, -cos_o * sin_i],
            [sin_w * sin_i, cos_w * sin_i, cos_i],
        ],
        dtype=float,
    )
    return rot @ r_pf, rot @ v_pf


def _rv_to_coe_dict(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    *,
    epoch_utc: str,
    mu_km3_s2: float = MU_EARTH_KM3_S2,
    re_km: float = R_EARTH_KM,
) -> dict[str, float]:
    rx, ry, rz = float(r_km[0]), float(r_km[1]), float(r_km[2])
    vx, vy, vz = float(v_km_s[0]), float(v_km_s[1]), float(v_km_s[2])
    radius = math.sqrt(rx * rx + ry * ry + rz * rz)
    speed_sq = vx * vx + vy * vy + vz * vz
    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    h_norm = math.sqrt(hx * hx + hy * hy + hz * hz)
    nx, ny = -hy, hx
    n_norm = math.hypot(nx, ny)
    evx = (vy * hz - vz * hy) / mu_km3_s2 - rx / radius
    evy = (vz * hx - vx * hz) / mu_km3_s2 - ry / radius
    evz = (vx * hy - vy * hx) / mu_km3_s2 - rz / radius
    e = math.sqrt(evx * evx + evy * evy + evz * evz)
    energy = 0.5 * speed_sq - mu_km3_s2 / radius
    if abs(energy) <= 1.0e-15:
        raise ValueError("Parabolic/degenerate initial Cartesian state cannot be converted to elliptical COE.")
    a_km = -mu_km3_s2 / (2.0 * energy)
    inc = math.acos(max(-1.0, min(1.0, hz / max(h_norm, 1.0e-15))))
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
        ecc_anom = 2.0 * math.atan2(
            math.sqrt(max(0.0, 1.0 - e)) * math.sin(true_anomaly / 2.0),
            math.sqrt(1.0 + e) * math.cos(true_anomaly / 2.0),
        )
        mean_anomaly = ecc_anom - e * math.sin(ecc_anom)
    else:
        mean_anomaly = 0.0

    raan_deg = math.degrees(raan % (2.0 * math.pi)) % 360.0
    gmst_deg = math.degrees(greenwich_angle_at_utc(epoch_utc))
    lon_node_deg = (raan_deg - gmst_deg) % 360.0
    hp_km = a_km * (1.0 - e) - re_km
    ha_km = a_km * (1.0 + e) - re_km
    return {
        "a_km": float(a_km),
        "e": float(e),
        "i_deg": float(math.degrees(inc)),
        "raan_deg": float(raan_deg),
        "lon_node_deg": float(lon_node_deg),
        "argp_deg": float(math.degrees(argp % (2.0 * math.pi)) % 360.0),
        "mean_anomaly_deg": float(math.degrees(mean_anomaly % (2.0 * math.pi)) % 360.0),
        "true_anomaly_deg": float(math.degrees(true_anomaly % (2.0 * math.pi)) % 360.0),
        "hp_km": float(hp_km),
        "ha_km": float(ha_km),
    }


def _rot1(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.asarray([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float64)


def _rot2(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.asarray([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)


def _rot3(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.asarray([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def teme_to_j2000_matrix(et: float) -> np.ndarray:
    """Compute the 3x3 TEME -> J2000 rotation matrix at SPICE ephemeris time ``et`` (TDB s past J2000).

    Implements IAU-76/FK5 Lieske precession + IAU 1980 nutation + equation of the equinoxes
    per Vallado (2006) "Revisiting Spacetrack Report #3":
      r_TOD   = R3(-EqE) * r_TEME
      r_J2000 = P^T * N^T * r_TOD
    """
    t = float(et) / (86400.0 * 36525.0)
    t2 = t * t
    t3 = t2 * t
    arcsec_to_rad = math.pi / (180.0 * 3600.0)
    deg_to_rad = math.pi / 180.0

    # Lieske (1977) precession angles (arcsec -> rad)
    zeta = (2306.2181 * t + 0.30188 * t2 + 0.017998 * t3) * arcsec_to_rad
    theta = (2004.3109 * t - 0.42665 * t2 - 0.041833 * t3) * arcsec_to_rad
    z = (2306.2181 * t + 1.09468 * t2 + 0.018203 * t3) * arcsec_to_rad
    # P transforms J2000 -> MOD: R3(-z) @ R2(theta) @ R3(-zeta)
    p_mat = _rot3(-z) @ _rot2(theta) @ _rot3(-zeta)

    # Mean obliquity of ecliptic (arcsec -> rad)
    eps0 = (84381.448 - 46.8150 * t - 0.00059 * t2 + 0.001813 * t3) * arcsec_to_rad

    # Fundamental Delaunay arguments (deg -> rad)
    l_arg = (134.96298139 + (1325.0 * 360.0 + 198.8673981) * t + 0.0086972 * t2 + t3 / 56250.0) * deg_to_rad
    lp_arg = (357.52772333 + (99.0 * 360.0 + 359.0503400) * t - 0.0001603 * t2 - t3 / 300000.0) * deg_to_rad
    f_arg = (93.27191028 + (1342.0 * 360.0 + 82.0175381) * t - 0.0036825 * t2 + t3 / 327270.0) * deg_to_rad
    d_arg = (297.85036306 + (1236.0 * 360.0 + 307.1114800) * t - 0.0019142 * t2 + t3 / 189474.0) * deg_to_rad
    omega = (125.04452222 - (5.0 * 360.0 + 134.1362608) * t + 0.0020708 * t2 + t3 / 450000.0) * deg_to_rad

    dpsi_0p1mas = 0.0
    deps_0p1mas = 0.0
    for c_l, c_lp, c_f, c_d, c_om, sp0, sp1, se0, se1 in _IAU1980_NUTATION_TERMS:
        arg = c_l * l_arg + c_lp * lp_arg + c_f * f_arg + c_d * d_arg + c_om * omega
        dpsi_0p1mas += (sp0 + sp1 * t) * math.sin(arg)
        deps_0p1mas += (se0 + se1 * t) * math.cos(arg)

    dpsi = dpsi_0p1mas * 1.0e-4 * arcsec_to_rad
    deps = deps_0p1mas * 1.0e-4 * arcsec_to_rad
    eps = eps0 + deps

    # N transforms MOD -> TOD: R1(-eps) @ R3(-dpsi) @ R1(eps0)
    n_mat = _rot1(-eps) @ _rot3(-dpsi) @ _rot1(eps0)

    # Equation of the equinoxes (IAU 1994 kinematic definition)
    eq_e = (
        dpsi * math.cos(eps0)
        + 0.00264 * arcsec_to_rad * math.sin(omega)
        + 0.000063 * arcsec_to_rad * math.sin(2.0 * omega)
    )
    # r_TOD = R3(-EqE) * r_TEME -> r_J2000 = P^T @ N^T @ R3(-EqE) * r_TEME
    return p_mat.T @ n_mat.T @ _rot3(-eq_e)


def _extract_vec3(
    initial: dict[str, Any],
    *,
    km_key: str,
    m_key: str,
    alt_km_key: str | None = None,
    alt_m_key: str | None = None,
    label: str,
) -> np.ndarray:
    if initial.get(km_key) is not None:
        raw = initial[km_key]
        scale = 1.0
    elif initial.get(m_key) is not None:
        raw = initial[m_key]
        scale = 1.0e-3
    elif alt_km_key and initial.get(alt_km_key) is not None:
        raw = initial[alt_km_key]
        scale = 1.0
    elif alt_m_key and initial.get(alt_m_key) is not None:
        raw = initial[alt_m_key]
        scale = 1.0e-3
    else:
        raise ValueError(f"Missing required {label} vector (expected '{km_key}' or '{m_key}').")
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != 3:
        raise ValueError(f"{label} vector must have exactly 3 numeric elements, got {raw!r}.")
    vec = np.asarray([float(raw[0]) * scale, float(raw[1]) * scale, float(raw[2]) * scale], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{label} vector contains non-finite values: {raw!r}.")
    return vec


def _ecef_to_j2000_km(
    r_ecef_km: np.ndarray,
    v_ecef_km_s: np.ndarray,
    epoch_utc: str,
    *,
    omega_e_rad_s: float = OMEGA_EARTH_RAD_S,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Convert ECEF (ITRF93 / IAU_EARTH) state (km, km/s) to J2000 (km, km/s)."""
    try:
        from .hpop_force_model import ensure_hpop_spice_loaded, utc_to_et
        import spiceypy as spice

        ensure_hpop_spice_loaded()
        et = utc_to_et(epoch_utc)
        state_ecef = np.concatenate([r_ecef_km, v_ecef_km_s])
        frame_used = "ITRF93"
        try:
            xform = spice.sxform("ITRF93", "J2000", et)
        except Exception:
            frame_used = "IAU_EARTH"
            xform = spice.sxform("IAU_EARTH", "J2000", et)
        state_j2000 = np.asarray(xform, dtype=np.float64) @ state_ecef
        return state_j2000[:3].copy(), state_j2000[3:6].copy(), frame_used
    except Exception as exc:
        _log.debug("SPICE ECEF->J2000 sxform unavailable, falling back to GMST analytical rotation: %s", exc)
        theta = greenwich_angle_at_utc(epoch_utc)
        c, s = math.cos(theta), math.sin(theta)
        rot_t = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        omega_vec = np.asarray([0.0, 0.0, float(omega_e_rad_s)], dtype=np.float64)
        r_j2000 = rot_t @ r_ecef_km
        v_j2000 = rot_t @ v_ecef_km_s + np.cross(omega_vec, r_j2000)
        return r_j2000, v_j2000, "GMST_ANALYTICAL"


def _tle_to_j2000_km(
    line1: str,
    line2: str,
    target_epoch_utc: str | None,
) -> tuple[np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Parse TLE via SPICE ``getelm`` + ``evsgp4`` and transform TEME -> J2000."""
    from .hpop_force_model import ensure_hpop_spice_loaded, utc_to_et
    import spiceypy as spice

    ensure_hpop_spice_loaded()
    l1 = str(line1).strip()
    l2 = str(line2).strip()
    if not l1.startswith("1 ") or not l2.startswith("2 "):
        raise ValueError("Invalid TLE lines: line 1 must start with '1 ' and line 2 must start with '2 '.")
    # CSPICE getelm_c expects lineln >= max(len(line)) + 1 (buffer size including NUL terminator)
    line_len = max(len(l1), len(l2), 69) + 1
    tle_epoch_et, elems = spice.getelm(1957, line_len, [l1, l2])
    tle_epoch_iso = format_utc(spice.et2utc(float(tle_epoch_et), "ISOC", 6) + "Z", timespec="seconds")

    if target_epoch_utc:
        resolved_epoch_utc = format_utc(target_epoch_utc, timespec="seconds")
        target_et = utc_to_et(resolved_epoch_utc)
    else:
        resolved_epoch_utc = tle_epoch_iso
        target_et = float(tle_epoch_et)

    state_teme = np.asarray(spice.evsgp4(float(target_et), _WGS72_GEOPHS, elems), dtype=np.float64)
    r_teme_km = state_teme[:3]
    v_teme_km_s = state_teme[3:6]
    rot_teme_to_j2000 = teme_to_j2000_matrix(float(target_et))
    r_j2000_km = rot_teme_to_j2000 @ r_teme_km
    v_j2000_km_s = rot_teme_to_j2000 @ v_teme_km_s
    meta = {
        "tle_epoch_utc": tle_epoch_iso,
        "resolved_epoch_utc": resolved_epoch_utc,
        "propagation_from_tle_epoch_s": float(target_et - float(tle_epoch_et)),
        "frame_conversion": "TEME->J2000(IAU76_FK5)",
    }
    return r_j2000_km, v_j2000_km_s, resolved_epoch_utc, meta


def _extract_tle_lines(initial: dict[str, Any]) -> tuple[str, str]:
    l1 = initial.get("tle_line1")
    l2 = initial.get("tle_line2")
    if l1 and l2:
        return str(l1).strip(), str(l2).strip()
    tle_raw = initial.get("tle")
    if isinstance(tle_raw, (list, tuple)) and len(tle_raw) >= 2:
        lines = [str(item).strip() for item in tle_raw if str(item).strip()]
        if len(lines) >= 2:
            # Handle 3-line TLE with name line
            if lines[-2].startswith("1 ") and lines[-1].startswith("2 "):
                return lines[-2], lines[-1]
            return lines[0], lines[1]
    elif isinstance(tle_raw, str) and tle_raw.strip():
        lines = [ln.strip() for ln in tle_raw.splitlines() if ln.strip()]
        if len(lines) >= 2:
            if lines[-2].startswith("1 ") and lines[-1].startswith("2 "):
                return lines[-2], lines[-1]
            return lines[0], lines[1]
    raise ValueError("state_input_type='tle' requires 'tle_line1' and 'tle_line2' (or 'tle').")


def resolve_initial_state(
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, Any]]:
    """Resolve initial orbit state into J2000 Cartesian + normalized Keplerian dict.

    Returns ``(r_j2000_km, v_j2000_km_s, normalized_keplerian_dict, source_meta)``.
    """
    initial = config.get("initial", {})
    earth = config.get("earth", {})
    mu_km3_s2 = float(earth.get("mu_km3_s2", MU_EARTH_KM3_S2))
    re_km = float(earth.get("Re_km", R_EARTH_KM))
    omega_e = float(earth.get("omega_e_rad_s", OMEGA_EARTH_RAD_S))
    input_type = normalize_state_input_type(initial.get("state_input_type", "keplerian"))

    if input_type == "cartesian_j2000":
        epoch_utc = format_utc(str(initial.get("t0_epoch") or utc_now_iso_z()))
        r_j2000 = _extract_vec3(initial, km_key="r_km", m_key="r_m", label="J2000 position")
        v_j2000 = _extract_vec3(initial, km_key="v_km_s", m_key="v_m_s", label="J2000 velocity")
        kep = _rv_to_coe_dict(r_j2000, v_j2000, epoch_utc=epoch_utc, mu_km3_s2=mu_km3_s2, re_km=re_km)
        meta = {"state_input_type": "cartesian_j2000", "epoch_utc": epoch_utc, "frame": "J2000"}
        return r_j2000, v_j2000, kep, meta

    if input_type == "cartesian_ecef":
        epoch_utc = format_utc(str(initial.get("t0_epoch") or utc_now_iso_z()))
        r_ecef = _extract_vec3(
            initial,
            km_key="r_ecef_km",
            m_key="r_ecef_m",
            alt_km_key="r_km",
            alt_m_key="r_m",
            label="ECEF position",
        )
        v_ecef = _extract_vec3(
            initial,
            km_key="v_ecef_km_s",
            m_key="v_ecef_m_s",
            alt_km_key="v_km_s",
            alt_m_key="v_m_s",
            label="ECEF velocity",
        )
        r_j2000, v_j2000, frame_used = _ecef_to_j2000_km(r_ecef, v_ecef, epoch_utc, omega_e_rad_s=omega_e)
        kep = _rv_to_coe_dict(r_j2000, v_j2000, epoch_utc=epoch_utc, mu_km3_s2=mu_km3_s2, re_km=re_km)
        meta = {
            "state_input_type": "cartesian_ecef",
            "epoch_utc": epoch_utc,
            "source_frame": frame_used,
            "frame": "J2000",
        }
        return r_j2000, v_j2000, kep, meta

    if input_type == "tle":
        l1, l2 = _extract_tle_lines(initial)
        use_tle_epoch = bool(initial.get("use_tle_epoch", False))
        raw_t0 = initial.get("t0_epoch")
        target_epoch = None if (use_tle_epoch or raw_t0 in (None, "")) else str(raw_t0)
        r_j2000, v_j2000, resolved_epoch_utc, tle_meta = _tle_to_j2000_km(l1, l2, target_epoch)
        kep = _rv_to_coe_dict(r_j2000, v_j2000, epoch_utc=resolved_epoch_utc, mu_km3_s2=mu_km3_s2, re_km=re_km)
        meta = {"state_input_type": "tle", "epoch_utc": resolved_epoch_utc, **tle_meta}
        return r_j2000, v_j2000, kep, meta

    # Default: keplerian (with extended hp/ha, raan_deg, true_anomaly_deg support)
    epoch_utc = format_utc(str(initial.get("t0_epoch") or utc_now_iso_z()))
    if initial.get("hp_km") is not None and initial.get("ha_km") is not None:
        hp_km = float(initial["hp_km"])
        ha_km = float(initial["ha_km"])
        rp = re_km + hp_km
        ra = re_km + ha_km
        if rp <= 0.0 or ra < rp:
            raise ValueError(f"Invalid hp_km/ha_km: hp_km={hp_km}, ha_km={ha_km} (Re={re_km}).")
        a_km = 0.5 * (rp + ra)
        e = (ra - rp) / (ra + rp)
    else:
        a_km = float(initial["a_km"])
        e = float(initial["e"])
        hp_km = a_km * (1.0 - e) - re_km
        ha_km = a_km * (1.0 + e) - re_km

    inc_deg = float(initial["i_deg"])
    argp_deg = float(initial["argp_deg"])
    gmst_deg = math.degrees(greenwich_angle_at_utc(epoch_utc))

    if initial.get("raan_deg") is not None:
        raan_deg = float(initial["raan_deg"]) % 360.0
        lon_node_deg = (raan_deg - gmst_deg) % 360.0
    else:
        lon_node_deg = float(initial["lon_node_deg"])
        raan_deg = (lon_node_deg + gmst_deg) % 360.0

    if initial.get("true_anomaly_deg") is not None:
        true_anomaly_deg = float(initial["true_anomaly_deg"]) % 360.0
        mean_anomaly_deg = true_anomaly_to_mean_anomaly_deg(true_anomaly_deg, e)
    else:
        mean_anomaly_deg = float(initial["mean_anomaly_deg"])
        true_anomaly_deg = mean_anomaly_to_true_anomaly_deg(mean_anomaly_deg, e)

    r_j2000, v_j2000 = _coe_to_rv_km(
        a_km,
        e,
        math.radians(inc_deg),
        math.radians(raan_deg),
        math.radians(argp_deg),
        math.radians(mean_anomaly_deg),
        mu_km3_s2=mu_km3_s2,
    )
    kep = {
        "a_km": float(a_km),
        "e": float(e),
        "i_deg": float(inc_deg),
        "raan_deg": float(raan_deg),
        "lon_node_deg": float(lon_node_deg),
        "argp_deg": float(argp_deg),
        "mean_anomaly_deg": float(mean_anomaly_deg),
        "true_anomaly_deg": float(true_anomaly_deg),
        "hp_km": float(hp_km),
        "ha_km": float(ha_km),
    }
    meta = {"state_input_type": "keplerian", "epoch_utc": epoch_utc, "frame": "J2000"}
    return r_j2000, v_j2000, kep, meta


def resolve_initial_state_km(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return initial J2000 state ``(r_km, v_km_s)`` for any supported input format."""
    r_j2000, v_j2000, _kep, _meta = resolve_initial_state(config)
    return r_j2000, v_j2000


def normalize_initial_section(
    result: dict[str, Any],
    source_initial: dict[str, Any] | None,
) -> None:
    """Normalize ``result['initial']`` in-place for all 4 input types and backfill Keplerian fields."""
    initial = result["initial"]
    src_init = source_initial if isinstance(source_initial, dict) else {}
    input_type = normalize_state_input_type(initial.get("state_input_type", "keplerian"))
    initial["state_input_type"] = input_type
    initial["m0_kg"] = float(initial.get("m0_kg", 6515.0))

    # For TLE, if the caller did not specify t0_epoch explicitly, let TLE epoch win
    if input_type == "tle":
        has_explicit_t0 = ("t0_epoch" in src_init and src_init.get("t0_epoch") not in (None, ""))
        if not has_explicit_t0 and not initial.get("_tle_epoch_resolved"):
            initial["use_tle_epoch"] = True
            initial["t0_epoch"] = ""

    if input_type == "keplerian":
        initial["t0_epoch"] = format_utc(str(initial.get("t0_epoch") or utc_now_iso_z()))
        # Only activate optional overrides when explicitly present (not None)
        has_hp_ha = initial.get("hp_km") is not None and initial.get("ha_km") is not None
        has_raan = initial.get("raan_deg") is not None
        has_ta = initial.get("true_anomaly_deg") is not None
        if has_hp_ha or has_raan or has_ta:
            _r, _v, kep, _meta = resolve_initial_state(result)
            initial["a_km"] = kep["a_km"]
            initial["e"] = kep["e"]
            initial["i_deg"] = kep["i_deg"]
            initial["lon_node_deg"] = kep["lon_node_deg"]
            initial["argp_deg"] = kep["argp_deg"]
            initial["mean_anomaly_deg"] = kep["mean_anomaly_deg"]
            if has_hp_ha:
                initial["hp_km"] = kep["hp_km"]
                initial["ha_km"] = kep["ha_km"]
            if has_raan:
                initial["raan_deg"] = kep["raan_deg"]
            if has_ta:
                initial["true_anomaly_deg"] = kep["true_anomaly_deg"]
        else:
            for key in ("a_km", "e", "i_deg", "lon_node_deg", "argp_deg", "mean_anomaly_deg"):
                initial[key] = float(initial[key])
        return

    # Non-keplerian formats: resolve J2000 state and backfill Keplerian fields
    if input_type == "cartesian_j2000":
        initial["t0_epoch"] = format_utc(str(initial.get("t0_epoch") or utc_now_iso_z()))
        r_vec = _extract_vec3(initial, km_key="r_km", m_key="r_m", label="J2000 position")
        v_vec = _extract_vec3(initial, km_key="v_km_s", m_key="v_m_s", label="J2000 velocity")
        initial["r_km"] = [float(x) for x in r_vec]
        initial["v_km_s"] = [float(x) for x in v_vec]
    elif input_type == "cartesian_ecef":
        initial["t0_epoch"] = format_utc(str(initial.get("t0_epoch") or utc_now_iso_z()))
        r_ecef = _extract_vec3(
            initial,
            km_key="r_ecef_km",
            m_key="r_ecef_m",
            alt_km_key="r_km",
            alt_m_key="r_m",
            label="ECEF position",
        )
        v_ecef = _extract_vec3(
            initial,
            km_key="v_ecef_km_s",
            m_key="v_ecef_m_s",
            alt_km_key="v_km_s",
            alt_m_key="v_m_s",
            label="ECEF velocity",
        )
        initial["r_ecef_km"] = [float(x) for x in r_ecef]
        initial["v_ecef_km_s"] = [float(x) for x in v_ecef]
    elif input_type == "tle":
        l1, l2 = _extract_tle_lines(initial)
        initial["tle_line1"] = l1
        initial["tle_line2"] = l2

    _r, _v, kep, meta = resolve_initial_state(result)
    initial["t0_epoch"] = format_utc(str(meta["epoch_utc"]))
    if input_type == "tle":
        initial["_tle_epoch_resolved"] = True
        initial["use_tle_epoch"] = False
    initial["a_km"] = kep["a_km"]
    initial["e"] = kep["e"]
    initial["i_deg"] = kep["i_deg"]
    initial["lon_node_deg"] = kep["lon_node_deg"]
    initial["argp_deg"] = kep["argp_deg"]
    initial["mean_anomaly_deg"] = kep["mean_anomaly_deg"]
