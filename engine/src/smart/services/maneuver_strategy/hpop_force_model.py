"""High-Precision Orbit Propagator (HPOP) force model in pure NumPy + SPICE.

Faithfully mirrors the STK simpleHPOP / lowthrust_webui ``force_model.py`` specification:
  1. EGM2008 4pi-normalized spherical-harmonic Earth gravity (default 8x8, up to 12x12)
     via singularity-free Pines/Helmholtz Cartesian recursion in ITRF93 -> J2000;
  2. Sun + Moon third-body perturbations via SPICE ``de440s.bsp``;
  3. Cannonball Solar Radiation Pressure (SRP) with Earth & Moon cylindrical shadow;
  4. Optional co-rotating exponential atmospheric drag below 2000 km (off by default).

Zero dependency on ``pyshtools`` (Python 3.8 / Win7 / PyInstaller compatible), and uses
``smart.services.spice_service`` for Chinese-path-safe SPICE kernel loading.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np

from smart.services.earth_orientation import format_utc, parse_utc
from smart.services.spice_service import (
    SpiceKernelManager,
    default_local_kernel_roots,
    spice_safe_path,
)
from .constants import (
    MU_EARTH_KM3_S2,
    MU_EARTH_M3_S2,
    OMEGA_EARTH_RAD_S,
    R_EARTH_KM,
    R_EARTH_M,
)
from .egm2008_coeffs import EGM2008_MAX_DEGREE, get_egm2008_cs

# ---------------------------------------------------------------------------
# Physical constants (Earth constants imported from .constants single source)
# ---------------------------------------------------------------------------
R_MOON_M = 1737400.0
R_SUN_M = 695508000.0
AU_M = 149597870700.0
S0_W_M2 = 1365.077876072655
C_LIGHT_M_S = 299792458.0
P_SRP_PA = S0_W_M2 / C_LIGHT_M_S
GM_SUN_M3_S2 = 1.327122e20
GM_MOON_M3_S2 = 4.9028003055554e12

DEFAULT_HPOP_CONFIG: dict[str, Any] = {
    "enabled": False,
    "gravity_lmax": 8,
    "third_body_enabled": True,
    "srp_enabled": True,
    "srp_shadow_enabled": True,
    "srp_area_m2": 20.0,
    "srp_cr": 1.0,
    "drag_enabled": False,
    "drag_area_m2": 20.0,
    "drag_cd": 2.2,
    "body_cache_step_s": 300.0,
    "coast_rtol": 1.0e-10,
    "coast_atol": 1.0e-11,
}

_REQUIRED_KERNEL_FILES = (
    "naif0012.tls",
    "de440s.bsp",
    "pck00011.tpc",
    "earth_latest_high_prec.bpc",
    "earth_assoc_itrf93.tf",
)

_SPICE_SUN_ID = 10
_SPICE_MOON_ID = 301
_SPICE_EARTH_ID = 399

_HPOP_SPICE_LOADED = False
_HPOP_KERNEL_DIR: Path | None = None
_SPICE_MOD: Any = None
_ROT_CACHE_STEP_S = 600.0
_ROT_BUCKET_CACHE_MAXSIZE = 8192
_BODY_GEOMETRY_CACHE_MAXSIZE = 16384
_PINES_TABLES_CACHE: dict[
    int,
    tuple[
        tuple[tuple[float, ...], ...],
        tuple[tuple[float, ...], ...],
        tuple[float, ...],
        tuple[float, ...],
        tuple[tuple[float, ...], ...],
        tuple[tuple[float, ...], ...],
    ],
] = {}
_PINES_FAST_FN_CACHE: dict[int, Any] = {}


def normalize_hpop_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    merged = dict(DEFAULT_HPOP_CONFIG)
    merged.update(src)
    merged["enabled"] = bool(merged.get("enabled", False))
    merged["gravity_lmax"] = max(0, min(EGM2008_MAX_DEGREE, int(merged.get("gravity_lmax", 8))))
    merged["third_body_enabled"] = bool(merged.get("third_body_enabled", True))
    merged["srp_enabled"] = bool(merged.get("srp_enabled", True))
    merged["srp_shadow_enabled"] = bool(merged.get("srp_shadow_enabled", True))
    merged["srp_area_m2"] = max(0.0, float(merged.get("srp_area_m2", 20.0)))
    merged["srp_cr"] = max(0.0, float(merged.get("srp_cr", 1.0)))
    merged["drag_enabled"] = bool(merged.get("drag_enabled", False))
    merged["drag_area_m2"] = max(0.0, float(merged.get("drag_area_m2", 20.0)))
    merged["drag_cd"] = max(0.0, float(merged.get("drag_cd", 2.2)))
    merged["body_cache_step_s"] = max(0.0, float(merged.get("body_cache_step_s", 300.0)))
    merged["coast_rtol"] = max(1.0e-13, float(merged.get("coast_rtol", 1.0e-10)))
    merged["coast_atol"] = max(1.0e-14, float(merged.get("coast_atol", 1.0e-11)))
    return merged


def _find_kernel_dir() -> Path | None:
    for root in default_local_kernel_roots():
        if root.is_dir() and all((root / name).is_file() for name in _REQUIRED_KERNEL_FILES):
            return root
    return None


def verify_hpop_kernels() -> Path:
    """Verify all 5 required SPICE kernels are available and return their directory."""
    kdir = _find_kernel_dir()
    if kdir is not None:
        return kdir
    checked = [str(r) for r in default_local_kernel_roots()]
    raise FileNotFoundError(
        "HPOP 动力学模型需要完整的 5 个 SPICE 内核文件"
        f"（{', '.join(_REQUIRED_KERNEL_FILES)}），未在搜索路径中找到: {checked}"
    )


def ensure_hpop_spice_loaded() -> Path:
    """Idempotently load required SPICE kernels using Chinese-path-safe paths."""
    global _HPOP_SPICE_LOADED, _HPOP_KERNEL_DIR, _SPICE_MOD
    if _HPOP_SPICE_LOADED and _HPOP_KERNEL_DIR is not None and _SPICE_MOD is not None:
        return _HPOP_KERNEL_DIR
    kdir = verify_hpop_kernels()
    import spiceypy as spice

    for name in _REQUIRED_KERNEL_FILES:
        spice.furnsh(spice_safe_path(kdir / name))
    gm_kernel = kdir / "gm_de440.tpc"
    if gm_kernel.is_file():
        spice.furnsh(spice_safe_path(gm_kernel))
    _SPICE_MOD = spice
    _HPOP_SPICE_LOADED = True
    _HPOP_KERNEL_DIR = kdir
    return kdir


def utc_to_et(epoch_utc: str) -> float:
    """Convert an ISO-8601 UTC timestamp string to SPICE Ephemeris Time (TDB seconds past J2000)."""
    ensure_hpop_spice_loaded()
    import spiceypy as spice

    iso = format_utc(parse_utc(epoch_utc), timespec="microseconds")
    if iso.endswith("Z"):
        iso = iso[:-1]
    return float(spice.str2et(iso))


def _get_pines_tables(
    lmax: int,
) -> tuple[
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
]:
    cached = _PINES_TABLES_CACHE.get(lmax)
    if cached is not None:
        return cached
    c_mat, s_mat = get_egm2008_cs(lmax)
    n = lmax + 1
    diag_f = [0.0] * n
    sub_f = [0.0] * n
    a_lm = [[0.0] * n for _ in range(n)]
    b_lm = [[0.0] * n for _ in range(n)]
    for l in range(1, n):
        sub_f[l] = math.sqrt(2.0 * l + 1.0)
        if l == 1:
            diag_f[l] = math.sqrt(3.0)
        else:
            diag_f[l] = math.sqrt((2.0 * l + 1.0) / (2.0 * l))
        for m in range(0, l - 1):
            denom = float((l - m) * (l + m))
            a_lm[l][m] = math.sqrt((2.0 * l - 1.0) * (2.0 * l + 1.0) / denom)
            b_lm[l][m] = math.sqrt(
                (2.0 * l + 1.0) * (l + m - 1.0) * (l - m - 1.0) / ((2.0 * l - 3.0) * denom)
            )
    tables = (
        tuple(tuple(float(v) for v in row) for row in c_mat),
        tuple(tuple(float(v) for v in row) for row in s_mat),
        tuple(diag_f),
        tuple(sub_f),
        tuple(tuple(row) for row in a_lm),
        tuple(tuple(row) for row in b_lm),
    )
    _PINES_TABLES_CACHE[lmax] = tables
    return tables


def _get_unrolled_pines_fn(lmax: int) -> Any:
    """Build and cache a loop-free, zero-allocation local-scalar Pines evaluator for ``lmax``.

    Mathematically identical (bit-for-bit 0.0 error) to ``_egm2008_accel_itrf_tuple`` while
    eliminating Python loop/list overhead (~2.1x faster on CPython 3.8).
    """
    cached = _PINES_FAST_FN_CACHE.get(lmax)
    if cached is not None:
        return cached
    c_rows, s_rows, diag_f, sub_f, a_rows, b_rows = _get_pines_tables(lmax)
    lines = [
        "def _pines_unrolled(x, y, z, mu_m3_s2, r_earth_m, _sqrt=math.sqrt):",
        "    r2 = x * x + y * y + z * z",
        "    r = _sqrt(r2)",
        "    inv_r = 1.0 / r",
        "    s = x * inv_r",
        "    t = y * inv_r",
        "    u = z * inv_r",
        "    rho = r_earth_m * inv_r",
        "    rm0 = 1.0",
        "    im0 = 0.0",
    ]
    for m in range(1, lmax + 1):
        lines.append(f"    rm{m} = s * rm{m-1} - t * im{m-1}")
        lines.append(f"    im{m} = s * im{m-1} + t * rm{m-1}")
    lines.append("    a0_0 = 1.0")
    lines.append("    g1 = 0.0")
    lines.append("    g2 = 0.0")
    lines.append("    g3 = 0.0")
    lines.append(f"    g4 = {c_rows[0][0]!r}")
    lines.append("    rho_pow = 1.0")
    for l in range(1, lmax + 1):
        lines.append("    rho_pow *= rho")
        lines.append(f"    a{l}_{l} = {diag_f[l]!r} * a{l-1}_{l-1}")
        lines.append(f"    a{l}_{l-1} = {sub_f[l]!r} * u * a{l-1}_{l-1}")
        lines.append(f"    ap{l}_{l-1} = {sub_f[l]!r} * a{l-1}_{l-1}")
        for m in range(0, l - 1):
            alm = a_rows[l][m]
            blm = b_rows[l][m]
            lines.append(f"    a{l}_{m} = {alm!r} * u * a{l-1}_{m} - {blm!r} * a{l-2}_{m}")
            if l - 2 == m:
                lines.append(f"    ap{l}_{m} = {alm!r} * (a{l-1}_{m} + u * ap{l-1}_{m})")
            else:
                lines.append(f"    ap{l}_{m} = {alm!r} * (a{l-1}_{m} + u * ap{l-1}_{m}) - {blm!r} * ap{l-2}_{m}")
        if l >= 2:
            c0 = c_rows[l][0]
            lines.append("    sg1 = 0.0")
            lines.append("    sg2 = 0.0")
            lines.append(f"    sg3 = ap{l}_0 * {c0!r}")
            lines.append(f"    sg4 = ({float(l+1)!r} * a{l}_0 + u * ap{l}_0) * {c0!r}")
            for m in range(1, l + 1):
                clm = c_rows[l][m]
                slm = s_rows[l][m]
                if clm == 0.0 and slm == 0.0:
                    continue
                lines.append(f"    d = {clm!r} * rm{m} + {slm!r} * im{m}")
                lines.append(f"    e = {clm!r} * rm{m-1} + {slm!r} * im{m-1}")
                lines.append(f"    f = {slm!r} * rm{m-1} - {clm!r} * im{m-1}")
                lines.append(f"    ma = {float(m)!r} * a{l}_{m}")
                lines.append("    sg1 += ma * e")
                lines.append("    sg2 += ma * f")
                if m < l:
                    lines.append(f"    sg3 += ap{l}_{m} * d")
                    lines.append(f"    sg4 += ({float(l+m+1)!r} * a{l}_{m} + u * ap{l}_{m}) * d")
                else:
                    lines.append(f"    sg4 += {float(l+m+1)!r} * a{l}_{m} * d")
            lines.append("    g1 += rho_pow * sg1")
            lines.append("    g2 += rho_pow * sg2")
            lines.append("    g3 += rho_pow * sg3")
            lines.append("    g4 += rho_pow * sg4")
    lines.append("    scale = mu_m3_s2 / r2")
    lines.append("    return scale * (g1 - s * g4), scale * (g2 - t * g4), scale * (g3 - u * g4)")
    ns: dict[str, Any] = {"math": math}
    exec("\n".join(lines), ns)
    fn = ns["_pines_unrolled"]
    _PINES_FAST_FN_CACHE[lmax] = fn
    return fn


def _egm2008_accel_itrf_tuple(
    x: float,
    y: float,
    z: float,
    lmax: int,
    mu_m3_s2: float,
    r_earth_m: float,
) -> tuple[float, float, float]:
    fn = _PINES_FAST_FN_CACHE.get(lmax)
    if fn is None:
        fn = _get_unrolled_pines_fn(lmax)
    return fn(x, y, z, mu_m3_s2, r_earth_m)


def _egm2008_accel_itrf_tuple_loop(
    x: float,
    y: float,
    z: float,
    lmax: int,
    mu_m3_s2: float,
    r_earth_m: float,
) -> tuple[float, float, float]:
    r2 = x * x + y * y + z * z
    r = math.sqrt(r2)
    inv_r = 1.0 / r
    s = x * inv_r
    t = y * inv_r
    u = z * inv_r
    rho = r_earth_m * inv_r

    c_rows, s_rows, diag_f, sub_f, a_rows, b_rows = _get_pines_tables(lmax)
    n = lmax + 1

    rm = [0.0] * n
    im = [0.0] * n
    rm[0] = 1.0
    for m in range(1, n):
        rm_prev = rm[m - 1]
        im_prev = im[m - 1]
        rm[m] = s * rm_prev - t * im_prev
        im[m] = s * im_prev + t * rm_prev

    a_prev2 = [0.0] * n
    a_prev1 = [0.0] * n
    ap_prev2 = [0.0] * n
    ap_prev1 = [0.0] * n
    a_prev1[0] = 1.0

    g1 = 0.0
    g2 = 0.0
    g3 = 0.0
    g4 = c_rows[0][0]

    rho_pow = 1.0
    for l in range(1, n):
        rho_pow *= rho
        a_cur = [0.0] * n
        ap_cur = [0.0] * n

        a_prev_lm1 = a_prev1[l - 1]
        a_cur[l] = diag_f[l] * a_prev_lm1
        sf = sub_f[l]
        a_cur[l - 1] = sf * u * a_prev_lm1
        ap_cur[l - 1] = sf * a_prev_lm1

        a_row = a_rows[l]
        b_row = b_rows[l]
        for m in range(0, l - 1):
            alm = a_row[m]
            blm = b_row[m]
            ap1 = a_prev1[m]
            a_cur[m] = alm * u * ap1 - blm * a_prev2[m]
            ap_cur[m] = alm * (ap1 + u * ap_prev1[m]) - blm * ap_prev2[m]

        if l >= 2:
            c_row = c_rows[l]
            s_row = s_rows[l]
            d0 = c_row[0]
            sum_g1 = 0.0
            sum_g2 = 0.0
            sum_g3 = ap_cur[0] * d0
            sum_g4 = ((l + 1) * a_cur[0] + u * ap_cur[0]) * d0

            lp1 = l + 1
            for m in range(1, lp1):
                clm = c_row[m]
                slm = s_row[m]
                rm_m = rm[m]
                im_m = im[m]
                rm_m1 = rm[m - 1]
                im_m1 = im[m - 1]
                d_lm = clm * rm_m + slm * im_m
                e_lm = clm * rm_m1 + slm * im_m1
                f_lm = slm * rm_m1 - clm * im_m1
                a_val = a_cur[m]
                ap_val = ap_cur[m]
                ma = m * a_val
                sum_g1 += ma * e_lm
                sum_g2 += ma * f_lm
                sum_g3 += ap_val * d_lm
                sum_g4 += ((lp1 + m) * a_val + u * ap_val) * d_lm

            g1 += rho_pow * sum_g1
            g2 += rho_pow * sum_g2
            g3 += rho_pow * sum_g3
            g4 += rho_pow * sum_g4

        a_prev2, a_prev1 = a_prev1, a_cur
        ap_prev2, ap_prev1 = ap_prev1, ap_cur

    scale = mu_m3_s2 / r2
    return (
        scale * (g1 - s * g4),
        scale * (g2 - t * g4),
        scale * (g3 - u * g4),
    )


def egm2008_accel_itrf_m_s2(
    r_itrf_m: np.ndarray,
    *,
    lmax: int = 8,
    mu_m3_s2: float = MU_EARTH_M3_S2,
    r_earth_m: float = R_EARTH_M,
) -> np.ndarray:
    """Compute singularity-free EGM2008 gravitational acceleration in ITRF93 (m/s^2).

    Uses Pines (1973) normalized Helmholtz polynomial recursion, matching
    ``pyshtools.gravmag.MakeGravGridPoint`` to machine precision (< 1e-13 m/s^2).
    """
    ax, ay, az = _egm2008_accel_itrf_tuple(
        float(r_itrf_m[0]),
        float(r_itrf_m[1]),
        float(r_itrf_m[2]),
        int(lmax),
        float(mu_m3_s2),
        float(r_earth_m),
    )
    return np.array([ax, ay, az], dtype=np.float64)


def _compute_third_body_geom_at_et(
    sample_et: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float]:
    if _SPICE_MOD is None:
        ensure_hpop_spice_loaded()
    spice = _SPICE_MOD

    r_sun_km, _ = spice.spkez(_SPICE_SUN_ID, sample_et, "J2000", "NONE", _SPICE_EARTH_ID)
    r_moon_km, _ = spice.spkez(_SPICE_MOON_ID, sample_et, "J2000", "NONE", _SPICE_EARTH_ID)
    sx, sy, sz = float(r_sun_km[0]) * 1000.0, float(r_sun_km[1]) * 1000.0, float(r_sun_km[2]) * 1000.0
    mx, my, mz = float(r_moon_km[0]) * 1000.0, float(r_moon_km[1]) * 1000.0, float(r_moon_km[2]) * 1000.0

    rs2 = sx * sx + sy * sy + sz * sz
    rs = math.sqrt(rs2)
    inv_rs3 = 1.0 / (rs2 * rs) if rs > 1.0 else 0.0
    inv_rs = 1.0 / rs if rs > 1.0e-6 else 0.0
    shx, shy, shz = sx * inv_rs, sy * inv_rs, sz * inv_rs

    rm2 = mx * mx + my * my + mz * mz
    rm_mag = math.sqrt(rm2)
    inv_rm3 = 1.0 / (rm2 * rm_mag) if rm_mag > 1.0 else 0.0

    smx, smy, smz = sx - mx, sy - my, sz - mz
    d_sm = math.sqrt(smx * smx + smy * smy + smz * smz)
    inv_sm = 1.0 / d_sm if d_sm > 1.0e-6 else 0.0
    mhx, mhy, mhz = smx * inv_sm, smy * inv_sm, smz * inv_sm

    return (sx, sy, sz, inv_rs3, shx, shy, shz, mx, my, mz, inv_rm3, mhx, mhy, mhz)


@lru_cache(maxsize=_BODY_GEOMETRY_CACHE_MAXSIZE)
def _cached_body_geometry_bucket(
    step_int: int,
    bucket: int,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float]:
    sample_et = (bucket + 0.5) * float(step_int)
    return _compute_third_body_geom_at_et(sample_et)


def _third_body_geom_tuple(
    epoch_et: float,
    body_cache_step_s: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float]:
    """Return cached (sx, sy, sz, inv_rs3, shx, shy, shz, mx, my, mz, inv_rm3, mhx, mhy, mhz) in meters."""
    step_int = int(round(body_cache_step_s))
    if step_int > 0:
        bucket = int(math.floor(epoch_et / float(step_int)))
        return _cached_body_geometry_bucket(step_int, bucket)
    return _compute_third_body_geom_at_et(epoch_et)


def active_earth_fixed_frame_at_et(epoch_et: float) -> str:
    """Return the Earth-fixed frame used by SPICE at ``epoch_et`` ('ITRF93' or 'IAU_EARTH')."""
    if _SPICE_MOD is None:
        ensure_hpop_spice_loaded()
    spice = _SPICE_MOD
    try:
        spice.pxform("J2000", "ITRF93", float(epoch_et))
        return "ITRF93"
    except Exception:
        return "IAU_EARTH"


@lru_cache(maxsize=_ROT_BUCKET_CACHE_MAXSIZE)
def _cached_rot_bucket(
    bucket: int,
) -> tuple[float, float, tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    if _SPICE_MOD is None:
        ensure_hpop_spice_loaded()
    spice = _SPICE_MOD
    et_mid = (bucket + 0.5) * _ROT_CACHE_STEP_S
    try:
        sx = spice.sxform("J2000", "ITRF93", et_mid)
    except Exception:
        # Outside binary high-precision PCK (earth_latest_high_prec.bpc) coverage:
        # gracefully fall back to pck00011.tpc IAU_EARTH (~<0.0002 deg polar-motion diff).
        sx = spice.sxform("J2000", "IAU_EARTH", et_mid)
    r0 = sx[:3, :3]
    dr0 = sx[3:, :3]
    om = dr0 @ r0.T
    om = 0.5 * (om - om.T)
    wx, wy, wz = float(om[2, 1]), float(om[0, 2]), float(om[1, 0])
    w = math.sqrt(wx * wx + wy * wy + wz * wz)
    if w > 1.0e-15:
        k_mat = om / w
        k2 = k_mat @ k_mat
        a_mat = (np.eye(3) + k2) @ r0
        b_mat = k_mat @ r0
        c_mat = -k2 @ r0
    else:
        a_mat = r0
        b_mat = np.zeros((3, 3), dtype=np.float64)
        c_mat = np.zeros((3, 3), dtype=np.float64)
    return (
        et_mid,
        w,
        tuple(float(v) for v in a_mat.ravel()),
        tuple(float(v) for v in b_mat.ravel()),
        tuple(float(v) for v in c_mat.ravel()),
    )


def j2000_to_itrf93_rot_tuple(
    epoch_et: float,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Fast J2000->ITRF93 3x3 rotation matrix via 600s-bucketed SPICE sxform + exact Rodrigues expansion.

    Matches direct ``spice.pxform("J2000", "ITRF93", et)`` to ~1e-11 rad (~0.5 mm at GEO)
    while avoiding per-step ctypes overhead.
    """
    bucket = int(math.floor(epoch_et / _ROT_CACHE_STEP_S))
    et_mid, w, a, b, c = _cached_rot_bucket(bucket)
    th = w * (epoch_et - et_mid)
    st = math.sin(th)
    ct = math.cos(th)
    return (
        a[0] + st * b[0] + ct * c[0],
        a[1] + st * b[1] + ct * c[1],
        a[2] + st * b[2] + ct * c[2],
        a[3] + st * b[3] + ct * c[3],
        a[4] + st * b[4] + ct * c[4],
        a[5] + st * b[5] + ct * c[5],
        a[6] + st * b[6] + ct * c[6],
        a[7] + st * b[7] + ct * c[7],
        a[8] + st * b[8] + ct * c[8],
    )


def hpop_accel_km_s2_fast(
    rx_km: float,
    ry_km: float,
    rz_km: float,
    vx_km_s: float,
    vy_km_s: float,
    vz_km_s: float,
    epoch_et: float,
    *,
    mass_kg: float,
    lmax: int = 8,
    third_body_enabled: bool = True,
    srp_enabled: bool = True,
    srp_shadow_enabled: bool = True,
    srp_area_m2: float = 20.0,
    srp_cr: float = 1.0,
    drag_enabled: bool = False,
    drag_area_m2: float = 20.0,
    drag_cd: float = 2.2,
    body_cache_step_s: float = 300.0,
    mu_m3_s2: float = MU_EARTH_M3_S2,
    r_earth_m: float = R_EARTH_M,
) -> tuple[float, float, float]:
    """Allocation-minimal HPOP acceleration in J2000/ICRF (km/s^2)."""
    rx = rx_km * 1000.0
    ry = ry_km * 1000.0
    rz = rz_km * 1000.0

    r00, r01, r02, r10, r11, r12, r20, r21, r22 = j2000_to_itrf93_rot_tuple(epoch_et)

    ix = r00 * rx + r01 * ry + r02 * rz
    iy = r10 * rx + r11 * ry + r12 * rz
    iz = r20 * rx + r21 * ry + r22 * rz

    gix, giy, giz = _egm2008_accel_itrf_tuple(ix, iy, iz, lmax, mu_m3_s2, r_earth_m)

    ax = r00 * gix + r10 * giy + r20 * giz
    ay = r01 * gix + r11 * giy + r21 * giz
    az = r02 * gix + r12 * giy + r22 * giz

    if third_body_enabled or srp_enabled:
        sx, sy, sz, inv_rs3, shx, shy, shz, mx, my, mz, inv_rm3, mhx, mhy, mhz = _third_body_geom_tuple(
            epoch_et, body_cache_step_s
        )
        dsx = sx - rx
        dsy = sy - ry
        dsz = sz - rz
        if third_body_enabled:
            ds2 = dsx * dsx + dsy * dsy + dsz * dsz
            inv_ds3 = 1.0 / (ds2 * math.sqrt(ds2))
            ax += GM_SUN_M3_S2 * (dsx * inv_ds3 - sx * inv_rs3)
            ay += GM_SUN_M3_S2 * (dsy * inv_ds3 - sy * inv_rs3)
            az += GM_SUN_M3_S2 * (dsz * inv_ds3 - sz * inv_rs3)

            dmx = mx - rx
            dmy = my - ry
            dmz = mz - rz
            dm2 = dmx * dmx + dmy * dmy + dmz * dmz
            inv_dm3 = 1.0 / (dm2 * math.sqrt(dm2))
            ax += GM_MOON_M3_S2 * (dmx * inv_dm3 - mx * inv_rm3)
            ay += GM_MOON_M3_S2 * (dmy * inv_dm3 - my * inv_rm3)
            az += GM_MOON_M3_S2 * (dmz * inv_dm3 - mz * inv_rm3)

        if srp_enabled and srp_area_m2 > 0.0 and srp_cr > 0.0:
            shadowed = False
            if srp_shadow_enabled:
                proj = rx * shx + ry * shy + rz * shz
                if proj < 0.0:
                    px = rx - proj * shx
                    py = ry - proj * shy
                    pz = rz - proj * shz
                    if (px * px + py * py + pz * pz) < (R_EARTH_M * R_EARTH_M):
                        shadowed = True
                if not shadowed:
                    qmx = rx - mx
                    qmy = ry - my
                    qmz = rz - mz
                    proj_m = qmx * mhx + qmy * mhy + qmz * mhz
                    if proj_m < 0.0:
                        px = qmx - proj_m * mhx
                        py = qmy - proj_m * mhy
                        pz = qmz - proj_m * mhz
                        if (px * px + py * py + pz * pz) < (R_MOON_M * R_MOON_M):
                            shadowed = True
            if not shadowed:
                d_sun = math.sqrt(dsx * dsx + dsy * dsy + dsz * dsz)
                if d_sun > 1.0:
                    p_srp = P_SRP_PA * (AU_M / d_sun) ** 2
                    k_srp = srp_cr * (srp_area_m2 / (mass_kg if mass_kg > 1.0 else 1.0)) * p_srp / d_sun
                    ax -= k_srp * dsx
                    ay -= k_srp * dsy
                    az -= k_srp * dsz

    if drag_enabled and drag_area_m2 > 0.0 and drag_cd > 0.0:
        rmag = math.sqrt(rx * rx + ry * ry + rz * rz)
        alt = rmag - r_earth_m
        if alt < 2000.0e3:
            rho = 1.225 * math.exp(-(alt if alt > 0.0 else 0.0) / 8500.0)
            v_rel_x = vx_km_s * 1000.0 + OMEGA_EARTH_RAD_S * ry
            v_rel_y = vy_km_s * 1000.0 - OMEGA_EARTH_RAD_S * rx
            v_rel_z = vz_km_s * 1000.0
            v_rel_mag = math.sqrt(v_rel_x * v_rel_x + v_rel_y * v_rel_y + v_rel_z * v_rel_z)
            if v_rel_mag > 1.0e-9:
                coeff = -0.5 * drag_cd * (drag_area_m2 / (mass_kg if mass_kg > 1.0 else 1.0)) * rho * v_rel_mag
                ax += coeff * v_rel_x
                ay += coeff * v_rel_y
                az += coeff * v_rel_z

    return ax * 1.0e-3, ay * 1.0e-3, az * 1.0e-3


def hpop_accel_m_s2(
    r_icrf_m: np.ndarray,
    v_icrf_m_s: np.ndarray,
    epoch_et: float,
    *,
    mass_kg: float = 2000.0,
    lmax: int = 8,
    third_body_enabled: bool = True,
    srp_enabled: bool = True,
    srp_shadow_enabled: bool = True,
    srp_area_m2: float = 20.0,
    srp_cr: float = 1.0,
    drag_enabled: bool = False,
    drag_area_m2: float = 20.0,
    drag_cd: float = 2.2,
    body_cache_step_s: float = 300.0,
    mu_m3_s2: float = MU_EARTH_M3_S2,
    r_earth_m: float = R_EARTH_M,
) -> np.ndarray:
    """Full HPOP acceleration in J2000/ICRF (m/s^2)."""
    ax_km, ay_km, az_km = hpop_accel_km_s2_fast(
        float(r_icrf_m[0]) * 1.0e-3,
        float(r_icrf_m[1]) * 1.0e-3,
        float(r_icrf_m[2]) * 1.0e-3,
        float(v_icrf_m_s[0]) * 1.0e-3,
        float(v_icrf_m_s[1]) * 1.0e-3,
        float(v_icrf_m_s[2]) * 1.0e-3,
        float(epoch_et),
        mass_kg=float(mass_kg),
        lmax=int(lmax),
        third_body_enabled=bool(third_body_enabled),
        srp_enabled=bool(srp_enabled),
        srp_shadow_enabled=bool(srp_shadow_enabled),
        srp_area_m2=float(srp_area_m2),
        srp_cr=float(srp_cr),
        drag_enabled=bool(drag_enabled),
        drag_area_m2=float(drag_area_m2),
        drag_cd=float(drag_cd),
        body_cache_step_s=float(body_cache_step_s),
        mu_m3_s2=float(mu_m3_s2),
        r_earth_m=float(r_earth_m),
    )
    return np.array([ax_km * 1000.0, ay_km * 1000.0, az_km * 1000.0], dtype=np.float64)


def hpop_accel_km_s2(
    r_icrf_km: np.ndarray,
    v_icrf_km_s: np.ndarray,
    epoch_et: float,
    *,
    mass_kg: float,
    hpop_cfg: dict[str, Any] | None = None,
    mu_km3_s2: float = MU_EARTH_KM3_S2,
    r_earth_km: float = R_EARTH_KM,
) -> np.ndarray:
    """Convenience wrapper returning full HPOP acceleration in J2000/ICRF (km/s^2)."""
    cfg = normalize_hpop_config(hpop_cfg)
    ax, ay, az = hpop_accel_km_s2_fast(
        float(r_icrf_km[0]),
        float(r_icrf_km[1]),
        float(r_icrf_km[2]),
        float(v_icrf_km_s[0]),
        float(v_icrf_km_s[1]),
        float(v_icrf_km_s[2]),
        float(epoch_et),
        mass_kg=float(mass_kg),
        lmax=int(cfg["gravity_lmax"]),
        third_body_enabled=bool(cfg["third_body_enabled"]),
        srp_enabled=bool(cfg["srp_enabled"]),
        srp_shadow_enabled=bool(cfg["srp_shadow_enabled"]),
        srp_area_m2=float(cfg["srp_area_m2"]),
        srp_cr=float(cfg["srp_cr"]),
        drag_enabled=bool(cfg["drag_enabled"]),
        drag_area_m2=float(cfg["drag_area_m2"]),
        drag_cd=float(cfg["drag_cd"]),
        body_cache_step_s=float(cfg["body_cache_step_s"]),
        mu_m3_s2=float(mu_km3_s2) * 1.0e9,
        r_earth_m=float(r_earth_km) * 1000.0,
    )
    return np.array([ax, ay, az], dtype=np.float64)
