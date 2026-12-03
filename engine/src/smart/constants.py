"""Shared WGS-84 and Earth physical constants (single source of truth)."""

from __future__ import annotations

G0_M_S2 = 9.80665
MU_EARTH_KM3_S2 = 398600.4418
MU_EARTH_M3_S2 = MU_EARTH_KM3_S2 * 1.0e9
R_EARTH_KM = 6378.137
R_EARTH_M = R_EARTH_KM * 1000.0
EARTH_FLATTENING = 1.0 / 298.257223563
J2_EARTH = 1.08262668e-3
OMEGA_EARTH_RAD_S = 7.2921158553e-5
