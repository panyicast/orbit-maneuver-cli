from __future__ import annotations

from datetime import timedelta

from smart.constants import (
    EARTH_FLATTENING,
    G0_M_S2,
    J2_EARTH,
    MU_EARTH_KM3_S2,
    MU_EARTH_M3_S2,
    OMEGA_EARTH_RAD_S,
    R_EARTH_KM,
    R_EARTH_M,
)

BEIJING_OFFSET = timedelta(hours=8)

CONTINUOUS_THRUST_ORBIT_HISTORY_COLUMNS = [
    "elapsed_time_s",
    "elapsed_time_min",
    "phase",
    "is_event_point",
    "semi_major_axis_m",
    "eccentricity",
    "inclination_deg",
    "raan_deg",
    "argument_of_perigee_deg",
    "true_anomaly_deg",
    "position_x_m",
    "position_y_m",
    "position_z_m",
    "velocity_x_m_s",
    "velocity_y_m_s",
    "velocity_z_m_s",
    "thrust_alpha_deg",
    "thrust_beta_deg",
    "thrust_longitude_deg",
    "thrust_latitude_deg",
    "subsatellite_longitude_deg",
    "subsatellite_latitude_deg",
    "subsatellite_altitude_m",
    "orbit_height_m",
    "mass_kg",
]

_XLSX_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_XLSX_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
