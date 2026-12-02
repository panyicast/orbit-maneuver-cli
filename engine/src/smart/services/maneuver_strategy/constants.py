from __future__ import annotations

from datetime import timedelta

BEIJING_OFFSET = timedelta(hours=8)
G0_M_S2 = 9.80665
MU_EARTH_KM3_S2 = 398600.4418
R_EARTH_KM = 6378.137
J2_EARTH = 1.08262668e-3
OMEGA_EARTH_RAD_S = 7.2921158553e-5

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
