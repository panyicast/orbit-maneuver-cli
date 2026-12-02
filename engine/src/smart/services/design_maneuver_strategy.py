"""Backward-compatible facade for the maneuver strategy calculation package.

Core implementations live under ``smart.services.maneuver_strategy``.
"""

from __future__ import annotations

from smart.services.maneuver_strategy.config import (
    config_from_orbital_elements,
    default_design_maneuver_strategy_payload,
    normalize_design_maneuver_strategy_payload,
)
from smart.services.maneuver_strategy.constants import (
    BEIJING_OFFSET,
    CONTINUOUS_THRUST_ORBIT_HISTORY_COLUMNS,
    G0_M_S2,
    J2_EARTH,
    MU_EARTH_KM3_S2,
    OMEGA_EARTH_RAD_S,
    R_EARTH_KM,
)
from smart.services.maneuver_strategy.exporters import (
    continuous_thrust_result_to_maneuver_strategy_payload,
    export_continuous_thrust_maneuver_strategy_xlsx,
    export_continuous_thrust_orbit_history_csv,
)
from smart.services.maneuver_strategy.models import (
    ContinuousThrustManeuverParameter,
    ContinuousThrustOptimizationResult,
    DesignManeuverBurn,
    DesignManeuverResult,
    continuous_thrust_result_from_payload,
    continuous_thrust_result_to_payload,
    design_maneuver_result_from_payload,
    design_maneuver_result_to_payload,
)
from smart.services.maneuver_strategy.phase_planner import plan_design_maneuver_strategy
from smart.services.maneuver_strategy.propagator import (
    initial_design_maneuver_subsatellite_longitude_deg_e,
)
from smart.services.maneuver_strategy.q_search import find_feasible_q_sequences


def optimize_continuous_thrust_model_parameters(
    result: DesignManeuverResult,
) -> ContinuousThrustOptimizationResult:
    from smart.services.design_continuous_thrust_optimizer import (
        optimize_continuous_thrust_chain_parameters,
    )

    return optimize_continuous_thrust_chain_parameters(result)


__all__ = [
    "BEIJING_OFFSET",
    "CONTINUOUS_THRUST_ORBIT_HISTORY_COLUMNS",
    "ContinuousThrustManeuverParameter",
    "ContinuousThrustOptimizationResult",
    "DesignManeuverBurn",
    "DesignManeuverResult",
    "G0_M_S2",
    "J2_EARTH",
    "MU_EARTH_KM3_S2",
    "OMEGA_EARTH_RAD_S",
    "R_EARTH_KM",
    "config_from_orbital_elements",
    "continuous_thrust_result_from_payload",
    "continuous_thrust_result_to_maneuver_strategy_payload",
    "continuous_thrust_result_to_payload",
    "default_design_maneuver_strategy_payload",
    "design_maneuver_result_from_payload",
    "design_maneuver_result_to_payload",
    "export_continuous_thrust_maneuver_strategy_xlsx",
    "export_continuous_thrust_orbit_history_csv",
    "find_feasible_q_sequences",
    "initial_design_maneuver_subsatellite_longitude_deg_e",
    "normalize_design_maneuver_strategy_payload",
    "optimize_continuous_thrust_model_parameters",
    "plan_design_maneuver_strategy",
]
