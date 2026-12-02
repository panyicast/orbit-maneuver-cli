"""Backward-compatible facade for the maneuver strategy calculation package.

Core implementations live under ``smart.services.maneuver_strategy``.
"""

from __future__ import annotations

from typing import Any, Callable

from smart.services.maneuver_strategy.config import (
    MISSION_MODE_AUTO,
    MISSION_MODE_STANDARD_4BURN,
    MISSION_MODE_STANDARD_NA,
    MISSION_MODE_SUPERSYNC_5BURN,
    MISSION_MODE_SUPERSYNC_NA1P,
    apply_mission_mode_override,
    apply_user_q_sequence_override,
    is_standard_mode,
    is_supersync_mode,
    normalize_mission_mode,
    resolve_mission_mode,
    config_from_orbital_elements,
    default_design_maneuver_strategy_payload,
    normalize_design_maneuver_strategy_payload,
    parse_q_sequence,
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
from smart.services.maneuver_strategy.constraints import (
    continuous_candidate_rank_key,
    continuous_terminal_lon_tolerance_deg,
    evaluate_continuous_hard_constraints,
    pulse_raan_eligibility_margin_deg,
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
from smart.services.maneuver_strategy.hpop_force_model import (
    DEFAULT_HPOP_CONFIG,
    hpop_accel_km_s2,
    normalize_hpop_config,
    verify_hpop_kernels,
)
from smart.services.maneuver_strategy.hpop_verifier import (
    refine_continuous_thrust_in_hpop,
    verify_continuous_thrust_in_hpop,
)
from smart.services.maneuver_strategy.contingency_replanner import (
    replan_after_burn_fault,
    replan_from_mid_mission_state,
)
from smart.services.maneuver_strategy.monte_carlo import (
    DEFAULT_MONTE_CARLO_DISPERSIONS,
    normalize_monte_carlo_dispersions,
    run_maneuver_monte_carlo,
)


def optimize_continuous_thrust_model_parameters(
    result: DesignManeuverResult,
) -> ContinuousThrustOptimizationResult:
    from smart.services.design_continuous_thrust_optimizer import (
        optimize_continuous_thrust_chain_parameters,
    )

    return optimize_continuous_thrust_chain_parameters(result)


def optimize_continuous_thrust_strategy(
    config: dict[str, Any] | None,
    *,
    q_sequence: list[int] | tuple[int, ...] | str | None = None,
    plan_result: DesignManeuverResult | None = None,
    optimize_mode: str = "auto",
    max_candidates: int | None = None,
    mission_mode: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[DesignManeuverResult, ContinuousThrustOptimizationResult]:
    from smart.services.design_continuous_thrust_optimizer import (
        optimize_continuous_thrust_strategy as _optimize_strategy,
    )

    return _optimize_strategy(
        config,
        q_sequence=q_sequence,
        plan_result=plan_result,
        optimize_mode=optimize_mode,
        max_candidates=max_candidates,
        mission_mode=mission_mode,
        progress_callback=progress_callback,
    )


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
    "MISSION_MODE_AUTO",
    "MISSION_MODE_STANDARD_4BURN",
    "MISSION_MODE_STANDARD_NA",
    "MISSION_MODE_SUPERSYNC_5BURN",
    "MISSION_MODE_SUPERSYNC_NA1P",
    "apply_mission_mode_override",
    "apply_user_q_sequence_override",
    "is_standard_mode",
    "is_supersync_mode",
    "normalize_mission_mode",
    "resolve_mission_mode",
    "config_from_orbital_elements",
    "continuous_candidate_rank_key",
    "continuous_terminal_lon_tolerance_deg",
    "continuous_thrust_result_from_payload",
    "continuous_thrust_result_to_maneuver_strategy_payload",
    "continuous_thrust_result_to_payload",
    "default_design_maneuver_strategy_payload",
    "design_maneuver_result_from_payload",
    "design_maneuver_result_to_payload",
    "evaluate_continuous_hard_constraints",
    "export_continuous_thrust_maneuver_strategy_xlsx",
    "export_continuous_thrust_orbit_history_csv",
    "find_feasible_q_sequences",
    "initial_design_maneuver_subsatellite_longitude_deg_e",
    "normalize_design_maneuver_strategy_payload",
    "optimize_continuous_thrust_model_parameters",
    "optimize_continuous_thrust_strategy",
    "parse_q_sequence",
    "plan_design_maneuver_strategy",
    "pulse_raan_eligibility_margin_deg",
    "DEFAULT_HPOP_CONFIG",
    "hpop_accel_km_s2",
    "normalize_hpop_config",
    "verify_hpop_kernels",
    "verify_continuous_thrust_in_hpop",
    "refine_continuous_thrust_in_hpop",
    "replan_after_burn_fault",
    "replan_from_mid_mission_state",
    "DEFAULT_MONTE_CARLO_DISPERSIONS",
    "normalize_monte_carlo_dispersions",
    "run_maneuver_monte_carlo",
]
