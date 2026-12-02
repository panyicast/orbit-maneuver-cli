"""Thin mission-mode router for continuous-thrust optimization.

Routes to:
- ``supersync_continuous_optimizer`` for 5-burn supersynchronous (4A+1P) mode
- ``standard_continuous_optimizer`` for 4-burn standard transfer (4A) mode

Preserves all existing public signatures and backward-compatible imports.
"""

from __future__ import annotations

from typing import Any, Callable

from smart.services.maneuver_strategy.config import (
    MISSION_MODE_STANDARD_4BURN,
    apply_mission_mode_override,
    normalize_design_maneuver_strategy_payload,
    resolve_mission_mode,
)
from smart.services.maneuver_strategy.ct_common import (  # noqa: F401
    _append_history,
    _best_from_grid,
    _continuous_raan_violation_and_signed,
    _continuous_terminal_lon_tolerance_deg,
    _evaluate_apogee_candidate,
    _failed_constraints,
    _final_candidate,
    _grid_values,
    _parameter_from_candidate,
    _plan_result_from_q_entry,
    _summarize_q_evaluation,
    run_global_q_competition,
)
from smart.services.maneuver_strategy.models import (
    ContinuousThrustOptimizationResult,
    DesignManeuverResult,
)
from smart.services.maneuver_strategy.standard_continuous_optimizer import (
    optimize_standard_4burn_continuous_chain,
    optimize_standard_4burn_continuous_strategy,
)
from smart.services.maneuver_strategy.supersync_continuous_optimizer import (  # noqa: F401
    FALLBACK_APOGEE_Q_SEQUENCE,
    MV5_LOCKED_MAX_ECCENTRICITY,
    MV5_NEAR_PERIGEE_START_WINDOW_MIN,
    TAIL_FULL_REFINEMENT_CANDIDATES,
    optimize_supersync_5burn_continuous_chain,
    optimize_supersync_5burn_continuous_strategy,
)


def optimize_continuous_thrust_chain_parameters(
    result: DesignManeuverResult,
    *,
    include_orbit_history: bool = True,
    final_step_override_s: float | None = None,
    optimization_scope: str = "single_q",
    mission_mode: str | None = None,
) -> ContinuousThrustOptimizationResult:
    resolved_mode = resolve_mission_mode(result.config, mission_mode=mission_mode)
    if resolved_mode == MISSION_MODE_STANDARD_4BURN or len(result.burns) == 4:
        return optimize_standard_4burn_continuous_chain(
            result,
            include_orbit_history=include_orbit_history,
            final_step_override_s=final_step_override_s,
            optimization_scope=optimization_scope,
        )
    return optimize_supersync_5burn_continuous_chain(
        result,
        include_orbit_history=include_orbit_history,
        final_step_override_s=final_step_override_s,
        optimization_scope=optimization_scope,
    )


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
    base_cfg = (
        normalize_design_maneuver_strategy_payload(config)
        if config is not None
        else normalize_design_maneuver_strategy_payload(plan_result.config if plan_result is not None else {})
    )
    cfg = apply_mission_mode_override(base_cfg, mission_mode)
    resolved_mode = resolve_mission_mode(cfg, mission_mode=mission_mode)
    if resolved_mode == MISSION_MODE_STANDARD_4BURN:
        return optimize_standard_4burn_continuous_strategy(
            cfg,
            q_sequence=q_sequence,
            plan_result=plan_result,
            optimize_mode=optimize_mode,
            max_candidates=max_candidates,
            progress_callback=progress_callback,
        )
    return optimize_supersync_5burn_continuous_strategy(
        cfg,
        q_sequence=q_sequence,
        plan_result=plan_result,
        optimize_mode=optimize_mode,
        max_candidates=max_candidates,
        progress_callback=progress_callback,
    )
