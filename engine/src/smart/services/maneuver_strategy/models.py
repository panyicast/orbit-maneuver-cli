from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .config import normalize_design_maneuver_strategy_payload

@dataclass(frozen=True)
class DesignManeuverBurn:
    index: int
    burn_type: str
    apsis: str
    elapsed_min: float
    beijing_time: str
    longitude_deg_e: float
    delta_v_mps: float
    alpha_deg: float
    target_post_a_km: float | None
    total_burn_time_min: float
    propellant_kg: float
    post_a_km: float
    post_e: float
    post_i_deg: float
    duration_ok: bool
    longitude_ok: bool
    flight_revolution: int = 0
    position_label: str = ""
    orbit_period_min: float = 0.0
    post_mass_kg: float = 0.0
    semi_major_axis_control_km: float = 0.0
    post_raan_deg: float = 0.0
    apsis_offset_min: float = 0.0


@dataclass(frozen=True)
class DesignManeuverResult:
    config: dict[str, Any]
    summary: dict[str, Any]
    burns: list[DesignManeuverBurn]
    checks: list[dict[str, Any]]
    warnings: list[str]


@dataclass(frozen=True)
class ContinuousThrustManeuverParameter:
    maneuver_index: int
    flight_revolution: int
    position_label: str
    initial_burn_start_min: float
    initial_yaw_angle_deg: float
    burn_start_min: float
    settle_end_min: float
    cutoff_min: float
    yaw_angle_deg: float
    ignition_longitude_deg_e: float
    cutoff_longitude_deg_e: float
    delta_v_mps: float
    target_post_a_km: float
    total_burn_time_min: float
    settle_duration_min: float
    orbit_control_duration_min: float
    propellant_kg: float
    future_apogee_raise_propellant_kg: float
    future_perigee_lower_propellant_kg: float
    trim_propellant_kg: float
    objective_delta_g_kg: float
    objective_formula: str
    post_a_km: float
    post_e: float
    post_i_deg: float
    post_mass_kg: float
    duration_ok: bool
    longitude_ok: bool
    search_evaluations: int
    optimization_mode: str = ""
    post_raan_deg: float = 0.0
    apsis_offset_min: float = 0.0
    attitude_mode: str = "local_horizontal_yaw"
    inertial_thrust_unit_j2000: list[float] | None = None


@dataclass(frozen=True)
class ContinuousThrustOptimizationResult:
    parameters: list[ContinuousThrustManeuverParameter]
    total_propellant_kg: float
    objective_delta_g_kg: float
    time_step_s: float
    yaw_step_deg: float
    hard_constraint_passed: bool
    failed_constraints: list[str]
    orbit_history_rows: list[dict[str, Any]]
    burn_states: dict[int, dict[str, Any]] = field(default_factory=dict)
    selected_q_sequence: list[int] = field(default_factory=list)
    optimization_scope: str = "single_q"
    q_sequence_evaluations: list[dict[str, Any]] = field(default_factory=list)
    mission_mode: str = ""


def design_maneuver_result_to_payload(result: DesignManeuverResult) -> dict[str, Any]:
    return {
        "config": normalize_design_maneuver_strategy_payload(result.config),
        "summary": dict(result.summary),
        "burns": [asdict(burn) for burn in result.burns],
        "checks": [dict(check) for check in result.checks],
        "warnings": list(result.warnings),
    }


def design_maneuver_result_from_payload(payload: dict[str, Any] | None) -> DesignManeuverResult:
    if not isinstance(payload, dict):
        raise ValueError("Invalid design maneuver result payload.")
    burns_payload = payload.get("burns", [])
    checks_payload = payload.get("checks", [])
    warnings_payload = payload.get("warnings", [])
    if not isinstance(burns_payload, list):
        raise ValueError("Invalid design maneuver result payload: 'burns' must be a list.")
    if not isinstance(checks_payload, list):
        raise ValueError("Invalid design maneuver result payload: 'checks' must be a list.")
    if not isinstance(warnings_payload, list):
        raise ValueError("Invalid design maneuver result payload: 'warnings' must be a list.")
    return DesignManeuverResult(
        config=normalize_design_maneuver_strategy_payload(payload.get("config")),
        summary=dict(payload.get("summary", {})) if isinstance(payload.get("summary", {}), dict) else {},
        burns=[DesignManeuverBurn(**dict(item)) for item in burns_payload if isinstance(item, dict)],
        checks=[dict(item) for item in checks_payload if isinstance(item, dict)],
        warnings=[str(item) for item in warnings_payload],
    )


def continuous_thrust_result_to_payload(result: ContinuousThrustOptimizationResult) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "version": 1,
        "parameters": [asdict(parameter) for parameter in result.parameters],
        "total_propellant_kg": float(result.total_propellant_kg),
        "objective_delta_g_kg": float(result.objective_delta_g_kg),
        "time_step_s": float(result.time_step_s),
        "yaw_step_deg": float(result.yaw_step_deg),
        "hard_constraint_passed": bool(result.hard_constraint_passed),
        "failed_constraints": list(result.failed_constraints),
        "selected_q_sequence": [int(v) for v in result.selected_q_sequence],
        "optimization_scope": str(result.optimization_scope or "single_q"),
        "q_sequence_evaluations": [dict(item) for item in result.q_sequence_evaluations],
        "mission_mode": str(result.mission_mode or ""),
    }
    if result.burn_states:
        serialized_states: dict[str, dict[str, Any]] = {}
        for idx, state_info in sorted(result.burn_states.items()):
            serialized_states[str(int(idx))] = {
                "r_start": [float(v) for v in state_info["r_start"]],
                "v_start": [float(v) for v in state_info["v_start"]],
                "mass_start": float(state_info["mass_start"]),
                "r_mid": [float(v) for v in state_info["r_mid"]],
                "v_mid": [float(v) for v in state_info["v_mid"]],
                "mid_s": float(state_info["mid_s"]),
                "r_cutoff": [float(v) for v in state_info["r_cutoff"]],
                "v_cutoff": [float(v) for v in state_info["v_cutoff"]],
                "mass_cutoff": float(state_info["mass_cutoff"]),
            }
        payload["burn_states"] = serialized_states
    return payload


def continuous_thrust_result_from_payload(payload: dict[str, Any] | None) -> ContinuousThrustOptimizationResult:
    if not isinstance(payload, dict):
        raise ValueError("Invalid continuous thrust result payload.")
    parameters_payload = payload.get("parameters", [])
    failed_constraints_payload = payload.get("failed_constraints", [])
    if not isinstance(parameters_payload, list):
        raise ValueError("Invalid continuous thrust result payload: 'parameters' must be a list.")
    if not isinstance(failed_constraints_payload, list):
        raise ValueError("Invalid continuous thrust result payload: 'failed_constraints' must be a list.")
    raw_burn_states = payload.get("burn_states")
    burn_states: dict[int, dict[str, Any]] = {}
    if isinstance(raw_burn_states, dict):
        for raw_key, raw_val in raw_burn_states.items():
            if not isinstance(raw_val, dict):
                continue
            try:
                idx = int(raw_key)
            except (TypeError, ValueError):
                continue
            burn_states[idx] = {
                "r_start": [float(v) for v in raw_val["r_start"]],
                "v_start": [float(v) for v in raw_val["v_start"]],
                "mass_start": float(raw_val["mass_start"]),
                "r_mid": [float(v) for v in raw_val["r_mid"]],
                "v_mid": [float(v) for v in raw_val["v_mid"]],
                "mid_s": float(raw_val["mid_s"]),
                "r_cutoff": [float(v) for v in raw_val["r_cutoff"]],
                "v_cutoff": [float(v) for v in raw_val["v_cutoff"]],
                "mass_cutoff": float(raw_val["mass_cutoff"]),
            }
    raw_selected_q = payload.get("selected_q_sequence", [])
    selected_q = (
        [int(v) for v in raw_selected_q]
        if isinstance(raw_selected_q, (list, tuple))
        else []
    )
    raw_q_evals = payload.get("q_sequence_evaluations", [])
    q_evals = (
        [dict(item) for item in raw_q_evals if isinstance(item, dict)]
        if isinstance(raw_q_evals, list)
        else []
    )
    parsed_params: list[ContinuousThrustManeuverParameter] = []
    for item in parameters_payload:
        if not isinstance(item, dict):
            continue
        d = dict(item)
        if d.get("inertial_thrust_unit_j2000") is not None:
            raw_u = d["inertial_thrust_unit_j2000"]
            if isinstance(raw_u, (list, tuple)) and len(raw_u) == 3:
                d["inertial_thrust_unit_j2000"] = [float(raw_u[0]), float(raw_u[1]), float(raw_u[2])]
            else:
                d["inertial_thrust_unit_j2000"] = None
        parsed_params.append(ContinuousThrustManeuverParameter(**d))
    return ContinuousThrustOptimizationResult(
        parameters=parsed_params,
        total_propellant_kg=float(payload.get("total_propellant_kg", 0.0)),
        objective_delta_g_kg=float(payload.get("objective_delta_g_kg", 0.0)),
        time_step_s=float(payload.get("time_step_s", 0.0)),
        yaw_step_deg=float(payload.get("yaw_step_deg", 0.0)),
        hard_constraint_passed=bool(payload.get("hard_constraint_passed", False)),
        failed_constraints=[str(item) for item in failed_constraints_payload],
        orbit_history_rows=[],
        burn_states=burn_states,
        selected_q_sequence=selected_q,
        optimization_scope=str(payload.get("optimization_scope") or "single_q"),
        q_sequence_evaluations=q_evals,
        mission_mode=str(payload.get("mission_mode") or ""),
    )
