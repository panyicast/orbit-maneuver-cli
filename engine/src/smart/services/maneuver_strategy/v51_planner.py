"""Backward-compatible re-export facade for V5.1 supersync pulse planner and shared helpers."""

from __future__ import annotations

from .pulse_common import (
    _v51_q_aa_candidates,
    _v51_validate_fixed_rp,
    _v51_variable_bounds,
    _v51_rp_from_x,
    _v51_template_points,
    _v51_burn_lon_grid,
    _v51_phase_chain_rp_for_step,
    _v51_front_alpha_bounds,
    _v51_apogee_to_rp_i,
    _v51_apogee_to_rp_i_failure_message,
    _v51_next_apsis_cached,
    _v51_optimize_front_alpha,
    _v51_alpha_refinement_bounds,
    _v51_apogee_to_fixed_a_i,
    _v51_feasibility_violations,
    _v51_is_feasible,
    _v51_rank_record,
    _v51_hard_objective,
    _v51_use_template_only_fast_path,
    _v51_unique_record_summaries,
    _v51_build_feasible_q_sequences,
)
from .supersync_pulse_planner import (
    _plan_v51_hard_constrained,
    _v51_phase_chain_template_points,
    _v51_phase_chain_q_score,
    _v51_terminal_perigee_burn,
    _v51_simulate_candidate,
    _v51_simulate_fixed_post_a_alpha_candidate,
    _v51_refine_yaw_fixed_post_a,
    _v51_refine_last_variable_from_best_template,
    _v51_optimize_single_burn_off_apsis,
    _v51_optimize_sequence,
    _v51_scan_feasible_q_sequences,
    plan_supersync_5burn_pulse,
)
