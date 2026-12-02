"""Shared pulse-planning primitives used by both supersync (4A+1P) and standard (4A) planners."""

from __future__ import annotations

import copy
from dataclasses import asdict
import math
from datetime import timedelta
from itertools import product
from typing import Any

import numpy as np

try:
    from scipy.optimize import minimize, minimize_scalar
except Exception:  # pragma: no cover - optional runtime fallback
    minimize = None
    minimize_scalar = None

from .constants import BEIJING_OFFSET
from .config import (
    _burn_longitude_window,
    _first_post_a_control_km,
    _has_per_burn_longitude_window,
    _linear_range_excess,
    _number_pair,
    _per_burn_apsis_offset_min,
    _terminal_raan_constraint,
    _terminal_raan_delta_constraint,
)
from .constraints import pulse_raan_eligibility_margin_deg
from .models import DesignManeuverBurn, DesignManeuverResult
from .propagator import _alpha_from_local_horizontal_vector, _build_checks, _burn_time_for_delta_v, _cached_t0_and_gmst, _find_initial_burn_event, _in_window, _initial_raan_deg, _initial_state_km, _local_horizontal_basis, _local_horizontal_direction, _longitude_deg, _next_apsis, _next_apsis_numerical_j2_with_harvest, _orbit_period_min, _propagate_state_to_elapsed, _require_j2_enabled, _rv_to_coe, _solve_dv_for_target_a, _uniform_spread, _v51_state_fingerprint, _window_distance, _wrap180



def _v51_q_aa_candidates(config: dict[str, Any], front_count: int) -> list[tuple[int, ...]]:
    hard_cfg = config["hard_constraint_planner"]
    q_user = list(hard_cfg.get("q_AA_user", []))
    if str(config["apsis"].get("pattern_mode", "auto")) == "user" and len(q_user) == front_count:
        return [tuple(q_user)]
    if front_count <= 0:
        return [tuple()]
    q_limit = max(1, int(config["apsis"]["q_AA_default"]))
    values = tuple(range(1, q_limit + 1))
    total_combos = len(values) ** front_count
    if total_combos <= 48:
        return [tuple(int(item) for item in candidate) for candidate in product(values, repeat=front_count)]
    # Cap combinatorial growth for N >= 6 (front_count >= 4): prioritize balanced & non-increasing q sequences
    selected: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for base in range(min(q_limit, 3), 0, -1):
        cand = tuple([base] * front_count)
        if cand not in seen:
            seen.add(cand)
            selected.append(cand)
    # Non-increasing sequences + single-step variations around 2 and 1
    for candidate in product(values, repeat=front_count):
        if all(candidate[i] >= candidate[i + 1] for i in range(front_count - 1)):
            if candidate not in seen:
                seen.add(candidate)
                selected.append(candidate)
    # Also include low-order variations (1s and 2s)
    for candidate in product(values[: min(2, len(values))], repeat=front_count):
        if candidate not in seen:
            seen.add(candidate)
            selected.append(candidate)
        if len(selected) >= 36:
            break
    return selected[:36]


def _v51_validate_fixed_rp(config: dict[str, Any], fixed_rp: dict[int, float], front_count: int) -> None:
    rp0 = float(config["initial"]["a_km"]) * (1.0 - float(config["initial"]["e"]))
    target_rp = float(config["target"]["a_km"]) * (1.0 - float(config["target"]["e"]))
    previous = rp0
    for index in range(1, front_count + 1):
        if index not in fixed_rp:
            continue
        value = fixed_rp[index]
        if not (rp0 + 1.0 < value < target_rp - 1.0):
            raise RuntimeError(f"固定第 {index} 次控后近地点高度超出可行范围。")
        if value <= previous + 1.0e-6:
            raise RuntimeError("固定控后近地点高度必须单调增加。")
        previous = value


def _v51_variable_bounds(
    config: dict[str, Any],
    front_count: int,
    fixed_rp: dict[int, float],
) -> list[tuple[float, float]]:
    rp0 = float(config["initial"]["a_km"]) * (1.0 - float(config["initial"]["e"]))
    target_rp = float(config["target"]["a_km"]) * (1.0 - float(config["target"]["e"]))
    bounds: list[tuple[float, float]] = []
    for index in range(1, front_count + 1):
        if index in fixed_rp:
            continue
        low = rp0 + 50.0
        for previous in range(1, index):
            if previous in fixed_rp:
                low = max(low, fixed_rp[previous] + 50.0)
        high = target_rp - 50.0
        for following in range(index + 1, front_count + 1):
            if following in fixed_rp:
                high = min(high, fixed_rp[following] - 50.0)
                break
        if low >= high:
            raise RuntimeError(f"第 {index} 次控后近地点高度无可行搜索区间。")
        bounds.append((low, high))
    return bounds


def _v51_rp_from_x(
    config: dict[str, Any],
    front_count: int,
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    x_values: list[float],
) -> list[float]:
    if len(variable_indices) != len(x_values):
        raise RuntimeError("V5.1 高度变量维度不匹配。")
    rp0 = float(config["initial"]["a_km"]) * (1.0 - float(config["initial"]["e"]))
    target_rp = float(config["target"]["a_km"]) * (1.0 - float(config["target"]["e"]))
    by_index = dict(fixed_rp)
    for index, value in zip(variable_indices, x_values):
        by_index[index] = float(value)
    result: list[float] = []
    previous = rp0 + 50.0
    for index in range(1, front_count + 1):
        raw = by_index[index]
        low = max(previous + 50.0, rp0 + 50.0)
        high = target_rp - 50.0
        value = raw if index in fixed_rp else min(max(raw, low), high)
        if index in fixed_rp and not (low - 50.0 <= value <= high + 50.0):
            raise RuntimeError("固定控后近地点高度破坏单调约束。")
        result.append(value)
        previous = value
    return result


def _v51_template_points(
    config: dict[str, Any],
    front_count: int,
    fixed_rp: dict[int, float],
) -> list[np.ndarray]:
    variable_indices = [index for index in range(1, front_count + 1) if index not in fixed_rp]
    if not variable_indices:
        return [np.asarray([], dtype=float)]
    rp0 = float(config["initial"]["a_km"]) * (1.0 - float(config["initial"]["e"]))
    target_rp = float(config["target"]["a_km"]) * (1.0 - float(config["target"]["e"]))
    templates: list[list[float]] = []
    if front_count == 3:
        for fractions in ((0.08, 0.22, 0.48), (0.105, 0.229, 0.491), (0.16, 0.33, 0.58)):
            templates.append([rp0 + (target_rp - rp0) * fraction for fraction in fractions])
    else:
        # Piecewise-anchor equal-burn-duration (vis-viva) rp schedule respecting fixed_rp anchors
        mu = float(config["earth"]["mu_km3_s2"])
        ra0 = float(config["initial"]["a_km"]) * (1.0 + float(config["initial"]["e"]))
        ra_eff = max(ra0, target_rp + 1.0)

        def _v_at_rp(rp_val: float) -> float:
            return math.sqrt(max(1.0e-9, mu * (2.0 / ra_eff - 2.0 / (ra_eff + rp_val))))

        n_ap = front_count + 1
        anchors: list[tuple[int, float]] = [(0, rp0)]
        for k_fix in sorted(fixed_rp):
            if 1 <= k_fix <= front_count:
                anchors.append((k_fix, float(fixed_rp[k_fix])))
        anchors.append((n_ap, target_rp))

        for exp_w in (1.15, 1.0, 1.3):
            rp_eq = [0.0] * front_count
            valid_eq = True
            for seg_i in range(len(anchors) - 1):
                i_lo, rp_lo = anchors[seg_i]
                i_hi, rp_hi = anchors[seg_i + 1]
                if 1 <= i_lo <= front_count:
                    rp_eq[i_lo - 1] = rp_lo
                v_lo = _v_at_rp(rp_lo)
                v_hi = _v_at_rp(rp_hi)
                span_steps = max(1, i_hi - i_lo)
                for step_k in range(1, span_steps):
                    idx_burn = i_lo + step_k
                    if not (1 <= idx_burn <= front_count):
                        continue
                    frac_v = (step_k / float(span_steps)) ** exp_w
                    vk = v_lo + frac_v * (v_hi - v_lo)
                    denom = 2.0 / ra_eff - (vk * vk) / mu
                    if denom <= 1.0e-12:
                        valid_eq = False
                        break
                    rpk = 2.0 / denom - ra_eff
                    rp_eq[idx_burn - 1] = max(rp_lo + 100.0, min(rp_hi - 100.0, rpk))
                if not valid_eq:
                    break
            if valid_eq and all(v > 0.0 for v in rp_eq):
                templates.append(rp_eq)
    for power in (0.85, 1.0, 1.35, 1.5, 2.0):
        templates.append([rp0 + (target_rp - rp0) * ((j + 1) / max(front_count + 1, 1)) ** power for j in range(front_count)])
    starts: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    limit = int(config["hard_constraint_planner"]["max_local_starts_per_sequence"])
    for template in templates:
        full = list(template)
        for index, value in fixed_rp.items():
            full[index - 1] = value
        try:
            rp_full = _v51_rp_from_x(config, front_count, fixed_rp, variable_indices, [full[index - 1] for index in variable_indices])
        except Exception:
            # Candidate templates can fall outside hard bounds; skip them without per-candidate log spam.
            continue
        x = np.asarray([rp_full[index - 1] for index in variable_indices], dtype=float)
        key = tuple(round(float(value), 1) for value in x)
        if key not in seen:
            starts.append(x)
            seen.add(key)
        if len(starts) >= limit:
            break
    return starts or [np.asarray([(low + high) * 0.5 for low, high in _v51_variable_bounds(config, front_count, fixed_rp)], dtype=float)]


def _v51_burn_lon_grid(config: dict[str, Any], burn_index: int, count: int = 25) -> list[float]:
    if _has_per_burn_longitude_window(config, burn_index):
        win = _burn_longitude_window(config, burn_index, kind="planning")
        if float(win[1]) - float(win[0]) >= 360.0 - 1.0e-9:
            return [float(value) for value in np.linspace(0.0, 360.0, count, endpoint=False)]
        start = float(win[0]) % 360.0
        end = float(win[1]) % 360.0
        if start <= end:
            return [float(value) for value in np.linspace(start, end, count)]
        span = (end - start) % 360.0
        return [float((start + span * frac) % 360.0) for frac in np.linspace(0.0, 1.0, count)]
    planning_low, planning_high = _number_pair(config["longitude"]["planning_window_degE"], [45.0, 175.0])
    if planning_high - planning_low >= 360.0 - 1.0e-9:
        return [float(value) for value in np.linspace(0.0, 360.0, count, endpoint=False)]
    finite_low, finite_high = _number_pair(config["longitude"]["finite_margin_window_degE"], [50.0, 170.0])
    return [min(max(float(value), planning_low), planning_high) for value in np.linspace(finite_low, finite_high, count)]


def _v51_phase_chain_rp_for_step(
    config: dict[str, Any],
    lon_from_deg: float,
    lon_to_deg: float,
    q: int,
    apogee_radius_km: float,
    *,
    preferred_rp_km: float | None = None,
) -> float | None:
    if q <= 0:
        return None
    earth_rot_deg_per_min = math.degrees(float(config["earth"]["omega_e_rad_s"]) * 60.0)
    lon_delta = (float(lon_from_deg) - float(lon_to_deg)) % 360.0
    rp0 = float(config["initial"]["a_km"]) * (1.0 - float(config["initial"]["e"]))
    target_rp = float(config["target"]["a_km"]) * (1.0 - float(config["target"]["e"]))
    best: float | None = None
    for wrap in range(0, 5):
        period_min = (lon_delta + 360.0 * wrap) / (earth_rot_deg_per_min * float(q))
        if period_min <= 0.0:
            continue
        a_km = (float(config["earth"]["mu_km3_s2"]) * (period_min * 60.0 / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
        rp_km = 2.0 * a_km - apogee_radius_km
        if rp0 + 1.0 < rp_km < target_rp - 1.0:
            if best is None:
                best = rp_km
            elif preferred_rp_km is not None:
                if abs(rp_km - preferred_rp_km) < abs(best - preferred_rp_km):
                    best = rp_km
            elif rp_km < best:
                best = rp_km
    return best


def _v51_front_alpha_bounds(config: dict[str, Any]) -> tuple[float, float]:
    low, high = _number_pair(config["alpha"]["front_bounds_deg"], [-20.0, 40.0])
    low, high = min(low, high), max(low, high)
    initial_i = float(config["initial"]["i_deg"])
    target_i = float(config["target"]["i_deg"])
    if initial_i > target_i:
        low = max(0.0, low)
    elif initial_i < target_i:
        high = min(0.0, high)
    if low > high:
        low = high = 0.0
    return low, high


def _v51_apogee_to_rp_i(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    rp_target_km: float,
    i_target_deg: float,
    *,
    allow_min_i_clamp: bool = False,
) -> dict[str, Any] | None:
    radius = float(np.linalg.norm(r))
    if rp_target_km >= radius:
        return None
    r_hat = r / radius
    east, _north, south = _local_horizontal_basis(r)
    cos_delta = math.sqrt(max(0.0, 1.0 - float(r_hat[2]) ** 2))
    if cos_delta <= 1.0e-12:
        return None
    cos_beta = math.cos(math.radians(i_target_deg)) / cos_delta
    if not allow_min_i_clamp and abs(cos_beta) > 1.0 + 1.0e-12:
        return None
    cos_beta = float(np.clip(cos_beta, -1.0, 1.0))
    beta_abs = math.acos(cos_beta)
    post_a = 0.5 * (radius + rp_target_km)
    v_required = math.sqrt(float(config["earth"]["mu_km3_s2"]) * (2.0 / radius - 1.0 / post_a))
    low, high = _v51_front_alpha_bounds(config)
    candidates: list[dict[str, Any]] = []
    for beta in (beta_abs, -beta_abs):
        v_plus = v_required * (math.cos(beta) * east + math.sin(beta) * south)
        dv_vec = v_plus - v
        dv_mps = float(np.linalg.norm(dv_vec) * 1000.0)
        alpha_deg = _alpha_from_local_horizontal_vector(r, dv_vec)
        if low - 1.0e-9 <= alpha_deg <= high + 1.0e-9:
            candidates.append({"dv_mps": dv_mps, "alpha_deg": alpha_deg, "v_plus": v_plus, "post_a_km": post_a})
    return min(candidates, key=lambda item: item["dv_mps"]) if candidates else None


def _v51_apogee_to_rp_i_failure_message(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    rp_target_km: float,
    i_target_deg: float,
) -> str:
    radius = float(np.linalg.norm(r))
    if not math.isfinite(radius) or radius <= 0.0:
        return "首个远地点参考解失败：点火点半径无效，无法一次完成目标近地点与倾角。"
    if rp_target_km >= radius:
        return (
            "首个远地点参考解失败：目标近地点半径 "
            f"{rp_target_km:.3f} km 不小于当前远地点半径 {radius:.3f} km，"
            "无法构造从该远地点降近地点的参考椭圆。"
        )
    r_hat = r / radius
    latitude_deg = math.degrees(math.asin(float(np.clip(r_hat[2], -1.0, 1.0))))
    min_i_deg = abs(latitude_deg)
    cos_delta = math.sqrt(max(0.0, 1.0 - float(r_hat[2]) ** 2))
    if cos_delta <= 1.0e-12:
        return (
            "首个远地点参考解失败：点火点接近地心极区，局部水平参考方向退化，"
            "无法一次完成目标近地点与倾角。"
        )
    cos_beta = math.cos(math.radians(i_target_deg)) / cos_delta
    if abs(cos_beta) > 1.0 + 1.0e-12:
        return (
            "首个远地点参考解失败：目标倾角 "
            f"{i_target_deg:.3f} deg 低于该点几何允许下限 {min_i_deg:.3f} deg"
            f"（点火点地心纬度约 {latitude_deg:.3f} deg），"
            "无法在此远地点一次完成目标近地点与倾角；请提高目标倾角，"
            "或改用多次降倾角/其它点火点方案。"
        )

    beta_abs = math.acos(float(np.clip(cos_beta, -1.0, 1.0)))
    post_a = 0.5 * (radius + rp_target_km)
    v_required = math.sqrt(float(config["earth"]["mu_km3_s2"]) * (2.0 / radius - 1.0 / post_a))
    east, _north, south = _local_horizontal_basis(r)
    low, high = _v51_front_alpha_bounds(config)
    candidate_alpha: list[float] = []
    for beta in (beta_abs, -beta_abs):
        v_plus = v_required * (math.cos(beta) * east + math.sin(beta) * south)
        candidate_alpha.append(_alpha_from_local_horizontal_vector(r, v_plus - v))
    alpha_text = ", ".join(f"{value:.3f}" for value in candidate_alpha)
    return (
        "首个远地点参考解失败：几何解存在，但所需偏航角 "
        f"{alpha_text} deg 超出前段允许范围 [{low:.3f}, {high:.3f}] deg；"
        "请调整目标倾角、偏航角边界或改用多次降倾角方案。"
    )


def _v51_next_apsis_cached(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    apsis: str,
    index: int,
    cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None,
) -> tuple[float, np.ndarray, np.ndarray]:
    if cache is None:
        return _next_apsis(config, r, v, elapsed_s, apsis, index)
    r_key, v_key = _v51_state_fingerprint(r, v)
    key = (round(float(elapsed_s), 3), r_key, v_key, apsis.upper(), int(index))
    cached = cache.get(key)
    if cached is not None:
        cached_elapsed, cached_r, cached_v = cached
        return cached_elapsed, cached_r.copy(), cached_v.copy()
    if bool(config.get("_q_sequence_search_two_body", False)):
        next_elapsed, next_r, next_v = _next_apsis(config, r, v, elapsed_s, apsis, index)
        cache[key] = (float(next_elapsed), np.asarray(next_r, dtype=float).copy(), np.asarray(next_v, dtype=float).copy())
        return next_elapsed, next_r, next_v
    _require_j2_enabled(config)
    return _next_apsis_numerical_j2_with_harvest(
        config,
        r,
        v,
        elapsed_s,
        apsis,
        index,
        apsis_cache=cache,
    )


def _v51_optimize_front_alpha(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    elapsed_s: float,
    rp_target_km: float,
    q_next: int,
    burn_index: int,
    cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], float, int, int], tuple[float, float]],
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> tuple[float, float]:
    r_key, v_key = _v51_state_fingerprint(r, v)
    key = (
        round(float(elapsed_s), 3),
        r_key,
        v_key,
        round(float(rp_target_km), 3),
        int(q_next),
        int(burn_index),
    )
    if key in cache:
        return cache[key]
    radius = float(np.linalg.norm(r))
    target_a = 0.5 * (radius + rp_target_km)
    low, high = _v51_front_alpha_bounds(config)
    planning_window = _burn_longitude_window(config, int(burn_index) + 1, kind="planning")
    eval_cache: dict[float, float] = {}

    def objective(alpha_deg: float) -> float:
        alpha_key = round(float(alpha_deg), 6)
        if alpha_key in eval_cache:
            return eval_cache[alpha_key]
        dv_mps = _solve_dv_for_target_a(r, v, alpha_deg, target_a)
        if dv_mps is None:
            value = 1.0e15
        else:
            r_after = r.copy()
            v_after = v + (dv_mps / 1000.0) * _local_horizontal_direction(r, alpha_deg)
            next_elapsed, next_r, next_v = _v51_next_apsis_cached(
                config,
                r_after,
                v_after,
                elapsed_s,
                "A",
                int(q_next),
                apsis_cache,
            )
            rem = _v51_apogee_to_rp_i(
                config,
                next_r,
                next_v,
                float(config["target"]["a_km"]),
                float(config["target"]["i_deg"]),
                allow_min_i_clamp=True,
            )
            window_excess = _window_distance(_longitude_deg(config, next_r, next_elapsed), planning_window)
            value = dv_mps + (float(rem["dv_mps"]) if rem else 1.0e7) + 1000.0 * window_excess * window_excess
        eval_cache[alpha_key] = float(value)
        return float(value)

    template = config["alpha"].get("initial_template_deg", [])
    seed = float(template[int(burn_index) - 1]) if isinstance(template, list) and len(template) >= int(burn_index) else 0.5 * (low + high)
    delta_i_total = abs(float(config["initial"]["i_deg"]) - float(config["target"]["i_deg"]))
    if delta_i_total > 12.0 or float(config["target"]["i_deg"]) <= 0.5:
        # Smooth multi-burn inclination sharing seed (avoids greedy 40-deg spike on MV1)
        balanced_seed = min(24.0, max(12.0, 1.3 * delta_i_total))
        seed = max(seed, balanced_seed)
    values = [seed - 5.0, seed, seed + 5.0]
    if bool(config.get("_expanded_front_alpha_search", False)):
        values.extend(float(value) for value in np.arange(low, high + 2.5, 5.0))
        values.extend((low, high))
    grid = np.asarray([min(max(float(value), low), high) for value in values], dtype=float)
    grid = np.unique(np.round(grid, decimals=9))
    best_alpha = min(((objective(float(alpha)), float(alpha)) for alpha in grid), key=lambda item: item[0])[1]
    dv_star = _solve_dv_for_target_a(r, v, best_alpha, target_a)
    if dv_star is None:
        raise RuntimeError("远地点 alpha 优化后无法反解 Δv。")
    cache[key] = (float(dv_star), float(best_alpha))
    return cache[key]


def _v51_alpha_refinement_bounds(config: dict[str, Any], burns: list[DesignManeuverBurn]) -> list[tuple[float, float]]:
    front_low, front_high = _v51_front_alpha_bounds(config)
    bounds: list[tuple[float, float]] = []
    for burn in burns:
        if burn.burn_type == "front":
            bounds.append((float(front_low), float(front_high)))
    return bounds


def _v51_apogee_to_fixed_a_i(
    config: dict[str, Any],
    r: np.ndarray,
    v: np.ndarray,
    target_a_km: float,
    i_target_deg: float,
    *,
    allow_min_i_clamp: bool = False,
) -> dict[str, Any] | None:
    radius = float(np.linalg.norm(r))
    target_a_km = float(target_a_km)
    if not math.isfinite(radius) or radius <= 0.0 or target_a_km <= 0.0:
        return None
    r_hat = r / radius
    east, _north, south = _local_horizontal_basis(r)
    cos_delta = math.sqrt(max(0.0, 1.0 - float(r_hat[2]) ** 2))
    if cos_delta <= 1.0e-12:
        return None
    cos_beta = math.cos(math.radians(i_target_deg)) / cos_delta
    if not allow_min_i_clamp and abs(cos_beta) > 1.0 + 1.0e-12:
        return None
    cos_beta = float(np.clip(cos_beta, -1.0, 1.0))
    beta_abs = math.acos(cos_beta)
    speed_sq = float(config["earth"]["mu_km3_s2"]) * (2.0 / radius - 1.0 / target_a_km)
    if speed_sq <= 0.0:
        return None
    v_required = math.sqrt(speed_sq)
    low, high = _number_pair(config["alpha"]["tail_apogee_bounds_deg"], [-20.0, 40.0])
    low, high = min(low, high), max(low, high)
    candidates: list[dict[str, Any]] = []
    for beta in (beta_abs, -beta_abs):
        v_plus = v_required * (math.cos(beta) * east + math.sin(beta) * south)
        dv_vec = v_plus - v
        dv_mps = float(np.linalg.norm(dv_vec) * 1000.0)
        alpha_deg = _alpha_from_local_horizontal_vector(r, dv_vec)
        if low - 1.0e-9 <= alpha_deg <= high + 1.0e-9:
            candidates.append({"dv_mps": dv_mps, "alpha_deg": alpha_deg, "v_plus": v_plus})
    return min(candidates, key=lambda item: item["dv_mps"]) if candidates else None


def _v51_feasibility_violations(config: dict[str, Any], rec: dict[str, Any]) -> dict[str, float]:
    if not rec.get("success"):
        return {"invalid": 1.0}
    hard_cfg = config["hard_constraint_planner"]
    terminal = rec["terminal"]
    tolerance = config["terminal_tolerance"]
    raan_enabled, _raan_window = _terminal_raan_constraint(config)
    raan_delta_enabled, _raan_delta_window = _terminal_raan_delta_constraint(config)
    return {
        "invalid": 0.0,
        "raw_window_excess_deg": max(0.0, float(terminal["max_raw_window_excess_deg"])) if hard_cfg["hard_raw_window"] else 0.0,
        "planning_window_excess_deg": max(0.0, float(terminal["max_planning_window_excess_deg"])) if hard_cfg["hard_planning_window"] else 0.0,
        "duration_excess_min": max(0.0, float(terminal["max_total_burn_min"]) - float(config["burn_limit"]["max_total_burn_time_min"])),
        "terminal_lon_excess_deg": max(0.0, abs(float(terminal["lon_error_deg"])) - float(tolerance["lon_deg"])),
        "terminal_a_excess_km": max(0.0, abs(float(terminal["a_error_km"])) - float(tolerance["a_km"])),
        "terminal_e_excess": max(0.0, abs(float(terminal["e_error"])) - float(tolerance["e"])),
        "terminal_i_excess_deg": max(0.0, abs(float(terminal["i_error_deg"])) - float(tolerance["i_deg"])),
        "terminal_raan_excess_deg": max(0.0, float(terminal.get("raan_excess_deg", 0.0))) if raan_enabled else 0.0,
        "terminal_raan_delta_excess_deg": max(0.0, float(terminal.get("raan_delta_excess_deg", 0.0))) if raan_delta_enabled else 0.0,
    }


def _v51_is_feasible(
    config: dict[str, Any],
    rec: dict[str, Any],
    *,
    ignore_terminal_i: bool = False,
    ignore_raan: bool = False,
    raan_margin_deg: float = 0.0,
) -> bool:
    violations = _v51_feasibility_violations(config, rec)
    if ignore_terminal_i or ignore_raan or raan_margin_deg > 0.0:
        violations = dict(violations)
        if ignore_terminal_i:
            violations["terminal_i_excess_deg"] = 0.0
        if ignore_raan:
            violations["terminal_raan_excess_deg"] = 0.0
            violations["terminal_raan_delta_excess_deg"] = 0.0
        elif raan_margin_deg > 0.0:
            margin = float(raan_margin_deg)
            violations["terminal_raan_excess_deg"] = max(
                0.0, float(violations.get("terminal_raan_excess_deg", 0.0)) - margin
            )
            violations["terminal_raan_delta_excess_deg"] = max(
                0.0, float(violations.get("terminal_raan_delta_excess_deg", 0.0)) - margin
            )
    return all(value <= 1.0e-9 for value in violations.values())


def _v51_rank_record(config: dict[str, Any], rec: dict[str, Any]) -> tuple[float, ...]:
    if not rec.get("success"):
        return (1.0, 1.0e99, 1.0e99, 1.0e99)
    violations = _v51_feasibility_violations(config, rec)
    violation_sum = sum(value * value for value in violations.values())
    terminal = rec["terminal"]
    return (
        0.0 if _v51_is_feasible(config, rec) else 1.0,
        violation_sum,
        float(terminal["total_propellant_kg"]),
        float(terminal["total_dv_mps"]),
        float(terminal["max_total_burn_min"]),
        abs(float(terminal["lon_error_deg"])),
    )


def _v51_hard_objective(
    config: dict[str, Any],
    first: tuple[float, np.ndarray, np.ndarray, float],
    fixed_rp: dict[int, float],
    variable_indices: list[int],
    front_count: int,
    x_values: list[float],
    q_aa: tuple[int, ...],
    q_ap: int,
    front_alpha_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], float, int, int], tuple[float, float]] | None = None,
    apsis_cache: dict[tuple[float, tuple[float, ...], tuple[float, ...], str, int], tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> float:
    try:
        rp_targets = _v51_rp_from_x(config, front_count, fixed_rp, variable_indices, x_values)
        rec = _v51_simulate_candidate(
            config,
            first,
            rp_targets,
            q_aa,
            q_ap,
            front_alpha_cache=front_alpha_cache,
            apsis_cache=apsis_cache,
        )
    except Exception:
        # Optimization probes invalid candidates often; return a high penalty instead of noisy logs.
        return 1.0e18
    violations = _v51_feasibility_violations(config, rec)
    violation_sum = sum(value * value for value in violations.values())
    if violation_sum > 0.0:
        return 1.0e12 * violation_sum + 1.0e9
    terminal = rec["terminal"]
    return float(terminal["total_propellant_kg"]) + 1.0e-4 * float(terminal["total_dv_mps"])


def _v51_use_template_only_fast_path(
    config: dict[str, Any],
    front_count: int,
    fixed_rp: dict[int, float],
    variable_indices: list[int],
) -> bool:
    del fixed_rp
    if front_count == 3:
        return len(variable_indices) >= 2
    return front_count >= 1 and len(variable_indices) >= 1


def _v51_unique_record_summaries(config: dict[str, Any], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for rec in records:
        if not rec.get("success"):
            continue
        key = (
            tuple(rec.get("q_AA", [])),
            int(rec.get("q_AP", 0)),
            tuple(round(float(value), 2) for value in rec.get("rp_targets_km", [])),
        )
        if key in seen:
            continue
        seen.add(key)
        terminal = rec["terminal"]
        unique.append(
            {
                "q_sequence": list(rec.get("q_AA", [])) + [int(rec.get("q_AP", 0))],
                "score": list(_v51_rank_record(config, rec)),
                "propellant_kg": float(terminal["total_propellant_kg"]),
                "total_delta_v_mps": float(terminal["total_dv_mps"]),
                "lon_error_deg": float(terminal["lon_error_deg"]),
                "max_burn_duration_min": float(terminal["max_total_burn_min"]),
                "hp_targets_km": [float(value) - float(config["earth"]["Re_km"]) for value in rec.get("rp_targets_km", [])],
                "feasible": _v51_is_feasible(config, rec),
            }
        )
        if len(unique) >= 5:
            break
    return unique


def _v51_build_feasible_q_sequences(
    config: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    include_infeasible_user: bool = False,
) -> list[dict[str, Any]]:
    re_km = float(config["earth"]["Re_km"])
    raan_margin = pulse_raan_eligibility_margin_deg(config)
    by_q: dict[tuple[int, ...], dict[str, Any]] = {}
    for rec in records:
        if not rec.get("success"):
            continue
        q_key = tuple([int(v) for v in rec.get("q_AA", [])] + [int(rec.get("q_AP", 0))])
        prev = by_q.get(q_key)
        if prev is None or _v51_rank_record(config, rec) < _v51_rank_record(config, prev):
            by_q[q_key] = rec

    entries: list[dict[str, Any]] = []
    for q_key, rec in by_q.items():
        pulse_feasible = _v51_is_feasible(config, rec)
        continuous_eligible = pulse_feasible or _v51_is_feasible(
            config,
            rec,
            raan_margin_deg=raan_margin,
        )
        if not (pulse_feasible or continuous_eligible or include_infeasible_user):
            continue
        terminal = rec["terminal"]
        burns = list(rec.get("burns") or [])
        entries.append(
            {
                "q_sequence": list(q_key),
                "feasible": bool(pulse_feasible),
                "pulse_feasible": bool(pulse_feasible),
                "continuous_eligible": bool(continuous_eligible),
                "propellant_kg": float(terminal["total_propellant_kg"]),
                "total_dv_mps": float(terminal["total_dv_mps"]),
                "lon_error_deg": float(terminal["lon_error_deg"]),
                "max_burn_duration_min": float(terminal["max_total_burn_min"]),
                "terminal_raan_deg": float(terminal.get("post_raan_deg", 0.0)),
                "terminal_raan_delta_deg": float(terminal.get("raan_delta_deg", 0.0)),
                "hp_targets_km": [float(value) - re_km for value in rec.get("rp_targets_km", [])],
                "burns": [asdict(burn) for burn in burns],
            }
        )

    entries.sort(
        key=lambda item: (
            0 if item["feasible"] else 1,
            0 if item["continuous_eligible"] else 1,
            float(item["propellant_kg"]),
            tuple(int(v) for v in item["q_sequence"]),
        )
    )
    return entries

