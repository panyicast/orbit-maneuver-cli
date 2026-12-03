import { Orbit3DViewer } from "/orbit3d.js";
import {
  renderBurnDurationChart,
  renderHpopConvergenceChart,
  renderLongitudeMarginChart,
  renderMonteCarloHistogram,
  renderMonteCarloScatter,
  renderOrbit2DChart,
  renderOrbitEvolutionChart,
  renderReplanCompareChart,
} from "/charts.js";
import { renderConfigPage } from "/config_editor.js";

const VALID_MODULES = new Set(["config", "strategy", "hpop", "replan", "montecarlo", "exports"]);

const state = {
  module: "strategy", // config | strategy | hpop | replan | montecarlo | exports
  busy: false,
  health: null,
  presets: { default: null, f4: null, gto4a: null },
  config: null,
  showAllParams: false,
  paramSearch: "",

  runOptions: {
    optimize_mode: "auto",
    hpop_mode: "none",
    coordinate_system: "Fixed",
    satellite_name: "SMART_Sat",
    export_xlsx: true,
    q_sequence: null,
  },

  // Results across modules
  qSequences: [],
  planResult: null,
  optimizeResult: null,
  orbitHistory: [],       // Compact points for strategy 3D & 2D charts
  hpopResult: null,
  hpopHistory: [],
  replanResult: null,
  replanHistory: [],
  mcResult: null,
  recentRuns: [],

  // UI sub-states
  vizTab: "3d",           // 3d | evo | 2d | lon
  evoMetric: "a_i",       // a_i | hp_ha | e_m
  tableTab: "continuous", // continuous | qseq | pulse | checks
  hpopTableTab: "burns",  // burns | terminal | files
  replanMode: "fault",    // fault | state
  replanTableTab: "burns",// burns | attempts | diag
  mcAxisMode: "a_lon",    // a_lon | a_e | i_raan
  mcTableTab: "stats",    // stats | samples | budget

  // Module-specific parameter forms
  hpopForm: {
    gravity_lmax: 8,
    third_body_enabled: true,
    srp_enabled: true,
    srp_shadow_enabled: true,
    srp_area_m2: 20.0,
    srp_cr: 1.0,
    drag_enabled: false,
    drag_area_m2: 20.0,
    drag_cd: 2.2,
    body_cache_step_s: 300.0,
    coast_rtol: 1e-10,
    coast_atol: 1e-11,
    coordinate_system: "Fixed",
    export_xlsx: true,
  },
  replanForm: {
    fault_type: "early_cutoff",
    burn_index: 2,
    actual_duration_ratio: 0.6,
    thrust_scale: 0.85,
    persist_remaining: true,
    min_delay_revs: 1,
    dynamics: "hpop",
    hpop_mode: "refine",
    remaining_burn_count: "auto",
    max_candidates: 6,
    coordinate_system: "Fixed",
    planning_window_degE: null, // null = inherit global config.longitude.planning_window_degE
    per_burn_windows_degE: {},  // e.g. {"1": [50, 170], "2": [60, 160]} for R1, R2...
    per_burn_rows_extra: 0,
    // Mid-mission state continuation fields
    state_input_type: "keplerian",
    t_current_utc: "2026-05-17T12:00:00Z",
    remaining_mass_kg: 5200.0,
    completed_burn_count: 1,
    a_km: 33182.4,
    e: 0.6241,
    i_deg: 12.18,
    lon_node_deg: 8.53,
    argp_deg: 200.0,
    mean_anomaly_deg: 180.0,
    r_km: [33000, 0, 0],
    v_km_s: [0, 2.5, 0.5],
    tle_line1: "",
    tle_line2: "",
  },
  mcForm: {
    num_samples: 30,
    dynamics: "j2",
    guidance_mode: "closed_loop_dv",
    seed: 42,
    workers: 4,
    sigma_scale: "1sigma", // 1sigma | 3sigma
    distribution: "normal",
    main_thrust_rel: 0.01,
    settle_thrust_rel: 0.02,
    main_isp_rel: 0.005,
    settle_isp_rel: 0.01,
    yaw_deg: 0.2,
    pitch_deg: 0.2,
    attitude_bias_mode: "per_burn",
    burn_start_s: 1.0,
    burn_duration_s: 0.5,
    a_km: 0.0,
    e: 0.0,
    i_deg: 0.0,
    m0_kg: 0.0,
  },
  ephemForm: {
    orbit_history_csv: "",
    scenario_epoch_utc: "",
    coordinate_system: "Fixed",
  },
};

let active3DViewer = null;

function deepClone(x) {
  return JSON.parse(JSON.stringify(x));
}

function fmt(v, d = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(d);
}

function downloadUrl(filePath) {
  return `/api/download?path=${encodeURIComponent(filePath)}`;
}

function showToast(msg, type = "info") {
  const stack = document.getElementById("toast-stack");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.innerHTML = `<span style="flex:1; word-break:break-word;">${msg}</span>`;
  stack.appendChild(el);
  setTimeout(() => el.remove(), type === "err" ? 7000 : 4000);
}

function setProgress(active, pct = 0, text = "") {
  const strip = document.getElementById("progress-strip");
  const fill = document.getElementById("progress-bar-fill");
  const lbl = document.getElementById("progress-text");
  const pctEl = document.getElementById("progress-pct");
  state.busy = active;
  strip.classList.toggle("hidden", !active);
  if (active) {
    const p = Math.max(4, Math.min(100, Math.round(pct)));
    fill.style.width = `${p}%`;
    lbl.textContent = text || "正在计算...";
    pctEl.textContent = `${p}%`;
  }
  ["btn-run-qseq", "btn-run-plan", "btn-run-optimize"].forEach((id) => {
    const b = document.getElementById(id);
    if (b) b.disabled = active;
  });
}

async function apiGet(url) {
  const res = await fetch(url);
  const json = await res.json();
  if (!json.ok) throw new Error(json.error || "API 请求失败");
  return json.data;
}

/** Stream CLI command with live SSE progress updates */
async function runCliStream(command, payload, label = "正在执行计算...") {
  if (state.busy) {
    showToast("已有计算任务正在运行，请稍候完成。", "info");
    return null;
  }
  setProgress(true, 6, label);
  try {
    const res = await fetch("/api/run-stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command, payload }),
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalResult = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        if (!frame.trim() || frame.startsWith(":")) continue;
        let evName = "message";
        let dataLine = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) evName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        const parsed = JSON.parse(dataLine);
        if (evName === "progress") {
          const total = Math.max(1, Number(parsed.total) || 1);
          const doneVal = Number(parsed.done) || 0;
          setProgress(true, (doneVal / total) * 100, parsed.message || label);
        } else if (evName === "result") {
          finalResult = parsed;
        }
      }
    }

    if (!finalResult) throw new Error("未收到引擎最终返回结果");
    if (!finalResult.ok) throw new Error(finalResult.error || "计算失败");
    return finalResult;
  } finally {
    setProgress(false);
  }
}

async function loadOrbitHistory(csvPath) {
  if (!csvPath) return [];
  const data = await apiGet(`/api/orbit-history?path=${encodeURIComponent(csvPath)}&max_points=1400`);
  return data.points || [];
}

function updateTopBadges() {
  const h = state.health;
  const bSpice = document.getElementById("badge-spice");
  const bHpop = document.getElementById("badge-hpop");
  const bMode = document.getElementById("badge-mode");
  const railDot = document.getElementById("rail-health-dot");

  if (h) {
    bSpice.className = `pill ${h.spice_available ? "pill-emerald" : "pill-crimson"}`;
    bSpice.innerHTML = `<span class="dot"></span>SPICE ${h.spice_available ? `就绪 (${(h.spice_kernels_found || []).length}核)` : "未就绪"}`;
    bHpop.className = `pill ${h.hpop_available ? "pill-emerald" : "pill-amber"}`;
    bHpop.innerHTML = `<span class="dot"></span>HPOP ${h.hpop_available ? "可用" : "受限"}`;
    railDot.textContent = h.hpop_available ? "HPOP就绪" : "J2就绪";
  }

  if (state.config) {
    const m = state.config.planner?.mission_mode || "auto";
    const n = state.config.planner?.maneuver_count_user ?? state.config.maneuver_count?.user ?? 0;
    bMode.textContent = `${m} · ${n > 0 ? `${n}次点火` : "自动次数"}`;
  }
}

function getActiveBaselineContinuous() {
  if (state.hpopResult?.continuous_result) return state.hpopResult.continuous_result;
  if (state.optimizeResult?.hpop?.continuous_result) return state.optimizeResult.hpop.continuous_result;
  if (state.optimizeResult?.continuous_result) return state.optimizeResult.continuous_result;
  return null;
}

// ============================================================================
// Actions: CLI Commands
// ============================================================================
async function handleRunQSequences() {
  try {
    const res = await runCliStream("maneuver_q_sequences", {
      config: state.config,
      mission_mode: state.config.planner?.mission_mode,
    }, "正在筛选可行相位序列 q...");
    if (!res) return;
    state.qSequences = res.data.sequences || [];
    state.tableTab = "qseq";
    showToast(`筛选完成：找到 ${state.qSequences.length} 个候选 q 序列（耗时 ${res.elapsed_s}s）`, "ok");
    if (state.module !== "strategy") switchModule("strategy");
    else renderCurrentModule();
  } catch (err) {
    showToast(`q 序列筛选失败：${err.message}`, "err");
  }
}

async function handleRunPlan(qSeqOverride = null) {
  try {
    const payload = {
      config: state.config,
      mission_mode: state.config.planner?.mission_mode,
    };
    if (qSeqOverride) payload.q_sequence = qSeqOverride;
    const res = await runCliStream("maneuver_plan", payload, "正在执行 V5.1 脉冲变轨策略规划...");
    if (!res) return;
    state.planResult = res.data;
    state.tableTab = "pulse";
    showToast(`脉冲规划完成（${(res.data.burns || []).length} 次变轨，耗时 ${res.elapsed_s}s）`, "ok");
    if (state.module !== "strategy") switchModule("strategy");
    else renderCurrentModule();
  } catch (err) {
    showToast(`脉冲规划失败：${err.message}`, "err");
  }
}

async function handleRunOptimize(qSeqOverride = null) {
  try {
    const payload = {
      config: state.config,
      mission_mode: state.config.planner?.mission_mode,
      optimize_mode: qSeqOverride ? "single_q" : state.runOptions.optimize_mode,
      hpop_mode: state.runOptions.hpop_mode,
      hpop_config: state.hpopForm,
      coordinate_system: state.runOptions.coordinate_system,
      satellite_name: state.runOptions.satellite_name,
      export_xlsx: state.runOptions.export_xlsx,
    };
    if (qSeqOverride) payload.q_sequence = qSeqOverride;
    const res = await runCliStream("maneuver_optimize", payload, "正在执行连续推力变轨优化与星历导出...");
    if (!res) return;
    state.optimizeResult = res.data;
    if (res.data.plan_result) state.planResult = res.data.plan_result;
    if (res.data.hpop) state.hpopResult = res.data.hpop;
    state.tableTab = "continuous";

    const csvPath = res.data.hpop?.artifacts?.orbit_history_csv || res.data.artifacts?.orbit_history_csv;
    if (csvPath) {
      state.ephemForm.orbit_history_csv = csvPath;
      state.orbitHistory = await loadOrbitHistory(csvPath);
    }
    const passed = res.data.continuous_result?.hard_constraint_passed;
    showToast(`连续推力优化完成（耗时 ${res.elapsed_s}s · ${passed ? "硬约束全部通过" : "存在约束偏差"}）`, passed ? "ok" : "info");
    if (state.module !== "strategy") switchModule("strategy");
    else renderCurrentModule();
  } catch (err) {
    showToast(`连续推力优化失败：${err.message}`, "err");
  }
}

async function handleRunHpop(mode) {
  const baseline = state.optimizeResult?.continuous_result;
  if (!baseline) {
    showToast("请先在「策略规划与优化」中运行一次连续推力优化，生成基准方案后再进行 HPOP 验算/精修。", "err");
    return;
  }
  const cmd = mode === "refine" ? "maneuver_hpop_refine" : "maneuver_hpop_verify";
  try {
    const res = await runCliStream(cmd, {
      config: state.config,
      continuous_result: baseline,
      hpop_config: state.hpopForm,
      coordinate_system: state.hpopForm.coordinate_system,
      satellite_name: state.runOptions.satellite_name,
      export_xlsx: state.hpopForm.export_xlsx,
      export_artifacts: true,
    }, mode === "refine" ? "正在执行 HPOP 高精度差分修正精修..." : "正在执行 HPOP 高精度复算验算...");
    if (!res) return;
    state.hpopResult = { mode, ...res.data };
    if (res.data.artifacts?.orbit_history_csv) {
      state.hpopHistory = await loadOrbitHistory(res.data.artifacts.orbit_history_csv);
      state.orbitHistory = state.hpopHistory;
    }
    showToast(`HPOP ${mode === "refine" ? "差分修正精修" : "复算验算"}完成（耗时 ${res.elapsed_s}s）`, "ok");
    renderCurrentModule();
  } catch (err) {
    showToast(`HPOP 执行失败：${err.message}`, "err");
  }
}

async function handleRunReplan() {
  const rf = state.replanForm;
  const payload = {
    config: state.config,
    hpop_mode: rf.hpop_mode,
    hpop_config: state.hpopForm,
    remaining_burn_count: rf.remaining_burn_count === "auto" ? "auto" : Number(rf.remaining_burn_count),
    max_candidates: Number(rf.max_candidates) || 6,
    coordinate_system: rf.coordinate_system,
    export_artifacts: true,
    export_xlsx: true,
  };
  if (Array.isArray(rf.planning_window_degE) && rf.planning_window_degE.length >= 2) {
    payload.replan_planning_window_degE = [Number(rf.planning_window_degE[0]), Number(rf.planning_window_degE[1])];
  }
  if (rf.per_burn_windows_degE && Object.keys(rf.per_burn_windows_degE).length > 0) {
    payload.remaining_per_burn_windows_degE = rf.per_burn_windows_degE;
  }

  if (state.replanMode === "fault") {
    const baseline = getActiveBaselineContinuous();
    if (!baseline) {
      showToast("故障注入模式需要先有一份标称连续推力方案（请先运行「连续推力优化」），或切换至「中途实测状态续算」。", "err");
      return;
    }
    payload.continuous_result = baseline;
    payload.dynamics = rf.dynamics;
    const fault = { type: rf.fault_type, burn_index: Number(rf.burn_index) || 2 };
    if (rf.fault_type === "early_cutoff") fault.actual_duration_ratio = Number(rf.actual_duration_ratio);
    else if (rf.fault_type === "thrust_degradation") {
      fault.thrust_scale = Number(rf.thrust_scale);
      fault.persist_remaining = !!rf.persist_remaining;
    } else if (rf.fault_type === "missed_burn") {
      fault.min_delay_revs = Number(rf.min_delay_revs) || 1;
    }
    payload.fault = fault;
  } else {
    const curState = { state_input_type: rf.state_input_type };
    if (rf.state_input_type === "keplerian") {
      Object.assign(curState, {
        a_km: Number(rf.a_km), e: Number(rf.e), i_deg: Number(rf.i_deg),
        lon_node_deg: Number(rf.lon_node_deg), argp_deg: Number(rf.argp_deg), mean_anomaly_deg: Number(rf.mean_anomaly_deg),
      });
    } else if (rf.state_input_type === "cartesian_j2000") {
      curState.r_km = rf.r_km.map(Number);
      curState.v_km_s = rf.v_km_s.map(Number);
    } else if (rf.state_input_type === "cartesian_ecef") {
      curState.r_ecef_km = rf.r_km.map(Number);
      curState.v_ecef_km_s = rf.v_km_s.map(Number);
    } else if (rf.state_input_type === "tle") {
      curState.tle_line1 = rf.tle_line1;
      curState.tle_line2 = rf.tle_line2;
    }
    payload.current_state = curState;
    payload.t_current_utc = rf.t_current_utc;
    payload.remaining_mass_kg = Number(rf.remaining_mass_kg);
    payload.completed_burn_count = Number(rf.completed_burn_count) || 0;
  }

  try {
    const res = await runCliStream("maneuver_replan", payload, "正在执行在轨应急重规划与恢复轨迹求解...");
    if (!res) return;
    state.replanResult = res.data;
    const csvPath = res.data.hpop?.artifacts?.orbit_history_csv || res.data.artifacts?.orbit_history_csv;
    if (csvPath) state.replanHistory = await loadOrbitHistory(csvPath);
    showToast(`在轨应急重规划完成（剩余 ${res.data.remaining_burn_count} 次点火，耗时 ${res.elapsed_s}s）`, "ok");
    renderCurrentModule();
  } catch (err) {
    showToast(`在轨应急重规划失败：${err.message}`, "err");
  }
}

async function handleRunMonteCarlo() {
  const baseline = getActiveBaselineContinuous();
  if (!baseline) {
    showToast("请先在「策略规划与优化」中运行一次连续推力优化，作为蒙特卡洛打靶基准。", "err");
    return;
  }
  const mf = state.mcForm;
  const sfx = mf.sigma_scale === "3sigma" ? "3sigma" : "1sigma";
  const dispersions = {
    distribution: mf.distribution,
    [`main_thrust_rel_${sfx}`]: Number(mf.main_thrust_rel),
    [`settle_thrust_rel_${sfx}`]: Number(mf.settle_thrust_rel),
    [`main_isp_rel_${sfx}`]: Number(mf.main_isp_rel),
    [`settle_isp_rel_${sfx}`]: Number(mf.settle_isp_rel),
    [`yaw_${sfx}_deg`]: Number(mf.yaw_deg),
    [`pitch_${sfx}_deg`]: Number(mf.pitch_deg),
    attitude_bias_mode: mf.attitude_bias_mode,
    [`burn_start_${sfx}_s`]: Number(mf.burn_start_s),
    [`burn_duration_${sfx}_s`]: Number(mf.burn_duration_s),
    [`a_${sfx}_km`]: Number(mf.a_km),
    [`e_${sfx}`]: Number(mf.e),
    [`i_${sfx}_deg`]: Number(mf.i_deg),
    [`m0_${sfx}_kg`]: Number(mf.m0_kg),
  };

  try {
    const res = await runCliStream("maneuver_monte_carlo", {
      config: state.config,
      continuous_result: baseline,
      num_samples: Number(mf.num_samples) || 30,
      dynamics: mf.dynamics,
      guidance_mode: mf.guidance_mode,
      seed: Number(mf.seed) || 42,
      workers: Number(mf.workers) || 4,
      dispersions,
      hpop_config: state.hpopForm,
      export_csv: true,
      include_samples: true,
    }, `正在执行并行蒙特卡洛打靶 (${mf.num_samples} 样本 · ${mf.dynamics.toUpperCase()})...`);
    if (!res) return;
    state.mcResult = res.data;
    const rate = ((res.data.pass_rates?.overall_hard_constraint_pass_rate || 0) * 100).toFixed(1);
    showToast(`蒙特卡洛打靶完成（命中率 ${rate}%，耗时 ${res.elapsed_s}s）`, "ok");
    renderCurrentModule();
  } catch (err) {
    showToast(`蒙特卡洛打靶失败：${err.message}`, "err");
  }
}

async function handleExportXlsx() {
  const baseline = getActiveBaselineContinuous();
  if (!baseline) {
    showToast("尚无连续推力优化结果可导出。", "err");
    return;
  }
  try {
    const res = await runCliStream("maneuver_export_xlsx", {
      config: state.config,
      continuous_result: baseline,
      satellite_name: state.runOptions.satellite_name,
    }, "正在生成连续推力变轨策略 Excel...");
    if (!res || !res.data?.xlsx_path) return;
    showToast("Excel 策略表已生成，开始下载。", "ok");
    window.open(downloadUrl(res.data.xlsx_path), "_blank");
  } catch (err) {
    showToast(`Excel 导出失败：${err.message}`, "err");
  }
}

async function handleExportEphemeris() {
  const csvPath = state.ephemForm.orbit_history_csv.trim();
  if (!csvPath) {
    showToast("请先指定轨道历史 CSV 路径（或先执行一次连续推力优化自动填入）。", "err");
    return;
  }
  try {
    const payload = {
      orbit_history_csv: csvPath,
      coordinate_system: state.ephemForm.coordinate_system,
    };
    if (state.ephemForm.scenario_epoch_utc.trim()) {
      payload.scenario_epoch_utc = state.ephemForm.scenario_epoch_utc.trim();
    }
    const res = await runCliStream("export_ephemeris", payload, "正在生成 STK .e 星历文件...");
    if (!res || !res.data?.ephemeris_path) return;
    showToast(`STK .e 星历已生成（${res.data.sample_count} 个采样点 · ${res.data.coordinate_system}）`, "ok");
    await refreshRuns();
    renderCurrentModule();
    window.open(downloadUrl(res.data.ephemeris_path), "_blank");
  } catch (err) {
    showToast(`STK .e 星历导出失败：${err.message}`, "err");
  }
}

async function refreshRuns() {
  try {
    const data = await apiGet("/api/runs");
    state.recentRuns = data.runs || [];
  } catch {
    state.recentRuns = [];
  }
}

function buildHardConstraintChecks() {
  const opt = state.optimizeResult;
  const cont = opt?.hpop?.continuous_result || opt?.continuous_result || null;
  const plan = state.planResult;
  const cfg = state.config || {};

  // If continuous-thrust result exists, synthesize authoritative continuous-thrust constraint checks
  if (cont && Array.isArray(cont.parameters) && cont.parameters.length) {
    const burns = cont.parameters;
    const last = burns[burns.length - 1];
    const tgt = cfg.target || {};
    const tol = cfg.terminal_tolerance || { a_km: 1.0, e: 1e-4, i_deg: 0.01, lon_deg: 0.02 };
    const lonTol = Number(cfg.continuous_thrust_optimizer?.terminal_lon_tolerance_deg ?? tol.lon_deg ?? 0.02);
    const maxDurLim = Number(cfg.burn_limit?.max_total_burn_time_min ?? 90.0);
    const planWin = cfg.longitude?.planning_window_degE || [45, 175];

    const maxDurActual = Math.max(...burns.map((b) => Number(b.total_burn_time_min) || 0));
    const allDurOk = burns.every((b) => b.duration_ok !== false && (Number(b.total_burn_time_min) || 0) <= maxDurLim + 1e-6);
    const allLonOk = burns.every((b) => b.longitude_ok !== false);
    const aErr = Number(last.post_a_km) - Number(tgt.a_km);
    const eErr = Math.abs(Number(last.post_e) - Number(tgt.e || 0));
    const iErr = Number(last.post_i_deg) - Number(tgt.i_deg);
    let lonErr = ((Number(last.cutoff_longitude_deg_e) - Number(tgt.lon_degE) + 540) % 360) - 180;

    const eTol = String(opt?.mission_mode || "").includes("standard")
      ? Number(cfg.continuous_thrust_optimizer?.standard_terminal_e_tolerance ?? 5e-3)
      : Math.max(Number(tol.e ?? 1e-4), 1e-3);

    const perBurnWin = cfg.longitude?.per_burn_windows_degE || {};
    const perBurnEntries = Object.entries(perBurnWin)
      .filter(([, v]) => Array.isArray(v) && v.length >= 2)
      .sort((a, b) => Number(a[0]) - Number(b[0]));
    const lonReqStr = perBurnEntries.length
      ? `全局 ${Number(planWin[0]).toFixed(1)}~${Number(planWin[1]).toFixed(1)}°E; 独立: ${perBurnEntries.map(([k, v]) => `MV${k}[${Number(v[0]).toFixed(1)}~${Number(v[1]).toFixed(1)}°E]`).join(", ")}`
      : `${Number(planWin[0]).toFixed(1)}°E ~ ${Number(planWin[1]).toFixed(1)}°E`;

    const checks = [
      {
        item: "点火测控经度窗口",
        requirement: lonReqStr,
        result: allLonOk
          ? `全部 ${burns.length} 次点火在窗口内`
          : `存在越界 (${burns.filter((b) => b.longitude_ok === false).map((b) => `MV${b.maneuver_index}`).join(", ")})`,
        passed: allLonOk,
      },
      {
        item: "单次总点火时长",
        requirement: `<= ${maxDurLim.toFixed(1)} min`,
        result: `最大 ${maxDurActual.toFixed(2)} min`,
        passed: allDurOk,
      },
      {
        item: "终端半长轴误差 Δa",
        requirement: `|Δa| <= ${Number(tol.a_km ?? 1.0).toFixed(3)} km`,
        result: `${aErr >= 0 ? "+" : ""}${aErr.toFixed(3)} km (a=${Number(last.post_a_km).toFixed(2)} km)`,
        passed: Math.abs(aErr) <= Number(tol.a_km ?? 1.0) + 1e-6,
      },
      {
        item: "终端偏心率 e",
        requirement: `e <= ${eTol}`,
        result: `${Number(last.post_e).toFixed(6)}`,
        passed: eErr <= eTol + 1e-9,
      },
      {
        item: "终端倾角误差 Δi",
        requirement: `|Δi| <= ${Number(tol.i_deg ?? 0.01).toFixed(3)}°`,
        result: `${iErr >= 0 ? "+" : ""}${iErr.toFixed(4)}° (i=${Number(last.post_i_deg).toFixed(3)}°)`,
        passed: Math.abs(iErr) <= Number(tol.i_deg ?? 0.01) + 1e-6,
      },
      {
        item: "终端定点经度误差 Δλ",
        requirement: `|Δλ| <= ${lonTol.toFixed(3)}°`,
        result: `${lonErr >= 0 ? "+" : ""}${lonErr.toFixed(4)}° (λ=${Number(last.cutoff_longitude_deg_e).toFixed(3)}°E)`,
        passed: Math.abs(lonErr) <= lonTol + 1e-6,
      },
    ];

    if (tgt.raan_constraint_enabled) {
      const rw = tgt.raan_window_deg || [0, 360];
      const raan = ((Number(last.post_raan_deg) % 360) + 360) % 360;
      const ok = rw[0] <= rw[1] ? (raan >= rw[0] && raan <= rw[1]) : (raan >= rw[0] || raan <= rw[1]);
      checks.push({
        item: "终端升交点赤经 RAAN",
        requirement: `${Number(rw[0]).toFixed(1)}° ~ ${Number(rw[1]).toFixed(1)}°`,
        result: `${raan.toFixed(3)}°`,
        passed: ok,
      });
    }

    checks.push({
      item: "引擎综合硬约束判定",
      requirement: "全部硬约束通过 (hard_constraint_passed)",
      result: cont.hard_constraint_passed
        ? "全部通过 (0 项失败)"
        : `未通过：${(cont.failed_constraints || []).join("; ") || "存在超差"}`,
      passed: !!cont.hard_constraint_passed,
    });
    return checks;
  }

  // Fallback to pulse plan checks returned by engine _build_checks
  if (Array.isArray(plan?.checks) && plan.checks.length) {
    return plan.checks.map((c) => ({
      item: c.item || c.name || c.label || c.key || "约束项",
      requirement: c.requirement || c.limit || "—",
      result: c.result || c.detail || c.message || c.actual || "—",
      passed: !!c.passed,
    }));
  }
  return [];
}

// ============================================================================
// Module 0: Dedicated Mission Parameter Configuration Page
// ============================================================================
function renderConfigModule(stage) {
  renderConfigPage(stage, state, {
    onChange: () => {
      updateTopBadges();
    },
    onResetPreset: () => {
      const sel = document.getElementById("preset-select");
      loadPreset(sel ? sel.value : "f4");
    },
    onOpenJson: () => openJsonModal(),
    onGotoStrategy: () => switchModule("strategy"),
  });
}

function renderStrategyConfigSummaryBar() {
  const cfg = state.config || {};
  const init = cfg.initial || {};
  const tgt = cfg.target || {};
  const eng = cfg.engine || {};
  const lon = cfg.longitude || {};
  const mode = cfg.planner?.mission_mode || "auto";
  const n = cfg.planner?.maneuver_count_user ?? cfg.maneuver_count?.user ?? 0;
  const initType = init.state_input_type || "keplerian";

  let initSummary = "";
  if (initType === "keplerian") {
    initSummary = `a=${fmt(init.a_km, 1)} km · e=${fmt(init.e, 4)} · i=${fmt(init.i_deg, 2)}°`;
  } else if (initType === "cartesian_j2000") {
    initSummary = "J2000 笛卡尔注入";
  } else if (initType === "cartesian_ecef") {
    initSummary = "ECEF 笛卡尔注入";
  } else if (initType === "tle") {
    initSummary = "TLE 两行根数注入";
  }

  const planWin = lon.planning_window_degE || [45, 175];
  const perBurnCount = Object.keys(lon.per_burn_windows_degE || {}).length;

  return `
    <div class="config-summary-bar">
      <div class="config-summary-items">
        <span class="config-summary-chip">
          <span class="chip-k">模式</span>
          <span class="chip-v mono" style="color:var(--accent-cyan);">${mode} · ${n > 0 ? `${n}次` : "自动"}</span>
        </span>
        <span class="config-summary-chip">
          <span class="chip-k">初轨</span>
          <span class="chip-v mono">${initSummary} · m0=${fmt(init.m0_kg, 0)} kg</span>
        </span>
        <span class="config-summary-chip">
          <span class="chip-k">目标</span>
          <span class="chip-v mono">a*=${fmt(tgt.a_km, 1)} km · i*=${fmt(tgt.i_deg, 2)}° · λ*=${fmt(tgt.lon_degE, 1)}°E</span>
        </span>
        <span class="config-summary-chip">
          <span class="chip-k">推进</span>
          <span class="chip-v mono">${fmt(eng.F_main_N, 0)} N / ${fmt(eng.Isp_main_s, 1)} s</span>
        </span>
        <span class="config-summary-chip">
          <span class="chip-k">经度窗</span>
          <span class="chip-v mono">[${planWin[0]}°, ${planWin[1]}°]${perBurnCount ? ` · 独立${perBurnCount}次` : ""}</span>
        </span>
      </div>
      <div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">
        <button type="button" class="btn btn-cyan btn-sm" id="btn-strategy-edit-config">编辑参数配置</button>
      </div>
    </div>
  `;
}

// ============================================================================
// Module 1: Strategy Planning & Continuous-Thrust Optimization Workbench
// ============================================================================
function renderStrategyModule(stage) {
  const opt = state.optimizeResult;
  const cont = opt?.hpop?.continuous_result || opt?.continuous_result || null;
  const burns = cont?.parameters || [];
  const plan = state.planResult;
  const artifacts = opt?.hpop?.artifacts || opt?.artifacts || null;
  const tgt = state.config.target || {};
  const lastBurn = burns.length ? burns[burns.length - 1] : null;
  const totalDv = burns.reduce((s, b) => s + (Number(b.delta_v_mps) || 0), 0);
  const totalHours = lastBurn ? (Number(lastBurn.cutoff_min) || 0) / 60 : 0;
  const aErr = lastBurn ? Number(lastBurn.post_a_km) - Number(tgt.a_km) : null;
  const iErr = lastBurn ? Number(lastBurn.post_i_deg) - Number(tgt.i_deg) : null;
  const lonErr = lastBurn ? Number(lastBurn.cutoff_longitude_deg_e) - Number(tgt.lon_degE) : null;
  const hcPassed = cont ? cont.hard_constraint_passed : null;

  stage.innerHTML = `
    <section class="canvas-col">
      <!-- Active Parameter Summary Strip -->
      ${renderStrategyConfigSummaryBar()}

      <!-- KPI Summary Strip -->
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label"><span>总推进剂消耗</span><span class="mono">kg</span></div>
          <div class="kpi-value cyan">${cont ? fmt(cont.total_propellant_kg, 2) : "—"}</div>
          <div class="kpi-sub">${lastBurn ? `剩余 ${fmt(lastBurn.post_mass_kg, 2)} kg · Δg ${fmt(cont.objective_delta_g_kg, 2)}` : "等待连续推力优化"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>总速度增量 ΔV</span><span class="mono">m/s</span></div>
          <div class="kpi-value">${burns.length ? fmt(totalDv, 2) : (plan?.summary?.total_delta_v_mps ? fmt(plan.summary.total_delta_v_mps, 2) : "—")}</div>
          <div class="kpi-sub">${burns.length ? `${burns.length} 次点火 · 序列 q=[${(cont.selected_q_sequence || []).join(",")}]` : (plan ? `脉冲规划 ${(plan.burns || []).length} 次` : "运行优化计算 ΔV")}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>硬约束核验</span><span class="mono">V5.1</span></div>
          <div class="kpi-value ${hcPassed === true ? "emerald" : (hcPassed === false ? "crimson" : "")}">
            ${hcPassed === true ? "全部通过 PASS" : (hcPassed === false ? `未通过 (${(cont.failed_constraints || []).length})` : "待核验")}
          </div>
          <div class="kpi-sub">${hcPassed === false ? (cont.failed_constraints || []).join("; ") : (hcPassed === true ? "时长、经度、终端容差全部满足" : "包含时长/经度/终端容差")}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>终端轨道精度</span><span class="mono">Δa / e / Δλ</span></div>
          <div class="kpi-value">${lastBurn ? `Δa ${aErr >= 0 ? "+" : ""}${fmt(aErr, 2)} km` : "—"}</div>
          <div class="kpi-sub">${lastBurn ? `e=${fmt(lastBurn.post_e, 5)} · Δi=${fmt(iErr, 3)}° · Δλ=${fmt(lonErr, 3)}°` : "目标 GEO / 终端偏差"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>转移总历时</span><span class="mono">d / h</span></div>
          <div class="kpi-value">${lastBurn ? `${(totalHours / 24).toFixed(2)} 天` : "—"}</div>
          <div class="kpi-sub">${lastBurn ? `${totalHours.toFixed(1)} h · 模式 ${opt.mission_mode || "auto"}` : "从初始历元至末次关机"}</div>
        </div>
      </div>

      <!-- Middle Visualization Row -->
      <div class="viz-row">
        <!-- Left Primary Visualization Card (3D Orbit View + Evolution + 2D + Longitude Corridor) -->
        <div class="card" id="primary-viz-card">
          <div class="card-header">
            <div class="tabs">
              <button class="tab-btn ${state.vizTab === "3d" ? "active" : ""}" data-viz-tab="3d">3D 轨道视图</button>
              <button class="tab-btn ${state.vizTab === "2d" ? "active" : ""}" data-viz-tab="2d">2D 地面轨迹</button>
              <button class="tab-btn ${state.vizTab === "evo" ? "active" : ""}" data-viz-tab="evo">轨道演化曲线</button>
            </div>
            <div id="primary-viz-controls" style="display:flex; align-items:center; gap:6px;">
              ${state.vizTab === "3d" ? `
                <div class="segmented">
                  <button type="button" data-3d-frame="J2000" class="active">J2000 惯性</button>
                  <button type="button" data-3d-frame="Fixed">Fixed 固连</button>
                </div>
                <button class="btn btn-sm" data-3d-preset="reset" title="重置默认视角">重置</button>
                <button class="btn btn-sm" data-3d-preset="north" title="北极俯视">北极</button>
                <button class="btn btn-sm" data-3d-preset="equator" title="赤道侧视">赤道</button>
                <button class="btn btn-sm" id="btn-3d-fullscreen" title="全屏查看">全屏</button>
              ` : state.vizTab === "evo" ? `
                <div class="segmented">
                  <button type="button" data-evo-metric="a_i" class="${state.evoMetric === "a_i" ? "active" : ""}">a / 倾角 i</button>
                  <button type="button" data-evo-metric="hp_ha" class="${state.evoMetric === "hp_ha" ? "active" : ""}">近远地点 Hp/Ha</button>
                  <button type="button" data-evo-metric="e_m" class="${state.evoMetric === "e_m" ? "active" : ""}">偏心率 e / 质量</button>
                </div>
              ` : ""}
            </div>
          </div>

          <div class="chart-stage tall" id="primary-chart-stage">
            <canvas id="primary-viz-canvas" class="chart-canvas"></canvas>
            <div id="primary-chart-tooltip" class="chart-tooltip"></div>

            ${state.vizTab === "3d" ? `
              <div class="hud-top-left" id="hud-3d-telemetry">
                <span class="dot" style="color:#10b981;"></span>
                <span id="hud-3d-text">${state.orbitHistory.length ? "鼠标左键拖拽旋转 · 滚轮缩放" : "当前为初轨/目标轨 3D 预览（运行优化后渲染完整转移弧段）"}</span>
              </div>
              <div class="hud-top-right">
                <label class="layer-toggle on"><input type="checkbox" data-3d-layer="equator" checked /><span>赤道参考面</span></label>
                <label class="layer-toggle on"><input type="checkbox" data-3d-layer="sector" checked /><span>经度测控扇区</span></label>
                <label class="layer-toggle on"><input type="checkbox" data-3d-layer="thrust" checked /><span>推力/速度矢量</span></label>
                <label class="layer-toggle"><input type="checkbox" data-3d-layer="shadow" /><span>地影锥</span></label>
              </div>
            ` : ""}
          </div>

          ${state.vizTab === "3d" ? `
            <div class="playback-bar">
              <button class="btn btn-cyan btn-sm" id="btn-3d-play">▶ 播放</button>
              <select id="sel-3d-speed" style="width:82px; height:27px; font-size:11px;">
                <option value="200">200×</option>
                <option value="1000" selected>1000×</option>
                <option value="3000">3000×</option>
                <option value="8000">8000×</option>
              </select>
              <span id="lbl-3d-time" class="mono" style="font-size:11px; color:#38bdf8; min-width:96px;">0.0h / ${totalHours.toFixed(1)}h</span>
              <div class="timeline-track">
                <input type="range" id="slider-3d-time" min="0" max="1000" value="0" />
                <div class="timeline-ticks" id="ticks-3d"></div>
              </div>
              <div class="legend-row">
                <span class="legend-dot"><span class="legend-swatch" style="background:#38bdf8;"></span>转移轨</span>
                <span class="legend-dot"><span class="legend-swatch" style="background:#f59e0b;"></span>点火弧</span>
                <span class="legend-dot"><span class="legend-swatch" style="background:#10b981;"></span>GEO环</span>
              </div>
            </div>
          ` : ""}
        </div>

        <!-- Right Secondary Chart Card -->
        <div class="card" style="display:flex; flex-direction:column;">
          <div class="card-header">
            <span class="card-title">点火时长与测控经度落点</span>
            <div class="legend-row" style="font-size:10px;">
              <span class="legend-dot"><span class="legend-swatch" style="background:#38bdf8;"></span>沉底</span>
              <span class="legend-dot"><span class="legend-swatch" style="background:#f59e0b;"></span>主推</span>
              <span class="legend-dot"><span class="legend-swatch" style="background:#f43f5e;"></span>上限</span>
            </div>
          </div>
          <div class="chart-stage tall" style="flex:1;">
            <canvas id="burn-dur-canvas" class="chart-canvas"></canvas>
          </div>
        </div>
      </div>

      <!-- Bottom Engineering Data Tables -->
      <div class="card">
        <div class="card-header">
          <div class="tabs">
            <button class="tab-btn ${state.tableTab === "continuous" ? "active" : ""}" data-tbl-tab="continuous">
              连续推力变轨方案 <span class="tab-count">${burns.length}</span>
            </button>
            <button class="tab-btn ${state.tableTab === "qseq" ? "active" : ""}" data-tbl-tab="qseq">
              候选 q 序列对比 <span class="tab-count">${state.qSequences.length || (cont?.q_sequence_evaluations || []).length}</span>
            </button>
            <button class="tab-btn ${state.tableTab === "pulse" ? "active" : ""}" data-tbl-tab="pulse">
              脉冲规划方案 <span class="tab-count">${(plan?.burns || []).length}</span>
            </button>
            <button class="tab-btn ${state.tableTab === "checks" ? "active" : ""}" data-tbl-tab="checks">
              硬约束核验清单 <span class="tab-count">${buildHardConstraintChecks().length}</span>
            </button>
          </div>
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            ${artifacts?.ephemeris_path ? `<a class="btn btn-cyan btn-sm" href="${downloadUrl(artifacts.ephemeris_path)}" style="text-decoration:none;">下载 STK .e [${artifacts.coordinate_system}]</a>` : ""}
            ${artifacts?.xlsx_path ? `<a class="btn btn-emerald btn-sm" href="${downloadUrl(artifacts.xlsx_path)}" style="text-decoration:none;">下载 Excel</a>` : `<button class="btn btn-emerald btn-sm" id="btn-inline-xlsx">导出 Excel</button>`}
            ${artifacts?.maneuver_strategy_json ? `<a class="btn btn-sm" href="${downloadUrl(artifacts.maneuver_strategy_json)}" style="text-decoration:none;">策略 JSON</a>` : ""}
          </div>
        </div>
        <div class="table-wrap" id="strategy-table-container">
          ${renderStrategyTableHtml()}
        </div>
      </div>
    </section>
  `;

  // Quick jump to dedicated parameter configuration page
  const btnEditCfg = document.getElementById("btn-strategy-edit-config");
  if (btnEditCfg) btnEditCfg.addEventListener("click", () => switchModule("config"));

  // Mount Primary Viz (3D or Charts)
  mountStrategyPrimaryViz();
  renderBurnDurationChart(document.getElementById("burn-dur-canvas"), {
    burns,
    maxLimitMin: Number(state.config.burn_limit?.max_total_burn_time_min) || 90,
  });

  // Bind UI events
  stage.querySelectorAll("[data-viz-tab]").forEach((b) => {
    b.addEventListener("click", () => {
      state.vizTab = b.dataset.vizTab;
      renderCurrentModule(true);
    });
  });
  stage.querySelectorAll("[data-evo-metric]").forEach((b) => {
    b.addEventListener("click", () => {
      state.evoMetric = b.dataset.evoMetric;
      renderCurrentModule(true);
    });
  });
  stage.querySelectorAll("[data-tbl-tab]").forEach((b) => {
    b.addEventListener("click", () => {
      state.tableTab = b.dataset.tblTab;
      renderCurrentModule(true);
    });
  });
  const btnXlsx = document.getElementById("btn-inline-xlsx");
  if (btnXlsx) btnXlsx.addEventListener("click", handleExportXlsx);

  // Wire "Adopt q sequence" buttons inside qseq table
  stage.querySelectorAll("[data-adopt-q]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const seq = JSON.parse(btn.dataset.adoptQ);
      const act = btn.dataset.adoptAct;
      if (act === "opt") handleRunOptimize(seq);
      else handleRunPlan(seq);
    });
  });
}

function mountStrategyPrimaryViz() {
  if (active3DViewer) {
    active3DViewer.destroy();
    active3DViewer = null;
  }
  const canvas = document.getElementById("primary-viz-canvas");
  const tooltip = document.getElementById("primary-chart-tooltip");
  if (!canvas) return;

  const opt = state.optimizeResult;
  const cont = opt?.hpop?.continuous_result || opt?.continuous_result || null;
  const burns = cont?.parameters || [];

  if (state.vizTab === "3d") {
    const hudText = document.getElementById("hud-3d-text");
    const lblTime = document.getElementById("lbl-3d-time");
    const slider = document.getElementById("slider-3d-time");
    const totalH = state.orbitHistory.length ? (state.orbitHistory[state.orbitHistory.length - 1].t_s || 0) / 3600 : 0;

    active3DViewer = new Orbit3DViewer(canvas, {
      onTimeChange: (pt, frac) => {
        if (!pt) return;
        const h = (pt.t_s || 0) / 3600;
        const vMag = Math.hypot(pt.vx || 0, pt.vy || 0, pt.vz || 0);
        if (slider) slider.value = Math.round(frac * 1000);
        if (lblTime) lblTime.textContent = `${h.toFixed(1)}h / ${totalH.toFixed(1)}h`;
        if (hudText) {
          hudText.textContent = `t=${h.toFixed(2)}h | ${pt.phase} | a=${pt.a_km.toFixed(1)}km | i=${pt.i_deg.toFixed(2)}° | λ=${pt.lon.toFixed(1)}°E | V=${vMag.toFixed(2)}km/s`;
        }
      },
    });
    active3DViewer.setData({ config: state.config, points: state.orbitHistory, burns });

    // Render burn tick markers on timeline
    const ticksEl = document.getElementById("ticks-3d");
    if (ticksEl && totalH > 0) {
      ticksEl.innerHTML = burns.map((b) => {
        const pct = Math.min(99, Math.max(0, (((Number(b.burn_start_min) || 0) / 60) / totalH) * 100));
        return `<div class="timeline-tick" style="left:${pct.toFixed(1)}%;" title="MV${b.maneuver_index} (${fmt(b.burn_start_min, 1)} min)"></div>`;
      }).join("");
    }

    // Frame & camera buttons
    document.querySelectorAll("[data-3d-frame]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-3d-frame]").forEach((x) => x.classList.remove("active"));
        btn.classList.add("active");
        active3DViewer.setFrame(btn.dataset["3dFrame"]);
      });
    });
    document.querySelectorAll("[data-3d-preset]").forEach((btn) => {
      btn.addEventListener("click", () => active3DViewer.setPreset(btn.dataset["3dPreset"]));
    });
    document.querySelectorAll("[data-3d-layer]").forEach((chk) => {
      chk.addEventListener("change", () => {
        chk.parentElement.classList.toggle("on", chk.checked);
        active3DViewer.setLayer(chk.dataset["3dLayer"], chk.checked);
      });
    });

    const btnPlay = document.getElementById("btn-3d-play");
    if (btnPlay) {
      btnPlay.addEventListener("click", () => {
        if (!state.orbitHistory.length) {
          showToast("请先运行一次连续推力优化生成轨迹历史后再回放。", "info");
          return;
        }
        const playing = active3DViewer.togglePlay();
        btnPlay.textContent = playing ? "⏸ 暂停" : "▶ 播放";
      });
    }
    const selSpeed = document.getElementById("sel-3d-speed");
    if (selSpeed) selSpeed.addEventListener("change", () => { active3DViewer.speed = Number(selSpeed.value) || 1000; });
    if (slider) slider.addEventListener("input", () => active3DViewer.setProgressFraction(Number(slider.value) / 1000));

    const btnFs = document.getElementById("btn-3d-fullscreen");
    const cardEl = document.getElementById("primary-viz-card");
    if (btnFs && cardEl) {
      const setFullscreen = (on) => {
        cardEl.classList.toggle("fullscreen-card", on);
        btnFs.textContent = on ? "✕ 退出全屏 (Esc)" : "全屏";
        btnFs.classList.toggle("btn-amber", on);
        setTimeout(() => active3DViewer && active3DViewer.resize(), 40);
      };
      btnFs.addEventListener("click", () => {
        setFullscreen(!cardEl.classList.contains("fullscreen-card"));
      });
      const onKeyDown = (e) => {
        if (e.key === "Escape" && cardEl.classList.contains("fullscreen-card")) {
          setFullscreen(false);
        }
      };
      window.addEventListener("keydown", onKeyDown);
      const origDestroy = active3DViewer.destroy.bind(active3DViewer);
      active3DViewer.destroy = () => {
        window.removeEventListener("keydown", onKeyDown);
        origDestroy();
      };
    }
  } else if (state.vizTab === "evo") {
    renderOrbitEvolutionChart(canvas, tooltip, { points: state.orbitHistory, burns, metric: state.evoMetric });
  } else if (state.vizTab === "2d") {
    renderOrbit2DChart(canvas, tooltip, {
      points: state.orbitHistory,
      burns,
      config: state.config,
      satName: state.runOptions.satellite_name,
    });
  }
}

function renderStrategyTableHtml() {
  const opt = state.optimizeResult;
  const cont = opt?.hpop?.continuous_result || opt?.continuous_result || null;
  const burns = cont?.parameters || [];
  const plan = state.planResult;

  if (state.tableTab === "continuous") {
    if (!burns.length) {
      return `<div class="empty-state">尚未生成连续推力方案，请点击右上角「<strong>运行连续推力优化</strong>」。</div>`;
    }
    const rows = burns.map((b) => {
      const ok = b.duration_ok !== false && b.longitude_ok !== false;
      return `<tr>
        <td><strong>MV${b.maneuver_index}</strong></td>
        <td class="text-col left">${b.position_label || "—"} / 第${b.flight_revolution || 0}圈</td>
        <td>${fmt(b.burn_start_min, 2)}</td>
        <td>${fmt(b.settle_duration_min, 2)} + ${fmt(b.orbit_control_duration_min, 2)}</td>
        <td class="text-col">${b.attitude_mode || "local_horizontal_yaw"} (${fmt(b.yaw_angle_deg, 2)}°)</td>
        <td>${fmt(b.ignition_longitude_deg_e, 2)} / ${fmt(b.cutoff_longitude_deg_e, 2)}</td>
        <td>${fmt(b.delta_v_mps, 2)}</td>
        <td>${fmt(b.post_a_km, 2)}</td>
        <td>${fmt(b.post_e, 5)}</td>
        <td>${fmt(b.post_i_deg, 3)}</td>
        <td>${fmt(b.post_raan_deg, 2)}</td>
        <td>${fmt(b.propellant_kg, 2)} / ${fmt(b.post_mass_kg, 2)}</td>
        <td><span class="pill ${ok ? "pill-emerald" : "pill-crimson"}">${ok ? "PASS" : "越界"}</span></td>
      </tr>`;
    }).join("");
    return `
      <table class="data-table">
        <thead><tr>
          <th>序号</th><th class="left">拱点 / 圈次</th><th>点火时刻 (min)</th><th>沉底+主推 (min)</th>
          <th>姿态律 & 偏航角</th><th>点火/关机经度 (°E)</th><th>ΔV (m/s)</th>
          <th>推后 a (km)</th><th>推后 e</th><th>推后 i (°)</th><th>RAAN (°)</th><th>消耗/剩余 (kg)</th><th>状态</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  if (state.tableTab === "qseq") {
    const list = state.qSequences.length ? state.qSequences : (cont?.q_sequence_evaluations || []);
    if (!list.length) {
      return `<div class="empty-state">尚未筛选候选相位序列，请点击顶部「<strong>筛选 q 序列</strong>」。</div>`;
    }
    const rows = list.map((item, idx) => {
      const seq = item.q_sequence || item.sequence || [];
      const prop = item.total_propellant_kg ?? item.propellant_kg ?? item.objective_delta_g_kg;
      const passed = item.hard_constraint_passed ?? item.feasible ?? true;
      return `<tr>
        <td>#${idx + 1}</td>
        <td class="left">[${Array.isArray(seq) ? seq.join(", ") : seq}]</td>
        <td>${fmt(prop, 2)}</td>
        <td>${fmt(item.total_delta_v_mps ?? item.delta_v_mps, 2)}</td>
        <td>${fmt(item.total_time_hours ?? (item.total_elapsed_min ? item.total_elapsed_min / 60 : null), 2)}</td>
        <td><span class="pill ${passed ? "pill-emerald" : "pill-amber"}">${passed ? "可行" : "约束告警"}</span></td>
        <td>
          <button class="btn btn-sm" data-adopt-q='${JSON.stringify(seq)}' data-adopt-act="plan">脉冲规划</button>
          <button class="btn btn-cyan btn-sm" data-adopt-q='${JSON.stringify(seq)}' data-adopt-act="opt">采用并优化</button>
        </td>
      </tr>`;
    }).join("");
    return `
      <table class="data-table">
        <thead><tr>
          <th>排名</th><th class="left">候选相位序列 q</th><th>估算推进剂 (kg)</th><th>总 ΔV (m/s)</th><th>历时 (h)</th><th>状态</th><th>操作</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  if (state.tableTab === "pulse") {
    const pBurns = plan?.burns || [];
    if (!pBurns.length) {
      return `<div class="empty-state">尚未生成脉冲规划结果，请点击顶部「<strong>脉冲规划</strong>」。</div>`;
    }
    const rows = pBurns.map((b) => `<tr>
      <td><strong>MV${b.index}</strong></td>
      <td class="text-col left">${b.position_label || b.apsis} / 第${b.flight_revolution || 0}圈</td>
      <td>${fmt(b.elapsed_min, 2)}</td>
      <td class="text-col">${b.beijing_time || "—"}</td>
      <td>${fmt(b.longitude_deg_e, 2)}</td>
      <td>${fmt(b.delta_v_mps, 2)}</td>
      <td>${fmt(b.alpha_deg, 2)}</td>
      <td>${fmt(b.total_burn_time_min, 2)}</td>
      <td>${fmt(b.post_a_km, 2)}</td>
      <td>${fmt(b.post_e, 5)}</td>
      <td>${fmt(b.post_i_deg, 3)}</td>
      <td>${fmt(b.propellant_kg, 2)}</td>
      <td><span class="pill ${b.duration_ok && b.longitude_ok ? "pill-emerald" : "pill-crimson"}">${b.duration_ok && b.longitude_ok ? "PASS" : "越界"}</span></td>
    </tr>`).join("");
    return `
      <table class="data-table">
        <thead><tr>
          <th>序号</th><th class="left">拱点 / 圈次</th><th>历时 (min)</th><th>北京时间</th><th>经度 (°E)</th>
          <th>ΔV (m/s)</th><th>偏航 α (°)</th><th>估算时长 (min)</th><th>推后 a (km)</th><th>推后 e</th><th>推后 i (°)</th><th>推进剂 (kg)</th><th>校验</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  // Hard constraint checks
  const checks = buildHardConstraintChecks();
  if (!checks.length) {
    return `<div class="empty-state">运行脉冲规划或连续推力优化后展示逐项硬约束核验清单。</div>`;
  }
  const rows = checks.map((c, idx) => `<tr>
    <td>#${idx + 1}</td>
    <td class="text-col left">${c.item}</td>
    <td class="left">${c.requirement}</td>
    <td class="text-col left">${c.result}</td>
    <td><span class="pill ${c.passed ? "pill-emerald" : "pill-crimson"}">${c.passed ? "PASS" : "FAIL"}</span></td>
  </tr>`).join("");
  return `
    <table class="data-table">
      <thead><tr><th>#</th><th class="left">核验项</th><th class="left">约束要求 / 容差</th><th class="left">实测结果</th><th>状态</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ============================================================================
// Module 2: HPOP Verify & Refine
// ============================================================================
function renderHpopModule(stage) {
  const hf = state.hpopForm;
  const hr = state.hpopResult;
  const beforeComp = hr?.before_comparison || hr?.comparison || null;
  const afterComp = hr?.after_comparison || null;
  const activeComp = afterComp || beforeComp;
  const j2T = activeComp?.j2_terminal || null;
  const hpT = activeComp?.hpop_terminal || null;
  const bT = beforeComp?.hpop_terminal || null;
  const burns = hr?.continuous_result?.parameters || [];
  const diffs = activeComp?.per_burn_diffs || [];
  const lonDiag = activeComp?.longitude_window_diagnostics || [];

  stage.innerHTML = `
    <section class="config-col">
      <div class="config-col-header">
        <div class="config-col-title-row">
          <span style="font-weight:600; font-size:13px;">HPOP 高精度力学模型配置</span>
          <span class="pill pill-cyan mono">EGM2008 + SPICE</span>
        </div>
      </div>
      <div class="config-scroll">
        <div class="param-card">
          <div class="param-card-head"><span class="param-card-title">地球非球形引力 (EGM2008)</span><span class="mono" style="color:#38bdf8;">${hf.gravity_lmax} × ${hf.gravity_lmax}</span></div>
          <input type="range" min="0" max="12" step="1" data-hf="gravity_lmax" value="${hf.gravity_lmax}" />
          <div style="font-size:11px; color:#94a3b8;">地球定向分级回退：<span class="mono" style="color:#34d399;">ITRF93 → IAU_EARTH → GMST</span></div>
        </div>

        <div class="param-card">
          <div class="param-card-head"><span class="param-card-title">三体引力与太阳光压 (SRP)</span></div>
          <div class="toggle-row"><span><strong>日月三体引力</strong> (de440s.bsp)</span><label class="switch"><input type="checkbox" data-hf-bool="third_body_enabled" ${hf.third_body_enabled ? "checked" : ""} /><span class="switch-slider"></span></label></div>
          <div class="toggle-row"><span><strong>球面太阳光压 (SRP)</strong></span><label class="switch"><input type="checkbox" data-hf-bool="srp_enabled" ${hf.srp_enabled ? "checked" : ""} /><span class="switch-slider"></span></label></div>
          <div class="toggle-row"><span><strong>地月柱形影区模型</strong></span><label class="switch"><input type="checkbox" data-hf-bool="srp_shadow_enabled" ${hf.srp_shadow_enabled ? "checked" : ""} /><span class="switch-slider"></span></label></div>
          <div class="grid-2">
            <div class="field"><label class="field-label"><span>迎光面积</span><span class="field-unit">m²</span></label><input type="number" step="0.5" data-hf="srp_area_m2" value="${hf.srp_area_m2}" /></div>
            <div class="field"><label class="field-label"><span>光压反射系数 Cr</span></label><input type="number" step="0.05" data-hf="srp_cr" value="${hf.srp_cr}" /></div>
          </div>
        </div>

        <div class="param-card">
          <div class="param-card-head"><span class="param-card-title">大气阻力与导出设置</span></div>
          <div class="toggle-row"><span><strong>启用大气阻力</strong> (&lt; 2000 km)</span><label class="switch"><input type="checkbox" data-hf-bool="drag_enabled" ${hf.drag_enabled ? "checked" : ""} /><span class="switch-slider"></span></label></div>
          <div class="grid-2">
            <div class="field"><label class="field-label"><span>阻力面积</span><span class="field-unit">m²</span></label><input type="number" step="0.5" data-hf="drag_area_m2" value="${hf.drag_area_m2}" /></div>
            <div class="field"><label class="field-label"><span>阻力系数 Cd</span></label><input type="number" step="0.1" data-hf="drag_cd" value="${hf.drag_cd}" /></div>
          </div>
          <div class="field">
            <label class="field-label"><span>HPOP STK .e 坐标系</span></label>
            <select data-hf-str="coordinate_system">
              <option value="Fixed" ${hf.coordinate_system === "Fixed" ? "selected" : ""}>Fixed (地球固连)</option>
              <option value="J2000" ${hf.coordinate_system === "J2000" ? "selected" : ""}>J2000 (惯性系)</option>
            </select>
          </div>
          <div class="toggle-row"><span><strong>同步导出 HPOP Excel</strong></span><label class="switch"><input type="checkbox" data-hf-bool="export_xlsx" ${hf.export_xlsx ? "checked" : ""} /><span class="switch-slider"></span></label></div>
        </div>

        <details class="accordion">
          <summary><span>高级积分容差 (rtol / atol / 缓存)</span><span class="acc-arrow">▶</span></summary>
          <div class="accordion-body">
            <div class="grid-2">
              <div class="field"><label class="field-label"><span>coast_rtol</span></label><input type="text" data-hf="coast_rtol" value="${hf.coast_rtol}" /></div>
              <div class="field"><label class="field-label"><span>coast_atol</span></label><input type="text" data-hf="coast_atol" value="${hf.coast_atol}" /></div>
            </div>
            <div class="field"><label class="field-label"><span>天体星历缓存步长</span><span class="field-unit">s</span></label><input type="number" step="30" data-hf="body_cache_step_s" value="${hf.body_cache_step_s}" /></div>
          </div>
        </details>

        <div style="display:flex; gap:8px; margin-top:4px;">
          <button class="btn" id="btn-hpop-verify" style="flex:1;">执行 HPOP 验算</button>
          <button class="btn btn-primary" id="btn-hpop-refine" style="flex:1.25;">执行 HPOP 精修</button>
        </div>
      </div>
    </section>

    <section class="canvas-col">
      ${!state.optimizeResult?.continuous_result ? `<div class="banner banner-amber"><span>提示：请先在「策略规划与优化」执行一次连续推力优化，生成 J2 基准策略后再运行 HPOP 验算或差分修正精修。</span><button class="btn btn-primary btn-sm" id="btn-goto-strategy">去运行优化</button></div>` : ""}

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label"><span>地球固连系实际帧</span></div>
          <div class="kpi-value emerald">${activeComp?.earth_fixed_frame || "待计算"}</div>
          <div class="kpi-sub">SPICE 分级定向帧</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>终端半长轴误差 Δa</span><span class="mono">km</span></div>
          <div class="kpi-value cyan">${hpT ? `${afterComp && bT ? `${fmt(bT.a_err_km, 2)} → ` : ""}${fmt(hpT.a_err_km, 3)}` : "—"}</div>
          <div class="kpi-sub">容差 ±${state.config.terminal_tolerance?.a_km ?? 1.0} km</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>终端偏心率 e</span></div>
          <div class="kpi-value">${hpT ? `${afterComp && bT ? `${fmt(bT.post_e, 5)} → ` : ""}${fmt(hpT.post_e, 5)}` : "—"}</div>
          <div class="kpi-sub">目标 ${fmt(state.config.target?.e, 4)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>终端倾角与经度偏差</span></div>
          <div class="kpi-value">${hpT ? `Δi ${fmt(hpT.i_err_deg, 3)}°` : "—"}</div>
          <div class="kpi-sub">${hpT ? `Δλ ${fmt(hpT.lon_err_deg, 4)}° · RAAN ${fmt(hpT.post_raan_deg, 2)}°` : "等待 HPOP 结果"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>HPOP 总推进剂消耗</span><span class="mono">kg</span></div>
          <div class="kpi-value amber">${hpT ? fmt(hpT.total_propellant_kg, 2) : "—"}</div>
          <div class="kpi-sub">${hpT && j2T ? `相对 J2 ${hpT.total_propellant_kg - j2T.total_propellant_kg >= 0 ? "+" : ""}${fmt(hpT.total_propellant_kg - j2T.total_propellant_kg, 2)} kg` : "—"}</div>
        </div>
      </div>

      <div class="viz-row">
        <div class="card">
          <div class="card-header"><span class="card-title">HPOP 精修前后终端偏差收敛对比</span></div>
          <div class="chart-stage"><canvas id="hpop-conv-canvas" class="chart-canvas"></canvas></div>
        </div>
        <div class="card">
          <div class="card-header"><span class="card-title">逐次点火经度窗口安全裕度诊断</span></div>
          <div class="chart-stage"><canvas id="hpop-lon-canvas" class="chart-canvas"></canvas></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">HPOP 逐次点火参数与 J2 偏差对比表</span>
          <div style="display:flex; gap:6px;">
            ${hr?.artifacts?.ephemeris_path ? `<a class="btn btn-cyan btn-sm" href="${downloadUrl(hr.artifacts.ephemeris_path)}" style="text-decoration:none;">下载 HPOP .e</a>` : ""}
            ${hr?.artifacts?.xlsx_path ? `<a class="btn btn-emerald btn-sm" href="${downloadUrl(hr.artifacts.xlsx_path)}" style="text-decoration:none;">下载 HPOP Excel</a>` : ""}
          </div>
        </div>
        <div class="table-wrap">
          ${burns.length ? `
            <table class="data-table">
              <thead><tr>
                <th>序号</th><th>点火调整 Δt (s)</th><th>偏航调整 Δψ (°)</th><th>精修点火 (min)</th><th>精修偏航 (°)</th>
                <th>推后 a (km)</th><th>推后 e</th><th>推后 i (°)</th><th>关机经度 (°E)</th><th>位置差 (km)</th><th>消耗 (kg)</th><th>状态</th>
              </tr></thead>
              <tbody>
                ${burns.map((b, idx) => {
                  const d = diffs[idx] || {};
                  const ok = b.duration_ok !== false && b.longitude_ok !== false;
                  return `<tr>
                    <td><strong>MV${b.maneuver_index}</strong></td>
                    <td>${fmt(d.delta_burn_start_s, 2)}</td>
                    <td>${fmt(d.delta_yaw_deg, 4)}</td>
                    <td>${fmt(b.burn_start_min, 2)}</td>
                    <td>${fmt(b.yaw_angle_deg, 3)}</td>
                    <td>${fmt(b.post_a_km, 2)}</td>
                    <td>${fmt(b.post_e, 5)}</td>
                    <td>${fmt(b.post_i_deg, 3)}</td>
                    <td>${fmt(b.cutoff_longitude_deg_e, 2)}</td>
                    <td>${fmt(d.cutoff_position_diff_km, 2)}</td>
                    <td>${fmt(b.propellant_kg, 2)}</td>
                    <td><span class="pill ${ok ? "pill-emerald" : "pill-crimson"}">${ok ? "PASS" : "越界"}</span></td>
                  </tr>`;
                }).join("")}
              </tbody>
            </table>` : `<div class="empty-state">点击左侧「执行 HPOP 验算」或「执行 HPOP 精修」查看高精度对比数据。</div>`}
        </div>
      </div>
    </section>
  `;

  renderHpopConvergenceChart(document.getElementById("hpop-conv-canvas"), { beforeComp, afterComp, config: state.config });
  renderLongitudeMarginChart(document.getElementById("hpop-lon-canvas"), { diagnostics: lonDiag, config: state.config });

  stage.querySelectorAll("[data-hf]").forEach((el) => {
    el.addEventListener("input", () => {
      hf[el.dataset.hf] = Number(el.value);
      if (el.dataset.hf === "gravity_lmax") renderCurrentModule(true);
    });
  });
  stage.querySelectorAll("[data-hf-bool]").forEach((el) => {
    el.addEventListener("change", () => { hf[el.dataset.hfBool] = el.checked; });
  });
  stage.querySelectorAll("[data-hf-str]").forEach((el) => {
    el.addEventListener("change", () => { hf[el.dataset.hfStr] = el.value; });
  });
  document.getElementById("btn-hpop-verify").addEventListener("click", () => handleRunHpop("verify"));
  document.getElementById("btn-hpop-refine").addEventListener("click", () => handleRunHpop("refine"));
  const btnGo = document.getElementById("btn-goto-strategy");
  if (btnGo) btnGo.addEventListener("click", () => switchModule("strategy"));
}

// ============================================================================
// Module 3: In-Orbit Contingency Replanning
// ============================================================================
function renderReplanModule(stage) {
  const rf = state.replanForm;
  const rr = state.replanResult;
  const fDiag = rr?.fault_diagnostics || null;
  const cmp = rr?.baseline_vs_replan || null;
  const finalCont = rr?.hpop?.continuous_result || rr?.continuous_result || null;
  const burns = finalCont?.parameters || [];
  const artifacts = rr?.hpop?.artifacts || rr?.artifacts || null;

  stage.innerHTML = `
    <section class="config-col">
      <div class="config-col-header">
        <div class="config-col-title-row">
          <span style="font-weight:600; font-size:13px;">在轨应急重规划配置</span>
        </div>
        <div class="segmented full">
          <button type="button" data-rp-mode="fault" class="${state.replanMode === "fault" ? "active" : ""}">故障注入模拟</button>
          <button type="button" data-rp-mode="state" class="${state.replanMode === "state" ? "active" : ""}">中途实测状态续算</button>
        </div>
      </div>
      <div class="config-scroll">
        ${state.replanMode === "fault" ? `
          <div class="param-card">
            <div class="param-card-head"><span class="param-card-title">故障类型与注入参数</span></div>
            <div class="segmented full">
              <button type="button" data-ft="early_cutoff" class="${rf.fault_type === "early_cutoff" ? "active" : ""}">提前关机</button>
              <button type="button" data-ft="thrust_degradation" class="${rf.fault_type === "thrust_degradation" ? "active" : ""}">推力降级</button>
              <button type="button" data-ft="missed_burn" class="${rf.fault_type === "missed_burn" ? "active" : ""}">漏点</button>
            </div>
            <div class="grid-2">
              <div class="field"><label class="field-label"><span>故障点火序号 MV</span></label><input type="number" min="1" max="8" step="1" data-rf="burn_index" value="${rf.burn_index}" /></div>
              <div class="field">
                <label class="field-label"><span>故障段动力学</span></label>
                <select data-rf-str="dynamics">
                  <option value="hpop" ${rf.dynamics === "hpop" ? "selected" : ""}>HPOP</option>
                  <option value="j2" ${rf.dynamics === "j2" ? "selected" : ""}>J2</option>
                </select>
              </div>
            </div>
            ${rf.fault_type === "early_cutoff" ? `
              <div class="field">
                <label class="field-label"><span>实际有效推力比例</span><span class="field-unit">${Math.round(rf.actual_duration_ratio * 100)}%</span></label>
                <input type="range" min="0.1" max="0.95" step="0.05" data-rf="actual_duration_ratio" value="${rf.actual_duration_ratio}" />
              </div>` : ""}
            ${rf.fault_type === "thrust_degradation" ? `
              <div class="field"><label class="field-label"><span>推力降级比例 thrust_scale</span></label><input type="number" step="0.05" min="0.2" max="1" data-rf="thrust_scale" value="${rf.thrust_scale}" /></div>
              <div class="toggle-row"><span><strong>降级持续影响后续点火</strong></span><label class="switch"><input type="checkbox" data-rf-bool="persist_remaining" ${rf.persist_remaining ? "checked" : ""} /><span class="switch-slider"></span></label></div>` : ""}
            ${rf.fault_type === "missed_burn" ? `
              <div class="field"><label class="field-label"><span>漏点最小延后圈数</span><span class="field-unit">rev</span></label><input type="number" min="1" max="5" step="1" data-rf="min_delay_revs" value="${rf.min_delay_revs}" /></div>` : ""}
          </div>
        ` : `
          <div class="param-card">
            <div class="param-card-head"><span class="param-card-title">中途实测状态注入 (4 格式)</span></div>
            <div class="segmented full">
              <button type="button" data-rs-type="keplerian" class="${rf.state_input_type === "keplerian" ? "active" : ""}">开普勒</button>
              <button type="button" data-rs-type="cartesian_j2000" class="${rf.state_input_type === "cartesian_j2000" ? "active" : ""}">J2000</button>
              <button type="button" data-rs-type="cartesian_ecef" class="${rf.state_input_type === "cartesian_ecef" ? "active" : ""}">ECEF</button>
              <button type="button" data-rs-type="tle" class="${rf.state_input_type === "tle" ? "active" : ""}">TLE</button>
            </div>
            <div class="grid-2">
              <div class="field"><label class="field-label"><span>实测历元 UTC</span></label><input type="text" data-rf-str="t_current_utc" value="${rf.t_current_utc}" /></div>
              <div class="field"><label class="field-label"><span>当前剩余质量</span><span class="field-unit">kg</span></label><input type="number" step="1" data-rf="remaining_mass_kg" value="${rf.remaining_mass_kg}" /></div>
            </div>
            <div class="field"><label class="field-label"><span>已完成点火次数</span></label><input type="number" min="0" max="8" step="1" data-rf="completed_burn_count" value="${rf.completed_burn_count}" /></div>
            ${rf.state_input_type === "keplerian" ? `
              <div class="grid-2">
                <div class="field"><label class="field-label"><span>a</span><span class="field-unit">km</span></label><input type="number" step="0.1" data-rf="a_km" value="${rf.a_km}" /></div>
                <div class="field"><label class="field-label"><span>e</span></label><input type="number" step="0.0001" data-rf="e" value="${rf.e}" /></div>
                <div class="field"><label class="field-label"><span>i</span><span class="field-unit">deg</span></label><input type="number" step="0.01" data-rf="i_deg" value="${rf.i_deg}" /></div>
                <div class="field"><label class="field-label"><span>λΩ</span><span class="field-unit">deg</span></label><input type="number" step="0.01" data-rf="lon_node_deg" value="${rf.lon_node_deg}" /></div>
                <div class="field"><label class="field-label"><span>ω</span><span class="field-unit">deg</span></label><input type="number" step="0.01" data-rf="argp_deg" value="${rf.argp_deg}" /></div>
                <div class="field"><label class="field-label"><span>M</span><span class="field-unit">deg</span></label><input type="number" step="0.01" data-rf="mean_anomaly_deg" value="${rf.mean_anomaly_deg}" /></div>
              </div>` : rf.state_input_type === "tle" ? `
              <div class="field"><label class="field-label"><span>TLE Line 1</span></label><input type="text" data-rf-str="tle_line1" value="${rf.tle_line1}" /></div>
              <div class="field"><label class="field-label"><span>TLE Line 2</span></label><input type="text" data-rf-str="tle_line2" value="${rf.tle_line2}" /></div>` : `
              <div class="grid-3">
                <div class="field"><label class="field-label"><span>Rx</span></label><input type="number" step="any" data-rf-vec="r_km:0" value="${rf.r_km[0]}" /></div>
                <div class="field"><label class="field-label"><span>Ry</span></label><input type="number" step="any" data-rf-vec="r_km:1" value="${rf.r_km[1]}" /></div>
                <div class="field"><label class="field-label"><span>Rz</span></label><input type="number" step="any" data-rf-vec="r_km:2" value="${rf.r_km[2]}" /></div>
                <div class="field"><label class="field-label"><span>Vx</span></label><input type="number" step="any" data-rf-vec="v_km_s:0" value="${rf.v_km_s[0]}" /></div>
                <div class="field"><label class="field-label"><span>Vy</span></label><input type="number" step="any" data-rf-vec="v_km_s:1" value="${rf.v_km_s[1]}" /></div>
                <div class="field"><label class="field-label"><span>Vz</span></label><input type="number" step="any" data-rf-vec="v_km_s:2" value="${rf.v_km_s[2]}" /></div>
              </div>`}
          </div>
        `}

        <div class="param-card">
          <div class="param-card-head"><span class="param-card-title">恢复策略与精修选项</span></div>
          <div class="grid-2">
            <div class="field">
              <label class="field-label"><span>剩余点火次数</span></label>
              <select data-rf-str="remaining_burn_count">
                <option value="auto" ${rf.remaining_burn_count === "auto" ? "selected" : ""}>auto (自动含+1恢复)</option>
                ${[2, 3, 4, 5, 6].map((n) => `<option value="${n}" ${String(rf.remaining_burn_count) === String(n) ? "selected" : ""}>指定 ${n} 次</option>`).join("")}
              </select>
            </div>
            <div class="field">
              <label class="field-label"><span>HPOP 后处理</span></label>
              <select data-rf-str="hpop_mode">
                <option value="none" ${rf.hpop_mode === "none" ? "selected" : ""}>无 (仅 J2)</option>
                <option value="verify" ${rf.hpop_mode === "verify" ? "selected" : ""}>HPOP 验算</option>
                <option value="refine" ${rf.hpop_mode === "refine" ? "selected" : ""}>HPOP 精修</option>
              </select>
            </div>
            <div class="field"><label class="field-label"><span>最大候选序列</span></label><input type="number" min="1" max="20" step="1" data-rf="max_candidates" value="${rf.max_candidates}" /></div>
            <div class="field">
              <label class="field-label"><span>星历坐标系</span></label>
              <select data-rf-str="coordinate_system">
                <option value="Fixed" ${rf.coordinate_system === "Fixed" ? "selected" : ""}>Fixed</option>
                <option value="J2000" ${rf.coordinate_system === "J2000" ? "selected" : ""}>J2000</option>
              </select>
            </div>
          </div>
        </div>

        ${(() => {
          const baseWin = state.config?.longitude?.planning_window_degE || [45, 175];
          const curWin = Array.isArray(rf.planning_window_degE) && rf.planning_window_degE.length >= 2 ? rf.planning_window_degE : baseWin;
          const pMap = rf.per_burn_windows_degE || {};
          const keys = Object.keys(pMap).map((k) => parseInt(k, 10)).filter((n) => Number.isFinite(n) && n >= 1);
          const baseCount = rf.remaining_burn_count === "auto" ? Math.max(4, rr?.remaining_burn_count || 4) : Number(rf.remaining_burn_count);
          const rowCount = Math.max(2, Math.min(8, Math.max(baseCount, ...keys, 0) + (rf.per_burn_rows_extra || 0)));
          const rowsHtml = Array.from({ length: rowCount }, (_, i) => {
            const idx = i + 1;
            const k = String(idx);
            const hasOv = Array.isArray(pMap[k]) && pMap[k].length >= 2;
            const lo = hasOv ? pMap[k][0] : curWin[0];
            const hi = hasOv ? pMap[k][1] : curWin[1];
            return `
              <div style="display:grid; grid-template-columns: 56px 1fr 14px 1fr; align-items:center; gap:5px; padding:3px 0;">
                <label style="display:flex; align-items:center; gap:5px; font-size:11px; cursor:pointer; color:${hasOv ? "#38bdf8" : "#94a3b8"};">
                  <input type="checkbox" data-rp-lon-enable="${idx}" ${hasOv ? "checked" : ""} style="accent-color:#38bdf8; margin:0;" />
                  <span class="mono" style="font-weight:600;">R${idx}</span>
                </label>
                <input type="number" step="1" data-rp-lon-val="${idx}:0" value="${lo}" style="padding:3px 6px; font-size:11px; ${hasOv ? "border-color:rgba(56,189,248,0.5);" : "opacity:0.6;"}" />
                <span style="text-align:center; color:#64748b; font-size:11px;">~</span>
                <input type="number" step="1" data-rp-lon-val="${idx}:1" value="${hi}" style="padding:3px 6px; font-size:11px; ${hasOv ? "border-color:rgba(56,189,248,0.5);" : "opacity:0.6;"}" />
              </div>`;
          }).join("");
          return `
            <div class="param-card">
              <div class="param-card-head">
                <span class="param-card-title">后续恢复点火可测控范围 (°E)</span>
                <span class="pill ${keys.length ? "pill-cyan" : ""}" style="padding:1px 6px; font-size:10px;">${keys.length ? `独立 ${keys.length} 次` : "继承全局"}</span>
              </div>
              <div class="grid-2">
                <div class="field"><label class="field-label"><span>应急默认下限</span><span class="field-unit">°E</span></label><input type="number" step="1" data-rp-gwin="0" value="${curWin[0]}" /></div>
                <div class="field"><label class="field-label"><span>应急默认上限</span><span class="field-unit">°E</span></label><input type="number" step="1" data-rp-gwin="1" value="${curWin[1]}" /></div>
              </div>
              <div style="display:flex; align-items:center; justify-content:space-between; gap:6px;">
                <span style="font-size:10.5px; color:#64748b;">按恢复次序 R1..RN 独立指定可测控经度区间</span>
                <div style="display:flex; gap:4px;">
                  <button type="button" class="btn btn-sm" id="btn-rp-lon-all" style="height:22px; padding:0 6px; font-size:10px;">全部独立</button>
                  <button type="button" class="btn btn-sm" id="btn-rp-lon-add" style="height:22px; padding:0 6px; font-size:10px;">+次序</button>
                  <button type="button" class="btn btn-sm" id="btn-rp-lon-clear" style="height:22px; padding:0 6px; font-size:10px;">清空</button>
                </div>
              </div>
              <div style="background:var(--bg-deep); border:1px solid var(--border-hairline); border-radius:6px; padding:6px 8px;">
                <div style="display:grid; grid-template-columns: 56px 1fr 14px 1fr; gap:5px; font-size:10px; color:#64748b; padding-bottom:4px; border-bottom:1px solid rgba(35,48,74,0.5); margin-bottom:3px;">
                  <span>恢复次</span><span style="text-align:right;">下限 (°E)</span><span></span><span style="text-align:right;">上限 (°E)</span>
                </div>
                ${rowsHtml}
              </div>
            </div>`;
        })()}

        <button class="btn btn-primary" id="btn-run-replan" style="width:100%; height:36px;">启动在轨应急重规划</button>
      </div>
    </section>

    <section class="canvas-col">
      ${fDiag ? `
        <div class="banner banner-amber">
          <div class="mono" style="font-size:12px;">
            <strong style="color:#fbbf24;">故障诊断 [${fDiag.fault_type} @ MV${fDiag.fault_burn_index}]</strong> ·
            故障时刻 ${fDiag.fault_epoch_utc} (${fmt(fDiag.fault_elapsed_min, 1)} min) ·
            故障后 a=${fmt(fDiag.post_fault_orbit?.a_km, 1)} km, e=${fmt(fDiag.post_fault_orbit?.e, 4)}, i=${fmt(fDiag.post_fault_orbit?.i_deg, 2)}° ·
            剩余质量 ${fmt(fDiag.post_fault_orbit?.mass_kg, 2)} kg
          </div>
        </div>` : ""}

      <div class="kpi-grid cols-4">
        <div class="kpi-card">
          <div class="kpi-label"><span>恢复剩余点火次数</span></div>
          <div class="kpi-value cyan">${rr ? `${rr.remaining_burn_count} 次` : "—"}</div>
          <div class="kpi-sub">${cmp ? `总任务 ${cmp.total_burns_after_recovery} 次 (新增 ${cmp.added_burns >= 0 ? "+" : ""}${cmp.added_burns})` : "等待应急求解"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>推进剂增量代价</span><span class="mono">kg</span></div>
          <div class="kpi-value amber">${cmp ? `${cmp.delta_propellant_kg >= 0 ? "+" : ""}${fmt(cmp.delta_propellant_kg, 2)}` : (finalCont ? fmt(finalCont.total_propellant_kg, 2) : "—")}</div>
          <div class="kpi-sub">${cmp ? `总耗 ${fmt(cmp.replan_total_propellant_kg, 2)} vs 标称 ${fmt(cmp.baseline_total_propellant_kg, 2)}` : "剩余段推进剂"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>预计定点到达时刻</span></div>
          <div class="kpi-value" style="font-size:14px;">${rr?.arrival_utc || "—"}</div>
          <div class="kpi-sub">${cmp ? `较标称 ${cmp.delta_arrival_hours >= 0 ? "+" : ""}${fmt(cmp.delta_arrival_hours, 2)} h` : "UTC 到达历元"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>恢复方案硬约束</span></div>
          <div class="kpi-value ${finalCont?.hard_constraint_passed ? "emerald" : (finalCont ? "crimson" : "")}">${finalCont ? (finalCont.hard_constraint_passed ? "PASS" : "未通过") : "—"}</div>
          <div class="kpi-sub">${rr ? `模式 ${rr.mission_mode}` : "—"}</div>
        </div>
      </div>

      <div class="viz-row equal">
        <div class="card">
          <div class="card-header"><span class="card-title">标称轨迹 vs 应急恢复半长轴演化对比</span></div>
          <div class="chart-stage"><canvas id="replan-compare-canvas" class="chart-canvas"></canvas></div>
        </div>
        <div class="card">
          <div class="card-header"><span class="card-title">应急恢复 3D 轨道视图（虚线标称 / 青色恢复）</span></div>
          <div class="chart-stage"><canvas id="replan-3d-canvas" class="chart-canvas"></canvas></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">应急恢复剩余点火计划 (${burns.length} 次)</span>
          <div style="display:flex; gap:6px;">
            ${artifacts?.ephemeris_path ? `<a class="btn btn-cyan btn-sm" href="${downloadUrl(artifacts.ephemeris_path)}" style="text-decoration:none;">下载应急 .e</a>` : ""}
            ${artifacts?.maneuver_strategy_json ? `<a class="btn btn-sm" href="${downloadUrl(artifacts.maneuver_strategy_json)}" style="text-decoration:none;">下载应急 JSON</a>` : ""}
          </div>
        </div>
        <div class="table-wrap">
          ${burns.length ? `
            <table class="data-table">
              <thead><tr>
                <th>恢复序号</th><th class="left">拱点 / 圈次</th><th>点火时刻 (min)</th><th>沉底+主推 (min)</th>
                <th>姿态律 & 偏航角</th><th>点火/关机经度 (°E)</th><th>约束窗口 (°E)</th><th>ΔV (m/s)</th><th>推后 a (km)</th><th>推后 e</th><th>推后 i (°)</th><th>剩余质量 (kg)</th><th>状态</th>
              </tr></thead>
              <tbody>
                ${burns.map((b) => {
                  const rCfgLon = rr?.replan_config?.longitude || state.config?.longitude || {};
                  const rPer = rCfgLon.per_burn_windows_degE || {};
                  const wArr = rPer[String(b.maneuver_index)] || rCfgLon.planning_window_degE || [45, 175];
                  return `<tr>
                  <td><strong>R${b.maneuver_index}</strong></td>
                  <td class="text-col left">${b.position_label || "—"} / 第${b.flight_revolution || 0}圈</td>
                  <td>${fmt(b.burn_start_min, 2)}</td>
                  <td>${fmt(b.settle_duration_min, 2)} + ${fmt(b.orbit_control_duration_min, 2)}</td>
                  <td class="text-col">${b.attitude_mode || "local_horizontal_yaw"} (${fmt(b.yaw_angle_deg, 2)}°)</td>
                  <td>${fmt(b.ignition_longitude_deg_e, 2)} / ${fmt(b.cutoff_longitude_deg_e, 2)}</td>
                  <td style="color:${rPer[String(b.maneuver_index)] ? "#38bdf8" : "#94a3b8"};">[${fmt(wArr[0], 1)}, ${fmt(wArr[1], 1)}]</td>
                  <td>${fmt(b.delta_v_mps, 2)}</td>
                  <td>${fmt(b.post_a_km, 2)}</td>
                  <td>${fmt(b.post_e, 5)}</td>
                  <td>${fmt(b.post_i_deg, 3)}</td>
                  <td>${fmt(b.post_mass_kg, 2)}</td>
                  <td><span class="pill ${b.duration_ok && b.longitude_ok ? "pill-emerald" : "pill-crimson"}">${b.duration_ok && b.longitude_ok ? "PASS" : "越界"}</span></td>
                </tr>`;
                }).join("")}
              </tbody>
            </table>` : `<div class="empty-state">配置故障事件或中途实测状态后，点击左侧「启动在轨应急重规划」。</div>`}
        </div>
      </div>
    </section>
  `;

  renderReplanCompareChart(document.getElementById("replan-compare-canvas"), {
    nominalPoints: state.orbitHistory,
    replanPoints: state.replanHistory,
    faultMin: fDiag?.fault_elapsed_min ?? null,
    targetA: Number(state.config.target?.a_km) || 42164.2,
  });

  if (active3DViewer) { active3DViewer.destroy(); active3DViewer = null; }
  const r3dCanvas = document.getElementById("replan-3d-canvas");
  if (r3dCanvas) {
    active3DViewer = new Orbit3DViewer(r3dCanvas);
    active3DViewer.setData({
      config: state.config,
      points: state.replanHistory.length ? state.replanHistory : state.orbitHistory,
      comparePoints: state.replanHistory.length ? state.orbitHistory : [],
      burns,
    });
  }

  // Bind controls
  stage.querySelectorAll("[data-rp-mode]").forEach((b) => {
    b.addEventListener("click", () => { state.replanMode = b.dataset.rpMode; renderCurrentModule(true); });
  });
  stage.querySelectorAll("[data-ft]").forEach((b) => {
    b.addEventListener("click", () => { rf.fault_type = b.dataset.ft; renderCurrentModule(true); });
  });
  stage.querySelectorAll("[data-rs-type]").forEach((b) => {
    b.addEventListener("click", () => { rf.state_input_type = b.dataset.rsType; renderCurrentModule(true); });
  });
  stage.querySelectorAll("[data-rf]").forEach((el) => {
    el.addEventListener("input", () => {
      rf[el.dataset.rf] = Number(el.value);
      if (el.dataset.rf === "actual_duration_ratio") renderCurrentModule(true);
    });
  });
  stage.querySelectorAll("[data-rf-str]").forEach((el) => {
    el.addEventListener("change", () => {
      rf[el.dataset.rfStr] = el.value;
      if (el.dataset.rfStr === "remaining_burn_count") renderCurrentModule(true);
    });
  });

  // Replan per-burn TT&C longitude window bindings
  const getReplanDefaultWin = () => {
    if (Array.isArray(rf.planning_window_degE) && rf.planning_window_degE.length >= 2) {
      return [Number(rf.planning_window_degE[0]), Number(rf.planning_window_degE[1])];
    }
    const bw = state.config?.longitude?.planning_window_degE;
    return Array.isArray(bw) && bw.length >= 2 ? [Number(bw[0]), Number(bw[1])] : [45, 175];
  };
  stage.querySelectorAll("[data-rp-gwin]").forEach((inp) => {
    inp.addEventListener("change", () => {
      const side = Number(inp.dataset.rpGwin);
      const cur = getReplanDefaultWin();
      cur[side] = Number(inp.value) || 0;
      rf.planning_window_degE = cur;
      renderCurrentModule(true);
    });
  });
  stage.querySelectorAll("[data-rp-lon-enable]").forEach((chk) => {
    chk.addEventListener("change", () => {
      const k = String(chk.dataset.rpLonEnable);
      if (!rf.per_burn_windows_degE) rf.per_burn_windows_degE = {};
      if (chk.checked) {
        if (!Array.isArray(rf.per_burn_windows_degE[k])) rf.per_burn_windows_degE[k] = getReplanDefaultWin();
      } else {
        delete rf.per_burn_windows_degE[k];
      }
      renderCurrentModule(true);
    });
  });
  stage.querySelectorAll("[data-rp-lon-val]").forEach((inp) => {
    inp.addEventListener("change", () => {
      const [k, sideStr] = inp.dataset.rpLonVal.split(":");
      if (!rf.per_burn_windows_degE) rf.per_burn_windows_degE = {};
      if (!Array.isArray(rf.per_burn_windows_degE[k])) rf.per_burn_windows_degE[k] = getReplanDefaultWin();
      const val = Number(inp.value);
      if (Number.isFinite(val)) rf.per_burn_windows_degE[k][Number(sideStr)] = val;
      renderCurrentModule(true);
    });
  });
  const btnRpLonAll = document.getElementById("btn-rp-lon-all");
  if (btnRpLonAll) {
    btnRpLonAll.addEventListener("click", () => {
      if (!rf.per_burn_windows_degE) rf.per_burn_windows_degE = {};
      const baseN = rf.remaining_burn_count === "auto" ? Math.max(4, rr?.remaining_burn_count || 4) : Number(rf.remaining_burn_count);
      const cnt = Math.min(8, baseN + (rf.per_burn_rows_extra || 0));
      for (let i = 1; i <= cnt; i++) {
        if (!Array.isArray(rf.per_burn_windows_degE[String(i)])) rf.per_burn_windows_degE[String(i)] = getReplanDefaultWin();
      }
      renderCurrentModule(true);
    });
  }
  const btnRpLonAdd = document.getElementById("btn-rp-lon-add");
  if (btnRpLonAdd) {
    btnRpLonAdd.addEventListener("click", () => {
      rf.per_burn_rows_extra = Math.min(4, (rf.per_burn_rows_extra || 0) + 1);
      renderCurrentModule(true);
    });
  }
  const btnRpLonClear = document.getElementById("btn-rp-lon-clear");
  if (btnRpLonClear) {
    btnRpLonClear.addEventListener("click", () => {
      rf.per_burn_windows_degE = {};
      rf.planning_window_degE = null;
      rf.per_burn_rows_extra = 0;
      renderCurrentModule(true);
    });
  }
  stage.querySelectorAll("[data-rf-bool]").forEach((el) => {
    el.addEventListener("change", () => { rf[el.dataset.rfBool] = el.checked; });
  });
  stage.querySelectorAll("[data-rf-vec]").forEach((el) => {
    el.addEventListener("change", () => {
      const [k, i] = el.dataset.rfVec.split(":");
      rf[k][Number(i)] = Number(el.value) || 0;
    });
  });
  document.getElementById("btn-run-replan").addEventListener("click", handleRunReplan);
}

// ============================================================================
// Module 4: Parallel Monte Carlo Analysis
// ============================================================================
function renderMonteCarloModule(stage) {
  const mf = state.mcForm;
  const mr = state.mcResult;
  const stats = mr?.statistics || null;
  const rates = mr?.pass_rates || null;
  const rec = mr?.propellant_margin_recommendation || null;
  const samples = mr?.samples || [];

  stage.innerHTML = `
    <section class="config-col">
      <div class="config-col-header">
        <div class="config-col-title-row">
          <span style="font-weight:600; font-size:13px;">并行蒙特卡洛打靶配置</span>
          <span class="pill pill-cyan mono">${mf.num_samples} 靶</span>
        </div>
      </div>
      <div class="config-scroll">
        <div class="param-card">
          <div class="param-card-head"><span class="param-card-title">仿真运行与制导截断</span></div>
          <div class="grid-3">
            <div class="field"><label class="field-label"><span>样本数 N</span></label><input type="number" min="4" max="2000" step="10" data-mf="num_samples" value="${mf.num_samples}" /></div>
            <div class="field"><label class="field-label"><span>随机种子</span></label><input type="number" step="1" data-mf="seed" value="${mf.seed}" /></div>
            <div class="field"><label class="field-label"><span>并行核数</span></label><input type="number" min="1" max="32" step="1" data-mf="workers" value="${mf.workers}" /></div>
          </div>
          <div class="grid-2">
            <div class="field">
              <label class="field-label"><span>动力学后端</span></label>
              <select data-mf-str="dynamics">
                <option value="j2" ${mf.dynamics === "j2" ? "selected" : ""}>J2 (快速打靶)</option>
                <option value="hpop" ${mf.dynamics === "hpop" ? "selected" : ""}>HPOP (高精度)</option>
              </select>
            </div>
            <div class="field">
              <label class="field-label"><span>制导关机模式</span></label>
              <select data-mf-str="guidance_mode">
                <option value="open_loop" ${mf.guidance_mode === "open_loop" ? "selected" : ""}>开环定时 open_loop</option>
                <option value="closed_loop_dv" ${mf.guidance_mode === "closed_loop_dv" ? "selected" : ""}>闭环 ΔV 关机</option>
                <option value="closed_loop_a" ${mf.guidance_mode === "closed_loop_a" ? "selected" : ""}>闭环半长轴关机</option>
              </select>
            </div>
          </div>
          <div class="grid-2">
            <div class="segmented full">
              <button type="button" data-mc-dist="normal" class="${mf.distribution === "normal" ? "active" : ""}">正态分布</button>
              <button type="button" data-mc-dist="uniform" class="${mf.distribution === "uniform" ? "active" : ""}">均匀分布</button>
            </div>
            <div class="segmented full">
              <button type="button" data-mc-sig="1sigma" class="${mf.sigma_scale === "1sigma" ? "active" : ""}">1σ 输入</button>
              <button type="button" data-mc-sig="3sigma" class="${mf.sigma_scale === "3sigma" ? "active" : ""}">3σ 输入</button>
            </div>
          </div>
        </div>

        <div class="param-card">
          <div class="param-card-head"><span class="param-card-title">五大随机偏差源 (${mf.sigma_scale})</span></div>
          <div class="grid-2">
            <div class="field"><label class="field-label"><span>主推力相对偏差</span><span class="field-unit">ratio</span></label><input type="number" step="0.002" data-mf="main_thrust_rel" value="${mf.main_thrust_rel}" /></div>
            <div class="field"><label class="field-label"><span>沉底推力相对偏差</span><span class="field-unit">ratio</span></label><input type="number" step="0.005" data-mf="settle_thrust_rel" value="${mf.settle_thrust_rel}" /></div>
            <div class="field"><label class="field-label"><span>主比冲相对偏差</span><span class="field-unit">ratio</span></label><input type="number" step="0.001" data-mf="main_isp_rel" value="${mf.main_isp_rel}" /></div>
            <div class="field"><label class="field-label"><span>沉底比冲相对偏差</span><span class="field-unit">ratio</span></label><input type="number" step="0.002" data-mf="settle_isp_rel" value="${mf.settle_isp_rel}" /></div>
            <div class="field"><label class="field-label"><span>偏航指向偏差</span><span class="field-unit">deg</span></label><input type="number" step="0.05" data-mf="yaw_deg" value="${mf.yaw_deg}" /></div>
            <div class="field"><label class="field-label"><span>俯仰指向偏差</span><span class="field-unit">deg</span></label><input type="number" step="0.05" data-mf="pitch_deg" value="${mf.pitch_deg}" /></div>
            <div class="field"><label class="field-label"><span>点火时刻抖动</span><span class="field-unit">s</span></label><input type="number" step="0.2" data-mf="burn_start_s" value="${mf.burn_start_s}" /></div>
            <div class="field"><label class="field-label"><span>关机时长抖动</span><span class="field-unit">s</span></label><input type="number" step="0.1" data-mf="burn_duration_s" value="${mf.burn_duration_s}" /></div>
          </div>
          <div class="field">
            <label class="field-label"><span>姿态偏差相关性模式</span></label>
            <select data-mf-str="attitude_bias_mode">
              <option value="per_burn" ${mf.attitude_bias_mode === "per_burn" ? "selected" : ""}>per_burn (逐次独立)</option>
              <option value="systematic" ${mf.attitude_bias_mode === "systematic" ? "selected" : ""}>systematic (系统常值)</option>
              <option value="combined" ${mf.attitude_bias_mode === "combined" ? "selected" : ""}>combined (常值 + 随机)</option>
            </select>
          </div>
        </div>

        <details class="accordion">
          <summary><span>初始入轨与干重质量偏差 (可选)</span><span class="acc-arrow">▶</span></summary>
          <div class="accordion-body">
            <div class="grid-2">
              <div class="field"><label class="field-label"><span>初轨 a 偏差</span><span class="field-unit">km</span></label><input type="number" step="0.5" data-mf="a_km" value="${mf.a_km}" /></div>
              <div class="field"><label class="field-label"><span>初轨 e 偏差</span></label><input type="number" step="0.0001" data-mf="e" value="${mf.e}" /></div>
              <div class="field"><label class="field-label"><span>初轨 i 偏差</span><span class="field-unit">deg</span></label><input type="number" step="0.01" data-mf="i_deg" value="${mf.i_deg}" /></div>
              <div class="field"><label class="field-label"><span>初始质量 m0 偏差</span><span class="field-unit">kg</span></label><input type="number" step="1" data-mf="m0_kg" value="${mf.m0_kg}" /></div>
            </div>
          </div>
        </details>

        <button class="btn btn-primary" id="btn-run-mc" style="width:100%; height:36px;">启动并行蒙特卡洛打靶 (${mf.num_samples} 样本)</button>
      </div>
    </section>

    <section class="canvas-col">
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label"><span>硬约束综合命中率</span></div>
          <div class="kpi-value ${rates ? (rates.overall_hard_constraint_pass_rate >= 0.9 ? "emerald" : (rates.overall_hard_constraint_pass_rate > 0 ? "amber" : "crimson")) : ""}">${rates ? `${(rates.overall_hard_constraint_pass_rate * 100).toFixed(1)}%` : "—"}</div>
          <div class="kpi-sub">${mr ? `${mr.num_samples} 样本 · seed=${mr.seed} · ${mr.workers_used}核` : "等待打靶"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>推进剂余量建议</span><span class="mono">kg</span></div>
          <div class="kpi-value amber">${rec ? `+${fmt(rec.recommended_margin_kg, 2)}` : "—"}</div>
          <div class="kpi-sub">${rec ? `3σ +${fmt(rec.sigma3_margin_kg, 2)} · P99 +${fmt(rec.p99_margin_kg, 2)}` : "3σ / P99 包络建议"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>半长轴偏差 3σ</span><span class="mono">km</span></div>
          <div class="kpi-value cyan">${stats ? `±${fmt(stats.a_err_km?.bound_3sigma, 3)}` : "—"}</div>
          <div class="kpi-sub">${stats ? `均值 ${fmt(stats.a_err_km?.mean, 3)} · 1σ ${fmt(stats.a_err_km?.std, 3)}` : "—"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>定点经度偏差 3σ</span><span class="mono">deg</span></div>
          <div class="kpi-value">${stats ? `±${fmt(stats.lon_err_deg?.bound_3sigma, 4)}°` : "—"}</div>
          <div class="kpi-sub">${stats ? `P99 ${fmt(stats.lon_err_deg?.p99, 4)}°` : "—"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label"><span>终端偏心率 P99</span></div>
          <div class="kpi-value">${stats ? fmt(stats.e?.p99, 5) : "—"}</div>
          <div class="kpi-sub">${stats ? `均值 ${fmt(stats.e?.mean, 5)} · 最大 ${fmt(stats.e?.max, 5)}` : "—"}</div>
        </div>
      </div>

      ${rates ? `
        <div class="banner" style="padding:8px 12px; gap:8px;">
          <span style="font-size:11.5px; font-weight:600; color:#94a3b8;">分项容差达标率：</span>
          <div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center; flex:1;">
            <span class="pill ${rates.a_ok_rate >= 0.9 ? "pill-emerald" : (rates.a_ok_rate > 0 ? "pill-amber" : "pill-crimson")} mono">半长轴 Δa: ${(rates.a_ok_rate * 100).toFixed(1)}%</span>
            <span class="pill ${rates.e_ok_rate >= 0.9 ? "pill-emerald" : (rates.e_ok_rate > 0 ? "pill-amber" : "pill-crimson")} mono">偏心率 e: ${(rates.e_ok_rate * 100).toFixed(1)}%</span>
            <span class="pill ${rates.i_ok_rate >= 0.9 ? "pill-emerald" : (rates.i_ok_rate > 0 ? "pill-amber" : "pill-crimson")} mono">倾角 Δi: ${(rates.i_ok_rate * 100).toFixed(1)}%</span>
            <span class="pill ${rates.lon_ok_rate >= 0.9 ? "pill-emerald" : (rates.lon_ok_rate > 0 ? "pill-amber" : "pill-crimson")} mono">定点经度 Δλ: ${(rates.lon_ok_rate * 100).toFixed(1)}%</span>
            <span class="pill ${rates.duration_ok_rate >= 0.9 ? "pill-emerald" : (rates.duration_ok_rate > 0 ? "pill-amber" : "pill-crimson")} mono">单次时长: ${(rates.duration_ok_rate * 100).toFixed(1)}%</span>
          </div>
          <span style="font-size:10.5px; color:#64748b;" class="mono">注：综合命中率按标称终端容差 (±${state.config.terminal_tolerance?.a_km ?? 1}km / ±${state.config.terminal_tolerance?.i_deg ?? 0.01}° / ±${state.config.continuous_thrust_optimizer?.terminal_lon_tolerance_deg ?? 0.01}°) 严格判定</span>
        </div>` : ""}

      <div class="viz-row equal">
        <div class="card">
          <div class="card-header">
            <span class="card-title">终端打靶散点与 1σ / 3σ 置信椭圆</span>
            <select id="sel-mc-axis" style="width:146px; height:26px; font-size:11px;">
              <option value="a_lon" ${state.mcAxisMode === "a_lon" ? "selected" : ""}>Δa vs Δλ 定点经度</option>
              <option value="a_e" ${state.mcAxisMode === "a_e" ? "selected" : ""}>Δa vs 偏心率 e</option>
              <option value="i_raan" ${state.mcAxisMode === "i_raan" ? "selected" : ""}>Δi vs RAAN</option>
            </select>
          </div>
          <div class="chart-stage">
            <canvas id="mc-scatter-canvas" class="chart-canvas"></canvas>
            <div id="mc-scatter-tooltip" class="chart-tooltip"></div>
          </div>
        </div>

        <div class="card">
          <div class="card-header"><span class="card-title">总推进剂消耗分布直方图与分位数包络</span></div>
          <div class="chart-stage"><canvas id="mc-hist-canvas" class="chart-canvas"></canvas></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div class="tabs">
            <button class="tab-btn ${state.mcTableTab === "stats" ? "active" : ""}" data-mc-tab="stats">统计包络汇总表</button>
            <button class="tab-btn ${state.mcTableTab === "samples" ? "active" : ""}" data-mc-tab="samples">打靶样本明细 <span class="tab-count">${samples.length}</span></button>
          </div>
          ${mr?.artifacts?.samples_csv ? `<a class="btn btn-emerald btn-sm" href="${downloadUrl(mr.artifacts.samples_csv)}" style="text-decoration:none;">下载样本 CSV</a>` : ""}
        </div>
        <div class="table-wrap">${renderMcTableHtml()}</div>
      </div>
    </section>
  `;

  renderMonteCarloScatter(document.getElementById("mc-scatter-canvas"), document.getElementById("mc-scatter-tooltip"), {
    samples, axisMode: state.mcAxisMode, config: state.config,
  });
  renderMonteCarloHistogram(document.getElementById("mc-hist-canvas"), { samples, marginRec: rec });

  stage.querySelectorAll("[data-mf]").forEach((el) => {
    el.addEventListener("change", () => { mf[el.dataset.mf] = Number(el.value); });
  });
  stage.querySelectorAll("[data-mf-str]").forEach((el) => {
    el.addEventListener("change", () => { mf[el.dataset.mfStr] = el.value; });
  });
  stage.querySelectorAll("[data-mc-dist]").forEach((b) => {
    b.addEventListener("click", () => { mf.distribution = b.dataset.mcDist; renderCurrentModule(true); });
  });
  stage.querySelectorAll("[data-mc-sig]").forEach((b) => {
    b.addEventListener("click", () => { mf.sigma_scale = b.dataset.mcSig; renderCurrentModule(true); });
  });
  stage.querySelectorAll("[data-mc-tab]").forEach((b) => {
    b.addEventListener("click", () => { state.mcTableTab = b.dataset.mcTab; renderCurrentModule(true); });
  });
  document.getElementById("sel-mc-axis").addEventListener("change", (e) => {
    state.mcAxisMode = e.target.value;
    renderMonteCarloScatter(document.getElementById("mc-scatter-canvas"), document.getElementById("mc-scatter-tooltip"), {
      samples, axisMode: state.mcAxisMode, config: state.config,
    });
  });
  document.getElementById("btn-run-mc").addEventListener("click", handleRunMonteCarlo);
}

function renderMcTableHtml() {
  const mr = state.mcResult;
  if (!mr) return `<div class="empty-state">配置偏差源后点击左侧「启动并行蒙特卡洛打靶」。</div>`;

  if (state.mcTableTab === "stats") {
    const labels = [
      ["a_err_km", "终端半长轴误差 Δa (km)", 4],
      ["e", "终端偏心率 e", 6],
      ["i_err_deg", "终端倾角误差 Δi (°)", 4],
      ["lon_err_deg", "定点经度误差 Δλ (°)", 4],
      ["raan_deg", "终端升交点赤经 RAAN (°)", 3],
      ["total_propellant_kg", "总推进剂消耗 (kg)", 3],
      ["mv4_hp_err_km", "MV4 近地点误差 (km)", 3],
    ];
    const rows = labels.map(([k, title, d]) => {
      const s = mr.statistics?.[k];
      if (!s) return "";
      return `<tr>
        <td class="text-col left">${title}</td>
        <td>${fmt(s.mean, d)}</td>
        <td>${fmt(s.std, d)}</td>
        <td>${fmt(s.bound_3sigma, d)}</td>
        <td>${fmt(s.p95, d)}</td>
        <td>${fmt(s.p99, d)}</td>
        <td>${fmt(s.min, d)} / ${fmt(s.max, d)}</td>
      </tr>`;
    }).join("");
    return `
      <table class="data-table">
        <thead><tr><th class="left">评估指标</th><th>均值 Mean</th><th>标准差 1σ</th><th>3σ 包络</th><th>P95 分位</th><th>P99 分位</th><th>极值 Min / Max</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  const samples = (mr.samples || []).slice(0, 200);
  const rows = samples.map((s) => `<tr>
    <td>#${s.sample_index}</td>
    <td><span class="pill ${s.hard_constraint_passed ? "pill-emerald" : "pill-crimson"}">${s.hard_constraint_passed ? "PASS" : "FAIL"}</span></td>
    <td>${fmt(s.a_err_km, 3)}</td>
    <td>${fmt(s.e, 5)}</td>
    <td>${fmt(s.i_err_deg, 4)}</td>
    <td>${fmt(s.lon_err_deg, 4)}</td>
    <td>${fmt(s.raan_deg, 2)}</td>
    <td>${fmt(s.total_propellant_kg, 2)}</td>
    <td>${fmt(s.max_burn_duration_min, 2)}</td>
    <td class="text-col left" style="color:${(s.failed_constraints || []).length ? "#fb7185" : "#34d399"};">${(s.failed_constraints || []).length ? s.failed_constraints.join("; ") : "—"}</td>
  </tr>`).join("");
  return `
    <table class="data-table">
      <thead><tr><th>样本</th><th>硬约束</th><th>Δa (km)</th><th>e</th><th>Δi (°)</th><th>Δλ (°)</th><th>RAAN (°)</th><th>总推进剂 (kg)</th><th>最长燃烧 (min)</th><th class="left">超差项 / 失败原因</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ============================================================================
// Module 5: Ephemeris, Export Center & Engine Health Diagnostics
// ============================================================================
function renderExportsModule(stage) {
  const h = state.health || {};
  const ef = state.ephemForm;

  stage.innerHTML = `
    <section class="config-col">
      <div class="config-col-header">
        <div class="config-col-title-row"><span style="font-weight:600; font-size:13px;">独立星历与 Excel 导出工具</span></div>
      </div>
      <div class="config-scroll">
        <div class="param-card">
          <div class="param-card-head"><span class="param-card-title">CSV 转换 STK .e 星历</span></div>
          <div class="field">
            <label class="field-label"><span>轨道历史 CSV 路径</span></label>
            <input type="text" data-ef="orbit_history_csv" value="${ef.orbit_history_csv}" placeholder="自动填入最近优化生成的 CSV 路径" />
          </div>
          <div class="grid-2">
            <div class="field">
              <label class="field-label"><span>目标坐标系</span></label>
              <select data-ef="coordinate_system">
                <option value="Fixed" ${ef.coordinate_system === "Fixed" ? "selected" : ""}>Fixed (地固系)</option>
                <option value="J2000" ${ef.coordinate_system === "J2000" ? "selected" : ""}>J2000 (惯性系)</option>
              </select>
            </div>
            <div class="field">
              <label class="field-label"><span>覆盖历元 UTC (可选)</span></label>
              <input type="text" data-ef="scenario_epoch_utc" value="${ef.scenario_epoch_utc}" placeholder="留空自动推断" />
            </div>
          </div>
          <button class="btn btn-cyan" id="btn-export-ephem" style="width:100%;">生成并下载 STK .e 星历</button>
        </div>

        <div class="param-card">
          <div class="param-card-head"><span class="param-card-title">连续推力策略 Excel 导出</span></div>
          <p style="margin:0; font-size:11.5px; color:#94a3b8;">基于当前已收敛的连续推力策略（或 HPOP 精修结果）一键导出标准工程 Excel 策略表。</p>
          <button class="btn btn-emerald" id="btn-export-xlsx-center" style="width:100%;">导出并下载策略 Excel (.xlsx)</button>
        </div>
      </div>
    </section>

    <section class="canvas-col">
      <div class="card">
        <div class="card-header">
          <span class="card-title">计算引擎与 SPICE / HPOP 环境诊断</span>
          <button class="btn btn-sm" id="btn-refresh-health">重新检测</button>
        </div>
        <div class="card-body">
          <div class="kpi-grid cols-4">
            <div class="kpi-card"><div class="kpi-label"><span>Python 运行时</span></div><div class="kpi-value" style="font-size:15px;">${h.python_version || "—"}</div><div class="kpi-sub">NumPy ${h.numpy_version || ""} · SciPy ${h.scipy_version || ""}</div></div>
            <div class="kpi-card"><div class="kpi-label"><span>SPICE 内核状态</span></div><div class="kpi-value ${h.spice_available ? "emerald" : "crimson"}" style="font-size:15px;">${h.spice_available ? "已就绪" : "不可用"}</div><div class="kpi-sub">${(h.spice_kernels_found || []).length} 个内核文件</div></div>
            <div class="kpi-card"><div class="kpi-label"><span>HPOP 力学引擎</span></div><div class="kpi-value ${h.hpop_available ? "emerald" : "amber"}" style="font-size:15px;">${h.hpop_available ? "完全可用" : "受限"}</div><div class="kpi-sub">EGM2008 + de440s + SRP</div></div>
            <div class="kpi-card"><div class="kpi-label"><span>预设配置目录</span></div><div class="kpi-value" style="font-size:15px;">${h.presets_available ? "F4 / GTO4A" : "未发现"}</div><div class="kpi-sub" title="${h.spice_kernel_dir || ""}">${h.spice_kernel_dir || "—"}</div></div>
          </div>
          ${(h.spice_kernels_found || []).length ? `<div style="margin-top:10px; display:flex; flex-wrap:wrap; gap:6px;">${h.spice_kernels_found.map((k) => `<span class="pill pill-cyan mono">${k}</span>`).join("")}</div>` : ""}
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">本次与历史计算成果文件列表 (webui/runs/)</span>
          <button class="btn btn-sm" id="btn-refresh-runs">刷新列表</button>
        </div>
        <div class="table-wrap">
          ${state.recentRuns.length ? `
            <table class="data-table">
              <thead><tr><th class="left">任务批次</th><th class="left">生成时间</th><th class="left">成果文件（点击直接下载）</th></tr></thead>
              <tbody>
                ${state.recentRuns.map((r) => `<tr>
                  <td class="left">${r.run_id}</td>
                  <td class="left">${r.modified}</td>
                  <td class="left text-col" style="white-space:normal;">
                    <div style="display:flex; flex-wrap:wrap; gap:6px;">
                      ${r.files.map((f) => `<a class="pill pill-cyan" style="text-decoration:none;" href="${downloadUrl(f.path)}">${f.name} (${(f.size_bytes / 1024).toFixed(1)} KB)</a>`).join("")}
                    </div>
                  </td>
                </tr>`).join("")}
              </tbody>
            </table>` : `<div class="empty-state">暂无运行产物，执行连续推力优化、HPOP、应急重规划或蒙特卡洛后将自动归档于此。</div>`}
        </div>
      </div>
    </section>
  `;

  stage.querySelectorAll("[data-ef]").forEach((el) => {
    el.addEventListener("change", () => { ef[el.dataset.ef] = el.value; });
  });
  document.getElementById("btn-export-ephem").addEventListener("click", handleExportEphemeris);
  document.getElementById("btn-export-xlsx-center").addEventListener("click", handleExportXlsx);
  document.getElementById("btn-refresh-health").addEventListener("click", async () => {
    state.health = await apiGet("/api/health");
    updateTopBadges();
    renderExportsModule(stage);
  });
  document.getElementById("btn-refresh-runs").addEventListener("click", async () => {
    await refreshRuns();
    renderExportsModule(stage);
  });
}

// ============================================================================
// Navigation, Presets, JSON Modal & Bootstrap
// ============================================================================
function openJsonModal() {
  const modal = document.getElementById("json-modal");
  const ta = document.getElementById("json-editor-textarea");
  const errEl = document.getElementById("json-editor-error");
  if (!modal || !ta) return;
  ta.value = JSON.stringify(state.config, null, 2);
  if (errEl) errEl.textContent = "";
  modal.classList.remove("hidden");
}

function renderCurrentModule(preserveScroll = true) {
  if (active3DViewer) {
    active3DViewer.destroy();
    active3DViewer = null;
  }
  const stage = document.getElementById("workspace-stage");
  if (!state.config) return;
  const prevConfigScroll = preserveScroll ? (stage.querySelector(".config-scroll, .config-page-scroll")?.scrollTop || 0) : 0;
  const prevCanvasScroll = preserveScroll ? (stage.querySelector(".canvas-col")?.scrollTop || 0) : 0;

  if (state.module === "config") renderConfigModule(stage);
  else if (state.module === "strategy") renderStrategyModule(stage);
  else if (state.module === "hpop") renderHpopModule(stage);
  else if (state.module === "replan") renderReplanModule(stage);
  else if (state.module === "montecarlo") renderMonteCarloModule(stage);
  else if (state.module === "exports") renderExportsModule(stage);

  if (preserveScroll) {
    const newConfigScroll = stage.querySelector(".config-scroll, .config-page-scroll");
    const newCanvasScroll = stage.querySelector(".canvas-col");
    if (newConfigScroll && prevConfigScroll > 0) newConfigScroll.scrollTop = prevConfigScroll;
    if (newCanvasScroll && prevCanvasScroll > 0) newCanvasScroll.scrollTop = prevCanvasScroll;
  }
}

async function switchModule(mod, syncHash = true) {
  if (!VALID_MODULES.has(mod)) return;
  state.module = mod;
  document.querySelectorAll("#nav-list .nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.module === mod);
  });
  if (syncHash && window.location.hash !== `#${mod}`) {
    history.replaceState(null, "", `#${mod}`);
  }
  if (mod === "exports") await refreshRuns();
  renderCurrentModule(false);
}

function loadPreset(key) {
  const src = state.presets[key] || state.presets.default;
  if (!src) return;
  state.config = deepClone(src);
  if (state.config.hpop) {
    Object.assign(state.hpopForm, state.config.hpop);
  }
  updateTopBadges();
  renderCurrentModule();
  showToast(`已加载配置预设：${key.toUpperCase()}`, "info");
}

function bindGlobalChrome() {
  document.getElementById("btn-toggle-rail").addEventListener("click", () => {
    document.getElementById("nav-rail").classList.toggle("collapsed");
    setTimeout(() => active3DViewer && active3DViewer.resize(), 200);
  });

  document.querySelectorAll("#nav-list .nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchModule(btn.dataset.module));
  });
  document.getElementById("btn-open-health").addEventListener("click", () => switchModule("exports"));

  document.getElementById("preset-select").addEventListener("change", (e) => loadPreset(e.target.value));
  document.getElementById("btn-run-qseq").addEventListener("click", handleRunQSequences);
  document.getElementById("btn-run-plan").addEventListener("click", () => handleRunPlan());
  document.getElementById("btn-run-optimize").addEventListener("click", () => handleRunOptimize());

  // Import / Export JSON
  const fileInp = document.getElementById("file-import-json");
  document.getElementById("btn-import-json").addEventListener("click", () => fileInp.click());
  fileInp.addEventListener("change", async () => {
    const f = fileInp.files?.[0];
    if (!f) return;
    try {
      const parsed = JSON.parse(await f.text());
      state.config = parsed;
      updateTopBadges();
      renderCurrentModule();
      showToast(`已导入配置：${f.name}`, "ok");
    } catch (err) {
      showToast(`JSON 解析失败：${err.message}`, "err");
    }
    fileInp.value = "";
  });

  document.getElementById("btn-export-json").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state.config, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "design_maneuver_strategy.json";
    a.click();
    URL.revokeObjectURL(url);
  });

  // Raw JSON Editor Modal
  const modal = document.getElementById("json-modal");
  const ta = document.getElementById("json-editor-textarea");
  const errEl = document.getElementById("json-editor-error");
  document.getElementById("btn-json-modal").addEventListener("click", () => openJsonModal());
  document.getElementById("btn-json-close").addEventListener("click", () => modal.classList.add("hidden"));
  document.getElementById("btn-json-format").addEventListener("click", () => {
    try {
      ta.value = JSON.stringify(JSON.parse(ta.value), null, 2);
      errEl.textContent = "";
    } catch (e) {
      errEl.textContent = `JSON 语法错误：${e.message}`;
    }
  });
  document.getElementById("btn-json-apply").addEventListener("click", () => {
    try {
      state.config = JSON.parse(ta.value);
      modal.classList.add("hidden");
      updateTopBadges();
      renderCurrentModule();
      showToast("已应用 JSON 配置修改", "ok");
    } catch (e) {
      errEl.textContent = `JSON 语法错误：${e.message}`;
    }
  });

  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace(/^#/, "");
    if (VALID_MODULES.has(h) && h !== state.module) {
      switchModule(h, false);
    }
  });
}

async function bootstrap() {
  bindGlobalChrome();
  const initialHash = window.location.hash.replace(/^#/, "");
  if (VALID_MODULES.has(initialHash)) {
    state.module = initialHash;
    document.querySelectorAll("#nav-list .nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.module === state.module);
    });
  }
  try {
    const [health, defaults] = await Promise.all([apiGet("/api/health"), apiGet("/api/defaults")]);
    state.health = health;
    state.presets.default = defaults.design_maneuver_strategy;
    state.presets.f4 = defaults.f4_preset?.design_maneuver_strategy || defaults.design_maneuver_strategy;
    state.presets.gto4a = defaults.gto4a_preset?.design_maneuver_strategy || defaults.design_maneuver_strategy;
    state.config = deepClone(state.presets.f4);
    if (state.config.hpop) Object.assign(state.hpopForm, state.config.hpop);
    updateTopBadges();
    if (state.module === "exports") await refreshRuns();
    renderCurrentModule(false);
  } catch (err) {
    showToast(`初始化连接引擎失败：${err.message}`, "err");
  }
}

bootstrap();
