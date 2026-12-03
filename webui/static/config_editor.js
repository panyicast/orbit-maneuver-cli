import { beijingTextToUtcIso, utcIsoToBeijingText } from "/earth_astro.js";

/**
 * Complete Hierarchical Parameter Configuration Renderer.
 * Covers 100% of config.py sections with progressive disclosure:
 * - Core 5 groups always visible (Task Mode, Initial State 4 formats, Target + RAAN, Engine + Attitude, Longitude Windows)
 * - 5 Collapsible Advanced Accordions (Delta-V & Tail/Equatorial Trim, Apsis & Hard Constraints, Alpha, Tolerances/Earth/Optimizer, HPOP defaults)
 * - Quick parameter search & Core/All toggle
 */

export function escHtml(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function getByPath(obj, path) {
  return path.split(".").reduce((cur, k) => (cur && cur[k] !== undefined ? cur[k] : undefined), obj);
}

function setByPath(obj, path, value) {
  const parts = path.split(".");
  let cur = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    if (!cur[parts[i]] || typeof cur[parts[i]] !== "object") cur[parts[i]] = {};
    cur = cur[parts[i]];
  }
  cur[parts[parts.length - 1]] = value;
}

function numField(cfg, path, label, unit = "", step = "any", extraAttr = "") {
  const val = getByPath(cfg, path);
  const display = val === null || val === undefined ? "" : val;
  return `
    <div class="field" data-search="${label} ${path}">
      <label class="field-label"><span>${label}</span><span class="field-unit">${unit}</span></label>
      <input type="number" step="${step}" data-path="${path}" value="${display}" ${extraAttr} />
    </div>
  `;
}

function textField(cfg, path, label, unit = "", placeholder = "") {
  const val = getByPath(cfg, path);
  const display = Array.isArray(val) ? val.join(", ") : (val ?? "");
  return `
    <div class="field" data-search="${escHtml(label)} ${escHtml(path)}">
      <label class="field-label"><span>${escHtml(label)}</span><span class="field-unit">${escHtml(unit)}</span></label>
      <input type="text" data-path="${escHtml(path)}" data-type="${Array.isArray(val) ? "list" : "text"}" value="${escHtml(display)}" placeholder="${escHtml(placeholder)}" />
    </div>
  `;
}

function toggleField(cfg, path, label, hint = "") {
  const checked = !!getByPath(cfg, path);
  return `
    <div class="toggle-row" data-search="${label} ${path}">
      <span><strong>${label}</strong>${hint ? `<span style="color:#64748b; font-size:11px; margin-left:6px;">${hint}</span>` : ""}</span>
      <label class="switch">
        <input type="checkbox" data-path="${path}" ${checked ? "checked" : ""} />
        <span class="switch-slider"></span>
      </label>
    </div>
  `;
}

function beijingEpochField(cfg, path, label, placeholder = "2026-05-14 21:09:19") {
  const rawUtc = getByPath(cfg, path);
  const displayBj = utcIsoToBeijingText(rawUtc);
  const utcHint = rawUtc ? `对应 UTC: ${rawUtc}` : "默认按北京时间 (UTC+8) 解析，可省略时区";
  return `
    <div class="field" data-search="${escHtml(label)} 北京时间 BJT UTC ${escHtml(path)}">
      <label class="field-label"><span>${escHtml(label)}</span><span class="field-unit" title="${escHtml(utcHint)}">北京时间 UTC+8</span></label>
      <input type="text" data-bj-path="${escHtml(path)}" value="${escHtml(displayBj)}" placeholder="${escHtml(placeholder)}" title="${escHtml(utcHint)}" />
    </div>
  `;
}

function renderInitialStateFields(cfg) {
  const init = cfg.initial || {};
  const mode = init.state_input_type || "keplerian";

  const common = `
    <div class="grid-2">
      ${beijingEpochField(cfg, "initial.t0_epoch", "初始历元", "2026-05-14 21:09:19")}
      ${numField(cfg, "initial.m0_kg", "初始质量 m0", "kg", "0.1")}
    </div>
  `;

  if (mode === "cartesian_j2000") {
    const r = init.r_km || [6678, 0, 0];
    const v = init.v_km_s || [0, 10.1, 0];
    return `${common}
      <div class="grid-3">
        <div class="field" data-search="Rx J2000 r_km"><label class="field-label"><span>Rx (J2000)</span><span class="field-unit">km</span></label><input type="number" step="any" data-vec="initial.r_km:0" value="${r[0] ?? 0}" /></div>
        <div class="field" data-search="Ry J2000 r_km"><label class="field-label"><span>Ry (J2000)</span><span class="field-unit">km</span></label><input type="number" step="any" data-vec="initial.r_km:1" value="${r[1] ?? 0}" /></div>
        <div class="field" data-search="Rz J2000 r_km"><label class="field-label"><span>Rz (J2000)</span><span class="field-unit">km</span></label><input type="number" step="any" data-vec="initial.r_km:2" value="${r[2] ?? 0}" /></div>
      </div>
      <div class="grid-3">
        <div class="field" data-search="Vx J2000 v_km_s"><label class="field-label"><span>Vx (J2000)</span><span class="field-unit">km/s</span></label><input type="number" step="any" data-vec="initial.v_km_s:0" value="${v[0] ?? 0}" /></div>
        <div class="field" data-search="Vy J2000 v_km_s"><label class="field-label"><span>Vy (J2000)</span><span class="field-unit">km/s</span></label><input type="number" step="any" data-vec="initial.v_km_s:1" value="${v[1] ?? 0}" /></div>
        <div class="field" data-search="Vz J2000 v_km_s"><label class="field-label"><span>Vz (J2000)</span><span class="field-unit">km/s</span></label><input type="number" step="any" data-vec="initial.v_km_s:2" value="${v[2] ?? 0}" /></div>
      </div>`;
  }

  if (mode === "cartesian_ecef") {
    const r = init.r_ecef_km || [6678, 0, 0];
    const v = init.v_ecef_km_s || [0, 9.6, 0];
    return `${common}
      <div class="grid-3">
        <div class="field" data-search="Rx ECEF r_ecef_km"><label class="field-label"><span>Rx (ECEF)</span><span class="field-unit">km</span></label><input type="number" step="any" data-vec="initial.r_ecef_km:0" value="${r[0] ?? 0}" /></div>
        <div class="field" data-search="Ry ECEF r_ecef_km"><label class="field-label"><span>Ry (ECEF)</span><span class="field-unit">km</span></label><input type="number" step="any" data-vec="initial.r_ecef_km:1" value="${r[1] ?? 0}" /></div>
        <div class="field" data-search="Rz ECEF r_ecef_km"><label class="field-label"><span>Rz (ECEF)</span><span class="field-unit">km</span></label><input type="number" step="any" data-vec="initial.r_ecef_km:2" value="${r[2] ?? 0}" /></div>
      </div>
      <div class="grid-3">
        <div class="field" data-search="Vx ECEF v_ecef_km_s"><label class="field-label"><span>Vx (ECEF)</span><span class="field-unit">km/s</span></label><input type="number" step="any" data-vec="initial.v_ecef_km_s:0" value="${v[0] ?? 0}" /></div>
        <div class="field" data-search="Vy ECEF v_ecef_km_s"><label class="field-label"><span>Vy (ECEF)</span><span class="field-unit">km/s</span></label><input type="number" step="any" data-vec="initial.v_ecef_km_s:1" value="${v[1] ?? 0}" /></div>
        <div class="field" data-search="Vz ECEF v_ecef_km_s"><label class="field-label"><span>Vz (ECEF)</span><span class="field-unit">km/s</span></label><input type="number" step="any" data-vec="initial.v_ecef_km_s:2" value="${v[2] ?? 0}" /></div>
      </div>`;
  }

  if (mode === "tle") {
    return `${common}
      <div class="field" data-search="TLE Line 1 tle_line1">
        <label class="field-label"><span>TLE Line 1</span><span class="field-unit">SGP4 → J2000</span></label>
        <input type="text" data-path="initial.tle_line1" value="${escHtml(init.tle_line1 || "")}" placeholder="1 25544U 98067A   ..." />
      </div>
      <div class="field" data-search="TLE Line 2 tle_line2">
        <label class="field-label"><span>TLE Line 2</span><span class="field-unit">TEME→J2000</span></label>
        <input type="text" data-path="initial.tle_line2" value="${escHtml(init.tle_line2 || "")}" placeholder="2 25544  16.5000 ..." />
      </div>`;
  }

  // Default: Keplerian
  const useHpHa = init.hp_km !== undefined && init.ha_km !== undefined && init._use_hp_ha;
  const sizeFields = useHpHa
    ? `${numField(cfg, "initial.hp_km", "近地点高度 Hp", "km", "0.1")}${numField(cfg, "initial.ha_km", "远地点高度 Ha", "km", "0.1")}`
    : `${numField(cfg, "initial.a_km", "半长轴 a", "km", "0.001")}${numField(cfg, "initial.e", "偏心率 e", "", "0.00001")}`;

  return `${common}
    <div class="grid-2">${sizeFields}</div>
    <div class="grid-2">
      ${numField(cfg, "initial.i_deg", "轨道倾角 i", "deg", "0.01")}
      ${numField(cfg, "initial.lon_node_deg", "升交点经度 λΩ", "deg", "0.001")}
    </div>
    <div class="grid-2">
      ${numField(cfg, "initial.argp_deg", "近地点幅角 ω", "deg", "0.01")}
      ${numField(cfg, "initial.mean_anomaly_deg", "平近点角 M", "deg", "0.001")}
    </div>`;
}

const PER_BURN_LON_COLORS = [
  { fill: "rgba(245, 158, 11, 0.32)", border: "#f59e0b", text: "#fbbf24" },  // amber
  { fill: "rgba(167, 139, 250, 0.32)", border: "#a78bfa", text: "#c4b5fd" }, // violet
  { fill: "rgba(244, 114, 182, 0.30)", border: "#f472b6", text: "#f9a8d4" }, // pink
  { fill: "rgba(34, 211, 238, 0.30)", border: "#22d3ee", text: "#67e8f9" },  // cyan
  { fill: "rgba(163, 230, 53, 0.28)", border: "#84cc16", text: "#bef264" },  // lime
  { fill: "rgba(251, 146, 60, 0.32)", border: "#fb923c", text: "#fdba74" },  // orange
];

function getPerBurnColor(idx) {
  return PER_BURN_LON_COLORS[(Math.max(1, Number(idx)) - 1) % PER_BURN_LON_COLORS.length];
}

function lonRangeToSegments(loRaw, hiRaw) {
  const lo = Number(loRaw);
  const hi = Number(hiRaw);
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (hi - lo >= 360) return [[0, 360]];
  const norm = (x) => ((x % 360) + 360) % 360;
  const a = norm(lo);
  const b = norm(hi);
  if (Math.abs(hi - lo) > 1e-6 && Math.abs(a - b) < 1e-6) return [[0, 360]];
  if (a <= b) return [[a, b]];
  return [[a, 360], [0, b]];
}

function renderLonSegmentsHtml(lo, hi, className, inlineStyle = "", title = "") {
  const segs = lonRangeToSegments(lo, hi);
  return segs.map(([a, b]) => {
    const leftPct = Math.max(0, Math.min(100, (a / 360) * 100)).toFixed(2);
    const widthPct = Math.max(0.8, ((b - a) / 360) * 100).toFixed(2);
    return `<div class="${className}" style="left:${leftPct}%; width:${widthPct}%; ${inlineStyle}" title="${title}"></div>`;
  }).join("");
}

function renderLongitudeBar(lonCfg) {
  const raw = lonCfg?.raw_window_degE || [40, 180];
  const plan = lonCfg?.planning_window_degE || [45, 175];
  const marg = lonCfg?.finite_margin_window_degE || [50, 170];
  const perBurn = (lonCfg && typeof lonCfg.per_burn_windows_degE === "object" && lonCfg.per_burn_windows_degE)
    ? lonCfg.per_burn_windows_degE
    : {};

  const activeEntries = Object.entries(perBurn)
    .map(([k, v]) => [parseInt(k, 10), v])
    .filter(([idx, v]) => Number.isFinite(idx) && idx >= 1 && Array.isArray(v) && v.length >= 2)
    .sort((a, b) => a[0] - b[0]);

  const gridLines = `
    <div class="lon-grid-tick" style="left:25%;"></div>
    <div class="lon-grid-tick" style="left:50%;"></div>
    <div class="lon-grid-tick" style="left:75%;"></div>
  `;

  const perBurnRowsHtml = activeEntries.length ? `
    <div class="lon-perburn-tracks">
      ${activeEntries.map(([idx, win]) => {
        const col = getPerBurnColor(idx);
        const lo = Number(win[0]);
        const hi = Number(win[1]);
        const title = `MV${idx} 独立经度窗口: [${lo}°E, ${hi}°E]`;
        return `
          <div class="lon-track-row" title="${title}">
            <span class="lon-track-label mono" style="color:${col.text};">MV${idx}</span>
            <div class="lon-track-bar">
              ${gridLines}
              ${renderLonSegmentsHtml(plan[0], plan[1], "lon-band lon-band-ghost", "", `全局规划参考: [${plan[0]}°, ${plan[1]}°]`)}
              ${renderLonSegmentsHtml(lo, hi, "lon-band lon-band-mv", `background:${col.fill}; border:1px solid ${col.border};`, title)}
            </div>
            <span class="lon-track-range mono" style="color:${col.text};">[${lo}°, ${hi}°]</span>
          </div>
        `;
      }).join("")}
    </div>
  ` : "";

  const axisHtml = activeEntries.length ? `
    <div class="lon-track-row">
      <span></span>
      <div class="lon-axis-ticks mono">
        <span>0°E</span><span>90°E</span><span>180°E</span><span>270°E</span><span>360°E</span>
      </div>
      <span></span>
    </div>
  ` : `
    <div class="lon-axis-ticks mono">
      <span>0°E</span><span>90°E</span><span>180°E</span><span>270°E</span><span>360°E</span>
    </div>
  `;

  return `
    <div class="lon-corridor-chart">
      <div class="lon-track-row ${activeEntries.length ? "" : "global-only"}">
        ${activeEntries.length ? `<span class="lon-track-label mono" style="color:#94a3b8;">全局</span>` : ""}
        <div class="lon-corridor-bar" title="0°E — 360°E 全局经度嵌套窗口示意">
          ${gridLines}
          ${renderLonSegmentsHtml(raw[0], raw[1], "lon-band lon-band-raw", "", `原始窗口: [${raw[0]}°E, ${raw[1]}°E]`)}
          ${renderLonSegmentsHtml(plan[0], plan[1], "lon-band lon-band-plan", "", `规划窗口: [${plan[0]}°E, ${plan[1]}°E]`)}
          ${renderLonSegmentsHtml(marg[0], marg[1], "lon-band lon-band-margin", "", `有限推力裕度: [${marg[0]}°E, ${marg[1]}°E]`)}
        </div>
        ${activeEntries.length ? `<span class="lon-track-range mono" style="color:#38bdf8;">[${plan[0]}°, ${plan[1]}°]</span>` : ""}
      </div>
      ${perBurnRowsHtml}
      ${axisHtml}
    </div>
    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; font-size:10px; color:#64748b;" class="mono">
      <span>原始 [${raw[0]}°, ${raw[1]}°]</span>
      <span style="color:#38bdf8;">规划 [${plan[0]}°, ${plan[1]}°]</span>
      <span style="color:#34d399;">裕度 [${marg[0]}°, ${marg[1]}°]</span>
      ${activeEntries.length ? `<span style="color:#fbbf24;">独立覆盖 ${activeEntries.length} 次点火</span>` : ""}
    </div>
  `;
}

function renderPerBurnLonEditor(cfg, burnCount) {
  const planWin = cfg.longitude?.planning_window_degE || [45, 175];
  const perBurn = (cfg.longitude && typeof cfg.longitude.per_burn_windows_degE === "object" && cfg.longitude.per_burn_windows_degE)
    ? cfg.longitude.per_burn_windows_degE
    : {};
  const existingKeys = Object.keys(perBurn).map((k) => parseInt(k, 10)).filter((n) => Number.isFinite(n) && n >= 1);
  const rowCount = Math.max(2, Math.min(10, Math.max(burnCount > 0 ? burnCount : 5, ...existingKeys, 0)));
  const activeCount = existingKeys.length;

  const rowsHtml = Array.from({ length: rowCount }, (_, i) => {
    const idx = i + 1;
    const key = String(idx);
    const hasOverride = Array.isArray(perBurn[key]) && perBurn[key].length >= 2;
    const low = hasOverride ? perBurn[key][0] : planWin[0];
    const high = hasOverride ? perBurn[key][1] : planWin[1];
    const col = getPerBurnColor(idx);
    return `
      <div style="display:grid; grid-template-columns: 62px 1fr 14px 1fr; align-items:center; gap:5px; padding:3px 0;" data-search="逐次点火经度 MV${idx} per_burn_windows_degE">
        <label style="display:flex; align-items:center; gap:5px; font-size:11px; cursor:pointer; color:${hasOverride ? col.text : "#94a3b8"};" title="勾选以独立覆盖 MV${idx} 经度范围">
          <input type="checkbox" data-pbl-enable="${idx}" ${hasOverride ? "checked" : ""} style="accent-color:${col.border}; margin:0;" />
          <span class="mono" style="font-weight:600;">MV${idx}</span>
        </label>
        <input type="number" step="1" data-pbl-val="${idx}:0" value="${low}" style="padding:3px 6px; font-size:11px; ${hasOverride ? `border-color:${col.border};` : "opacity:0.6;"}" title="MV${idx} 经度下限 (°E)" />
        <span style="text-align:center; color:#64748b; font-size:11px;">~</span>
        <input type="number" step="1" data-pbl-val="${idx}:1" value="${high}" style="padding:3px 6px; font-size:11px; ${hasOverride ? `border-color:${col.border};` : "opacity:0.6;"}" title="MV${idx} 经度上限 (°E)" />
      </div>
    `;
  }).join("");

  return `
    <div style="margin-top:4px; padding-top:8px; border-top:1px solid var(--border-hairline); display:flex; flex-direction:column; gap:6px;" data-search="每次点火点经度范围 per_burn_windows_degE">
      <div style="display:flex; align-items:center; justify-content:space-between; gap:6px;">
        <span style="font-size:11.5px; font-weight:600; color:var(--text-primary);">
          逐次点火点经度范围 (°E)
          <span class="pill ${activeCount ? "pill-cyan" : ""}" style="margin-left:4px; padding:1px 6px; font-size:10px;">${activeCount ? `独立 ${activeCount} 次` : "全部继承全局"}</span>
        </span>
        <div style="display:flex; gap:4px;">
          <button type="button" class="btn btn-sm" id="btn-pbl-init-all" style="height:22px; padding:0 6px; font-size:10px;" title="全部按全局规划窗口初始化">全部独立</button>
          <button type="button" class="btn btn-sm" id="btn-pbl-clear" style="height:22px; padding:0 6px; font-size:10px;" title="清除独立范围，恢复全局窗口">清空</button>
        </div>
      </div>
      <div style="font-size:10.5px; color:#64748b;">勾选或直接修改某次 MV 数值即启用独立经度窗口；取消勾选恢复继承全局窗口。</div>
      <div style="background:var(--bg-deep); border:1px solid var(--border-hairline); border-radius:6px; padding:6px 8px;">
        <div style="display:grid; grid-template-columns: 62px 1fr 14px 1fr; gap:5px; font-size:10px; color:#64748b; padding-bottom:4px; border-bottom:1px solid rgba(35,48,74,0.5); margin-bottom:3px;">
          <span>点火</span><span style="text-align:right;">下限 (°E)</span><span></span><span style="text-align:right;">上限 (°E)</span>
        </div>
        ${rowsHtml}
      </div>
    </div>
  `;
}

function applyParamSearchFilter(container, rawQuery) {
  const q = (rawQuery || "").trim().toLowerCase();
  container.querySelectorAll("[data-search]").forEach((el) => {
    const hay = (el.dataset.search || "").toLowerCase();
    el.style.display = !q || hay.includes(q) ? "" : "none";
  });

  // Show/hide cards and accordions cleanly when filtering
  container.querySelectorAll(".param-card, details.accordion").forEach((card) => {
    if (!q) {
      card.style.display = "";
      return;
    }
    const items = Array.from(card.querySelectorAll("[data-search]"));
    const hasMatch = items.some((el) => el.style.display !== "none");
    card.style.display = hasMatch ? "" : "none";
    if (hasMatch && card.tagName === "DETAILS") {
      card.open = true;
    }
  });
}

export function renderConfigPage(container, state, options = {}) {
  const {
    onChange = () => {},
    onResetPreset = null,
    onOpenJson = null,
    onGotoStrategy = null,
    preserveAccordions = true,
  } = options;

  const prevScrollEl = container.querySelector("#config-scroll-body");
  const prevScrollTop = prevScrollEl ? prevScrollEl.scrollTop : 0;
  const prevOpenStates = preserveAccordions
    ? Array.from(container.querySelectorAll("details.accordion")).map((d) => d.open)
    : [];

  const cfg = state.config;
  const runOpts = state.runOptions;
  const showAll = state.showAllParams;
  const mode = cfg.planner?.mission_mode || "auto";
  const burnCount = Number(cfg.planner?.maneuver_count_user ?? cfg.maneuver_count?.user ?? 5);
  const initType = cfg.initial?.state_input_type || "keplerian";
  const attMode = cfg.engine?.attitude_mode || "local_horizontal_yaw";
  const perBurnAtt = JSON.stringify(cfg.engine?.per_burn_attitude_modes || {});
  const fixedHp = JSON.stringify(cfg.hard_constraint_planner?.fixed_hp_targets_km || {});
  const perBurnOff = JSON.stringify(cfg.apsis?.per_burn_apsis_offset_min || {});
  const perBurnOverrideCount = Object.keys(cfg.longitude?.per_burn_windows_degE || {}).length;
  const initTypeLabel = {
    keplerian: "开普勒",
    cartesian_j2000: "J2000",
    cartesian_ecef: "ECEF",
    tle: "TLE",
  }[initType] || initType;

  const rerender = (keepAcc = true) => renderConfigPage(container, state, {
    onChange,
    onResetPreset,
    onOpenJson,
    onGotoStrategy,
    preserveAccordions: keepAcc,
  });

  container.innerHTML = `
    <section class="config-page">
      <div class="config-page-header">
        <div class="config-page-title-group">
          <div class="config-page-heading">
            <span class="config-page-title">任务参数配置</span>
            <span class="pill pill-cyan mono">${escHtml(mode)} · ${burnCount > 0 ? `${burnCount}次点火` : "自动次数"}</span>
            <span class="pill mono">初轨 ${escHtml(initTypeLabel)}</span>
            ${perBurnOverrideCount ? `<span class="pill pill-amber mono">独立经度 ${perBurnOverrideCount}次</span>` : ""}
          </div>
          <span class="config-page-sub">统一管理初始轨道、目标约束、推力姿态律、测控经度窗口及 V5.1 底层求解超参，修改后实时同步至全部计算模块。</span>
        </div>

        <div class="config-page-toolbar">
          <input id="param-search-input" class="config-search-input" type="text" placeholder="搜索参数名称或字段名 (如 RAAN, Isp, trim, q_AA)..." value="${escHtml(state.paramSearch || "")}" />
          <div class="segmented">
            <button type="button" data-show-all="0" class="${!showAll ? "active" : ""}">核心参数</button>
            <button type="button" data-show-all="1" class="${showAll ? "active" : ""}">展开全部</button>
          </div>
          ${onResetPreset ? `<button type="button" class="btn btn-sm" id="btn-cfg-reset" title="恢复当前下拉框所选预设的默认参数">重置预设</button>` : ""}
          ${onOpenJson ? `<button type="button" class="btn btn-sm" id="btn-cfg-json" title="打开原始 JSON 编辑器">JSON 编辑</button>` : ""}
          ${onGotoStrategy ? `<button type="button" class="btn btn-cyan btn-sm" id="btn-cfg-goto-strategy">前往策略工作台 →</button>` : ""}
        </div>
      </div>

      <div class="config-page-scroll" id="config-scroll-body">
        <div class="config-page-inner">
          <div class="config-section-label">
            <span>核心任务参数</span>
            <span class="config-section-hint">任务模式、初末轨边界、推进姿态与测控经度窗口</span>
          </div>

          <div class="config-grid-2">
            <!-- Left Column: Task Mode + Initial State + Target Orbit -->
            <div class="config-col-stack">
              <!-- Section A: 任务模式与运行选项 -->
              <div class="param-card">
                <div class="param-card-head">
                  <span class="param-card-title">任务模式与点火次数</span>
                  <span class="pill pill-cyan mono">${escHtml(mode)}</span>
                </div>
                <div class="grid-2">
                  <div class="field" data-search="任务模式 mission_mode">
                    <label class="field-label"><span>任务模式</span></label>
                    <select data-path="planner.mission_mode">
                      <option value="auto" ${mode === "auto" ? "selected" : ""}>auto (自动识别)</option>
                      <option value="supersync_5burn" ${mode === "supersync_5burn" ? "selected" : ""}>supersync_5burn (4A+1P)</option>
                      <option value="supersync_na1p" ${mode === "supersync_na1p" ? "selected" : ""}>supersync_na1p (通用 NA+1P)</option>
                      <option value="standard_4burn" ${mode === "standard_4burn" ? "selected" : ""}>standard_4burn (标准 4A)</option>
                      <option value="standard_na" ${mode === "standard_na" ? "selected" : ""}>standard_na (通用 NA)</option>
                    </select>
                  </div>
                  <div class="field" data-search="点火次数 maneuver_count_user">
                    <label class="field-label"><span>指定点火次数 N</span><span class="field-unit">0=自动 / 2~8</span></label>
                    <input type="number" min="0" max="10" step="1" data-sync-count="1" value="${burnCount}" />
                  </div>
                </div>
                <div class="grid-2">
                  <div class="field" data-search="优化范围 optimize_mode">
                    <label class="field-label"><span>优化范围</span></label>
                    <select data-runopt="optimize_mode">
                      <option value="auto" ${runOpts.optimize_mode === "auto" ? "selected" : ""}>auto (自动全局/单q)</option>
                      <option value="global_q" ${runOpts.optimize_mode === "global_q" ? "selected" : ""}>global_q (全局多 q 竞争)</option>
                      <option value="single_q" ${runOpts.optimize_mode === "single_q" ? "selected" : ""}>single_q (单 q 精优)</option>
                    </select>
                  </div>
                  <div class="field" data-search="HPOP 后处理 hpop_mode">
                    <label class="field-label"><span>优化后 HPOP 衔接</span></label>
                    <select data-runopt="hpop_mode">
                      <option value="none" ${runOpts.hpop_mode === "none" ? "selected" : ""}>none (仅 J2 连续推力)</option>
                      <option value="verify" ${runOpts.hpop_mode === "verify" ? "selected" : ""}>verify (自动 HPOP 验算)</option>
                      <option value="refine" ${runOpts.hpop_mode === "refine" ? "selected" : ""}>refine (自动 HPOP 精修)</option>
                    </select>
                  </div>
                </div>
                <div class="grid-2">
                  <div class="field" data-search="星历坐标系 coordinate_system">
                    <label class="field-label"><span>STK .e 星历坐标系</span></label>
                    <select data-runopt="coordinate_system">
                      <option value="Fixed" ${runOpts.coordinate_system === "Fixed" ? "selected" : ""}>Fixed (地球固连系)</option>
                      <option value="J2000" ${runOpts.coordinate_system === "J2000" ? "selected" : ""}>J2000 (地心惯性系)</option>
                    </select>
                  </div>
                  <div class="field" data-search="卫星名称 satellite_name">
                    <label class="field-label"><span>卫星代号</span></label>
                    <input type="text" data-runopt="satellite_name" value="${escHtml(runOpts.satellite_name)}" />
                  </div>
                </div>
                ${toggleField(cfg, "planner.force_user_count", "强制使用指定点火次数", "force_user_count")}
                <div class="toggle-row" data-search="同步导出 Excel export_xlsx">
                  <span><strong>优化完成同步导出 Excel</strong></span>
                  <label class="switch">
                    <input type="checkbox" data-runopt-bool="export_xlsx" ${runOpts.export_xlsx ? "checked" : ""} />
                    <span class="switch-slider"></span>
                  </label>
                </div>
              </div>

              <!-- Section B: 初始轨道与质量 (4 Formats) -->
              <div class="param-card">
                <div class="param-card-head">
                  <span class="param-card-title">初始轨道与质量</span>
                  <span class="field-unit">4 种注入格式</span>
                </div>
                <div class="segmented full">
                  <button type="button" data-init-type="keplerian" class="${initType === "keplerian" ? "active" : ""}">开普勒</button>
                  <button type="button" data-init-type="cartesian_j2000" class="${initType === "cartesian_j2000" ? "active" : ""}">J2000</button>
                  <button type="button" data-init-type="cartesian_ecef" class="${initType === "cartesian_ecef" ? "active" : ""}">ECEF</button>
                  <button type="button" data-init-type="tle" class="${initType === "tle" ? "active" : ""}">TLE</button>
                </div>
                ${renderInitialStateFields(cfg)}
              </div>

              <!-- Section C: 目标轨道与终端约束 -->
              <div class="param-card">
                <div class="param-card-head">
                  <span class="param-card-title">目标轨道与终端约束</span>
                  <span class="field-unit">GEO / 目标轨</span>
                </div>
                <div class="grid-2">
                  ${numField(cfg, "target.a_km", "目标半长轴 a*", "km", "0.1")}
                  ${numField(cfg, "target.e", "目标偏心率 e*", "", "0.0001")}
                  ${numField(cfg, "target.i_deg", "目标倾角 i*", "deg", "0.01")}
                  ${numField(cfg, "target.lon_degE", "定点经度 λ*", "°E", "0.1")}
                </div>
                ${numField(cfg, "target.dv_lon_margin_mps", "经度保持 ΔV 余量", "m/s", "1")}
                ${toggleField(cfg, "target.raan_constraint_enabled", "启用终端 RAAN 窗口约束")}
                ${cfg.target?.raan_constraint_enabled ? `
                  <div class="grid-2">
                    <div class="field" data-search="RAAN 下限 raan_window_deg"><label class="field-label"><span>RAAN 下限</span><span class="field-unit">deg</span></label><input type="number" step="0.1" data-vec="target.raan_window_deg:0" value="${cfg.target.raan_window_deg?.[0] ?? 0}" /></div>
                    <div class="field" data-search="RAAN 上限 raan_window_deg"><label class="field-label"><span>RAAN 上限</span><span class="field-unit">deg</span></label><input type="number" step="0.1" data-vec="target.raan_window_deg:1" value="${cfg.target.raan_window_deg?.[1] ?? 360}" /></div>
                  </div>` : ""}
                ${toggleField(cfg, "target.raan_delta_constraint_enabled", "启用 ΔRAAN 相对漂移约束")}
                ${cfg.target?.raan_delta_constraint_enabled ? `
                  <div class="grid-2">
                    <div class="field" data-search="ΔRAAN 下限 raan_delta_window_deg"><label class="field-label"><span>ΔRAAN 下限</span><span class="field-unit">deg</span></label><input type="number" step="0.1" data-vec="target.raan_delta_window_deg:0" value="${cfg.target.raan_delta_window_deg?.[0] ?? -180}" /></div>
                    <div class="field" data-search="ΔRAAN 上限 raan_delta_window_deg"><label class="field-label"><span>ΔRAAN 上限</span><span class="field-unit">deg</span></label><input type="number" step="0.1" data-vec="target.raan_delta_window_deg:1" value="${cfg.target.raan_delta_window_deg?.[1] ?? 180}" /></div>
                  </div>` : ""}
              </div>
            </div>

            <!-- Right Column: Engine + Longitude Windows -->
            <div class="config-col-stack">
              <!-- Section D: 推进系统与姿态控制律 -->
              <div class="param-card">
                <div class="param-card-head">
                  <span class="param-card-title">推进系统与姿态控制律</span>
                  <span class="field-unit">主推 / 沉底</span>
                </div>
                <div class="grid-2">
                  ${numField(cfg, "engine.F_main_N", "主发动机推力", "N", "1")}
                  ${numField(cfg, "engine.Isp_main_s", "主发动机比冲", "s", "0.1")}
                  ${numField(cfg, "engine.attitude_control_efficiency", "姿控耗量系数", "ratio", "0.0001")}
                  ${numField(cfg, "burn_limit.max_total_burn_time_min", "单次最大时长", "min", "1")}
                </div>
                <div class="grid-3">
                  ${numField(cfg, "engine.F_set_N", "沉底推力", "N", "1")}
                  ${numField(cfg, "engine.Isp_set_s", "沉底比冲", "s", "1")}
                  ${numField(cfg, "engine.tau_set_s", "沉底时长", "s", "10")}
                </div>
                ${toggleField(cfg, "engine.use_settling", "启用点火前沉底阶段")}
                <div class="grid-2">
                  <div class="field" data-search="姿态控制律 attitude_mode">
                    <label class="field-label"><span>全局推力姿态律</span></label>
                    <select data-path="engine.attitude_mode">
                      <option value="local_horizontal_yaw" ${attMode === "local_horizontal_yaw" ? "selected" : ""}>局部水平面偏航</option>
                      <option value="inertial_fixed" ${attMode === "inertial_fixed" ? "selected" : ""}>惯性定向推力</option>
                      <option value="vnc_fixed" ${attMode === "vnc_fixed" ? "selected" : ""}>VNC 固定偏航</option>
                    </select>
                  </div>
                  <div class="field" data-search="惯性锚点 inertial_anchor">
                    <label class="field-label"><span>惯性定向锚点</span></label>
                    <select data-path="engine.inertial_anchor">
                      <option value="midpoint" ${(cfg.engine?.inertial_anchor || "midpoint") === "midpoint" ? "selected" : ""}>midpoint (燃烧中点)</option>
                      <option value="ignition" ${cfg.engine?.inertial_anchor === "ignition" ? "selected" : ""}>ignition (点火时刻)</option>
                    </select>
                  </div>
                </div>
                <div class="field" data-search="逐次混配姿态 per_burn_attitude_modes">
                  <label class="field-label"><span>逐次点火混配姿态 (JSON 映射)</span><span class="field-unit">可选</span></label>
                  <input type="text" data-json-path="engine.per_burn_attitude_modes" value="${escHtml(perBurnAtt)}" placeholder='{"4":"inertial_fixed"}' />
                </div>
              </div>

              <!-- Section E: 测控经度窗口 -->
              <div class="param-card">
                <div class="param-card-head">
                  <span class="param-card-title">测控经度窗口</span>
                  <span class="field-unit">degE</span>
                </div>
                ${renderLongitudeBar(cfg.longitude)}
                <div class="grid-2">
                  <div class="field" data-search="规划窗口下限 planning_window_degE"><label class="field-label"><span>规划窗口下限</span><span class="field-unit">°E</span></label><input type="number" step="1" data-vec="longitude.planning_window_degE:0" value="${cfg.longitude?.planning_window_degE?.[0] ?? 45}" /></div>
                  <div class="field" data-search="规划窗口上限 planning_window_degE"><label class="field-label"><span>规划窗口上限</span><span class="field-unit">°E</span></label><input type="number" step="1" data-vec="longitude.planning_window_degE:1" value="${cfg.longitude?.planning_window_degE?.[1] ?? 175}" /></div>
                  <div class="field" data-search="原始窗口下限 raw_window_degE"><label class="field-label"><span>原始窗口下限</span><span class="field-unit">°E</span></label><input type="number" step="1" data-vec="longitude.raw_window_degE:0" value="${cfg.longitude?.raw_window_degE?.[0] ?? 40}" /></div>
                  <div class="field" data-search="原始窗口上限 raw_window_degE"><label class="field-label"><span>原始窗口上限</span><span class="field-unit">°E</span></label><input type="number" step="1" data-vec="longitude.raw_window_degE:1" value="${cfg.longitude?.raw_window_degE?.[1] ?? 180}" /></div>
                </div>
                <div class="field" data-search="经度约束模式 constraint_mode">
                  <label class="field-label"><span>经度约束判定模式</span></label>
                  <select data-path="longitude.constraint_mode">
                    <option value="impulse_point" ${(cfg.longitude?.constraint_mode || "impulse_point") === "impulse_point" ? "selected" : ""}>impulse_point (脉冲点/关机点)</option>
                    <option value="full_arc" ${cfg.longitude?.constraint_mode === "full_arc" ? "selected" : ""}>full_arc (全燃烧弧段)</option>
                  </select>
                </div>
                ${renderPerBurnLonEditor(cfg, burnCount)}
              </div>
            </div>
          </div>

          <!-- Advanced Section -->
          <div class="config-section-label" style="margin-top:4px;">
            <span>高级与底层求解参数</span>
            <span class="config-section-hint">点击单栏按需展开，或在右上角切换「展开全部」</span>
          </div>

          <div class="config-grid-2">
            <!-- Advanced Accordion 1: ΔV 分配与尾段/赤道修圆控制 -->
            <details class="accordion" ${showAll ? "open" : ""}>
              <summary>
                <span>ΔV 分配、尾段定半长轴与赤道修圆</span>
                <span class="acc-arrow">▶</span>
              </summary>
              <div class="accordion-body">
                <div class="grid-2">
                  ${numField(cfg, "burn_limit.preferred_total_burn_time_min", "推荐单次时长", "min", "1")}
                  ${numField(cfg, "burn_limit.design_dv_per_burn_mps", "设计单次 ΔV", "m/s", "5")}
                  ${numField(cfg, "distribution.max_uniform_dv_spread_mps", "均匀性最大极差", "m/s", "1")}
                  ${numField(cfg, "distribution.tail_dv_est_user_mps", "尾段估算 ΔV", "m/s", "1")}
                </div>
                ${toggleField(cfg, "supersynchronous_transfer.tail_fixed_enabled", "超同步尾段固定半长轴控制")}
                <div class="grid-2">
                  ${numField(cfg, "supersynchronous_transfer.a_tail_apogee_plus_fixed_km", "末远地点后 a", "km", "0.1")}
                  ${numField(cfg, "supersynchronous_transfer.a_tail_perigee_plus_fixed_km", "末近地点后 a", "km", "0.1")}
                </div>
                ${toggleField(cfg, "standard_transfer.allow_equatorial_trim_burn", "标准转移赤道圆化修圆 (NA+1Trim)")}
                ${numField(cfg, "standard_transfer.equatorial_trim_e_threshold", "触发修圆偏心率阈值", "", "0.0005")}
              </div>
            </details>

            <!-- Advanced Accordion 2: 拱点相位、偏拱点与硬约束搜索 -->
            <details class="accordion" ${showAll ? "open" : ""}>
              <summary>
                <span>拱点相位、偏拱点与硬约束规划 (q / Hp)</span>
                <span class="acc-arrow">▶</span>
              </summary>
              <div class="accordion-body">
                ${toggleField(cfg, "hard_constraint_planner.enabled", "启用 V5.1 硬约束相位搜索")}
                <div class="grid-2">
                  ${textField(cfg, "hard_constraint_planner.q_AA_user", "指定 q_AA 序列", "逗号分隔", "如: 2, 3, 2")}
                  ${numField(cfg, "hard_constraint_planner.q_AP_user", "指定 q_AP", "空=自动", "1")}
                  ${numField(cfg, "apsis.search_revolutions_max", "最大搜索圈数", "rev", "1")}
                  ${numField(cfg, "apsis.q_AA_default", "默认 q_AA 间隔", "rev", "1")}
                </div>
                <div class="field" data-search="固定近地点目标 fixed_hp_targets_km">
                  <label class="field-label"><span>固定近地点高度目标 (JSON)</span><span class="field-unit">km</span></label>
                  <input type="text" data-json-path="hard_constraint_planner.fixed_hp_targets_km" value="${escHtml(fixedHp)}" placeholder='{"1": 3933.0}' />
                </div>
                ${toggleField(cfg, "apsis.allow_off_apsis_burn", "允许偏拱点点火 (满足 RAAN)")}
                <div class="grid-2">
                  ${numField(cfg, "apsis.off_apsis_max_offset_min", "偏拱点最大偏置", "min", "1")}
                  <div class="field" data-search="逐次偏拱点偏置 per_burn_apsis_offset_min"><label class="field-label"><span>逐次偏拱点偏置 (JSON)</span><span class="field-unit">min</span></label><input type="text" data-json-path="apsis.per_burn_apsis_offset_min" value="${escHtml(perBurnOff)}" /></div>
                </div>
              </div>
            </details>

            <!-- Advanced Accordion 3: 偏航角边界与初值模板 -->
            <details class="accordion" ${showAll ? "open" : ""}>
              <summary>
                <span>偏航角边界与初值模板 (alpha)</span>
                <span class="acc-arrow">▶</span>
              </summary>
              <div class="accordion-body">
                ${toggleField(cfg, "alpha.optimize_alpha", "自动优化偏航角")}
                <div class="grid-2">
                  ${numField(cfg, "alpha.alpha_default_deg", "默认偏航角", "deg", "0.5")}
                  ${numField(cfg, "alpha.smooth_alpha_weight", "偏航平滑权重", "", "0.005")}
                </div>
                ${textField(cfg, "alpha.initial_template_deg", "偏航初值模板", "deg 逗号分隔", "15, 10, 9, 11.37, -176.29")}
              </div>
            </details>

            <!-- Advanced Accordion 4: 终端容差、地球常数与优化器超参 -->
            <details class="accordion" ${showAll ? "open" : ""}>
              <summary>
                <span>终端容差、地球常数与优化器超参</span>
                <span class="acc-arrow">▶</span>
              </summary>
              <div class="accordion-body">
                <div class="grid-2">
                  ${numField(cfg, "terminal_tolerance.a_km", "终端半长轴容差", "km", "0.1")}
                  ${numField(cfg, "terminal_tolerance.e", "终端偏心率容差", "", "0.00005")}
                  ${numField(cfg, "terminal_tolerance.i_deg", "终端倾角容差", "deg", "0.001")}
                  ${numField(cfg, "terminal_tolerance.lon_deg", "终端经度容差", "deg", "0.005")}
                </div>
                <div class="grid-2">
                  ${numField(cfg, "continuous_thrust_optimizer.time_step_s", "连续推力时间步长", "s", "1")}
                  ${numField(cfg, "continuous_thrust_optimizer.yaw_step_deg", "连续推力偏航步长", "deg", "0.01")}
                  ${numField(cfg, "continuous_thrust_optimizer.history_sample_interval_s", "轨迹输出采样间隔", "s", "10")}
                  ${numField(cfg, "continuous_thrust_optimizer.max_global_q_candidates", "全局竞争最大 q 数", "", "1")}
                </div>
                <div class="grid-2">
                  ${numField(cfg, "earth.numerical_propagation_step_s", "J2 数值积分步长", "s", "10")}
                  ${numField(cfg, "optimizer.time_budget_sec", "优化时间预算", "s", "5")}
                </div>
                ${toggleField(cfg, "earth.use_J2", "启用地球 J2 扁率摄动")}
              </div>
            </details>
          </div>
        </div>
      </div>
    </section>
  `;

  // Restore open accordion states & exact scroll position so toggling RAAN/longitude never jumps to top
  if (prevOpenStates.length) {
    container.querySelectorAll("details.accordion").forEach((d, i) => {
      if (prevOpenStates[i] !== undefined) d.open = prevOpenStates[i];
    });
  }
  const newScrollEl = container.querySelector("#config-scroll-body");
  if (newScrollEl && prevScrollTop > 0) {
    newScrollEl.scrollTop = prevScrollTop;
  }

  // Re-apply active search filter after re-render
  if (state.paramSearch) {
    applyParamSearchFilter(container, state.paramSearch);
  }

  // Wire toolbar action buttons
  const btnReset = container.querySelector("#btn-cfg-reset");
  if (btnReset && onResetPreset) btnReset.addEventListener("click", () => onResetPreset());

  const btnJson = container.querySelector("#btn-cfg-json");
  if (btnJson && onOpenJson) btnJson.addEventListener("click", () => onOpenJson());

  const btnGoto = container.querySelector("#btn-cfg-goto-strategy");
  if (btnGoto && onGotoStrategy) btnGoto.addEventListener("click", () => onGotoStrategy());

  // Wire listeners
  container.querySelectorAll("[data-show-all]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.showAllParams = btn.dataset.showAll === "1";
      rerender(false);
    });
  });

  const searchInput = container.querySelector("#param-search-input");
  if (searchInput) {
    searchInput.addEventListener("input", (e) => {
      state.paramSearch = e.target.value;
      applyParamSearchFilter(container, state.paramSearch);
    });
  }

  container.querySelectorAll("[data-init-type]").forEach((btn) => {
    btn.addEventListener("click", () => {
      cfg.initial.state_input_type = btn.dataset.initType;
      rerender(true);
      onChange();
    });
  });

  container.querySelectorAll("[data-sync-count]").forEach((inp) => {
    inp.addEventListener("change", () => {
      const n = Math.max(0, Math.min(10, parseInt(inp.value, 10) || 0));
      setByPath(cfg, "planner.maneuver_count_user", n);
      setByPath(cfg, "maneuver_count.user", n);
      rerender(true);
      onChange();
    });
  });

  // Per-burn longitude window controls
  const ensurePerBurnLon = () => {
    if (!cfg.longitude) cfg.longitude = {};
    if (!cfg.longitude.per_burn_windows_degE || typeof cfg.longitude.per_burn_windows_degE !== "object") {
      cfg.longitude.per_burn_windows_degE = {};
    }
    return cfg.longitude.per_burn_windows_degE;
  };
  const globalPlanWin = () => {
    const w = cfg.longitude?.planning_window_degE;
    return Array.isArray(w) && w.length >= 2 ? [Number(w[0]), Number(w[1])] : [45, 175];
  };

  container.querySelectorAll("[data-pbl-enable]").forEach((chk) => {
    chk.addEventListener("change", () => {
      const map = ensurePerBurnLon();
      const key = String(chk.dataset.pblEnable);
      if (chk.checked) {
        const [lo, hi] = globalPlanWin();
        if (!Array.isArray(map[key])) map[key] = [lo, hi];
      } else {
        delete map[key];
      }
      rerender(true);
      onChange();
    });
  });

  container.querySelectorAll("[data-pbl-val]").forEach((inp) => {
    inp.addEventListener("change", () => {
      const [key, sideStr] = inp.dataset.pblVal.split(":");
      const side = Number(sideStr);
      const map = ensurePerBurnLon();
      const [lo, hi] = globalPlanWin();
      if (!Array.isArray(map[key]) || map[key].length < 2) {
        map[key] = [lo, hi];
      }
      const val = Number(inp.value);
      if (Number.isFinite(val)) {
        map[key][side] = val;
      }
      rerender(true);
      onChange();
    });
  });

  const btnPblAll = container.querySelector("#btn-pbl-init-all");
  if (btnPblAll) {
    btnPblAll.addEventListener("click", () => {
      const map = ensurePerBurnLon();
      const [lo, hi] = globalPlanWin();
      const count = burnCount > 0 ? burnCount : 5;
      for (let i = 1; i <= count; i++) {
        if (!Array.isArray(map[String(i)])) map[String(i)] = [lo, hi];
      }
      rerender(true);
      onChange();
    });
  }

  const btnPblClear = container.querySelector("#btn-pbl-clear");
  if (btnPblClear) {
    btnPblClear.addEventListener("click", () => {
      if (cfg.longitude) cfg.longitude.per_burn_windows_degE = {};
      rerender(true);
      onChange();
    });
  }

  container.querySelectorAll("[data-bj-path]").forEach((el) => {
    el.addEventListener("change", () => {
      const path = el.dataset.bjPath;
      const trimmed = el.value.trim();
      if (!trimmed) {
        setByPath(cfg, path, "");
        el.style.borderColor = "";
        el.title = "默认按北京时间 (UTC+8) 解析，可省略时区";
        onChange();
        return;
      }
      const utcIso = beijingTextToUtcIso(trimmed);
      if (!utcIso) {
        el.style.borderColor = "#f43f5e";
        el.title = "时间格式无效，请输入如 2026-05-14 21:09:19 (默认北京时间 UTC+8)";
        return;
      }
      setByPath(cfg, path, utcIso);
      el.value = utcIsoToBeijingText(utcIso);
      el.style.borderColor = "";
      el.title = `对应 UTC: ${utcIso}`;
      const unitEl = el.closest(".field")?.querySelector(".field-unit");
      if (unitEl) unitEl.title = `对应 UTC: ${utcIso}`;
      onChange();
    });
  });

  container.querySelectorAll("[data-path]").forEach((el) => {
    el.addEventListener("change", () => {
      const path = el.dataset.path;
      let val;
      if (el.type === "checkbox") {
        val = el.checked;
        setByPath(cfg, path, val);
        if (path.includes("raan")) rerender(true);
      } else if (el.type === "number") {
        val = el.value === "" ? null : Number(el.value);
        setByPath(cfg, path, val);
      } else if (el.dataset.type === "list") {
        val = el.value.split(",").map((s) => s.trim()).filter(Boolean).map((s) => (Number.isFinite(Number(s)) ? Number(s) : s));
        setByPath(cfg, path, val);
      } else {
        val = el.value;
        setByPath(cfg, path, val);
        if (path === "planner.mission_mode") rerender(true);
      }
      onChange();
    });
  });

  container.querySelectorAll("[data-vec]").forEach((el) => {
    el.addEventListener("change", () => {
      const [path, idxStr] = el.dataset.vec.split(":");
      const idx = Number(idxStr);
      let arr = getByPath(cfg, path);
      if (!Array.isArray(arr)) arr = [0, 0, 0];
      arr[idx] = Number(el.value) || 0;
      setByPath(cfg, path, arr);
      if (path.startsWith("longitude.")) rerender(true);
      onChange();
    });
  });

  container.querySelectorAll("[data-json-path]").forEach((el) => {
    el.addEventListener("change", () => {
      try {
        const parsed = el.value.trim() ? JSON.parse(el.value) : {};
        setByPath(cfg, el.dataset.jsonPath, parsed);
        el.style.borderColor = "";
        onChange();
      } catch {
        el.style.borderColor = "#f43f5e";
      }
    });
  });

  container.querySelectorAll("[data-runopt]").forEach((el) => {
    el.addEventListener("change", () => {
      runOpts[el.dataset.runopt] = el.value;
      onChange();
    });
  });

  container.querySelectorAll("[data-runopt-bool]").forEach((el) => {
    el.addEventListener("change", () => {
      runOpts[el.dataset.runoptBool] = el.checked;
      onChange();
    });
  });
}

export const renderStrategyConfigPanel = renderConfigPage;
