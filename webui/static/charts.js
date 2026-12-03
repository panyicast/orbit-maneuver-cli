/**
 * High-DPI Scientific Chart Suite for SMART Orbit Strategy WebUI.
 * Zero external CDN dependencies — crisp Retina canvas rendering + interactive tooltips.
 */

import {
  DEG2RAD,
  OMEGA_E_RAD_S,
  RAD2DEG,
  getStkEarthTextures,
  gmstRadAtUtc,
  sunPositionAtUtc,
  wrapLon180,
} from "/earth_astro.js";

const RE_KM = 6378.137;
const MU_EARTH = 398600.4418;

function setupCanvas(canvas) {
  const parent = canvas.parentElement;
  const rect = parent ? parent.getBoundingClientRect() : canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(260, Math.floor(rect.width || 560));
  const h = Math.max(200, Math.floor(rect.height || 320));
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawEmptyMessage(ctx, w, h, text) {
  ctx.fillStyle = "#080e1b";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#64748b";
  ctx.font = '500 13px "Inter", "Microsoft YaHei UI", sans-serif';
  ctx.textAlign = "center";
  ctx.fillText(text, w / 2, h / 2);
  ctx.textAlign = "left";
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

/**
 * 1. Orbit Evolution Multi-Axis Chart (a_km / Hp / Ha, i_deg, e vs elapsed hours)
 */
export function renderOrbitEvolutionChart(canvas, tooltipEl, { points = [], burns = [], metric = "a_i" }) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (!points.length) {
    drawEmptyMessage(ctx, w, h, "请先运行「脉冲规划」或「连续推力优化」生成轨道演化曲线");
    return;
  }

  ctx.fillStyle = "#080e1b";
  ctx.fillRect(0, 0, w, h);

  const pad = { l: 58, r: 58, t: 38, b: 34 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const timesH = points.map((p) => (p.t_s || 0) / 3600);
  const maxT = Math.max(1, timesH[timesH.length - 1]);

  let leftVals, leftLabel, leftColor, rightVals, rightLabel, rightColor;
  if (metric === "hp_ha") {
    leftVals = points.map((p) => p.a_km * (1 - p.e) - RE_KM);
    rightVals = points.map((p) => p.a_km * (1 + p.e) - RE_KM);
    leftLabel = "近地点高度 Hp (km)";
    rightLabel = "远地点高度 Ha (km)";
    leftColor = "#38bdf8";
    rightColor = "#10b981";
  } else if (metric === "e_m") {
    leftVals = points.map((p) => p.e);
    rightVals = points.map((p) => p.mass_kg);
    leftLabel = "偏心率 e";
    rightLabel = "航天器质量 (kg)";
    leftColor = "#10b981";
    rightColor = "#a78bfa";
  } else {
    leftVals = points.map((p) => p.a_km);
    rightVals = points.map((p) => p.i_deg);
    leftLabel = "半长轴 a (km)";
    rightLabel = "轨道倾角 i (°)";
    leftColor = "#38bdf8";
    rightColor = "#f59e0b";
  }

  const lMin = Math.min(...leftVals);
  const lMax = Math.max(...leftVals);
  const lSpan = Math.max(1e-6, lMax - lMin);
  const rMin = Math.min(...rightVals);
  const rMax = Math.max(...rightVals);
  const rSpan = Math.max(1e-6, rMax - rMin);

  const xOf = (t) => pad.l + (t / maxT) * pw;
  const yL = (v) => pad.t + ph - ((v - (lMin - lSpan * 0.06)) / (lSpan * 1.12)) * ph;
  const yR = (v) => pad.t + ph - ((v - (rMin - rSpan * 0.06)) / (rSpan * 1.12)) * ph;

  // Grid lines
  ctx.strokeStyle = "rgba(35, 48, 74, 0.7)";
  ctx.lineWidth = 0.8;
  ctx.setLineDash([3, 3]);
  for (let i = 0; i <= 4; i++) {
    const gy = pad.t + (ph * i) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(w - pad.r, gy); ctx.stroke();
    const lv = lMax + lSpan * 0.06 - (lSpan * 1.12 * i) / 4;
    const rv = rMax + rSpan * 0.06 - (rSpan * 1.12 * i) / 4;
    ctx.fillStyle = leftColor;
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.fillText(metric === "e_m" ? lv.toFixed(3) : Math.round(lv).toLocaleString(), pad.l - 6, gy + 3);
    ctx.fillStyle = rightColor;
    ctx.textAlign = "left";
    ctx.fillText(metric === "a_i" ? `${rv.toFixed(1)}°` : Math.round(rv).toLocaleString(), w - pad.r + 6, gy + 3);
  }
  for (let i = 0; i <= 5; i++) {
    const gx = pad.l + (pw * i) / 5;
    ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    ctx.fillText(`${((maxT * i) / 5).toFixed(1)}h`, gx, h - 10);
  }
  ctx.setLineDash([]);

  // Burn vertical bands
  ctx.font = '600 9.5px "JetBrains Mono", monospace';
  for (const b of burns) {
    const x1 = xOf((Number(b.burn_start_min) || 0) / 60);
    const x2 = xOf((Number(b.cutoff_min) || 0) / 60);
    const bw = Math.max(3, x2 - x1);
    ctx.fillStyle = "rgba(245, 158, 11, 0.16)";
    ctx.fillRect(x1, pad.t, bw, ph);
    ctx.strokeStyle = "rgba(245, 158, 11, 0.5)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x1, pad.t); ctx.lineTo(x1, pad.t + ph); ctx.stroke();
    ctx.fillStyle = "#fbbf24";
    ctx.textAlign = "center";
    ctx.fillText(`MV${b.maneuver_index}`, x1 + bw / 2, pad.t - 8);
  }

  // Left curve
  ctx.beginPath();
  for (let i = 0; i < points.length; i++) {
    const px = xOf(timesH[i]), py = yL(leftVals[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = leftColor;
  ctx.lineWidth = 2.1;
  ctx.stroke();

  // Right curve
  ctx.beginPath();
  for (let i = 0; i < points.length; i++) {
    const px = xOf(timesH[i]), py = yR(rightVals[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = rightColor;
  ctx.lineWidth = 1.6;
  ctx.setLineDash([5, 3]);
  ctx.stroke();
  ctx.setLineDash([]);

  // Axis headers
  ctx.font = '600 10px "Inter", "Microsoft YaHei UI", sans-serif';
  ctx.fillStyle = leftColor;
  ctx.textAlign = "left";
  ctx.fillText(leftLabel, pad.l, 14);
  ctx.fillStyle = rightColor;
  ctx.textAlign = "right";
  ctx.fillText(rightLabel, w - pad.r, 14);

  // Interactive hover tooltip
  if (tooltipEl) {
    canvas.onmousemove = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      if (mx < pad.l || mx > w - pad.r) { tooltipEl.style.display = "none"; return; }
      const tHover = ((mx - pad.l) / pw) * maxT;
      let best = 0, bestD = Infinity;
      for (let i = 0; i < timesH.length; i++) {
        const d = Math.abs(timesH[i] - tHover);
        if (d < bestD) { bestD = d; best = i; }
      }
      const pt = points[best];
      tooltipEl.style.display = "block";
      tooltipEl.style.left = `${Math.min(w - 230, Math.max(12, mx + 12))}px`;
      tooltipEl.style.top = `${Math.max(10, ev.clientY - rect.top - 52)}px`;
      tooltipEl.innerHTML = `
        <div style="color:#38bdf8; font-weight:600;">t = ${timesH[best].toFixed(2)} h · ${pt.phase}</div>
        <div>a = ${pt.a_km.toFixed(1)} km | e = ${pt.e.toFixed(5)}</div>
        <div>i = ${pt.i_deg.toFixed(3)}° | λ = ${pt.lon.toFixed(2)}°E | m = ${pt.mass_kg.toFixed(1)} kg</div>
      `;
    };
    canvas.onmouseleave = () => { tooltipEl.style.display = "none"; };
  }
}

/** Generate 1-orbit analytical Keplerian subsatellite ground track for immediate 2D STK map preview */
function samplePreviewGroundTrack(config, steps = 220) {
  const init = config?.initial || {};
  const a = Math.max(RE_KM + 200, Number(init.a_km) || 29478.137);
  const e = Math.max(0, Math.min(0.95, Number(init.e) || 0.7768));
  const inc = (Number(init.i_deg) || 16.5) * DEG2RAD;
  const w = (Number(init.argp_deg) || 200.0) * DEG2RAD;
  const M0 = (Number(init.mean_anomaly_deg) || 1.85) * DEG2RAD;
  const t0Utc = init.t0_epoch || "2026-05-14T13:09:19Z";
  const gmst0 = gmstRadAtUtc(t0Utc, 0);
  const raan = init.raan_deg !== undefined
    ? Number(init.raan_deg) * DEG2RAD
    : ((Number(init.lon_node_deg) || 0) * DEG2RAD + gmst0);

  const n = Math.sqrt(MU_EARTH / (a * a * a));
  const periodS = (2 * Math.PI) / n;

  const cO = Math.cos(raan), sO = Math.sin(raan);
  const cI = Math.cos(inc), sI = Math.sin(inc);
  const cW = Math.cos(w), sW = Math.sin(w);
  const Px = cO * cW - sO * sW * cI, Py = sO * cW + cO * sW * cI, Pz = sW * sI;
  const Qx = -cO * sW - sO * cW * cI, Qy = -sO * sW + cO * cW * cI, Qz = cW * sI;

  const out = [];
  for (let k = 0; k <= steps; k++) {
    const tS = (k / steps) * periodS;
    const M = M0 + n * tS;
    // Solve Kepler's equation E - e*sin(E) = M
    let E = M;
    for (let it = 0; it < 6; it++) {
      E -= (E - e * Math.sin(E) - M) / Math.max(1e-6, 1 - e * Math.cos(E));
    }
    const cosE = Math.cos(E), sinE = Math.sin(E);
    const xp = a * (cosE - e);
    const yp = a * Math.sqrt(Math.max(0, 1 - e * e)) * sinE;
    const xEci = xp * Px + yp * Qx;
    const yEci = xp * Py + yp * Qy;
    const zEci = xp * Pz + yp * Qz;
    const r = Math.hypot(xEci, yEci, zEci) || 1;

    const theta = gmst0 + OMEGA_E_RAD_S * tS;
    const ct = Math.cos(theta), st = Math.sin(theta);
    const xEf = xEci * ct + yEci * st;
    const yEf = -xEci * st + yEci * ct;

    const lonDeg = Math.atan2(yEf, xEf) * RAD2DEG;
    const latDeg = Math.asin(Math.max(-1, Math.min(1, zEci / r))) * RAD2DEG;
    out.push({
      t_s: tS,
      t_min: tS / 60,
      phase: "coast",
      lon: lonDeg,
      lat: latDeg,
      alt_km: r - RE_KM,
      a_km: a,
      e,
      i_deg: inc * RAD2DEG,
      mass_kg: Number(init.m0_kg) || 6515,
    });
  }
  return out;
}

/**
 * 2. STK-Style 2D Equirectangular Ground Track Map (-180..+180 lon, +90..-90 lat)
 * Strictly aligned with STK Basic.bmp texture, solar terminator shading, and TT&C corridor.
 */
export function renderOrbit2DChart(canvas, tooltipEl, { points = [], burns = [], config = null, satName = "SMART_Sat" }) {
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = "#050912";
  ctx.fillRect(0, 0, w, h);

  const tex = getStkEarthTextures(() => {
    renderOrbit2DChart(canvas, tooltipEl, { points, burns, config, satName });
  });

  // Fit exact 2:1 equirectangular map cleanly inside canvas with subtle border
  const pad = { l: 4, r: 4, t: 4, b: 4 };
  const availW = Math.max(200, w - pad.l - pad.r);
  const availH = Math.max(120, h - pad.t - pad.b);
  let mapW = availW;
  let mapH = mapW / 2;
  if (mapH > availH) {
    mapH = availH;
    mapW = mapH * 2;
  }
  const mapX = Math.floor((w - mapW) * 0.5);
  const mapY = Math.floor((h - mapH) * 0.5);

  // Exact equirectangular geographic coordinate mapping:
  // u = 0 at -180 deg, u = 0.5 at 0 deg (Greenwich), u = 1 at +180 deg
  // v = 0 at +90 deg N, v = 0.5 at 0 deg Equator, v = 1 at -90 deg S
  const xOfLon = (lonDeg) => mapX + ((wrapLon180(lonDeg) + 180) / 360) * mapW;
  const yOfLat = (latDeg) => mapY + ((90 - Math.max(-90, Math.min(90, Number(latDeg) || 0))) / 180) * mapH;

  ctx.save();
  ctx.beginPath();
  ctx.rect(mapX, mapY, mapW, mapH);
  ctx.clip();

  // 1. STK Basic.bmp World Map Base Layer
  if (tex.dayImg) {
    ctx.drawImage(tex.dayImg, mapX, mapY, mapW, mapH);
  } else {
    ctx.fillStyle = "#0b223d";
    ctx.fillRect(mapX, mapY, mapW, mapH);
  }

  // 2. Solar Day/Night Terminator Overlay (exact astronomical sub-solar point at mission epoch)
  const trackPts = points.length > 1 ? points : samplePreviewGroundTrack(config);
  const lastPt = trackPts[trackPts.length - 1] || { t_s: 0 };
  const t0Utc = config?.initial?.t0_epoch || "2026-05-14T13:09:19Z";
  const sun = sunPositionAtUtc(t0Utc, lastPt.t_s || 0);
  const sunLatRad = sun.subLatDeg * DEG2RAD;
  const sunLonRad = sun.subLonDeg * DEG2RAD;

  // Draw crisp smooth night-side shading polygon matching STK's terminator curve
  const tanSunLat = Math.tan(sunLatRad);
  if (Math.abs(tanSunLat) > 1e-4) {
    ctx.beginPath();
    const steps = 180;
    for (let i = 0; i <= steps; i++) {
      const lonDeg = -180 + (360 * i) / steps;
      const dLon = lonDeg * DEG2RAD - sunLonRad;
      const termLat = Math.atan(-Math.cos(dLon) / tanSunLat) * RAD2DEG;
      const px = mapX + (i / steps) * mapW;
      const py = yOfLat(termLat);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    // Night hemisphere is South when sunLat > 0, North when sunLat < 0
    const nightPoleY = sun.subLatDeg >= 0 ? mapY + mapH : mapY;
    ctx.lineTo(mapX + mapW, nightPoleY);
    ctx.lineTo(mapX, nightPoleY);
    ctx.closePath();
    ctx.fillStyle = "rgba(4, 10, 22, 0.44)";
    ctx.fill();
  }

  // 3. TT&C Longitude Planning Corridor (semi-transparent emerald band)
  const planWin = config?.longitude?.planning_window_degE || [45, 175];
  const w0 = wrapLon180(planWin[0]);
  const w1 = wrapLon180(planWin[1]);
  ctx.fillStyle = "rgba(16, 185, 129, 0.13)";
  if (w0 <= w1) {
    const x1 = xOfLon(w0), x2 = xOfLon(w1);
    ctx.fillRect(x1, mapY, x2 - x1, mapH);
    ctx.strokeStyle = "rgba(16, 185, 129, 0.42)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(x1, mapY); ctx.lineTo(x1, mapY + mapH); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x2, mapY); ctx.lineTo(x2, mapY + mapH); ctx.stroke();
  } else {
    // Wraps across antimeridian ±180°
    const x1 = xOfLon(w0), x2 = xOfLon(w1);
    ctx.fillRect(x1, mapY, mapX + mapW - x1, mapH);
    ctx.fillRect(mapX, mapY, x2 - mapX, mapH);
  }
  ctx.setLineDash([]);

  // Target GEO longitude vertical reference line + diamond beacon
  const tgtLon = Number(config?.target?.lon_degE);
  if (Number.isFinite(tgtLon)) {
    const xt = xOfLon(tgtLon);
    const yt = yOfLat(0);
    ctx.strokeStyle = "rgba(16, 185, 129, 0.55)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(xt, mapY); ctx.lineTo(xt, mapY + mapH); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#10b981";
    ctx.beginPath();
    ctx.arc(xt, yt, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ecfdf5";
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // 4. STK Dotted Lat/Lon Graticule (-150..150, -60..60)
  ctx.strokeStyle = "rgba(226, 232, 240, 0.28)";
  ctx.lineWidth = 0.7;
  ctx.setLineDash([2, 3]);
  for (let lon = -150; lon <= 150; lon += 30) {
    const gx = xOfLon(lon);
    ctx.beginPath(); ctx.moveTo(gx, mapY); ctx.lineTo(gx, mapY + mapH); ctx.stroke();
  }
  for (let lat = -60; lat <= 60; lat += 30) {
    const gy = yOfLat(lat);
    ctx.beginPath(); ctx.moveTo(mapX, gy); ctx.lineTo(mapX + mapW, gy); ctx.stroke();
  }
  ctx.setLineDash([]);

  // 5. Subsatellite Ground Track (exact wrap-aware antimeridian splitting)
  for (let i = 1; i < trackPts.length; i++) {
    const p1 = trackPts[i - 1], p2 = trackPts[i];
    const lon1 = wrapLon180(p1.lon), lon2 = wrapLon180(p2.lon);
    const lat1 = Number(p1.lat) || 0, lat2 = Number(p2.lat) || 0;
    const phase = (p2.phase || "coast").toLowerCase();
    const isBurn = phase !== "coast";

    ctx.strokeStyle = isBurn ? "#f59e0b" : "#22d3ee";
    ctx.lineWidth = isBurn ? 3.2 : 1.35;

    const dLon = lon2 - lon1;
    if (Math.abs(dLon) > 180) {
      // Split cleanly across ±180° antimeridian edge without horizontal jump
      const goingEast = dLon < -180;
      const edge1 = goingEast ? 180 : -180;
      const edge2 = goingEast ? -180 : 180;
      const dist1 = Math.abs(edge1 - lon1);
      const dist2 = Math.abs(lon2 - edge2);
      const frac = dist1 / Math.max(1e-6, dist1 + dist2);
      const latMid = lat1 + frac * (lat2 - lat1);

      ctx.beginPath();
      ctx.moveTo(xOfLon(lon1), yOfLat(lat1));
      ctx.lineTo(xOfLon(edge1), yOfLat(latMid));
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(xOfLon(edge2), yOfLat(latMid));
      ctx.lineTo(xOfLon(lon2), yOfLat(lat2));
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.moveTo(xOfLon(lon1), yOfLat(lat1));
      ctx.lineTo(xOfLon(lon2), yOfLat(lat2));
      ctx.stroke();
    }
  }

  // 6. Burn Markers (MV1..MVN)
  if (burns.length && points.length) {
    ctx.font = '600 10px "JetBrains Mono", monospace';
    for (const b of burns) {
      const midMin = 0.5 * ((Number(b.burn_start_min) || 0) + (Number(b.cutoff_min) || 0));
      let near = points[0], best = Infinity;
      for (const pt of points) {
        const d = Math.abs((pt.t_min || 0) - midMin);
        if (d < best) { best = d; near = pt; }
      }
      const bx = xOfLon(near.lon);
      const by = yOfLat(near.lat);
      ctx.beginPath();
      ctx.arc(bx, by, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = "#f59e0b";
      ctx.fill();
      ctx.strokeStyle = "#fef3c7";
      ctx.lineWidth = 1;
      ctx.stroke();

      const lbl = `MV${b.maneuver_index}`;
      ctx.fillStyle = "rgba(8, 14, 27, 0.82)";
      ctx.fillRect(bx + 5, by - 12, 26, 13);
      ctx.fillStyle = "#fbbf24";
      ctx.fillText(lbl, bx + 7, by - 2);
    }
  }

  // 7. STK-Style Satellite Icon + Label at current/terminal subsatellite point
  const satPt = points.length ? points[points.length - 1] : trackPts[Math.floor(trackPts.length * 0.2)];
  if (satPt) {
    const sx = xOfLon(satPt.lon), sy = yOfLat(satPt.lat);
    ctx.save();
    ctx.translate(sx, sy);
    ctx.rotate(-0.45);
    // Solar panels + bus
    ctx.fillStyle = "#38bdf8";
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 0.8;
    ctx.fillRect(-12, -3, 8, 6); ctx.strokeRect(-12, -3, 8, 6);
    ctx.fillRect(4, -3, 8, 6); ctx.strokeRect(4, -3, 8, 6);
    ctx.fillStyle = "#e2e8f0";
    ctx.fillRect(-3.5, -3.5, 7, 7); ctx.strokeRect(-3.5, -3.5, 7, 7);
    ctx.restore();

    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillStyle = "rgba(5, 9, 18, 0.72)";
    const labelText = `${satName || "SMART_Sat"} (${wrapLon180(satPt.lon).toFixed(1)}°, ${(Number(satPt.lat) || 0).toFixed(1)}°)`;
    const lw = ctx.measureText(labelText).width + 8;
    const lx = sx + lw + 14 > mapX + mapW ? sx - lw - 10 : sx + 10;
    ctx.fillRect(lx, sy - 14, lw, 16);
    ctx.fillStyle = "#67e8f9";
    ctx.fillText(labelText, lx + 4, sy - 2);
  }

  // 8. STK Crisp Axis Labels (inside map edges matching STK 2D style)
  ctx.font = '600 10.5px "JetBrains Mono", monospace';
  ctx.fillStyle = "#e2e8f0";
  ctx.shadowColor = "rgba(0, 0, 0, 0.9)";
  ctx.shadowBlur = 3;
  ctx.textAlign = "center";
  for (let lon = -150; lon <= 150; lon += 30) {
    ctx.fillText(`${lon}`, xOfLon(lon), mapY + mapH - 5);
  }
  ctx.textAlign = "left";
  for (let lat = -60; lat <= 60; lat += 30) {
    ctx.fillText(`${lat}`, mapX + 5, yOfLat(lat) - 3);
  }
  ctx.shadowBlur = 0;

  ctx.restore();

  // Outer frame stroke
  ctx.strokeStyle = "#23304a";
  ctx.lineWidth = 1;
  ctx.strokeRect(mapX + 0.5, mapY + 0.5, mapW - 1, mapH - 1);

  // Interactive hover crosshair & lat/lon telemetry tooltip
  if (tooltipEl) {
    canvas.onmousemove = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      if (mx < mapX || mx > mapX + mapW || my < mapY || my > mapY + mapH) {
        tooltipEl.style.display = "none";
        return;
      }
      const hoverLon = ((mx - mapX) / mapW) * 360 - 180;
      const hoverLat = 90 - ((my - mapY) / mapH) * 180;
      // Find nearest track point within 18px
      let bestPt = null, bestD2 = 324;
      for (const pt of trackPts) {
        const dx = xOfLon(pt.lon) - mx;
        const dy = yOfLat(pt.lat) - my;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) { bestD2 = d2; bestPt = pt; }
      }
      tooltipEl.style.display = "block";
      tooltipEl.style.left = `${Math.min(w - 220, Math.max(10, mx + 12))}px`;
      tooltipEl.style.top = `${Math.max(8, my - 56)}px`;
      if (bestPt) {
        tooltipEl.innerHTML = `
          <div style="color:#38bdf8; font-weight:600;">t = ${(bestPt.t_s / 3600).toFixed(2)}h · ${bestPt.phase}</div>
          <div>经度 ${wrapLon180(bestPt.lon).toFixed(2)}° | 纬度 ${(Number(bestPt.lat) || 0).toFixed(2)}°</div>
          <div>高度 ${fmtNum(bestPt.alt_km, 1)} km | a=${fmtNum(bestPt.a_km, 1)} km</div>
        `;
      } else {
        tooltipEl.innerHTML = `<div>光标位置：${hoverLon >= 0 ? `${hoverLon.toFixed(1)}°E` : `${(-hoverLon).toFixed(1)}°W`}, ${hoverLat >= 0 ? `${hoverLat.toFixed(1)}°N` : `${(-hoverLat).toFixed(1)}°S`}</div>`;
      }
    };
    canvas.onmouseleave = () => { tooltipEl.style.display = "none"; };
  }
}

/**
 * 3. Sub-satellite Longitude Corridor Chart
 */
export function renderLongitudeCorridorChart(canvas, tooltipEl, { points = [], burns = [], config = null }) {
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = "#080e1b";
  ctx.fillRect(0, 0, w, h);
  if (!points.length) {
    drawEmptyMessage(ctx, w, h, "运行连续推力优化后展示星下点经度走廊");
    return;
  }

  const pad = { l: 52, r: 24, t: 24, b: 30 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const timesH = points.map((p) => (p.t_s || 0) / 3600);
  const maxT = Math.max(1, timesH[timesH.length - 1]);
  const xOf = (t) => pad.l + (t / maxT) * pw;
  const yOf = (lon) => {
    const norm = ((lon % 360) + 360) % 360;
    return pad.t + ph - (norm / 360) * ph;
  };

  // Shaded Longitude Windows
  const rawWin = config?.longitude?.raw_window_degE || [40, 180];
  const planWin = config?.longitude?.planning_window_degE || [45, 175];
  const drawBand = (win, fill) => {
    const yTop = yOf(win[1]);
    const yBot = yOf(win[0]);
    ctx.fillStyle = fill;
    ctx.fillRect(pad.l, yTop, pw, Math.max(2, yBot - yTop));
  };
  drawBand(rawWin, "rgba(100, 116, 139, 0.14)");
  drawBand(planWin, "rgba(16, 185, 129, 0.16)");

  // Horizontal longitude grid
  ctx.font = '500 10px "JetBrains Mono", monospace';
  for (const deg of [0, 60, 120, 180, 240, 300, 360]) {
    const gy = yOf(deg === 360 ? 359.99 : deg);
    ctx.strokeStyle = "rgba(35, 48, 74, 0.6)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(w - pad.r, gy); ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "right";
    ctx.fillText(`${deg}°E`, pad.l - 6, gy + 3);
  }
  ctx.setLineDash([]);

  // Target longitude dashed line
  const tgtLon = Number(config?.target?.lon_degE) ?? 120;
  const yTgt = yOf(tgtLon);
  ctx.strokeStyle = "#10b981";
  ctx.setLineDash([5, 3]);
  ctx.beginPath(); ctx.moveTo(pad.l, yTgt); ctx.lineTo(w - pad.r, yTgt); ctx.stroke();
  ctx.setLineDash([]);

  // Subsatellite track (break across 0/360 wrap)
  for (let i = 1; i < points.length; i++) {
    const l1 = ((points[i - 1].lon % 360) + 360) % 360;
    const l2 = ((points[i].lon % 360) + 360) % 360;
    if (Math.abs(l2 - l1) > 120) continue;
    const isBurn = (points[i].phase || "coast") !== "coast";
    ctx.beginPath();
    ctx.moveTo(xOf(timesH[i - 1]), yOf(l1));
    ctx.lineTo(xOf(timesH[i]), yOf(l2));
    ctx.strokeStyle = isBurn ? "#f59e0b" : "rgba(56, 189, 248, 0.55)";
    ctx.lineWidth = isBurn ? 3.5 : 1.1;
    ctx.stroke();
  }

  // Burn ignition/cutoff dots
  for (const b of burns) {
    const bx = xOf((Number(b.burn_start_min) || 0) / 60);
    const by = yOf(Number(b.cutoff_longitude_deg_e) || 0);
    ctx.beginPath();
    ctx.arc(bx, by, 4, 0, Math.PI * 2);
    ctx.fillStyle = b.longitude_ok ? "#10b981" : "#f43f5e";
    ctx.fill();
    ctx.fillStyle = "#fbbf24";
    ctx.textAlign = "left";
    ctx.fillText(`MV${b.maneuver_index} (${Number(b.cutoff_longitude_deg_e).toFixed(1)}°E)`, bx + 6, by - 4);
  }

  ctx.fillStyle = "#34d399";
  ctx.textAlign = "left";
  ctx.fillText(`规划经度走廊 [${planWin[0]}°E, ${planWin[1]}°E] · 定点 ${tgtLon.toFixed(1)}°E`, pad.l, 14);
}

/**
 * 4. Burn Duration Stacked Horizontal Bars + Longitude Compliance
 */
export function renderBurnDurationChart(canvas, { burns = [], maxLimitMin = 90 }) {
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = "#080e1b";
  ctx.fillRect(0, 0, w, h);
  if (!burns.length) {
    drawEmptyMessage(ctx, w, h, "运行优化后展示各次点火沉底/主推时长与上限对比");
    return;
  }

  const pad = { l: 96, r: 92, t: 30, b: 26 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const maxDur = Math.max(maxLimitMin * 1.12, ...burns.map((b) => (Number(b.total_burn_time_min) || 0) * 1.1));
  const xOf = (m) => pad.l + (m / maxDur) * pw;

  // Red vertical threshold line for max_total_burn_time_min
  const xLim = xOf(maxLimitMin);
  ctx.save();
  ctx.strokeStyle = "#f43f5e";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(xLim, pad.t - 6); ctx.lineTo(xLim, pad.t + ph); ctx.stroke();
  ctx.fillStyle = "#fb7185";
  ctx.font = '600 10px "JetBrains Mono", monospace';
  ctx.textAlign = "center";
  ctx.fillText(`上限 ${maxLimitMin.toFixed(0)}m`, xLim, pad.t - 10);
  ctx.restore();

  const rowH = Math.min(48, ph / Math.max(1, burns.length));
  const barH = Math.min(20, rowH * 0.48);

  burns.forEach((b, idx) => {
    const cy = pad.t + rowH * (idx + 0.5);
    const settleM = Number(b.settle_duration_min) || 0;
    const mainM = Number(b.orbit_control_duration_min) || Math.max(0, (Number(b.total_burn_time_min) || 0) - settleM);
    const totM = Number(b.total_burn_time_min) || (settleM + mainM);

    // Label
    ctx.fillStyle = "#f1f5f9";
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.fillText(`MV${b.maneuver_index}(${b.position_label || "A"})`, pad.l - 8, cy + 4);

    // Background rail
    ctx.fillStyle = "#121a2b";
    ctx.fillRect(pad.l, cy - barH / 2, pw, barH);

    // Settling bar (cyan)
    const wSet = Math.max(0, (settleM / maxDur) * pw);
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(pad.l, cy - barH / 2, wSet, barH);

    // Main burn bar (amber or crimson if exceeded)
    const wMain = Math.max(0, (mainM / maxDur) * pw);
    ctx.fillStyle = b.duration_ok === false ? "#f43f5e" : "#f59e0b";
    ctx.fillRect(pad.l + wSet, cy - barH / 2, wMain, barH);

    // Value + Longitude badge on right
    ctx.textAlign = "left";
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.fillStyle = "#f1f5f9";
    ctx.fillText(`${totM.toFixed(1)}m`, pad.l + wSet + wMain + 5, cy + 3);

    const lonStr = `${Number(b.cutoff_longitude_deg_e || 0).toFixed(1)}°E`;
    ctx.fillStyle = b.longitude_ok === false ? "#fb7185" : "#34d399";
    ctx.textAlign = "right";
    ctx.fillText(`${lonStr} ${b.longitude_ok === false ? "✗" : "✓"}`, w - 8, cy + 3);
  });

  // Bottom axis ticks
  ctx.fillStyle = "#64748b";
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const mv = (maxDur * i) / 4;
    ctx.fillText(`${mv.toFixed(0)} min`, xOf(mv), h - 8);
  }
}

/**
 * 5. HPOP Before vs After Differential Correction Convergence Chart
 */
export function renderHpopConvergenceChart(canvas, { beforeComp, afterComp, config }) {
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = "#080e1b";
  ctx.fillRect(0, 0, w, h);
  const comp = afterComp || beforeComp;
  if (!comp || !comp.hpop_terminal) {
    drawEmptyMessage(ctx, w, h, "执行 HPOP 验算或差分修正精修后展示误差收敛对比");
    return;
  }

  const tol = config?.terminal_tolerance || { a_km: 1.0, e: 1e-4, i_deg: 0.01, lon_deg: 0.02 };
  const bT = (beforeComp || comp).hpop_terminal;
  const aT = afterComp ? afterComp.hpop_terminal : null;

  const items = [
    { label: "|Δa| 半长轴", unit: "km", before: Math.abs(bT.a_err_km || 0), after: aT ? Math.abs(aT.a_err_km || 0) : null, tol: Number(tol.a_km) || 1.0 },
    { label: "e 终端偏心率", unit: "", before: Math.abs(bT.post_e || 0), after: aT ? Math.abs(aT.post_e || 0) : null, tol: Number(tol.e) || 1e-4 },
    { label: "|Δi| 倾角误差", unit: "°", before: Math.abs(bT.i_err_deg || 0), after: aT ? Math.abs(aT.i_err_deg || 0) : null, tol: Number(tol.i_deg) || 0.01 },
    { label: "|Δλ| 定点经度", unit: "°", before: Math.abs(bT.lon_err_deg || 0), after: aT ? Math.abs(aT.lon_err_deg || 0) : null, tol: Number(tol.lon_deg) || 0.02 },
  ];

  const pad = { l: 96, r: 108, t: 32, b: 22 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const rowH = ph / items.length;

  ctx.font = '600 10px "Inter", "Microsoft YaHei UI", sans-serif';
  ctx.fillStyle = "#fbbf24";
  ctx.fillText("■ 精修前 / HPOP 复算偏差", pad.l, 16);
  if (aT) {
    ctx.fillStyle = "#10b981";
    ctx.fillText("■ HPOP 精修后偏差", pad.l + 150, 16);
  }

  items.forEach((it, idx) => {
    const y0 = pad.t + idx * rowH;
    const maxVal = Math.max(it.tol * 1.4, it.before * 1.15, (it.after || 0) * 1.15, 1e-6);
    const xTol = pad.l + (it.tol / maxVal) * pw;

    ctx.fillStyle = "#f1f5f9";
    ctx.font = '500 11px "Inter", "Microsoft YaHei UI", sans-serif';
    ctx.textAlign = "right";
    ctx.fillText(it.label, pad.l - 10, y0 + rowH * 0.48);

    // Tolerance dashed tick
    ctx.strokeStyle = "rgba(244, 63, 94, 0.7)";
    ctx.setLineDash([3, 2]);
    ctx.beginPath(); ctx.moveTo(xTol, y0 + 4); ctx.lineTo(xTol, y0 + rowH - 8); ctx.stroke();
    ctx.setLineDash([]);

    // Before bar
    const wb = Math.min(pw, (it.before / maxVal) * pw);
    ctx.fillStyle = it.before > it.tol ? "#f59e0b" : "#38bdf8";
    ctx.fillRect(pad.l, y0 + 8, Math.max(2, wb), aT ? 11 : 18);

    // After bar
    if (aT !== null) {
      const wa = Math.min(pw, (it.after / maxVal) * pw);
      ctx.fillStyle = it.after <= it.tol ? "#10b981" : "#f43f5e";
      ctx.fillRect(pad.l, y0 + 23, Math.max(2, wa), 11);
    }

    // Right values
    ctx.textAlign = "left";
    ctx.font = '500 10px "JetBrains Mono", monospace';
    const d = it.label.includes("偏心率") ? 5 : 3;
    ctx.fillStyle = "#fbbf24";
    ctx.fillText(`${it.before.toFixed(d)}${it.unit}`, w - pad.r + 8, y0 + 17);
    if (aT !== null) {
      ctx.fillStyle = "#34d399";
      ctx.fillText(`→ ${it.after.toFixed(d)}${it.unit}`, w - pad.r + 8, y0 + 32);
    }
  });
}

/**
 * 6. HPOP Longitude Window Safety Margin Ruler
 */
export function renderLongitudeMarginChart(canvas, { diagnostics = [], config = null }) {
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = "#080e1b";
  ctx.fillRect(0, 0, w, h);
  if (!diagnostics.length) {
    drawEmptyMessage(ctx, w, h, "执行 HPOP 验算或精修后展示经度窗口安全裕度");
    return;
  }

  const rawWin = config?.longitude?.raw_window_degE || [40, 180];
  const planWin = config?.longitude?.planning_window_degE || [45, 175];
  const minLon = Math.min(20, rawWin[0] - 15);
  const maxLon = Math.max(200, rawWin[1] + 15);

  const pad = { l: 54, r: 76, t: 30, b: 28 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xOf = (lon) => pad.l + ((lon - minLon) / (maxLon - minLon)) * pw;

  // Shaded windows
  ctx.fillStyle = "rgba(100, 116, 139, 0.14)";
  ctx.fillRect(xOf(rawWin[0]), pad.t, xOf(rawWin[1]) - xOf(rawWin[0]), ph);
  ctx.fillStyle = "rgba(16, 185, 129, 0.14)";
  ctx.fillRect(xOf(planWin[0]), pad.t, xOf(planWin[1]) - xOf(planWin[0]), ph);

  const rowH = Math.min(44, ph / diagnostics.length);
  diagnostics.forEach((d, idx) => {
    const cy = pad.t + rowH * (idx + 0.5);
    const lonIg = Number(d.ignition_longitude_deg_e ?? d.cutoff_longitude_deg_e ?? 0);
    const lonCut = Number(d.cutoff_longitude_deg_e ?? lonIg);
    const x1 = xOf(Math.min(lonIg, lonCut));
    const x2 = xOf(Math.max(lonIg, lonCut));

    ctx.fillStyle = "#f1f5f9";
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.textAlign = "right";
    ctx.fillText(`MV${d.maneuver_index}`, pad.l - 8, cy + 4);

    ctx.strokeStyle = d.within_planning_window === false ? "#f43f5e" : "#38bdf8";
    ctx.lineWidth = 6;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x1, cy);
    ctx.lineTo(Math.max(x1 + 6, x2), cy);
    ctx.stroke();

    const margin = d.min_margin_deg !== undefined ? Number(d.min_margin_deg) : null;
    ctx.textAlign = "left";
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.fillStyle = margin !== null && margin < 5 ? "#fbbf24" : "#34d399";
    ctx.fillText(margin !== null ? `裕度 ${margin >= 0 ? "+" : ""}${margin.toFixed(1)}°` : `${lonCut.toFixed(1)}°E`, w - pad.r + 6, cy + 4);
  });

  // Longitude axis ticks
  ctx.fillStyle = "#94a3b8";
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.textAlign = "center";
  for (let deg = Math.ceil(minLon / 30) * 30; deg <= maxLon; deg += 30) {
    ctx.fillText(`${deg}°E`, xOf(deg), h - 8);
  }
}

/**
 * 7. Contingency Replan Nominal vs Recovery Dual Trajectory Chart
 */
export function renderReplanCompareChart(canvas, { nominalPoints = [], replanPoints = [], faultMin = null, targetA = 42164.2 }) {
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = "#080e1b";
  ctx.fillRect(0, 0, w, h);
  if (!nominalPoints.length && !replanPoints.length) {
    drawEmptyMessage(ctx, w, h, "运行在轨应急重规划后展示标称与恢复轨道对比演化");
    return;
  }

  const pad = { l: 58, r: 24, t: 28, b: 30 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const faultOffsetH = faultMin ? faultMin / 60 : 0;
  const nomT = nominalPoints.map((p) => (p.t_s || 0) / 3600);
  const repT = replanPoints.map((p) => faultOffsetH + (p.t_s || 0) / 3600);
  const allA = [...nominalPoints.map((p) => p.a_km), ...replanPoints.map((p) => p.a_km), targetA];
  const maxT = Math.max(1, ...(nomT.length ? [nomT[nomT.length - 1]] : [0]), ...(repT.length ? [repT[repT.length - 1]] : [0]));
  const minA = Math.min(...allA) - 800;
  const maxA = Math.max(...allA) + 1200;

  const xOf = (t) => pad.l + (t / maxT) * pw;
  const yOf = (a) => pad.t + ph - ((a - minA) / Math.max(1, maxA - minA)) * ph;

  // Grid
  ctx.strokeStyle = "rgba(35, 48, 74, 0.65)";
  ctx.setLineDash([3, 3]);
  ctx.font = '500 10px "JetBrains Mono", monospace';
  for (let i = 0; i <= 4; i++) {
    const gy = pad.t + (ph * i) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(w - pad.r, gy); ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "right";
    const av = maxA - ((maxA - minA) * i) / 4;
    ctx.fillText(Math.round(av).toLocaleString(), pad.l - 6, gy + 3);
  }
  ctx.setLineDash([]);

  // Target GEO line
  const yT = yOf(targetA);
  ctx.strokeStyle = "rgba(16, 185, 129, 0.7)";
  ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(pad.l, yT); ctx.lineTo(w - pad.r, yT); ctx.stroke();
  ctx.setLineDash([]);

  // Nominal dashed curve
  if (nominalPoints.length) {
    ctx.beginPath();
    nominalPoints.forEach((p, i) => {
      const px = xOf(nomT[i]), py = yOf(p.a_km);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Replan solid cyan curve
  if (replanPoints.length) {
    ctx.beginPath();
    replanPoints.forEach((p, i) => {
      const px = xOf(repT[i]), py = yOf(p.a_km);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.4;
    ctx.stroke();
  }

  // Fault vertical marker
  if (faultMin !== null && faultMin > 0) {
    const xf = xOf(faultOffsetH);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(xf, pad.t); ctx.lineTo(xf, pad.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#fbbf24";
    ctx.textAlign = "left";
    ctx.fillText(`故障点 t=${faultOffsetH.toFixed(1)}h`, xf + 5, pad.t + 14);
  }

  ctx.textAlign = "left";
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("--- 标称基准轨迹", pad.l, 15);
  ctx.fillStyle = "#38bdf8";
  ctx.fillText("━━ 应急恢复轨迹 (半长轴 a km)", pad.l + 120, 15);
}

/**
 * 8. Monte Carlo 2D Dispersion Scatter Plot with Real 1σ & 3σ Covariance Ellipses
 */
export function renderMonteCarloScatter(canvas, tooltipEl, { samples = [], axisMode = "a_lon", config = null }) {
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = "#080e1b";
  ctx.fillRect(0, 0, w, h);
  if (!samples.length) {
    drawEmptyMessage(ctx, w, h, "启动蒙特卡洛打靶后展示终端误差散点与 1σ / 3σ 置信椭圆");
    return;
  }

  let xKey, yKey, xLabel, yLabel, xTol, yTol;
  const tol = config?.terminal_tolerance || { a_km: 1.0, e: 1e-3, i_deg: 0.01, lon_deg: 0.02 };
  if (axisMode === "a_e") {
    xKey = "a_err_km"; yKey = "e";
    xLabel = "半长轴误差 Δa (km)"; yLabel = "终端偏心率 e";
    xTol = Number(tol.a_km) || 1.0; yTol = Number(tol.e) || 1e-3;
  } else if (axisMode === "i_raan") {
    xKey = "i_err_deg"; yKey = "raan_deg";
    xLabel = "倾角误差 Δi (°)"; yLabel = "终端 RAAN (°)";
    xTol = Number(tol.i_deg) || 0.01; yTol = null;
  } else {
    xKey = "a_err_km"; yKey = "lon_err_deg";
    xLabel = "半长轴误差 Δa (km)"; yLabel = "定点经度误差 Δλ (°)";
    xTol = Number(tol.a_km) || 1.0; yTol = Number(tol.lon_deg) || 0.02;
  }

  const xs = samples.map((s) => Number(s[xKey]) || 0);
  const ys = samples.map((s) => Number(s[yKey]) || 0);
  const n = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;

  // Covariance matrix for real confidence ellipses
  let cxx = 0, cyy = 0, cxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx, dy = ys[i] - my;
    cxx += dx * dx; cyy += dy * dy; cxy += dx * dy;
  }
  const denom = Math.max(1, n - 1);
  cxx /= denom; cyy /= denom; cxy /= denom;

  const pad = { l: 58, r: 22, t: 26, b: 36 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const xSpan = Math.max(1e-6, ...xs.map((v) => Math.abs(v - mx)), xTol || 0) * 1.35;
  const ySpan = Math.max(1e-6, ...ys.map((v) => Math.abs(v - my)), yTol || 0) * 1.35;
  const xMin = mx - xSpan, xMax = mx + xSpan;
  const yMin = axisMode === "a_e" ? 0 : my - ySpan;
  const yMax = my + ySpan;

  const xOf = (v) => pad.l + ((v - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
  const yOf = (v) => pad.t + ph - ((v - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

  // Grid & Axes
  ctx.strokeStyle = "rgba(35, 48, 74, 0.6)";
  ctx.setLineDash([3, 3]);
  ctx.font = '500 10px "JetBrains Mono", monospace';
  for (let i = 0; i <= 4; i++) {
    const gx = pad.l + (pw * i) / 4;
    const gy = pad.t + (ph * i) / 4;
    ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(w - pad.r, gy); ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    const xv = xMin + ((xMax - xMin) * i) / 4;
    ctx.fillText(xv.toFixed(2), gx, h - 14);
    ctx.textAlign = "right";
    const yv = yMax - ((yMax - yMin) * i) / 4;
    ctx.fillText(axisMode === "a_e" ? yv.toFixed(4) : yv.toFixed(3), pad.l - 6, gy + 3);
  }
  ctx.setLineDash([]);

  // Tolerance boundary box (if both xTol & yTol exist)
  if (xTol && yTol && axisMode === "a_lon") {
    const bx1 = xOf(-xTol), bx2 = xOf(xTol);
    const by1 = yOf(yTol), by2 = yOf(-yTol);
    ctx.strokeStyle = "rgba(16, 185, 129, 0.65)";
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);
    ctx.setLineDash([]);
  }

  // Real 2D Covariance Ellipses (1σ & 3σ)
  const tr = cxx + cyy;
  const detTerm = Math.sqrt(Math.max(0, (cxx - cyy) * (cxx - cyy) + 4 * cxy * cxy));
  const lam1 = Math.max(1e-12, 0.5 * (tr + detTerm));
  const lam2 = Math.max(1e-12, 0.5 * (tr - detTerm));
  const angle = 0.5 * Math.atan2(2 * cxy, cxx - cyy);

  const drawEllipse = (scaleSig, strokeStyle, dashed) => {
    ctx.save();
    ctx.beginPath();
    for (let k = 0; k <= 80; k++) {
      const th = (k / 80) * Math.PI * 2;
      const ex = scaleSig * Math.sqrt(lam1) * Math.cos(th);
      const ey = scaleSig * Math.sqrt(lam2) * Math.sin(th);
      const rx = mx + ex * Math.cos(angle) - ey * Math.sin(angle);
      const ry = my + ex * Math.sin(angle) + ey * Math.cos(angle);
      const px = xOf(rx), py = yOf(ry);
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = scaleSig > 2 ? 1.5 : 1.1;
    if (dashed) ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.restore();
  };
  drawEllipse(1.0, "rgba(56, 189, 248, 0.7)", true);
  drawEllipse(3.0, "rgba(245, 158, 11, 0.85)", false);

  // Sample dots
  for (let i = 0; i < n; i++) {
    const px = xOf(xs[i]), py = yOf(ys[i]);
    const passed = samples[i].hard_constraint_passed !== false;
    ctx.beginPath();
    ctx.arc(px, py, passed ? 3.2 : 4.4, 0, Math.PI * 2);
    ctx.fillStyle = passed ? "rgba(56, 189, 248, 0.85)" : "#f43f5e";
    ctx.fill();
  }

  // Labels
  ctx.fillStyle = "#94a3b8";
  ctx.font = '500 10px "Inter", "Microsoft YaHei UI", sans-serif';
  ctx.textAlign = "center";
  ctx.fillText(xLabel, pad.l + pw / 2, h - 2);
  ctx.textAlign = "left";
  ctx.fillText(`${yLabel}  (蓝虚线 1σ · 琥珀实线 3σ)`, pad.l, 14);

  // Hover tooltip for nearest sample
  if (tooltipEl) {
    canvas.onmousemove = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const ux = ev.clientX - rect.left, uy = ev.clientY - rect.top;
      let best = -1, bestDist = 144;
      for (let i = 0; i < n; i++) {
        const d2 = (xOf(xs[i]) - ux) ** 2 + (yOf(ys[i]) - uy) ** 2;
        if (d2 < bestDist) { bestDist = d2; best = i; }
      }
      if (best < 0) { tooltipEl.style.display = "none"; return; }
      const s = samples[best];
      tooltipEl.style.display = "block";
      tooltipEl.style.left = `${Math.min(w - 220, Math.max(10, ux + 12))}px`;
      tooltipEl.style.top = `${Math.max(8, uy - 54)}px`;
      tooltipEl.innerHTML = `
        <div style="color:${s.hard_constraint_passed ? "#34d399" : "#fb7185"}; font-weight:600;">样本 #${s.sample_index} · ${s.hard_constraint_passed ? "PASS" : "FAIL"}</div>
        <div>Δa=${fmtNum(s.a_err_km, 3)} km | e=${fmtNum(s.e, 5)}</div>
        <div>Δλ=${fmtNum(s.lon_err_deg, 4)}° | 燃耗=${fmtNum(s.total_propellant_kg, 2)} kg</div>
      `;
    };
    canvas.onmouseleave = () => { tooltipEl.style.display = "none"; };
  }
}

/**
 * 9. Monte Carlo Propellant Distribution Histogram + Gaussian PDF & Envelope Markers
 */
export function renderMonteCarloHistogram(canvas, { samples = [], marginRec = null }) {
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = "#080e1b";
  ctx.fillRect(0, 0, w, h);
  if (!samples.length) {
    drawEmptyMessage(ctx, w, h, "启动蒙特卡洛打靶后展示推进剂分布直方图与余量包络");
    return;
  }

  const vals = samples.map((s) => Number(s.total_propellant_kg) || 0);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = Math.max(1.0, maxV - minV);
  const lo = minV - span * 0.08;
  const hi = Math.max(maxV + span * 0.14, (marginRec?.sigma3_propellant_kg || maxV) + span * 0.08);

  const bins = Math.min(24, Math.max(8, Math.round(Math.sqrt(vals.length) * 1.4)));
  const counts = new Array(bins).fill(0);
  const bwVal = (hi - lo) / bins;
  for (const v of vals) {
    const bi = Math.min(bins - 1, Math.max(0, Math.floor((v - lo) / bwVal)));
    counts[bi]++;
  }
  const maxC = Math.max(1, ...counts);

  const pad = { l: 42, r: 22, t: 32, b: 34 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xOf = (v) => pad.l + ((v - lo) / (hi - lo)) * pw;
  const yOf = (c) => pad.t + ph - (c / (maxC * 1.15)) * ph;

  // Histogram bars
  const barPx = pw / bins;
  counts.forEach((c, idx) => {
    const bx = pad.l + idx * barPx + 1;
    const by = yOf(c);
    ctx.fillStyle = "rgba(37, 99, 235, 0.55)";
    ctx.fillRect(bx, by, Math.max(2, barPx - 2), pad.t + ph - by);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.6)";
    ctx.lineWidth = 0.8;
    ctx.strokeRect(bx, by, Math.max(2, barPx - 2), pad.t + ph - by);
  });

  // Gaussian PDF overlay
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const std = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, vals.length - 1)) || 0.01;
  ctx.beginPath();
  for (let i = 0; i <= 100; i++) {
    const v = lo + ((hi - lo) * i) / 100;
    const pdf = (1 / (std * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * ((v - mean) / std) ** 2);
    const scaled = pdf * vals.length * bwVal;
    const px = xOf(v), py = yOf(scaled);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Reference vertical lines: Nominal, P99, Mean+3σ
  const markers = [];
  if (marginRec) {
    markers.push({ v: marginRec.nominal_propellant_kg, label: `标称 ${marginRec.nominal_propellant_kg.toFixed(1)}`, color: "#38bdf8", yOff: 12 });
    markers.push({ v: marginRec.p99_propellant_kg, label: `P99 ${marginRec.p99_propellant_kg.toFixed(1)}`, color: "#10b981", yOff: 24 });
    markers.push({ v: marginRec.sigma3_propellant_kg, label: `3σ ${marginRec.sigma3_propellant_kg.toFixed(1)}`, color: "#f43f5e", yOff: 36 });
  }
  ctx.font = '600 9.5px "JetBrains Mono", monospace';
  for (const m of markers) {
    const xm = xOf(m.v);
    ctx.strokeStyle = m.color;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(xm, pad.t); ctx.lineTo(xm, pad.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = m.color;
    ctx.textAlign = xm > w - 110 ? "right" : "left";
    ctx.fillText(m.label, xm + (xm > w - 110 ? -4 : 4), pad.t + m.yOff);
  }

  // X ticks
  ctx.fillStyle = "#94a3b8";
  ctx.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const xv = lo + ((hi - lo) * i) / 4;
    ctx.fillText(`${xv.toFixed(1)} kg`, xOf(xv), h - 10);
  }
}
