/**
 * High-DPI Interactive 3D Orbit Mechanics Renderer with STK Earth Texture.
 *
 * Features:
 * - Real STK Basic.bmp (equirectangular -180..+180 lon, +90..-90 lat) per-pixel 3D sphere mapping
 * - Real IAU-82 GMST rotation & solar day/night terminator with STK night lights
 * - Exact geographic longitude/latitude alignment in both J2000 Inertial and Fixed (ECEF) frames
 * - True 3D depth-split occlusion (far arcs behind Earth, near arcs in front of Earth)
 * - Smooth mouse-drag rotation, wheel zoom, camera presets, layer toggles, and timeline playback
 */

import {
  DEG2RAD,
  RAD2DEG,
  getStkEarthTextures,
  gmstRadAtUtc,
  sunPositionAtUtc,
} from "/earth_astro.js";

const RE_KM = 6378.137;

// Deterministic deep-space starfield (azimuth/elevation normalized to screen)
const STARS = (() => {
  const arr = [];
  let s = 20260514;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  for (let i = 0; i < 190; i++) {
    arr.push({
      x: rand(),
      y: rand(),
      r: rand() < 0.16 ? 1.45 : (rand() < 0.5 ? 1.0 : 0.65),
      a: 0.25 + rand() * 0.65,
    });
  }
  return arr;
})();

/** Generate 3D points for a Keplerian ellipse in km (J2000 ECI frame) */
export function sampleKeplerianOrbit3D(aKm, e, iDeg, raanDeg, argpDeg, steps = 160) {
  const a = Math.max(RE_KM + 200, Number(aKm) || 29478);
  const ecc = Math.max(0, Math.min(0.95, Number(e) || 0));
  const inc = (Number(iDeg) || 0) * DEG2RAD;
  const om = (Number(raanDeg) || 0) * DEG2RAD;
  const w = (Number(argpDeg) || 0) * DEG2RAD;

  const cO = Math.cos(om), sO = Math.sin(om);
  const cI = Math.cos(inc), sI = Math.sin(inc);
  const cW = Math.cos(w), sW = Math.sin(w);

  const Px = cO * cW - sO * sW * cI;
  const Py = sO * cW + cO * sW * cI;
  const Pz = sW * sI;
  const Qx = -cO * sW - sO * cW * cI;
  const Qy = -sO * sW + cO * cW * cI;
  const Qz = cW * sI;

  const p = a * (1 - ecc * ecc);
  const pts = [];
  for (let k = 0; k <= steps; k++) {
    const nu = (k / steps) * Math.PI * 2;
    const r = p / (1 + ecc * Math.cos(nu));
    const xp = r * Math.cos(nu);
    const yp = r * Math.sin(nu);
    pts.push({
      x: xp * Px + yp * Qx,
      y: xp * Py + yp * Qy,
      z: xp * Pz + yp * Qz,
    });
  }
  return pts;
}

export class Orbit3DViewer {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onTimeChange = opts.onTimeChange || null;

    // Camera spherical angles (yaw, pitch) & zoom distance (km)
    this.w = 600;
    this.h = 360;
    this.yaw = 2.65;
    this.pitch = 0.42;
    this.camDist = 148000;
    this.fov = 900;

    // Reference Frame & Layers
    this.frame = "J2000"; // "J2000" | "Fixed"
    this.layers = {
      equator: true,
      sector: true,
      thrust: true,
      shadow: false,
    };

    // Scene Data
    this.config = null;
    this.points = [];
    this.burns = [];
    this.comparePoints = [];
    this.previewOrbits = [];
    this._initialOriented = false;

    // Playback State
    this.currentIdx = 0;
    this.playing = false;
    this.speed = 1000;
    this._rafId = null;
    this._lastFrameMs = 0;

    // Reusable offscreen buffer for fast textured Earth globe rendering
    this._globeCanvas = document.createElement("canvas");
    this._globeCtx = this._globeCanvas.getContext("2d");
    this._textures = getStkEarthTextures(() => this.render());

    // Drag interaction
    this._dragging = false;
    this._lastX = 0;
    this._lastY = 0;

    this._bindEvents();
    this.resize();
  }

  _bindEvents() {
    const c = this.canvas;
    c.style.cursor = "grab";

    this._onDown = (e) => {
      this._dragging = true;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      c.style.cursor = "grabbing";
    };
    this._onMove = (e) => {
      if (!this._dragging) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this.yaw += dx * 0.008;
      this.pitch = Math.max(-Math.PI / 2 + 0.05, Math.min(Math.PI / 2 - 0.05, this.pitch + dy * 0.008));
      this.render();
    };
    this._onUp = () => {
      this._dragging = false;
      c.style.cursor = "grab";
    };
    this._onWheel = (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.12 : 0.89;
      this.camDist = Math.max(13500, Math.min(360000, this.camDist * factor));
      this.render();
    };
    this._onDblClick = () => this.setPreset("reset");

    c.addEventListener("mousedown", this._onDown);
    window.addEventListener("mousemove", this._onMove);
    window.addEventListener("mouseup", this._onUp);
    c.addEventListener("wheel", this._onWheel, { passive: false });
    c.addEventListener("dblclick", this._onDblClick);

    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(c.parentElement || c);
  }

  destroy() {
    this.stop();
    const c = this.canvas;
    c.removeEventListener("mousedown", this._onDown);
    window.removeEventListener("mousemove", this._onMove);
    window.removeEventListener("mouseup", this._onUp);
    c.removeEventListener("wheel", this._onWheel);
    c.removeEventListener("dblclick", this._onDblClick);
    if (this._ro) this._ro.disconnect();
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(220, Math.floor(rect.height));
    if (this.canvas.width !== Math.floor(w * dpr) || this.canvas.height !== Math.floor(h * dpr)) {
      this.canvas.width = Math.floor(w * dpr);
      this.canvas.height = Math.floor(h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    this.w = w;
    this.h = h;
    this.fov = Math.min(w, h) * 1.42;
    this.render();
  }

  _t0Epoch() {
    return this.config?.initial?.t0_epoch || "2026-05-14T13:09:19Z";
  }

  _currentElapsedS() {
    return this.points[this.currentIdx]?.t_s || 0;
  }

  /** Angle (rad) from +X_world to Greenwich Prime Meridian (0 degE) */
  _earthRotRad() {
    if (this.frame === "Fixed") return 0;
    return gmstRadAtUtc(this._t0Epoch(), this._currentElapsedS());
  }

  /** Compute yaw so target longitude (default 105 degE Asia/China) faces camera */
  _yawFacingLon(lonDeg = 105) {
    const worldLonRad = lonDeg * DEG2RAD + this._earthRotRad();
    return -Math.PI / 2 - worldLonRad;
  }

  setFrame(frame) {
    this.frame = frame === "Fixed" ? "Fixed" : "J2000";
    this.yaw = this._yawFacingLon(Number(this.config?.target?.lon_degE) || 105);
    this.render();
  }

  setLayer(name, enabled) {
    this.layers[name] = !!enabled;
    this.render();
  }

  setPreset(preset) {
    const tgtLon = Number(this.config?.target?.lon_degE) || 105;
    if (preset === "north") {
      this.yaw = this._yawFacingLon(tgtLon);
      this.pitch = Math.PI / 2 - 0.06;
      this.camDist = 152000;
    } else if (preset === "equator") {
      this.yaw = this._yawFacingLon(tgtLon);
      this.pitch = 0.04;
      this.camDist = 148000;
    } else {
      this.yaw = this._yawFacingLon(tgtLon);
      this.pitch = 0.42;
      this.camDist = 148000;
    }
    this.render();
  }

  setData({ config, points, burns, comparePoints }) {
    if (config !== undefined) this.config = config;
    if (points !== undefined) {
      this.points = Array.isArray(points) ? points : [];
      this.currentIdx = this.points.length > 0 ? Math.min(this.currentIdx, this.points.length - 1) : 0;
    }
    if (burns !== undefined) this.burns = Array.isArray(burns) ? burns : [];
    if (comparePoints !== undefined) this.comparePoints = Array.isArray(comparePoints) ? comparePoints : [];
    this._rebuildPreview();

    if (!this._initialOriented) {
      this._initialOriented = true;
      this.yaw = this._yawFacingLon(Number(this.config?.target?.lon_degE) || 105);
    }

    let maxR = 44000;
    for (const p of this.points) {
      const r = Math.hypot(p.x_km, p.y_km, p.z_km);
      if (r > maxR) maxR = r;
    }
    if (this.config?.initial) {
      const a0 = Number(this.config.initial.a_km) || 29478;
      const e0 = Number(this.config.initial.e) || 0.77;
      maxR = Math.max(maxR, a0 * (1 + e0));
    }
    this.camDist = Math.max(115000, Math.min(240000, maxR * 2.75));
    this.render();
  }

  _rebuildPreview() {
    this.previewOrbits = [];
    if (!this.config) return;
    const init = this.config.initial || {};
    const a0 = Number(init.a_km) || 29478.137;
    const e0 = Number(init.e) || 0.7768;
    const i0 = Number(init.i_deg) || 16.5;
    const gmst0Deg = gmstRadAtUtc(this._t0Epoch(), 0) * RAD2DEG;
    const raanDeg = init.raan_deg !== undefined
      ? Number(init.raan_deg)
      : ((Number(init.lon_node_deg) || 0) + gmst0Deg) % 360;
    const w0 = Number(init.argp_deg) || 200.0;

    // Initial orbit in J2000 (rotate by -gmst0 if viewing Fixed)
    const omDisplay = this.frame === "Fixed" ? (raanDeg - gmst0Deg) : raanDeg;
    this.previewOrbits.push({
      label: "初始转移轨",
      pts: sampleKeplerianOrbit3D(a0, e0, i0, omDisplay, w0, 160),
      color: "rgba(148, 163, 184, 0.58)",
      dashed: true,
    });
  }

  setProgressFraction(frac) {
    if (!this.points.length) return;
    const clamped = Math.max(0, Math.min(1, frac));
    this.currentIdx = Math.round(clamped * (this.points.length - 1));
    this.render();
    if (this.onTimeChange) this.onTimeChange(this.points[this.currentIdx], clamped);
  }

  togglePlay() {
    if (this.playing) this.stop();
    else this.play();
    return this.playing;
  }

  play() {
    if (!this.points.length) return;
    this.playing = true;
    this._lastFrameMs = performance.now();
    const tick = (now) => {
      if (!this.playing) return;
      const dtReal = Math.min(0.1, (now - this._lastFrameMs) / 1000);
      this._lastFrameMs = now;
      const totalT = Math.max(1, this.points[this.points.length - 1].t_s || 1);
      const curT = (this.points[this.currentIdx]?.t_s || 0) + dtReal * this.speed * 15;
      const nextT = curT > totalT ? 0 : curT;
      let idx = nextT === 0 ? 0 : this.currentIdx;
      while (idx < this.points.length - 1 && (this.points[idx].t_s || 0) < nextT) idx++;
      this.currentIdx = idx;
      this.render();
      if (this.onTimeChange) {
        this.onTimeChange(this.points[this.currentIdx], idx / Math.max(1, this.points.length - 1));
      }
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  stop() {
    this.playing = false;
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  /** Transform world (x, y, z) km -> screen (sx, sy, depth, scale) */
  _project(x, y, z) {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);

    const x1 = x * cy - y * sy;
    const y1 = x * sy + y * cy;
    const z1 = z;

    // Camera elevated by +pitch above equatorial plane looking down at origin
    const xCam = x1;
    const yCam = z1 * cp + y1 * sp;
    const zCam = y1 * cp - z1 * sp + this.camDist;

    if (zCam < 1000) return null;
    const scale = this.fov / zCam;
    return {
      sx: this.w * 0.5 + xCam * scale,
      sy: this.h * 0.52 - yCam * scale,
      depth: zCam,
      scale,
    };
  }

  /** Convert a J2000 ephemeris point to active display frame (exact GMST for Fixed ECEF) */
  _toActiveFrame(pt) {
    if (this.frame !== "Fixed") {
      return { x: pt.x_km, y: pt.y_km, z: pt.z_km };
    }
    const theta = gmstRadAtUtc(this._t0Epoch(), pt.t_s || 0);
    const c = Math.cos(theta), s = Math.sin(theta);
    return {
      x: pt.x_km * c + pt.y_km * s,
      y: -pt.x_km * s + pt.y_km * c,
      z: pt.z_km,
    };
  }

  render() {
    const ctx = this.ctx;
    const w = this.w || 600;
    const h = this.h || 340;
    ctx.clearRect(0, 0, w, h);

    // Deep space black-navy backdrop + STK starfield
    const bgGrad = ctx.createRadialGradient(w * 0.5, h * 0.52, 20, w * 0.5, h * 0.52, Math.max(w, h) * 0.78);
    bgGrad.addColorStop(0, "#091121");
    bgGrad.addColorStop(0.55, "#050912");
    bgGrad.addColorStop(1, "#020409");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    ctx.save();
    for (const st of STARS) {
      ctx.fillStyle = `rgba(226, 232, 240, ${st.a.toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(st.x * w, st.y * h, st.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    const earthProj = this._project(0, 0, 0);
    const earthDepth = earthProj ? earthProj.depth : this.camDist;
    const targetA = Number(this.config?.target?.a_km) || 42164.2;
    const earthRot = this._earthRotRad();

    // ========== PASS 1: Elements BEHIND Earth (depth > earthDepth) ==========
    if (this.layers.shadow) {
      this._drawShadowCone(earthRot);
    }
    if (this.layers.sector) {
      this._drawLongitudeSector(targetA, earthRot, earthDepth, true);
    }
    if (this.layers.equator) {
      this._drawEquatorialPlane(targetA, earthRot, earthDepth, true);
    }
    this._drawAxes(targetA * 0.55, earthDepth, true);
    this._drawTargetGeoRing(targetA, earthDepth, true);

    if (this.comparePoints.length > 1) {
      this._drawTrajectoryPolyline(this.comparePoints, {
        coastColor: "rgba(148, 163, 184, 0.48)",
        burnColor: "rgba(148, 163, 184, 0.65)",
        dashed: true,
        lineWidth: 1.3,
        earthDepth,
        drawBehind: true,
      });
    }

    if (this.points.length > 1) {
      this._drawTrajectoryDepthSplit(this.points, earthDepth, true);
    } else {
      this._rebuildPreview();
      this._drawPreviewOrbits(earthDepth, true);
    }

    // ========== PASS 2: Central STK Textured 3D Earth Globe ==========
    this._drawEarthGlobe(earthRot);

    // ========== PASS 3: Elements IN FRONT of Earth (depth <= earthDepth) ==========
    if (this.layers.equator) {
      this._drawEquatorialPlane(targetA, earthRot, earthDepth, false);
    }
    if (this.layers.sector) {
      this._drawLongitudeSector(targetA, earthRot, earthDepth, false);
    }
    this._drawAxes(targetA * 0.55, earthDepth, false);
    this._drawTargetGeoRing(targetA, earthDepth, false);

    if (this.comparePoints.length > 1) {
      this._drawTrajectoryPolyline(this.comparePoints, {
        coastColor: "rgba(148, 163, 184, 0.48)",
        burnColor: "rgba(148, 163, 184, 0.65)",
        dashed: true,
        lineWidth: 1.3,
        earthDepth,
        drawBehind: false,
      });
    }

    if (this.points.length > 1) {
      this._drawTrajectoryDepthSplit(this.points, earthDepth, false);
      this._drawBurnCallouts();
      this._drawSpacecraft();
    } else {
      this._drawPreviewOrbits(earthDepth, false);
    }
  }

  _drawDepthSplitCurve(worldPts, { strokeStyle, lineWidth, dashed = false, earthDepth, drawBehind }) {
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    if (dashed) ctx.setLineDash([4, 4]);
    let prevProj = null;
    for (let i = 0; i < worldPts.length; i++) {
      const pt = worldPts[i];
      const p = this._project(pt.x, pt.y, pt.z);
      if (p && prevProj) {
        const midDepth = 0.5 * (prevProj.depth + p.depth);
        if ((midDepth > earthDepth) === drawBehind) {
          ctx.beginPath();
          ctx.moveTo(prevProj.sx, prevProj.sy);
          ctx.lineTo(p.sx, p.sy);
          ctx.stroke();
        }
      }
      prevProj = p;
    }
    ctx.restore();
  }

  _drawEquatorialPlane(radiusKm, earthRot, earthDepth, drawBehind) {
    const ctx = this.ctx;
    for (const r of [20000, radiusKm]) {
      const ring = [];
      for (let k = 0; k <= 96; k++) {
        const ang = (k / 96) * Math.PI * 2;
        ring.push({ x: r * Math.cos(ang), y: r * Math.sin(ang), z: 0 });
      }
      this._drawDepthSplitCurve(ring, {
        strokeStyle: r === radiusKm ? "rgba(56, 189, 248, 0.16)" : "rgba(100, 116, 139, 0.14)",
        lineWidth: 0.8,
        dashed: true,
        earthDepth,
        drawBehind,
      });
    }
    // 12 geographic longitude spokes aligned with Greenwich Prime Meridian (+earthRot)
    ctx.save();
    ctx.setLineDash([2, 6]);
    ctx.strokeStyle = "rgba(51, 65, 85, 0.35)";
    ctx.lineWidth = 0.8;
    for (let deg = 0; deg < 360; deg += 30) {
      const rad = deg * DEG2RAD + earthRot;
      const p0 = this._project(RE_KM * 1.15 * Math.cos(rad), RE_KM * 1.15 * Math.sin(rad), 0);
      const p1 = this._project(radiusKm * Math.cos(rad), radiusKm * Math.sin(rad), 0);
      if (p0 && p1 && ((0.5 * (p0.depth + p1.depth) > earthDepth) === drawBehind)) {
        ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
      }
    }
    ctx.restore();
  }

  /** Geographic TT&C longitude sector aligned accurately with Greenwich (+earthRot) */
  _drawLongitudeSector(radiusKm, earthRot, earthDepth, drawBehind) {
    const ctx = this.ctx;
    const win = this.config?.longitude?.planning_window_degE || [45, 175];
    const startDeg = Number(win[0]) ?? 45;
    const endDeg = Number(win[1]) ?? 175;
    const targetLon = Number(this.config?.target?.lon_degE) ?? 120;

    ctx.save();
    const o = this._project(0, 0, 0);
    if (!o) { ctx.restore(); return; }

    if (drawBehind) {
      ctx.beginPath();
      ctx.moveTo(o.sx, o.sy);
      const steps = 40;
      for (let i = 0; i <= steps; i++) {
        const deg = startDeg + ((endDeg - startDeg) * i) / steps;
        const rad = deg * DEG2RAD + earthRot;
        const p = this._project(radiusKm * Math.cos(rad), radiusKm * Math.sin(rad), 0);
        if (p) ctx.lineTo(p.sx, p.sy);
      }
      ctx.closePath();
      ctx.fillStyle = "rgba(16, 185, 129, 0.08)";
      ctx.fill();
      ctx.strokeStyle = "rgba(16, 185, 129, 0.28)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // GEO target slot aligned directly above geographic targetLon on Earth
    const tRad = targetLon * DEG2RAD + earthRot;
    const pt = this._project(radiusKm * Math.cos(tRad), radiusKm * Math.sin(tRad), 0);
    if (pt && (pt.depth > earthDepth) === drawBehind) {
      ctx.beginPath();
      ctx.arc(pt.sx, pt.sy, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = "#10b981";
      ctx.fill();
      ctx.strokeStyle = "#d1fae5";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.fillStyle = "#34d399";
      ctx.fillText(`GEO ${targetLon.toFixed(1)}°E`, pt.sx + 7, pt.sy + 3);
    }
    ctx.restore();
  }

  _drawShadowCone(earthRot) {
    const ctx = this.ctx;
    const sun = sunPositionAtUtc(this._t0Epoch(), this._currentElapsedS());
    const sv = this.frame === "Fixed" ? sun.ecef : sun.eci;
    // Anti-solar unit vector
    const ax = -sv[0], ay = -sv[1], az = -sv[2];
    // Perpendicular vector in equatorial-ish plane
    let px = -ay, py = ax, pz = 0;
    const pn = Math.hypot(px, py, pz) || 1;
    px = (px / pn) * RE_KM;
    py = (py / pn) * RE_KM;

    const p1 = this._project(px, py, pz);
    const p2 = this._project(-px, -py, -pz);
    const p3 = this._project(ax * 55000 - px * 1.1, ay * 55000 - py * 1.1, az * 55000);
    const p4 = this._project(ax * 55000 + px * 1.1, ay * 55000 + py * 1.1, az * 55000);
    if (!p1 || !p2 || !p3 || !p4) return;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(p1.sx, p1.sy);
    ctx.lineTo(p4.sx, p4.sy);
    ctx.lineTo(p3.sx, p3.sy);
    ctx.lineTo(p2.sx, p2.sy);
    ctx.closePath();
    ctx.fillStyle = "rgba(2, 6, 23, 0.58)";
    ctx.fill();
    ctx.strokeStyle = "rgba(100, 116, 139, 0.35)";
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.restore();
  }

  _drawAxes(lenKm, earthDepth, drawBehind) {
    const ctx = this.ctx;
    const axes = [
      { v: [lenKm, 0, 0], dir: [1, 0, 0], label: this.frame === "Fixed" ? "X_ECEF (0°E)" : "X_J2000", color: "#64748b" },
      { v: [0, lenKm, 0], dir: [0, 1, 0], label: this.frame === "Fixed" ? "Y_ECEF (90°E)" : "Y_J2000", color: "#64748b" },
      { v: [0, 0, lenKm * 0.9], dir: [0, 0, 1], label: "Z_North", color: "#38bdf8" },
    ];
    ctx.save();
    ctx.font = '500 10px "JetBrains Mono", monospace';
    for (const ax of axes) {
      const p0 = this._project(ax.dir[0] * RE_KM, ax.dir[1] * RE_KM, ax.dir[2] * RE_KM);
      const p1 = this._project(ax.v[0], ax.v[1], ax.v[2]);
      if (!p0 || !p1) continue;
      if (((0.5 * (p0.depth + p1.depth) > earthDepth) !== drawBehind)) continue;
      ctx.beginPath();
      ctx.moveTo(p0.sx, p0.sy);
      ctx.lineTo(p1.sx, p1.sy);
      ctx.strokeStyle = ax.color;
      ctx.lineWidth = ax.label === "Z_North" ? 1.2 : 0.9;
      ctx.setLineDash(ax.label === "Z_North" ? [] : [3, 3]);
      ctx.stroke();
      ctx.fillStyle = ax.color;
      ctx.fillText(ax.label, p1.sx + 4, p1.sy - 2);
    }
    ctx.restore();
  }

  _drawTargetGeoRing(radiusKm, earthDepth, drawBehind) {
    const iTgt = (Number(this.config?.target?.i_deg) || 0) * DEG2RAD;
    const ring = [];
    for (let k = 0; k <= 140; k++) {
      const ang = (k / 140) * Math.PI * 2;
      ring.push({
        x: radiusKm * Math.cos(ang),
        y: radiusKm * Math.sin(ang) * Math.cos(iTgt),
        z: radiusKm * Math.sin(ang) * Math.sin(iTgt),
      });
    }
    this._drawDepthSplitCurve(ring, {
      strokeStyle: "rgba(16, 185, 129, 0.85)",
      lineWidth: 1.5,
      dashed: false,
      earthDepth,
      drawBehind,
    });
  }

  _drawPreviewOrbits(earthDepth, drawBehind) {
    for (const orb of this.previewOrbits) {
      this._drawDepthSplitCurve(orb.pts, {
        strokeStyle: orb.color,
        lineWidth: orb.dashed ? 1.4 : 1.6,
        dashed: orb.dashed,
        earthDepth,
        drawBehind,
      });
    }
  }

  /**
   * True STK Textured 3D Earth Globe via fast per-pixel ray-sphere sampling.
   * Exact geographic alignment:
   * - Equirectangular texture u = wrap(lonDeg + 180) / 360, v = (90 - latDeg) / 180
   * - Geographic longitude lon = atan2(wy, wx) - earthRot
   * - Realistic solar day/night terminator blending Basic.bmp + Earth_PE_Night.bmp
   */
  _drawEarthGlobe(earthRot) {
    const ctx = this.ctx;
    const o = this._project(0, 0, 0);
    if (!o || !Number.isFinite(o.sx) || !Number.isFinite(o.sy) || !Number.isFinite(o.scale)) return;
    const rPx = Math.max(12, RE_KM * o.scale);
    if (!Number.isFinite(rPx) || rPx <= 0) return;

    // STK crisp atmospheric limb halo
    const halo = ctx.createRadialGradient(o.sx, o.sy, rPx * 0.9, o.sx, o.sy, rPx * 1.28);
    halo.addColorStop(0, "rgba(96, 165, 250, 0.42)");
    halo.addColorStop(0.45, "rgba(56, 189, 248, 0.16)");
    halo.addColorStop(1, "rgba(5, 9, 18, 0)");
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(o.sx, o.sy, rPx * 1.28, 0, Math.PI * 2);
    ctx.fill();

    const dayPix = this._textures?.dayPixels;
    if (!dayPix) {
      // Lightweight fallback while JPEG decodes (< 20ms)
      const g = ctx.createRadialGradient(o.sx - rPx * 0.3, o.sy - rPx * 0.3, rPx * 0.1, o.sx, o.sy, rPx);
      g.addColorStop(0, "#3b82f6");
      g.addColorStop(0.7, "#0f2557");
      g.addColorStop(1, "#061024");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(o.sx, o.sy, rPx, 0, Math.PI * 2);
      ctx.fill();
      return;
    }

    const nightPix = this._textures?.nightPixels;
    const sun = sunPositionAtUtc(this._t0Epoch(), this._currentElapsedS());
    const sunVec = this.frame === "Fixed" ? sun.ecef : sun.eci;
    const sunX = sunVec[0], sunY = sunVec[1], sunZ = sunVec[2];

    // Cap offscreen sphere raster diameter at 260px for constant 60fps even when zoomed very close
    const diam = Math.min(260, Math.max(28, Math.ceil(rPx * 2)));
    const half = diam * 0.5;
    if (this._globeCanvas.width !== diam || this._globeCanvas.height !== diam) {
      this._globeCanvas.width = diam;
      this._globeCanvas.height = diam;
    }
    const imgData = this._globeCtx.createImageData(diam, diam);
    const out = imgData.data;

    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const texW = dayPix.w, texH = dayPix.h, dArr = dayPix.data;
    const nArr = nightPix ? nightPix.data : null;
    const nW = nightPix ? nightPix.w : 0;
    const nH = nightPix ? nightPix.h : 0;
    const invTwoPi = 1 / (Math.PI * 2);
    const invPi = 1 / Math.PI;

    for (let py = 0; py < diam; py++) {
      const ny = -(py + 0.5 - half) / half; // +1 top, -1 bottom
      const ny2 = ny * ny;
      for (let px = 0; px < diam; px++) {
        const nx = (px + 0.5 - half) / half; // -1 left, +1 right
        const r2 = nx * nx + ny2;
        if (r2 > 1.0) continue;

        const nz = -Math.sqrt(1.0 - r2); // Front hemisphere points toward camera (-zCam)
        // Exact inverse of _project() rotation:
        const x1 = nx;
        const y1 = ny * sp + nz * cp;
        const z1 = ny * cp - nz * sp;
        const wx = x1 * cy + y1 * sy;
        const wy = -x1 * sy + y1 * cy;
        const wz = z1;

        // Geographic (lon, lat) aligned to Greenwich Prime Meridian (+earthRot)
        let lon = Math.atan2(wy, wx) - earthRot;
        // Wrap lon into [-pi, pi]
        lon = ((lon + Math.PI) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2) - Math.PI;
        const lat = Math.asin(wz < -1 ? -1 : (wz > 1 ? 1 : wz));

        // Equirectangular UV: u=0 at -180deg, u=0.5 at 0deg, u=1 at +180deg; v=0 at +90N
        const u = (lon + Math.PI) * invTwoPi;
        const v = (Math.PI * 0.5 - lat) * invPi;
        const tx = Math.min(texW - 1, Math.max(0, (u * texW) | 0));
        const ty = Math.min(texH - 1, Math.max(0, (v * texH) | 0));
        const ti = (ty * texW + tx) << 2;

        // Realistic STK day/night solar terminator shading + subtle atmospheric limb tint
        const ndl = wx * sunX + wy * sunY + wz * sunZ;
        // Smooth twilight transition across terminator (-0.18 .. +0.22)
        const dayFactor = Math.max(0, Math.min(1, (ndl + 0.16) / 0.36));
        const diffuse = 0.24 + 0.86 * dayFactor * (0.45 + 0.55 * Math.max(0, ndl));
        const limb = Math.pow(1 - Math.abs(nz), 3.0) * 0.35;

        let rCol = dArr[ti] * diffuse;
        let gCol = dArr[ti + 1] * diffuse;
        let bCol = dArr[ti + 2] * diffuse;

        if (nArr && dayFactor < 0.75) {
          const ntx = Math.min(nW - 1, Math.max(0, (u * nW) | 0));
          const nty = Math.min(nH - 1, Math.max(0, (v * nH) | 0));
          const ni = (nty * nW + ntx) << 2;
          const nightW = (1 - dayFactor) * 0.55;
          rCol = rCol * (1 - nightW * 0.45) + nArr[ni] * nightW;
          gCol = gCol * (1 - nightW * 0.45) + nArr[ni + 1] * nightW;
          bCol = bCol * (1 - nightW * 0.45) + nArr[ni + 2] * nightW;
        }

        // Subtle atmospheric blue scatter along limb
        rCol += 70 * limb;
        gCol += 155 * limb;
        bCol += 245 * limb;

        // Soft anti-aliased edge
        const edgeAlpha = r2 > 0.94 ? Math.max(0, (1.0 - r2) / 0.06) : 1.0;
        const oi = (py * diam + px) << 2;
        out[oi] = rCol > 255 ? 255 : rCol;
        out[oi + 1] = gCol > 255 ? 255 : gCol;
        out[oi + 2] = bCol > 255 ? 255 : bCol;
        out[oi + 3] = (edgeAlpha * 255) | 0;
      }
    }

    this._globeCtx.putImageData(imgData, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this._globeCanvas, o.sx - rPx, o.sy - rPx, rPx * 2, rPx * 2);

    // Thin atmospheric limb stroke
    ctx.beginPath();
    ctx.arc(o.sx, o.sy, rPx, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(125, 211, 252, 0.55)";
    ctx.lineWidth = 1.0;
    ctx.stroke();
    ctx.restore();
  }

  _drawTrajectoryPolyline(pts, { coastColor, burnColor, dashed, lineWidth, earthDepth, drawBehind }) {
    const ctx = this.ctx;
    ctx.save();
    if (dashed) ctx.setLineDash([4, 4]);
    for (let i = 1; i < pts.length; i++) {
      const a = this._toActiveFrame(pts[i - 1]);
      const b = this._toActiveFrame(pts[i]);
      const p1 = this._project(a.x, a.y, a.z);
      const p2 = this._project(b.x, b.y, b.z);
      if (!p1 || !p2) continue;
      if (earthDepth !== undefined && ((0.5 * (p1.depth + p2.depth) > earthDepth) !== drawBehind)) continue;
      const isBurn = (pts[i].phase || "coast") !== "coast";
      ctx.beginPath();
      ctx.moveTo(p1.sx, p1.sy);
      ctx.lineTo(p2.sx, p2.sy);
      ctx.strokeStyle = isBurn ? burnColor : coastColor;
      ctx.lineWidth = isBurn ? lineWidth + 1.2 : lineWidth;
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawTrajectoryDepthSplit(pts, earthDepth, drawBehind) {
    const ctx = this.ctx;
    const total = pts.length;
    ctx.save();
    for (let i = 1; i < total; i++) {
      const a = this._toActiveFrame(pts[i - 1]);
      const b = this._toActiveFrame(pts[i]);
      const p1 = this._project(a.x, a.y, a.z);
      const p2 = this._project(b.x, b.y, b.z);
      if (!p1 || !p2) continue;
      const midDepth = 0.5 * (p1.depth + p2.depth);
      const isBehind = midDepth > earthDepth;
      if (drawBehind !== isBehind) continue;

      const phase = (pts[i].phase || "coast").toLowerCase();
      const isBurn = phase !== "coast";
      const progressAlpha = 0.35 + 0.62 * (i / total);

      ctx.beginPath();
      ctx.moveTo(p1.sx, p1.sy);
      ctx.lineTo(p2.sx, p2.sy);
      if (isBurn) {
        ctx.strokeStyle = phase === "settle" ? "#38bdf8" : "#f59e0b";
        ctx.lineWidth = phase === "settle" ? 2.4 : 3.4;
        ctx.shadowColor = phase === "settle" ? "#38bdf8" : "#f59e0b";
        ctx.shadowBlur = 7;
      } else {
        ctx.strokeStyle = `rgba(56, 189, 248, ${progressAlpha.toFixed(2)})`;
        ctx.lineWidth = 1.35;
        ctx.shadowBlur = 0;
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawBurnCallouts() {
    if (!this.burns.length || !this.points.length) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.font = '600 10px "JetBrains Mono", monospace';
    const placed = [];
    for (const b of this.burns) {
      const midMin = 0.5 * ((Number(b.burn_start_min) || 0) + (Number(b.cutoff_min) || 0));
      let nearest = this.points[0];
      let bestDiff = Infinity;
      for (const pt of this.points) {
        const diff = Math.abs((pt.t_min || 0) - midMin);
        if (diff < bestDiff) { bestDiff = diff; nearest = pt; }
      }
      const c = this._toActiveFrame(nearest);
      const p = this._project(c.x, c.y, c.z);
      if (!p) continue;
      const posShort = String(b.position_label || "A").includes("近") ? "P" : "A";
      const label = `MV${b.maneuver_index}(${posShort})`;
      const tw = ctx.measureText(label).width + 10;
      let bx = p.sx + 10;
      let by = p.sy - 16;
      for (let tries = 0; tries < 6; tries++) {
        const collides = placed.some((r) => Math.abs(r.x - bx) < (r.w + tw) * 0.55 && Math.abs(r.y - by) < 18);
        if (!collides) break;
        by += tries % 2 === 0 ? -19 : 19 * (Math.floor(tries / 2) + 1);
      }
      placed.push({ x: bx, y: by, w: tw });

      ctx.strokeStyle = "rgba(245, 158, 11, 0.55)";
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.moveTo(p.sx, p.sy);
      ctx.lineTo(bx, by + 8);
      ctx.stroke();

      ctx.fillStyle = "rgba(18, 26, 43, 0.92)";
      ctx.strokeStyle = "rgba(245, 158, 11, 0.85)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, 16, 3);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#fbbf24";
      ctx.fillText(label, bx + 5, by + 11.5);
    }
    ctx.restore();
  }

  _drawSpacecraft() {
    const pt = this.points[this.currentIdx];
    if (!pt) return;
    const c = this._toActiveFrame(pt);
    const p = this._project(c.x, c.y, c.z);
    if (!p) return;

    const ctx = this.ctx;
    ctx.save();

    if (this.layers.thrust) {
      const vNorm = Math.hypot(pt.vx || 0, pt.vy || 0, pt.vz || 0) || 1;
      const vLen = 7500;
      const endPt = this._toActiveFrame({
        t_s: pt.t_s,
        x_km: pt.x_km + ((pt.vx || 0) / vNorm) * vLen,
        y_km: pt.y_km + ((pt.vy || 0) / vNorm) * vLen,
        z_km: pt.z_km + ((pt.vz || 0) / vNorm) * vLen,
      });
      const pe = this._project(endPt.x, endPt.y, endPt.z);
      if (pe) {
        const isBurn = (pt.phase || "coast") !== "coast";
        ctx.beginPath();
        ctx.moveTo(p.sx, p.sy);
        ctx.lineTo(pe.sx, pe.sy);
        ctx.strokeStyle = isBurn ? "#f59e0b" : "#38bdf8";
        ctx.lineWidth = isBurn ? 2.4 : 1.5;
        ctx.stroke();

        const ang = Math.atan2(pe.sy - p.sy, pe.sx - p.sx);
        ctx.beginPath();
        ctx.moveTo(pe.sx, pe.sy);
        ctx.lineTo(pe.sx - 7 * Math.cos(ang - 0.4), pe.sy - 7 * Math.sin(ang - 0.4));
        ctx.lineTo(pe.sx - 7 * Math.cos(ang + 0.4), pe.sy - 7 * Math.sin(ang + 0.4));
        ctx.closePath();
        ctx.fillStyle = isBurn ? "#f59e0b" : "#38bdf8";
        ctx.fill();
      }
    }

    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(p.sx - 14, p.sy - 2, 10, 4);
    ctx.fillRect(p.sx + 4, p.sy - 2, 10, 4);

    ctx.beginPath();
    ctx.arc(p.sx, p.sy, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = (pt.phase || "coast") !== "coast" ? "#f59e0b" : "#38bdf8";
    ctx.shadowColor = "#38bdf8";
    ctx.shadowBlur = 10;
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.restore();
  }
}
