/**
 * Shared Earth Astronomy & STK Texture Loader.
 * Guarantees exact geographic longitude/latitude alignment across 2D and 3D views:
 * - Equirectangular STK Basic.bmp: u=0 -> -180 deg, u=0.5 -> 0 deg (Greenwich), u=1 -> +180 deg
 * - v=0 -> +90 deg N, v=0.5 -> 0 deg Equator, v=1 -> -90 deg S
 */

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;
export const OMEGA_E_RAD_S = 7.2921158553e-5;
export const BEIJING_OFFSET_MS = 8 * 3600 * 1000;

function pad2(n) {
  return String(n).padStart(2, "0");
}

function pad3(n) {
  return String(n).padStart(3, "0");
}

/**
 * Parse a user-entered timestamp into canonical UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SS(.sss)Z`).
 * - Strings without an explicit timezone suffix are interpreted as Beijing Time (UTC+8).
 * - Strings with an explicit timezone (`Z`, `+08:00`, `-05:00`, etc.) honor that timezone.
 * - Returns `""` for empty input, or `null` if invalid.
 */
export function beijingTextToUtcIso(rawStr) {
  if (rawStr === null || rawStr === undefined) return "";
  const text = String(rawStr).trim();
  if (!text) return "";

  const hasExplicitTz = /(?:[zZ]|[+-]\d{2}:?\d{2})$/.test(text);
  let utcMs = NaN;

  if (hasExplicitTz) {
    const normalized = text.replace(/\//g, "-").replace(" ", "T");
    utcMs = Date.parse(normalized);
  } else {
    const m = text.match(
      /^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s]+(\d{1,2}):(\d{1,2})(?::(\d{1,2})(?:\.(\d{1,6}))?)?)?$/
    );
    if (!m) return null;
    const year = Number(m[1]);
    const month = Number(m[2]);
    const day = Number(m[3]);
    const hour = m[4] !== undefined ? Number(m[4]) : 0;
    const minute = m[5] !== undefined ? Number(m[5]) : 0;
    const second = m[6] !== undefined ? Number(m[6]) : 0;
    const fracMs = m[7] ? Number(m[7].slice(0, 3).padEnd(3, "0")) : 0;

    if (
      month < 1 || month > 12 ||
      day < 1 || day > 31 ||
      hour < 0 || hour > 23 ||
      minute < 0 || minute > 59 ||
      second < 0 || second > 59
    ) {
      return null;
    }
    const check = new Date(Date.UTC(year, month - 1, day, hour, minute, second, fracMs));
    if (
      check.getUTCFullYear() !== year ||
      check.getUTCMonth() !== month - 1 ||
      check.getUTCDate() !== day
    ) {
      return null;
    }
    utcMs = check.getTime() - BEIJING_OFFSET_MS;
  }

  if (!Number.isFinite(utcMs)) return null;
  const d = new Date(utcMs);
  const ms = d.getUTCMilliseconds();
  const base = `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())}T${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}:${pad2(d.getUTCSeconds())}`;
  return ms ? `${base}.${pad3(ms)}Z` : `${base}Z`;
}

/**
 * Format a UTC ISO timestamp (or naive Beijing string) into Beijing Time (`YYYY-MM-DD HH:MM:SS`).
 */
export function utcIsoToBeijingText(isoStr) {
  if (isoStr === null || isoStr === undefined) return "";
  const text = String(isoStr).trim();
  if (!text) return "";
  const utcIso = beijingTextToUtcIso(text);
  if (!utcIso) return text;
  const utcMs = Date.parse(utcIso);
  if (!Number.isFinite(utcMs)) return text;
  const bj = new Date(utcMs + BEIJING_OFFSET_MS);
  const ms = bj.getUTCMilliseconds();
  const base = `${bj.getUTCFullYear()}-${pad2(bj.getUTCMonth() + 1)}-${pad2(bj.getUTCDate())} ${pad2(bj.getUTCHours())}:${pad2(bj.getUTCMinutes())}:${pad2(bj.getUTCSeconds())}`;
  return ms ? `${base}.${pad3(ms)}` : base;
}

/** Compute Julian Date from ISO UTC (or naive Beijing Time) string + elapsed seconds */
export function julianDateAt(isoUtc, elapsedSec = 0) {
  const normalizedUtc = beijingTextToUtcIso(isoUtc || "2026-05-14T13:09:19Z") || "2026-05-14T13:09:19Z";
  const ms = Date.parse(normalizedUtc);
  const baseMs = Number.isFinite(ms) ? ms : Date.UTC(2026, 4, 14, 13, 9, 19);
  return (baseMs + (Number(elapsedSec) || 0) * 1000) / 86400000 + 2440587.5;
}

/** IAU-82 Greenwich Mean Sidereal Time (radians in [0, 2*pi)) */
export function gmstRadAtUtc(isoUtc, elapsedSec = 0) {
  const jd = julianDateAt(isoUtc, elapsedSec);
  const d = jd - 2451545.0;
  const t = d / 36525.0;
  let gmstDeg = 280.46061837 + 360.98564736629 * d + 0.000387933 * t * t - (t * t * t) / 38710000.0;
  gmstDeg = ((gmstDeg % 360) + 360) % 360;
  return gmstDeg * DEG2RAD;
}

/** Approximate Sun unit vector in J2000 ECI & sub-solar geographic (lonDeg, latDeg) */
export function sunPositionAtUtc(isoUtc, elapsedSec = 0) {
  const jd = julianDateAt(isoUtc, elapsedSec);
  const n = jd - 2451545.0;
  const L = (((280.460 + 0.9856474 * n) % 360) + 360) % 360;
  const g = ((((357.528 + 0.9856003 * n) % 360) + 360) % 360) * DEG2RAD;
  const lambda = (L + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * DEG2RAD;
  const eps = (23.439 - 0.0000004 * n) * DEG2RAD;

  const sx = Math.cos(lambda);
  const sy = Math.cos(eps) * Math.sin(lambda);
  const sz = Math.sin(eps) * Math.sin(lambda);

  const gmst = gmstRadAtUtc(isoUtc, elapsedSec);
  const c = Math.cos(gmst), s = Math.sin(gmst);
  const ex = sx * c + sy * s;
  const ey = -sx * s + sy * c;
  const ez = sz;

  const subLonDeg = Math.atan2(ey, ex) * RAD2DEG; // [-180, 180]
  const subLatDeg = Math.asin(Math.max(-1, Math.min(1, ez))) * RAD2DEG;
  return {
    eci: [sx, sy, sz],
    ecef: [ex, ey, ez],
    subLonDeg,
    subLatDeg,
  };
}

/** Wrap longitude into [-180, 180] */
export function wrapLon180(lonDeg) {
  let x = ((Number(lonDeg) + 180) % 360 + 360) % 360 - 180;
  if (x === -180 && Number(lonDeg) > 0) x = 180;
  return x;
}

// Singleton STK texture cache (HTMLImageElement + downsampled RGBA pixel buffer for fast 3D sampling)
const _texCache = {
  loading: false,
  ready: false,
  dayImg: null,
  nightImg: null,
  dayPixels: null,   // { data: Uint8ClampedArray, w, h }
  nightPixels: null, // { data: Uint8ClampedArray, w, h }
  listeners: [],
};

function extractPixels(img, maxW = 1024, maxH = 512) {
  const c = document.createElement("canvas");
  c.width = maxW;
  c.height = maxH;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, maxW, maxH);
  const imgData = ctx.getImageData(0, 0, maxW, maxH);
  return { data: imgData.data, w: maxW, h: maxH };
}

export function getStkEarthTextures(onReady) {
  // Already loaded: return cached textures immediately without re-invoking async onReady callback
  if (_texCache.ready) {
    return _texCache;
  }
  if (onReady) _texCache.listeners.push(onReady);
  if (_texCache.loading) return _texCache;

  _texCache.loading = true;
  let remaining = 2;
  const finishOne = () => {
    remaining -= 1;
    if (remaining <= 0) {
      _texCache.ready = true;
      const cbs = _texCache.listeners.splice(0);
      for (const cb of cbs) cb(_texCache);
    }
  };

  const day = new Image();
  day.onload = () => {
    _texCache.dayImg = day;
    try { _texCache.dayPixels = extractPixels(day, 1024, 512); } catch {}
    finishOne();
  };
  day.onerror = finishOne;
  day.src = "/textures/earth_basic.jpg";

  const night = new Image();
  night.onload = () => {
    _texCache.nightImg = night;
    try { _texCache.nightPixels = extractPixels(night, 1024, 512); } catch {}
    finishOne();
  };
  night.onerror = finishOne;
  night.src = "/textures/earth_night.jpg";

  return _texCache;
}
