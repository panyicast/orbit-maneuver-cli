/**
 * Shared Earth Astronomy & STK Texture Loader.
 * Guarantees exact geographic longitude/latitude alignment across 2D and 3D views:
 * - Equirectangular STK Basic.bmp: u=0 -> -180 deg, u=0.5 -> 0 deg (Greenwich), u=1 -> +180 deg
 * - v=0 -> +90 deg N, v=0.5 -> 0 deg Equator, v=1 -> -90 deg S
 */

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;
export const OMEGA_E_RAD_S = 7.2921158553e-5;

/** Compute Julian Date from ISO UTC string + elapsed seconds */
export function julianDateAt(isoUtc, elapsedSec = 0) {
  const ms = Date.parse(isoUtc || "2026-05-14T13:09:19Z");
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
