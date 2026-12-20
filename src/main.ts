import { Map as MlMap, NavigationControl, ScaleControl, setWorkerUrl, type GeoJSONSource, type LngLat } from 'maplibre-gl';
// maplibre-gl resolves its worker relative to import.meta.url, which bundlers rewrite; ship it as an asset.
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';
import 'maplibre-gl/dist/maplibre-gl.css';
import './style.css';
import { WaterLayer, type SimParams, type SimStats } from './waterLayer';
import { type ObstacleSource, openFreeMapSource, pmtilesSource, sourceCovers } from './obstacles';
import type { Grid } from './grid';
import { MAPTERHORN_TILESIZE, MAPTERHORN_URL } from './elevation';

setWorkerUrl(workerUrl);

// Entry point: builds the map, adds the WaterLayer, binds the control panel to `params` and handles the
// pour / box interactions. `params` is shared by reference with the layer, which reads it every frame.
//const BASEMAP = 'style_aerial.json'
const BASEMAP = 'https://api.maptiler.com/maps/01a2290f-d3e2-7c77-8035-15079bb41b9e/style.json?key=83SLYWLkWWYLASofPDfW';

const params: SimParams = {
  mode: 'rain',
  rainMmPerHr: 400,
  pourMmPerS: 50,
  brushRadiusM: 25,
  simSpeed: 25,
  infilMmPerHr: 8,
  manningN: 0.035,
  minDepthM: 0.01,
  opacity: 0.85,
  look: 'simple',
  particles: true,
  showObstacles: false,
  seaSink: true,
  keepWater: true,
  openBridges: true,
  paused: false,
  cellPx: 1,
};

type ObstacleMode = 'auto' | 'local' | 'openfreemap' | 'off';
let obstacleMode: ObstacleMode = 'auto';

// ------------------------------------------------------------ obstacle sources
const localSources: Promise<ObstacleSource[]> = fetch(`${import.meta.env.BASE_URL}obstacles/index.json`)
  .then((r) => (r.ok ? r.json() : []))
  .then((urls: string[]) =>
    Promise.all(urls.map((u) => pmtilesSource(new URL(u, location.origin + import.meta.env.BASE_URL).href).catch(() => null))),
  )
  .then((s) => s.filter((x): x is ObstacleSource => !!x))
  .catch(() => []);
let ofm: Promise<ObstacleSource> | null = null;

async function resolveObstacleSource(g: Grid): Promise<ObstacleSource | null> {
  // Order: "off" -> none; "auto"/"local" -> the first local PMTiles archive (public/obstacles/index.json)
  // whose bounds cover the whole grid; "local" stops there (none if no archive covers); "auto" and
  // "openfreemap" fall through to the global OpenFreeMap tiles, whose TileJSON is fetched once and reused.
  if (obstacleMode === 'off') return null;
  if (obstacleMode !== 'openfreemap') {
    const local = (await localSources).find((s) => sourceCovers(s, g));
    if (local || obstacleMode === 'local') return local ?? null;
  }
  return (ofm ??= openFreeMapSource());
}

// ------------------------------------------------------------ map
const map = new MlMap({
  container: 'map',
  style: BASEMAP,
  center: [-4.285252,55.868927] as [number, number],
  zoom: 15.85,
  maxPitch: 80,
  pitch:54,
  bearing:-36,
  hash: true,
  attributionControl: { compact: true },
});
map.addControl(new NavigationControl({ visualizePitch: true }), 'top-right');
map.addControl(new ScaleControl({ unit: 'metric' }), 'bottom-right');

const layer = new WaterLayer(params, resolveObstacleSource);
layer.onError = (msg) => showError(msg);

map.on('load', () => {
  map.setProjection({ type: 'mercator' });
  if (!map.getSource('mapterhorn')) map.addSource('mapterhorn', {
    type: 'raster-dem',
    tiles: [MAPTERHORN_URL],
    encoding: 'terrarium',
    tileSize: MAPTERHORN_TILESIZE,
    maxzoom: 15,
    attribution: '<a href="https://mapterhorn.com/attribution">© Mapterhorn</a>',
  });
  // Insert before the first layer that is not draped onto 3D terrain (symbols, extrusions, ...), so that with terrain
  // on the water shares the basemap's terrain-tile texture and the realistic look can tint the ground beneath it.
  const DRAPED = ['background', 'fill', 'line', 'raster', 'hillshade', 'color-relief'];
  const beforeId = map.getStyle().layers.find((l) => !DRAPED.includes(l.type))?.id;
  const hasHillshade = map.getStyle().layers.some((l) => l.type === 'hillshade');
  if (!hasHillshade) map.addLayer(
    { id: 'hillshade', type: 'hillshade', source: 'mapterhorn', paint: { 'hillshade-exaggeration': 0.35, 'hillshade-shadow-color': '#5a5a6a' } },
    beforeId,
  );
  map.addLayer(layer, beforeId);
  init3dBuildings();
  map.addSource('pour-brush', { type: 'geojson', data: EMPTY });
  map.addLayer({ id: 'pour-brush-fill', type: 'fill', source: 'pour-brush', paint: { 'fill-color': '#1b6fd1', 'fill-opacity': 0.08 } });
  map.addLayer({ id: 'pour-brush-casing', type: 'line', source: 'pour-brush', paint: { 'line-color': '#fff', 'line-width': 3.5, 'line-opacity': 0.9 } });
  map.addLayer({ id: 'pour-brush-line', type: 'line', source: 'pour-brush', paint: { 'line-color': '#0b4fa3', 'line-width': 2, 'line-dasharray': [3, 2] } });
  map.addSource('drawings', { type: 'geojson', data: EMPTY });
  map.addLayer({
    id: 'drawings-drain-fill', type: 'fill', source: 'drawings',
    filter: ['in', ['get', 'kind'], ['literal', ['drain', 'drain-draft']]],
    paint: { 'fill-color': '#b83227', 'fill-opacity': 0.22 },
  });
  map.addLayer({
    id: 'drawings-drain-line', type: 'line', source: 'drawings',
    filter: ['==', ['get', 'kind'], 'drain'],
    paint: { 'line-color': '#7f1d1d', 'line-width': 2 },
  });
  map.addLayer({
    id: 'drawings-drain-draft-line', type: 'line', source: 'drawings',
    filter: ['==', ['get', 'kind'], 'drain-draft'],
    paint: { 'line-color': '#7f1d1d', 'line-width': 2, 'line-dasharray': [3, 2] },
  });
  map.addLayer({
    id: 'drawings-culvert-casing', type: 'line', source: 'drawings',
    filter: ['in', ['get', 'kind'], ['literal', ['culvert', 'culvert-draft']]],
    paint: { 'line-color': '#fff', 'line-width': 4.5, 'line-opacity': 0.7 },
  });
  map.addLayer({
    id: 'drawings-culvert-line', type: 'line', source: 'drawings',
    filter: ['in', ['get', 'kind'], ['literal', ['culvert', 'culvert-draft']]],
    paint: { 'line-color': '#2b2438', 'line-width': 2.5, 'line-dasharray': [3, 2] },
  });
  map.addLayer({
    id: 'drawings-vertices', type: 'circle', source: 'drawings',
    filter: ['==', ['get', 'kind'], 'vertex'],
    paint: { 'circle-radius': 3.5, 'circle-color': '#fff', 'circle-stroke-width': 1.5, 'circle-stroke-color': '#2b2438' },
  });
  updateBrush();
});

// ------------------------------------------------------------ pouring
// Pour mode: while the left button is held, layer.pourAt follows the pointer and DEPTH_FS adds water in a
// disc there. Box mode: drag a rectangle; on release it becomes layer.pourBox, which keeps pouring until
// cleared. Both disable map dragging so the drag paints instead of panning. The dashed outline is a
// GeoJSON overlay ('pour-brush') kept in sync by updateBrush().
const canvas = map.getCanvasContainer();
let pouring = false;
let hoverAt: LngLat | null = null;
let boxStart: LngLat | null = null;
let boxDraft: [LngLat, LngLat] | null = null;
let culvertStart: LngLat | null = null;
let drainDraft: LngLat[] = [];

const EMPTY: GeoJSON.FeatureCollection = { type: 'FeatureCollection', features: [] };
// approximate circle in lng/lat (111.32 km per degree of latitude; longitude shrinks by cos(lat))
function circlePolygon(c: LngLat, radiusM: number): GeoJSON.Feature {
  const dLat = radiusM / 111_320, dLng = dLat / Math.cos((c.lat * Math.PI) / 180);
  const ring = Array.from({ length: 65 }, (_, i) => {
    const a = (i / 64) * 2 * Math.PI;
    return [c.lng + dLng * Math.cos(a), c.lat + dLat * Math.sin(a)];
  });
  return { type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [ring] } };
}
function boxPolygon([a, b]: [LngLat, LngLat]): GeoJSON.Feature {
  const ring = [[a.lng, a.lat], [b.lng, a.lat], [b.lng, b.lat], [a.lng, b.lat], [a.lng, a.lat]];
  return { type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [ring] } };
}
function lineFeature([a, b]: [LngLat, LngLat], kind: string): GeoJSON.Feature {
  return { type: 'Feature', properties: { kind }, geometry: { type: 'LineString', coordinates: [[a.lng, a.lat], [b.lng, b.lat]] } };
}
function polyFeature(pts: LngLat[], kind: string): GeoJSON.Feature {
  const ring = pts.map((p) => [p.lng, p.lat]);
  ring.push(ring[0]);
  return { type: 'Feature', properties: { kind }, geometry: { type: 'Polygon', coordinates: [ring] } };
}
function updateBrush() {
  const src = map.getSource<GeoJSONSource>('pour-brush');
  if (src) {
    const f: GeoJSON.Feature[] = [];
    // matches WaterLayer's 1.5-cell minimum source radius
    const radiusM = Math.max(params.brushRadiusM, 1.5 * (layer.stats.grid?.dx ?? 0));
    if (params.mode === 'pour' && hoverAt) f.push(circlePolygon(hoverAt, radiusM));
    const box = params.mode === 'box' ? boxDraft ?? layer.pourBox : null;
    if (box) f.push(boxPolygon(box));
    src.setData(f.length ? { type: 'FeatureCollection', features: f } : EMPTY);
  }
  const drawSrc = map.getSource<GeoJSONSource>('drawings');
  if (drawSrc) {
    const d: GeoJSON.Feature[] = [];
    for (const seg of layer.culvertLines) d.push(lineFeature(seg, 'culvert'));
    if (params.mode === 'culvert' && culvertStart) {
      if (hoverAt) d.push(lineFeature([culvertStart, hoverAt], 'culvert-draft'));
      d.push({ type: 'Feature', properties: { kind: 'vertex' }, geometry: { type: 'Point', coordinates: [culvertStart.lng, culvertStart.lat] } });
    }
    for (const poly of layer.drainPolys) if (poly.length >= 3) d.push(polyFeature(poly, 'drain'));
    if (params.mode === 'drain' && drainDraft.length) {
      const pts = hoverAt ? [...drainDraft, hoverAt] : drainDraft;
      if (pts.length >= 3) d.push(polyFeature(pts, 'drain-draft'));
      else if (pts.length === 2) d.push(lineFeature([pts[0], pts[1]], 'drain-draft'));
      for (const p of drainDraft) {
        d.push({ type: 'Feature', properties: { kind: 'vertex' }, geometry: { type: 'Point', coordinates: [p.lng, p.lat] } });
      }
    }
    drawSrc.setData(d.length ? { type: 'FeatureCollection', features: d } : EMPTY);
  }
}

function samePoint(a: LngLat, b: LngLat) {
  return map.project(a).dist(map.project(b)) < 4;
}
function updateClearDrawingsBtn() {
  const hasFeatures = layer.culvertLines.length > 0 || layer.drainPolys.length > 0 || culvertStart !== null || drainDraft.length > 0;
  $('cleardrawings').hidden = params.mode !== 'culvert' && params.mode !== 'drain' && !hasFeatures;
}
function closeDrainDraft() {
  if (drainDraft.length >= 3) {
    layer.drainPolys.push(drainDraft);
    layer.markDrawingsDirty();
  }
  drainDraft = [];
  updateBrush();
  updateClearDrawingsBtn();
}
function cancelDraft() {
  if (!culvertStart && !drainDraft.length) return;
  culvertStart = null;
  drainDraft = [];
  updateBrush();
  updateClearDrawingsBtn();
}

function setMode(m: SimParams['mode']) {
  params.mode = m;
  document.querySelectorAll<HTMLInputElement>('input[name=mode]').forEach((r) => (r.checked = r.value === m));
  canvas.classList.toggle('pour-mode', m !== 'rain');
  if (m === 'rain') map.dragPan.enable(); else map.dragPan.disable();
  if (m === 'culvert' || m === 'drain') map.doubleClickZoom.disable(); else map.doubleClickZoom.enable();
  if (m !== 'pour') layer.pourAt = null;
  culvertStart = null;
  drainDraft = [];
  $('clearbox').hidden = m !== 'box';
  updateClearDrawingsBtn();
  updateBrush();
}

function pointerDown(at: LngLat) {
  if (params.mode === 'pour') { pouring = true; layer.pourAt = at; }
  if (params.mode === 'box') { boxStart = at; boxDraft = [at, at]; }
  if (params.mode === 'culvert') {
    if (!culvertStart) {
      culvertStart = at;
    } else if (samePoint(culvertStart, at)) {
      culvertStart = null;
    } else {
      layer.culvertLines.push([culvertStart, at]);
      layer.markDrawingsDirty();
      culvertStart = at;
    }
    updateClearDrawingsBtn();
  }
  if (params.mode === 'drain') {
    if (!drainDraft.length || !samePoint(drainDraft[drainDraft.length - 1], at)) drainDraft.push(at);
    updateClearDrawingsBtn();
  }
  updateBrush();
}
function pointerMove(at: LngLat) {
  hoverAt = at;
  if (pouring) layer.pourAt = at;
  if (boxStart) boxDraft = [boxStart, at];
  updateBrush();
}
function pointerUp() {
  pouring = false;
  layer.pourAt = null;
  if (boxStart && boxDraft) layer.pourBox = boxDraft;
  boxStart = boxDraft = null;
  updateBrush();
}
let lastTouch = 0;
map.on('mousedown', (e) => {
  if (performance.now() - lastTouch < 500) return;
  if (params.mode !== 'rain' && e.originalEvent.button === 0) pointerDown(e.lngLat);
});
map.on('mousemove', (e) => pointerMove(e.lngLat));
map.on('mouseup', pointerUp);
map.on('dblclick', (e) => {
  if (params.mode === 'drain') { e.preventDefault(); closeDrainDraft(); }
  if (params.mode === 'culvert') { e.preventDefault(); cancelDraft(); }
});
canvas.addEventListener('mouseleave', () => { pointerUp(); hoverAt = null; updateBrush(); });
map.on('touchstart', (e) => {
  if (params.mode === 'rain' || e.points.length !== 1) return;
  lastTouch = performance.now();
  e.preventDefault();
  e.originalEvent.preventDefault();
  pointerDown(e.lngLat);
});
map.on('touchmove', (e) => { if (pouring || boxStart) pointerMove(e.lngLat); });
map.on('touchend', () => { pointerUp(); hoverAt = null; updateBrush(); });

// ------------------------------------------------------------ UI
// Controls are plain DOM elements from index.html; each binding writes straight into `params` and asks for a
// repaint (the layer stops repainting while paused, so changes must wake it).
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

// Slider bound to a numeric param. With `log`, the input runs 0..1 and maps exponentially onto the
// HTML min..max, so wide ranges (e.g. 1-500 mm/h of rain) get even resolution per decade.
function bindRange(id: string, key: keyof SimParams, fmt: (v: number) => string, opts: { log?: boolean; onChange?: () => void } = {}) {
  const input = $<HTMLInputElement>(id);
  const out = $<HTMLOutputElement>(`${id}-val`);
  const min = Number(input.min), max = Number(input.max);
  const toVal = (t: number) => (opts.log ? Math.exp(Math.log(min || 1e-6) + (Math.log(max) - Math.log(min || 1e-6)) * t) : t);
  const toPos = (v: number) => (opts.log ? (Math.log(v) - Math.log(min)) / (Math.log(max) - Math.log(min)) : v);
  if (opts.log) { input.min = '0'; input.max = '1'; input.step = '0.001'; }
  input.value = String(toPos(params[key] as number));
  const update = () => {
    const v = toVal(Number(input.value));
    (params as unknown as Record<string, number>)[key] = v;
    out.textContent = fmt(v);
    opts.onChange?.();
    map.triggerRepaint();
  };
  input.addEventListener('input', update);
  out.textContent = fmt(params[key] as number);
}

// Checkbox bound to a boolean param.
function bindCheck(id: string, key: keyof SimParams, onChange?: () => void) {
  const input = $<HTMLInputElement>(id);
  input.checked = params[key] as boolean;
  input.addEventListener('change', () => {
    (params as unknown as Record<string, boolean>)[key] = input.checked;
    onChange?.();
    map.triggerRepaint();
  });
}

// The style's fill-extrusion layers draw over the water and hide it, so they start hidden.
// Zero opacity skips drawing but keeps the tile buckets, so turning them back on is instant.
function init3dBuildings() {
  const layers = map.getStyle().layers
    .filter((l) => l.type === 'fill-extrusion')
    .map((l) => ({ id: l.id, opacity: map.getPaintProperty(l.id, 'fill-extrusion-opacity') ?? 1 }));
  if (!layers.length) return;
  const input = $<HTMLInputElement>('buildings3d');
  const apply = () => layers.forEach((l) => map.setPaintProperty(l.id, 'fill-extrusion-opacity', input.checked ? l.opacity : 0));
  input.checked = true;
  input.addEventListener('change', apply);
  apply();
  $('buildings3d-row').hidden = false;
}

const n0 = (v: number) => v.toFixed(0);
bindRange('rain', 'rainMmPerHr', (v) => `${v < 10 ? v.toFixed(1) : n0(v)} mm/h`, { log: true });
bindRange('pour', 'pourMmPerS', (v) => `${n0(v)} mm/s`, { log: true });
bindRange('brush', 'brushRadiusM', (v) => `${n0(v)} m`, { log: true, onChange: updateBrush });
bindRange('speed', 'simSpeed', (v) => `${v < 10 ? v.toFixed(1) : n0(v)}×`, { log: true });
bindRange('infil', 'infilMmPerHr', (v) => `${n0(v)} mm/h`);
// Manning n and Open bridges are baked into the bed texture, so they mark it for rebuilding
bindRange('manning', 'manningN', (v) => v.toFixed(3), { onChange: () => layer.markBedDirty() });
bindRange('mindepth', 'minDepthM', (v) => `${(v * 100).toFixed(1)} cm`, { log: true });
bindCheck('particles', 'particles');
bindCheck('showobs', 'showObstacles');
bindCheck('seasink', 'seaSink');
bindCheck('keepwater', 'keepWater');
bindCheck('openbridges', 'openBridges', () => layer.markBedDirty());

document.querySelectorAll<HTMLInputElement>('input[name=mode]').forEach((r) =>
  r.addEventListener('change', () => r.checked && setMode(r.value as SimParams['mode'])),
);
$<HTMLSelectElement>('obstacles').addEventListener('change', (e) => {
  obstacleMode = (e.target as HTMLSelectElement).value as ObstacleMode;
  layer.reloadObstacles();
});
$<HTMLSelectElement>('look').value = params.look;
$<HTMLSelectElement>('look').addEventListener('change', (e) => {
  params.look = (e.target as HTMLSelectElement).value as SimParams['look'];
  map.triggerRepaint();
});
$<HTMLSelectElement>('res').value = String(params.cellPx);
$<HTMLSelectElement>('res').addEventListener('change', (e) => {
  params.cellPx = Number((e.target as HTMLSelectElement).value);
  layer.rebuild();
});
const pauseBtn = $<HTMLButtonElement>('pause');
pauseBtn.addEventListener('click', () => {
  params.paused = !params.paused;
  pauseBtn.textContent = params.paused ? 'Resume' : 'Pause';
  map.triggerRepaint();
});
function resetSim() {
  culvertStart = null;
  drainDraft = [];
  layer.reset();
  updateBrush();
  updateClearDrawingsBtn();
}
$<HTMLButtonElement>('reset').addEventListener('click', resetSim);
$<HTMLButtonElement>('clearbox').addEventListener('click', () => { layer.pourBox = null; updateBrush(); });
$<HTMLButtonElement>('cleardrawings').addEventListener('click', () => {
  culvertStart = null;
  drainDraft = [];
  layer.clearDrawings();
  updateBrush();
  updateClearDrawingsBtn();
});
window.addEventListener('keydown', (e) => {
  if ((e.target as HTMLElement).tagName === 'INPUT' || (e.target as HTMLElement).tagName === 'SELECT') return;
  if (e.key === 'p') setMode(({ rain: 'pour', pour: 'box', box: 'culvert', culvert: 'drain', drain: 'rain' } as const)[params.mode]);
  if (e.key === ' ') { e.preventDefault(); pauseBtn.click(); }
  if (e.key === 'r') resetSim();
  if (e.key === 'Enter' && params.mode === 'drain' && drainDraft.length >= 3) { e.preventDefault(); closeDrainDraft(); }
  if (e.key === 'Escape') cancelDraft();
});
// Help tooltips: every <label data-tip> gets a focusable "?" icon; the text is also attached as a hidden
// aria-describedby element for screen readers.
const tooltip = $('tooltip');
const hideTooltip = () => (tooltip.hidden = true);
window.addEventListener('keydown', (e) => e.key === 'Escape' && hideTooltip());
document.querySelectorAll<HTMLLabelElement>('label[data-tip]').forEach((el, i) => {
  const desc = document.createElement('span');
  desc.id = `tip-${i}`;
  desc.hidden = true;
  desc.textContent = el.dataset.tip!;
  const icon = document.createElement('span');
  icon.className = 'tip-icon';
  icon.textContent = '?';
  icon.tabIndex = 0;
  icon.setAttribute('role', 'button');
  icon.setAttribute('aria-label', 'Help');
  icon.setAttribute('aria-describedby', desc.id);
  el.append(icon, desc);
  const control = el.htmlFor ? document.getElementById(el.htmlFor) : el.querySelector('input');
  control?.setAttribute('aria-describedby', desc.id);
  const show = () => {
    tooltip.textContent = el.dataset.tip!;
    tooltip.hidden = false;
    const r = icon.getBoundingClientRect();
    const t = tooltip.getBoundingClientRect();
    tooltip.style.left = `${Math.min(r.right + 8, innerWidth - t.width - 8)}px`;
    tooltip.style.top = `${Math.max(8, Math.min(r.top - 6, innerHeight - t.height - 8))}px`;
  };
  icon.addEventListener('mouseenter', show);
  icon.addEventListener('focus', show);
  icon.addEventListener('mouseleave', hideTooltip);
  icon.addEventListener('blur', hideTooltip);
  icon.addEventListener('click', (e) => e.preventDefault());
  icon.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    e.preventDefault();
    e.stopPropagation();
    if (e.repeat) return;
    if (tooltip.hidden) show(); else hideTooltip();
  });
});
$('panel-toggle').addEventListener('click', () => $('panel').classList.toggle('collapsed'));

const statsEl = $('stats');
const fmtVol = (v: number) => (v > 1e6 ? `${(v / 1e6).toFixed(2)} Mm³` : v > 1e3 ? `${(v / 1e3).toFixed(1)} k m³` : `${v.toFixed(1)} m³`);
const fmtTime = (s: number) => (s < 120 ? `${s.toFixed(0)} s` : s < 7200 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(2)} h`);
function renderStats(s: SimStats) {
  const g = s.grid;
  statsEl.innerHTML = [
    `<b>${s.status}</b>`,
    g ? `grid ${g.nx}×${g.ny} · ${g.dx.toFixed(2)} m cells · DEM z${g.demZoom}` : '',
    `obstacles: ${s.obstacles}`,
    `sim time ${fmtTime(s.simTime)} · ${s.speed.toFixed(1)}× real · ${s.substeps} substeps (dt ${s.dt.toFixed(3)} s)`,
    `max depth ${s.maxDepth.toFixed(2)} m · volume ${fmtVol(s.volume)}`,
    map.getZoom() < 12 ? '<span class="warn">zoom to z12+ for meaningful results</span>' : '',
  ].filter(Boolean).join('<br>');
}
layer.onStats = renderStats;
setInterval(() => { renderStats(layer.stats); if (params.mode === 'pour' && hoverAt) updateBrush(); }, 250);

function showError(msg: string) {
  const el = $('error');
  el.textContent = msg;
  el.hidden = false;
}

setMode(params.mode);
// debugging / test hook
(window as unknown as { waterSim: unknown }).waterSim = { map, layer, params };
