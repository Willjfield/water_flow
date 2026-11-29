import { type Grid, type TileRef, tilesCovering, wrapX } from './grid';

// Mapterhorn serves global terrain as 512 px WebP tiles in the Terrarium encoding:
//   elevation (m) = R * 256 + G + B / 256 - 32768
// decoded on the GPU in DEM_FS and on the CPU in demSampler below (must stay identical).
export const MAPTERHORN_URL = 'https://tiles.mapterhorn.com/{z}/{x}/{y}.webp';
export const MAPTERHORN_TILESIZE = 512;
/** Highest zoom requested; missing tiles fall back to their parent. */
export const MAPTERHORN_MAXZOOM = 17;

export interface DemTile {
  /** tile whose extent is drawn */
  req: TileRef;
  /** tile whose pixels are used (req or an ancestor when req is missing) */
  src: TileRef;
  image: ImageBitmap;
}

// LRU cache of tile requests keyed by wrapped z/x/y. A Map iterates in insertion order, so re-inserting on
// a hit moves the key to the end and the first key is always the least recently used. Promises are
// cached (not images) so concurrent requests for one tile share a fetch.
const cache = new Map<string, Promise<ImageBitmap | null>>();
const CACHE_LIMIT = 256;

function fetchOne(t: TileRef): Promise<ImageBitmap | null> {
  const key = `${t.z}/${wrapX(t.x, t.z)}/${t.y}`;
  let p = cache.get(key);
  if (!p) {
    const url = MAPTERHORN_URL.replace('{z}', String(t.z)).replace('{x}', String(wrapX(t.x, t.z))).replace('{y}', String(t.y));
    // Missing tiles (404) stay cached as null; transient failures are evicted so a later rebuild retries.
    const req: Promise<ImageBitmap | null> = fetch(url)
      .then(async (r) => {
        if (r.status === 404) return null;
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return createImageBitmap(await r.blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });  // raw bytes: they encode heights, not colour
      })
      .catch(() => {
        if (cache.get(key) === req) cache.delete(key);
        return null;
      });
    p = req;
    cache.set(key, p);
    if (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value!);
  } else {
    cache.delete(key);
    cache.set(key, p);
  }
  return p;
}

/**
 * Overzoom fallback: if a tile is missing (404, or a request that failed), walk up to its parent, grandparent, ... and use the first that exists. The result keeps the
 * requested tile as `req` (where to draw) and the ancestor as `src` (which pixels to use); DEM_FS
 * stretches the matching quarter / sixteenth / ... of the ancestor over the requested extent.
 */
async function fetchWithFallback(req: TileRef): Promise<DemTile | null> {
  let t = req;
  for (;;) {
    const img = await fetchOne(t);
    if (img) return { req, src: t, image: img };
    if (t.z === 0) return null;
    t = { z: t.z - 1, x: Math.floor(t.x / 2), y: Math.floor(t.y / 2) };
  }
}

/** DEM zoom whose pixel size best matches the grid cell size. */
// A DEM pixel at zoom z is 1 / (512 * 2^z) mercator units, so z = log2(1 / (cell * 512)), rounded and
// clamped to the available range. Coarser grids then don't download needlessly detailed tiles.
export function demZoomFor(g: Grid): number {
  const z = Math.round(Math.log2(1 / (g.cell * MAPTERHORN_TILESIZE)));
  return Math.max(0, Math.min(MAPTERHORN_MAXZOOM, z));
}

/** Fetch every DEM tile covering the grid (with fallback); `missing` counts tiles with no ancestor either. */
export async function loadDem(g: Grid): Promise<{ tiles: DemTile[]; zoom: number; missing: number }> {
  const zoom = demZoomFor(g);
  const reqs = tilesCovering(g, zoom);
  const res = await Promise.all(reqs.map(fetchWithFallback));
  const tiles = res.filter((t): t is DemTile => !!t);
  return { tiles, zoom, missing: reqs.length - tiles.length };
}

/** CPU elevation lookup (metres) at a mercator point, bilinear like DEM_FS; NaN outside the loaded tiles. */
export type DemSampler = (mx: number, my: number) => number;

// decoded pixels per bitmap, so repeated samplers over cached tiles don't redraw them
const decoded = new WeakMap<ImageBitmap, ImageData>();

// Used on the CPU by channels.ts (bridge/channel override) where the GPU texture isn't reachable. Same
// tile selection (by requested tile, then source pixels) and bilinear filtering as DEM_FS, so the
// override is computed against the same surface the solver sees.
export function demSampler(tiles: DemTile[]): DemSampler | null {
  if (!tiles.length) return null;
  const n = Math.pow(2, tiles[0].req.z);
  const byReq = new Map<string, { src: TileRef; img: ImageData }>();
  for (const t of tiles) {
    let img = decoded.get(t.image);
    if (!img) {
      const c = new OffscreenCanvas(t.image.width, t.image.height);
      const ctx = c.getContext('2d', { willReadFrequently: true })!;
      ctx.drawImage(t.image, 0, 0);
      img = ctx.getImageData(0, 0, c.width, c.height);
      decoded.set(t.image, img);
    }
    byReq.set(`${t.req.x}/${t.req.y}`, { src: t.src, img });
  }
  return (mx, my) => {
    const e = byReq.get(`${Math.floor(mx * n)}/${Math.floor(my * n)}`);
    if (!e) return NaN;
    const { width: w, height: h, data } = e.img;
    const sn = Math.pow(2, e.src.z);
    const u = (mx * sn - e.src.x) * w - 0.5, v = (my * sn - e.src.y) * h - 0.5;
    const i = Math.floor(u), j = Math.floor(v), fu = u - i, fv = v - j;
    const at = (x: number, y: number) => {
      const k = (Math.min(h - 1, Math.max(0, y)) * w + Math.min(w - 1, Math.max(0, x))) * 4;
      return data[k] * 256 + data[k + 1] + data[k + 2] / 256 - 32768;
    };
    const top = at(i, j) * (1 - fu) + at(i + 1, j) * fu;
    const bot = at(i, j + 1) * (1 - fu) + at(i + 1, j + 1) * fu;
    return top * (1 - fv) + bot * fv;
  };
}
