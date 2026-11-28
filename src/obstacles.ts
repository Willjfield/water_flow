import { PMTiles } from 'pmtiles';
import { VectorTile } from '@mapbox/vector-tile';
import { PbfReader } from 'pbf';
import { type Grid, type TileRef, gridX1, gridY1, tileInCells, tilesCovering, wrapX } from './grid';
import { type Kind, PAINT_ORDER, ruleFor } from './obstacleRules';
import type { DemSampler } from './elevation';
import { type BedOverride, buildBedOverride } from './channels';

/**
 * Obstacles: OSM features that change how water moves but that the DEM doesn't capture (or captures
 * badly): buildings and walls (no-flow), kerbs, embankments and roads (small raised strips),
 * waterways (channels cut into the bed) and differing surface roughness.
 *
 * Pipeline: vector tiles (local PMTiles archive or OpenFreeMap) -> features normalised to
 * {kind, cls, width} -> obstacleRules.ts turns each into {blocked, dz, n, width} -> drawn with Canvas
 * 2D into an RGBA8 image with one pixel per grid cell -> uploaded and combined into the bed by BED_FS.
 * Waterway/water/bridge geometry additionally feeds channels.ts for the bed override.
 */
/** A feature normalised to the obstacle schema, in tile-local coordinates. */
export interface ObstacleFeature {
  // type: 1 point, 2 line, 3 polygon (MVT geometry types); rings in 0..extent tile coordinates
  kind: Kind;
  cls: string;
  width?: number;
  type: 1 | 2 | 3;
  rings: { x: number; y: number }[][];
  extent: number;
}

export interface ObstacleSource {
  name: string;
  minzoom: number;
  maxzoom: number;
  /** lon/lat bounds or null for global */
  bounds: [number, number, number, number] | null;
  getTile(t: TileRef, signal?: AbortSignal): Promise<ObstacleFeature[]>;
}

/** Decode one MVT tile; `pick` maps (layer, properties) to the obstacle schema or null to skip. */
function decode(buf: ArrayBuffer, pick: (layer: string, props: Record<string, unknown>) => { kind: Kind; cls: string; width?: number } | null) {
  const vt = new VectorTile(new PbfReader(new Uint8Array(buf)));
  const out: ObstacleFeature[] = [];
  for (const [name, layer] of Object.entries(vt.layers)) {
    for (let i = 0; i < layer.length; i++) {
      const f = layer.feature(i);
      if (f.type === 0) continue;
      const k = pick(name, f.properties);
      if (!k) continue;
      out.push({ ...k, type: f.type, rings: f.loadGeometry(), extent: layer.extent });
    }
  }
  return out;
}

/** PMTiles archive produced by scripts/build-obstacles.sh (layer `obstacles`). */
export async function pmtilesSource(url: string): Promise<ObstacleSource> {
  const pm = new PMTiles(url);
  const h = await pm.getHeader();
  return {
    name: url.split('/').pop() ?? url,
    minzoom: h.minZoom,
    maxzoom: h.maxZoom,
    bounds: [h.minLon, h.minLat, h.maxLon, h.maxLat],
    async getTile(t, signal) {
      const r = await pm.getZxy(t.z, wrapX(t.x, t.z), t.y, signal);
      if (!r) return [];
      return decode(r.data, (layer, p) => {
        if (layer !== 'obstacles') return null;
        return { kind: p.kind as Kind, cls: String(p.class ?? ''), width: typeof p.width === 'number' ? p.width : undefined };
      });
    },
  };
}

/**
 * Global fallback: OpenFreeMap's OpenMapTiles-schema planet tiles. Has buildings, roads
 * and waterways but no barriers/embankments, so a tippecanoe archive is preferred where present.
 */
 // The OpenMapTiles schema is mapped onto ours: tunnels are ignored (water passes over them), bridges become
 // `bridge` features (deck removed by channels.ts rather than painted as a road), culverted waterways
 // become `culvert`.
export async function openFreeMapSource(): Promise<ObstacleSource> {
  const tj = await (await fetch('https://tiles.openfreemap.org/planet')).json();
  const tmpl: string = tj.tiles[0];
  return {
    name: 'OpenFreeMap (OpenMapTiles)',
    minzoom: 13,
    maxzoom: tj.maxzoom ?? 14,
    bounds: null,
    async getTile(t, signal) {
      const url = tmpl.replace('{z}', String(t.z)).replace('{x}', String(wrapX(t.x, t.z))).replace('{y}', String(t.y));
      const r = await fetch(url, { signal });
      if (!r.ok) return [];
      return decode(await r.arrayBuffer(), (layer, p) => {
        const brunnel = p.brunnel as string | undefined;
        if (layer === 'building') return p.hide_3d ? null : { kind: 'building', cls: 'building' };
        if (layer === 'transportation') {
          if (brunnel === 'tunnel') return null;
          const c = String(p.class ?? '');
          if (c === 'ferry' || c === 'aerialway') return null;
          const map: Record<string, string> = { minor: 'residential', path: 'footway', motorway_construction: 'motorway', transit: 'rail' };
          return { kind: brunnel === 'bridge' ? 'bridge' : 'road', cls: map[c] ?? c };
        }
        if (layer === 'water') return brunnel === 'tunnel' ? null : { kind: 'water', cls: String(p.class ?? 'water') };
        if (layer === 'waterway') {
          if (brunnel === 'bridge') return null;
          return { kind: 'waterway', cls: brunnel === 'tunnel' ? 'culvert' : String(p.class ?? 'stream') };
        }
        return null;
      });
    },
  };
}

/** True when the source's bounds contain the whole grid (partial archives would drop obstacles outside them). */
export function sourceCovers(src: ObstacleSource, g: Grid): boolean {
  if (!src.bounds) return true;
  const [w, s, e, n] = src.bounds;
  const lon = (x: number) => x * 360 - 180;
  const lat = (y: number) => (Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180) / Math.PI;
  return lon(g.x0) >= w && lon(gridX1(g)) <= e && lat(g.y0) <= n && lat(gridY1(g)) >= s;
}

/** Minimum map zoom at which obstacles are rasterised (cells must be ~building scale). */
export const OBSTACLE_MIN_CELL_M = 12;
const MAX_TILES = 160;  // more tiles than this means the view is too large to rasterise usefully

export interface ObstacleRaster {
  data: Uint8Array;
  /** absolute bed elevations that open bridge crossings (null without a DEM) */
  bedOverride: BedOverride | null;
  features: number;
  tiles: number;
}

/**
 * Rasterise obstacle tiles into an RGBA8 image aligned with the grid:
 * R = 255 blocked, G = 128 + dz/0.05, B = Manning n * 1000 (0 = background).
 */
 // Encoding (decoded in BED_FS): R >= 128 = blocked; G stores dz in 5 cm steps around 128, so about
 // -6.4 .. +6.35 m; B = n * 1000 rounds to 0.001 and caps at 0.255. The canvas starts as rgb(0,128,0),
 // i.e. "no change". Canvas 2D anti-aliases edges, so boundary cells get blended values: BED_FS
 // treats R as blocked only above half coverage, and partial dz / n simply blend with the background.
export async function rasterizeObstacles(
  g: Grid, src: ObstacleSource, dem: Promise<{ sampler: DemSampler; zoom: number } | null>, signal?: AbortSignal,
): Promise<ObstacleRaster | null> {
  if (g.dx > OBSTACLE_MIN_CELL_M) return null;
    // fetch at the archive's max zoom (most detail); failed tiles contribute no features
  const z = src.maxzoom;
  const tiles = tilesCovering(g, z);
  if (tiles.length > MAX_TILES) return null;
  const results = await Promise.all(tiles.map((t) => src.getTile(t, signal).then((f) => ({ t, f })).catch(() => ({ t, f: [] as ObstacleFeature[] }))));

  const canvas = new OffscreenCanvas(g.nx, g.ny);
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.fillStyle = 'rgb(0,128,0)';
  ctx.fillRect(0, 0, g.nx, g.ny);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  let count = 0;

  for (const kind of PAINT_ORDER) {
      // one pass per kind, so later kinds overwrite earlier ones (e.g. buildings win over roads)
    for (const { t, f: feats } of results) {
      const { ox, oy, size } = tileInCells(g, t);
      for (const f of feats) {
        if (f.kind !== kind) continue;
        const rule = ruleFor(f.kind, f.cls);
        if (!rule) continue;
        const r = rule.blocked ? 255 : 0;
        const gch = Math.max(0, Math.min(255, Math.round(128 + (rule.dz ?? 0) / 0.05)));
        const b = rule.n ? Math.min(255, Math.round(rule.n * 1000)) : 0;
        const color = `rgb(${r},${gch},${b})`;
        const s = size / f.extent;  // tile units -> cells
        ctx.beginPath();
        for (const ring of f.rings) {
          ring.forEach((p, i) => {
            const x = ox + p.x * s, y = oy + p.y * s;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
          if (f.type === 3) ctx.closePath();
        }
        if (f.type === 3) {
          ctx.fillStyle = color;
          ctx.fill('evenodd');
        } else if (f.type === 2) {
          const w = (f.width ?? rule.width) / g.dx;
          ctx.strokeStyle = color;
          // blocking lines must stay 8-connected so 4-neighbour flow can't leak through
          ctx.lineWidth = Math.max(w, rule.blocked ? 1.5 : 1);
          ctx.stroke();
        }
        count++;
      }
    }
  }
  const img = ctx.getImageData(0, 0, g.nx, g.ny);
    // the override needs the DEM (fetched in parallel by WaterLayer.rebuild); without it, only the raster
  const d = await dem;
  const bedOverride = d ? buildBedOverride(g, results, d.sampler, d.zoom) : null;
  return { data: new Uint8Array(img.data.buffer), bedOverride, features: count, tiles: tiles.length };
}
