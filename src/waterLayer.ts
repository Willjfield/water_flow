/**
 * WaterLayer: a MapLibre custom layer that runs the GPU shallow-water simulation and draws it.
 * Shader maths and texture layouts are documented in shaders.ts; this file is the orchestration.
 *
 * Grid lifecycle (async, CPU side):
 *   rebuild() -> computeGrid() for the view -> fetch DEM tiles + obstacle tiles in parallel ->
 *   rasterise obstacles -> stash everything in `pending`. GL work isn't done here: it must run on
 *   MapLibre's context during its frame, so prerender() applies `pending` on the next frame.
 *
 * Every frame, prerender() (before MapLibre draws any layer; all GPU sim work goes here):
 *   1. applyPending      new grid: draw DEM tiles, resample or clear the water, allocate targets
 *   2. pendingObs        obstacle raster swapped in after a source change
 *   3. clear             Reset button
 *   4. computeBed        only when the bed's inputs changed (bedDirty)
 *   5. step              n substeps of FLUX_FS then DEPTH_FS, n from the CFL limit
 *   6. reduceAndRead     REDUCE_FS pyramid + async readback of max wave speed / stats
 *   7. updateParticles   advect tracer particles by the simulated time of this frame
 *   8. updateFoam        advect + source foam (realistic looks only)
 * then render() / renderToTerrainTile() -> draw():
 *   water pass(es) (one "simple" pass, or the two-pass multiply + add realistic look)
 *   -> particle streaks on top.
 *
 * Units: positions in mercator [0, 1] (Grid.x0/y0/cell) or in cells; depths/elevations in metres;
 * dt in simulated seconds; UI rates (mm/h, mm/s) are converted to m/s before reaching the shaders.
 */
import { MercatorCoordinate, type CustomLayerInterface, type CustomRenderMethodInput, type CustomTerrainRenderInput, type LngLat, type Map as MlMap } from 'maplibre-gl';
import { type GL, PingPong, Program, Target, createTexture, mul4 } from './gl';
import { type Grid, computeGrid, gridStillValid, tileInCells } from './grid';
import { type DemSampler, type DemTile, demSampler, loadDem } from './elevation';
import { type ObstacleRaster, type ObstacleSource, rasterizeObstacles } from './obstacles';
import { MAX_CUT_M } from './channels';
import * as S from './shaders';

export type Mode = 'rain' | 'pour' | 'box' | 'culvert' | 'drain';
export type WaterLook = 'simple' | 'clear' | 'muddy' | 'contour' | 'ukiyoe' | 'ink';
/** Two-pass transmittance looks (WATER_REAL_FS). */
type RealLook = 'clear' | 'muddy';
/** Single-pass artistic looks, each with its own program. */
type StyleLook = 'contour' | 'ukiyoe' | 'ink';
const isRealLook = (l: WaterLook): l is RealLook => l === 'clear' || l === 'muddy';

/** Extinction per metre and deep-water body colour for the realistic looks (extinction exaggerated so depth reads). */
const LOOKS: Record<RealLook, { sigma: [number, number, number]; body: [number, number, number] }> = {
  clear: { sigma: [6.0, 2.0, 1.2], body: [0.02, 0.1, 0.14] },
  muddy: { sigma: [6.0, 7.5, 10.0], body: [0.21, 0.17, 0.1] },
};
// positive modulo (JS % keeps the sign of a)
const mod = (a: number, n: number) => ((a % n) + n) % n;
// colour reflected at grazing angles (Fresnel term in WATER_REAL_FS)
const SKY: [number, number, number] = [0.62, 0.72, 0.85];
// sun from the north-west at 40 degrees, matching the usual hillshade lighting
const SUN: [number, number, number] = [-0.5417, 0.5417, 0.6428];

export interface SimParams {
  mode: Mode;
  rainMmPerHr: number;
  pourMmPerS: number;
  brushRadiusM: number;
  /** simulated seconds per real second */
  simSpeed: number;
  infilMmPerHr: number;
  manningN: number;
  minDepthM: number;
  opacity: number;
  look: WaterLook;
  particles: boolean;
  showObstacles: boolean;
  seaSink: boolean;
  keepWater: boolean;
  openBridges: boolean;
  paused: boolean;
  cellPx: number;
}

export interface SimStats {
  status: string;
  grid?: { nx: number; ny: number; dx: number; demZoom: number };
  obstacles: string;
  substeps: number;
  dt: number;
  speed: number;
  maxDepth: number;
  volume: number;
  wetCells: number;
  simTime: number;
}

interface PendingGrid {
  grid: Grid;
  dem: DemTile[];
  demZoom: number;
  sampler: DemPromise;
  obs: ObstacleRaster | null;
}

type DemPromise = Promise<{ sampler: DemSampler; zoom: number } | null>;

const G = 9.81;
// Courant number: dt = CFL * dx / max wave speed. < 1 is required for the explicit scheme; 0.6 leaves
// headroom because the wave speed comes from a slightly stale reduction.
const CFL = 0.6;
// cap on substeps per frame; beyond it the sim runs slower than requested rather than dropping frames
const MAX_SUBSTEPS = 48;
const PARTICLE_TEX = 256;  // 256 x 256 = 65536 particles
const PARTICLE_MAX_AGE = 240;  // frames
const CONTOUR_BAND_M = 0.25;  // depth of each colour band in the Contour look, metres
/** Foam is kept in any wet cell, independent of the Show depth display cutoff. */
const FOAM_MIN_DEPTH_M = 0.001;
/** Bed lowering for drawn culvert conduits (metres, still clamped by MAX_CUT_M). */
export const CULVERT_DEPTH_M = 2.0;
/** Physical width of a drawn culvert conduit (metres; min 2.2 cells so diagonals stay 4-connected). */
export const CULVERT_WIDTH_M = 3.0;
/** Fixed water removal rate inside drawn drain polygons (metres of depth per second). */
export const DRAIN_RATE_M_S = 0.5;

export class WaterLayer implements CustomLayerInterface {
  readonly id = 'water-sim';
  readonly type = 'custom' as const;
    // 2D: drawn flat on the map (or draped into terrain tiles), no depth buffer interaction
  readonly renderingMode = '2d' as const;
    // With 3D terrain on, MapLibre renders draped layers into per-tile textures and caches them; it only
    // re-renders a custom layer's contribution when this number changes (see the end of prerender()).
  /** bumped every drawn frame so MapLibre re-drapes the water onto 3D terrain */
  terrainTileRevision = 0;
  private drawKey = '';
    // Signature of every setting that changes the *picture* without changing the water (see prerender()),
    // so a paused sim can stop repainting yet still update when e.g. the look or the camera tilt changes.

  private map!: MlMap;
  private gl!: GL;
  private progs!: Record<'dem' | 'bed' | 'flux' | 'depth' | 'reduce' | 'resample' | 'pupdate' | 'pdraw' | 'water' | 'waterReal' | 'foam', Program>;
  /** one single-pass program per artistic look */
  private stylized!: Record<StyleLook, Program>;
  private triVao!: WebGLVertexArrayObject;
  private quadVao!: WebGLVertexArrayObject;
  private emptyVao!: WebGLVertexArrayObject;
  private buffers: WebGLBuffer[] = [];

  private grid: Grid | null = null;
  private demZoom = 0;
  private state: PingPong | null = null;  // water: (h, qx, qy, -)
  private dem: Target | null = null;  // R32F raw elevation, rebuilt per grid
  private bed: Target | null = null;  // (effective z, blocked, n, raw DEM)
  private obsTex: WebGLTexture | null = null;  // RGBA8 obstacle raster, null when obstacles are off
  private dummyObs!: WebGLTexture;
  private ovTex: WebGLTexture | null = null;  // R32F bridge/channel bed override
  private dummyOv!: WebGLTexture;
  private maskTex: WebGLTexture | null = null;  // R8 user-drawn mask: bit 0 = conduit (1), bit 1 = sink (2)
  private dummyMask!: WebGLTexture;
  private sampler: DemPromise = Promise.resolve(null);
  private reduce: Target[] = [];  // reduction pyramid, each level 1/4 the size of the last, ending at 1x1
  private particles: PingPong | null = null;
  private foam: PingPong | null = null;
  private readonly t0 = performance.now();
  private pbo!: WebGLBuffer;  // pixel pack buffer the 1x1 reduction result is copied into
  private fence: WebGLSync | null = null;  // signals when that copy has finished on the GPU
  private readback = new Float32Array(4);

  private pending: PendingGrid | null = null;  // a finished rebuild(), applied in the next prerender()
  private pendingObs: { grid: Grid; data: ObstacleRaster | null } | null = null;
  private bedDirty = false;
  private maskDirty = false;
  private clearRequested = false;
  /** Stats no longer describe the water state; keep drawing (even when paused) until a fresh readback lands. */
  private statsDirty = false;
  private gen = 0;  // rebuild generation: results of superseded rebuilds are dropped
  private obsGen = 0;
  private lastFrame = 0;
  private cmax = 0;  // max wave speed sqrt(gh) + |u| from the last readback (m/s)
  private hmax = 0;  // max depth from the last readback (m)
  private dtPrev = 0;  // previous frame's substep dt, for the growth limiter in step()
  private seed = 0;
  private moveTimer: number | undefined;

  pourAt: LngLat | null = null;
  /** opposite corners of the box that pours in 'box' mode */
  pourBox: [LngLat, LngLat] | null = null;
  /** user-drawn culvert conduit segments (burned into the bed) */
  culvertLines: [LngLat, LngLat][] = [];
  /** user-drawn drain sink polygons (remove water at DRAIN_RATE_M_S) */
  drainPolys: LngLat[][] = [];
  obstacleSource: ObstacleSource | null = null;
  stats: SimStats = { status: 'starting', obstacles: 'off', substeps: 0, dt: 0, speed: 0, maxDepth: 0, volume: 0, wetCells: 0, simTime: 0 };
  onStats?: (s: SimStats) => void;
  onError?: (msg: string) => void;

  constructor(public params: SimParams, private resolveObstacleSource: (g: Grid) => Promise<ObstacleSource | null>) {}

  onAdd(map: MlMap, gl: WebGLRenderingContext | WebGL2RenderingContext) {
    this.map = map;
    if (!(gl instanceof WebGL2RenderingContext)) throw new Error('WebGL2 required');
    this.gl = gl;
        // WebGL2 can sample float textures, but rendering into RGBA32F/R16F needs this extension.
    if (!gl.getExtension('EXT_color_buffer_float')) {
      this.onError?.('This GPU/browser lacks EXT_color_buffer_float (float render targets); the simulation cannot run.');
      return;
    }
    const P = (vs: string, fs: string) => new Program(gl, vs, fs);
    this.progs = {
      dem: P(S.DEM_VS, S.DEM_FS),
      bed: P(S.FULLSCREEN_VS, S.BED_FS),
      flux: P(S.FULLSCREEN_VS, S.FLUX_FS),
      depth: P(S.FULLSCREEN_VS, S.DEPTH_FS),
      reduce: P(S.FULLSCREEN_VS, S.REDUCE_FS),
      resample: P(S.FULLSCREEN_VS, S.RESAMPLE_FS),
      pupdate: P(S.FULLSCREEN_VS, S.PARTICLE_UPDATE_FS),
      pdraw: P(S.PARTICLE_VS, S.PARTICLE_FS),
      water: P(S.WATER_VS, S.WATER_FS),
      waterReal: P(S.WATER_VS, S.WATER_REAL_FS),
      foam: P(S.FULLSCREEN_VS, S.FOAM_FS),
    };
    this.stylized = {
      contour: P(S.WATER_VS, S.WATER_CONTOUR_FS),
      ukiyoe: P(S.WATER_VS, S.WATER_UKIYOE_FS),
      ink: P(S.WATER_VS, S.WATER_INK_FS),
    };
    const vao = (data: number[]) => {
      const v = gl.createVertexArray()!;
      gl.bindVertexArray(v);
      const b = gl.createBuffer()!;
      this.buffers.push(b);
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      return v;
    };
        // triVao: one oversized triangle covering clip space, for full-screen sim passes (FULLSCREEN_VS);
        // quadVao: unit square as two triangles, for DEM tiles and the water quad;
        // emptyVao: no attributes, particles are generated from gl_VertexID.
    this.triVao = vao([-1, -1, 3, -1, -1, 3]);
    this.quadVao = vao([0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1]);
    this.emptyVao = gl.createVertexArray()!;
        // Stand-ins bound when there's no obstacle raster / override, so BED_FS always has valid samplers:
        // (0, 128, 0) = not blocked, dz 0, n from the slider; 1e9 = NO_OVERRIDE.
    this.dummyObs = createTexture(gl, 1, 1, { internal: gl.RGBA8, format: gl.RGBA, type: gl.UNSIGNED_BYTE, data: new Uint8Array([0, 128, 0, 255]) });
    this.dummyOv = createTexture(gl, 1, 1, { internal: gl.R32F, format: gl.RED, type: gl.FLOAT, data: new Float32Array([1e9]) });
    this.dummyMask = createTexture(gl, 1, 1, { internal: gl.R8, format: gl.RED, type: gl.UNSIGNED_BYTE, data: new Uint8Array([0]) });
        // 16 bytes = one RGBA32F texel; STREAM_READ hints that the GPU writes it and the CPU reads it
    this.pbo = gl.createBuffer()!;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, 16, gl.STREAM_READ);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        // age = max + 1 makes every particle respawn at a random wet cell on the first update
    const init = new Float32Array(PARTICLE_TEX * PARTICLE_TEX * 4).map((_, i) => (i % 4 === 2 ? PARTICLE_MAX_AGE + 1 : 0));
    this.particles = new PingPong(gl, PARTICLE_TEX, PARTICLE_TEX, init);

    map.on('moveend', this.onMoveEnd);
    this.rebuild();
  }

  onRemove() {
    this.map.off('moveend', this.onMoveEnd);
    const gl = this.gl;
    this.state?.dispose(); this.dem?.dispose(); this.bed?.dispose(); this.particles?.dispose(); this.foam?.dispose();
    this.reduce.forEach((r) => r.dispose());
    if (this.obsTex) gl.deleteTexture(this.obsTex);
    if (this.ovTex) gl.deleteTexture(this.ovTex);
    if (this.maskTex) gl.deleteTexture(this.maskTex);
    gl.deleteTexture(this.dummyObs);
    gl.deleteTexture(this.dummyOv);
    gl.deleteTexture(this.dummyMask);
    Object.values(this.progs ?? {}).forEach((p) => p.dispose());
    Object.values(this.stylized ?? {}).forEach((p) => p.dispose());
    this.buffers.forEach((b) => gl.deleteBuffer(b));
    gl.deleteBuffer(this.pbo);
  }

    // Debounced: rebuild once the map settles. With "keep water" on, the grid is kept as long as it still
    // covers the view (it has a 25% gutter) at the same cell size; otherwise every move starts afresh.
  private onMoveEnd = () => {
    clearTimeout(this.moveTimer);
    this.moveTimer = window.setTimeout(() => {
      if (!this.grid || !this.params.keepWater || !gridStillValid(this.map, this.grid, this.params.cellPx)) this.rebuild();
    }, 150);
  };

  /** Recompute the grid for the current view and (re)load elevation + obstacles. */
  async rebuild() {
    const gen = ++this.gen;
    const grid = computeGrid(this.map, this.params.cellPx);
    this.setStatus('loading elevation…');
    try {
      const demP = loadDem(grid);
      const sampler: DemPromise = demP.then((d) => {
        const s = demSampler(d.tiles);
        return s ? { sampler: s, zoom: d.zoom } : null;
      }).catch(() => null);
      const [dem, obs] = await Promise.all([demP, this.loadObstacles(grid, sampler)]);
            // a newer rebuild started while we were fetching: drop this one
      if (gen !== this.gen) return;
      if (!dem.tiles.length) throw new Error('no Mapterhorn tiles available here');
      this.pending = { grid, dem: dem.tiles, demZoom: dem.zoom, sampler, obs };
      this.setStatus(dem.missing ? `running (${dem.missing} DEM tiles missing)` : 'running');
      this.map.triggerRepaint();
    } catch (e) {
      if (gen === this.gen) this.setStatus(`error: ${(e as Error).message}`);
    }
  }

  /** Re-rasterise obstacles for the current grid (e.g. after switching source). */
  async reloadObstacles() {
    if (!this.grid) return;
    const grid = this.grid;
    const data = await this.loadObstacles(grid, this.sampler);
    if (grid === this.grid) {
      this.pendingObs = { grid, data };
      this.map.triggerRepaint();
    }
  }

  private async loadObstacles(grid: Grid, dem: DemPromise): Promise<ObstacleRaster | null> {
        // The obstacle source may depend on the grid (local archives only cover their bounds), so it is
        // resolved per grid by main.ts (see resolveObstacleSource there).
    const gen = ++this.obsGen;
    const src = await this.resolveObstacleSource(grid).catch(() => null);
    this.obstacleSource = src;
    if (!src) {
      this.stats.obstacles = 'off';
      return null;
    }
    this.stats.obstacles = `loading ${src.name}…`;
    try {
      const r = await rasterizeObstacles(grid, src, dem);
      const ov = r?.bedOverride;
      const opened = ov ? ` · opened ${ov.bridges} bridge crossings, ${ov.burned} channels` : '';
      if (gen === this.obsGen) this.stats.obstacles = r ? `${src.name}: ${r.features} features / ${r.tiles} tiles${opened}` : `${src.name}: zoom in (cells > 12 m)`;
      return r;
    } catch (e) {
      this.stats.obstacles = `error: ${(e as Error).message}`;
      return null;
    }
  }

  reset() {
    this.clearRequested = true;
    this.stats.simTime = 0;
    this.pourBox = null;
    if (this.culvertLines.length || this.drainPolys.length) {
      this.culvertLines = [];
      this.drainPolys = [];
      this.maskDirty = true;
      this.bedDirty = true;
    }
    this.map.triggerRepaint();
  }

  markBedDirty() {
    this.bedDirty = true;
    this.map.triggerRepaint();
  }

  /** Re-rasterise culvert/drain drawings into the mask texture and rebuild the bed on the next frame. */
  markDrawingsDirty() {
    this.maskDirty = true;
    this.bedDirty = true;
    this.map.triggerRepaint();
  }

  clearDrawings() {
    if (!this.culvertLines.length && !this.drainPolys.length) return;
    this.culvertLines = [];
    this.drainPolys = [];
    this.markDrawingsDirty();
  }

  private setStatus(s: string) {
    this.stats.status = s;
    this.onStats?.(this.stats);
  }

  // ---------------------------------------------------------------- GPU passes

    /** Run the bound program once per texel of `target` (full-screen triangle, viewport = target size). */
  private fullscreen(target: Target) {
    target.bind();
    this.gl.bindVertexArray(this.triVao);
    this.gl.drawArrays(this.gl.TRIANGLES, 0, 3);
  }

    /**
     * Switch to a new grid on the GL side: draw the DEM tiles into an R32F target, carry over the water
     * (RESAMPLE_FS) or start dry, recreate foam/bed/reduction targets, and upload the obstacle raster.
     */
  private applyPending(p: PendingGrid) {
    const gl = this.gl;
    const g = p.grid;

    const dem = new Target(gl, g.nx, g.ny, createTexture(gl, g.nx, g.ny, { internal: gl.R32F, format: gl.RED, type: gl.FLOAT }));
    dem.bind();
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const tileTex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tileTex);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
        // Upload tile bytes untouched: premultiplication or colour-space conversion would corrupt the
        // Terrarium-encoded elevations. (The ImageBitmaps were also created with both disabled.)
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    const prog = this.progs.dem.use().i('u_tile', 0).f2('u_gridSize', g.nx, g.ny);
    gl.bindVertexArray(this.quadVao);
        // each requested tile is drawn at its own extent; t.src may be an overzoomed ancestor (DEM_FS)
    for (const t of p.dem) {
      gl.bindTexture(gl.TEXTURE_2D, tileTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, t.image);
      const r = tileInCells(g, t.req), s = tileInCells(g, t.src);
      prog.f2('u_origin', r.ox, r.oy).f('u_extent', r.size).f2('u_srcOrigin', s.ox, s.oy).f('u_srcExtent', s.size);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.BROWSER_DEFAULT_WEBGL);
    gl.deleteTexture(tileTex);

        // Only state.read needs initialising: the first flux pass writes all of state.write.
    const state = new PingPong(gl, g.nx, g.ny);
    if (this.state && this.grid && this.params.keepWater) {
      const o = this.grid;
      this.progs.resample.use().tex('u_old', 0, this.state.read.tex).i2('u_oldSize', o.nx, o.ny)
        .f2('u_off', (g.x0 - o.x0) / o.cell, (g.y0 - o.y0) / o.cell).f('u_scale', g.cell / o.cell);
      this.fullscreen(state.read);
    } else {
      state.read.bind();
      gl.clear(gl.COLOR_BUFFER_BIT);
    }

    this.state?.dispose(); this.dem?.dispose(); this.bed?.dispose(); this.foam?.dispose();
        // Foam only needs one channel and modest precision, and LINEAR filtering (core for half floats in
        // WebGL2, unlike 32-bit floats) gives FOAM_FS its bilinear semi-Lagrangian lookups for free.
    this.foam = new PingPong(gl, g.nx, g.ny, undefined, () => createTexture(gl, g.nx, g.ny, { internal: gl.R16F, format: gl.RED, type: gl.HALF_FLOAT, filter: gl.LINEAR }));
    for (const t of [this.foam.a, this.foam.b]) { t.bind(); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); }
    this.reduce.forEach((r) => r.dispose());
    this.state = state;
    this.dem = dem;
    this.bed = new Target(gl, g.nx, g.ny);
    this.grid = g;
    this.demZoom = p.demZoom;
    this.sampler = p.sampler;
    this.setObstacles(p.obs);
    this.updateMask();
    this.reduce = [];
        // reduction pyramid: ceil(/4) per level until 1x1, e.g. 1500x900 -> 375x225 -> 94x57 -> ... -> 1x1
    for (let w = g.nx, h = g.ny; ;) {
      w = Math.ceil(w / 4); h = Math.ceil(h / 4);
      this.reduce.push(new Target(gl, w, h));
      if (w === 1 && h === 1) break;
    }
    this.resetParticles();
    this.stats.grid = { nx: g.nx, ny: g.ny, dx: g.dx, demZoom: p.demZoom };
  }

    /** Upload the obstacle raster (RGBA8) and the optional bridge/channel override (R32F); the bed is rebuilt next frame. */
  private setObstacles(r: ObstacleRaster | null) {
    const gl = this.gl, g = this.grid!;
    if (this.obsTex) gl.deleteTexture(this.obsTex);
    if (this.ovTex) gl.deleteTexture(this.ovTex);
    this.obsTex = r ? createTexture(gl, g.nx, g.ny, { internal: gl.RGBA8, format: gl.RGBA, type: gl.UNSIGNED_BYTE, data: r.data }) : null;
    const ov = r?.bedOverride?.bed;
    this.ovTex = ov ? createTexture(gl, g.nx, g.ny, { internal: gl.R32F, format: gl.RED, type: gl.FLOAT, data: ov }) : null;
    this.bedDirty = true;
  }

  /** Rasterise user-drawn culvert lines (bit 0 = 1) and drain polygons (bit 1 = 2) into an R8 grid mask. */
  private updateMask() {
    const gl = this.gl, g = this.grid;
    this.maskDirty = false;
    if (this.maskTex) { gl.deleteTexture(this.maskTex); this.maskTex = null; }
    if (!g || (!this.culvertLines.length && !this.drainPolys.length)) return;

    const canvas = new OffscreenCanvas(g.nx, g.ny);
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    ctx.fillStyle = 'rgb(0,0,0)';
    ctx.fillRect(0, 0, g.nx, g.ny);
    // Additive blend keeps conduit (R) and sink (G) channels independent when they overlap.
    ctx.globalCompositeOperation = 'lighter';
    const toCell = (ll: LngLat) => {
      const m = MercatorCoordinate.fromLngLat(ll);
      return [(m.x - g.x0) / g.cell, (m.y - g.y0) / g.cell] as const;
    };
    if (this.culvertLines.length) {
      ctx.strokeStyle = 'rgb(255,0,0)';
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = Math.max(2.2, CULVERT_WIDTH_M / g.dx);
      ctx.beginPath();
      for (const [a, b] of this.culvertLines) {
        const [ax, ay] = toCell(a), [bx, by] = toCell(b);
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
      }
      ctx.stroke();
    }
    if (this.drainPolys.length) {
      ctx.fillStyle = 'rgb(0,255,0)';
      for (const poly of this.drainPolys) {
        if (poly.length < 3) continue;
        ctx.beginPath();
        poly.forEach((ll, i) => {
          const [x, y] = toCell(ll);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.fill();
      }
    }
    const rgba = ctx.getImageData(0, 0, g.nx, g.ny).data;
    const mask = new Uint8Array(g.nx * g.ny);
    for (let i = 0, j = 0; i < mask.length; i++, j += 4) {
      const v = (rgba[j] >= 128 ? 1 : 0) | (rgba[j + 1] >= 128 ? 2 : 0);
      if (v) mask[i] = v;
    }
    this.maskTex = createTexture(gl, g.nx, g.ny, { internal: gl.R8, format: gl.RED, type: gl.UNSIGNED_BYTE, data: mask });
  }

    /** BED_FS: combine DEM, obstacles, override and culvert mask into the bed texture the solver reads. */
  private computeBed() {
    this.progs.bed.use().tex('u_dem', 0, this.dem!.tex).tex('u_obs', 1, this.obsTex ?? this.dummyObs)
      .tex('u_ov', 2, this.ovTex ?? this.dummyOv).tex('u_mask', 3, this.maskTex ?? this.dummyMask)
      .f('u_useObs', this.obsTex ? 1 : 0).f('u_useOv', this.ovTex && this.params.openBridges ? 1 : 0)
      .f('u_maxCut', MAX_CUT_M).f('u_culvertCut', CULVERT_DEPTH_M).f('u_baseN', this.params.manningN);
    this.fullscreen(this.bed!);
    this.bedDirty = false;
  }

  private resetParticles() {
    const p = this.particles!;
    for (const t of [p.a, p.b]) {
      t.bind();
      this.gl.clearColor(0, 0, 0, 0);
      this.gl.clear(this.gl.COLOR_BUFFER_BIT);
    }
  }

    /** Bind a CELL_HELPERS program: state on unit 0, bed on unit 1, grid size. */
  private bindCell(p: Program, stateTex: WebGLTexture) {
    const g = this.grid!;
    return p.use().tex('u_state', 0, stateTex).tex('u_bed', 1, this.bed!.tex).i2('u_size', g.nx, g.ny);
  }

    /**
     * Advance the simulation by frameDt * simSpeed simulated seconds, split into n equal substeps.
     *
     * Substep size: the explicit scheme is stable only while dt <= CFL * dx / c, with c the fastest
     * wave speed sqrt(g h) + |u| anywhere on the grid. c comes from the GPU reduction, which is read
     * back asynchronously and so is a frame or more old. Two guards cover the lag:
     *  - floor c at sqrt(g * max(1.5 * hmax, 0.3 m)): water can deepen before the next readback (and
     *    a freshly poured or rained-on grid may still read as dry), so assume 50% deeper water, and
     *    never less than 0.3 m deep (c ~ 1.7 m/s);
     *  - let dt grow by at most 25% per frame (dtPrev * 1.25), so one low (stale or lucky) reading
     *    can't make dt jump; it can still shrink immediately when c rises.
     * Then n = ceil(budget / dtCfl) and dt = budget / n, so the frame's budget is met exactly with
     * dt <= dtCfl. If that needs more than MAX_SUBSTEPS, n is capped and dt = dtCfl, i.e. stability
     * wins and the sim runs slower than requested (stats.speed reports the achieved speed).
     *
     * Each substep is two passes, flux then depth, because the depth update needs the *new* fluxes of
     * the neighbouring cells (and the flux update their depths): a fragment shader can't see what other
     * fragments write in the same draw, so each half is its own pass with a ping-pong swap after it.
     * Returns the simulated seconds advanced.
     */
  private step(frameDt: number) {
    const g = this.grid!, st = this.state!, p = this.params;
    const budget = frameDt * p.simSpeed;
    // CFL from the (slightly lagged) GPU reduction, floored so freshly poured water can't outrun it.
    const c = Math.max(this.cmax, Math.sqrt(G * Math.max(this.hmax * 1.5, 0.3)));
    let dtCfl = (CFL * g.dx) / c;
    if (this.dtPrev > 0) dtCfl = Math.min(dtCfl, this.dtPrev * 1.25);
    let n = Math.max(1, Math.ceil(budget / dtCfl));
    let dt = budget / n;
    if (n > MAX_SUBSTEPS) { n = MAX_SUBSTEPS; dt = dtCfl; }
    this.dtPrev = dt;

    const rain = p.mode === 'rain' ? p.rainMmPerHr / 1000 / 3600 : 0;
        // Sources in grid cells and m/s. The pour radius is at least 1.5 cells so a small brush on a coarse
        // grid still hits a cell centre.
    let pour: [number, number, number, number] = [0, 0, 0, 0];
    if (p.mode === 'pour' && this.pourAt) {
      const m = MercatorCoordinate.fromLngLat(this.pourAt);
      pour = [(m.x - g.x0) / g.cell, (m.y - g.y0) / g.cell, Math.max(1.5, p.brushRadiusM / g.dx), p.pourMmPerS / 1000];
    }
    let box: [number, number, number, number] = [0, 0, 0, 0], boxRate = 0;
    if (p.mode === 'box' && this.pourBox) {
      const [a, b] = this.pourBox.map((ll) => MercatorCoordinate.fromLngLat(ll)).map((m) => [(m.x - g.x0) / g.cell, (m.y - g.y0) / g.cell]);
      // grow sub-cell boxes to one cell so a tiny box still pours
      const lo = [0, 1].map((k) => Math.min(a[k], b[k])), hi = [0, 1].map((k) => Math.max(a[k], b[k]));
      for (const k of [0, 1]) if (hi[k] - lo[k] < 1) { const mid = (lo[k] + hi[k]) / 2; lo[k] = mid - 0.5; hi[k] = mid + 0.5; }
      box = [lo[0], lo[1], hi[0], hi[1]];
      boxRate = p.pourMmPerS / 1000;
    }
        // Ping-pong: each pass reads st.read and renders into st.write, then swap() makes the result the
        // next pass's input (WebGL forbids sampling a texture that is attached to the bound framebuffer).
        // theta 0.8 = de Almeida's q-centred weighting; u_vmax 15 m/s caps face velocities.
    for (let i = 0; i < n; i++) {
      this.bindCell(this.progs.flux, st.read.tex).f('u_dt', dt).f('u_dx', g.dx).f('u_theta', 0.8).f('u_vmax', 15);
      this.fullscreen(st.write);
      st.swap();
      this.bindCell(this.progs.depth, st.read.tex).tex('u_mask', 2, this.maskTex ?? this.dummyMask)
        .f('u_dt', dt).f('u_dx', g.dx).f('u_rain', rain)
        .f4('u_pour', ...pour).f4('u_box', ...box).f('u_boxRate', boxRate)
        .f('u_infil', p.infilMmPerHr / 1000 / 3600).f('u_seaSink', p.seaSink ? 1 : 0).f('u_drainRate', DRAIN_RATE_M_S);
      this.fullscreen(st.write);
      st.swap();
    }
    this.stats.substeps = n;
    this.stats.dt = dt;
    this.stats.speed = (n * dt) / frameDt;
    this.stats.simTime += n * dt;
    return n * dt;
  }

    /** The water was replaced (new grid / reset): discard any readback in flight, it describes old water. */
  private invalidateStats() {
    if (this.fence) { this.gl.deleteSync(this.fence); this.fence = null; }
    this.statsDirty = true;
  }

    /**
     * GPU -> CPU statistics without stalling. A plain readPixels into client memory forces the CPU to wait
     * until the GPU has finished every queued pass (all substeps of this frame), which would serialise
     * CPU and GPU each frame. Instead:
     *  1. run the REDUCE_FS pyramid down to one texel,
     *  2. readPixels into a PIXEL_PACK_BUFFER (offset 0): this only queues a GPU-side copy and returns,
     *  3. insert a fence after it.
     * Later frames poll the fence (non-blocking getSyncParameter); once it is SIGNALED the copy is done and
     * getBufferSubData reads the 16 bytes without waiting. Only one readback is in flight at a time, so the
     * stats (and the cmax used for CFL) lag by a frame or two; step()'s guards account for that.
     */
  private reduceAndRead() {
    const gl = this.gl, g = this.grid!;
    if (this.fence) {
      if (gl.getSyncParameter(this.fence, gl.SYNC_STATUS) !== gl.SIGNALED) return;
      gl.deleteSync(this.fence);
      this.fence = null;
      this.statsDirty = false;
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.readback);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const [cmax, hmax, sum, wet] = this.readback;
      if (Number.isFinite(cmax)) { this.cmax = cmax; this.hmax = hmax; }  // ignore NaN/Inf (a blow-up)
      Object.assign(this.stats, { maxDepth: hmax, volume: sum * g.dx * g.dx, wetCells: wet });
      this.onStats?.(this.stats);
      return;
    }
    let src = this.state!.read.tex, sw = g.nx, sh = g.ny, first = 1;
    for (const t of this.reduce) {
      this.progs.reduce.use().tex('u_src', 0, src).i2('u_srcSize', sw, sh).i('u_first', first);
      this.fullscreen(t);
      src = t.tex; sw = t.w; sh = t.h; first = 0;
    }
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  }

    /** Advect particles by this frame's simulated time; u_advect converts m/s into cells moved this frame. */
  private updateParticles(simSeconds: number) {
    const g = this.grid!, p = this.particles!;
    this.bindCell(this.progs.pupdate, this.state!.read.tex).tex('u_particles', 2, p.read.tex)
      .f('u_advect', simSeconds / g.dx).f('u_minDepth', Math.max(this.params.minDepthM, 0.005))
      .f('u_seed', (this.seed = (this.seed + 1) % 1000)).f('u_maxAge', PARTICLE_MAX_AGE);
    this.fullscreen(p.write);
    p.swap();
  }

    /** Foam is updated once per frame with the frame's total simulated time (semi-Lagrangian, so any dt is stable). */
  private updateFoam(simSeconds: number) {
    const g = this.grid!, f = this.foam!;
    this.bindCell(this.progs.foam, this.state!.read.tex).tex('u_foam', 2, f.read.tex)
      .f('u_dt', simSeconds).f('u_dx', g.dx).f('u_minDepth', FOAM_MIN_DEPTH_M);
    this.fullscreen(f.write);
    f.swap();
  }

    /**
     * MapLibre calls this before drawing the frame, with nothing bound: the place for offscreen GPU work.
     * Runs the whole simulation frame (see the file header) and decides whether to keep repainting.
     */
  prerender(ctx: WebGLRenderingContext | WebGL2RenderingContext) {
    const gl = this.gl;
    if (!this.progs || ctx !== gl) return;
        // MapLibre leaves arbitrary state behind; the sim passes need plain overwrite rendering
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.STENCIL_TEST); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.CULL_FACE);
    gl.colorMask(true, true, true, true);
    const pr = this.params;
        // drawKey: display-only settings, plus pitch/bearing for the realistic looks (the view vector drives
        // Fresnel and glint). `changed` = anything that alters this frame's picture: the sim running, a new
        // grid/obstacles/bed, a reset, or a drawKey change.
    const view = !isRealLook(pr.look) ? '' : `${this.map.getPitch().toFixed(1)}|${this.map.getBearing().toFixed(1)}`;
    const drawKey = `${pr.minDepthM}|${pr.opacity}|${pr.showObstacles}|${pr.particles}|${pr.look}|${view}`;
    const changed = !pr.paused || !!this.pending || !!this.pendingObs || this.clearRequested || this.maskDirty || this.bedDirty || drawKey !== this.drawKey;
    this.drawKey = drawKey;
    try {
      if (this.pending) { this.applyPending(this.pending); this.pending = null; this.invalidateStats(); }
      if (!this.grid || !this.state) return;
      if (this.pendingObs) {
        if (this.pendingObs.grid === this.grid) this.setObstacles(this.pendingObs.data);
        this.pendingObs = null;
      }
      if (this.clearRequested) {
        for (const t of [this.state.a, this.state.b, ...(this.foam ? [this.foam.a, this.foam.b] : [])]) { t.bind(); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); }
        this.resetParticles();
        this.cmax = this.hmax = 0;
        this.clearRequested = false;
        this.invalidateStats();
      }
      if (this.maskDirty) this.updateMask();
      if (this.bedDirty) this.computeBed();
      const now = performance.now();
            // real seconds since the last frame, capped at 1/20 s so a stall (hidden tab, slow load) doesn't
            // demand a huge simulated budget in one go
      const frameDt = this.lastFrame ? Math.min((now - this.lastFrame) / 1000, 1 / 20) : 1 / 60;
      this.lastFrame = now;
      let simSeconds = 0;
      if (!this.params.paused) simSeconds = this.step(frameDt);
      this.reduceAndRead();
      if (this.params.particles) this.updateParticles(simSeconds);
      if (pr.look !== 'simple' && simSeconds > 0) this.updateFoam(simSeconds);  // every look but Simple draws foam
    } finally {
      gl.bindVertexArray(null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      // MapLibre picks draped tiles before prerender, so a change shows from the next frame on
            // Bumping the revision invalidates MapLibre's cached draped terrain tiles so renderToTerrainTile runs
            // again.
      if (changed) this.terrainTileRevision++;
      const redrape = changed && !!this.map.getTerrain();
            // Keep the render loop going while the sim runs, a grid is pending, a readback is outstanding (so
            // stats/CFL catch up even when paused) or terrain needs one more pass to show the change. Otherwise
            // MapLibre idles until something else (UI, camera) triggers a repaint.
      if (redrape || !pr.paused || this.pending || this.statsDirty) this.map.triggerRepaint();
    }
  }

    /** Normal 2D path: draw over the map with MapLibre's mercator -> clip matrix. */
  render(ctx: WebGLRenderingContext | WebGL2RenderingContext, opts: CustomRenderMethodInput) {
    this.draw(ctx, opts.defaultProjectionData.mainMatrix as ArrayLike<number>);
  }

  /** With 3D terrain on, MapLibre drapes the layer: draw it into each terrain tile instead of at sea level. */
  renderToTerrainTile(ctx: WebGL2RenderingContext, opts: CustomTerrainRenderInput) {
      // Called once per visible terrain tile with that tile's render target bound; the draw lands in the
      // tile texture, which MapLibre then drapes over the 3D terrain mesh. Only the matrix differs.
    const { z, x, y } = opts.tileID.canonical;
    const n = Math.pow(2, z), tx = x + (opts.tileID.wrap ?? 0) * n;
        // tile (tx, y) covers mercator [tx/n, (tx+1)/n] x [y/n, (y+1)/n]; map that to clip [-1, 1]^2:
        // clip x = 2n * mx - 2tx - 1, clip y = -(2n * my - 2y - 1) (mercator y points down). wrap = world copy.
    // mercator -> tile clip space, tile top at clip y = +1 (matches MapLibre's RTT ortho)
    const tileM = [2 * n, 0, 0, 0, 0, -2 * n, 0, 0, 0, 0, 1, 0, -2 * tx - 1, 2 * y + 1, 0, 1];
    this.draw(ctx, tileM);
  }

    /** Draw the water (and particles) with the given mercator -> clip matrix, into whatever framebuffer is bound. */
  private draw(ctx: WebGLRenderingContext | WebGL2RenderingContext, mercToClip: ArrayLike<number>) {
    const gl = this.gl;
    if (!this.progs || !this.grid || !this.state || !this.bed || ctx !== gl) return;
    const g = this.grid;
        // gridM maps the unit quad onto the grid's mercator rectangle. The product is formed in doubles (mul4):
        // at high zoom the matrix holds huge translations that cancel, which float32 can't do accurately.
    const gridM = [g.nx * g.cell, 0, 0, 0, 0, g.ny * g.cell, 0, 0, 0, 0, 1, 0, g.x0, g.y0, 0, 1];
    const m = mul4(mercToClip, gridM);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.STENCIL_TEST); gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
        // premultiplied-alpha "over", MapLibre's convention
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(this.quadVao);

    const pr = this.params;
    const maskTex = this.maskTex ?? this.dummyMask;
    if (pr.look === 'simple') {
      this.bindCell(this.progs.water, this.state.read.tex).tex('u_mask', 2, maskTex).m4('u_matrix', m).f2('u_gridSize', g.nx, g.ny)
        .f('u_minDepth', pr.minDepthM).f('u_opacity', pr.opacity).f('u_showObs', pr.showObstacles ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (isRealLook(pr.look)) {
      const { sigma, body } = LOOKS[pr.look];
      const b = (this.map.getBearing() * Math.PI) / 180, t = (this.map.getPitch() * Math.PI) / 180;
      const prog = this.bindCell(this.progs.waterReal, this.state.read.tex).m4('u_matrix', m).f2('u_gridSize', g.nx, g.ny)
        .f('u_minDepth', pr.minDepthM).f('u_showObs', pr.showObstacles ? 1 : 0).f('u_dx', g.dx).f('u_slopeGain', 6)
                // unit vector ground -> camera in (east, north, up): tilted by pitch t, away from the bearing b
                // (at bearing 0 the camera sits south of its target, looking north)
        .f3('u_view', -Math.sin(b) * Math.sin(t), -Math.cos(b) * Math.sin(t), Math.cos(t))
        .f3('u_sun', ...SUN).f3('u_sigma', ...sigma).f3('u_body', ...body).f3('u_sky', ...SKY)
        .tex('u_foam', 2, this.foam!.read.tex).tex('u_mask', 3, maskTex).f('u_time', (performance.now() - this.t0) / 1000)
                // ripple pattern anchored to world cells (wrapped at 4096 for float precision); wavelength
                // max(1 m, 2 cells)
        .f2('u_cellOrigin', mod(g.x0 / g.cell, 4096), mod(g.y0 / g.cell, 4096)).f('u_rippleCells', Math.max(1, 2 * g.dx) / g.dx);
      // pass 0 multiplies the map by the water's transmittance; pass 1 adds scattered and reflected light
            // Pass 0 blend: rgb = src * 0 + dst * src.rgb (a per-channel multiply: ZERO, SRC_COLOR), alpha =
            // dst (ZERO, ONE) so the framebuffer's alpha isn't disturbed. Pass 1: ordinary premultiplied over.
      gl.blendFuncSeparate(gl.ZERO, gl.SRC_COLOR, gl.ZERO, gl.ONE);
      prog.f('u_pass', 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      prog.f('u_pass', 1);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else {
      // artistic looks: one premultiplied-alpha pass, no multiply pass (they don't model light through the water)
      this.bindCell(this.stylized[pr.look], this.state.read.tex).m4('u_matrix', m).f2('u_gridSize', g.nx, g.ny)
        .f('u_minDepth', pr.minDepthM).f('u_opacity', pr.opacity).f('u_showObs', pr.showObstacles ? 1 : 0).f('u_dx', g.dx)
        .tex('u_foam', 2, this.foam!.read.tex).tex('u_mask', 3, maskTex).f2('u_cellOrigin', mod(g.x0 / g.cell, 4096), mod(g.y0 / g.cell, 4096))
        .f('u_bandStep', CONTOUR_BAND_M);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    if (this.params.particles && this.particles) {
      // streaks are sized in pixels, so they need the current viewport (screen or terrain tile).
      // u_density dims them when the 65k particles crowd into a small wet area (full brightness from 4 wet
      // cells per particle, never below 0.12).
      const vp = gl.getParameter(gl.VIEWPORT) as Int32Array;
      this.bindCell(this.progs.pdraw, this.state.read.tex).tex('u_particles', 2, this.particles.read.tex).f2('u_gridSize', g.nx, g.ny).m4('u_matrix', m)
        .f2('u_viewport', vp[2], vp[3]).f('u_dpr', devicePixelRatio).f('u_maxAge', PARTICLE_MAX_AGE)
        .f('u_minDepth', this.params.minDepthM).f('u_density', Math.min(1, Math.max(0.12, (this.stats.wetCells ?? 0) / (4 * PARTICLE_TEX * PARTICLE_TEX))));
      gl.bindVertexArray(this.emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, PARTICLE_TEX * PARTICLE_TEX * 6);
    }
    gl.bindVertexArray(null);
  }

  get demZoomLevel() { return this.demZoom; }
}

