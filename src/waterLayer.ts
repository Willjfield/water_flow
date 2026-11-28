import { MercatorCoordinate, type CustomLayerInterface, type CustomRenderMethodInput, type CustomTerrainRenderInput, type LngLat, type Map as MlMap } from 'maplibre-gl';
import { type GL, PingPong, Program, Target, createTexture, mul4 } from './gl';
import { type Grid, computeGrid, gridStillValid, tileInCells } from './grid';
import { type DemSampler, type DemTile, demSampler, loadDem } from './elevation';
import { type ObstacleRaster, type ObstacleSource, rasterizeObstacles } from './obstacles';
import { MAX_CUT_M } from './channels';
import * as S from './shaders';

export type Mode = 'rain' | 'pour' | 'box';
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
/** Non-negative modulo (JS % keeps the sign of the dividend). */
const mod = (a: number, n: number) => ((a % n) + n) % n;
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
/** Courant number: each substep moves the fastest wave at most 0.6 cells. */
const CFL = 0.6;
/** Substep cap per frame; when the CFL limit needs more, the sim runs slower than Sim speed (shown in the stats). */
const MAX_SUBSTEPS = 48;
/** Particle state texture side: 256 x 256 = 65,536 tracer particles. */
const PARTICLE_TEX = 256;
/** Particle lifetime in frames. */
const PARTICLE_MAX_AGE = 240;
/** Depth of each colour band in the Contour look, metres. */
const CONTOUR_BAND_M = 0.25;
/** Foam is kept in any wet cell, independent of the Show depth display cutoff. */
const FOAM_MIN_DEPTH_M = 0.001;

/**
 * MapLibre custom layer that owns the GPU simulation and draws it.
 *
 * Grid lifecycle: on load and after the map stops moving, `rebuild()` computes a grid for the view and loads DEM tiles
 * and obstacles asynchronously; the result is parked in `pending` and applied on the next `prerender`, where the GL
 * context is ours to use. Everything GPU-side happens in `prerender` (simulation) and `draw` (display); GL state is
 * shared with MapLibre, so every pass sets the state it needs and the VAO/framebuffer bindings are reset afterwards.
 */
export class WaterLayer implements CustomLayerInterface {
  readonly id = 'water-sim';
  readonly type = 'custom' as const;
  readonly renderingMode = '2d' as const;
  /** bumped every drawn frame so MapLibre re-drapes the water onto 3D terrain */
  terrainTileRevision = 0;
  /** Display settings of the last frame; a change means the draped terrain tiles must be redrawn even when paused. */
  private drawKey = '';

  private map!: MlMap;
  private gl!: GL;
  // water: Simple look; waterReal: the two-pass Clear/Muddy looks
  private progs!: Record<'dem' | 'bed' | 'flux' | 'depth' | 'reduce' | 'resample' | 'pupdate' | 'pdraw' | 'water' | 'waterReal' | 'foam', Program>;
  /** one single-pass program per artistic look */
  private stylized!: Record<StyleLook, Program>;
  /** full-screen triangle for the per-cell simulation passes */
  private triVao!: WebGLVertexArrayObject;
  /** unit quad (0..1) for DEM tiles and the grid-covering water draw */
  private quadVao!: WebGLVertexArrayObject;
  /** no attributes: particles are generated from gl_VertexID */
  private emptyVao!: WebGLVertexArrayObject;
  private buffers: WebGLBuffer[] = [];

  private grid: Grid | null = null;
  private demZoom = 0;
  /** depth + face fluxes (see shaders.ts for the channel packing) */
  private state: PingPong | null = null;
  /** raw elevation, R32F */
  private dem: Target | null = null;
  /** DEM + override + obstacles, recomputed when an input changes */
  private bed: Target | null = null;
  /** obstacle raster (RGBA8) and bed override (R32F); the dummies stand in when there is none */
  private obsTex: WebGLTexture | null = null;
  private dummyObs!: WebGLTexture;
  private ovTex: WebGLTexture | null = null;
  private dummyOv!: WebGLTexture;
  private sampler: DemPromise = Promise.resolve(null);
  /** reduction pyramid, each level 1/4 the size of the previous, ending at 1 x 1 */
  private reduce: Target[] = [];
  private particles: PingPong | null = null;
  private foam: PingPong | null = null;
  private readonly t0 = performance.now();
  /** async stats readback: readPixels into a pixel-pack buffer, fence, read it once the fence signals */
  private pbo!: WebGLBuffer;
  private fence: WebGLSync | null = null;
  private readback = new Float32Array(4);

  private pending: PendingGrid | null = null;
  private pendingObs: { grid: Grid; data: ObstacleRaster | null } | null = null;
  private bedDirty = false;
  private clearRequested = false;
  /** Stats no longer describe the water state; keep drawing (even when paused) until a fresh readback lands. */
  private statsDirty = false;
  /** generation counters: async loads whose generation is stale are dropped */
  private gen = 0;
  private obsGen = 0;
  private lastFrame = 0;
  /** max wave speed (m/s) and max depth (m) from the latest readback, used for the CFL limit */
  private cmax = 0;
  private hmax = 0;
  /** last substep length, so dt can only grow gradually */
  private dtPrev = 0;
  private seed = 0;
  private moveTimer: number | undefined;

  pourAt: LngLat | null = null;
  /** opposite corners of the box that pours in 'box' mode */
  pourBox: [LngLat, LngLat] | null = null;
  obstacleSource: ObstacleSource | null = null;
  stats: SimStats = { status: 'starting', obstacles: 'off', substeps: 0, dt: 0, speed: 0, maxDepth: 0, volume: 0, wetCells: 0, simTime: 0 };
  onStats?: (s: SimStats) => void;
  onError?: (msg: string) => void;

  constructor(public params: SimParams, private resolveObstacleSource: (g: Grid) => Promise<ObstacleSource | null>) {}

  onAdd(map: MlMap, gl: WebGLRenderingContext | WebGL2RenderingContext) {
    this.map = map;
    if (!(gl instanceof WebGL2RenderingContext)) throw new Error('WebGL2 required');
    this.gl = gl;
    if (!gl.getExtension('EXT_color_buffer_float')) {
      this.onError?.('This GPU/browser lacks EXT_color_buffer_float (float render targets); the simulation cannot run.');
      return;
    }
    // everything is compiled up front so a look switch never stalls on shader compilation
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
    this.triVao = vao([-1, -1, 3, -1, -1, 3]);
    this.quadVao = vao([0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1]);
    this.emptyVao = gl.createVertexArray()!;
    // neutral obstacle texel: not blocked, dz = 0 (G = 128), background roughness (B = 0)
    this.dummyObs = createTexture(gl, 1, 1, { internal: gl.RGBA8, format: gl.RGBA, type: gl.UNSIGNED_BYTE, data: new Uint8Array([0, 128, 0, 255]) });
    // 1e9 = NO_OVERRIDE: the bed keeps the DEM
    this.dummyOv = createTexture(gl, 1, 1, { internal: gl.R32F, format: gl.RED, type: gl.FLOAT, data: new Float32Array([1e9]) });
    // one RGBA32F texel: the 1 x 1 top of the reduction pyramid
    this.pbo = gl.createBuffer()!;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, 16, gl.STREAM_READ);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    // every particle starts older than the max age, so the first update respawns them all at random cells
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
    gl.deleteTexture(this.dummyObs);
    gl.deleteTexture(this.dummyOv);
    Object.values(this.progs ?? {}).forEach((p) => p.dispose());
    Object.values(this.stylized ?? {}).forEach((p) => p.dispose());
    this.buffers.forEach((b) => gl.deleteBuffer(b));
    gl.deleteBuffer(this.pbo);
  }

  /** Debounced: rebuild only when the view has left the grid or the cell size changed (or Keep water is off). */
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
      // obstacles wait for a CPU elevation sampler built from the same DEM tiles (for the bridge/channel override)
      const demP = loadDem(grid);
      const sampler: DemPromise = demP.then((d) => {
        const s = demSampler(d.tiles);
        return s ? { sampler: s, zoom: d.zoom } : null;
      }).catch(() => null);
      const [dem, obs] = await Promise.all([demP, this.loadObstacles(grid, sampler)]);
      if (gen !== this.gen) return;  // a newer rebuild started meanwhile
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
    this.map.triggerRepaint();
  }

  markBedDirty() {
    this.bedDirty = true;
    this.map.triggerRepaint();
  }

  private setStatus(s: string) {
    this.stats.status = s;
    this.onStats?.(this.stats);
  }

  // ---------------------------------------------------------------- GPU passes

  private fullscreen(target: Target) {
    target.bind();
    this.gl.bindVertexArray(this.triVao);
    this.gl.drawArrays(this.gl.TRIANGLES, 0, 3);
  }

  /** Build the GPU resources for a freshly loaded grid; runs inside prerender. */
  private applyPending(p: PendingGrid) {
    const gl = this.gl;
    const g = p.grid;

    // 1. rasterise the DEM tiles into an R32F elevation texture

    const dem = new Target(gl, g.nx, g.ny, createTexture(gl, g.nx, g.ny, { internal: gl.R32F, format: gl.RED, type: gl.FLOAT }));
    dem.bind();
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const tileTex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tileTex);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    // upload the exact Terrarium bytes: these unpack flags are global GL state, and flipping, premultiplying or
    // colour-converting would corrupt the encoded elevations
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    const prog = this.progs.dem.use().i('u_tile', 0).f2('u_gridSize', g.nx, g.ny);
    gl.bindVertexArray(this.quadVao);
    for (const t of p.dem) {
      gl.bindTexture(gl.TEXTURE_2D, tileTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, t.image);
      const r = tileInCells(g, t.req), s = tileInCells(g, t.src);
      prog.f2('u_origin', r.ox, r.oy).f('u_extent', r.size).f2('u_srcOrigin', s.ox, s.oy).f('u_srcExtent', s.size);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.BROWSER_DEFAULT_WEBGL);
    gl.deleteTexture(tileTex);

    // 2. new water state: resampled from the old grid (Keep water on move) or dry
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
    // 3. foam (starts clean), bed (computed later in prerender via setObstacles -> bedDirty), reduction pyramid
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
    this.reduce = [];
    for (let w = g.nx, h = g.ny; ;) {
      w = Math.ceil(w / 4); h = Math.ceil(h / 4);
      this.reduce.push(new Target(gl, w, h));
      if (w === 1 && h === 1) break;
    }
    this.resetParticles();
    this.stats.grid = { nx: g.nx, ny: g.ny, dx: g.dx, demZoom: p.demZoom };
  }

  private setObstacles(r: ObstacleRaster | null) {
    const gl = this.gl, g = this.grid!;
    if (this.obsTex) gl.deleteTexture(this.obsTex);
    if (this.ovTex) gl.deleteTexture(this.ovTex);
    this.obsTex = r ? createTexture(gl, g.nx, g.ny, { internal: gl.RGBA8, format: gl.RGBA, type: gl.UNSIGNED_BYTE, data: r.data }) : null;
    const ov = r?.bedOverride?.bed;
    this.ovTex = ov ? createTexture(gl, g.nx, g.ny, { internal: gl.R32F, format: gl.RED, type: gl.FLOAT, data: ov }) : null;
    this.bedDirty = true;
  }

  private computeBed() {
    this.progs.bed.use().tex('u_dem', 0, this.dem!.tex).tex('u_obs', 1, this.obsTex ?? this.dummyObs)
      .tex('u_ov', 2, this.ovTex ?? this.dummyOv)
      .f('u_useObs', this.obsTex ? 1 : 0).f('u_useOv', this.ovTex && this.params.openBridges ? 1 : 0).f('u_maxCut', MAX_CUT_M).f('u_baseN', this.params.manningN);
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

  /** Use `p` with the state on unit 0, the bed on unit 1 and the grid size: the CELL_HELPERS inputs. */
  private bindCell(p: Program, stateTex: WebGLTexture) {
    const g = this.grid!;
    return p.use().tex('u_state', 0, stateTex).tex('u_bed', 1, this.bed!.tex).i2('u_size', g.nx, g.ny);
  }

  /**
   * Advance the simulation by this frame's share of simulated time (frameDt * Sim speed), split into equal substeps
   * of at most the CFL limit. Returns the simulated seconds actually covered.
   */
  private step(frameDt: number) {
    const g = this.grid!, st = this.state!, p = this.params;
    const budget = frameDt * p.simSpeed;
    // CFL from the (slightly lagged) GPU reduction, floored so freshly poured water can't outrun it.
    // The readback describes the state at least a frame ago, so the depth is given 50% headroom (hmax * 1.5) and a
    // 0.3 m floor (wave speed ~1.7 m/s), which keeps dt sane on the first frames of a pour onto dry ground.
    const c = Math.max(this.cmax, Math.sqrt(G * Math.max(this.hmax * 1.5, 0.3)));
    let dtCfl = (CFL * g.dx) / c;
    // dt may shrink at once but grow by at most 25% per frame, so a stale or optimistic readback can't jump it
    if (this.dtPrev > 0) dtCfl = Math.min(dtCfl, this.dtPrev * 1.25);
    let n = Math.max(1, Math.ceil(budget / dtCfl));
    let dt = budget / n;
    // too many substeps: run the cap at the CFL limit and fall behind the requested speed instead of going unstable
    if (n > MAX_SUBSTEPS) { n = MAX_SUBSTEPS; dt = dtCfl; }
    this.dtPrev = dt;

    // inputs in SI units: mm/h and mm/s -> m/s; pour/box positions in grid cells

    const rain = p.mode === 'rain' ? p.rainMmPerHr / 1000 / 3600 : 0;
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
    // each substep: momentum (FLUX_FS) then continuity (DEPTH_FS), each reading `read` and writing `write`, then
    // swapping so the next pass reads what was just written
    for (let i = 0; i < n; i++) {
      this.bindCell(this.progs.flux, st.read.tex).f('u_dt', dt).f('u_dx', g.dx).f('u_theta', 0.8).f('u_vmax', 15);
      this.fullscreen(st.write);
      st.swap();
      this.bindCell(this.progs.depth, st.read.tex).f('u_dt', dt).f('u_dx', g.dx).f('u_rain', rain)
        .f4('u_pour', ...pour).f4('u_box', ...box).f('u_boxRate', boxRate).f('u_infil', p.infilMmPerHr / 1000 / 3600).f('u_seaSink', p.seaSink ? 1 : 0);
      this.fullscreen(st.write);
      st.swap();
    }
    this.stats.substeps = n;
    this.stats.dt = dt;
    this.stats.speed = (n * dt) / frameDt;
    this.stats.simTime += n * dt;
    return n * dt;
  }

  /** Drop an in-flight readback (it describes a state that no longer exists) and keep repainting until a new one lands. */
  private invalidateStats() {
    if (this.fence) { this.gl.deleteSync(this.fence); this.fence = null; }
    this.statsDirty = true;
  }

  /**
   * Non-blocking GPU -> CPU stats. Alternates between two phases so the CPU never waits on the GPU:
   * with no readback in flight, run the reduction pyramid, readPixels its 1 x 1 result into the PBO (asynchronous
   * when a pack buffer is bound) and insert a fence; on later frames, poll the fence and only once it has signalled
   * copy the 16 bytes out of the PBO. The CFL inputs therefore lag the state by a frame or more.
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
      // a NaN/Inf (numerical blow-up) would poison the CFL limit, so keep the previous values
      if (Number.isFinite(cmax)) { this.cmax = cmax; this.hmax = hmax; }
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

  private updateParticles(simSeconds: number) {
    const g = this.grid!, p = this.particles!;
    this.bindCell(this.progs.pupdate, this.state!.read.tex).tex('u_particles', 2, p.read.tex)
      // particles only travel in water at least 5 mm deep, whatever the display cutoff
      .f('u_advect', simSeconds / g.dx).f('u_minDepth', Math.max(this.params.minDepthM, 0.005))
      .f('u_seed', (this.seed = (this.seed + 1) % 1000)).f('u_maxAge', PARTICLE_MAX_AGE);
    this.fullscreen(p.write);
    p.swap();
  }

  private updateFoam(simSeconds: number) {
    const g = this.grid!, f = this.foam!;
    this.bindCell(this.progs.foam, this.state!.read.tex).tex('u_foam', 2, f.read.tex)
      .f('u_dt', simSeconds).f('u_dx', g.dx).f('u_minDepth', FOAM_MIN_DEPTH_M);
    this.fullscreen(f.write);
    f.swap();
  }

  /**
   * Runs once per map frame before any layer draws. Pipeline order:
   *   apply a pending grid -> apply pending obstacles -> clear on reset -> recompute the bed if dirty ->
   *   simulation substeps -> stats reduction/readback -> particle advection -> foam update.
   * Then decides whether another frame is needed: always while running, and when paused only until a change has been
   * re-draped onto terrain or fresh stats have arrived.
   */
  prerender(ctx: WebGLRenderingContext | WebGL2RenderingContext) {
    const gl = this.gl;
    if (!this.progs || ctx !== gl) return;
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.STENCIL_TEST); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.CULL_FACE);
    gl.colorMask(true, true, true, true);
    const pr = this.params;
    // change detection for the draped (terrain) path: anything that alters the drawn image while paused, including
    // the camera angle for the realistic looks (their Fresnel and glint depend on it)
    const view = !isRealLook(pr.look) ? '' : `${this.map.getPitch().toFixed(1)}|${this.map.getBearing().toFixed(1)}`;
    const drawKey = `${pr.minDepthM}|${pr.opacity}|${pr.showObstacles}|${pr.particles}|${pr.look}|${view}`;
    const changed = !pr.paused || !!this.pending || !!this.pendingObs || this.clearRequested || this.bedDirty || drawKey !== this.drawKey;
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
      if (this.bedDirty) this.computeBed();
      const now = performance.now();
      // real frame time, capped at 50 ms so a stalled tab doesn't ask for a huge jump in simulated time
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
      // (it caches each terrain tile's render-to-texture result and redraws it only when this revision changes)
      if (changed) this.terrainTileRevision++;
      const redrape = changed && !!this.map.getTerrain();
      if (redrape || !pr.paused || this.pending || this.statsDirty) this.map.triggerRepaint();
    }
  }

  /** Flat map (no terrain): draw straight to the screen with the map's mercator -> clip matrix. */
  render(ctx: WebGLRenderingContext | WebGL2RenderingContext, opts: CustomRenderMethodInput) {
    this.draw(ctx, opts.defaultProjectionData.mainMatrix as ArrayLike<number>);
  }

  /** With 3D terrain on, MapLibre drapes the layer: draw it into each terrain tile instead of at sea level. */
  renderToTerrainTile(ctx: WebGL2RenderingContext, opts: CustomTerrainRenderInput) {
    const { z, x, y } = opts.tileID.canonical;
    const n = Math.pow(2, z), tx = x + (opts.tileID.wrap ?? 0) * n;
    // mercator -> tile clip space, tile top at clip y = +1 (matches MapLibre's RTT ortho)
    const tileM = [2 * n, 0, 0, 0, 0, -2 * n, 0, 0, 0, 0, 1, 0, -2 * tx - 1, 2 * y + 1, 0, 1];
    this.draw(ctx, tileM);
  }

  /** Draw water (+ particles) with `mercToClip`, either the screen's matrix or a terrain tile's. */
  private draw(ctx: WebGLRenderingContext | WebGL2RenderingContext, mercToClip: ArrayLike<number>) {
    const gl = this.gl;
    if (!this.progs || !this.grid || !this.state || !this.bed || ctx !== gl) return;
    const g = this.grid;
    // grid units (0..1 over the grid) -> mercator; composed in doubles so the matrix stays precise at high zoom
    const gridM = [g.nx * g.cell, 0, 0, 0, 0, g.ny * g.cell, 0, 0, 0, 0, 1, 0, g.x0, g.y0, 0, 1];
    const m = mul4(mercToClip, gridM);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.STENCIL_TEST); gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    // all colour output is premultiplied alpha
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(this.quadVao);

    const pr = this.params;
    if (pr.look === 'simple') {
      this.bindCell(this.progs.water, this.state.read.tex).m4('u_matrix', m).f2('u_gridSize', g.nx, g.ny)
        .f('u_minDepth', pr.minDepthM).f('u_opacity', pr.opacity).f('u_showObs', pr.showObstacles ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    } else if (isRealLook(pr.look)) {
      const { sigma, body } = LOOKS[pr.look];
      // u_view: unit vector from the ground towards the camera in (east, north, up), from bearing and pitch
      const b = (this.map.getBearing() * Math.PI) / 180, t = (this.map.getPitch() * Math.PI) / 180;
      const prog = this.bindCell(this.progs.waterReal, this.state.read.tex).m4('u_matrix', m).f2('u_gridSize', g.nx, g.ny)
        .f('u_minDepth', pr.minDepthM).f('u_showObs', pr.showObstacles ? 1 : 0).f('u_dx', g.dx).f('u_slopeGain', 6)
        .f3('u_view', -Math.sin(b) * Math.sin(t), -Math.cos(b) * Math.sin(t), Math.cos(t))
        .f3('u_sun', ...SUN).f3('u_sigma', ...sigma).f3('u_body', ...body).f3('u_sky', ...SKY)
        .tex('u_foam', 2, this.foam!.read.tex).f('u_time', (performance.now() - this.t0) / 1000)
        .f2('u_cellOrigin', mod(g.x0 / g.cell, 4096), mod(g.y0 / g.cell, 4096)).f('u_rippleCells', Math.max(1, 2 * g.dx) / g.dx);
      // pass 0 multiplies the map by the water's transmittance; pass 1 adds scattered and reflected light
      // (ZERO, SRC_COLOR): dst.rgb = dst.rgb * src.rgb; (ZERO, ONE) keeps the framebuffer's alpha untouched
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
        .tex('u_foam', 2, this.foam!.read.tex).f2('u_cellOrigin', mod(g.x0 / g.cell, 4096), mod(g.y0 / g.cell, 4096))
        .f('u_bandStep', CONTOUR_BAND_M);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    if (this.params.particles && this.particles) {
      const vp = gl.getParameter(gl.VIEWPORT) as Int32Array;
      this.bindCell(this.progs.pdraw, this.state.read.tex).tex('u_particles', 2, this.particles.read.tex).f2('u_gridSize', g.nx, g.ny).m4('u_matrix', m)
        .f2('u_viewport', vp[2], vp[3]).f('u_dpr', devicePixelRatio).f('u_maxAge', PARTICLE_MAX_AGE)
        // dim streaks when there are fewer than ~4 wet cells per particle, so a small puddle isn't solid white
        .f('u_minDepth', this.params.minDepthM).f('u_density', Math.min(1, Math.max(0.12, (this.stats.wetCells ?? 0) / (4 * PARTICLE_TEX * PARTICLE_TEX))));
      gl.bindVertexArray(this.emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, PARTICLE_TEX * PARTICLE_TEX * 6);
    }
    gl.bindVertexArray(null);
  }

  get demZoomLevel() { return this.demZoom; }
}

