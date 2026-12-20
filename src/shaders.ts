// GLSL ES 3.00 sources. Grid convention: texel (i, j) is cell column i, row j,
// rows increase southward (mercator y). Face fluxes are stored per cell:
// state.g = qx through the cell's east face (+ = eastward),
// state.b = qy through the cell's south face (+ = southward). Units m^2/s.
//
// ---------------------------------------------------------------- pipeline overview
// The water is modelled with the 2D shallow-water equations in "local inertial" form
// (Bates et al. 2010, de Almeida et al. 2012): per cell we keep a depth h and per face a
// unit-width discharge q (m^2/s = depth * velocity). Every simulation pass is a full-screen
// fragment shader that writes one texel per grid cell; the CPU side (waterLayer.ts)
// ping-pongs between two copies of each texture because a WebGL draw can't read the
// texture it is writing to.
//
//   DEM_VS/DEM_FS   once per grid:   Terrarium tiles -> R32F elevation (metres)
//   BED_FS          on change:       elevation + obstacle raster + bridge override -> bed
//   FLUX_FS         every substep:   momentum: new face discharges from the old depths
//   DEPTH_FS        every substep:   continuity: new depths from those new discharges,
//                                    plus rain / pour / box sources and sinks
//   REDUCE_FS       every frame:     4x4 pyramid down to 1x1 -> max wave speed (CFL) + stats
//   RESAMPLE_FS     on pan/zoom:     carry the water state onto the next grid
//   PARTICLE_UPDATE_FS, FOAM_FS      per frame: cosmetic tracers, advected by the flow
//   WATER_VS + WATER_FS / WATER_REAL_FS, PARTICLE_VS/FS   drawing over the map
//
// Texture channel packing (all RGBA32F unless noted):
//   state = (h depth m, qx east-face discharge, qy south-face discharge, unused)
//   bed   = (effective bed z m, blocked 0/1, Manning n s/m^(1/3), raw DEM z m)
//           "effective" = DEM after the bridge/channel override and the obstacle dz
//   foam  = R16F foam amount 0..1 (linear-filtered for semi-Lagrangian lookups)
//   particles = (x, y in cells, age in frames, last speed m/s)
//
// Because q lives on faces and h at centres (a staggered "C-grid"), the flux pass only
// needs neighbouring depths and the depth pass only needs neighbouring fluxes, which is
// what makes each half a simple, independent per-texel computation.

// Common preamble. highp everywhere: depths of millimetres sit on bed elevations of
// hundreds of metres, and mediump (fp16) would lose the water surface entirely.
const HEAD = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;

// The triangle (-1,-1), (3,-1), (-1,3) covers the whole viewport with no diagonal seam; with the
// viewport set to the target size, gl_FragCoord.xy = (i + 0.5, j + 0.5) for cell (i, j).
/** Full-screen triangle; fragment shaders work in cell space via gl_FragCoord. */
export const FULLSCREEN_VS = `${HEAD}
layout(location = 0) in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

// Shared by every shader that reads the simulation: texelFetch (exact integer addressing, no
// filtering; RGBA32F isn't filterable without an extension anyway) of state and bed.
const CELL_HELPERS = /* glsl */ `
uniform sampler2D u_state;
uniform sampler2D u_bed;
uniform ivec2 u_size;
const float G = 9.81;
bool inside(ivec2 c) { return c.x >= 0 && c.y >= 0 && c.x < u_size.x && c.y < u_size.y; }  // cell inside the grid?
vec4 S(ivec2 c) { return texelFetch(u_state, c, 0); }
vec4 B(ivec2 c) { return texelFetch(u_bed, c, 0); }
// cell-centred velocity: average of the fluxes on both faces of each axis, over depth s.r
// (west face of c = east face of c-1, north face of c = south face of c-1; at the grid edge the
// cell's own face is reused). Callers must make sure s.r isn't ~0.
vec2 cellVel(ivec2 c, vec4 s) {
  float qW = inside(c - ivec2(1, 0)) ? S(c - ivec2(1, 0)).g : s.g;
  float qN = inside(c - ivec2(0, 1)) ? S(c - ivec2(0, 1)).b : s.b;
  return 0.5 * vec2(qW + s.g, qN + s.b) / s.r;
}
`;

// User-drawn drainage mask (R8): bit 0 (1) = culvert conduit, bit 1 (2) = drain sink.
// Clamping to textureSize - 1 keeps the 1x1 dummyMask (value 0) valid when no features are drawn.
const MASK_HELPER = /* glsl */ `
uniform sampler2D u_mask;
int maskAt(ivec2 c) { return int(round(texelFetch(u_mask, min(c, textureSize(u_mask, 0) - 1), 0).r * 255.0)); }
`;

// DEM_VS/DEM_FS: one unit quad per *requested* DEM tile, positioned at that tile's extent in
// grid cells so the rasteriser touches exactly the cells it covers. If the requested tile was
// missing, the image bound is an ancestor tile ("overzoom"): the fragment shader maps each
// cell into the ancestor's pixel space via u_srcOrigin/u_srcExtent, so only the matching
// sub-square of the parent is stretched over the requested extent.
/** Draws one Terrarium tile (possibly an overzoomed parent) into the R32F elevation target. */
export const DEM_VS = `${HEAD}
layout(location = 0) in vec2 a_pos;
uniform vec2 u_origin;   // requested tile origin in cells
uniform float u_extent;  // requested tile size in cells
uniform vec2 u_gridSize;
void main() {
  vec2 cell = u_origin + a_pos * u_extent;
    // cells -> clip space of the grid-sized render target
  gl_Position = vec4(cell / u_gridSize * 2.0 - 1.0, 0.0, 1.0);
}
`;

export const DEM_FS = `${HEAD}
uniform sampler2D u_tile;
uniform vec2 u_srcOrigin;  // origin of the tile actually fetched, in cells
uniform float u_srcExtent;
out vec4 o;
float dec(ivec2 p, ivec2 n) {
  // Terrarium encoding: elevation = R*256 + G + B/256 - 32768 metres (bytes 0..255), i.e.
  // ~4 mm resolution over -32768..+32767 m. Reads are clamped to the tile, so each tile is
  // sampled on its own (no cross-tile filtering; edges just repeat the border texel).
  vec3 c = texelFetch(u_tile, clamp(p, ivec2(0), n - 1), 0).rgb * 255.0;
  return c.r * 256.0 + c.g + c.b / 256.0 - 32768.0;
}
void main() {
  ivec2 n = textureSize(u_tile, 0);
    // position in source-tile pixels; -0.5 because texel centres sit at +0.5
    // Interpolate *decoded* heights manually: hardware filtering of the encoded bytes would mix the
    // high and low bytes across carries (e.g. 255 -> 0 in G) and produce wild spikes.
  vec2 tp = (gl_FragCoord.xy - u_srcOrigin) / u_srcExtent * vec2(n) - 0.5;
  ivec2 i = ivec2(floor(tp));
  vec2 f = tp - floor(tp);
  float e = mix(mix(dec(i, n), dec(i + ivec2(1, 0), n), f.x),
                mix(dec(i + ivec2(0, 1), n), dec(i + ivec2(1, 1), n), f.x), f.y);
  o = vec4(e, 0.0, 0.0, 1.0);
}
`;

/** bed = (effective bed z, blocked, manning n, raw DEM) */
// Recomputed only when its inputs change (new grid, obstacles, Manning slider, Open bridges).
// u_obs is the RGBA8 obstacle raster from obstacles.ts (see rasterizeObstacles):
//   R >= 128 -> blocked (walls, buildings), G = 128 + dz / 0.05 m, B = Manning n * 1000 (0 = use u_baseN).
// u_ov is the absolute bed override from channels.ts (bridge decks removed, channels burned);
// NO_OVERRIDE (1e9) where the DEM is kept. The override can only lower the DEM, and never by more
// than u_maxCut (MAX_CUT_M), which protects against misdirected waterways and DEM voids.
export const BED_FS = `${HEAD}
uniform sampler2D u_dem;
uniform sampler2D u_obs;
uniform sampler2D u_ov;  // absolute bed override (bridge breaching); huge = none
${MASK_HELPER}
uniform float u_useObs;
uniform float u_useOv;
uniform float u_maxCut;
uniform float u_culvertCut;
uniform float u_baseN;
out vec4 o;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  float dem = texelFetch(u_dem, c, 0).r;
  float base = u_useOv > 0.5 ? max(min(dem, texelFetch(u_ov, c, 0).r), dem - u_maxCut) : dem;
    // texelFetch returns 0..1 for UNORM textures; *255 recovers the byte values
  vec4 ob = texelFetch(u_obs, c, 0) * 255.0;
  float blocked = u_useObs * step(127.5, ob.r);
    // the background byte 128 means dz = 0; the range is about +/-6.4 m in 5 cm steps
  float dz = u_useObs * (ob.g - 128.0) * 0.05;
  float n = (u_useObs > 0.5 && ob.b > 0.5) ? ob.b / 1000.0 : u_baseN;
  if ((maskAt(c) & 1) != 0) {
    base = max(base - u_culvertCut, dem - u_maxCut);
    blocked = 0.0;
    dz = min(dz, 0.0);
  }
  o = vec4(base + dz, blocked, n, dem);
    // .a keeps the raw DEM: the sea sink tests it (so burned channels don't count as sea) and the
    // obstacle overlay shows .r - .a, i.e. how much the obstacles/override moved the bed.
}
`;

/** Local-inertial momentum update (Bates 2010 / de Almeida 2012 q-centred scheme). */
// Role: first half of every substep. Reads the current state + bed, writes the same depths with
// new face discharges qx (east face) and qy (south face). One fragment = one cell = its two faces.
//
// Physics. The 1D momentum equation along x, with the convective term dropped (the "local
// inertial" approximation, good for the slowly varying, mostly subcritical flows of floods):
//     dq/dt = -g h_f d(eta)/dx - g n^2 q |q| / h_f^(7/3)
// where eta = h + z is the water surface elevation, h_f the flow depth at the face and the last
// term is Manning bed friction. Discretised per face between cells 0 and 1:
//
//     q_new = [ qa - g h_f dt (eta1 - eta0) / dx ] / [ 1 + g dt n^2 |q| / h_f^(7/3) ]
//     qa    = theta q + (1 - theta)/2 (q_up + q_down)          (de Almeida's q-centred average)
//
//  * Friction is semi-implicit: |q| is taken from the old step but the q it multiplies is the new
//    one, which moves it into the denominator. This stays stable when h_f -> 0 (an explicit
//    friction term would explode there) and can only slow the flow, never reverse it.
//  * theta = 1 is Bates' original scheme; theta < 1 (0.8 is passed in) blends in the two
//    neighbouring faces along the same axis, a small diffusion that damps the checkerboard
//    oscillations the pure scheme develops in shallow, low-friction water.
//  * h_f = max(eta0, eta1) - max(z0, z1): the depth of water that can actually cross the face,
//    i.e. above the higher of the two bed levels. This handles wetting/drying and flow over
//    steps/walls without special cases.
//  * Stability is by the CFL condition dt <= CFL * dx / (sqrt(g h) + |u|), chosen on the CPU from
//    REDUCE_FS's maximum wave speed. The two clamps below are safety nets on top of that.
export const FLUX_FS = `${HEAD}
${CELL_HELPERS}
uniform float u_dt;
uniform float u_dx;
uniform float u_theta;
uniform float u_vmax;
out vec4 o;

// Open boundary at the grid edge: water leaves at critical flow, q = h * sqrt(g h) (velocity equal to
// the shallow-water wave speed, the most a free overfall can discharge), still subject to the
// positivity limit. Outside cells are treated as an infinitely deep drop, so nothing flows back in.
float outfall(float h, float lim) { return h < 1e-4 ? 0.0 : min(h * sqrt(G * h), h * lim); }

// Discharge through the face between c0 and its +x or +y neighbour c1 (positive = c0 -> c1).
// q = the face's current discharge, qUp/qDown = the faces either side of it along the same axis.
float faceFlux(ivec2 c0, ivec2 c1, float q, float qUp, float qDown) {
  vec4 s0 = S(c0), b0 = B(c0);
  float lim = 0.25 * u_dx / u_dt;
    // lim is a velocity: |q| <= h * lim means one step moves at most h/4 of a cell's water through this
    // face (dt/dx * q <= h/4), so even with all four faces draining a cell can't go negative.
  if (b0.g > 0.5) return 0.0;  // blocked cells are walls: no flow through any of their faces
  if (!inside(c1)) return outfall(s0.r, lim);
  vec4 s1 = S(c1), b1 = B(c1);
  if (b1.g > 0.5) return 0.0;
  float eta0 = s0.r + b0.r, eta1 = s1.r + b1.r;
  float hf = max(eta0, eta1) - max(b0.r, b1.r);
  if (hf <= 1e-4) return 0.0;  // dry face (no water above the higher bed)
  float n = 0.5 * (b0.b + b1.b);  // Manning n at the face
  float qa = u_theta * q + 0.5 * (1.0 - u_theta) * (qUp + qDown);
  float qn = (qa - G * hf * u_dt * (eta1 - eta0) / u_dx)
           / (1.0 + G * u_dt * n * n * abs(q) / pow(hf, 7.0 / 3.0));
  qn = clamp(qn, -u_vmax * hf, u_vmax * hf);  // cap the face velocity at u_vmax m/s
  // positivity: a face may drain at most 1/4 of its upwind cell per step
  return qn > 0.0 ? min(qn, s0.r * lim) : max(qn, -s1.r * lim);
}

void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = S(c);
  ivec2 ex = ivec2(1, 0), ey = ivec2(0, 1);
    // neighbours of each face along its own axis, for the theta average; zero-gradient at the edges
  float qxW = inside(c - ex) ? S(c - ex).g : s.g;
  float qxE = inside(c + ex) ? S(c + ex).g : s.g;
  float qyN = inside(c - ey) ? S(c - ey).b : s.b;
  float qyS = inside(c + ey) ? S(c + ey).b : s.b;
  float qx = faceFlux(c, c + ex, s.g, qxW, qxE);
  float qy = faceFlux(c, c + ey, s.b, qyN, qyS);
  o = vec4(s.r, qx, qy, s.a);
    // depth is passed through unchanged; DEPTH_FS updates it from these new fluxes
}
`;

/** Continuity update + sources/sinks. */
// Role: second half of every substep, run on the output of FLUX_FS. Mass conservation:
//     dh/dt = -(dqx/dx + dqy/dy) + sources - sinks
// discretised as  h_new = h + dt/dx * (q_in_west - q_out_east + q_in_north - q_out_south).
// Using the *new* fluxes (forward-backward / symplectic Euler) is what makes the scheme stable at
// CFL-limited steps. Because FLUX_FS only stores east and south faces, the west and north edges of
// the grid have no stored face: there an outfall discharge (same formula and limit as FLUX_FS's
// outfall) is synthesised as a negative inflow, so water can leave through all four sides.
export const DEPTH_FS = `${HEAD}
${CELL_HELPERS}
${MASK_HELPER}
uniform float u_dt;
uniform float u_dx;
uniform float u_rain;     // m/s over the whole grid
uniform vec4 u_pour;      // xy centre (cells), z radius (cells), w rate (m/s)
uniform vec4 u_box;       // xy min, zw max (cells)
uniform float u_boxRate;  // m/s inside u_box
uniform float u_infil;    // m/s
uniform float u_seaSink;  // 1 = cells with DEM <= 0 drain
uniform float u_drainRate;  // m/s removed inside drain polygons
out vec4 o;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = S(c), b = B(c);
  float lim = 0.25 * u_dx / u_dt;
  float out0 = (b.g > 0.5 || s.r < 1e-4) ? 0.0 : min(s.r * sqrt(G * s.r), s.r * lim);
    // west/north neighbours' east/south faces are this cell's inflow faces; s.g/s.b are its outflows
  ivec2 ex = ivec2(1, 0), ey = ivec2(0, 1);
  float qW = inside(c - ex) ? S(c - ex).g : -out0;
  float qN = inside(c - ey) ? S(c - ey).b : -out0;
  float h = s.r + u_dt / u_dx * (qW - s.g + qN - s.b);
  float src = u_rain;
    // pour: a disc of radius u_pour.z with a soft rim (full rate inside 60% of the radius)
  if (u_pour.w > 0.0) {
    float d = distance(vec2(c) + 0.5, u_pour.xy);
    src += u_pour.w * (1.0 - smoothstep(0.6 * u_pour.z, u_pour.z, d));
  }
  if (u_boxRate > 0.0) {
    vec2 p = vec2(c) + 0.5;
    if (all(greaterThanEqual(p, u_box.xy)) && all(lessThanEqual(p, u_box.zw))) src += u_boxRate;
  }
  h += u_dt * (src - u_infil);
  if ((maskAt(c) & 2) != 0) h = max(h - u_drainRate * u_dt, 0.0);
    // sinks: blocked cells never hold water; with the sea sink on, any cell whose raw DEM is at or below
    // 0 m drains instantly, so the sea acts as an infinite outfall. max() also absorbs the case where
    // infiltration asks for more water than the cell holds (it is a capped constant rate).
  if (b.g > 0.5 || (u_seaSink > 0.5 && b.a <= 0.0)) h = 0.0;
  o = vec4(max(h, 0.0), s.g, s.b, s.a);
}
`;

/** 4x4 block reduction: (max wave speed, max depth, sum depth, wet cell count). */
// Role: GPU-side statistics without reading the whole grid back. Each pass shrinks its input by 4 in
// each axis (output texel = 16 input texels); waterLayer.ts chains ceil(n/4)-sized targets until a
// single 1x1 texel holds the global result, which is then read back asynchronously.
//  * u_first = 1 converts raw state texels into per-cell values first:
//      x = sqrt(g h) + |u|: the fastest signal speed in the cell, used for the CFL time step
//          (|u| approximated from the larger of the cell's own east/south face fluxes),
//      y = h (max depth), z = h (summed: volume = sum * dx^2), w = 1 if wet (> 1 mm).
//  * Later passes combine with max for x, y and sum for z, w.
//  * Texels past the source edge are skipped (grid sizes aren't multiples of 4).
export const REDUCE_FS = `${HEAD}
uniform sampler2D u_src;
uniform ivec2 u_srcSize;
uniform int u_first;
out vec4 o;
void main() {
  ivec2 base = ivec2(gl_FragCoord.xy) * 4;
  vec4 acc = vec4(0.0);
  for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
    ivec2 p = base + ivec2(x, y);
    if (p.x >= u_srcSize.x || p.y >= u_srcSize.y) continue;
    vec4 v = texelFetch(u_src, p, 0);
    if (u_first == 1) {
      float h = v.r;
      float u = h > 1e-3 ? max(abs(v.g), abs(v.b)) / h : 0.0;
      v = vec4(sqrt(9.81 * h) + u, h, h, h > 1e-3 ? 1.0 : 0.0);
    }
    acc = vec4(max(acc.x, v.x), max(acc.y, v.y), acc.z + v.z, acc.w + v.w);
  }
  o = acc;
}
`;

/** Carry water state from the previous grid to a new one (aligned power-of-two cells). */
// Role: when the view pans/zooms out of the current grid and "keep water" is on, the new grid's state
// is filled from the old one. Grid cells are powers of two in mercator and snapped to multiples of
// themselves (grid.ts), so old and new cells nest exactly: u_scale is a power of two and u_off is
// a whole number of the coarser cells.
//  * u_scale <= 1 (same size or zoomed in): each new cell copies the old cell containing its centre.
//    Depth and q (per unit width) are intensive, so copying preserves them; volume is conserved.
//  * u_scale > 1 (zoomed out): average the k*k old cells under each new cell. The mean depth times
//    the k^2 larger area keeps the volume; averaged q is an approximation that the solver relaxes.
//  * Old cells outside the old grid read as dry (vec4(0)).
export const RESAMPLE_FS = `${HEAD}
uniform sampler2D u_old;
uniform ivec2 u_oldSize;
uniform vec2 u_off;    // new grid origin in old-cell units
uniform float u_scale; // new cell / old cell
out vec4 o;
vec4 get(ivec2 p) {
  return (p.x >= 0 && p.y >= 0 && p.x < u_oldSize.x && p.y < u_oldSize.y) ? texelFetch(u_old, p, 0) : vec4(0.0);
}
void main() {
  vec2 c = floor(gl_FragCoord.xy);
  if (u_scale <= 1.0) {
    o = get(ivec2(floor((c + 0.5) * u_scale + u_off)));
    return;
  }
  ivec2 start = ivec2(floor(c * u_scale + u_off + 1e-3));
  // Average k*k old cells; beyond 16x16 take an evenly strided 16x16 subsample.
  int k = int(u_scale + 0.5);
  int n = min(k, 16);
  float stride = float(k) / float(n);
  vec4 acc = vec4(0.0);
  for (int y = 0; y < 16; y++) {
    if (y >= n) break;
    for (int x = 0; x < 16; x++) {
      if (x >= n) break;
      acc += get(start + ivec2(floor((vec2(x, y) + 0.5) * stride)));
    }
  }
  o = acc / float(n * n);
}
`;

/**
 * Particle tracers (purely visual). The particle texture is PARTICLE_TEX x PARTICLE_TEX texels, one particle
 * each: (x, y position in cells, age in frames, speed m/s at the last step). Every frame each particle is
 * advected with forward Euler through the cell-centred velocity of the cell it is in. A particle respawns at
 * a random cell when it leaves the grid, gets too old, lands in water shallower than u_minDepth or in water
 * that has (nearly) stopped, so the tracers keep concentrating where water is actually flowing.
 */
export const PARTICLE_UPDATE_FS = `${HEAD}
${CELL_HELPERS}
uniform sampler2D u_particles;
uniform float u_advect;   // simulated seconds advected this frame / dx  (cells per (m/s))
uniform float u_minDepth;
uniform float u_seed;
uniform float u_maxAge;
out vec4 o;
float hash(vec2 p) {  // cheap hash (Dave Hoskins), 0..1
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
void main() {
  vec4 p = texelFetch(u_particles, ivec2(gl_FragCoord.xy), 0);
  ivec2 c = ivec2(floor(p.xy));
  bool ok = inside(c) && p.z < u_maxAge;
  vec4 s = ok ? S(c) : vec4(0.0);
  vec2 vel = vec2(0.0);
  if (ok && s.r >= u_minDepth) {
    ivec2 ex = ivec2(1, 0), ey = ivec2(0, 1);
    float qW = inside(c - ex) ? S(c - ex).g : s.g;
    float qN = inside(c - ey) ? S(c - ey).b : s.b;
    vel = 0.5 * vec2(qW + s.g, qN + s.b) / s.r;
  }
  float speed = length(vel);
  if (!ok || s.r < u_minDepth || speed < 1e-3) {
      // respawn: random position, random starting age in [0, maxAge/2) so lifetimes are staggered and
      // particles don't all expire on the same frame; speed 0 keeps it invisible until its first move
    vec2 r = vec2(hash(gl_FragCoord.xy + u_seed), hash(gl_FragCoord.yx * 1.7 + u_seed * 0.37));
    o = vec4(r * vec2(u_size), hash(gl_FragCoord.xy * 3.1 + u_seed) * u_maxAge * 0.5, 0.0);
    return;
  }
  vec2 step_ = vel * u_advect;
    // limit to 1.5 cells per frame (at high sim speeds): keeps streaks continuous and stops particles
    // hopping over thin walls or out of narrow channels
  float m = max(abs(step_.x), abs(step_.y));
  if (m > 1.5) step_ *= 1.5 / m;
  o = vec4(p.xy + step_, p.z + 1.0, speed);
}
`;

/** Each particle is a soft streak along the local flow, longer and wider the faster the water moves. */
// Drawn with no vertex attributes: PARTICLE_TEX^2 * 6 vertices, gl_VertexID / 6 picks the particle and
// gl_VertexID % 6 the corner of its two-triangle quad. The quad is built in *screen pixels* so streaks
// keep a constant on-screen size and orientation whatever the zoom, rotation or pitch:
//  1. project the particle (head) and a point one cell back along the flow direction to pixels;
//     their difference d gives the streak axis on screen (ax) and the pixels-per-cell scale |d|,
//  2. Q gives each corner as (x: 0 = tail, 1 = head; y: -1/+1 = the two sides),
//  3. 'along' runs from -len (tail) to 0 (head), pushed out by 'wid' at both ends so the soft
//     caps aren't clipped; the corner is offset sideways by +/-wid,
//  4. the pixel position goes back to clip space at the head's depth (multiplying by head.w undoes
//     the perspective divide), and v_cell maps the same offset back into grid cells so PARTICLE_FS
//     can hide streak pixels that fall over water below the Show-depth cutoff.
export const PARTICLE_VS = `${HEAD}
${CELL_HELPERS}
uniform sampler2D u_particles;
uniform vec2 u_gridSize;
uniform mat4 u_matrix;
uniform vec2 u_viewport;
uniform float u_dpr;
uniform float u_maxAge;
uniform float u_density;  // dims the streaks when all particles crowd into a small wet area
out float v_alpha;
out vec2 v_uv;
out vec2 v_cell;
const vec2 Q[6] = vec2[6](vec2(0, -1), vec2(1, -1), vec2(0, 1), vec2(0, 1), vec2(1, -1), vec2(1, 1));  // (along, across) per vertex
void main() {
  ivec2 n = textureSize(u_particles, 0);
  int id = gl_VertexID / 6;
  vec4 p = texelFetch(u_particles, ivec2(id % n.x, id / n.x), 0);
  float age = p.z / u_maxAge;
    // brighter when faster; fade in over the first 10% of life and out over the last 20%;
    // p.w == 0 (just respawned) is invisible
  v_alpha = p.w > 0.0 ? clamp(0.25 + p.w / 1.5, 0.0, 1.0) * smoothstep(0.0, 0.1, age) * (1.0 - smoothstep(0.8, 1.0, age)) : 0.0;
  v_alpha *= u_density;
  if (v_alpha <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }  // outside clip space: culled
  ivec2 pc = clamp(ivec2(floor(p.xy)), ivec2(0), u_size - 1);
  vec4 s = S(pc);
  vec2 v = s.r > 1e-3 ? cellVel(pc, s) : vec2(0.0);
  vec2 dir = length(v) > 1e-6 ? normalize(v) : vec2(1.0, 0.0);
  vec4 head = u_matrix * vec4(p.xy / u_gridSize, 0.0, 1.0);
  vec4 back = u_matrix * vec4((p.xy - dir) / u_gridSize, 0.0, 1.0);
  vec2 hs = head.xy / head.w * 0.5 * u_viewport;
  vec2 d = hs - back.xy / back.w * 0.5 * u_viewport;
  vec2 ax = length(d) > 1e-4 ? normalize(d) : vec2(1.0, 0.0);
  float len = mix(2.0, 14.0, smoothstep(0.05, 2.0, p.w)) * u_dpr;  // streak length in device px
  float wid = mix(1.0, 2.4, smoothstep(0.1, 2.0, p.w)) * u_dpr;
  vec2 q = Q[gl_VertexID % 6];
  v_uv = q;
  float along = mix(-len, 0.0, q.x) + (2.0 * q.x - 1.0) * wid;
  v_cell = p.xy + dir * along / max(length(d), 1e-4);
  vec2 px = hs + ax * along + vec2(-ax.y, ax.x) * q.y * wid;
  gl_Position = vec4(px / (0.5 * u_viewport) * head.w, head.z, head.w);
}
`;

export const PARTICLE_FS = `${HEAD}
// Premultiplied white (blend ONE, ONE_MINUS_SRC_ALPHA). v_uv.x runs tail (0) -> head (1), v_uv.y across.
in float v_alpha;
in vec2 v_uv;
in vec2 v_cell;
uniform sampler2D u_state;
uniform ivec2 u_size;
uniform float u_minDepth;
out vec4 o;
void main() {
  // bright soft head, fading tail, soft sides
  float a = v_alpha * 0.45 * (1.0 - smoothstep(0.2, 1.0, abs(v_uv.y))) * smoothstep(0.0, 0.85, v_uv.x) * (1.0 - smoothstep(0.85, 1.0, v_uv.x));
  ivec2 c = ivec2(floor(v_cell));
  if (a <= 0.003 || any(lessThan(c, ivec2(0))) || any(greaterThanEqual(c, u_size)) || texelFetch(u_state, c, 0).r < u_minDepth) discard;
  o = vec4(vec3(a), a);
}
`;

/**
 * Foam, carried along by the flow (semi-Lagrangian) and decaying. It forms where the flow is fast and shallow
 * (high Froude number) and where velocity changes sharply between neighbours: hydraulic jumps, wakes and
 * flow squeezing past obstacles.
 *
 * Role: per-frame (not per-substep) update of the R16F foam texture, only for the realistic looks.
 * u_dt here is the simulated seconds advanced this frame.
 *  - Transport: semi-Lagrangian advection. Trace back from the cell centre along the velocity,
 *    p - v dt / dx (cells), and take the old foam there with bilinear filtering. Unconditionally
 *    stable for any dt, at the price of some smoothing, which suits foam.
 *  - Sources: Froude number Fr = |v| / sqrt(g h) > 1 means supercritical flow (shooting water,
 *    hydraulic jumps where it slows back down); 'shear' sums the velocity difference across the
 *    cell in both axes (wakes, eddies, flow squeezing past obstacles). Both are gated by speed
 *    (> ~0.3 m/s) and depth (> ~3 cm) so slow sheet flow and thin films stay clear.
 */
export const FOAM_FS = `${HEAD}
${CELL_HELPERS}
uniform sampler2D u_foam;
uniform float u_dt;
uniform float u_dx;
uniform float u_minDepth;
out vec4 o;
vec2 vel(ivec2 c) {
  if (!inside(c)) return vec2(0.0);
  vec4 s = S(c);
  return s.r < u_minDepth ? vec2(0.0) : cellVel(c, s);
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = S(c);
  if (s.r < u_minDepth) { o = vec4(0.0); return; }
  vec2 v = vel(c);
  float f = texture(u_foam, (vec2(c) + 0.5 - v * u_dt / u_dx) / vec2(u_size)).r;
  float speed = length(v);
  float fr = speed / sqrt(G * s.r);
  float shear = length(vel(c + ivec2(1, 0)) - vel(c - ivec2(1, 0))) + length(vel(c + ivec2(0, 1)) - vel(c - ivec2(0, 1)));
  float src = (0.6 * smoothstep(1.5, 3.0, fr) + smoothstep(1.0, 3.0, shear)) * smoothstep(0.3, 1.0, speed) * smoothstep(0.03, 0.1, s.r);
  // relax toward 2 * src with an 8 s time constant, so the steady amount doesn't depend on the frame's dt
  float k = exp(-u_dt / 8.0);
  float target = 2.0 * src, nf = min(f * k + target * (1.0 - k), 1.0);
  // R16F can't store decay steps smaller than half an ulp (~2.4e-4 near 1), so take at least 5e-4 per update
  if (nf < f) nf = max(target, min(nf, f - 5e-4));
  o = vec4(nf, 0.0, 0.0, 0.0);
}
`;

/** Hash and value noise for world-anchored textures (ripples, paper grain, foam blotches). */
const NOISE_HELPERS = /* glsl */ `
// hash on world-anchored cell coordinates; the mod matches u_cellOrigin's wrap so values stay small and exact
float hash2(vec2 p) {
  p = mod(p, 4096.0);
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
// value noise: smoothstep-interpolated lattice hashes, 0..1
float vnoise(vec2 x) {
  vec2 i = floor(x), f = fract(x), u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(i), hash2(i + vec2(1, 0)), u.x), mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), u.x), u.y);
}
`;

/**
 * Physically-flavoured water, drawn in two passes over the map.
 * Pass 0 (blend dst *= src): light from the ground through the water, T = exp(-sigma * h), less what the surface reflects.
 * Pass 1 (premultiplied over): light scattered back by the water body, sky reflection (Schlick Fresnel) and sun glint.
 * Surface normals come from the slope of the water surface (bed + depth), exaggerated so flow structure reads.
 *
 * Why two passes: light coming *through* water from the ground beneath is a multiplication of the
 * framebuffer (the map), while scattered and reflected light is an addition. Fixed-function blending
 * can do one or the other per draw, so the same shader runs twice with u_pass selecting the output:
 *
 *   pass 0, blend dst.rgb *= src.rgb   (blendFuncSeparate(ZERO, SRC_COLOR, ZERO, ONE))
 *       src = T * (1 - F), T = exp(-sigma * h)  (Beer-Lambert per RGB channel, vertical path),
 *       also darkened for wet ground and covered by foam. Fragments with nothing to tint discard.
 *   pass 1, premultiplied over          (blendFunc(ONE, ONE_MINUS_SRC_ALPHA))
 *       src.rgb = body * (1 - T) * (1 - F)   light scattered back out of the water column,
 *                                            saturating to the body colour with depth
 *               + sky * F                    reflection, Schlick Fresnel with F0 = 0.02 (water)
 *               + glint                      Blinn-Phong sun highlight, scaled by sun elevation
 *               + foam                       mixed toward off-white where the foam texture is high
 *       src.a is 0 for the water itself (purely additive) and only the obstacle overlay has alpha.
 *
 * Normals: n = normalize(-d(eta)/dx * gain - ripple.x, -d(eta)/dy * gain - ripple.y, 1).
 * The water-surface gradient shows bulk structure (jumps, drawdown at weirs); on top, a small
 * "flow map" ripple texture adds detail that moves with the current (see below).
 */
export const WATER_REAL_FS = `${HEAD}
${CELL_HELPERS}
${MASK_HELPER}
in vec2 v_cell;
uniform float u_pass;
uniform float u_minDepth;
uniform float u_showObs;
uniform float u_dx;
uniform float u_slopeGain;
uniform vec3 u_view;     // unit vector from the ground to the camera (east, north, up)
uniform vec3 u_sun;      // unit vector towards the sun
uniform vec3 u_sigma;    // extinction per metre of depth
uniform vec3 u_body;     // colour the water body tends to with depth
uniform vec3 u_sky;
uniform sampler2D u_foam;
uniform float u_time;        // real seconds, so ripples move at the real flow speed
uniform vec2 u_cellOrigin;   // grid origin in world cells (mod 4096), keeps the ripple pattern fixed to the ground
uniform float u_rippleCells; // ripple wavelength in cells
out vec4 o;
${NOISE_HELPERS}
float ripples(vec2 x) { return 0.65 * vnoise(x) + 0.35 * vnoise(x * 2.3 + 17.0); }  // two octaves
// finite-difference gradient of the ripple height field, used to tilt the surface normal
vec2 rippleGrad(vec2 x) {
  float n0 = ripples(x);
  return vec2(ripples(x + vec2(0.15, 0.0)) - n0, ripples(x + vec2(0.0, 0.15)) - n0) / 0.15;
}
float H(ivec2 c) { c = clamp(c, ivec2(0), u_size - 1); return S(c).r; }
float eta(ivec2 c, float fallback) {
  c = clamp(c, ivec2(0), u_size - 1);
  float h = S(c).r;
  // dry or blocked neighbours would read as cliffs, so treat them as level with this cell
  return (h < u_minDepth || B(c).g > 0.5) ? fallback : h + B(c).r;
}
void main() {
    // depth bilinearly interpolated between cell centres, so the shoreline is smooth rather than blocky;
    // everything else uses the containing cell c
  vec2 p = v_cell - 0.5;
  ivec2 i = ivec2(floor(p));
  vec2 f = p - floor(p);
  float h = mix(mix(H(i), H(i + ivec2(1, 0)), f.x), mix(H(i + ivec2(0, 1)), H(i + ivec2(1, 1)), f.x), f.y);
  ivec2 c = clamp(ivec2(floor(v_cell)), ivec2(0), u_size - 1);

  float cover = smoothstep(u_minDepth, u_minDepth * 1.5, h);  // 0 below the Show depth cutoff
  float damp = smoothstep(u_minDepth * 0.1, u_minDepth, h);  // wet ground under a thin film looks darker

  vec3 trans = vec3(1.0), add = vec3(0.0);
  if (cover > 0.0) {
    float e0 = S(c).r + B(c).r;
        // central differences of eta; rows grow southward, hence the minus for the northward slope
    float dEast = (eta(c + ivec2(1, 0), e0) - eta(c - ivec2(1, 0), e0)) / (2.0 * u_dx);
    float dNorth = -(eta(c + ivec2(0, 1), e0) - eta(c - ivec2(0, 1), e0)) / (2.0 * u_dx);
    // flow map: two copies of the ripple pattern dragged along the flow, each restarting while the other is at full weight
        // Each copy is offset by flow * phase, where the phase saws 0 -> 1 every 2.5 s (u_time * 0.4); the
        // offsets are half a period apart and w0 is a triangle wave that is 0 exactly when copy 0 jumps back
        // (phase wraps), so the reset is never visible. 'flow' is velocity in ripple wavelengths per second
        // times the 2.5 s period, so the pattern travels at the real water speed. Ripples get stronger
        // with speed; speed is capped at 4 m/s so fast water doesn't stretch them into streaks.
    vec4 sc = S(c);
    vec2 vel = sc.r > 1e-3 ? cellVel(c, sc) : vec2(0.0);
    float spd = length(vel);
    if (spd > 4.0) { vel *= 4.0 / spd; spd = 4.0; }
    vec2 wp = (v_cell + u_cellOrigin) / u_rippleCells, flow = vel / (u_rippleCells * u_dx) * 2.5;
    float ph0 = fract(u_time * 0.4), ph1 = fract(u_time * 0.4 + 0.5), w0 = 1.0 - abs(2.0 * ph0 - 1.0);
    vec2 a0 = wp - flow * ph0, a1 = wp - flow * ph1 + 0.37;
    vec2 rg = (rippleGrad(a0) * w0 + rippleGrad(a1) * (1.0 - w0)) * (0.04 + 0.25 * smoothstep(0.05, 1.5, spd));
    vec3 n = normalize(vec3(-dEast * u_slopeGain - rg.x, -dNorth * u_slopeGain - rg.y, 1.0));
    float cosV = max(dot(n, u_view), 0.0);  // u_view = (east, north, up) to the camera
    float F = 0.02 + 0.98 * pow(1.0 - cosV, 5.0);  // Schlick Fresnel, F0 = 0.02
    vec3 T = exp(-u_sigma * h);
    vec3 hv = normalize(u_sun + u_view);
    float glint = pow(max(dot(n, hv), 0.0), 180.0) * 1.2 * max(u_sun.z, 0.0);  // Blinn-Phong highlight
    trans = mix(vec3(1.0), T * (1.0 - F), cover);  // pass 0 output
    add = cover * (u_body * (1.0 - T) * (1.0 - F) + u_sky * F + vec3(glint));  // pass 1 output
        // foam broken up by the same advected ripple noise, so it looks like moving patches; it hides the
        // ground (lower transmittance) and replaces the water colour
    float fn = ripples(a0 * 1.7) * w0 + ripples(a1 * 1.7) * (1.0 - w0);
    float foam = cover * 0.8 * smoothstep(0.35, 1.0, texture(u_foam, v_cell / vec2(u_size)).r * (0.5 + fn));
    trans *= 1.0 - 0.85 * foam;
    add = mix(add, vec3(0.9, 0.92, 0.93), foam);
    if ((maskAt(c) & 1) != 0) {
      trans = mix(vec3(1.0), trans, 0.45);
      add = mix(add, vec3(0.32, 0.28, 0.40) * cover, 0.65) * 0.55;
    }
  }
  // wet ground is darker, both at the soaked fringe and under the water itself
  trans *= mix(1.0, 0.72, damp);

  if (u_pass < 0.5) {
      // nothing to multiply here: skip the blend
    if (all(greaterThan(trans, vec3(0.999)))) discard;
    o = vec4(trans, 1.0);
    return;
  }
  vec4 obs = vec4(0.0);
    // obstacle overlay (pass 1 only): red = blocked, orange = raised bed, cyan = lowered (waterways, burned
    // channels), premultiplied with alpha so it shows over the map
  if (u_showObs > 0.5) {
    vec4 b = B(c);
    float dz = b.r - b.a;
    if (b.g > 0.5) obs = vec4(0.85, 0.2, 0.2, 1.0) * 0.55;
    else if (dz > 0.05) obs = vec4(1.0, 0.6, 0.1, 1.0) * 0.45 * clamp(dz / 1.0, 0.4, 1.0);
    else if (dz < -0.05) obs = vec4(0.1, 0.9, 0.8, 1.0) * 0.45;
    obs *= mix(1.0, 0.5, cover);  // still visible under water, dimmer, as in Simple
  }
  if (max(max(add.r, add.g), add.b) <= 0.0 && obs.a <= 0.0) discard;
  o = vec4(add + obs.rgb, obs.a);
}
`;

// Draws the grid as one quad: a_pos is the unit square, u_matrix maps it to clip space (grid unit square ->
// mercator rectangle -> map or terrain-tile clip space, composed on the CPU in doubles). v_cell is the
// position in cells for the fragment shaders.
export const WATER_VS = `${HEAD}
layout(location = 0) in vec2 a_pos;
uniform mat4 u_matrix;
uniform vec2 u_gridSize;
out vec2 v_cell;
void main() {
  v_cell = a_pos * u_gridSize;
  gl_Position = u_matrix * vec4(a_pos, 0.0, 1.0);
}
`;

// "Simple" look: a single premultiplied blend. Colour goes from light to dark blue with depth
// (1 - exp(-h / 0.6 m)), whitens with speed, and the obstacle overlay sits underneath the water.
export const WATER_FS = `${HEAD}
${CELL_HELPERS}
${MASK_HELPER}
in vec2 v_cell;
uniform float u_minDepth;
uniform float u_opacity;
uniform float u_showObs;
out vec4 o;
float H(ivec2 c) { c = clamp(c, ivec2(0), u_size - 1); return S(c).r; }
void main() {
  vec2 p = v_cell - 0.5;
  ivec2 i = ivec2(floor(p));
  vec2 f = p - floor(p);
  float h = mix(mix(H(i), H(i + ivec2(1, 0)), f.x), mix(H(i + ivec2(0, 1)), H(i + ivec2(1, 1)), f.x), f.y);
  ivec2 c = clamp(ivec2(floor(v_cell)), ivec2(0), u_size - 1);
  vec4 col = vec4(0.0);
  if (u_showObs > 0.5) {
    vec4 b = B(c);
    float dz = b.r - b.a;
    if (b.g > 0.5) col = vec4(0.85, 0.2, 0.2, 1.0) * 0.55;
    else if (dz > 0.05) col = vec4(1.0, 0.6, 0.1, 1.0) * 0.45 * clamp(dz / 1.0, 0.4, 1.0);
    else if (dz < -0.05) col = vec4(0.1, 0.9, 0.8, 1.0) * 0.45;
  }
  if (h >= u_minDepth) {
    vec4 s = S(c);
    float speed = s.r > 1e-3 ? length(s.gb) / s.r : 0.0;
    float t = 1.0 - exp(-h / 0.6);
    vec3 rgb = mix(vec3(0.2, 0.55, 0.95), vec3(0.02, 0.12, 0.42), t);
    rgb = mix(rgb, vec3(0.85, 0.95, 1.0), 0.35 * smoothstep(0.5, 3.0, speed));
    float a = u_opacity * mix(0.6, 0.95, t) * smoothstep(u_minDepth, u_minDepth * 1.5, h);
    if ((maskAt(c) & 1) != 0) {
      rgb = mix(vec3(0.45, 0.40, 0.56), vec3(0.24, 0.20, 0.34), t);
      a *= 0.55;
    }
    col = vec4(rgb * a, a) + col * (1.0 - a);
  }
  if (col.a <= 0.0) discard;
  o = col;
}
`;

/**
 * Shared by the stylized looks (contour, ukiyo-e, ink): bilinear depth lookup and the obstacle overlay used by the
 * other looks. Needs CELL_HELPERS, v_cell and u_showObs.
 */
const STYLE_HELPERS = /* glsl */ `
float H(ivec2 c) { c = clamp(c, ivec2(0), u_size - 1); return S(c).r; }
// depth interpolated between cell centres (centres sit at +0.5), as in WATER_FS
float depthAt(vec2 cell) {
  vec2 p = cell - 0.5;
  ivec2 i = ivec2(floor(p));
  vec2 f = p - floor(p);
  return mix(mix(H(i), H(i + ivec2(1, 0)), f.x), mix(H(i + ivec2(0, 1)), H(i + ivec2(1, 1)), f.x), f.y);
}
// premultiplied obstacle highlight (red = blocked, orange = bed raised, teal = bed lowered), copied from WATER_FS
vec4 obstacleOverlay(ivec2 c) {
  vec4 col = vec4(0.0);
  if (u_showObs > 0.5) {
    vec4 b = B(c);
    float dz = b.r - b.a;
    if (b.g > 0.5) col = vec4(0.85, 0.2, 0.2, 1.0) * 0.55;
    else if (dz > 0.05) col = vec4(1.0, 0.6, 0.1, 1.0) * 0.45 * clamp(dz / 1.0, 0.4, 1.0);
    else if (dz < -0.05) col = vec4(0.1, 0.9, 0.8, 1.0) * 0.45;
  }
  return col;
}
`;

/**
 * "Contour" look: a topographic map of the water. Depth is quantised into bands u_bandStep metres deep, each a flat
 * colour on a light-to-dark blue ramp, with thin isolines at the band boundaries. Isoline width is kept at about one
 * screen pixel by measuring the distance to the boundary in units of fwidth (how much h / u_bandStep changes per
 * pixel); where bands get narrower than a few pixels the lines fade out instead of filling the area. The water's
 * edge is a hard cut at the Show depth cutoff; the film just below it gets a faint dark tint. Foam is thresholded
 * into solid white shapes. Single pass, premultiplied alpha.
 */
export const WATER_CONTOUR_FS = `${HEAD}
${CELL_HELPERS}
${MASK_HELPER}
in vec2 v_cell;
uniform float u_minDepth;
uniform float u_opacity;
uniform float u_showObs;
uniform float u_bandStep;  // band depth in metres
uniform sampler2D u_foam;
out vec4 o;
${STYLE_HELPERS}
const float MAX_BANDS = 8.0;  // deeper water stays in the darkest band
const vec3 SHALLOW = vec3(0.812, 0.910, 0.953);  // #cfe8f3
const vec3 DEEP = vec3(0.031, 0.345, 0.620);     // #08589e
const vec3 INK = vec3(0.03, 0.19, 0.42);
void main() {
  float h = depthAt(v_cell);
  ivec2 c = clamp(ivec2(floor(v_cell)), ivec2(0), u_size - 1);
  vec4 col = obstacleOverlay(c);
  if (h >= u_minDepth) {
    float x = h / u_bandStep;
    float band = min(floor(x), MAX_BANDS);
    float k = band / MAX_BANDS;
    vec3 rgb = mix(SHALLOW, DEEP, k);
    // distance (in band units) to the nearest boundary above zero depth, and its width in pixels
    float w = max(fwidth(x), 1e-5);
    float d = abs(x - max(floor(x + 0.5), 1.0));
    float line = (1.0 - smoothstep(0.5 * w, 1.5 * w, d)) * (1.0 - smoothstep(0.15, 0.4, w));
    // dark lines over the pale bands, white over the dark ones
    rgb = mix(rgb, mix(INK, vec3(1.0), step(0.5, k)), 0.85 * line);
    float foam = step(0.4, texture(u_foam, v_cell / vec2(u_size)).r);
    rgb = mix(rgb, vec3(1.0), foam);
    float a = u_opacity * mix(0.8, 0.95, k);
    if ((maskAt(c) & 1) != 0) { rgb = mix(rgb, vec3(0.38, 0.34, 0.48), 0.7); a *= 0.55; }
    col = vec4(rgb * a, a) + col * (1.0 - a);
  } else if (h >= u_minDepth * 0.3) {
    col = vec4(INK, 1.0) * 0.12 + col * 0.88;  // wet fringe below the cutoff
  }
  if (col.a <= 0.0) discard;
  o = col;
}
`;

/**
 * "Ukiyo-e" look, after woodblock prints such as Hokusai's waves: three flat indigo cel bands of depth with hard
 * transitions, a thin dark navy outline along the water's edge, and hard-edged white crests wherever there is foam
 * or the flow is fast. Crest thresholds are broken up by world-anchored value noise so they form clumps rather than
 * following cell outlines. No lighting, Fresnel or ripples: flat colour only. Single pass, premultiplied alpha.
 */
export const WATER_UKIYOE_FS = `${HEAD}
${CELL_HELPERS}
${MASK_HELPER}
in vec2 v_cell;
uniform float u_minDepth;
uniform float u_opacity;
uniform float u_showObs;
uniform sampler2D u_foam;
uniform vec2 u_cellOrigin;  // grid origin in world cells (mod 4096), anchors the crest noise to the ground
out vec4 o;
${STYLE_HELPERS}
${NOISE_HELPERS}
const vec3 PALE = vec3(0.659, 0.784, 0.847);  // #a8c8d8
const vec3 MID = vec3(0.239, 0.431, 0.561);   // #3d6e8f
const vec3 DEEP = vec3(0.102, 0.227, 0.361);  // #1a3a5c
const vec3 NAVY = vec3(0.04, 0.09, 0.2);
const vec3 PAPER = vec3(0.949, 0.910, 0.835); // #f2e8d5
void main() {
  float h = depthAt(v_cell);
  ivec2 c = clamp(ivec2(floor(v_cell)), ivec2(0), u_size - 1);
  vec4 col = obstacleOverlay(c);
  if (h >= u_minDepth) {
    // cel bands: shallow below 0.2 m, mid to 0.8 m, deep beyond
    vec3 rgb = mix(mix(PALE, MID, step(0.2, h)), DEEP, step(0.8, h));
    rgb = mix(rgb, PAPER, 0.1);  // flat paper tint, as if printed on washi
    // crests: foam, or fast flow (cell speed from the face fluxes, as in WATER_FS), with a noisy threshold
    vec4 s = S(c);
    float speed = s.r > 1e-3 ? length(s.gb) / s.r : 0.0;
    float n = vnoise((v_cell + u_cellOrigin) * 0.35);
    float foam = texture(u_foam, v_cell / vec2(u_size)).r;
    float crest = max(step(0.45 + 0.3 * n, foam), step(2.0 + 1.5 * n, speed));
    rgb = mix(rgb, vec3(1.0), crest);
    // outline: the first ~1.5 px inside the edge, measured in pixels with fwidth so it is zoom independent
    float e = (h - u_minDepth) / max(fwidth(h), 1e-6);
    rgb = mix(rgb, NAVY, 1.0 - smoothstep(1.0, 1.6, e));
    float a = u_opacity * 0.95;
    if ((maskAt(c) & 1) != 0) { rgb = mix(rgb, vec3(0.38, 0.34, 0.48), 0.7); a *= 0.55; }
    col = vec4(rgb * a, a) + col * (1.0 - a);
  }
  if (col.a <= 0.0) discard;
  o = col;
}
`;

/**
 * "Ink wash" look: a translucent single-hue wash (paper white -> indigo) so the map shows through like a
 * watercolour. Depth sets the ink density, t = 1 - exp(-h / 0.3 m); settled pools (moderate depth, nearly flat
 * surface) collect extra pigment and fast flow thins it. The wet edge bleeds outward: just outside visible water, coverage is
 * the fraction of 8 taps around the pixel that are at least Show depth deep, with the tap radius jittered by noise
 * so the edge is irregular. Alpha is modulated
 * +-10% by paper grain, and foam shows as faint soft white blotches. Grain and blotches use noise anchored to the
 * ground (v_cell + u_cellOrigin) so they don't swim when the map pans. Single pass, premultiplied alpha.
 */
export const WATER_INK_FS = `${HEAD}
${CELL_HELPERS}
${MASK_HELPER}
in vec2 v_cell;
uniform float u_minDepth;
uniform float u_opacity;
uniform float u_showObs;
uniform float u_dx;
uniform sampler2D u_foam;
uniform vec2 u_cellOrigin;  // grid origin in world cells (mod 4096), anchors grain and bleed noise to the ground
out vec4 o;
${STYLE_HELPERS}
${NOISE_HELPERS}
const vec3 PAPER = vec3(0.97, 0.96, 0.93);
const vec3 INDIGO = vec3(0.173, 0.243, 0.439);  // #2c3e70
void main() {
  vec2 world = v_cell + u_cellOrigin;
  float h = depthAt(v_cell);
  ivec2 c = clamp(ivec2(floor(v_cell)), ivec2(0), u_size - 1);
  vec4 col = obstacleOverlay(c);

  // bleed: fraction of 8 taps on a ring (radius 1.5 cells or 3 px, whichever is larger, jittered by noise) that are
  // at least Show depth deep. Only visible water bleeds outward; a film entirely below the cutoff stays hidden.
  float r = max(1.5, 3.0 * length(fwidth(v_cell))) * (0.6 + 0.8 * vnoise(world * 0.25));
  float wet = 0.0;
  for (int k = 0; k < 8; k++) {
    float ang = float(k) * 0.7853982;
    wet += step(u_minDepth, depthAt(v_cell + r * vec2(cos(ang), sin(ang))));
  }
  float cover = h >= u_minDepth ? 1.0 : smoothstep(0.0, 0.6, wet / 8.0);

  if (cover > 0.0) {
    float t = 1.0 - exp(-h / 0.3);
    // settled pools: surface slope |grad h| under ~1-5 cm per metre, depth 5-30 cm; fast water (0.3-2 m/s) thins out
    float gx = H(c + ivec2(1, 0)) - H(c - ivec2(1, 0)), gy = H(c + ivec2(0, 1)) - H(c - ivec2(0, 1));
    float grad = length(vec2(gx, gy)) / (2.0 * u_dx);
    vec4 s = S(c);
    float speed = s.r > 1e-3 ? length(s.gb) / s.r : 0.0;
    float pool = (1.0 - smoothstep(0.01, 0.05, grad)) * smoothstep(0.05, 0.3, h);
    float density = clamp(t + 0.3 * pool - 0.25 * smoothstep(0.3, 2.0, speed), 0.0, 1.0);
    vec3 rgb = mix(PAPER, INDIGO, density);
    float grain = 0.65 * vnoise(world * 0.9) + 0.35 * vnoise(world * 2.1 + 31.0);
    float a = u_opacity * cover * mix(0.3, 0.8, density) * (1.0 + 0.2 * (grain - 0.5));
    // foam: faint white blotches, foam thresholded against noise so the edges are soft and irregular
    float foam = texture(u_foam, v_cell / vec2(u_size)).r;
    float blotch = smoothstep(0.35, 0.6, foam * (0.6 + 0.8 * vnoise(world * 0.35 + 7.0)));
    rgb = mix(rgb, vec3(1.0), 0.6 * blotch);
    if ((maskAt(c) & 1) != 0) { rgb = mix(rgb, vec3(0.38, 0.34, 0.48), 0.7); a *= 0.55; }
    col = vec4(rgb * a, a) + col * (1.0 - a);
  }
  if (col.a <= 0.0) discard;
  o = col;
}
`;
