// GLSL ES 3.00 sources. Grid convention: texel (i, j) is cell column i, row j,
// rows increase southward (mercator y). Face fluxes are stored per cell:
// state.g = qx through the cell's east face (+ = eastward),
// state.b = qy through the cell's south face (+ = southward). Units m^2/s.
//
// Texture channel packing:
//   state     RGBA32F ping-pong  r = water depth h (m), g = qx (east face), b = qy (south face), a = unused (passed through)
//   bed       RGBA32F            r = effective bed elevation z (m): DEM, lowered by the bridge/channel override,
//                                    plus the obstacle dz; g = blocked (0/1); b = Manning n (s/m^(1/3));
//                                a = raw DEM elevation (m), kept so overlays and the sea sink see the unmodified ground
//   foam      R16F ping-pong     r = foam amount 0..1 (linear filtering, so it can be sampled between cells)
//   particles RGBA32F ping-pong  xy = position in cells, z = age in frames, w = speed (m/s) at the last update
//
// Simulation passes (FLUX_FS, DEPTH_FS, REDUCE_FS, ...) draw a full-screen triangle into a grid-sized target, so
// each fragment is one cell and gl_FragCoord.xy - 0.5 is its (i, j). Display passes (WATER_*) draw the grid quad
// through the map's projection and look cells up from the interpolated v_cell.

/** Common preamble: GLSL ES 3.00, full precision everywhere (depths and fluxes live in 32-bit float targets). */
const HEAD = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;

/** Full-screen triangle; fragment shaders work in cell space via gl_FragCoord. */
export const FULLSCREEN_VS = `${HEAD}
layout(location = 0) in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
`;

/**
 * Shared by every pass that reads the simulation: the state and bed samplers, the grid size, gravity, a bounds test
 * and unfiltered texel accessors S() (state) and B() (bed).
 */
const CELL_HELPERS = /* glsl */ `
uniform sampler2D u_state;
uniform sampler2D u_bed;
uniform ivec2 u_size;
const float G = 9.81;
bool inside(ivec2 c) { return c.x >= 0 && c.y >= 0 && c.x < u_size.x && c.y < u_size.y; }
vec4 S(ivec2 c) { return texelFetch(u_state, c, 0); }
vec4 B(ivec2 c) { return texelFetch(u_bed, c, 0); }
// cell-centred velocity: average of the fluxes on both faces of each axis, over depth s.r
// (the west/north face fluxes live in the neighbouring cells; at the grid edge the cell's own east/south flux is reused)
vec2 cellVel(ivec2 c, vec4 s) {
  float qW = inside(c - ivec2(1, 0)) ? S(c - ivec2(1, 0)).g : s.g;
  float qN = inside(c - ivec2(0, 1)) ? S(c - ivec2(0, 1)).b : s.b;
  return 0.5 * vec2(qW + s.g, qN + s.b) / s.r;
}
`;

/**
 * Draws one Terrarium tile (possibly an overzoomed parent) into the R32F elevation target.
 * a_pos is the unit quad; it is scaled to the requested tile's footprint in cells and mapped to clip space so that
 * framebuffer row j is grid row j. Tiles partly outside the grid are simply clipped.
 */
export const DEM_VS = `${HEAD}
layout(location = 0) in vec2 a_pos;
uniform vec2 u_origin;   // requested tile origin in cells
uniform float u_extent;  // requested tile size in cells
uniform vec2 u_gridSize;
void main() {
  vec2 cell = u_origin + a_pos * u_extent;
  gl_Position = vec4(cell / u_gridSize * 2.0 - 1.0, 0.0, 1.0);
}
`;

/**
 * Terrarium decoding: elevation (m) = R * 256 + G + B / 256 - 32768, with R, G, B the raw bytes.
 * The tile texture is uploaded without premultiplication or colour-space conversion and sampled NEAREST: the four
 * neighbouring pixels are decoded first and then interpolated bilinearly, because interpolating the encoded bytes
 * would mix the high and low bytes. When the requested tile was missing, u_srcOrigin/u_srcExtent describe the ancestor
 * tile that was fetched instead (overzoom), so its pixels are stretched over the smaller requested footprint.
 */
export const DEM_FS = `${HEAD}
uniform sampler2D u_tile;
uniform vec2 u_srcOrigin;  // origin of the tile actually fetched, in cells
uniform float u_srcExtent;
out vec4 o;
float dec(ivec2 p, ivec2 n) {
  vec3 c = texelFetch(u_tile, clamp(p, ivec2(0), n - 1), 0).rgb * 255.0;
  return c.r * 256.0 + c.g + c.b / 256.0 - 32768.0;
}
void main() {
  ivec2 n = textureSize(u_tile, 0);
  // cell centre -> source tile pixel coordinates; -0.5 so integer values land on pixel centres
  vec2 tp = (gl_FragCoord.xy - u_srcOrigin) / u_srcExtent * vec2(n) - 0.5;
  ivec2 i = ivec2(floor(tp));
  vec2 f = tp - floor(tp);
  float e = mix(mix(dec(i, n), dec(i + ivec2(1, 0), n), f.x),
                mix(dec(i + ivec2(0, 1), n), dec(i + ivec2(1, 1), n), f.x), f.y);
  o = vec4(e, 0.0, 0.0, 1.0);
}
`;

/**
 * bed = (effective bed z, blocked, manning n, raw DEM)
 * Combines the DEM, the bridge/channel override (channels.ts) and the obstacle raster (obstacles.ts) once per grid or
 * whenever an input changes. The override is absolute elevation and can only lower the bed, by at most u_maxCut.
 * Obstacle raster bytes: R >= 128 blocks the cell; G = 128 + dz / 0.05 (so dz spans about +-6.4 m in 5 cm steps);
 * B = Manning n * 1000, with 0 meaning "use the background n from the slider".
 */
export const BED_FS = `${HEAD}
uniform sampler2D u_dem;
uniform sampler2D u_obs;
uniform sampler2D u_ov;  // absolute bed override (bridge breaching); huge = none
uniform float u_useObs;
uniform float u_useOv;
uniform float u_maxCut;
uniform float u_baseN;
out vec4 o;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  float dem = texelFetch(u_dem, c, 0).r;
  float base = u_useOv > 0.5 ? max(min(dem, texelFetch(u_ov, c, 0).r), dem - u_maxCut) : dem;
  vec4 ob = texelFetch(u_obs, c, 0) * 255.0;
  float blocked = u_useObs * step(127.5, ob.r);
  float dz = u_useObs * (ob.g - 128.0) * 0.05;
  float n = (u_useObs > 0.5 && ob.b > 0.5) ? ob.b / 1000.0 : u_baseN;
  o = vec4(base + dz, blocked, n, dem);
}
`;

/**
 * Local-inertial momentum update (Bates 2010 / de Almeida 2012 q-centred scheme).
 * Each fragment updates the two faces it owns (east -> state.g, south -> state.b). Per face:
 *   q_avg  = theta * q + (1 - theta) / 2 * (q_up + q_down)          (de Almeida smoothing of the old flux)
 *   q_new  = (q_avg - g * h_f * dt * (eta1 - eta0) / dx) / (1 + g * dt * n^2 * |q| / h_f^(7/3))
 * where eta = h + z is the water surface, h_f = max(eta0, eta1) - max(z0, z1) the depth of water that can cross the
 * face, and n the face-averaged Manning roughness. The friction term sits in the denominator (semi-implicit), which
 * keeps very shallow flow stable. theta = 0.8 adds a little diffusion that suppresses checkerboard oscillations.
 * Faces touching a blocked cell carry no flux. Depth itself is not changed here; DEPTH_FS applies the new fluxes.
 */
export const FLUX_FS = `${HEAD}
${CELL_HELPERS}
uniform float u_dt;
uniform float u_dx;
uniform float u_theta;
uniform float u_vmax;
out vec4 o;

// Open boundary: water leaves through the grid edge at the shallow-water wave speed, h * sqrt(g h) (m^2/s),
// subject to the same 1/4-of-the-cell positivity limit as interior faces.
float outfall(float h, float lim) { return h < 1e-4 ? 0.0 : min(h * sqrt(G * h), h * lim); }

// Face between c0 and its east or south neighbour c1. q is the face's current flux; qUp/qDown are the fluxes on the
// previous and next faces along the same axis (for theta averaging).
float faceFlux(ivec2 c0, ivec2 c1, float q, float qUp, float qDown) {
  vec4 s0 = S(c0), b0 = B(c0);
  // q * dt / dx is the depth moved by one step, so |q| <= h * lim moves at most h / 4
  float lim = 0.25 * u_dx / u_dt;
  if (b0.g > 0.5) return 0.0;
  if (!inside(c1)) return outfall(s0.r, lim);
  vec4 s1 = S(c1), b1 = B(c1);
  if (b1.g > 0.5) return 0.0;
  float eta0 = s0.r + b0.r, eta1 = s1.r + b1.r;
  float hf = max(eta0, eta1) - max(b0.r, b1.r);
  if (hf <= 1e-4) return 0.0;
  float n = 0.5 * (b0.b + b1.b);
  float qa = u_theta * q + 0.5 * (1.0 - u_theta) * (qUp + qDown);
  float qn = (qa - G * hf * u_dt * (eta1 - eta0) / u_dx)
           / (1.0 + G * u_dt * n * n * abs(q) / pow(hf, 7.0 / 3.0));
  // cap the face velocity (q / h_f) at u_vmax as a safety net against spikes on steep wet/dry fronts
  qn = clamp(qn, -u_vmax * hf, u_vmax * hf);
  // positivity: a face may drain at most 1/4 of its upwind cell per step
  return qn > 0.0 ? min(qn, s0.r * lim) : max(qn, -s1.r * lim);
}

void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = S(c);
  ivec2 ex = ivec2(1, 0), ey = ivec2(0, 1);
  // for this cell's east face the neighbouring x-faces are its west face (stored in c - ex) and the east face of
  // c + ex; likewise for the south face in y. Missing neighbours at the edge reuse the face's own flux.
  float qxW = inside(c - ex) ? S(c - ex).g : s.g;
  float qxE = inside(c + ex) ? S(c + ex).g : s.g;
  float qyN = inside(c - ey) ? S(c - ey).b : s.b;
  float qyS = inside(c + ey) ? S(c + ey).b : s.b;
  float qx = faceFlux(c, c + ex, s.g, qxW, qxE);
  float qy = faceFlux(c, c + ey, s.b, qyN, qyS);
  o = vec4(s.r, qx, qy, s.a);
}
`;

/**
 * Continuity update + sources/sinks, using the fluxes FLUX_FS just wrote:
 *   h_new = h + dt / dx * (q_west_in - q_east_out + q_north_in - q_south_out) + dt * (sources - infiltration)
 * Inflow through the west/north faces is the neighbour's east/south flux; at the west/north grid edge there is no
 * neighbour, so the face takes the same open-boundary outflow FLUX_FS uses on the east/south edges (negated, since
 * it points out of the grid). Fluxes are passed through unchanged.
 */
export const DEPTH_FS = `${HEAD}
${CELL_HELPERS}
uniform float u_dt;
uniform float u_dx;
uniform float u_rain;     // m/s over the whole grid
uniform vec4 u_pour;      // xy centre (cells), z radius (cells), w rate (m/s)
uniform vec4 u_box;       // xy min, zw max (cells)
uniform float u_boxRate;  // m/s inside u_box
uniform float u_infil;    // m/s
uniform float u_seaSink;  // 1 = cells with DEM <= 0 drain
out vec4 o;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = S(c), b = B(c);
  float lim = 0.25 * u_dx / u_dt;
  float out0 = (b.g > 0.5 || s.r < 1e-4) ? 0.0 : min(s.r * sqrt(G * s.r), s.r * lim);
  ivec2 ex = ivec2(1, 0), ey = ivec2(0, 1);
  float qW = inside(c - ex) ? S(c - ex).g : -out0;
  float qN = inside(c - ey) ? S(c - ey).b : -out0;
  float h = s.r + u_dt / u_dx * (qW - s.g + qN - s.b);
  float src = u_rain;
  if (u_pour.w > 0.0) {
    // full rate out to 0.6 of the brush radius, then a smooth falloff to zero at the radius
    float d = distance(vec2(c) + 0.5, u_pour.xy);
    src += u_pour.w * (1.0 - smoothstep(0.6 * u_pour.z, u_pour.z, d));
  }
  if (u_boxRate > 0.0) {
    vec2 p = vec2(c) + 0.5;
    if (all(greaterThanEqual(p, u_box.xy)) && all(lessThanEqual(p, u_box.zw))) src += u_boxRate;
  }
  // infiltration is a constant loss rate; the max() below stops it taking a cell below zero
  h += u_dt * (src - u_infil);
  // blocked cells never hold water; the sea sink drains cells whose raw DEM is at or below sea level
  if (b.g > 0.5 || (u_seaSink > 0.5 && b.a <= 0.0)) h = 0.0;
  o = vec4(max(h, 0.0), s.g, s.b, s.a);
}
`;

/**
 * 4x4 block reduction: (max wave speed, max depth, sum depth, wet cell count).
 * Run as a pyramid: each level shrinks the previous one by 4 in each axis (ceil) until a single texel holds the
 * totals for the whole grid. The first level (u_first = 1) reads the state texture and turns each cell into
 * (sqrt(g h) + |u|, h, h, wet); later levels combine their inputs with max, max, sum, sum.
 * |u| is the larger of the two face fluxes over depth, a cheap per-cell speed estimate for the CFL limit.
 */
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

/**
 * Carry water state from the previous grid to a new one (aligned power-of-two cells).
 * Because both grids are snapped to power-of-two mercator cells, each new cell covers either part of one old cell
 * (u_scale <= 1, zooming in or panning: copy that cell) or exactly k x k old cells (u_scale = k > 1, zooming out:
 * average them, which conserves volume). Fluxes are per unit width, so they are copied/averaged the same way; they
 * only approximately match the new faces, which the momentum update corrects within a few steps. Cells outside the
 * old grid start dry.
 */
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
 * Advects the flow-tracer particles, one texel per particle (see the channel packing at the top). Positions move by
 * the cell-centred velocity times u_advect, so one frame covers the simulated time that elapsed; the step is clamped
 * to 1.5 cells so a particle can't skip across a cell or an obstacle. A particle respawns at a random cell, with a
 * random age in [0, maxAge / 2) and speed 0 (invisible until it next moves), when it leaves the grid, grows too
 * old, or sits in water shallower than u_minDepth or slower than 1 mm/s.
 */
export const PARTICLE_UPDATE_FS = `${HEAD}
${CELL_HELPERS}
uniform sampler2D u_particles;
uniform float u_advect;   // simulated seconds advected this frame / dx  (cells per (m/s))
uniform float u_minDepth;
uniform float u_seed;
uniform float u_maxAge;
out vec4 o;
// cheap 2D -> [0, 1) hash (Dave Hoskins' hash12), seeded per frame through u_seed
float hash(vec2 p) {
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
    vec2 r = vec2(hash(gl_FragCoord.xy + u_seed), hash(gl_FragCoord.yx * 1.7 + u_seed * 0.37));
    o = vec4(r * vec2(u_size), hash(gl_FragCoord.xy * 3.1 + u_seed) * u_maxAge * 0.5, 0.0);
    return;
  }
  vec2 step_ = vel * u_advect;
  float m = max(abs(step_.x), abs(step_.y));
  if (m > 1.5) step_ *= 1.5 / m;
  o = vec4(p.xy + step_, p.z + 1.0, speed);
}
`;

/**
 * Each particle is a soft streak along the local flow, longer and wider the faster the water moves.
 * Attribute-less: draw 6 vertices per particle; gl_VertexID / 6 picks the particle texel and gl_VertexID % 6 the
 * corner of its two triangles. The streak is built in screen pixels so its size doesn't depend on zoom or pitch:
 * the head (particle position) and a point one cell back along the flow are projected, giving the on-screen flow
 * axis; the quad then extends `len` pixels behind the head and `wid` pixels to each side (plus `wid` past both ends
 * for rounded caps). v_cell maps each vertex back into cell space so the fragment shader can test the water below.
 */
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
// quad corners: x = 0 at the tail, 1 at the head; y = -1 / +1 across the streak
const vec2 Q[6] = vec2[6](vec2(0, -1), vec2(1, -1), vec2(0, 1), vec2(0, 1), vec2(1, -1), vec2(1, 1));
void main() {
  ivec2 n = textureSize(u_particles, 0);
  int id = gl_VertexID / 6;
  vec4 p = texelFetch(u_particles, ivec2(id % n.x, id / n.x), 0);
  float age = p.z / u_maxAge;
  // brighter when faster; fade in over the first 10% of the particle's life and out over the last 20%
  v_alpha = p.w > 0.0 ? clamp(0.25 + p.w / 1.5, 0.0, 1.0) * smoothstep(0.0, 0.1, age) * (1.0 - smoothstep(0.8, 1.0, age)) : 0.0;
  v_alpha *= u_density;
  if (v_alpha <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }  // outside the clip volume: culled
  ivec2 pc = clamp(ivec2(floor(p.xy)), ivec2(0), u_size - 1);
  vec4 s = S(pc);
  vec2 v = s.r > 1e-3 ? cellVel(pc, s) : vec2(0.0);
  vec2 dir = length(v) > 1e-6 ? normalize(v) : vec2(1.0, 0.0);
  vec4 head = u_matrix * vec4(p.xy / u_gridSize, 0.0, 1.0);
  vec4 back = u_matrix * vec4((p.xy - dir) / u_gridSize, 0.0, 1.0);
  vec2 hs = head.xy / head.w * 0.5 * u_viewport;
  vec2 d = hs - back.xy / back.w * 0.5 * u_viewport;
  vec2 ax = length(d) > 1e-4 ? normalize(d) : vec2(1.0, 0.0);
  float len = mix(2.0, 14.0, smoothstep(0.05, 2.0, p.w)) * u_dpr;
  float wid = mix(1.0, 2.4, smoothstep(0.1, 2.0, p.w)) * u_dpr;
  vec2 q = Q[gl_VertexID % 6];
  v_uv = q;
  float along = mix(-len, 0.0, q.x) + (2.0 * q.x - 1.0) * wid;
  v_cell = p.xy + dir * along / max(length(d), 1e-4);
  vec2 px = hs + ax * along + vec2(-ax.y, ax.x) * q.y * wid;
  // back to clip space at the head's depth and w, so the streak stays put under the map's perspective
  gl_Position = vec4(px / (0.5 * u_viewport) * head.w, head.z, head.w);
}
`;

/** Premultiplied white streak; pixels over cells shallower than the Show depth cutoff are dropped. */
export const PARTICLE_FS = `${HEAD}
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
  // semi-Lagrangian advection: fetch the foam from where this water was u_dt ago (bilinear, the texture is LINEAR)
  float f = texture(u_foam, (vec2(c) + 0.5 - v * u_dt / u_dx) / vec2(u_size)).r;
  float speed = length(v);
  // Froude number: > 1 is supercritical flow; foam starts forming from 1.5
  float fr = speed / sqrt(G * s.r);
  // velocity difference (m/s) across the cell in x plus in y: high at jumps, wakes and flow squeezing past obstacles
  float shear = length(vel(c + ivec2(1, 0)) - vel(c - ivec2(1, 0))) + length(vel(c + ivec2(0, 1)) - vel(c - ivec2(0, 1)));
  // both sources only count where the water is fast (0.3-1 m/s ramp) and not a thin film (3-10 cm ramp)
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
 * Transmittance model: with Fresnel reflectance F at the view angle and per-channel extinction sigma,
 *   pass 0 writes trans = T * (1 - F), T = exp(-sigma * h), and the blend (ZERO, SRC_COLOR) leaves map * trans;
 *   pass 1 adds body * (1 - T) * (1 - F) (light scattered back out of the water column) + sky * F + glint
 *   with alpha 0, so it is pure additive light (only the obstacle overlay has alpha and covers the map).
 * Both terms are blended by `cover` (fade-in above the Show depth cutoff); foam replaces both with off-white.
 * The surface normal adds a flow-map ripple texture (noise anchored to the ground, dragged along the velocity) to
 * the slope of the water surface. Wet ground at the soaked fringe and under the water is darkened in pass 0.
 */
export const WATER_REAL_FS = `${HEAD}
${CELL_HELPERS}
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
// water surface elevation h + z at c
float eta(ivec2 c, float fallback) {
  c = clamp(c, ivec2(0), u_size - 1);
  float h = S(c).r;
  // dry or blocked neighbours would read as cliffs, so treat them as level with this cell
  return (h < u_minDepth || B(c).g > 0.5) ? fallback : h + B(c).r;
}
void main() {
  // bilinear depth between cell centres (centres sit at +0.5), so the water's edge is smooth rather than blocky
  vec2 p = v_cell - 0.5;
  ivec2 i = ivec2(floor(p));
  vec2 f = p - floor(p);
  float h = mix(mix(H(i), H(i + ivec2(1, 0)), f.x), mix(H(i + ivec2(0, 1)), H(i + ivec2(1, 1)), f.x), f.y);
  ivec2 c = clamp(ivec2(floor(v_cell)), ivec2(0), u_size - 1);

  float cover = smoothstep(u_minDepth, u_minDepth * 1.5, h);
  float damp = smoothstep(u_minDepth * 0.1, u_minDepth, h);  // wet ground under a thin film looks darker

  vec3 trans = vec3(1.0), add = vec3(0.0);
  if (cover > 0.0) {
    // central differences of the surface; grid rows run south, so north is -y
    float e0 = S(c).r + B(c).r;
    float dEast = (eta(c + ivec2(1, 0), e0) - eta(c - ivec2(1, 0), e0)) / (2.0 * u_dx);
    float dNorth = -(eta(c + ivec2(0, 1), e0) - eta(c - ivec2(0, 1), e0)) / (2.0 * u_dx);
    // flow map: two copies of the ripple pattern dragged along the flow, each restarting while the other is at full weight
    vec4 sc = S(c);
    vec2 vel = sc.r > 1e-3 ? cellVel(c, sc) : vec2(0.0);
    float spd = length(vel);
    if (spd > 4.0) { vel *= 4.0 / spd; spd = 4.0; }
    vec2 wp = (v_cell + u_cellOrigin) / u_rippleCells, flow = vel / (u_rippleCells * u_dx) * 2.5;
    float ph0 = fract(u_time * 0.4), ph1 = fract(u_time * 0.4 + 0.5), w0 = 1.0 - abs(2.0 * ph0 - 1.0);
    vec2 a0 = wp - flow * ph0, a1 = wp - flow * ph1 + 0.37;
    vec2 rg = (rippleGrad(a0) * w0 + rippleGrad(a1) * (1.0 - w0)) * (0.04 + 0.25 * smoothstep(0.05, 1.5, spd));
    vec3 n = normalize(vec3(-dEast * u_slopeGain - rg.x, -dNorth * u_slopeGain - rg.y, 1.0));
    // Schlick Fresnel with F0 = 0.02 (water); Blinn-Phong glint towards the sun
    float cosV = max(dot(n, u_view), 0.0);
    float F = 0.02 + 0.98 * pow(1.0 - cosV, 5.0);
    vec3 T = exp(-u_sigma * h);
    vec3 hv = normalize(u_sun + u_view);
    float glint = pow(max(dot(n, hv), 0.0), 180.0) * 1.2 * max(u_sun.z, 0.0);
    trans = mix(vec3(1.0), T * (1.0 - F), cover);
    add = cover * (u_body * (1.0 - T) * (1.0 - F) + u_sky * F + vec3(glint));
    // foam is broken up by the same flow-carried ripple noise so it streaks along the current
    float fn = ripples(a0 * 1.7) * w0 + ripples(a1 * 1.7) * (1.0 - w0);
    float foam = cover * 0.8 * smoothstep(0.35, 1.0, texture(u_foam, v_cell / vec2(u_size)).r * (0.5 + fn));
    trans *= 1.0 - 0.85 * foam;
    add = mix(add, vec3(0.9, 0.92, 0.93), foam);
  }
  // wet ground is darker, both at the soaked fringe and under the water itself
  trans *= mix(1.0, 0.72, damp);

  if (u_pass < 0.5) {
    // multiply pass: rgb is the factor applied to the map underneath
    if (all(greaterThan(trans, vec3(0.999)))) discard;
    o = vec4(trans, 1.0);
    return;
  }
  // obstacle overlay: red = blocked, orange = bed raised, teal = bed lowered (channels, burned waterways)
  vec4 obs = vec4(0.0);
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

/**
 * Grid quad for the display passes: a_pos is 0..1 over the grid, v_cell the same point in cells, and u_matrix maps
 * grid units to clip space (grid -> mercator -> the map's or a terrain tile's clip space).
 */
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

/**
 * "Simple" look: one premultiplied-alpha pass. Bilinear depth -> blue ramp (t = 1 - exp(-h / 0.6 m)), whitened where
 * the flow is fast, faded in between the Show depth cutoff and 1.5x it, composited over the obstacle overlay.
 */
export const WATER_FS = `${HEAD}
${CELL_HELPERS}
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
    col = vec4(rgb * a, a) + col * (1.0 - a);
  }
  if (col.a <= 0.0) discard;
  o = col;
}
`;
