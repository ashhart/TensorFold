// Inkling 2's loop on Xe2: the rank-64 gates and the cross-pass message; built with correctly rounded divide and sqrt.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define WG 256
#ifndef HIDDEN
#define HIDDEN 2304 // the widest model width a row is held at: WG work-items, MAXPT columns each
#endif
#define MAXPT ((HIDDEN + WG - 1) / WG)
#define MAXN 9 // states a message attends: the parser's blocks (8) plus the last pass
#define RANK 64
#define GU 2     // ink2_gate_down: 32-input steps whose weight and input reads are in flight together
#define GOR 8    // ink2_gate_out: rows a work-group
#define GD_SG 12 // ink2_gate_down: sub-groups of a work-group, each with its own chain of 32-input steps

#ifndef SUM_AT // the order the sub-group partials of a work-group sum are added in
#define SUM_AT(i, n) (i)
#endif
#ifndef PART_AT // the order the 12 chains of ink2_gate_down are added in
#define PART_AT(p) (p)
#endif
#ifndef J_AT // the order the four 16-input blocks of a rank-64 product are chained in
#define J_AT(j) (j)
#endif
#ifndef BF_OUT // the rounding of the gate's down projection to bf16
#define BF_OUT(x) to_bf(x)
#endif
#ifndef DIV_BY // the divide of a sum of squares by the width, of an exp by the softmax sum
#define DIV_BY(v, d) ((v) / (d))
#endif
#ifndef SCORE // a score from the query dot, 1/rms and 1/sqrt(width)
#define SCORE(dot, r, s) ((dot) * (r) * (s))
#endif
#ifndef STATE_AT // the order the states of a message are added in
#define STATE_AT(j, n) (j)
#endif
#ifndef TERM // a state's term of the message: its weight times the state scaled by its 1/rms
#define TERM(w, x, r) ((w) * ((x) * (r)))
#endif
#ifndef TANH
#define TANH(x) tanh(x)
#endif
#ifndef PACK16 // the DPAS B operand of 16 inputs: bf16(v * r) by the hardware's round to nearest even, even input low
#define PACK16(v, r) as_int8(intel_convert_bfloat1616_as_ushort16((v) * (r)))
#endif
#ifndef RM_AT // where a gate's 1/rms of the message rows is: rm holds `rows` values a gate
#define RM_AT(g, ms, C, rows, row) ((long)(g) * (rows) + (row))
#endif

static inline float bf(ushort v) { return as_float((uint)v << 16); }
static inline ushort to_bf(float f) {
  uint u = as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}

// A sum over the work-group: each sub-group's 16 lanes by the hardware's reduce, then the 16 partials in order.
static inline float blk_sum(float v, local float *sh) {
  v = sub_group_reduce_add(v);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_sub_group_local_id() == 0) sh[get_sub_group_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float s = 0.0f;
  for (int i = 0; i < (int)get_num_sub_groups(); i++) s += sh[SUM_AT(i, (int)get_num_sub_groups())];
  return s;
}

// Gate down: gout[z][row][j] = bf16(sum_k bf16(norm h ++ norm m)[k] D[g0 + z][j][k]), D bf16 [4][64][2C], C % 32 = 0.
KERNEL(GD_SG * 16) void ink2_gate_down(global const float *h, long hs, global const float *rh, long rs, global const float *m,
                                       long ms, global const float *rm, global const ushort *D, global ushort *gout, int g0,
                                       int rows, int C) {
  local float part[GD_SG][8][16]; // DPAS: 8 gate rows (A) x 16 input rows (B); 32-input steps dealt round
  const int t = get_group_id(0), z = get_group_id(2), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int r0 = get_group_id(1) * 16, K = 2 * C;
  if (t * 8 >= RANK || r0 >= rows) return; // groups past the 8 tiles or the rows (a wider grid) have nothing to do
  global const void *Dz = (global const void *)(D + (long)(g0 + z) * RANK * K);
  // a lane past the rows reads row r0 instead: its products land in its own output column, which is not stored
  const int row = r0 + lane < rows ? r0 + lane : r0;
  global const float *hp = h + z * hs + (long)row * C, *mp = m + (long)(g0 + z) * ms + (long)row * C - C;
  const float rr[2] = {rh[z * rs + row], rm[RM_AT(g0 + z, ms, C, rows, row)]};
  float8 a = (float8)(0.0f);
  for (int k0 = sg * 32; k0 < K; k0 += GU * GD_SG * 32) { // GU steps a round: weight reads, then inputs, all in flight
    ushort8 wa[GU][2];
    float16 v[GU][2];
    for (int u = 0; u < GU; u++) {
      const int k = min(k0 + u * GD_SG * 32, K - 32); // a step past K reads the last one again and is not added
      intel_sub_group_2d_block_read_16b_8r16x2c((global void *)Dz, K * 2, RANK, K * 2, (int2)(k, t * 8), (private ushort *)wa[u]);
    }
    for (int u = 0; u < GU; u++) {
      const int k = min(k0 + u * GD_SG * 32, K - 32);
      global const float *p = k < C ? hp + k : mp + k;
      v[u][0] = vload16(0, p);
      v[u][1] = vload16(0, p + 16);
    }
    for (int u = 0; u < GU; u++) {
      const int k = k0 + u * GD_SG * 32;
      if (k >= K) break;
      const float r = rr[k >= C];
      a = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[u][0]), PACK16(v[u][0], r), a);
      a = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[u][1]), PACK16(v[u][1], r), a);
    }
  }
  for (int i = 0; i < 8; i++) part[sg][i][lane] = a[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg >= 8 || r0 + lane >= rows) return;
  float s = part[PART_AT(0)][sg][lane]; // sub-group sg < 8 adds gate row sg's partials in order
  for (int p = 1; p < GD_SG; p++) s += part[PART_AT(p)][sg][lane];
  gout[((long)z * rows + r0 + lane) * RANK + t * 8 + sg] = BF_OUT(s);
}

// The weights of the 16 c a sub-group holds, F and G: every read is issued before the first product.
#define LOAD_FG(fz, gz, c0, wf, wg)                                                                         \
  for (int i = 0; i < 4; i++) {                                                                             \
    const int2 at = (int2)((i & 1) * 32, c0 + (i >> 1) * 8);                                                \
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)fz, RANK * 2, C, RANK * 2, at, (private ushort *)wf[i]); \
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)gz, RANK * 2, C, RANK * 2, at, (private ushort *)wg[i]); \
  }

// Gate up: out[z][row][c] = (1 - tanh(F[c] . g)) h[c] + tanh(G[c] . g) m[c], F and G bf16 [4][C][64].
KERNEL(64) void ink2_gate_out(global const ushort *gin, global const ushort *F, global const ushort *G, global const float *h,
                              long hs, global const float *m, long ms, global float *out, int g0, int rows, int C) {
  local float tr[4][2][GOR][16]; // DPAS: 16 c (F, G rows as A) x GOR rows (B), turned here so a lane takes one c
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), z = get_group_id(2);
  const int c0 = get_group_id(0) * 64 + sg * 16, r0 = get_group_id(1) * GOR;
  if (c0 >= C || r0 >= rows) return;
  global const void *fz = (global const void *)(F + (long)(g0 + z) * C * RANK);
  global const void *gz = (global const void *)(G + (long)(g0 + z) * C * RANK);
  ushort8 wf[4][2], wg[4][2];
  LOAD_FG(fz, gz, c0, wf, wg)
  // a lane past the rows (or past GOR) reads row r0: its sums land in its own column, never read back
  const int row = lane < GOR && r0 + lane < rows ? r0 + lane : r0;
  global const uint *gp = (global const uint *)(gin + ((long)z * rows + row) * RANK);
  int8 x[4];
  for (int j = 0; j < 4; j++) x[j] = as_int8(vload8(j, gp));
  for (int hf = 0; hf < 2; hf++) {
    float8 f = (float8)(0.0f), g = (float8)(0.0f);
    for (int jj = 0; jj < 4; jj++) { // the 64 inputs in order, 16 a product
      const int j = J_AT(jj);
      f = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wf[hf * 2 + j / 2][j & 1]), x[j], f);
      g = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wg[hf * 2 + j / 2][j & 1]), x[j], g);
    }
    if (lane < GOR)
      for (int i = 0; i < 8; i++) {
        tr[sg][0][lane][hf * 8 + i] = f[i];
        tr[sg][1][lane][hf * 8 + i] = g[i];
      }
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  const int c = c0 + lane, nr = min(GOR, rows - r0);
  float hv[GOR], mv[GOR]; // every row's h and m read before the first output
  for (int r = 0; r < GOR; r++) {
    const long rw = r0 + min(r, nr - 1);
    hv[r] = h[z * hs + rw * C + c];
    mv[r] = m[(long)(g0 + z) * ms + rw * C + c];
  }
  for (int r = 0; r < nr; r++)
    out[((long)z * rows + r0 + r) * C + c] = (1.0f - TANH(tr[sg][0][r][lane])) * hv[r] + TANH(tr[sg][1][r][lane]) * mv[r];
}

// Gate up on prompt rows, grid {C / 64, cdiv(R, 16), nz}: ink2_gate_out's sums, whole rows written, a lane 4 c.
KERNEL(64) void ink2_gate_out_p(global const ushort *gin, global const ushort *F, global const ushort *G, global const float *h,
                                long hs, global const float *m, long ms, global float *out, int g0, int rows, int C) {
  local float tr[2][16][64];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), z = get_group_id(2);
  const int cw = get_group_id(0) * 64, c0 = cw + sg * 16, r0 = get_group_id(1) * 16;
  if (r0 >= rows) return;
  global const void *fz = (global const void *)(F + (long)(g0 + z) * C * RANK);
  global const void *gz = (global const void *)(G + (long)(g0 + z) * C * RANK);
  ushort8 wf[4][2], wg[4][2];
  LOAD_FG(fz, gz, c0, wf, wg)
  const int row = r0 + lane < rows ? r0 + lane : r0; // a lane past the rows works on row r0, never read back
  global const uint *gp = (global const uint *)(gin + ((long)z * rows + row) * RANK);
  int8 x[4];
  for (int j = 0; j < 4; j++) x[j] = as_int8(vload8(j, gp));
  for (int hf = 0; hf < 2; hf++) {
    float8 f = (float8)(0.0f), g = (float8)(0.0f);
    for (int jj = 0; jj < 4; jj++) { // the 64 inputs in order, 16 a product
      const int j = J_AT(jj);
      f = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wf[hf * 2 + j / 2][j & 1]), x[j], f);
      g = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wg[hf * 2 + j / 2][j & 1]), x[j], g);
    }
    for (int i = 0; i < 8; i++) {
      tr[0][lane][sg * 16 + hf * 8 + i] = f[i];
      tr[1][lane][sg * 16 + hf * 8 + i] = g[i];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nr = min(16, rows - r0);
  for (int r = sg; r < nr; r += 4) {
    const long rw = r0 + r;
    const float4 hv = vload4(0, h + z * hs + rw * C + cw + lane * 4), mv = vload4(0, m + (long)(g0 + z) * ms + rw * C + cw + lane * 4);
    const float4 fv = vload4(lane, &tr[0][r][0]), gv = vload4(lane, &tr[1][r][0]);
    vstore4((1.0f - TANH(fv)) * hv + TANH(gv) * mv, 0, out + ((long)z * rows + rw) * C + cw + lane * 4);
  }
}

// Cross-pass messages of layers l0..l0+nl-1 per (layer, query, row): attention over the previous pass's states, rinv.
KERNEL(WG) void ink2_message(global const ushort *blocks, long bstride, global const ushort *last, global const float *qa,
                             global const float *qb, global float *out, global float *rinv, int l0, int nblk, int rows, int C) {
  local float sh[16];
  float wts[MAXN], rr[MAXN];
  const int l = l0 + get_group_id(0) / 4, q = get_group_id(0) % 4, lid = get_local_id(0);
  const long row = get_group_id(1);
  // the checkpoint's rows: qa holds query and mlp, qb key and value, a pair a layer; q = 0 query, 1 key, 2 value, 3 mlp
  global const float *qp = q == 0   ? qa + (long)2 * l * C
                           : q == 1 ? qb + (long)2 * l * C
                           : q == 2 ? qb + (long)(2 * l + 1) * C
                                    : qa + (long)(2 * l + 1) * C;
  const int n = nblk + 1;
  // per state: items i, i + 256, ... chain x*x and x*query in order, then blk_sum; score = dot * r * rsqrt(C)
  float sc[MAXN];
  for (int j = 0; j < n; j++) {
    float v0 = 0.0f, v1 = 0.0f;
    for (int c = lid; c < C; c += WG) {
      const float x = j < nblk ? bf(blocks[j * bstride + row * C + c]) : bf(last[row * C + c]);
      v0 += x * x;
      v1 += x * qp[c];
    }
    v0 = blk_sum(v0, sh);
    v1 = blk_sum(v1, sh);
    const float r = rsqrt(DIV_BY(v0, C) + 1e-6f);
    rr[j] = r;
    sc[j] = SCORE(v1, r, rsqrt((float)C));
  }
  // fp32 softmax over the states: max, then the sum of exp in order, then each exp / sum
  float mx = -INFINITY, t = 0.0f;
  for (int j = 0; j < n; j++) mx = fmax(mx, sc[j]);
  for (int j = 0; j < n; j++) t += exp(sc[j] - mx);
  for (int j = 0; j < n; j++) wts[j] = DIV_BY(exp(sc[j] - mx), t);
  // m[c] = states added in order j of w * (x * r); rinv from the sum of m*m over items i, i + 256, ...
  float s = 0.0f;
  float mv[MAXPT];
  for (int k = 0; k < MAXPT; k++) {
    const int c = lid + k * WG;
    float x = 0.0f;
    if (c < C) {
      for (int jj = 0; jj < n; jj++) {
        const int j = STATE_AT(jj, n);
        x += TERM(wts[j], j < nblk ? bf(blocks[j * bstride + row * C + c]) : bf(last[row * C + c]), rr[j]);
      }
    }
    mv[k] = x;
    s += x * x;
  }
  s = blk_sum(s, sh);
  const int o = get_group_id(0);
  for (int k = 0; k < MAXPT; k++) {
    const int c = lid + k * WG;
    if (c < C) out[((long)o * rows + row) * C + c] = mv[k];
  }
  if (lid == 0) rinv[(long)o * rows + row] = rsqrt(DIV_BY(s, C) + 1e-6f);
}
