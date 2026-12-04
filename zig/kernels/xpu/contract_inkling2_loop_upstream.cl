// ink-xpu-baseline's loop kernels as shipped, comments stripped, the proj include left out.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable
#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define WG 256
#define MAXPT 9
#define MAXN 9
#define RANK 64
#define GU 2
#define GOR 8
static inline float bf(ushort v) { return as_float((uint)v << 16); }
static inline ushort to_bf(float f) {
  uint u = as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}
static inline float bfr(float f) { return bf(to_bf(f)); }
static inline float8 ld8(global const ushort *p) { return as_float8(convert_uint8(vload8(0, p)) << 16); }
static inline float blk_sum(float v, local float *sh) {
  v = sub_group_reduce_add(v);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_sub_group_local_id() == 0) sh[get_sub_group_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float s = 0.0f;
  for (int i = 0; i < (int)get_num_sub_groups(); i++) s += sh[i];
  return s;
}
static inline int8 pack16(float16 v, float r) { return as_int8(intel_convert_bfloat1616_as_ushort16(v * r)); }
KERNEL(192) void ink2_gate_down(global const float *h, long hs, global const float *rh, long rs, global const float *m, long ms,
                                global const float *rm, global const ushort *D, global ushort *gout, int g0, int rows, int C) {
  local float part[12][8][16];
  const int t = get_group_id(0), z = get_group_id(2), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int r0 = get_group_id(1) * 16, K = 2 * C;
  if (t * 8 >= RANK || r0 >= rows) return;
  global const void *Dz = (global const void *)(D + (long)(g0 + z) * RANK * K);
  const int row = r0 + lane < rows ? r0 + lane : r0;
  global const float *hp = h + z * hs + (long)row * C, *mp = m + (long)(g0 + z) * ms + (long)row * C - C;
  const float rr[2] = {rh[z * rs + row], rm[(long)(g0 + z) * rows + row]};
  float8 a = (float8)(0.0f);
  for (int k0 = sg * 32; k0 < K; k0 += GU * 12 * 32) {
    ushort8 wa[GU][2];
    float16 v[GU][2];
    for (int u = 0; u < GU; u++) {
      const int k = min(k0 + u * 12 * 32, K - 32);
      intel_sub_group_2d_block_read_16b_8r16x2c((global void *)Dz, K * 2, RANK, K * 2, (int2)(k, t * 8), (private ushort *)wa[u]);
    }
    for (int u = 0; u < GU; u++) {
      const int k = min(k0 + u * 12 * 32, K - 32);
      global const float *p = k < C ? hp + k : mp + k;
      v[u][0] = vload16(0, p);
      v[u][1] = vload16(0, p + 16);
    }
    for (int u = 0; u < GU; u++) {
      const int k = k0 + u * 12 * 32;
      if (k >= K) break;
      const float r = rr[k >= C];
      a = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[u][0]), pack16(v[u][0], r), a);
      a = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[u][1]), pack16(v[u][1], r), a);
    }
  }
  for (int i = 0; i < 8; i++) part[sg][i][lane] = a[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg >= 8 || r0 + lane >= rows) return;
  float s = part[0][sg][lane];
  for (int p = 1; p < 12; p++) s += part[p][sg][lane];
  gout[((long)z * rows + r0 + lane) * RANK + t * 8 + sg] = to_bf(s);
}
KERNEL(64) void ink2_gate_out(global const ushort *gin, global const ushort *F, global const ushort *G, global const float *h, long hs,
                              global const float *m, long ms, global float *out, int g0, int rows, int C) {
  local float tr[4][2][GOR][16];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), z = get_group_id(2);
  const int c0 = get_group_id(0) * 64 + sg * 16, r0 = get_group_id(1) * GOR;
  if (c0 >= C || r0 >= rows) return;
  global const void *fz = (global const void *)(F + (long)(g0 + z) * C * RANK);
  global const void *gz = (global const void *)(G + (long)(g0 + z) * C * RANK);
  ushort8 wf[4][2], wg[4][2];
  for (int i = 0; i < 4; i++) {
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)fz, RANK * 2, C, RANK * 2, (int2)((i & 1) * 32, c0 + (i >> 1) * 8), (private ushort *)wf[i]);
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)gz, RANK * 2, C, RANK * 2, (int2)((i & 1) * 32, c0 + (i >> 1) * 8), (private ushort *)wg[i]);
  }
  const int row = lane < GOR && r0 + lane < rows ? r0 + lane : r0;
  global const uint *gp = (global const uint *)(gin + ((long)z * rows + row) * RANK);
  int8 x[4];
  for (int j = 0; j < 4; j++) x[j] = as_int8(vload8(j, gp));
  for (int hf = 0; hf < 2; hf++) {
    float8 f = (float8)(0.0f), g = (float8)(0.0f);
    for (int j = 0; j < 4; j++) {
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
  float hv[GOR], mv[GOR];
  for (int r = 0; r < GOR; r++) {
    const long rw = r0 + min(r, nr - 1);
    hv[r] = h[z * hs + rw * C + c];
    mv[r] = m[(long)(g0 + z) * ms + rw * C + c];
  }
  for (int r = 0; r < nr; r++)
    out[((long)z * rows + r0 + r) * C + c] = (1.0f - tanh(tr[sg][0][r][lane])) * hv[r] + tanh(tr[sg][1][r][lane]) * mv[r];
}
KERNEL(64) void ink2_gate_out_p(global const ushort *gin, global const ushort *F, global const ushort *G, global const float *h, long hs,
                                global const float *m, long ms, global float *out, int g0, int rows, int C) {
  local float tr[2][16][64];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), z = get_group_id(2);
  const int cw = get_group_id(0) * 64, c0 = cw + sg * 16, r0 = get_group_id(1) * 16;
  if (r0 >= rows) return;
  global const void *fz = (global const void *)(F + (long)(g0 + z) * C * RANK);
  global const void *gz = (global const void *)(G + (long)(g0 + z) * C * RANK);
  ushort8 wf[4][2], wg[4][2];
  for (int i = 0; i < 4; i++) {
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)fz, RANK * 2, C, RANK * 2, (int2)((i & 1) * 32, c0 + (i >> 1) * 8), (private ushort *)wf[i]);
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)gz, RANK * 2, C, RANK * 2, (int2)((i & 1) * 32, c0 + (i >> 1) * 8), (private ushort *)wg[i]);
  }
  const int row = r0 + lane < rows ? r0 + lane : r0;
  global const uint *gp = (global const uint *)(gin + ((long)z * rows + row) * RANK);
  int8 x[4];
  for (int j = 0; j < 4; j++) x[j] = as_int8(vload8(j, gp));
  for (int hf = 0; hf < 2; hf++) {
    float8 f = (float8)(0.0f), g = (float8)(0.0f);
    for (int j = 0; j < 4; j++) {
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
    vstore4((1.0f - tanh(fv)) * hv + tanh(gv) * mv, 0, out + ((long)z * rows + rw) * C + cw + lane * 4);
  }
}
KERNEL(WG) void ink2_message(global const ushort *blocks, long bstride, global const ushort *last, global const float *qa,
                             global const float *qb, global float *out, global float *rinv, int l0, int nblk, int rows, int C) {
  local float sh[16];
  float wts[MAXN], rr[MAXN];
  const int l = l0 + get_group_id(0) / 4, q = get_group_id(0) % 4, lid = get_local_id(0);
  const long row = get_group_id(1);
  global const float *qp = q == 0 ? qa + (long)2 * l * C : q == 1 ? qb + (long)2 * l * C : q == 2 ? qb + (long)(2 * l + 1) * C : qa + (long)(2 * l + 1) * C;
  const int n = nblk + 1;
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
    const float r = rsqrt(v0 / C + 1e-6f);
    rr[j] = r;
    sc[j] = v1 * r * rsqrt((float)C);
  }
  float mx = -INFINITY, t = 0.0f;
  for (int j = 0; j < n; j++) mx = fmax(mx, sc[j]);
  for (int j = 0; j < n; j++) t += exp(sc[j] - mx);
  for (int j = 0; j < n; j++) wts[j] = exp(sc[j] - mx) / t;
  float s = 0.0f;
  float mv[MAXPT];
  for (int k = 0; k < MAXPT; k++) {
    const int c = lid + k * WG;
    float x = 0.0f;
    if (c < C) {
      for (int j = 0; j < n; j++) x += wts[j] * ((j < nblk ? bf(blocks[j * bstride + row * C + c]) : bf(last[row * C + c])) * rr[j]);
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
  if (lid == 0) rinv[(long)o * rows + row] = rsqrt(s / C + 1e-6f);
}
