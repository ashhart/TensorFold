// Qwen3.8 Flash Next / Qwen4-35B chunked-WY Gated DeltaNet prefill for Intel Xe2 (XPU_GDN_CHUNK=1).

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))
#define UNROLL __attribute__((opencl_unroll_hint))

#define CK 64 // chunk rows
#define DK 128 // key and value head width
// Element (i, j) of the 64 x 64 SLM matrix of fn_gdn_chunk_prep, rows skewed by i: a row read (16 lanes, j = j0 +
#define AT(i, j) ((i) * CK + (((i) + (j)) & (CK - 1)))

// Scratch of one (chunk c, value head hv), ch = c * NV + hv (see xpu_state.zig GdnChunkScratch):
#define WT_CH (8 * 8 * 256)
#define QKT_CH (8 * 4 * 256)
#define UT_CH (CK * DK)
#define DV_CH (2 * CK)

INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE ushort lo_bf(float x, ushort hi) { return to_bf(x - bf(hi)); }
// Two values as one VNNI dword of a B tile: the even K row in the low half.
INLINE uint pack2(ushort a, ushort b) { return (uint)a | ((uint)b << 16); }

#define DPAS(a, b, c) intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a), as_int8(b), c)
#define DPAS3(ah, al, bh, bl, c) DPAS(ah, bh, DPAS(al, bh, DPAS(ah, bl, c)))

// Dword p of a B tile column holds K rows 2p and 2p + 1: the hi and the lo parts of two f32 values.
INLINE uint hi2(const float x0, const float x1) { return pack2(to_bf(x0), to_bf(x1)); }
INLINE uint lo2(const float x0, const float x1) { return pack2(lo_bf(x0, to_bf(x0)), lo_bf(x1, to_bf(x1))); }

// Lane l gets p[l] (one 64-byte block read; p is 64-byte aligned).
INLINE float ld16(const global float *p) { return as_float(intel_sub_group_block_read((const global uint *)p)); }
INLINE void st16(global float *p, const float x) { intel_sub_group_block_write((global uint *)p, as_uint(x)); }

// Component k (uniform) of v: a 64-vector holds element 16 k + lane in component k.
INLINE float pick4(const float4 v, const int k) { return k == 0 ? v.s0 : (k == 1 ? v.s1 : (k == 2 ? v.s2 : v.s3)); }

// ---- fn_gdn_chunk_prep: section 4 helpers. T[i][j] (i > j) lives at AT(j, i), L[i][j] (i > j) at AT(i, j). ----

// x[r] += sum_{p = 0..15} L[16 a + r][16 b + p] T[16 b + p][16 c + lane], p ascending for each r. T_bb (b == c) is
INLINE float16 tmm_acc(float16 x, const local float *mat, const int a, const int b, const int c, const int lane) {
  float16 lr, tc;
  UNROLL for (int r = 0; r < 16; r++) lr[r] = mat[AT(16 * a + r, 16 * b + lane)];
  UNROLL for (int p = 0; p < 16; p++) {
    const float s = mat[AT(16 * c + lane, 16 * b + p)];
    tc[p] = b != c || p > lane ? s : (p == lane ? 1.0f : 0.0f);
  }
  UNROLL for (int p = 0; p < 16; p++) {
    UNROLL for (int r = 0; r < 16; r++) x[r] = fma(sub_group_broadcast(lr[r], p), tc[p], x[r]);
  }
  return x;
}

// T_ac = -T_aa X: T[16 a + r][16 c + lane] = -sum_{p = 0..r} T[16 a + r][16 a + p] X[p][lane] (p ascending; the
INLINE void tmm_store(local float *mat, const float16 x, const int a, const int c, const int lane) {
  float16 y;
  UNROLL for (int r = 0; r < 16; r++) {
    const float s = mat[AT(16 * a + lane, 16 * a + r)];
    const float tr = lane < r ? s : (lane == r ? 1.0f : 0.0f); // lane p: T[16 a + r][16 a + p]
    float acc = 0.0f;
    UNROLL for (int p = 0; p <= r; p++) acc = fma(sub_group_broadcast(tr, p), x[p], acc);
    y[r] = -acc;
  }
  UNROLL for (int r = 0; r < 16; r++) mat[AT(16 * c + lane, 16 * a + r)] = y[r];
}

// Grid: (n_chunks, NV), WG = 128 (8 sub-groups); work-group (c, hv) prepares chunk c of value head hv.
KERNEL(128) void fn_gdn_chunk_prep(global const float *qn, global const float *kn, global const float *v,
                                   global const float *gb, global ushort *WT, global float *UT, global ushort *QKT,
                                   global float *DV, int rows, int NK, int NV) {
  local float mat[CK * CK]; // D, then L (lower part) and T (upper part: T[i][j] at AT(j, i)); the diagonal is unused
  const int c = get_group_id(0), hv = get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int hk = hv / (NV / NK);
  const int r0 = c * CK, m = min(CK, rows - r0);
  const long ch = (long)c * NV + hv;
  const long qs = (long)NK * DK, vs = (long)NV * DK;
  global const float *qh = qn + ((long)r0 * NK + hk) * DK; // chunk row i at qh + i * qs
  global const float *kh = kn + ((long)r0 * NK + hk) * DK;
  global const float *vh = v + ((long)r0 * NV + hv) * DK; // chunk row i at vh + i * vs
  global float *dv = DV + ch * DV_CH;

  // 1. Decay g, beta, gamma and beta gamma of the 64 rows in registers, in every sub-group: component k of a float4
  float4 gv, bv, cv;
  {
    UNROLL for (int k = 0; k < 4; k++) {
      const int i = 16 * k + lane;
      const float2 x = vload2(0, gb + ((long)(r0 + min(i, m - 1)) * NV + hv) * 2);
      gv[k] = i < m ? x.x : 1.0f;
      bv[k] = i < m ? x.y : 0.0f;
    }
    float p = sub_group_broadcast(gv.s0, 0);
    float4 gam;
    gam.s0 = p;
    UNROLL for (int i = 1; i < CK; i++) {
      p = p * sub_group_broadcast(gv[i >> 4], i & 15);
      gam[i >> 4] = lane == (i & 15) ? p : gam[i >> 4];
    }
    cv = bv * gam;
    if (sg == 0) {
      UNROLL for (int k = 0; k < 4; k++) dv[16 * k + lane] = gam[k];
    }
  }

  // 2. Sub-groups 0..3 compute lower-triangular decay columns D[i][t] = D[i-1][t] * g_i and D[63][t].
  if (sg < 4) {
    const int t = 16 * sg + lane;
    float d = 1.0f;
    UNROLL for (int i = 1; i < CK; i++) {
      d = i > t ? d * sub_group_broadcast(gv[i >> 4], i & 15) : d;
      mat[i > t ? AT(i, t) : AT(t, t)] = d;
    }
    dv[CK + t] = t < m ? d : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // 3. K K^T and Q K^T on DPAS: the 20 tiles (row tile ti, column tile tj <= ti / 2) of the lower triangle in 4 sets
  {
    const int P = sg & 3, n0 = P / 2 + 1;
    const int e1 = sg < 4 ? 3 : 5;
    for (int e = sg < 4 ? 0 : 3; e < e1; e++) {
      const int ti = e < n0 ? P : 7 - P, tj = e < n0 ? e : e - n0;
      const int j = tj * 16 + lane;
      global const float *kj = kh + min(j, m - 1) * qs; // B[k][j] = K[j][k]: the lane's own row j
      float8 kk = 0.0f, qk = 0.0f;
      for (int kc = 0; kc < DK / 16; kc++) {
        ushort8 akh, akl, aqh, aql;
        UNROLL for (int r = 0; r < 8; r++) {
          const long o = min(ti * 8 + r, m - 1) * qs + kc * 16;
          const float kx = ld16(kh + o), qx = ld16(qh + o);
          akh[r] = to_bf(kx);
          akl[r] = lo_bf(kx, akh[r]);
          aqh[r] = to_bf(qx);
          aql[r] = lo_bf(qx, aqh[r]);
        }
        const float16 kr = vload16(0, kj + kc * 16);
        uint8 bh, bl;
        UNROLL for (int p = 0; p < 8; p++) {
          bh[p] = hi2(kr[2 * p], kr[2 * p + 1]);
          bl[p] = lo2(kr[2 * p], kr[2 * p + 1]);
        }
        kk = DPAS3(akh, akl, bh, bl, kk);
        qk = DPAS3(aqh, aql, bh, bl, qk);
      }
      float8 dd;
      UNROLL for (int r = 0; r < 8; r++) dd[r] = mat[AT(ti * 8 + r, j)];
      const float bq = pick4(bv, ti >> 1); // beta of rows 16 (ti / 2) + lane
      ushort8 oh, ol;
      UNROLL for (int r = 0; r < 8; r++) {
        const int i = ti * 8 + r;
        const float dij = j < i ? dd[r] : (j == i ? 1.0f : 0.0f);
        const float l = (j < i && i < m) ? (sub_group_broadcast(bq, (ti & 1) * 8 + r) * dij) * kk[r] : 0.0f;
        const float a = (j <= i && i < m) ? dij * qk[r] : 0.0f;
        mat[j < i ? AT(i, j) : AT(j, j)] = l;
        oh[r] = to_bf(a);
        ol[r] = lo_bf(a, oh[r]);
      }
      global ushort *qt = QKT + ch * QKT_CH + (ti * 4 + tj) * 256;
      intel_sub_group_block_write_us8(qt, oh);
      intel_sub_group_block_write_us8(qt + 128, ol);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // 4. T = (I + L)^-1 in 16 x 16 blocks; T_ab is block row a, block column b.
  if (sg < 4) {
    const int o = 16 * sg;
    float16 lr, tc;
    UNROLL for (int i = 0; i < 16; i++) lr[i] = mat[AT(o + i, o + lane)]; // lane p: L[o + i][o + p]
    UNROLL for (int i = 0; i < 16; i++) {
      float x = 0.0f;
      UNROLL for (int p = 0; p < i; p++) x = fma(sub_group_broadcast(lr[i], p), tc[p], x);
      tc[i] = i > lane ? -x : (i == lane ? 1.0f : 0.0f);
    }
    UNROLL for (int i = 1; i < 16; i++) mat[AT(o + lane, o + (i > lane ? i : lane))] = tc[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // b. T_ac = -T_aa X_ac, X_ac = sum_{b = c}^{a - 1} L_ab T_bc (b ascending), one block per sub-group sg < 6:
  {
    const int a = sg < 3 ? sg + 1 : (sg < 5 ? sg - 1 : 3);
    const int cb = sg < 3 ? sg : (sg < 5 ? sg - 3 : 0);
    float16 x = 0.0f;
    for (int s = 0; s < 3; s++) {
      if (sg < 6 && cb + s < a) {
        x = tmm_acc(x, mat, a, cb + s, cb, lane);
        if (cb + s == a - 1) tmm_store(mat, x, a, cb, lane);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  // 5. Compute W = T diag(beta gamma) K (SG 0..3) and U = T diag(beta) V (SG 4..7) via DPAS3.
  {
    const int P = sg & 3;
    const bool isu = sg >= 4;
    global const float *src = isu ? vh : kh;
    const long ss = isu ? vs : qs;
    const float4 sv = isu ? bv : cv;
    for (int w = 0; w < 2; w++) {
      const int ti = w == 0 ? P : 7 - P;
      for (int hf = 0; hf < 2; hf++) {
        float8 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int q = 0; q <= ti / 2; q++) {
          const int p = q * 16 + lane;
          const float sc = pick4(sv, q);
          ushort8 ah, al;
          UNROLL for (int r = 0; r < 8; r++) {
            const int i = ti * 8 + r;
            const float s = mat[AT(p, i)];
            const float tv = i >= m ? 0.0f : (i == p ? 1.0f : (i > p ? s : 0.0f));
            const float x = tv * sc;
            ah[r] = to_bf(x);
            al[r] = lo_bf(x, ah[r]);
          }
          global const float *sq = src + hf * 64;
#define W5_STEP(u, acc)                                                                                                  \
  {                                                                                                                    \
    uint8 bh, bl;                                                                                                      \
    UNROLL for (int pp = 0; pp < 8; pp++) {                                                                            \
      const int p0 = q * 16 + 2 * pp;                                                                                  \
      const float x0 = ld16(sq + min(p0, m - 1) * ss + (u) * 16);                                                      \
      const float x1 = ld16(sq + min(p0 + 1, m - 1) * ss + (u) * 16);                                                  \
      bh[pp] = hi2(x0, x1);                                                                                            \
      bl[pp] = lo2(x0, x1);                                                                                            \
    }                                                                                                                  \
    acc = DPAS3(ah, al, bh, bl, acc);                                                                                  \
  }
          W5_STEP(0, acc0)
          W5_STEP(1, acc1)
          W5_STEP(2, acc2)
          W5_STEP(3, acc3)
#undef W5_STEP
        }
#define W5_OUT(u, acc)                                                                                                   \
  {                                                                                                                    \
    const int dt = hf * 4 + (u);                                                                                       \
    if (isu) {                                                                                                         \
      UNROLL for (int r = 0; r < 8; r++) st16(UT + ch * UT_CH + (long)(ti * 8 + r) * DK + dt * 16, acc[r]);            \
    } else {                                                                                                           \
      ushort8 oh, ol;                                                                                                  \
      UNROLL for (int r = 0; r < 8; r++) {                                                                             \
        oh[r] = to_bf(acc[r]);                                                                                         \
        ol[r] = lo_bf(acc[r], oh[r]);                                                                                  \
      }                                                                                                                \
      global ushort *wt = WT + ch * WT_CH + (ti * 8 + dt) * 256;                                                       \
      intel_sub_group_block_write_us8(wt, oh);                                                                         \
      intel_sub_group_block_write_us8(wt + 128, ol);                                                                   \
    }                                                                                                                  \
  }
        W5_OUT(0, acc0)
        W5_OUT(1, acc1)
        W5_OUT(2, acc2)
        W5_OUT(3, acc3)
#undef W5_OUT
      }
    }
  }
}

// Sub-group sg's 16 rows of H (rows 16 sg + 8 u + r of h[u]) as the split bf16 B tile of K tile sg: dword p holds
INLINE void pack_h(const float8 h0, const float8 h1, local uint *dst) {
  uint8 bh, bl;
  UNROLL for (int p = 0; p < 4; p++) {
    bh[p] = hi2(h0[2 * p], h0[2 * p + 1]);
    bh[4 + p] = hi2(h1[2 * p], h1[2 * p + 1]);
    bl[p] = lo2(h0[2 * p], h0[2 * p + 1]);
    bl[4 + p] = lo2(h1[2 * p], h1[2 * p + 1]);
  }
  intel_sub_group_block_write8(dst, bh);
  intel_sub_group_block_write8(dst + 128, bl);
}

// A B tile from SLM: dword p of the lane at src[p * 16 + lane].
INLINE uint8 read_b(const local uint *src) { return intel_sub_group_block_read8(src); }

// Grid: (4, NV), WG = 128 (8 sub-groups). Work-group (vt, hv): V columns 32 vt .. 32 vt + 31 of value head hv (two
#define SCAN_VC 32 // V columns of a work-group
KERNEL(128) void fn_gdn_chunk_scan(global const float *qn, global const float *kn, global const ushort *WT,
                                   global const float *UT, global const ushort *QKT, global const float *DV,
                                   global const float *state_in, global float *state_out, int rows,
                                   global float *ys_out, int NK, int NV) {
  local uint hb[2 * 8 * 256]; // [half][K tile][hi, lo][p * 16 + lane]
  local uint db[2 * 4 * 256]; // [half][j tile][hi, lo][p * 16 + lane]
  const int vt = get_group_id(0), hv = get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int hk = hv / (NV / NK), v0 = vt * SCAN_VC;
  const long qs = (long)NK * DK;
  // H[k][v] = state[hv][v][k]: the lane's V rows v0 + 16 u + lane, K columns 16 sg .. 16 sg + 15
  const long sat = (long)hv * DK * DK + (long)(v0 + lane) * DK + sg * 16;
  float8 h0[2], h1[2];
  UNROLL for (int u = 0; u < 2; u++) {
    h0[u] = vload8(0, state_in + sat + u * 16 * DK);
    h1[u] = vload8(0, state_in + sat + u * 16 * DK + 8);
    pack_h(h0[u], h1[u], hb + (u * 8 + sg) * 256);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const int nc = (rows + CK - 1) / CK;
  for (int c = 0; c < nc; c++) {
    const int r0 = c * CK, m = min(CK, rows - r0);
    const long ch = (long)c * NV + hv;
    if (c + 1 < nc) {
      const long ch_nxt = (long)(c + 1) * NV + hv;
      prefetch(WT + ch_nxt * WT_CH + sg * 8 * 256, 128);
      prefetch(UT + ch_nxt * UT_CH + (long)(sg * 8) * DK + v0, 32);
    }

    global const float *qh = qn + ((long)r0 * NK + hk) * DK;
    global const float *kh = kn + ((long)r0 * NK + hk) * DK;
    global const float *dv = DV + ch * DV_CH;

    // 1. Delta rows 8 sg + r = U - W H and the first part of Y, (gamma . Q) H, from the same H tiles.
    float8 acc[2] = {0.0f, 0.0f}, y[2] = {0.0f, 0.0f};
    {
      const float8 gq = vload8(0, dv + sg * 8); // gamma of rows 8 sg .. 8 sg + 7
      const global ushort *wt = WT + ch * WT_CH + sg * 8 * 256;
      __attribute__((opencl_unroll_hint(2))) for (int kc = 0; kc < 8; kc++) {
        const ushort8 wh = intel_sub_group_block_read_us8(wt + kc * 256);
        const ushort8 wl = intel_sub_group_block_read_us8(wt + kc * 256 + 128);
        ushort8 ah, al; // rows past m load row m - 1: their Y rows are not stored
        UNROLL for (int r = 0; r < 8; r++) {
          const float x = gq[r] * ld16(qh + min(sg * 8 + r, m - 1) * qs + kc * 16);
          ah[r] = to_bf(x);
          al[r] = lo_bf(x, ah[r]);
        }
        UNROLL for (int u = 0; u < 2; u++) {
          const uint8 bh = read_b(hb + (u * 8 + kc) * 256), bl = read_b(hb + (u * 8 + kc) * 256 + 128);
          acc[u] = DPAS3(wh, wl, bh, bl, acc[u]);
          y[u] = DPAS3(ah, al, bh, bl, y[u]);
        }
      }
    }
    UNROLL for (int u = 0; u < 2; u++) {
      float8 dl;
      UNROLL for (int r = 0; r < 8; r++)
        dl[r] = ld16(UT + ch * UT_CH + (long)(sg * 8 + r) * DK + v0 + u * 16) - acc[u][r];
      // rows 8 sg .. 8 sg + 7 are pairs (sg & 1) * 4 .. + 3 of j tile sg / 2
      local uint *d = db + (u * 4 + (sg >> 1)) * 256;
      UNROLL for (int p = 0; p < 4; p++) {
        d[((sg & 1) * 4 + p) * 16 + lane] = hi2(dl[2 * p], dl[2 * p + 1]);
        d[128 + ((sg & 1) * 4 + p) * 16 + lane] = lo2(dl[2 * p], dl[2 * p + 1]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. Y rows 8 sg + r += QKc Delta (Delta rows j <= 8 sg + 7: j tiles 0 .. sg / 2).
    for (int jj = 0; jj <= sg / 2; jj++) {
      const global ushort *qt = QKT + ch * QKT_CH + (sg * 4 + jj) * 256;
      const ushort8 ah = intel_sub_group_block_read_us8(qt), al = intel_sub_group_block_read_us8(qt + 128);
      UNROLL for (int u = 0; u < 2; u++) {
        const local uint *d = db + (u * 4 + jj) * 256;
        y[u] = DPAS3(ah, al, read_b(d), read_b(d + 128), y[u]);
      }
    }
    UNROLL for (int r = 0; r < 8; r++) {
      const int i = sg * 8 + r;
      if (i < m) {
        UNROLL for (int u = 0; u < 2; u++) st16(ys_out + ((long)(r0 + i) * NV + hv) * DK + v0 + u * 16, rbf(y[u][r]));
      }
    }

    // 3. H rows 16 sg + 8 w + r = gamma_63 H + (D[63][.] . K)^T Delta: A[r][lane] = D[63][j] K[j][16 sg + 8 w + r]
    const float gc = dv[CK - 1];
    float8 hn0[2], hn1[2];
    UNROLL for (int u = 0; u < 2; u++) {
      hn0[u] = h0[u] * gc;
      hn1[u] = h1[u] * gc;
    }
    for (int jj = 0; jj < 4; jj++) {
      const int j = jj * 16 + lane;
      const float de = dv[CK + j];
      const float16 kx = vload16(0, kh + min(j, m - 1) * qs + sg * 16);
      ushort8 a0h, a0l, a1h, a1l;
      UNROLL for (int r = 0; r < 8; r++) {
        const float x0 = de * kx[r], x1 = de * kx[8 + r];
        a0h[r] = to_bf(x0);
        a0l[r] = lo_bf(x0, a0h[r]);
        a1h[r] = to_bf(x1);
        a1l[r] = lo_bf(x1, a1h[r]);
      }
      UNROLL for (int u = 0; u < 2; u++) {
        const local uint *d = db + (u * 4 + jj) * 256;
        const uint8 bh = read_b(d), bl = read_b(d + 128);
        hn0[u] = DPAS3(a0h, a0l, bh, bl, hn0[u]);
        hn1[u] = DPAS3(a1h, a1l, bh, bl, hn1[u]);
      }
    }
    UNROLL for (int u = 0; u < 2; u++) {
      h0[u] = hn0[u];
      h1[u] = hn1[u];
      pack_h(h0[u], h1[u], hb + (u * 8 + sg) * 256);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  UNROLL for (int u = 0; u < 2; u++) {
    vstore8(h0[u], 0, state_out + sat + u * 16 * DK);
    vstore8(h1[u], 0, state_out + sat + u * 16 * DK + 8);
  }
}
