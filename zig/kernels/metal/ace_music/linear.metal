// BF16 GEMV/GEMM and FP32 split-BF16 NAX GEMM kernels for ACE-Music-V1-Flash.
struct MvArgs {
  uint rows, n, k, ldx, ldy, has_bias, add_res, out_f32;
};

struct HeadSubArgs {
  uint rows, n, k, ldx, ldy;
};

struct GemmArgs {
  int M, N, K, ldx, ldw, ldy, has_bias, add_res;
};

inline float dot8_bf16(uint4 w, uint4 x) {
  const float4 fw0 = float4(as_type<bfloat4>(w.xy));
  const float4 fw1 = float4(as_type<bfloat4>(w.zw));
  const float4 fx0 = float4(as_type<bfloat4>(x.xy));
  const float4 fx1 = float4(as_type<bfloat4>(x.zw));
  return dot(fw0, fx0) + dot(fw1, fx1);
}

// Fast BF16 decode/verify GEMV for 1..8 rows: Y[r, j] = sum_k W[j, k] * X[r, k] (+ bias) (+ Y).
[[max_total_threads_per_threadgroup(256)]]
kernel void am_bf16_mv(
    device const bf16* W [[buffer(0)]],
    device const bf16* X [[buffer(1)]],
    device const bf16* bias [[buffer(2)]],
    device void* Y [[buffer(3)]],
    constant MvArgs& a [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg_x * 8u + sg;
  if (j >= a.n) return;
  const uint vec_k = a.k >> 3;
  device const uint4* wr = (device const uint4*)(W + (ulong)j * a.k);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint R = min(a.rows, 8u);
  for (uint c = lane; c < vec_k; c += 32u) {
    const uint4 wv = wr[c];
    for (uint r = 0; r < R; ++r) {
      const uint4 xv = ((device const uint4*)(X + (ulong)r * a.ldx))[c];
      acc[r] += dot8_bf16(wv, xv);
    }
  }
  const uint tail_start = vec_k << 3;
  if (tail_start < a.k) {
    device const bf16* wt = W + (ulong)j * a.k;
    for (uint i = tail_start + lane; i < a.k; i += 32u) {
      const float wf = float(wt[i]);
      for (uint r = 0; r < R; ++r) acc[r] = fma(wf, float(X[(ulong)r * a.ldx + i]), acc[r]);
    }
  }
  const float bv = a.has_bias ? float(bias[j]) : 0.0f;
  for (uint r = 0; r < R; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0) {
      v += bv;
      if (a.out_f32) {
        device float* yf = (device float*)Y;
        const ulong idx = (ulong)r * a.ldy + j;
        yf[idx] = a.add_res ? yf[idx] + v : v;
      } else {
        device bf16* yb = (device bf16*)Y;
        const ulong idx = (ulong)r * a.ldy + j;
        yb[idx] = bf16(a.add_res ? float(yb[idx]) + v : v);
      }
    }
  }
}

// Subset LM head GEMV: scores only `indices[0..n-1]` rows of tied embed table into FP32 logits.
[[max_total_threads_per_threadgroup(256)]]
kernel void am_bf16_head_subset(
    device const bf16* W [[buffer(0)]],
    device const bf16* X [[buffer(1)]],
    device const uint* indices [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant HeadSubArgs& a [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg_x * 8u + sg;
  if (j >= a.n) return;
  const uint row_id = indices[j];
  const uint vec_k = a.k >> 3;
  device const uint4* wr = (device const uint4*)(W + (ulong)row_id * a.k);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint R = min(a.rows, 8u);
  for (uint c = lane; c < vec_k; c += 32u) {
    const uint4 wv = wr[c];
    for (uint r = 0; r < R; ++r) {
      const uint4 xv = ((device const uint4*)(X + (ulong)r * a.ldx))[c];
      acc[r] += dot8_bf16(wv, xv);
    }
  }
  for (uint r = 0; r < R; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0) Y[(ulong)r * a.ldy + j] = v;
  }
}

inline void add_bias_res_bf16(
    thread tfp::frag<float>& c,
    device const bf16* bias,
    device bf16* Y,
    int ldy,
    int row0,
    int col0,
    short2 home,
    int M,
    int N,
    int has_bias,
    int add_res) {
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    const int rr = row0 + home.y + (e >> 2) * 8;
    const int cc = col0 + home.x + TF_COL(e);
    if (rr < M && cc < N) {
      float v = c[e];
      if (has_bias) v += float(bias[cc]);
      if (add_res) v += float(Y[(ulong)rr * ldy + cc]);
      Y[(ulong)rr * ldy + cc] = bf16(v);
    }
  }
}

// High-throughput NAX BF16 GEMM (X [M, K] @ W^T [N, K] -> Y [M, N], FP32 accumulate).
[[max_total_threads_per_threadgroup(128)]]
kernel void am_bf16_gemm(
    device const bf16* X [[buffer(0)]],
    device const bf16* W [[buffer(1)]],
    device const bf16* bias [[buffer(2)]],
    device bf16* Y [[buffer(3)]],
    constant GemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int col0 = int(tg.x) * 128 + 32 * int(sg);
  if (col0 >= a.N) return;
  const int row_base = int(tg.y) * 64;
  const int row_end = min(a.M, row_base + 64);
  const short2 home = tfp::frag_home(ushort(lane));
  const bool full_n = (col0 + 32 <= a.N);
  for (int row0 = row_base; row0 < row_end; row0 += 16) {
    tfp::frag<float> c0 = 0.0f, c1 = 0.0f;
    const bool full_m = (row0 + 16 <= a.M);
    const int k_full = (full_m && full_n) ? (a.K & ~15) : 0;
    for (int k0 = 0; k0 < k_full; k0 += 16) {
      tfp::frag<bf16> fa, fb0, fb1;
      tfp::frag_get(fa, X, a.ldx, row0, k0, home);
      tfp::frag_get_t(fb0, W, a.ldw, col0, k0, home);
      tfp::frag_get_t(fb1, W, a.ldw, col0 + 16, k0, home);
      tfp::mma_16x32<false, true>(c0, c1, fa, fb0, fb1);
    }
    for (int k0 = k_full; k0 < a.K; k0 += 16) {
      tfp::frag<bf16> fa, fb0, fb1;
      tfp::frag_get_in(fa, X, a.ldx, row0, k0, home, a.M, a.K);
      tfp::frag_get_t_in(fb0, W, a.ldw, col0, k0, home, a.N, a.K);
      tfp::frag_get_t_in(fb1, W, a.ldw, col0 + 16, k0, home, a.N, a.K);
      tfp::mma_16x32<false, true>(c0, c1, fa, fb0, fb1);
    }
    add_bias_res_bf16(c0, bias, Y, a.ldy, row0, col0, home, a.M, a.N, a.has_bias, a.add_res);
    add_bias_res_bf16(c1, bias, Y, a.ldy, row0, col0 + 16, home, a.M, a.N, a.has_bias, a.add_res);
  }
}

inline void split_frag_in(
    thread tfp::frag<bf16>& hi,
    thread tfp::frag<bf16>& lo,
    device const float* p,
    int ld,
    int r,
    int c,
    short2 home,
    int nr,
    int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    const int rr = r + home.y + (e >> 2) * 8;
    const int cc = c + home.x + TF_COL(e);
    const float v = (rr < nr && cc < nc) ? p[(ulong)rr * ld + cc] : 0.0f;
    const bf16 h = bf16(v);
    hi[e] = h;
    lo[e] = bf16(v - float(h));
  }
}

inline void split_frag_t_in(
    thread tfp::frag<bf16>& hi,
    thread tfp::frag<bf16>& lo,
    device const float* p,
    int ld,
    int r,
    int c,
    short2 home,
    int nr,
    int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
#ifdef TF_SIMD_FRAGS
    const int rr = r + home.x + TF_COL(e);
    const int cc = c + home.y + (e >> 2) * 8;
#else
    const int rr = r + home.y + (e >> 2) * 8;
    const int cc = c + home.x + TF_COL(e);
#endif
    const float v = (rr < nr && cc < nc) ? p[(ulong)rr * ld + cc] : 0.0f;
    const bf16 h = bf16(v);
    hi[e] = h;
    lo[e] = bf16(v - float(h));
  }
}

inline void add_bias_res_f32(
    thread tfp::frag<float>& c,
    device const float* bias,
    device float* Y,
    int ldy,
    int row0,
    int col0,
    short2 home,
    int M,
    int N,
    int has_bias,
    int add_res) {
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    const int rr = row0 + home.y + (e >> 2) * 8;
    const int cc = col0 + home.x + TF_COL(e);
    if (rr < M && cc < N) {
      float v = c[e];
      if (has_bias) v += bias[cc];
      if (add_res) v += Y[(ulong)rr * ldy + cc];
      Y[(ulong)rr * ldy + cc] = v;
    }
  }
}

// High-accuracy FP32 NAX GEMM via BF16 high+low split (xh*wh + xh*wl + xl*wh, >100 dB SNR).
[[max_total_threads_per_threadgroup(128)]]
kernel void am_f32_gemm(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant GemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int col0 = int(tg.x) * 128 + 32 * int(sg);
  if (col0 >= a.N) return;
  const int row_base = int(tg.y) * 64;
  const int row_end = min(a.M, row_base + 64);
  const short2 home = tfp::frag_home(ushort(lane));
  for (int row0 = row_base; row0 < row_end; row0 += 16) {
    tfp::frag<float> c0 = 0.0f, c1 = 0.0f;
    for (int k0 = 0; k0 < a.K; k0 += 16) {
      tfp::frag<bf16> ah, al, bh0, bl0, bh1, bl1;
      split_frag_in(ah, al, X, a.ldx, row0, k0, home, a.M, a.K);
      split_frag_t_in(bh0, bl0, W, a.ldw, col0, k0, home, a.N, a.K);
      split_frag_t_in(bh1, bl1, W, a.ldw, col0 + 16, k0, home, a.N, a.K);
      tfp::mma_16x32<false, true>(c0, c1, ah, bh0, bh1);
      tfp::mma_16x32<false, true>(c0, c1, ah, bl0, bl1);
      tfp::mma_16x32<false, true>(c0, c1, al, bh0, bh1);
    }
    add_bias_res_f32(c0, bias, Y, a.ldy, row0, col0, home, a.M, a.N, a.has_bias, a.add_res);
    add_bias_res_f32(c1, bias, Y, a.ldy, row0, col0 + 16, home, a.M, a.N, a.has_bias, a.add_res);
  }
}
