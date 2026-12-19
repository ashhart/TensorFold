// Shared Core LBF11 bit-exact GEMV, intra-TG Split-K GEMV, and fused Gate+Up SwiGLU kernels.
static inline void tf_lbf11_store_out(device bfloat* Y, ulong idx, float v, constant TfLbf11Args& a) {
  if ((a.flags & 1u) != 0u) Y[idx] = bfloat(float(Y[idx]) + v);
  else Y[idx] = tf_lbf11_post_bf16(v, a.act_mode, a.streams);
}

static inline void tf_lbf11_store_out(device float* Y, ulong idx, float v, constant TfLbf11Args& a) {
  Y[idx] = ((a.flags & 1u) != 0u) ? (Y[idx] + v) : v;
}

template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_lbf11_gemv_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device OutT* Y [[buffer(4)]],
    constant TfLbf11Args& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4u + sg;
  if (n >= a.N) return;
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * TF_LBF11_WAVE_BYTES;
  device const uchar* dp = data + ulong(n) * row_stride;
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);
  const ulong xs4 = ulong(a.x_stride >> 3);
  uint esc_cur = row_esc[n].x;

  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

  for (uint wv = 0u; wv < n_waves; ++wv) {
    const uint b = wv * 32u + lane;
    device const uchar* wp = dp + ulong(wv) * TF_LBF11_WAVE_BYTES;
    const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
    const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane]) | (uint(wp[320u + lane]) << 16);
    const uint4 wv4 = tf_lbf11_unpack8(sm2, bits24, esc, esc_cur, a.base_pair);
    if (b < blocks) {
      const float4 w0 = tf_lbf11_bf16x4(wv4.xy);
      const float4 w1 = tf_lbf11_bf16x4(wv4.zw);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint rr = min(uint(r), a.rows - 1u);
        const uint4 xv = X4[ulong(rr) * xs4 + b];
        acc[r] += dot(tf_lbf11_bf16x4(xv.xy), w0) + dot(tf_lbf11_bf16x4(xv.zw), w1);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.rows) {
      const ulong idx = ulong(r) * a.y_stride + a.col_off + n;
      tf_lbf11_store_out(Y, idx, v, a);
    }
  }
}

#define TF_LBF11_GEMV(T, NAME, RB)   template [[host_name("tf_lbf11_gemv_" #NAME "_r" #RB)]] kernel void tf_lbf11_gemv_impl<T, RB>(       device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device T*,       constant TfLbf11Args&, uint, uint, uint);

TF_LBF11_GEMV(bfloat, bf16, 1) TF_LBF11_GEMV(bfloat, bf16, 2) TF_LBF11_GEMV(bfloat, bf16, 3)
TF_LBF11_GEMV(bfloat, bf16, 4) TF_LBF11_GEMV(bfloat, bf16, 5) TF_LBF11_GEMV(bfloat, bf16, 8)
TF_LBF11_GEMV(bfloat, bf16, 12) TF_LBF11_GEMV(bfloat, bf16, 16)
TF_LBF11_GEMV(float, f32, 1) TF_LBF11_GEMV(float, f32, 2) TF_LBF11_GEMV(float, f32, 3)
TF_LBF11_GEMV(float, f32, 4) TF_LBF11_GEMV(float, f32, 5) TF_LBF11_GEMV(float, f32, 8)
TF_LBF11_GEMV(float, f32, 12) TF_LBF11_GEMV(float, f32, 16)

// Intra-TG Split-K (SK=2 or SK=4) GEMV for skinny/medium N (1 row/TG, SK SGs divide waves via row_esc4).
template <typename OutT, int RB, int SK>
[[kernel, max_total_threads_per_threadgroup(SK * 32)]] void tf_lbf11_sk_gemv_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device OutT* Y [[buffer(4)]],
    constant TfLbf11Args& a [[buffer(5)]],
    uint n [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (n >= a.N) return;
  threadgroup float part[SK][RB];
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const uint wv0 = (n_waves * sg) / uint(SK);
  const uint wv1 = (n_waves * (sg + 1u)) / uint(SK);
  const ulong row_stride = ulong(n_waves) * TF_LBF11_WAVE_BYTES;
  device const uchar* dp = data + ulong(n) * row_stride;
  const uint4 re4 = row_esc[n];
  uint esc_cur = (SK == 2) ? ((sg == 0u) ? re4.x : re4.z) : re4[sg];
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);
  const ulong xs4 = ulong(a.x_stride >> 3);

  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

  for (uint wv = wv0; wv < wv1; ++wv) {
    const uint b = wv * 32u + lane;
    device const uchar* wp = dp + ulong(wv) * TF_LBF11_WAVE_BYTES;
    const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
    const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane]) | (uint(wp[320u + lane]) << 16);
    const uint4 wv4 = tf_lbf11_unpack8(sm2, bits24, esc, esc_cur, a.base_pair);
    if (b < blocks) {
      const float4 w0 = tf_lbf11_bf16x4(wv4.xy);
      const float4 w1 = tf_lbf11_bf16x4(wv4.zw);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint rr = min(uint(r), a.rows - 1u);
        const uint4 xv = X4[ulong(rr) * xs4 + b];
        acc[r] += dot(tf_lbf11_bf16x4(xv.xy), w0) + dot(tf_lbf11_bf16x4(xv.zw), w1);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u) part[sg][r] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < a.rows && lane < uint(RB)) {
    float tot = part[0][lane];
    #pragma clang loop unroll(full)
    for (int s = 1; s < SK; ++s) tot += part[s][lane];
    const ulong idx = ulong(lane) * a.y_stride + a.col_off + n;
    tf_lbf11_store_out(Y, idx, tot, a);
  }
}

#define TF_LBF11_SK(T, NAME, SK, RB)   template [[host_name("tf_lbf11_sk" #SK "_" #NAME "_r" #RB)]] kernel void tf_lbf11_sk_gemv_impl<T, RB, SK>(       device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device T*,       constant TfLbf11Args&, uint, uint, uint);

TF_LBF11_SK(bfloat, bf16, 4, 1) TF_LBF11_SK(bfloat, bf16, 4, 2) TF_LBF11_SK(bfloat, bf16, 4, 4)
TF_LBF11_SK(bfloat, bf16, 4, 8) TF_LBF11_SK(bfloat, bf16, 4, 16)
TF_LBF11_SK(float, f32, 4, 1) TF_LBF11_SK(float, f32, 4, 2) TF_LBF11_SK(float, f32, 4, 4)
TF_LBF11_SK(float, f32, 4, 8) TF_LBF11_SK(float, f32, 4, 16)

// Fused LBF11 Gate + Up + exact BF16 SwiGLU (reads X once for both projections, 1 row/SG x 4 SGs/TG).
template <int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_lbf11_gu_swiglu_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data_g [[buffer(1)]],
    device const uchar* esc_g [[buffer(2)]],
    device const uint4* row_esc_g [[buffer(3)]],
    device const uchar* data_u [[buffer(4)]],
    device const uchar* esc_u [[buffer(5)]],
    device const uint4* row_esc_u [[buffer(6)]],
    device bfloat* Y [[buffer(7)]],
    constant TfLbf11DualArgs& a [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4u + sg;
  if (n >= a.N) return;
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * TF_LBF11_WAVE_BYTES;
  device const uchar* dpg = data_g + ulong(n) * row_stride;
  device const uchar* dpu = data_u + ulong(n) * row_stride;
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);
  const ulong xs4 = ulong(a.x_stride >> 3);
  uint eg = row_esc_g[n].x;
  uint eu = row_esc_u[n].x;

  float ag[RB], au[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

  for (uint wv = 0u; wv < n_waves; ++wv) {
    const uint b = wv * 32u + lane;
    device const uchar* wpg = dpg + ulong(wv) * TF_LBF11_WAVE_BYTES;
    const uint2 smg = reinterpret_cast<device const uint2*>(wpg)[lane];
    const uint bg = uint(reinterpret_cast<device const ushort*>(wpg + 256u)[lane]) | (uint(wpg[320u + lane]) << 16);
    const uint4 wg4 = tf_lbf11_unpack8(smg, bg, esc_g, eg, a.base_pair_g);

    device const uchar* wpu = dpu + ulong(wv) * TF_LBF11_WAVE_BYTES;
    const uint2 smu = reinterpret_cast<device const uint2*>(wpu)[lane];
    const uint bu = uint(reinterpret_cast<device const ushort*>(wpu + 256u)[lane]) | (uint(wpu[320u + lane]) << 16);
    const uint4 wu4 = tf_lbf11_unpack8(smu, bu, esc_u, eu, a.base_pair_u);

    if (b < blocks) {
      const float4 wg0 = tf_lbf11_bf16x4(wg4.xy), wg1 = tf_lbf11_bf16x4(wg4.zw);
      const float4 wu0 = tf_lbf11_bf16x4(wu4.xy), wu1 = tf_lbf11_bf16x4(wu4.zw);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint rr = min(uint(r), a.rows - 1u);
        const uint4 xv = X4[ulong(rr) * xs4 + b];
        const float4 x0 = tf_lbf11_bf16x4(xv.xy), x1 = tf_lbf11_bf16x4(xv.zw);
        ag[r] += dot(x0, wg0) + dot(x1, wg1);
        au[r] += dot(x0, wu0) + dot(x1, wu1);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float g = float(bfloat(simd_sum(ag[r])));
    const float u = float(bfloat(simd_sum(au[r])));
    if (lane == 0u && uint(r) < a.rows) {
      const float e = metal::precise::exp(-metal::abs(g));
      const float silu = float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e)));
      Y[ulong(r) * a.y_stride + n] = bfloat(silu * u);
    }
  }
}

#define TF_LBF11_GU(RB)   template [[host_name("tf_lbf11_gu_swiglu_r" #RB)]] kernel void tf_lbf11_gu_swiglu_impl<RB>(       device const bfloat*, device const uchar*, device const uchar*, device const uint4*,       device const uchar*, device const uchar*, device const uint4*, device bfloat*,       constant TfLbf11DualArgs&, uint, uint, uint);

TF_LBF11_GU(1) TF_LBF11_GU(2) TF_LBF11_GU(4) TF_LBF11_GU(8) TF_LBF11_GU(16)
