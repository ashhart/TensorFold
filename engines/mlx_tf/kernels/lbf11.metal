// Shared Core LBF11: 100% bit-exact lossless 11.2-bit BF16 compression (zero bits lost, memcmp == 0).
#include <metal_stdlib>
using namespace metal;

constant constexpr ulong TF_LBF11_WAVE_BYTES = 352ul;

struct TfLbf11Meta {
  uint e_base;
  uint base_pair;
  uint total_esc;
  uint n_waves;
};

struct TfLbf11Args {
  uint K;
  uint N;
  uint rows;
  uint x_stride;
  uint y_stride;
  uint col_off;
  uint act_mode;
  uint streams;
  uint e_base;
  uint base_pair;
  uint flags;
  uint pad0;
};

struct TfLbf11DualArgs {
  uint K;
  uint N;
  uint rows;
  uint x_stride;
  uint y_stride;
  uint e_base_g;
  uint base_pair_g;
  uint e_base_u;
  uint base_pair_u;
  uint pad0;
};

inline float4 tf_lbf11_bf16x4(uint2 u) {
  return float4(as_type<bfloat4>(u));
}

inline bfloat tf_lbf11_post_bf16(float x, uint act_mode, uint streams) {
  if (act_mode == 0u) return bfloat(x);
  const float divided = float(bfloat(float(bfloat(x)) / float(streams)));
  const float e = metal::precise::exp(-metal::abs(divided));
  if (act_mode == 2u) {
    const float sig = float(bfloat((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
    return bfloat(2.0f * sig);
  }
  const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
  return bfloat(silu);
}

// 32-lane zero-LUT bit-exact BF16 unpack returning 8 contiguous bfloats as uint4 (memcmp == 0).
inline uint4 tf_lbf11_unpack8(
    uint2 sm2, uint bits24, device const uchar* esc, thread uint& esc_cur, uint base_pair) {
  const uint m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
  const uint my_esc = popcount(m7);
  const uint pfx = simd_prefix_exclusive_sum(my_esc);
  uint le = esc_cur + pfx;
  esc_cur += simd_broadcast(pfx + my_esc, 31u);

  const uint e01 = base_pair + ((bits24 & 0x000007u) << 7) + ((bits24 & 0x000038u) << 20);
  const uint e23 = base_pair + ((bits24 & 0x0001C0u) << 1) + ((bits24 & 0x000E00u) << 14);
  const uint e45 = base_pair + ((bits24 & 0x007000u) >> 5) + ((bits24 & 0x038000u) <<  8);
  const uint e67 = base_pair + ((bits24 & 0x1C0000u) >> 11) + ((bits24 & 0xE00000u) <<  2);

  uint b01 = ((sm2.x & 0x00800080u) << 8) | (sm2.x & 0x007F007Fu) | e01;
  uint b23 = (sm2.x & 0x80008000u) | ((sm2.x >> 8) & 0x007F007Fu) | e23;
  uint b45 = ((sm2.y & 0x00800080u) << 8) | (sm2.y & 0x007F007Fu) | e45;
  uint b67 = (sm2.y & 0x80008000u) | ((sm2.y >> 8) & 0x007F007Fu) | e67;

  if (m7 != 0u) {
    if ((m7 & 0x000001u) != 0u) b01 = (b01 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x000008u) != 0u) b01 = (b01 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x000040u) != 0u) b23 = (b23 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x000200u) != 0u) b23 = (b23 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x001000u) != 0u) b45 = (b45 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x008000u) != 0u) b45 = (b45 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x040000u) != 0u) b67 = (b67 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x200000u) != 0u) b67 = (b67 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
  }
  return uint4(b01, b23, b45, b67);
}

// Shared Core LBF11 GPU load-time packer and bit-exact memcmp == 0 verifier.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_lbf11_hist(
    device const uint4* W [[buffer(0)]],
    device atomic_uint* g_hist [[buffer(1)]],
    constant uint& total_u4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_th [[threads_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint lhist[256];
  atomic_store_explicit(&lhist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = gid; i < total_u4; i += grid_th) {
    const uint4 v = W[i];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint w = v[j];
      atomic_fetch_add_explicit(&lhist[(w >> 7) & 0xFFu], 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(&lhist[(w >> 23) & 0xFFu], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint c = atomic_load_explicit(&lhist[tid], memory_order_relaxed);
  if (c > 0u) atomic_fetch_add_explicit(&g_hist[tid], c, memory_order_relaxed);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_lbf11_find_base(
    device const uint* g_hist [[buffer(0)]],
    device TfLbf11Meta* meta [[buffer(1)]],
    constant uint2& nk [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint h[256];
  h[tid] = g_hist[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint best_b = 116u, best_cov = 0u, total = 0u;
    for (uint e = 0u; e < 256u; ++e) total += h[e];
    for (uint b = 0u; b <= 249u; ++b) {
      const uint cov = h[b] + h[b + 1u] + h[b + 2u] + h[b + 3u] + h[b + 4u] + h[b + 5u] + h[b + 6u];
      if (cov > best_cov) { best_cov = cov; best_b = b; }
    }
    meta[0].e_base = best_b;
    meta[0].base_pair = (best_b << 7) | (best_b << 23);
    meta[0].total_esc = total - best_cov;
    meta[0].n_waves = ((nk.y >> 3) + 31u) >> 5;
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_lbf11_count_rows(
    device const bfloat* W [[buffer(0)]],
    device const TfLbf11Meta* meta [[buffer(1)]],
    device uint* row_cnt [[buffer(2)]],
    constant uint2& nk [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = nk.x, K = nk.y;
  const uint n = tg * 4u + sg;
  if (n >= N) return;
  const uint e_base = meta[0].e_base;
  const uint blocks = K >> 3;
  device const uint4* wr = reinterpret_cast<device const uint4*>(W + ulong(n) * K);
  uint esc = 0u;
  for (uint b = lane; b < blocks; b += 32u) {
    const uint4 v = wr[b];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint w = v[j];
      esc += uint((((w >> 7) & 0xFFu) - e_base) >= 7u);
      esc += uint((((w >> 23) & 0xFFu) - e_base) >= 7u);
    }
  }
  esc = simd_sum(esc);
  if (lane == 0u) row_cnt[n] = esc;
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_lbf11_scan_blk(
    device const uint* row_cnt [[buffer(0)]],
    device uint* row_esc [[buffer(1)]],
    device uint* blk_sums [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_tot[16];
  const uint idx = tg * 512u + tid;
  const uint v = (idx < N) ? row_cnt[idx] : 0u;
  const uint p = simd_prefix_exclusive_sum(v);
  if (lane == 31u) sg_tot[sg] = p + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint sv = (lane < 16u) ? sg_tot[lane] : 0u;
    const uint sp = simd_prefix_exclusive_sum(sv);
    if (lane < 16u) sg_tot[lane] = sp;
    if (lane == 15u) blk_sums[tg] = sp + sv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (idx < N) row_esc[idx] = p + sg_tot[sg];
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_lbf11_scan_top(
    device uint* blk_sums [[buffer(0)]],
    device uint* row_esc [[buffer(1)]],
    constant uint2& nb_n [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_tot[16];
  const uint num_blks = nb_n.x, N = nb_n.y;
  uint run = 0u;
  for (uint base = 0u; base < num_blks; base += 512u) {
    const uint idx = base + tid;
    const uint v = (idx < num_blks) ? blk_sums[idx] : 0u;
    const uint p = simd_prefix_exclusive_sum(v);
    if (lane == 31u) sg_tot[sg] = p + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint sv = (lane < 16u) ? sg_tot[lane] : 0u;
      const uint sp = simd_prefix_exclusive_sum(sv);
      if (lane < 16u) sg_tot[lane] = sp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (idx < num_blks) blk_sums[idx] = run + p + sg_tot[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 511u) sg_tot[0] = run + p + v + sg_tot[15];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    run = sg_tot[0];
  }
  if (tid == 0u) row_esc[N] = run;
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_lbf11_scan_add(
    device uint* row_esc [[buffer(0)]],
    device const uint* blk_sums [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint idx = tg * 512u + tid;
  if (idx < N) row_esc[idx] += blk_sums[tg];
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_lbf11_pack_rows(
    device const bfloat* W [[buffer(0)]],
    device const TfLbf11Meta* meta [[buffer(1)]],
    device const uint* row_esc [[buffer(2)]],
    device uchar* data_out [[buffer(3)]],
    device uchar* esc_out [[buffer(4)]],
    device uint4* row_esc4_out [[buffer(5)]],
    constant uint2& nk [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = nk.x, K = nk.y;
  const uint n = tg * 4u + sg;
  if (n >= N) return;
  const uint e_base = meta[0].e_base;
  const uint blocks = K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  device const uint4* wr = reinterpret_cast<device const uint4*>(W + ulong(n) * K);
  device uchar* row_p = data_out + ulong(n) * ulong(n_waves) * TF_LBF11_WAVE_BYTES;
  uint esc_cur = row_esc[n];
  const uint w1 = (n_waves == 3u) ? 1u : (n_waves >> 2);
  const uint w2 = (n_waves == 3u) ? 2u : (n_waves >> 1);
  const uint w3 = (n_waves == 3u) ? 3u : ((n_waves * 3u) >> 2);
  uint e0 = esc_cur, e1 = esc_cur, e2 = esc_cur, e3 = esc_cur;

  for (uint wv = 0u; wv < n_waves; ++wv) {
    if (wv == w1) e1 = esc_cur;
    if (wv == w2) e2 = esc_cur;
    if (wv == w3) e3 = esc_cur;
    const uint b = wv * 32u + lane;
    uint sm0 = 0u, sm1 = 0u, bits24 = 0u;
    uchar my_escs[8];
    uint my_cnt = 0u;
    if (b < blocks) {
      const uint4 v = wr[b];
      uchar smb[8];
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) {
        const uint word = v[j >> 1];
        const uint u16 = ((j & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16);
        smb[j] = uchar(((u16 >> 8) & 0x80u) | (u16 & 0x7Fu));
        const uint exp = (u16 >> 7) & 0xFFu;
        const uint diff = exp - e_base;
        const uint ec = (diff < 7u) ? diff : 7u;
        bits24 |= (ec << (j * 3u));
        if (ec == 7u) my_escs[my_cnt++] = uchar(exp);
      }
      sm0 = uint(smb[0]) | (uint(smb[2]) << 8) | (uint(smb[1]) << 16) | (uint(smb[3]) << 24);
      sm1 = uint(smb[4]) | (uint(smb[6]) << 8) | (uint(smb[5]) << 16) | (uint(smb[7]) << 24);
    }
    device uchar* wp = row_p + ulong(wv) * TF_LBF11_WAVE_BYTES;
    reinterpret_cast<device uint2*>(wp)[lane] = uint2(sm0, sm1);
    reinterpret_cast<device ushort*>(wp + 256u)[lane] = ushort(bits24 & 0xFFFFu);
    (wp + 320u)[lane] = uchar(bits24 >> 16);
    const uint pfx = simd_prefix_exclusive_sum(my_cnt);
    for (uint k = 0u; k < my_cnt; ++k) esc_out[esc_cur + pfx + k] = my_escs[k];
    esc_cur += simd_broadcast(pfx + my_cnt, 31u);
  }
  if (lane == 0u) row_esc4_out[n] = uint4(e0, e1, e2, e3);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_lbf11_unpack_bf16(
    device const uchar* data [[buffer(0)]],
    device const uchar* esc [[buffer(1)]],
    device const uint4* row_esc [[buffer(2)]],
    device bfloat* W_out [[buffer(3)]],
    constant TfLbf11Args& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4u + sg;
  if (n >= a.N) return;
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * TF_LBF11_WAVE_BYTES;
  device const uchar* dp = data + ulong(n) * row_stride;
  device uint4* dst = reinterpret_cast<device uint4*>(W_out + ulong(n) * a.K);
  uint esc_cur = row_esc[n].x;
  for (uint wv = 0u; wv < n_waves; ++wv) {
    const uint b = wv * 32u + lane;
    device const uchar* wp = dp + ulong(wv) * TF_LBF11_WAVE_BYTES;
    const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
    const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane]) | (uint(wp[320u + lane]) << 16);
    const uint4 wv4 = tf_lbf11_unpack8(sm2, bits24, esc, esc_cur, a.base_pair);
    if (b < blocks) dst[b] = wv4;
  }
}

// Shared Core LBF11 bit-exact GEMV, intra-TG Split-K GEMV, and fused Gate+Up SwiGLU kernels.

inline void tf_lbf11_store_out(device bfloat* Y, ulong idx, float v, constant TfLbf11Args& a) {
  if ((a.flags & 1u) != 0u) Y[idx] = bfloat(float(Y[idx]) + v);
  else Y[idx] = tf_lbf11_post_bf16(v, a.act_mode, a.streams);
}
inline void tf_lbf11_store_out(device float* Y, ulong idx, float v, constant TfLbf11Args& a) {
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
