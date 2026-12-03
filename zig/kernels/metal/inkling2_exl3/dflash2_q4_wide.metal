#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#pragma METAL fp contract(off)
using namespace metal;
using namespace mpp::tensor_ops;

// Multi-row MLX affine-4 g64 reg-order kernels for Inkling 2 Mini DFlash2 (TF_INK_DF2_FUSE_OPS).
constant constexpr int DF4_NT = 32;
constant constexpr int DF4_GS = 64;
constant constexpr int DF4_HEAD_NSG = 4;

struct Df2Q4WideArgs {
  uint rows, stride, n, k, kg;
};

struct Df2Q4XsumArgs {
  uint rows, stride, k, kg;
};

// Coalesced per-row group sums for arbitrary K (multiple of 64): 8KB TG per 64-group chunk, left-to-right FP32 order.
[[kernel, max_total_threads_per_threadgroup(64)]]
void tf_df2_q4_xsum(
    const device bfloat* X [[buffer(0)]], device float* XS [[buffer(1)]],
    constant Df2Q4XsumArgs& a [[buffer(2)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x;
  const uint g0 = tg.y * 64u;
  if (row >= a.rows || g0 >= a.kg) return;
  const uint ng = min(64u, a.kg - g0);
  const uint vec_count = ng * 16u;
  threadgroup bfloat4 buf[1024];
  const device bfloat4* xp = (const device bfloat4*)(X + (size_t)row * a.k + (size_t)g0 * DF4_GS);
  for (uint i = t; i < vec_count; i += 64u) buf[i] = xp[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < ng) {
    float acc = 0.0f;
    const uint base = t * 16u;
    for (uint i = 0u; i < 16u; ++i) {
      const bfloat4 v = buf[base + i];
      acc += float(v.x);
      acc += float(v.y);
      acc += float(v.z);
      acc += float(v.w);
    }
    XS[(size_t)(g0 + t) * a.stride + row] = acc;
  }
}

// Unpack 4-bit reg-order codes into fp16 cooperative tensor registers (bit-exact to core/lane_projection.metal).
inline void df4_unpack_codes(thread half2* b2, uint4 w0, uint4 w1) {
  const half2 bias = half2(1024.0h);
  for (int w = 0; w < 8; ++w) {
    const int e = 16 * (w & 1) + 2 * (w >> 1);
    const uint word = w < 4 ? w0[w] : w1[w - 4];
    const uint lo = word & 0x0F0F0F0Fu;
    const uint hi = (word >> 4) & 0x0F0F0F0Fu;
    b2[e] = as_type<half2>((lo & 0x00FF00FFu) | 0x64006400u) - bias;
    b2[e + 1] = as_type<half2>((hi & 0x00FF00FFu) | 0x64006400u) - bias;
    b2[e + 8] = as_type<half2>(((lo >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
    b2[e + 9] = as_type<half2>(((hi >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
  }
}

template <typename PType>
inline void df4_accum_band(thread float (&Cb)[16], thread const PType& P,
                           const float s0[4], const float b0[4], const float s1[4], const float b1[4],
                           float x0, float x1) {
  for (int j = 0; j < 4; ++j) {
    Cb[j] = fma(s0[j], P[j], fma(b0[j], x0, Cb[j]));
    Cb[4 + j] = fma(s0[j], P[4 + j], fma(b0[j], x1, Cb[4 + j]));
    Cb[8 + j] = fma(s1[j], P[8 + j], fma(b1[j], x0, Cb[8 + j]));
    Cb[12 + j] = fma(s1[j], P[12 + j], fma(b1[j], x1, Cb[12 + j]));
  }
}

// Single-weight-read multi-band Q4 reg-order linear kernel with split-K parallel reduction and vectorized stores.
template <int SK, int B>
inline void df4_linear_body(
    const device bfloat* X, const device uint4* W, const device bfloat* SB, const device float* XS,
    device bfloat* Y, constant Df2Q4WideArgs& a, uint sgi, uint lanei, uint2 tg, threadgroup float* part) {
  const int r0 = int(tg.y) * (16 * B);
  const int rows_rem = int(a.rows) - r0;
  if (rows_rem <= 0) return;
  const int tile = int(tg.x);
  const int n0 = tile * DF4_NT;
  const int N = int(a.n);
  if (n0 >= N) return;
  const int K = int(a.k);
  const int KG = int(a.kg);
  const int stride = int(a.stride);
  const int lane = int(lanei);
  const int ks = int(sgi);
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first = (ks * KG) / SK;
  const int last = ((ks + 1) * KG) / SK;
  const int tile_rows = min(rows_rem, 16 * B);
  X += (size_t)r0 * K;
  Y += (size_t)r0 * N;
  XS += r0;
  constexpr auto desc = matmul2d_descriptor(16, DF4_NT, DF4_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_all((device bfloat*)X, dextents<int32_t, 2>(K, tile_rows));
  auto a_ref = a_all.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wl = W + (size_t)tile * KG * 64 + lane;
  const device uint4* sbv = (const device uint4*)SB;
  float C[B][16];
  for (int rb = 0; rb < B; ++rb) {
    for (int i = 0; i < 16; ++i) C[rb][i] = 0.0f;
  }
  for (int g = first; g < last; ++g) {
    const size_t base = (size_t)g * 64;
    df4_unpack_codes(b2, wl[base], wl[base + 32]);
    const size_t sbi = (size_t)g * N + (n0 + nb);
    const uint4 q0 = sbv[sbi / 4];
    const uint4 q1 = sbv[(sbi + 16) / 4];
    float s0[4], b0[4], s1[4], b1[4];
    for (int j = 0; j < 4; ++j) {
      s0[j] = as_type<float>(q0[j] << 16);
      b0[j] = as_type<float>(q0[j] & 0xFFFF0000u);
      s1[j] = as_type<float>(q1[j] << 16);
      b1[j] = as_type<float>(q1[j] & 0xFFFF0000u);
    }
    const size_t x_base = (size_t)g * stride + mb;
    for (int rb = 0; rb < B; ++rb) {
      const int br = 16 * rb;
      if (br < tile_rows) {
        auto x = a_all.slice(g * DF4_GS, br);
        op.run(x, cb, P);
        const float x0 = (br + mb < tile_rows) ? XS[x_base + br] : 0.0f;
        const float x1 = (br + mb + 8 < tile_rows) ? XS[x_base + br + 8] : 0.0f;
        df4_accum_band(C[rb], P, s0, b0, s1, b1, x0, x1);
      }
    }
  }
  for (int rb = 0; rb < B; ++rb) {
    const int br = 16 * rb;
    if (br >= tile_rows) break;
    const int M_b = min(tile_rows - br, 16);
    for (int i = 0; i < 16; ++i) part[(ks * 16 + i) * 32 + lane] = C[rb][i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (SK == 4) {
      const int base_i = 4 * ks;
      const int out_m = mb + 8 * ((base_i >> 2) & 1);
      const int out_n = n0 + nb + 16 * (base_i >> 3);
      if (out_m < M_b && out_n + 3 < N) {
        float v0 = part[base_i * 32 + lane];
        float v1 = part[(base_i + 1) * 32 + lane];
        float v2 = part[(base_i + 2) * 32 + lane];
        float v3 = part[(base_i + 3) * 32 + lane];
        for (int s2 = 1; s2 < 4; ++s2) {
          const int off = (s2 * 16 + base_i) * 32 + lane;
          v0 += part[off];
          v1 += part[off + 32];
          v2 += part[off + 64];
          v3 += part[off + 96];
        }
        *(device bfloat4*)(Y + (size_t)(br + out_m) * N + out_n) =
            bfloat4(static_cast<bfloat>(v0), static_cast<bfloat>(v1),
                    static_cast<bfloat>(v2), static_cast<bfloat>(v3));
      }
    } else {
      const int base_i = 2 * ks;
      const int out_m = mb + 8 * ((base_i >> 2) & 1);
      const int out_n = n0 + nb + 16 * (base_i >> 3) + (base_i & 3);
      if (out_m < M_b && out_n + 1 < N) {
        float v0 = part[base_i * 32 + lane];
        float v1 = part[(base_i + 1) * 32 + lane];
        for (int s2 = 1; s2 < SK; ++s2) {
          const int off = (s2 * 16 + base_i) * 32 + lane;
          v0 += part[off];
          v1 += part[off + 32];
        }
        *(device bfloat2*)(Y + (size_t)(br + out_m) * N + out_n) =
            bfloat2(static_cast<bfloat>(v0), static_cast<bfloat>(v1));
      }
    }
    if (rb + 1 < B) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_sk4_r16(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[4 * 16 * 32];
  df4_linear_body<4, 1>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_sk4_r32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[4 * 16 * 32];
  df4_linear_body<4, 2>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_sk4_r64(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[4 * 16 * 32];
  df4_linear_body<4, 4>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_df2_q4_sk8_r16(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[8 * 16 * 32];
  df4_linear_body<8, 1>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_df2_q4_sk8_r32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[8 * 16 * 32];
  df4_linear_body<8, 2>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

// Zero-TG 4-SG (128-col/TG) multi-row SK=1 Q4 draft head kernel: bit-exact to tf_lane_reg(sk=1).
template <int B>
inline void df4_head_body(
    const device bfloat* X, const device uint4* W, const device bfloat* SB, const device float* XS,
    device bfloat* Y, constant Df2Q4WideArgs& a, uint sgi, uint lanei, uint2 tg) {
  const int r0 = int(tg.y) * (16 * B);
  const int rows_rem = int(a.rows) - r0;
  if (rows_rem <= 0) return;
  const int tile = int(tg.x) * DF4_HEAD_NSG + int(sgi);
  const int n0 = tile * DF4_NT;
  const int N = int(a.n);
  if (n0 >= N) return;
  const int K = int(a.k);
  const int KG = int(a.kg);
  const int stride = int(a.stride);
  const int lane = int(lanei);
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int tile_rows = min(rows_rem, 16 * B);
  X += (size_t)r0 * K;
  Y += (size_t)r0 * N;
  XS += r0;
  constexpr auto desc = matmul2d_descriptor(16, DF4_NT, DF4_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_all((device bfloat*)X, dextents<int32_t, 2>(K, tile_rows));
  auto a_ref = a_all.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wl = W + (size_t)tile * KG * 64 + lane;
  const device uint4* sbv = (const device uint4*)SB;
  float C[B][16];
  for (int rb = 0; rb < B; ++rb) {
    for (int i = 0; i < 16; ++i) C[rb][i] = 0.0f;
  }
  for (int g = 0; g < KG; ++g) {
    const size_t base = (size_t)g * 64;
    df4_unpack_codes(b2, wl[base], wl[base + 32]);
    const size_t sbi = (size_t)g * N + (n0 + nb);
    const uint4 q0 = sbv[sbi / 4];
    const uint4 q1 = sbv[(sbi + 16) / 4];
    float s0[4], b0[4], s1[4], b1[4];
    for (int j = 0; j < 4; ++j) {
      s0[j] = as_type<float>(q0[j] << 16);
      b0[j] = as_type<float>(q0[j] & 0xFFFF0000u);
      s1[j] = as_type<float>(q1[j] << 16);
      b1[j] = as_type<float>(q1[j] & 0xFFFF0000u);
    }
    const size_t x_base = (size_t)g * stride + mb;
    for (int rb = 0; rb < B; ++rb) {
      const int br = 16 * rb;
      if (br < tile_rows) {
        auto x = a_all.slice(g * DF4_GS, br);
        op.run(x, cb, P);
        const float x0 = (br + mb < tile_rows) ? XS[x_base + br] : 0.0f;
        const float x1 = (br + mb + 8 < tile_rows) ? XS[x_base + br + 8] : 0.0f;
        df4_accum_band(C[rb], P, s0, b0, s1, b1, x0, x1);
      }
    }
  }
  for (int rb = 0; rb < B; ++rb) {
    const int br = 16 * rb;
    if (br >= tile_rows) break;
    const int M_b = min(tile_rows - br, 16);
    for (int grp = 0; grp < 4; ++grp) {
      const int base_i = 4 * grp;
      const int out_m = mb + 8 * ((base_i >> 2) & 1);
      const int out_n = n0 + nb + 16 * (base_i >> 3);
      if (out_m < M_b && out_n + 3 < N) {
        *(device bfloat4*)(Y + (size_t)(br + out_m) * N + out_n) =
            bfloat4(static_cast<bfloat>(C[rb][base_i]), static_cast<bfloat>(C[rb][base_i + 1]),
                    static_cast<bfloat>(C[rb][base_i + 2]), static_cast<bfloat>(C[rb][base_i + 3]));
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_head_r16(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  df4_head_body<1>(X, W, SB, XS, Y, a, sgi, lanei, tg);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_head_r32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  df4_head_body<2>(X, W, SB, XS, Y, a, sgi, lanei, tg);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_head_r64(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  df4_head_body<4>(X, W, SB, XS, Y, a, sgi, lanei, tg);
}

// Strict 8KB-TG (2-half reduction) SK=8 multi-band Q4 reg-order linear kernel: 0-ULP bit-exact to tf_df2_q4_sk8.
template <int B>
inline void df4_linear_sk8_8kb_body(
    const device bfloat* X, const device uint4* W, const device bfloat* SB, const device float* XS,
    device bfloat* Y, constant Df2Q4WideArgs& a, uint sgi, uint lanei, uint2 tg, threadgroup float* part) {
  const int r0 = int(tg.y) * (16 * B);
  const int rows_rem = int(a.rows) - r0;
  if (rows_rem <= 0) return;
  const int tile = int(tg.x);
  const int n0 = tile * DF4_NT;
  const int N = int(a.n);
  if (n0 >= N) return;
  const int K = int(a.k);
  const int KG = int(a.kg);
  const int stride = int(a.stride);
  const int lane = int(lanei);
  const int ks = int(sgi);
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first = (ks * KG) / 8;
  const int last = ((ks + 1) * KG) / 8;
  const int tile_rows = min(rows_rem, 16 * B);
  X += (size_t)r0 * K;
  Y += (size_t)r0 * N;
  XS += r0;
  constexpr auto desc = matmul2d_descriptor(16, DF4_NT, DF4_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_all((device bfloat*)X, dextents<int32_t, 2>(K, tile_rows));
  auto a_ref = a_all.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wl = W + (size_t)tile * KG * 64 + lane;
  const device uint4* sbv = (const device uint4*)SB;
  float C[B][16];
  for (int rb = 0; rb < B; ++rb) {
    for (int i = 0; i < 16; ++i) C[rb][i] = 0.0f;
  }
  for (int g = first; g < last; ++g) {
    const size_t base = (size_t)g * 64;
    df4_unpack_codes(b2, wl[base], wl[base + 32]);
    const size_t sbi = (size_t)g * N + (n0 + nb);
    const uint4 q0 = sbv[sbi / 4];
    const uint4 q1 = sbv[(sbi + 16) / 4];
    float s0[4], b0[4], s1[4], b1[4];
    for (int j = 0; j < 4; ++j) {
      s0[j] = as_type<float>(q0[j] << 16);
      b0[j] = as_type<float>(q0[j] & 0xFFFF0000u);
      s1[j] = as_type<float>(q1[j] << 16);
      b1[j] = as_type<float>(q1[j] & 0xFFFF0000u);
    }
    const size_t x_base = (size_t)g * stride + mb;
    for (int rb = 0; rb < B; ++rb) {
      const int br = 16 * rb;
      if (br < tile_rows) {
        auto x = a_all.slice(g * DF4_GS, br);
        op.run(x, cb, P);
        const float x0 = (br + mb < tile_rows) ? XS[x_base + br] : 0.0f;
        const float x1 = (br + mb + 8 < tile_rows) ? XS[x_base + br + 8] : 0.0f;
        df4_accum_band(C[rb], P, s0, b0, s1, b1, x0, x1);
      }
    }
  }
  for (int rb = 0; rb < B; ++rb) {
    const int br = 16 * rb;
    if (br >= tile_rows) break;
    const int M_b = min(tile_rows - br, 16);
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
      const int hi_off = half_idx * 8;
      for (int i = 0; i < 8; ++i) part[(ks * 8 + i) * 32 + lane] = C[rb][hi_off + i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (ks < 4) {
        const int loc_i = 2 * ks;
        const int base_i = hi_off + loc_i;
        const int out_m = mb + 8 * ((base_i >> 2) & 1);
        const int out_n = n0 + nb + 16 * (base_i >> 3) + (base_i & 3);
        if (out_m < M_b && out_n + 1 < N) {
          float v0 = part[loc_i * 32 + lane];
          float v1 = part[(loc_i + 1) * 32 + lane];
          for (int s2 = 1; s2 < 8; ++s2) {
            const int off = (s2 * 8 + loc_i) * 32 + lane;
            v0 += part[off];
            v1 += part[off + 32];
          }
          *(device bfloat2*)(Y + (size_t)(br + out_m) * N + out_n) =
              bfloat2(static_cast<bfloat>(v0), static_cast<bfloat>(v1));
        }
      }
      if (half_idx == 0 || rb + 1 < B) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_df2_q4_sk8_8kb_r16(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[8 * 8 * 32];
  df4_linear_sk8_8kb_body<1>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_df2_q4_sk8_8kb_r32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[8 * 8 * 32];
  df4_linear_sk8_8kb_body<2>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_df2_q4_sk8_8kb_r64(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4WideArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[8 * 8 * 32];
  df4_linear_sk8_8kb_body<4>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}
