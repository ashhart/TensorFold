#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#pragma METAL fp contract(off)
using namespace metal;
using namespace mpp::tensor_ops;

// DFlash2 Fast Hold decode Q4 kernels (TF_INK_DF2_FAST_HOLD): 4KB-TG half-row r8 + software-prefetched linea
constant constexpr int DF4F_NT = 32;
constant constexpr int DF4F_GS = 64;
constant constexpr int DF4F_HEAD_NSG = 4;

struct Df2Q4FastArgs {
  uint rows, stride, n, k, kg;
};

struct df4f_reg_load {
  uint4 w0, w1;
  uint4 q0, q1;
};

inline df4f_reg_load df4f_fetch(const device uint4* wl, const device uint4* sbv, int g, int N, int col) {
  const size_t base = (size_t)g * 64u;
  const size_t sbi = (size_t)g * (size_t)N + (size_t)col;
  return { wl[base], wl[base + 32u], sbv[sbi / 4u], sbv[(sbi + 16u) / 4u] };
}

inline void df4f_unpack(thread half2* b2, uint4 w0, uint4 w1) {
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
inline void df4f_accum_half(thread float (&Cb)[8], thread const PType& P, uint4 q0, uint4 q1, float x0) {
  for (int j = 0; j < 4; ++j) {
    const float s0 = as_type<float>(q0[j] << 16);
    const float b0 = as_type<float>(q0[j] & 0xFFFF0000u);
    const float s1 = as_type<float>(q1[j] << 16);
    const float b1 = as_type<float>(q1[j] & 0xFFFF0000u);
    Cb[j] = fma(s0, P[j], fma(b0, x0, Cb[j]));
    Cb[4 + j] = fma(s1, P[8 + j], fma(b1, x0, Cb[4 + j]));
  }
}

template <typename PType>
inline void df4f_accum_full(thread float (&Cb)[16], thread const PType& P,
                            const float s0[4], const float b0[4], const float s1[4], const float b1[4],
                            float x0, float x1) {
  for (int j = 0; j < 4; ++j) {
    Cb[j] = fma(s0[j], P[j], fma(b0[j], x0, Cb[j]));
    Cb[4 + j] = fma(s0[j], P[4 + j], fma(b0[j], x1, Cb[4 + j]));
    Cb[8 + j] = fma(s1[j], P[8 + j], fma(b1[j], x0, Cb[8 + j]));
    Cb[12 + j] = fma(s1[j], P[12 + j], fma(b1[j], x1, Cb[12 + j]));
  }
}

// Strict 4KB-TG half-row (rows <= 8) SK=4 Q4 linear with software weight prefetch and 1-barrier vectorized bfloat2
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_sk4_r8_4kb(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const int rows = int(a.rows);
  if (rows <= 0 || rows > 8) return;
  const int tile = int(tg.x);
  const int n0 = tile * DF4F_NT;
  const int N = int(a.n);
  if (n0 >= N) return;
  const int K = int(a.k), KG = int(a.kg), stride = int(a.stride);
  const int lane = int(lanei), ks = int(sgi);
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first = (ks * KG) / 4;
  const int last = ((ks + 1) * KG) / 4;
  constexpr auto desc = matmul2d_descriptor(16, DF4F_NT, DF4F_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_all((device bfloat*)X, dextents<int32_t, 2>(K, rows));
  auto a_ref = a_all.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wl = W + (size_t)tile * (size_t)KG * 64u + lane;
  const device uint4* sbv = (const device uint4*)SB;
  float C[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  df4f_reg_load next = {};
  if (first < last) next = df4f_fetch(wl, sbv, first, N, n0 + nb);
  for (int g = first; g < last; ++g) {
    const df4f_reg_load cur = next;
    df4f_unpack(b2, cur.w0, cur.w1);
    if (g + 1 < last) next = df4f_fetch(wl, sbv, g + 1, N, n0 + nb);
    auto x = a_all.slice(g * DF4F_GS, 0);
    op.run(x, cb, P);
    const float x0 = (mb < rows) ? XS[(size_t)g * stride + mb] : 0.0f;
    df4f_accum_half(C, P, cur.q0, cur.q1, x0);
  }
  threadgroup float part[4 * 8 * 32];
  for (int i = 0; i < 8; ++i) part[(ks * 8 + i) * 32 + lane] = C[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int loc_i = 2 * ks;
  const int out_n = n0 + nb + 16 * (loc_i >> 2) + (loc_i & 3);
  if (mb < rows && out_n + 1 < N) {
    float v0 = part[loc_i * 32 + lane];
    float v1 = part[(loc_i + 1) * 32 + lane];
    for (int s2 = 1; s2 < 4; ++s2) {
      const int off = (s2 * 8 + loc_i) * 32 + lane;
      v0 += part[off];
      v1 += part[off + 32];
    }
    *(device bfloat2*)(Y + (size_t)mb * N + out_n) =
        bfloat2(static_cast<bfloat>(v0), static_cast<bfloat>(v1));
  }
}

// Strict 4KB-TG half-row (rows <= 8) SK=8 Q4 linear with software weight prefetch and 2-half 4KB reduction.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_df2_q4_sk8_r8_4kb(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const int rows = int(a.rows);
  if (rows <= 0 || rows > 8) return;
  const int tile = int(tg.x);
  const int n0 = tile * DF4F_NT;
  const int N = int(a.n);
  if (n0 >= N) return;
  const int K = int(a.k), KG = int(a.kg), stride = int(a.stride);
  const int lane = int(lanei), ks = int(sgi);
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first = (ks * KG) / 8;
  const int last = ((ks + 1) * KG) / 8;
  constexpr auto desc = matmul2d_descriptor(16, DF4F_NT, DF4F_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_all((device bfloat*)X, dextents<int32_t, 2>(K, rows));
  auto a_ref = a_all.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wl = W + (size_t)tile * (size_t)KG * 64u + lane;
  const device uint4* sbv = (const device uint4*)SB;
  float C[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  df4f_reg_load next = {};
  if (first < last) next = df4f_fetch(wl, sbv, first, N, n0 + nb);
  for (int g = first; g < last; ++g) {
    const df4f_reg_load cur = next;
    df4f_unpack(b2, cur.w0, cur.w1);
    if (g + 1 < last) next = df4f_fetch(wl, sbv, g + 1, N, n0 + nb);
    auto x = a_all.slice(g * DF4F_GS, 0);
    op.run(x, cb, P);
    const float x0 = (mb < rows) ? XS[(size_t)g * stride + mb] : 0.0f;
    df4f_accum_half(C, P, cur.q0, cur.q1, x0);
  }
  threadgroup float part[8 * 4 * 32];
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int hi_off = half_idx * 4;
    for (int i = 0; i < 4; ++i) part[(ks * 4 + i) * 32 + lane] = C[hi_off + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks < 2) {
      const int loc_i = 2 * ks;
      const int out_n = n0 + nb + 16 * half_idx + loc_i;
      if (mb < rows && out_n + 1 < N) {
        float v0 = part[loc_i * 32 + lane];
        float v1 = part[(loc_i + 1) * 32 + lane];
        for (int s2 = 1; s2 < 8; ++s2) {
          const int off = (s2 * 4 + loc_i) * 32 + lane;
          v0 += part[off];
          v1 += part[off + 32];
        }
        *(device bfloat2*)(Y + (size_t)mb * N + out_n) =
            bfloat2(static_cast<bfloat>(v0), static_cast<bfloat>(v1));
      }
    }
    if (half_idx == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Zero-TG half-row (rows <= 8) 4-SG Q4 draft head with software weight prefetch (0-ULP to tf_df2_q4_head_r16).
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_head_r8(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const int rows = int(a.rows);
  if (rows <= 0 || rows > 8) return;
  const int tile = int(tg.x) * DF4F_HEAD_NSG + int(sgi);
  const int n0 = tile * DF4F_NT;
  const int N = int(a.n);
  if (n0 >= N) return;
  const int K = int(a.k), KG = int(a.kg), stride = int(a.stride);
  const int lane = int(lanei);
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  constexpr auto desc = matmul2d_descriptor(16, DF4F_NT, DF4F_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_all((device bfloat*)X, dextents<int32_t, 2>(K, rows));
  auto a_ref = a_all.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wl = W + (size_t)tile * (size_t)KG * 64u + lane;
  const device uint4* sbv = (const device uint4*)SB;
  float C[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  df4f_reg_load next = {};
  if (KG > 0) next = df4f_fetch(wl, sbv, 0, N, n0 + nb);
  for (int g = 0; g < KG; ++g) {
    const df4f_reg_load cur = next;
    df4f_unpack(b2, cur.w0, cur.w1);
    if (g + 1 < KG) next = df4f_fetch(wl, sbv, g + 1, N, n0 + nb);
    auto x = a_all.slice(g * DF4F_GS, 0);
    op.run(x, cb, P);
    const float x0 = (mb < rows) ? XS[(size_t)g * stride + mb] : 0.0f;
    df4f_accum_half(C, P, cur.q0, cur.q1, x0);
  }
  if (mb < rows) {
    if (n0 + nb + 3 < N) {
      *(device bfloat4*)(Y + (size_t)mb * N + n0 + nb) =
          bfloat4(static_cast<bfloat>(C[0]), static_cast<bfloat>(C[1]),
                  static_cast<bfloat>(C[2]), static_cast<bfloat>(C[3]));
    }
    if (n0 + nb + 19 < N) {
      *(device bfloat4*)(Y + (size_t)mb * N + n0 + nb + 16) =
          bfloat4(static_cast<bfloat>(C[4]), static_cast<bfloat>(C[5]),
                  static_cast<bfloat>(C[6]), static_cast<bfloat>(C[7]));
    }
  }
}

// Software-prefetched multi-band SK=4 (8KB TG) / SK=8 (8KB TG) Q4 linears for rows 9..64 (0-ULP).
template <int SK, int B, bool PREFETCH>
inline void df4f_linear_pf_body(
    const device bfloat* X, const device uint4* W, const device bfloat* SB, const device float* XS,
    device bfloat* Y, constant Df2Q4FastArgs& a, uint sgi, uint lanei, uint2 tg, threadgroup float* part) {
  const int r0 = int(tg.y) * (16 * B);
  const int rows_rem = int(a.rows) - r0;
  if (rows_rem <= 0) return;
  const int tile = int(tg.x);
  const int n0 = tile * DF4F_NT;
  const int N = int(a.n);
  if (n0 >= N) return;
  const int K = int(a.k), KG = int(a.kg), stride = int(a.stride);
  const int lane = int(lanei), ks = int(sgi);
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first = (ks * KG) / SK;
  const int last = ((ks + 1) * KG) / SK;
  const int tile_rows = min(rows_rem, 16 * B);
  X += (size_t)r0 * K;
  Y += (size_t)r0 * N;
  XS += r0;
  constexpr auto desc = matmul2d_descriptor(16, DF4F_NT, DF4F_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_all((device bfloat*)X, dextents<int32_t, 2>(K, tile_rows));
  auto a_ref = a_all.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wl = W + (size_t)tile * (size_t)KG * 64u + lane;
  const device uint4* sbv = (const device uint4*)SB;
  float C[B][16];
  for (int rb = 0; rb < B; ++rb) {
    for (int i = 0; i < 16; ++i) C[rb][i] = 0.0f;
  }
  df4f_reg_load next = {};
  if constexpr (PREFETCH) {
    if (first < last) next = df4f_fetch(wl, sbv, first, N, n0 + nb);
  }
  for (int g = first; g < last; ++g) {
    const df4f_reg_load cur = PREFETCH ? next : df4f_fetch(wl, sbv, g, N, n0 + nb);
    df4f_unpack(b2, cur.w0, cur.w1);
    if constexpr (PREFETCH) {
      if (g + 1 < last) next = df4f_fetch(wl, sbv, g + 1, N, n0 + nb);
    }
    float s0[4], b0[4], s1[4], b1[4];
    for (int j = 0; j < 4; ++j) {
      s0[j] = as_type<float>(cur.q0[j] << 16);
      b0[j] = as_type<float>(cur.q0[j] & 0xFFFF0000u);
      s1[j] = as_type<float>(cur.q1[j] << 16);
      b1[j] = as_type<float>(cur.q1[j] & 0xFFFF0000u);
    }
    const size_t x_base = (size_t)g * stride + mb;
    for (int rb = 0; rb < B; ++rb) {
      const int br = 16 * rb;
      if (br < tile_rows) {
        auto x = a_all.slice(g * DF4F_GS, br);
        op.run(x, cb, P);
        const float x0 = (br + mb < tile_rows) ? XS[x_base + br] : 0.0f;
        const float x1 = (br + mb + 8 < tile_rows) ? XS[x_base + br + 8] : 0.0f;
        df4f_accum_full(C[rb], P, s0, b0, s1, b1, x0, x1);
      }
    }
  }
  for (int rb = 0; rb < B; ++rb) {
    const int br = 16 * rb;
    if (br >= tile_rows) break;
    const int M_b = min(tile_rows - br, 16);
    if constexpr (SK == 4) {
      for (int i = 0; i < 16; ++i) part[(ks * 16 + i) * 32 + lane] = C[rb][i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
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
      if (rb + 1 < B) threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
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
}

template <int B, bool PREFETCH>
inline void df4f_head_pf_body(
    const device bfloat* X, const device uint4* W, const device bfloat* SB, const device float* XS,
    device bfloat* Y, constant Df2Q4FastArgs& a, uint sgi, uint lanei, uint2 tg) {
  const int r0 = int(tg.y) * (16 * B);
  const int rows_rem = int(a.rows) - r0;
  if (rows_rem <= 0) return;
  const int tile = int(tg.x) * DF4F_HEAD_NSG + int(sgi);
  const int n0 = tile * DF4F_NT;
  const int N = int(a.n);
  if (n0 >= N) return;
  const int K = int(a.k), KG = int(a.kg), stride = int(a.stride);
  const int lane = int(lanei);
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int tile_rows = min(rows_rem, 16 * B);
  X += (size_t)r0 * K;
  Y += (size_t)r0 * N;
  XS += r0;
  constexpr auto desc = matmul2d_descriptor(16, DF4F_NT, DF4F_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a_all((device bfloat*)X, dextents<int32_t, 2>(K, tile_rows));
  auto a_ref = a_all.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_ref)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wl = W + (size_t)tile * (size_t)KG * 64u + lane;
  const device uint4* sbv = (const device uint4*)SB;
  float C[B][16];
  for (int rb = 0; rb < B; ++rb) {
    for (int i = 0; i < 16; ++i) C[rb][i] = 0.0f;
  }
  df4f_reg_load next = {};
  if constexpr (PREFETCH) {
    if (KG > 0) next = df4f_fetch(wl, sbv, 0, N, n0 + nb);
  }
  for (int g = 0; g < KG; ++g) {
    const df4f_reg_load cur = PREFETCH ? next : df4f_fetch(wl, sbv, g, N, n0 + nb);
    df4f_unpack(b2, cur.w0, cur.w1);
    if constexpr (PREFETCH) {
      if (g + 1 < KG) next = df4f_fetch(wl, sbv, g + 1, N, n0 + nb);
    }
    float s0[4], b0[4], s1[4], b1[4];
    for (int j = 0; j < 4; ++j) {
      s0[j] = as_type<float>(cur.q0[j] << 16);
      b0[j] = as_type<float>(cur.q0[j] & 0xFFFF0000u);
      s1[j] = as_type<float>(cur.q1[j] << 16);
      b1[j] = as_type<float>(cur.q1[j] & 0xFFFF0000u);
    }
    const size_t x_base = (size_t)g * stride + mb;
    for (int rb = 0; rb < B; ++rb) {
      const int br = 16 * rb;
      if (br < tile_rows) {
        auto x = a_all.slice(g * DF4F_GS, br);
        op.run(x, cb, P);
        const float x0 = (br + mb < tile_rows) ? XS[x_base + br] : 0.0f;
        const float x1 = (br + mb + 8 < tile_rows) ? XS[x_base + br + 8] : 0.0f;
        df4f_accum_full(C[rb], P, s0, b0, s1, b1, x0, x1);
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
void tf_df2_q4_sk4_pf_r16(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[4 * 16 * 32];
  df4f_linear_pf_body<4, 1, true>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_sk4_pf_r32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[4 * 16 * 32];
  df4f_linear_pf_body<4, 2, true>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_df2_q4_sk8_8kb_pf_r16(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[8 * 8 * 32];
  df4f_linear_pf_body<8, 1, true>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_df2_q4_sk8_8kb_pf_r32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[8 * 8 * 32];
  df4f_linear_pf_body<8, 2, true>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_head_pf_r16(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  df4f_head_pf_body<1, true>(X, W, SB, XS, Y, a, sgi, lanei, tg);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_head_pf_r32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  df4f_head_pf_body<2, true>(X, W, SB, XS, Y, a, sgi, lanei, tg);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_sk4_pf_r64(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[4 * 16 * 32];
  df4f_linear_pf_body<4, 4, true>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_df2_q4_sk8_8kb_pf_r64(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float part[8 * 8 * 32];
  df4f_linear_pf_body<8, 4, true>(X, W, SB, XS, Y, a, sgi, lanei, tg, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_df2_q4_head_pf_r64(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device float* XS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Df2Q4FastArgs& a [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  df4f_head_pf_body<4, true>(X, W, SB, XS, Y, a, sgi, lanei, tg);
}
