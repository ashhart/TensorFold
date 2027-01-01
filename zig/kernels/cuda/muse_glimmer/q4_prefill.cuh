// 4-warp cp.async + ldmatrix BM=64 L2-cached prefill W4A16 MMA (sm_80..sm_121, 0-spill, 0-ULP).
#pragma once

#include "muse_glimmer/q4_common.cuh"

namespace mg_q4 {

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr) {
    uint32_t r[4];
    qmm_frag::ldmatrix4(r, smem_addr);
    a0 = r[0];
    a1 = r[1];
    a2 = r[2];
    a3 = r[3];
}

// Bit-exact 0-ULP pair dequant using single-instruction I2F on XU pipe (identical to dequant_pair_bf162 for all 0..15).
__device__ __forceinline__ uint32_t dequant_pair_fast_bf162(uint32_t packed_byte, float sc, float off) {
    const float w0 = __fmul_rn(__fadd_rn(__uint2float_rn(packed_byte & 0xFu), off), sc);
    const float w1 = __fmul_rn(__fadd_rn(__uint2float_rn((packed_byte >> 4) & 0xFu), off), sc);
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(w0), "f"(w1));
    return out;
}

// Asynchronous 64x64 BF16 tile load into XOR-swizzled SMEM (128 threads = 4 cp16z/thread, 0 bank conflicts).
__device__ __forceinline__ void cp_x_m64_k64(
    uint16_t (*s_x)[64], const uint16_t* x, int m_base, int M, int K, int k_off) {
    const int tid = threadIdx.x;
    const int c_vec = tid & 7;
    const int r_step = tid >> 3;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = ri * 16 + r_step;
        const int gr = m_base + r;
        const int sc = c_vec ^ (r & 7);
        const void* src = (gr < M)
                              ? static_cast<const void*>(x + static_cast<int64_t>(gr) * static_cast<int64_t>(K) + k_off + c_vec * 8)
                              : static_cast<const void*>(x);
        tf_common::cp16z(&s_x[r][sc * 8], src, gr < M);
    }
    tf_common::cp_commit();
}

__device__ __forceinline__ void load_a_m64_swz(
    const uint16_t (*s_x)[64], int rm, int k16, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const int ldm_r = rm + (lane & 15);
    const int ldm_c = (k16 * 2 + (lane >> 4)) ^ (ldm_r & 7);
    ldmatrix_x4(a0, a1, a2, a3, tf_common::smem(&s_x[ldm_r][ldm_c * 8]));
}

}  // namespace mg_q4

// 4-warp (1x4) BM=64 x BN=64 prefill GEMM: grid.x = M_tiles, grid.y = N_tiles (16 KiB SMEM, 0-spill, 0-ULP).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_q4_gemm_mma_m64(const uint16_t* x, const uint32_t* __restrict__ w_mma,
                      const uint32_t* __restrict__ w_so, void* __restrict__ out,
                      int M, int N, int K, int out_f32, int splits) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    __shared__ uint16_t s_x[2][64][64];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_base = static_cast<int>(blockIdx.x) * 64;
    const int sp = static_cast<int>(blockIdx.z);
    const int n_tile0 = static_cast<int>(blockIdx.y) * 8 + warp * 2;
    const int n_tile1 = n_tile0 + 1;
    const int n0 = n_tile0 * 8;
    const int n1 = n_tile1 * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;
    const int grp0 = (sp * n_groups) / splits;
    const int grp1 = ((sp + 1) * n_groups) / splits;
    if (grp0 >= grp1) return;

    float d0[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                      {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d1[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                      {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_mma);
    const int64_t gbase0 = static_cast<int64_t>(grp0) * n_tiles;
    mg_q4::cp_x_m64_k64(s_x[0], x, m_base, M, K, grp0 << 8);
    uint32_t so0_c = (n0 < N) ? __ldg(w_so + (gbase0 + n_tile0) * 8 + g) : 0u;
    uint32_t so1_c = (n1 < N) ? __ldg(w_so + (gbase0 + n_tile1) * 8 + g) : 0u;
    uint4 w0_c = (n0 < N) ? tf_common::ld_nc_evict_first(w_v4 + (gbase0 + n_tile0) * 64 + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_c = (n1 < N) ? tf_common::ld_nc_evict_first(w_v4 + (gbase0 + n_tile1) * 64 + lane) : make_uint4(0u, 0u, 0u, 0u);
    tf_common::cp_wait<0>();
    __syncthreads();

    int stage = 0;
    const int total_chunks = (grp1 - grp0) * 4;
    for (int ci = 0; ci < total_chunks; ++ci) {
        if (ci + 1 < total_chunks) {
            mg_q4::cp_x_m64_k64(s_x[stage ^ 1], x, m_base, M, K, (grp0 << 8) + (ci + 1) * 64);
        }
        uint4 w0_n = w0_c, w1_n = w1_c;
        uint32_t so0_n = so0_c, so1_n = so1_c;
        if ((ci & 1) == 1 && ci + 1 < total_chunks) {
            const int ngrp = grp0 + ((ci + 1) >> 2);
            const int nhalf = ((ci + 1) >> 1) & 1;
            const int64_t ngb = static_cast<int64_t>(ngrp) * n_tiles;
            if (n0 < N) w0_n = tf_common::ld_nc_evict_first(w_v4 + (ngb + n_tile0) * 64 + nhalf * 32 + lane);
            if (n1 < N) w1_n = tf_common::ld_nc_evict_first(w_v4 + (ngb + n_tile1) * 64 + nhalf * 32 + lane);
            if (nhalf == 0) {
                if (n0 < N) so0_n = __ldg(w_so + (ngb + n_tile0) * 8 + g);
                if (n1 < N) so1_n = __ldg(w_so + (ngb + n_tile1) * 8 + g);
            }
        }
        const float sc0 = __half2float(__ushort_as_half(static_cast<uint16_t>(so0_c & 0xFFFFu)));
        const float off0 = __half2float(__ushort_as_half(static_cast<uint16_t>(so0_c >> 16)));
        const float sc1 = __half2float(__ushort_as_half(static_cast<uint16_t>(so1_c & 0xFFFFu)));
        const float off1 = __half2float(__ushort_as_half(static_cast<uint16_t>(so1_c >> 16)));
        const int sub0 = (ci & 1) * 2;
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const uint32_t pk0 = mg_q4::comp4(w0_c, sub0 + s2);
            const uint32_t pk1 = mg_q4::comp4(w1_c, sub0 + s2);
#pragma unroll
            for (int k2 = 0; k2 < 2; ++k2) {
                const int sh = k2 * 16;
                const uint32_t b0_0 = (n0 < N) ? mg_q4::dequant_pair_fast_bf162((pk0 >> sh) & 0xFFu, sc0, off0) : 0u;
                const uint32_t b0_1 = (n0 < N) ? mg_q4::dequant_pair_fast_bf162((pk0 >> (sh + 8)) & 0xFFu, sc0, off0) : 0u;
                const uint32_t b1_0 = (n1 < N) ? mg_q4::dequant_pair_fast_bf162((pk1 >> sh) & 0xFFu, sc1, off1) : 0u;
                const uint32_t b1_1 = (n1 < N) ? mg_q4::dequant_pair_fast_bf162((pk1 >> (sh + 8)) & 0xFFu, sc1, off1) : 0u;
                const int k16 = s2 * 2 + k2;
                uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    mg_q4::load_a_m64_swz(s_x[stage], tm * 16, k16, lane, a0[tm], a1[tm], a2[tm], a3[tm]);
                }
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    if (n0 < N) mg_q4::mma_m16n8k16_bf16(d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3], a0[tm], a1[tm], a2[tm], a3[tm], b0_0, b0_1);
                    if (n1 < N) mg_q4::mma_m16n8k16_bf16(d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3], a0[tm], a1[tm], a2[tm], a3[tm], b1_0, b1_1);
                }
            }
        }
        w0_c = w0_n; w1_c = w1_n; so0_c = so0_n; so1_c = so1_n;
        if (ci + 1 < total_chunks) {
            tf_common::cp_wait<0>();
            __syncthreads();
        }
        stage ^= 1;
    }

    void* dst = (splits == 1)
                    ? out
                    : static_cast<void*>(static_cast<float*>(out) + static_cast<int64_t>(sp) * static_cast<int64_t>(M) * N);
    const int dst_f32 = (splits == 1) ? out_f32 : 1;
    if (n0 < N) {
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) mg_q4::store_mma_tile(dst, dst_f32, M, N, m_base + tm * 16, n0, g, t, d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3]);
    }
    if (n1 < N) {
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) mg_q4::store_mma_tile(dst, dst_f32, M, N, m_base + tm * 16, n1, g, t, d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3]);
    }
}

// 4-warp BM=64 x BN=32 fused gate+up+SwiGLU prefill kernel (16 KiB SMEM, 0-spill).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_q4_gate_up_swiglu_m64(const uint16_t* x,
                            const uint32_t* __restrict__ w_gate, const uint32_t* __restrict__ so_gate,
                            const uint32_t* __restrict__ w_up, const uint32_t* __restrict__ so_up,
                            uint16_t* __restrict__ out, int M, int N, int K) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    __shared__ uint16_t s_x[2][64][64];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_base = static_cast<int>(blockIdx.x) * 64;
    const int n_tile = static_cast<int>(blockIdx.y) * 4 + warp;
    const int n0 = n_tile * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;

    float dg[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                      {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float du[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                      {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const uint4* wg_v4 = reinterpret_cast<const uint4*>(w_gate);
    const uint4* wu_v4 = reinterpret_cast<const uint4*>(w_up);
    mg_q4::cp_x_m64_k64(s_x[0], x, m_base, M, K, 0);
    uint32_t sog_c = (n0 < N) ? __ldg(so_gate + n_tile * 8 + g) : 0u;
    uint32_t sou_c = (n0 < N) ? __ldg(so_up + n_tile * 8 + g) : 0u;
    uint4 wg_c = (n0 < N) ? tf_common::ld_nc_evict_first(wg_v4 + n_tile * 64 + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wu_c = (n0 < N) ? tf_common::ld_nc_evict_first(wu_v4 + n_tile * 64 + lane) : make_uint4(0u, 0u, 0u, 0u);
    tf_common::cp_wait<0>();
    __syncthreads();

    int stage = 0;
    const int total_chunks = n_groups * 4;
    for (int ci = 0; ci < total_chunks; ++ci) {
        if (ci + 1 < total_chunks) {
            mg_q4::cp_x_m64_k64(s_x[stage ^ 1], x, m_base, M, K, (ci + 1) * 64);
        }
        uint4 wg_n = wg_c, wu_n = wu_c;
        uint32_t sog_n = sog_c, sou_n = sou_c;
        if ((ci & 1) == 1 && ci + 1 < total_chunks) {
            const int ngrp = (ci + 1) >> 2;
            const int nhalf = ((ci + 1) >> 1) & 1;
            const int64_t idx = static_cast<int64_t>(ngrp) * n_tiles + n_tile;
            if (n0 < N) {
                wg_n = tf_common::ld_nc_evict_first(wg_v4 + idx * 64 + nhalf * 32 + lane);
                wu_n = tf_common::ld_nc_evict_first(wu_v4 + idx * 64 + nhalf * 32 + lane);
                if (nhalf == 0) {
                    sog_n = __ldg(so_gate + idx * 8 + g);
                    sou_n = __ldg(so_up + idx * 8 + g);
                }
            }
        }
        const float scg = __half2float(__ushort_as_half(static_cast<uint16_t>(sog_c & 0xFFFFu)));
        const float offg = __half2float(__ushort_as_half(static_cast<uint16_t>(sog_c >> 16)));
        const float scu = __half2float(__ushort_as_half(static_cast<uint16_t>(sou_c & 0xFFFFu)));
        const float offu = __half2float(__ushort_as_half(static_cast<uint16_t>(sou_c >> 16)));
        const int sub0 = (ci & 1) * 2;
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const uint32_t pkg = mg_q4::comp4(wg_c, sub0 + s2);
            const uint32_t pku = mg_q4::comp4(wu_c, sub0 + s2);
#pragma unroll
            for (int k2 = 0; k2 < 2; ++k2) {
                const int sh = k2 * 16;
                const uint32_t bg0 = (n0 < N) ? mg_q4::dequant_pair_fast_bf162((pkg >> sh) & 0xFFu, scg, offg) : 0u;
                const uint32_t bg1 = (n0 < N) ? mg_q4::dequant_pair_fast_bf162((pkg >> (sh + 8)) & 0xFFu, scg, offg) : 0u;
                const uint32_t bu0 = (n0 < N) ? mg_q4::dequant_pair_fast_bf162((pku >> sh) & 0xFFu, scu, offu) : 0u;
                const uint32_t bu1 = (n0 < N) ? mg_q4::dequant_pair_fast_bf162((pku >> (sh + 8)) & 0xFFu, scu, offu) : 0u;
                const int k16 = s2 * 2 + k2;
                uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    mg_q4::load_a_m64_swz(s_x[stage], tm * 16, k16, lane, a0[tm], a1[tm], a2[tm], a3[tm]);
                }
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    if (n0 < N) {
                        mg_q4::mma_m16n8k16_bf16(dg[tm][0], dg[tm][1], dg[tm][2], dg[tm][3], a0[tm], a1[tm], a2[tm], a3[tm], bg0, bg1);
                        mg_q4::mma_m16n8k16_bf16(du[tm][0], du[tm][1], du[tm][2], du[tm][3], a0[tm], a1[tm], a2[tm], a3[tm], bu0, bu1);
                    }
                }
            }
        }
        wg_c = wg_n; wu_c = wu_n; sog_c = sog_n; sou_c = sou_n;
        if (ci + 1 < total_chunks) {
            tf_common::cp_wait<0>();
            __syncthreads();
        }
        stage ^= 1;
    }

    if (n0 < N) {
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int rm0 = m_base + tm * 16 + g;
            const int rm1 = rm0 + 8;
            const int c0 = n0 + t * 2;
            if (rm0 < M && c0 < N) {
                out[static_cast<int64_t>(rm0) * N + c0] = mg_q4::store_bf16(__fmul_rn(mg_q4::tf_silu(mg_q4::rbf(dg[tm][0])), mg_q4::rbf(du[tm][0])));
                if (c0 + 1 < N) out[static_cast<int64_t>(rm0) * N + c0 + 1] = mg_q4::store_bf16(__fmul_rn(mg_q4::tf_silu(mg_q4::rbf(dg[tm][1])), mg_q4::rbf(du[tm][1])));
            }
            if (rm1 < M && c0 < N) {
                out[static_cast<int64_t>(rm1) * N + c0] = mg_q4::store_bf16(__fmul_rn(mg_q4::tf_silu(mg_q4::rbf(dg[tm][2])), mg_q4::rbf(du[tm][2])));
                if (c0 + 1 < N) out[static_cast<int64_t>(rm1) * N + c0 + 1] = mg_q4::store_bf16(__fmul_rn(mg_q4::tf_silu(mg_q4::rbf(dg[tm][3])), mg_q4::rbf(du[tm][3])));
            }
        }
    }
}

// 4-warp BM=64 x BN=64 fused Q+K+V+Gate prefill/split-K kernel (16 KiB SMEM, 0-spill, 0-ULP vs qkvg_mma).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_q4_qkvg_m64(const uint16_t* x,
                  const uint32_t* __restrict__ wq, const uint32_t* __restrict__ soq, uint16_t* __restrict__ oq, int Nq,
                  const uint32_t* __restrict__ wk, const uint32_t* __restrict__ sok, uint16_t* __restrict__ ok, int Nk,
                  const uint32_t* __restrict__ wv, const uint32_t* __restrict__ sov, uint16_t* __restrict__ ov, int Nv,
                  const uint32_t* __restrict__ wg, const uint32_t* __restrict__ sog, uint16_t* __restrict__ og, int Ng,
                  float* __restrict__ sk_buf, int M, int K, int splits) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    __shared__ uint16_t s_x[2][64][64];
    const int bq = (Nq + 63) >> 6;
    const int bk = (Nk + 63) >> 6;
    const int bv = (Nv + 63) >> 6;
    int by = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);
    const int n_tot = Nq + Nk + Nv + Ng;
    const uint32_t* w_mma = wq;
    const uint32_t* w_so = soq;
    uint16_t* out = oq;
    int N = Nq;
    int col_off = 0;
    if (by >= bq) {
        by -= bq;
        if (by < bk) {
            w_mma = wk; w_so = sok; out = ok; N = Nk; col_off = Nq;
        } else {
            by -= bk;
            if (by < bv) {
                w_mma = wv; w_so = sov; out = ov; N = Nv; col_off = Nq + Nk;
            } else {
                by -= bv;
                w_mma = wg; w_so = sog; out = og; N = Ng; col_off = Nq + Nk + Nv;
            }
        }
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_base = static_cast<int>(blockIdx.x) * 64;
    const int n_tile0 = by * 8 + warp * 2;
    const int n_tile1 = n_tile0 + 1;
    const int n0 = n_tile0 * 8;
    const int n1 = n_tile1 * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;
    const int grp0 = (sp * n_groups) / splits;
    const int grp1 = ((sp + 1) * n_groups) / splits;
    if (grp0 >= grp1) return;

    float d0[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                      {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d1[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                      {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_mma);
    const int64_t gbase0 = static_cast<int64_t>(grp0) * n_tiles;
    mg_q4::cp_x_m64_k64(s_x[0], x, m_base, M, K, grp0 << 8);
    uint32_t so0_c = (n0 < N) ? __ldg(w_so + (gbase0 + n_tile0) * 8 + g) : 0u;
    uint32_t so1_c = (n1 < N) ? __ldg(w_so + (gbase0 + n_tile1) * 8 + g) : 0u;
    uint4 w0_c = (n0 < N) ? tf_common::ld_nc_evict_first(w_v4 + (gbase0 + n_tile0) * 64 + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_c = (n1 < N) ? tf_common::ld_nc_evict_first(w_v4 + (gbase0 + n_tile1) * 64 + lane) : make_uint4(0u, 0u, 0u, 0u);
    tf_common::cp_wait<0>();
    __syncthreads();

    int stage = 0;
    const int total_chunks = (grp1 - grp0) * 4;
    for (int ci = 0; ci < total_chunks; ++ci) {
        if (ci + 1 < total_chunks) {
            mg_q4::cp_x_m64_k64(s_x[stage ^ 1], x, m_base, M, K, (grp0 << 8) + (ci + 1) * 64);
        }
        uint4 w0_n = w0_c, w1_n = w1_c;
        uint32_t so0_n = so0_c, so1_n = so1_c;
        if ((ci & 1) == 1 && ci + 1 < total_chunks) {
            const int ngrp = grp0 + ((ci + 1) >> 2);
            const int nhalf = ((ci + 1) >> 1) & 1;
            const int64_t ngb = static_cast<int64_t>(ngrp) * n_tiles;
            if (n0 < N) w0_n = tf_common::ld_nc_evict_first(w_v4 + (ngb + n_tile0) * 64 + nhalf * 32 + lane);
            if (n1 < N) w1_n = tf_common::ld_nc_evict_first(w_v4 + (ngb + n_tile1) * 64 + nhalf * 32 + lane);
            if (nhalf == 0) {
                if (n0 < N) so0_n = __ldg(w_so + (ngb + n_tile0) * 8 + g);
                if (n1 < N) so1_n = __ldg(w_so + (ngb + n_tile1) * 8 + g);
            }
        }
        const float sc0 = __half2float(__ushort_as_half(static_cast<uint16_t>(so0_c & 0xFFFFu)));
        const float off0 = __half2float(__ushort_as_half(static_cast<uint16_t>(so0_c >> 16)));
        const float sc1 = __half2float(__ushort_as_half(static_cast<uint16_t>(so1_c & 0xFFFFu)));
        const float off1 = __half2float(__ushort_as_half(static_cast<uint16_t>(so1_c >> 16)));
        const int sub0 = (ci & 1) * 2;
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const uint32_t pk0 = mg_q4::comp4(w0_c, sub0 + s2);
            const uint32_t pk1 = mg_q4::comp4(w1_c, sub0 + s2);
#pragma unroll
            for (int k2 = 0; k2 < 2; ++k2) {
                const int sh = k2 * 16;
                const uint32_t b0_0 = (n0 < N) ? mg_q4::dequant_pair_fast_bf162((pk0 >> sh) & 0xFFu, sc0, off0) : 0u;
                const uint32_t b0_1 = (n0 < N) ? mg_q4::dequant_pair_fast_bf162((pk0 >> (sh + 8)) & 0xFFu, sc0, off0) : 0u;
                const uint32_t b1_0 = (n1 < N) ? mg_q4::dequant_pair_fast_bf162((pk1 >> sh) & 0xFFu, sc1, off1) : 0u;
                const uint32_t b1_1 = (n1 < N) ? mg_q4::dequant_pair_fast_bf162((pk1 >> (sh + 8)) & 0xFFu, sc1, off1) : 0u;
                const int k16 = s2 * 2 + k2;
                uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    mg_q4::load_a_m64_swz(s_x[stage], tm * 16, k16, lane, a0[tm], a1[tm], a2[tm], a3[tm]);
                }
#pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    if (n0 < N) mg_q4::mma_m16n8k16_bf16(d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3], a0[tm], a1[tm], a2[tm], a3[tm], b0_0, b0_1);
                    if (n1 < N) mg_q4::mma_m16n8k16_bf16(d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3], a0[tm], a1[tm], a2[tm], a3[tm], b1_0, b1_1);
                }
            }
        }
        w0_c = w0_n; w1_c = w1_n; so0_c = so0_n; so1_c = so1_n;
        if (ci + 1 < total_chunks) {
            tf_common::cp_wait<0>();
            __syncthreads();
        }
        stage ^= 1;
    }

    void* dst = (splits == 1)
                    ? static_cast<void*>(out)
                    : static_cast<void*>(sk_buf + static_cast<int64_t>(sp) * static_cast<int64_t>(M) * n_tot);
    const int dst_f32 = (splits == 1) ? 0 : 1;
    const int dst_N = (splits == 1) ? N : n_tot;
    const int dst_col = (splits == 1) ? 0 : col_off;
    if (n0 < N) {
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) mg_q4::store_mma_tile(dst, dst_f32, M, dst_N, m_base + tm * 16, dst_col + n0, g, t, d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3]);
    }
    if (n1 < N) {
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) mg_q4::store_mma_tile(dst, dst_f32, M, dst_N, m_base + tm * 16, dst_col + n1, g, t, d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3]);
    }
}
