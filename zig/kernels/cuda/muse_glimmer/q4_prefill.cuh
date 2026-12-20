// K-major 8-warp (2x4 warp grid) BM=64 prefill W4A16 MMA kernels (sm_80..sm_121, 0-spill, 0-ULP to decode).
#pragma once

#include "muse_glimmer/q4_common.cuh"

// K-major 8-warp BM=64 x BN=64 prefill GEMM (0-ULP identical to decode, splits==1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_gemm_mma_m64(const uint16_t* __restrict__ x, const uint32_t* __restrict__ w_mma,
                      const uint32_t* __restrict__ w_so, void* __restrict__ out,
                      int M, int N, int K, int out_f32, int splits) {
    __shared__ uint16_t s_x[64][72];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int m_base = static_cast<int>(blockIdx.y) * 64;
    const int sp = static_cast<int>(blockIdx.z);
    const int n_tile0 = static_cast<int>(blockIdx.x) * 8 + wn * 2;
    const int n_tile1 = n_tile0 + 1;
    const int n0 = n_tile0 * 8;
    const int n1 = n_tile1 * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;
    const int grp0 = (sp * n_groups) / splits;
    const int grp1 = ((sp + 1) * n_groups) / splits;
    if (grp0 >= grp1) return;

    float d0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const uint64_t pol = mg_q4::ld_nc_evict_pol();
    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_mma);
    const int tid = threadIdx.x;
    const int c_vec = tid & 7;
    const int r_step = tid >> 3;

    for (int grp = grp0; grp < grp1; ++grp) {
        const int64_t gbase = static_cast<int64_t>(grp) * n_tiles;
        uint4 w0_lo = make_uint4(0u, 0u, 0u, 0u), w0_hi = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_lo = make_uint4(0u, 0u, 0u, 0u), w1_hi = make_uint4(0u, 0u, 0u, 0u);
        float sc0 = 0.0f, off0 = 0.0f, sc1 = 0.0f, off1 = 0.0f;
        if (n0 < N) {
            const int64_t idx = gbase + n_tile0;
            w0_lo = mg_q4::ld_nc_evict(w_v4 + idx * 64 + lane, pol);
            w0_hi = mg_q4::ld_nc_evict(w_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t so = __ldg(w_so + idx * 8 + g);
            sc0 = __half2float(__ushort_as_half(static_cast<uint16_t>(so & 0xFFFFu)));
            off0 = __half2float(__ushort_as_half(static_cast<uint16_t>(so >> 16)));
        }
        if (n1 < N) {
            const int64_t idx = gbase + n_tile1;
            w1_lo = mg_q4::ld_nc_evict(w_v4 + idx * 64 + lane, pol);
            w1_hi = mg_q4::ld_nc_evict(w_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t so = __ldg(w_so + idx * 8 + g);
            sc1 = __half2float(__ushort_as_half(static_cast<uint16_t>(so & 0xFFFFu)));
            off1 = __half2float(__ushort_as_half(static_cast<uint16_t>(so >> 16)));
        }
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int k_off = (grp << 8) + chunk * 64;
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = ri * 32 + r_step;
                const int gr = m_base + r;
                uint4* dst = reinterpret_cast<uint4*>(&s_x[r][c_vec * 8]);
                if (gr < M) {
                    *dst = __ldg(reinterpret_cast<const uint4*>(
                        x + static_cast<int64_t>(gr) * static_cast<int64_t>(K) + k_off + c_vec * 8));
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                const int sub = chunk * 2 + s2;
                const uint32_t pk0 = (sub < 4) ? mg_q4::comp4(w0_lo, sub) : mg_q4::comp4(w0_hi, sub - 4);
                const uint32_t pk1 = (sub < 4) ? mg_q4::comp4(w1_lo, sub) : mg_q4::comp4(w1_hi, sub - 4);
                if (n0 < N) {
                    const uint32_t b0 = mg_q4::dequant_pair_bf162(pk0 & 0xFFu, sc0, off0);
                    const uint32_t b1 = mg_q4::dequant_pair_bf162((pk0 >> 8) & 0xFFu, sc0, off0);
                    const uint32_t b2 = mg_q4::dequant_pair_bf162((pk0 >> 16) & 0xFFu, sc0, off0);
                    const uint32_t b3 = mg_q4::dequant_pair_bf162((pk0 >> 24) & 0xFFu, sc0, off0);
#pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        const int rm = (wm * 2 + tm) * 16;
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_x[rm + g][s2 * 32]);
                        const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&s_x[rm + g + 8][s2 * 32]);
                        mg_q4::mma_m16n8k16_bf16(d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3], p0[t], p8[t], p0[t + 4], p8[t + 4], b0, b1);
                        mg_q4::mma_m16n8k16_bf16(d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3], p0[8 + t], p8[8 + t], p0[12 + t], p8[12 + t], b2, b3);
                    }
                }
                if (n1 < N) {
                    const uint32_t b0 = mg_q4::dequant_pair_bf162(pk1 & 0xFFu, sc1, off1);
                    const uint32_t b1 = mg_q4::dequant_pair_bf162((pk1 >> 8) & 0xFFu, sc1, off1);
                    const uint32_t b2 = mg_q4::dequant_pair_bf162((pk1 >> 16) & 0xFFu, sc1, off1);
                    const uint32_t b3 = mg_q4::dequant_pair_bf162((pk1 >> 24) & 0xFFu, sc1, off1);
#pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        const int rm = (wm * 2 + tm) * 16;
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_x[rm + g][s2 * 32]);
                        const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&s_x[rm + g + 8][s2 * 32]);
                        mg_q4::mma_m16n8k16_bf16(d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3], p0[t], p8[t], p0[t + 4], p8[t + 4], b0, b1);
                        mg_q4::mma_m16n8k16_bf16(d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3], p0[8 + t], p8[8 + t], p0[12 + t], p8[12 + t], b2, b3);
                    }
                }
            }
            __syncthreads();
        }
    }

    void* dst = (splits == 1)
                    ? out
                    : static_cast<void*>(static_cast<float*>(out) + static_cast<int64_t>(sp) * static_cast<int64_t>(M) * N);
    const int dst_f32 = (splits == 1) ? out_f32 : 1;
    if (n0 < N) {
#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            mg_q4::store_mma_tile(dst, dst_f32, M, N, m_base + (wm * 2 + tm) * 16, n0, g, t, d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3]);
        }
    }
    if (n1 < N) {
#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            mg_q4::store_mma_tile(dst, dst_f32, M, N, m_base + (wm * 2 + tm) * 16, n1, g, t, d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3]);
        }
    }
}

// K-major 8-warp BM=64 x BN=32 fused gate+up+SwiGLU prefill kernel (0-spill, halves x reads).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_gate_up_swiglu_m64(const uint16_t* __restrict__ x,
                            const uint32_t* __restrict__ w_gate, const uint32_t* __restrict__ so_gate,
                            const uint32_t* __restrict__ w_up, const uint32_t* __restrict__ so_up,
                            uint16_t* __restrict__ out, int M, int N, int K) {
    __shared__ uint16_t s_x[64][72];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int m_base = static_cast<int>(blockIdx.y) * 64;
    const int n_tile = static_cast<int>(blockIdx.x) * 4 + wn;
    const int n0 = n_tile * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;

    float dg[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float du[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const uint64_t pol = mg_q4::ld_nc_evict_pol();
    const uint4* wg_v4 = reinterpret_cast<const uint4*>(w_gate);
    const uint4* wu_v4 = reinterpret_cast<const uint4*>(w_up);
    const int tid = threadIdx.x;
    const int c_vec = tid & 7;
    const int r_step = tid >> 3;

    for (int grp = 0; grp < n_groups; ++grp) {
        const int64_t idx = static_cast<int64_t>(grp) * n_tiles + n_tile;
        uint4 wg_lo = make_uint4(0u, 0u, 0u, 0u), wg_hi = make_uint4(0u, 0u, 0u, 0u);
        uint4 wu_lo = make_uint4(0u, 0u, 0u, 0u), wu_hi = make_uint4(0u, 0u, 0u, 0u);
        float scg = 0.0f, offg = 0.0f, scu = 0.0f, offu = 0.0f;
        if (n0 < N) {
            wg_lo = mg_q4::ld_nc_evict(wg_v4 + idx * 64 + lane, pol);
            wg_hi = mg_q4::ld_nc_evict(wg_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t sog = __ldg(so_gate + idx * 8 + g);
            scg = __half2float(__ushort_as_half(static_cast<uint16_t>(sog & 0xFFFFu)));
            offg = __half2float(__ushort_as_half(static_cast<uint16_t>(sog >> 16)));
            wu_lo = mg_q4::ld_nc_evict(wu_v4 + idx * 64 + lane, pol);
            wu_hi = mg_q4::ld_nc_evict(wu_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t sou = __ldg(so_up + idx * 8 + g);
            scu = __half2float(__ushort_as_half(static_cast<uint16_t>(sou & 0xFFFFu)));
            offu = __half2float(__ushort_as_half(static_cast<uint16_t>(sou >> 16)));
        }
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int k_off = (grp << 8) + chunk * 64;
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = ri * 32 + r_step;
                const int gr = m_base + r;
                uint4* dst = reinterpret_cast<uint4*>(&s_x[r][c_vec * 8]);
                if (gr < M) {
                    *dst = __ldg(reinterpret_cast<const uint4*>(
                        x + static_cast<int64_t>(gr) * static_cast<int64_t>(K) + k_off + c_vec * 8));
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            if (n0 < N) {
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int sub = chunk * 2 + s2;
                    const uint32_t pkg = (sub < 4) ? mg_q4::comp4(wg_lo, sub) : mg_q4::comp4(wg_hi, sub - 4);
                    const uint32_t pku = (sub < 4) ? mg_q4::comp4(wu_lo, sub) : mg_q4::comp4(wu_hi, sub - 4);
                    {
                        const uint32_t b0 = mg_q4::dequant_pair_bf162(pkg & 0xFFu, scg, offg);
                        const uint32_t b1 = mg_q4::dequant_pair_bf162((pkg >> 8) & 0xFFu, scg, offg);
                        const uint32_t b2 = mg_q4::dequant_pair_bf162((pkg >> 16) & 0xFFu, scg, offg);
                        const uint32_t b3 = mg_q4::dequant_pair_bf162((pkg >> 24) & 0xFFu, scg, offg);
#pragma unroll
                        for (int tm = 0; tm < 2; ++tm) {
                            const int rm = (wm * 2 + tm) * 16;
                            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_x[rm + g][s2 * 32]);
                            const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&s_x[rm + g + 8][s2 * 32]);
                            mg_q4::mma_m16n8k16_bf16(dg[tm][0], dg[tm][1], dg[tm][2], dg[tm][3], p0[t], p8[t], p0[t + 4], p8[t + 4], b0, b1);
                            mg_q4::mma_m16n8k16_bf16(dg[tm][0], dg[tm][1], dg[tm][2], dg[tm][3], p0[8 + t], p8[8 + t], p0[12 + t], p8[12 + t], b2, b3);
                        }
                    }
                    {
                        const uint32_t b0 = mg_q4::dequant_pair_bf162(pku & 0xFFu, scu, offu);
                        const uint32_t b1 = mg_q4::dequant_pair_bf162((pku >> 8) & 0xFFu, scu, offu);
                        const uint32_t b2 = mg_q4::dequant_pair_bf162((pku >> 16) & 0xFFu, scu, offu);
                        const uint32_t b3 = mg_q4::dequant_pair_bf162((pku >> 24) & 0xFFu, scu, offu);
#pragma unroll
                        for (int tm = 0; tm < 2; ++tm) {
                            const int rm = (wm * 2 + tm) * 16;
                            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_x[rm + g][s2 * 32]);
                            const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&s_x[rm + g + 8][s2 * 32]);
                            mg_q4::mma_m16n8k16_bf16(du[tm][0], du[tm][1], du[tm][2], du[tm][3], p0[t], p8[t], p0[t + 4], p8[t + 4], b0, b1);
                            mg_q4::mma_m16n8k16_bf16(du[tm][0], du[tm][1], du[tm][2], du[tm][3], p0[8 + t], p8[8 + t], p0[12 + t], p8[12 + t], b2, b3);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (n0 < N) {
#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const float y0 = __fmul_rn(mg_q4::tf_silu(mg_q4::rbf(dg[tm][0])), mg_q4::rbf(du[tm][0]));
            const float y1 = __fmul_rn(mg_q4::tf_silu(mg_q4::rbf(dg[tm][1])), mg_q4::rbf(du[tm][1]));
            const float y2 = __fmul_rn(mg_q4::tf_silu(mg_q4::rbf(dg[tm][2])), mg_q4::rbf(du[tm][2]));
            const float y3 = __fmul_rn(mg_q4::tf_silu(mg_q4::rbf(dg[tm][3])), mg_q4::rbf(du[tm][3]));
            mg_q4::store_mma_tile(out, 0, M, N, m_base + (wm * 2 + tm) * 16, n0, g, t, y0, y1, y2, y3);
        }
    }
}

// K-major 8-warp BM=64 x BN=64 fused Q+K+V+Gate prefill GEMM (1 launch instead of 4, 0-spill, 0-ULP exact).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_qkvg_m64(const uint16_t* __restrict__ x,
                  const uint32_t* __restrict__ wq, const uint32_t* __restrict__ soq, uint16_t* __restrict__ oq, int nq,
                  const uint32_t* __restrict__ wk, const uint32_t* __restrict__ sok, uint16_t* __restrict__ ok, int nk,
                  const uint32_t* __restrict__ wv, const uint32_t* __restrict__ sov, uint16_t* __restrict__ ov, int nv,
                  const uint32_t* __restrict__ wg, const uint32_t* __restrict__ sog, uint16_t* __restrict__ og, int ng,
                  int M, int K) {
    __shared__ uint16_t s_x[64][72];
    const int bq = (nq + 63) >> 6;
    const int bk = (nk + 63) >> 6;
    const int bv = (nv + 63) >> 6;
    const int bx = static_cast<int>(blockIdx.x);
    const uint32_t* w_mma;
    const uint32_t* w_so;
    uint16_t* out;
    int N, lbx;
    if (bx < bq) {
        w_mma = wq; w_so = soq; out = oq; N = nq; lbx = bx;
    } else if (bx < bq + bk) {
        w_mma = wk; w_so = sok; out = ok; N = nk; lbx = bx - bq;
    } else if (bx < bq + bk + bv) {
        w_mma = wv; w_so = sov; out = ov; N = nv; lbx = bx - bq - bk;
    } else {
        w_mma = wg; w_so = sog; out = og; N = ng; lbx = bx - bq - bk - bv;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int m_base = static_cast<int>(blockIdx.y) * 64;
    const int n_tile0 = lbx * 8 + wn * 2;
    const int n_tile1 = n_tile0 + 1;
    const int n0 = n_tile0 * 8;
    const int n1 = n_tile1 * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;

    float d0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint64_t pol = mg_q4::ld_nc_evict_pol();
    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_mma);
    const int tid = threadIdx.x;
    const int c_vec = tid & 7;
    const int r_step = tid >> 3;

    for (int grp = 0; grp < n_groups; ++grp) {
        const int64_t gbase = static_cast<int64_t>(grp) * n_tiles;
        const uint32_t so0 = (n0 < N) ? __ldg(w_so + (gbase + n_tile0) * 8 + g) : 0u;
        const uint32_t so1 = (n1 < N) ? __ldg(w_so + (gbase + n_tile1) * 8 + g) : 0u;
        const float sc0 = __half2float(__ushort_as_half(static_cast<uint16_t>(so0 & 0xFFFFu)));
        const float off0 = __half2float(__ushort_as_half(static_cast<uint16_t>(so0 >> 16)));
        const float sc1 = __half2float(__ushort_as_half(static_cast<uint16_t>(so1 & 0xFFFFu)));
        const float off1 = __half2float(__ushort_as_half(static_cast<uint16_t>(so1 >> 16)));
        for (int half = 0; half < 2; ++half) {
            const uint4 w0_h = (n0 < N) ? mg_q4::ld_nc_evict(w_v4 + (gbase + n_tile0) * 64 + half * 32 + lane, pol) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1_h = (n1 < N) ? mg_q4::ld_nc_evict(w_v4 + (gbase + n_tile1) * 64 + half * 32 + lane, pol) : make_uint4(0u, 0u, 0u, 0u);
            for (int c2 = 0; c2 < 2; ++c2) {
                const int k_off = (grp << 8) + (half * 2 + c2) * 64;
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const int r = ri * 32 + r_step;
                    const int gr = m_base + r;
                    uint4* dst = reinterpret_cast<uint4*>(&s_x[r][c_vec * 8]);
                    if (gr < M) {
                        *dst = __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<int64_t>(gr) * static_cast<int64_t>(K) + k_off + c_vec * 8));
                    } else {
                        *dst = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int sub = c2 * 2 + s2;
                    if (n0 < N) {
                        const uint32_t pk0 = mg_q4::comp4(w0_h, sub);
                        const uint32_t b0 = mg_q4::dequant_pair_bf162(pk0 & 0xFFu, sc0, off0);
                        const uint32_t b1 = mg_q4::dequant_pair_bf162((pk0 >> 8) & 0xFFu, sc0, off0);
                        const uint32_t b2 = mg_q4::dequant_pair_bf162((pk0 >> 16) & 0xFFu, sc0, off0);
                        const uint32_t b3 = mg_q4::dequant_pair_bf162((pk0 >> 24) & 0xFFu, sc0, off0);
#pragma unroll
                        for (int tm = 0; tm < 2; ++tm) {
                            const int rm = (wm * 2 + tm) * 16;
                            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_x[rm + g][s2 * 32]);
                            const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&s_x[rm + g + 8][s2 * 32]);
                            mg_q4::mma_m16n8k16_bf16(d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3], p0[t], p8[t], p0[t + 4], p8[t + 4], b0, b1);
                            mg_q4::mma_m16n8k16_bf16(d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3], p0[8 + t], p8[8 + t], p0[12 + t], p8[12 + t], b2, b3);
                        }
                    }
                    if (n1 < N) {
                        const uint32_t pk1 = mg_q4::comp4(w1_h, sub);
                        const uint32_t b0 = mg_q4::dequant_pair_bf162(pk1 & 0xFFu, sc1, off1);
                        const uint32_t b1 = mg_q4::dequant_pair_bf162((pk1 >> 8) & 0xFFu, sc1, off1);
                        const uint32_t b2 = mg_q4::dequant_pair_bf162((pk1 >> 16) & 0xFFu, sc1, off1);
                        const uint32_t b3 = mg_q4::dequant_pair_bf162((pk1 >> 24) & 0xFFu, sc1, off1);
#pragma unroll
                        for (int tm = 0; tm < 2; ++tm) {
                            const int rm = (wm * 2 + tm) * 16;
                            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_x[rm + g][s2 * 32]);
                            const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&s_x[rm + g + 8][s2 * 32]);
                            mg_q4::mma_m16n8k16_bf16(d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3], p0[t], p8[t], p0[t + 4], p8[t + 4], b0, b1);
                            mg_q4::mma_m16n8k16_bf16(d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3], p0[8 + t], p8[8 + t], p0[12 + t], p8[12 + t], b2, b3);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    if (n0 < N) {
#pragma unroll
        for (int tm = 0; tm < 2; ++tm) mg_q4::store_mma_tile(out, 0, M, N, m_base + (wm * 2 + tm) * 16, n0, g, t, d0[tm][0], d0[tm][1], d0[tm][2], d0[tm][3]);
    }
    if (n1 < N) {
#pragma unroll
        for (int tm = 0; tm < 2; ++tm) mg_q4::store_mma_tile(out, 0, M, N, m_base + (wm * 2 + tm) * 16, n1, g, t, d1[tm][0], d1[tm][1], d1[tm][2], d1[tm][3]);
    }
}
