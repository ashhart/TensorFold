// Bit-exact SM121a MoE router logits, fused top-k plan and BM=128 prompt fused logits+top-k kernels.
#pragma once

namespace tf_route {

// Bit-exact SK=1 router with EB_OUT (2 or 4) experts/CTA, 0 extra W DRAM reads and weight-first PDL.
template <int EB_OUT, int STAGES, int KC>
__device__ __forceinline__ void logits_exact_eb(const __nv_bfloat16* X, int x_ld, const __nv_bfloat16* W,
                                                float* OUT, int M, int D, int E) {
    constexpr int LD = KC + 8, XR = 16, ROWS = XR + 8;
    qmm_frag::grid_launch();
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto tile = reinterpret_cast<__nv_bfloat16 (*)[ROWS][LD]>(smem_raw);
    const int m0 = blockIdx.x * XR, e0 = blockIdx.y * EB_OUT;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int stages = (D + KC - 1) / KC;
    const int xr = min(XR, M - m0);
    for (int v = threadIdx.x; v < STAGES * (XR - xr) * (KC / 8); v += 32) {
        const int per = (XR - xr) * (KC / 8);
        *reinterpret_cast<uint4*>(&tile[v / per][xr + (v % per) / (KC / 8)][8 * (v % (KC / 8))]) = make_uint4(0, 0, 0, 0);
    }
    for (int v = threadIdx.x; v < STAGES * (8 - EB_OUT) * (KC / 8); v += 32) {
        const int per = (8 - EB_OUT) * (KC / 8);
        *reinterpret_cast<uint4*>(&tile[v / per][XR + EB_OUT + (v % per) / (KC / 8)][8 * (v % (KC / 8))]) = make_uint4(0, 0, 0, 0);
    }
    auto stage_w = [&](int st) {
        const int k0 = st * KC, buf = st % STAGES;
        for (int v = threadIdx.x; v < EB_OUT * (KC / 8); v += 32) {
            const int i = v / (KC / 8), k = k0 + 8 * (v % (KC / 8));
            const int r = e0 + i;
            const bool read = k < D && r < E;
            const __nv_bfloat16* src = W + static_cast<long long>(read ? r : 0) * D + (read ? k : 0);
            qmm_frag::cp16z(&tile[buf][XR + i][8 * (v % (KC / 8))], src, read);
        }
    };
    auto stage_x = [&](int st) {
        const int k0 = st * KC, buf = st % STAGES;
        for (int v = threadIdx.x; v < xr * (KC / 8); v += 32) {
            const int i = v / (KC / 8), k = k0 + 8 * (v % (KC / 8));
            const int r = m0 + i;
            const bool read = k < D;
            const __nv_bfloat16* src = X + static_cast<long long>(r) * x_ld + (read ? k : 0);
            qmm_frag::cp16z(&tile[buf][i][8 * (v % (KC / 8))], src, read);
        }
    };
    float acc[4] = {};
    for (int st = 0; st < STAGES - 1; ++st)
        if (st < stages) stage_w(st);
    qmm_frag::grid_wait();
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < stages) stage_x(st);
        qmm_frag::commit();
    }
    for (int st = 0; st < stages; ++st) {
        if (st + STAGES - 1 < stages) {
            stage_w(st + STAGES - 1);
            stage_x(st + STAGES - 1);
        }
        qmm_frag::commit();
        qmm_frag::wait<STAGES - 1>();
        __syncwarp();
        const int buf = st % STAGES;
        const int steps = min(KC, D - st * KC) / 16;
        for (int kk = 0; kk < steps; ++kk) {
            uint32_t b[2], a[4];
            qmm_frag::ldmatrix2(b, &tile[buf][XR + (lane & 7)][kk * 16 + ((lane >> 3) & 1) * 8]);
            qmm_frag::ldmatrix4(a, &tile[buf][lane & 15][kk * 16 + (lane >> 4) * 8]);
            qmm_frag::mma(acc, a, b[0], b[1]);
        }
        __syncwarp();
    }
    const int e = e0 + 2 * t;
    if (2 * t < EB_OUT) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + g + 8 * h;
            if (r >= M) continue;
            if (e < E) OUT[static_cast<long long>(r) * E + e] = acc[2 * h];
            if (e + 1 < E) OUT[static_cast<long long>(r) * E + e + 1] = acc[2 * h + 1];
        }
    }
}

// Warp-level top-k over NE <= 256 logits (TOPK <= 8), matching tf_route_topk on finite and exceptional rows.
__device__ __forceinline__ void topk_warp_256(const float* row, int NE, int TOPK, int lane,
                                              float& top, float& mv, int& pick) {
    bool exceptional = false;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = lane + j * 32;
        const float val = i < NE ? row[i] : -INFINITY;
        exceptional |= i < NE && topk_nonfinite(val);
        v[j] = val;
    }
    if (__any_sync(0xffffffffu, exceptional)) {
        topk_exceptional(row, NE, TOPK, lane, top, mv, pick);
        return;
    }
    top = 0.0f;
    mv = 0.0f;
    pick = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane + j * 32;
            if (v[j] > bv || (v[j] == bv && i < bi)) {
                bv = v[j];
                bi = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (k == 0) top = bv;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (lane + j * 32 == bi) v[j] = -INFINITY;
        if (lane == k) {
            mv = bv;
            pick = bi;
        }
    }
}

}  // namespace tf_route

// route_logits over 8 experts a CTA (1 warp, 3 stages of 256, weight-first PDL): 4x more CTAs on small M, bit-exact.
extern "C" __global__ void __launch_bounds__(32) tf_route_logits_w1(const __nv_bfloat16* X, int x_ld,
                                                                    const __nv_bfloat16* W, float* OUT,
                                                                    int M, int D, int E) {
    tf_router_mma::logits<1, 3, 256, 1, false, false, true>(X, x_ld, W, OUT, M, D, E);
}

// route_logits over 2 experts a CTA (2 stages of 256, weight-first PDL, bit-exact SK=1).
extern "C" __global__ void __launch_bounds__(32) tf_route_logits_eb2_k256(const __nv_bfloat16* X, int x_ld,
                                                                          const __nv_bfloat16* W, float* OUT,
                                                                          int M, int D, int E) {
    tf_route::logits_exact_eb<2, 2, 256>(X, x_ld, W, OUT, M, D, E);
}

// route_logits over 4 experts a CTA (3 stages of 128, weight-first PDL, bit-exact SK=1).
extern "C" __global__ void __launch_bounds__(32) tf_route_logits_eb4_k128(const __nv_bfloat16* X, int x_ld,
                                                                          const __nv_bfloat16* W, float* OUT,
                                                                          int M, int D, int E) {
    tf_route::logits_exact_eb<4, 3, 128>(X, x_ld, W, OUT, M, D, E);
}

// Fused top-k + grouped MoE plan for <=8 rows, <=256 experts, <=8 topk (shared slot omitted from plan, exact bits).
extern "C" __global__ void __launch_bounds__(256) tf_route_topk_plan_r8(
    const float* L, int NL, int NE, int TOPK, int ROWS, int SLOTS, int* PICK,
    float* WTS, int* members, int* items, int* counts) {
    qmm_frag::grid_wait();
    __shared__ int pk[64];
    __shared__ int ws_c[8], ws_i[8], off_s[256];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (warp < ROWS) {
        const float* row = L + static_cast<long long>(warp) * NL;
        float top = 0.0f, mv = 0.0f;
        int pick = 0;
        tf_route::topk_warp_256(row, NE, TOPK, lane, top, mv, pick);
        const float mine = tf_exp(__fsub_rn(mv, top));
        float total = 0.0f;
        for (int k = 0; k < TOPK; ++k) total = __fadd_rn(total, __shfl_sync(0xffffffffu, mine, k));
        if (lane < TOPK) {
            PICK[static_cast<long long>(warp) * SLOTS + lane] = pick;
            WTS[static_cast<long long>(warp) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
            pk[warp * TOPK + lane] = pick;
        }
        if (lane == 0) {
            PICK[static_cast<long long>(warp) * SLOTS + TOPK] = NE;
            WTS[static_cast<long long>(warp) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
        }
    }
    __syncthreads();

    const int np = ROWS * TOPK;
    int c = 0;
    if (tid < NE) {
        for (int q = 0; q < np; ++q) c += pk[q] == tid;
    }
    int has = c > 0 ? 1 : 0;
    int sc = c, si = has;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, sc, o);
        const int ni = __shfl_up_sync(0xffffffffu, si, o);
        if (lane >= o) {
            sc += nc;
            si += ni;
        }
    }
    if (lane == 31) {
        ws_c[warp] = sc;
        ws_i[warp] = si;
    }
    __syncthreads();
    int base_c = 0, base_i = 0;
    for (int w = 0; w < warp; ++w) {
        base_c += ws_c[w];
        base_i += ws_i[w];
    }
    const int off = base_c + sc - c;
    const int ioff = base_i + si - has;
    off_s[tid] = off;
    if (tid == 255) counts[0] = ioff + has;
    if (has) {
        items[3 * ioff + 0] = tid;
        items[3 * ioff + 1] = off;
        items[3 * ioff + 2] = c;
    }
    __syncthreads();
    if (tid < np) {
        const int e = pk[tid];
        if (e >= 0 && e < NE) {
            int rank = 0;
            for (int q = 0; q < tid; ++q) rank += pk[q] == e;
            const int r = tid / TOPK, k = tid - r * TOPK;
            members[off_s[e] + rank] = r * SLOTS + k;
        }
    }
    __syncthreads();
    qmm_frag::grid_launch();
}

// Fused single-read X + all-(NE+shared) MMA + warp top-k for prompt passes (BM=128, 512t, NE<=256, TOPK<=8).
extern "C" __global__ void __launch_bounds__(512, 1) tf_route_logits_topk_bm128(
    const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W, int* __restrict__ PICK,
    float* __restrict__ WTS, int M, int D, int NE, int TOPK, int SLOTS, int shared) {
    constexpr int BM = 128, RT = 4, KC = 32, LD = KC + 8, WB = 264, ROWS = BM + WB;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto tile = reinterpret_cast<__nv_bfloat16 (*)[ROWS][LD]>(smem_raw);
    const int m0 = blockIdx.x * BM;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 3, wn = warp & 7;  // 2 M-warps (64 rows each) x 8 N-warps (32 experts each)
    const int stages = D / KC;
    const int E = NE + (shared ? 1 : 0);
    const int xr = min(BM, M - m0);
    for (int v = tid; v < 2 * (BM - xr) * (KC / 8); v += 512) {
        const int per = (BM - xr) * (KC / 8);
        *reinterpret_cast<uint4*>(&tile[v / per][xr + (v % per) / (KC / 8)][8 * (v % (KC / 8))]) =
            make_uint4(0, 0, 0, 0);
    }
    for (int v = tid; v < 2 * (WB - E) * (KC / 8); v += 512) {
        const int per = (WB - E) * (KC / 8);
        *reinterpret_cast<uint4*>(&tile[v / per][BM + E + (v % per) / (KC / 8)][8 * (v % (KC / 8))]) =
            make_uint4(0, 0, 0, 0);
    }
    auto stage = [&](int st) {
        const int k0 = st * KC, buf = st & 1;
        for (int v = tid; v < (xr + E) * (KC / 8); v += 512) {
            const int i = v / (KC / 8), kc8 = v % (KC / 8), k = k0 + 8 * kc8;
            const bool is_x = i < xr;
            const int srow = is_x ? i : (BM + i - xr);
            const int grow = is_x ? (m0 + i) : (i - xr);
            const __nv_bfloat16* src =
                is_x ? (X + static_cast<long long>(grow) * x_ld + k) : (W + static_cast<long long>(grow) * D + k);
            qmm_frag::cp16z(&tile[buf][srow][8 * kc8], src, true);
        }
    };
    float acc[4][RT][4] = {};
    float acc_sh[RT][4] = {};
    stage(0);
    qmm_frag::commit();
    for (int st = 0; st < stages; ++st) {
        if (st + 1 < stages) stage(st + 1);
        qmm_frag::commit();
        qmm_frag::wait<1>();
        __syncthreads();
        const int buf = st & 1;
#pragma unroll
        for (int kk = 0; kk < KC / 16; ++kk) {
            uint32_t a[RT][4];
#pragma unroll
            for (int i = 0; i < RT; ++i)
                qmm_frag::ldmatrix4(a[i], &tile[buf][(wm * 64 + i * 16) + (lane & 15)][kk * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t b[2];
                qmm_frag::ldmatrix2(b, &tile[buf][BM + (wn * 4 + q) * 8 + (lane & 7)][kk * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int i = 0; i < RT; ++i) qmm_frag::mma(acc[q][i], a[i], b[0], b[1]);
            }
            if (shared && wn == 0) {
                uint32_t b[2];
                qmm_frag::ldmatrix2(b, &tile[buf][BM + NE + (lane & 7)][kk * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int i = 0; i < RT; ++i) qmm_frag::mma(acc_sh[i], a[i], b[0], b[1]);
            }
        }
        __syncthreads();
    }
    float (*L_s)[260] = reinterpret_cast<float (*)[260]>(smem_raw);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half) __syncthreads();
        if (wm == half) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int e = (wn * 4 + q) * 8 + 2 * t;
#pragma unroll
                for (int i = 0; i < RT; ++i) {
                    const int r0 = i * 16 + g;
                    if (e < NE) {
                        L_s[r0][e] = acc[q][i][0];
                        L_s[r0 + 8][e] = acc[q][i][2];
                    }
                    if (e + 1 < NE) {
                        L_s[r0][e + 1] = acc[q][i][1];
                        L_s[r0 + 8][e + 1] = acc[q][i][3];
                    }
                }
            }
            if (shared && wn == 0 && t == 0) {
#pragma unroll
                for (int i = 0; i < RT; ++i) {
                    const int r0 = i * 16 + g;
                    L_s[r0][NE] = acc_sh[i][0];
                    L_s[r0 + 8][NE] = acc_sh[i][2];
                }
            }
        }
        __syncthreads();
        const int hrows = max(0, min(64, xr - half * 64));
        for (int rloc = warp; rloc < hrows; rloc += 16) {
            const int r = m0 + half * 64 + rloc;
            float top = 0.0f, mv = 0.0f;
            int pick = 0;
            tf_route::topk_warp_256(L_s[rloc], NE, TOPK, lane, top, mv, pick);
            const float mine = tf_exp(__fsub_rn(mv, top));
            float total = 0.0f;
            for (int k = 0; k < TOPK; ++k) total = __fadd_rn(total, __shfl_sync(0xffffffffu, mine, k));
            if (lane < TOPK) {
                PICK[static_cast<long long>(r) * SLOTS + lane] = pick;
                WTS[static_cast<long long>(r) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
            }
            if (shared && lane == 0) {
                PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
                WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(L_s[rloc][NE])));
            }
        }
    }
}
