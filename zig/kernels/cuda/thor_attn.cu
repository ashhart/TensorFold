// Thor (sm_110) prompt attention rows in the Thor Python recipe's _row_attn order (thor_qsa.row_attention, THOR-K4-QSA):
// row r's attention for KV head hk over its whole key list (a sparse row's through IDS) in ONE online softmax of
// attention._tile over the list's 64-key tiles in order, then o / l rounded once to bf16. fn_attn_fused takes the same
// list in 512-key chunks of 32-key tiles and merges the chunks (fn_attn_merge's step), so the bits differ from it; only
// the row's own keys, in its own order, enter its sums, as in both. On real rows the output equals _row_attn's (s18-r1..r3).
//
// One CTA a (row, KV head), 4 warps, at _row_attn's resource shape: 3 CTAs a multiprocessor (<= 170 registers, 73,984
// dynamic + 512 static shared bytes). Warp w scores keys [16 w, 16 w + 16) of each tile against the row's 16 query-head
// slots (G <= 16 real, the rest zero) held in registers as mma A fragments, and accumulates output dims [64 w, 64 w + 64)
// over all 64 keys of the tile. The tile's maximum and sum go through shared memory (two CTA barriers a tile); the
// probabilities through a 16 x 64 bf16 tile. Each warp loads only what it reads, by cp.async into its own two slots: its
// key rows of tile t (16 x 512 bytes) and its value columns of tile t (64 x 128 bytes), so the keys of tile t + 1 load
// during tile t's softmax and P V and its values during tile t + 1's scores. Slot rows are padded by 16 bytes (528 and
// 144) instead of swizzled: every copy and ldmatrix address is a per-lane base plus an immediate. A sparse row's ids are
// read from global two tiles ahead (two a lane) into a 64-int buffer a warp.
// The sums: scores in fp32 in one mma chain a key tile in dim order (tl.dot's), scaled, masked; p = e^(s - m) as
// ex2.approx.ftz((s - m) log2 e) (Triton's lowering of tl.exp, subnormal p flushed to +0; ex2 of -inf is +0, so masked
// keys need no select); l = l * alpha + the tile's sum of p (fp32, warp order); o = o * alpha + P(bf16) V in fp32;
// o / l at the end. Bit-neutral skips (exact zeros): the loads and score MMAs of a warp whose keys are all past n, the
// P V steps of 16 keys all past n, the o rescale when every alpha of the warp is 1.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"

namespace thor_attn {

constexpr int HD = 256;       // head width
constexpr int QR = 16;        // query-head slots a tile (G <= 16, the rest zero)
constexpr int BT = 64;        // keys a softmax tile (_row_attn's ROW_TILE)
constexpr int PSTR = BT + 8;  // the probability tile's row stride (bf16): conflict-free ldmatrix rows
constexpr int W = 4;          // warps a CTA
constexpr int KR = BT / W;    // 16 keys a warp scores a tile
constexpr int DV = HD / W;    // 64 output dims a warp accumulates
constexpr int NJ = KR / 8;    // the warp's 8-key score tiles
constexpr int NQ = DV / 8;    // the warp's 8-dim output tiles
constexpr int KSTR = HD * 2 + 16;  // a key row in the slot (bytes): 8 rows' same chunk in 8 bank groups
constexpr int VSTR = DV * 2 + 16;  // a value row (the warp's 64 dims)
constexpr int KSLOT = KR * KSTR;   // 8,448: the warp's 16 key rows
constexpr int VSLOT = BT * VSTR;   // 9,216: the tile's 64 value rows
// Dynamic shared bytes: 4 warps' slots, the probability tile, 4 warps' 64 key ids (73,984).
__host__ __device__ constexpr int smem_bytes() { return W * (KSLOT + VSLOT) + QR * PSTR * 2 + W * BT * 4; }

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float texp(float x) { return ex2_approx(__fmul_rn(x, 1.4426950408889634f)); }

__device__ __forceinline__ void row_attn(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                          const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                          __nv_bfloat16* __restrict__ OUT, const int* __restrict__ IDS,
                                          const int* __restrict__ NKR, const int* __restrict__ SPR, int H, int HK, int G,
                                          float SCALE, int IDW, int QSA) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __shared__ float red_m[W][QR], red_l[W][QR];
    const int r = blockIdx.x, hk = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    unsigned char* const kslot = smem_raw + warp * (KSLOT + VSLOT);
    unsigned char* const vslot = kslot + KSLOT;
    __nv_bfloat16 (*ps)[PSTR] = reinterpret_cast<__nv_bfloat16 (*)[PSTR]>(smem_raw + W * (KSLOT + VSLOT));
    int* const idb = reinterpret_cast<int*>(smem_raw + W * (KSLOT + VSLOT) + QR * PSTR * 2) + warp * BT;
    int n = POS0[0] + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    const int tiles = (n + BT - 1) / BT;
    uint32_t qf[HD / 16][4];
    {
        const __nv_bfloat16* q0 = Q + (static_cast<long long>(r) * H + hk * G + g) * HD + 2 * t;
        const bool lo = g < G, hi = g + 8 < G;
#pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            qf[ks][0] = lo ? *reinterpret_cast<const uint32_t*>(q0 + 16 * ks) : 0u;
            qf[ks][1] = hi ? *reinterpret_cast<const uint32_t*>(q0 + 8 * HD + 16 * ks) : 0u;
            qf[ks][2] = lo ? *reinterpret_cast<const uint32_t*>(q0 + 16 * ks + 8) : 0u;
            qf[ks][3] = hi ? *reinterpret_cast<const uint32_t*>(q0 + 8 * HD + 16 * ks + 8) : 0u;
        }
    }
    const int kw = warp * KR;
    const int vr0 = (lane >> 3) * 16, vcol = lane & 7;  // value rows vr0 .. vr0 + 15, 16-byte chunk vcol of the warp's dims
    const uint32_t kstride = static_cast<uint32_t>(HK) * HD * 2;  // bytes a key
    const unsigned char* const kbase = reinterpret_cast<const unsigned char*>(KC + hk * HD + 8 * lane);
    const unsigned char* const vbase = reinterpret_cast<const unsigned char*>(VC + hk * HD + warp * DV + 8 * vcol);
    unsigned char* const kdst = kslot + 16 * lane;               // + i KSTR: key row i, this lane's chunk
    unsigned char* const vdst = vslot + vr0 * VSTR + 16 * vcol;  // + i VSTR: value row vr0 + i
    const unsigned char* const kread = kslot + (lane & 7) * KSTR + 16 * (lane >> 3);  // + 8 j KSTR + 64 kp
    const unsigned char* const vread = vslot + (lane & 15) * VSTR + 16 * (lane >> 4);  // + 16 kk VSTR + 16 q
    const int* const idr = IDS + static_cast<long long>(r) * IDW;
    // this lane's two ids of `tile` (keys 2 lane, 2 lane + 1); in bounds: an even key < n <= IDW (IDW % 4 == 0)
    auto ids_load = [&](int tile) -> int2 {
        const int k0 = tile * BT + 2 * lane;
        return (sparse && k0 < n) ? __ldg(reinterpret_cast<const int2*>(idr + k0)) : make_int2(0, 0);
    };
    auto issue_k = [&](int tile) {
        const int k0 = tile * BT + kw;
        if (tile < tiles && k0 < n) {
            int kid[KR];
            if (sparse) {
#pragma unroll
                for (int i = 0; i < KR / 4; ++i) {
                    const int4 v = reinterpret_cast<const int4*>(idb + kw)[i];
                    kid[4 * i] = v.x, kid[4 * i + 1] = v.y, kid[4 * i + 2] = v.z, kid[4 * i + 3] = v.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < KR; ++i) kid[i] = k0 + i;
            }
            if (k0 + KR <= n) {
#pragma unroll
                for (int i = 0; i < KR; ++i)
                    qmm_frag::cp16(kdst + i * KSTR, kbase + static_cast<unsigned long long>(static_cast<uint32_t>(kid[i])) * kstride);
            } else {
#pragma unroll
                for (int i = 0; i < KR; ++i) {
                    const bool ok = k0 + i < n;
                    qmm_frag::cp16z(kdst + i * KSTR, kbase + static_cast<unsigned long long>(static_cast<uint32_t>(ok ? kid[i] : 0)) * kstride, ok);
                }
            }
        }
        qmm_frag::commit();
    };
    auto issue_v = [&](int tile) {
        if (tile < tiles) {
            const int k0 = tile * BT + vr0;
            int vid[16];
            if (sparse) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int4 v = reinterpret_cast<const int4*>(idb + vr0)[i];
                    vid[4 * i] = v.x, vid[4 * i + 1] = v.y, vid[4 * i + 2] = v.z, vid[4 * i + 3] = v.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) vid[i] = k0 + i;
            }
            if ((tile + 1) * BT <= n) {
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    qmm_frag::cp16(vdst + i * VSTR, vbase + static_cast<unsigned long long>(static_cast<uint32_t>(vid[i])) * kstride);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const bool ok = k0 + i < n;
                    qmm_frag::cp16z(vdst + i * VSTR, vbase + static_cast<unsigned long long>(static_cast<uint32_t>(ok ? vid[i] : 0)) * kstride, ok);
                }
            }
        }
        qmm_frag::commit();
    };
    if (sparse) {
        reinterpret_cast<int2*>(idb)[lane] = ids_load(0);
        __syncwarp();
    }
    issue_k(0);
    issue_v(0);
    int2 ahead = ids_load(1);  // tile + 1's ids, loaded a tile before they are stored
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[NQ][4] = {};
    for (int tile = 0; tile < tiles; ++tile) {
        const int2 got = ids_load(tile + 2);
        const bool full = (tile + 1) * BT <= n;
        // ---- scores: this warp's KR keys of the tile ----
        qmm_frag::wait<1>();
        __syncwarp();
        float s[NJ][4] = {};
        if (tile * BT + kw < n) {
#pragma unroll
            for (int kp = 0; kp < HD / 32; ++kp)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {  // two k16 steps an ldmatrix: dims 32 kp .. 32 kp + 31
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, kread + 8 * j * KSTR + 64 * kp);
                    qmm_frag::mma(s[j], qf[2 * kp], b[0], b[1]);
                    qmm_frag::mma(s[j], qf[2 * kp + 1], b[2], b[3]);
                }
        }
        __syncwarp();
        if (sparse) {
            reinterpret_cast<int2*>(idb)[lane] = ahead;  // tile + 1's ids (tile's values were issued last tile)
            __syncwarp();
        }
        issue_k(tile + 1);
        float sv[NJ][4];
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) sv[j][e] = __fmul_rn(s[j][e], SCALE);
        if (!full) {
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    if (tile * BT + kw + 8 * j + 2 * t + (e & 1) >= n) sv[j][e] = -INFINITY;
        }
        float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) tile_m[e >> 1] = fmaxf(tile_m[e >> 1], sv[j][e]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
            tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
            if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
        }
        __syncthreads();
        // ---- _tile's step: the tile's max over the 4 warps, p, the tile's sum (every row has a key below n) ----
        float next_m[2], alpha[2], rows[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float tm = red_m[0][g + 8 * h];
#pragma unroll
            for (int w = 1; w < W; ++w) tm = fmaxf(tm, red_m[w][g + 8 * h]);
            next_m[h] = fmaxf(m[h], tm);
            alpha[h] = texp(__fsub_rn(m[h], next_m[h]));  // m = -inf on the first tile: +0
            rows[h] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float p0 = texp(__fsub_rn(sv[j][2 * h], next_m[h]));
                const float p1 = texp(__fsub_rn(sv[j][2 * h + 1], next_m[h]));
                rows[h] = __fadd_rn(__fadd_rn(rows[h], p0), p1);
                *reinterpret_cast<__nv_bfloat162*>(&ps[g + 8 * h][kw + 8 * j + 2 * t]) = __floats2bfloat162_rn(p0, p1);
            }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 1));
            rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 2));
            if (t == 0) red_l[warp][g + 8 * h] = rows[h];
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float sum = red_l[0][g + 8 * h];
#pragma unroll
            for (int w = 1; w < W; ++w) sum = __fadd_rn(sum, red_l[w][g + 8 * h]);
            l[h] = __fmaf_rn(l[h], alpha[h], sum);
            m[h] = next_m[h];
        }
        if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int q = 0; q < NQ; ++q)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[e >> 1]);
        }
        // ---- o += P V over the tile's keys below n (16 at a time), this warp's DV dims ----
        qmm_frag::wait<1>();
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < BT / 16; ++kk) {
            if (!full && tile * BT + 16 * kk >= n) break;
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &ps[lane & 15][16 * kk + (lane >> 4) * 8]);
#pragma unroll
            for (int q = 0; q < NQ; q += 2) {
                uint32_t b[4];  // two 8-dim tiles of the values, transposed into the B layout
                qmm_frag::ldmatrix4t(b, vread + 16 * kk * VSTR + 16 * q);
                qmm_frag::mma(o[q], a, b[0], b[1]);
                qmm_frag::mma(o[q + 1], a, b[2], b[3]);
            }
        }
        __syncwarp();
        issue_v(tile + 1);
        ahead = got;
    }
    qmm_frag::wait<0>();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = g + 8 * h;
        if (i >= G) continue;
        __nv_bfloat16* row = OUT + (static_cast<long long>(r) * H + hk * G + i) * HD + warp * DV + 2 * t;
#pragma unroll
        for (int q = 0; q < NQ; ++q)
            *reinterpret_cast<__nv_bfloat162*>(row + 8 * q) =
                __floats2bfloat162_rn(__fdiv_rn(o[q][2 * h], l[h]), __fdiv_rn(o[q][2 * h + 1], l[h]));
    }
}

}  // namespace thor_attn

// tf_thor_attn: grid (rows, KV heads), 128 threads, thor_attn::smem_bytes() dynamic shared bytes, three CTAs a
// multiprocessor. fn_attn_fused's arguments without CH (no chunks); OUT is bf16 [rows][H][256].
extern "C" __global__ void __launch_bounds__(128, 3)
    tf_thor_attn(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC, const __nv_bfloat16* __restrict__ VC,
                 const int* __restrict__ POS0, __nv_bfloat16* __restrict__ OUT, const int* __restrict__ IDS,
                 const int* __restrict__ NKR, const int* __restrict__ SPR, int H, int HK, int G, float SCALE, int IDW, int QSA) {
    thor_attn::row_attn(Q, KC, VC, POS0, OUT, IDS, NKR, SPR, H, HK, G, SCALE, IDW, QSA);
}

#include "thor_attn_tc_d8.cuh"
