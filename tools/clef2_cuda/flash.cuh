#pragma once
#include "common.cuh"

// Fast-tier flash prefill: a block is a tile of P positions x 8 heads of one KV group (BM = 8 * P rows, one K/V).
namespace clef {
namespace full_attn {
namespace flash_impl {

constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;  // online exp2 softmax: scale * log2e folded
constexpr int kMaxGroupWords = 64;  // 8192 keys / 4 per group / 32 bits

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__device__ __forceinline__ void ldsm_x4(unsigned addr, unsigned (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned addr, unsigned (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&v);
}
// A 512-byte row (256 BF16) is 32 16-byte chunks, XOR-swizzled by row % 8 so ldmatrix's 8 rows hit 8 bank groups.
__device__ __forceinline__ unsigned swz(int row, int chunk) {
    return row * 512 + ((chunk ^ (row & 7)) << 4);
}

// NW warps of 16 query rows (2 * NW positions), BN keys a step; BF16 P.V, FP32 denominator (RD: of the BF16 P), gate.
template<int NW, int BN, bool RD>
static __global__ void __launch_bounds__(NW * 32, 1)
flash_kernel(const B* __restrict__ q, const B* __restrict__ k, const B* __restrict__ v,
             const B* __restrict__ qg, const uint8_t* __restrict__ mask, B* __restrict__ y,
             int n, int tile_end, int g0, int gn) {
    constexpr int T = NW * 32, BM = NW * 16, P = BM / 8, NT = BN / 8, G = BN / 4;
    static_assert((BN == 16 || BN == 32 || BN == 64) && P * G % 32 == 0, "BN must be 16, 32 or 64");
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned* bits = reinterpret_cast<unsigned*>(smem + (BM + 2 * BN) * 512);  // kMaxGroupWords words
    const unsigned sQ = smem_addr(smem), sK = sQ + BM * 512, sV = sK + BN * 512;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Query tiles below tile_end (as many as the grid covers) of KV groups g0 .. g0 + gn - 1, longest tiles first.
    const int tile = tile_end - 1 - int(blockIdx.x) / gn, g = g0 + int(blockIdx.x) % gn;
    const int pos0 = tile * P;
    const int kmax = min(pos0 + P, n);              // keys 0..kmax-1 can be visible
    const int ntk = (kmax + BN - 1) / BN;
    const int groups = (n + 3) / 4;
    const bool qsa = mask != nullptr && kmax / 4 > 512;  // complete of the last position > 512

    {   // Q tile: rows (g*n + pos0)*8 .. +BM, contiguous; rows past n are zero-filled.
        const B* qb = q + size_t(g * n + pos0) * 8 * 256;
        const int vrows = (kmax - pos0) * 8;
        for (int i = tid; i < BM * 32; i += T) {
            const int r = i >> 5, c = i & 31;
            const bool ok = r < vrows;
            cp_async16(sQ + swz(r, c), ok ? qb + r * 256 + c * 8 : q, ok ? 16 : 0);
        }
    }
    if (qsa) {
        // A bit per 4-key group some tile position sees; warps ballot (position, 32-group word) items, OR-ed in smem.
        const int ngw = ((kmax + 3) / 4 + 31) / 32;
        for (int i = tid; i < ngw; i += T) bits[i] = 0;
        __syncthreads();
        for (int item = warp; item < P * ngw; item += NW) {
            const int pp = item / ngw, wi = item - pp * ngw;
            const int pos = min(pos0 + pp, n - 1), c = (pos + 1) / 4, grp = wi * 32 + lane;
            const bool vis = grp * 4 <= pos && (c <= 512 || grp >= c || mask[size_t(pos) * groups + grp] != 0);
            const unsigned word = __ballot_sync(0xffffffffu, vis);
            if (!lane && word) atomicOr(&bits[wi], word);
        }
        __syncthreads();
    }
    auto visible = [&](int t) -> bool {
        if (!qsa) return true;
        const int gb = t * G;
        const unsigned m = (G == 32 ? 0xffffffffu : ((1u << G) - 1u)) << (gb & 31);
        return (bits[gb >> 5] & m) != 0;
    };
    auto load_rows = [&](unsigned dst, const B* src, int t) {
        const int j0 = t * BN;
        const B* base = src + size_t(g * n + j0) * 256;
        for (int i = tid; i < BN * 32; i += T) {
            const int r = i >> 5, c = i & 31;
            const bool ok = j0 + r < n;
            cp_async16(dst + swz(r, c), ok ? base + r * 256 + c * 8 : src, ok ? 16 : 0);
        }
    };

    int t = 0;
    while (t < ntk && !visible(t)) ++t;
    if (t < ntk) load_rows(sK, k, t);
    cp_commit();

    float o[32][4];
    #pragma unroll
    for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const int pp0 = 2 * warp, pp1 = 2 * warp + 1;
    const int pe0 = min(pos0 + pp0, n - 1), pe1 = min(pos0 + pp1, n - 1);
    // Per-lane ldmatrix row/chunk offsets: Q (A operand), K (B, non-transposed), V (B, transposed).
    const int qr = warp * 16 + (lane & 15), qc = lane >> 4;
    const int kr = ((lane >> 4) << 3) + (lane & 7), kc = (lane >> 3) & 1;
    const int vr = (((lane >> 3) & 1) << 3) + (lane & 7), vc = lane >> 4;

    // sel bit pp*G+gg: pos0+pp sees group tt*G+gg by QSA (causality per key); set past a step's 2nd barrier, read next.
    unsigned* sel = bits + kMaxGroupWords;
    static_assert(P * G / 32 <= NW, "one selection word per warp");
    // Split in two so the global byte load overlaps the P.V product: sel_load before, sel_store after.
    auto sel_load = [&](int tt) -> bool {
        if (!qsa || tt >= ntk || warp >= P * G / 32) return true;
        const int idx = warp * 32 + lane, pp = idx / G, grp = tt * G + idx % G;
        const int pos = min(pos0 + pp, n - 1), c = (pos + 1) / 4;
        return c <= 512 || grp >= c || mask[size_t(pos) * groups + grp] != 0;
    };
    auto sel_store = [&](int tt, bool vis) {
        if (!qsa || tt >= ntk || warp >= P * G / 32) return;
        const unsigned word = __ballot_sync(0xffffffffu, vis);
        if (!lane) sel[warp] = word;
    };
    sel_store(t, sel_load(t));
    const int gsh = (lane & 3) >> 1;  // group of this lane's keys within an 8-key n-tile, minus 2*nt

    while (t < ntk) {
        int next = t + 1;
        while (next < ntk && !visible(next)) ++next;
        const int j0 = t * BN;
        cp_wait_all();
        __syncthreads();  // K_t landed; all warps are done with V of the previous step
        load_rows(sV, v, t);
        cp_commit();

        float s[NT][4];
        #pragma unroll
        for (int i = 0; i < NT; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            unsigned a[4];
            ldsm_x4(sQ + swz(qr, 2 * kk + qc), a);
            #pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                unsigned b[4];
                ldsm_x4(sK + swz(np * 16 + kr, 2 * kk + kc), b);
                mma16816(s[2 * np], a, b[0], b[1]);
                mma16816(s[2 * np + 1], a, b[2], b[3]);
            }
        }

        // Mask, then online softmax in the exp2 domain.
        const bool diag = j0 + BN - 1 > pos0 + 2 * warp;  // some key may be past this warp's first position
        unsigned w0 = 0xffffffffu, w1 = 0xffffffffu;
        if (qsa) {
            w0 = sel[(pp0 * G) >> 5] >> (((pp0 * G) & 31) + gsh);
            w1 = sel[(pp1 * G) >> 5] >> (((pp1 * G) & 31) + gsh);
        }
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = j0 + nt * 8 + (lane & 3) * 2 + e;
                float x0 = s[nt][e] * kScaleLog2, x1 = s[nt][2 + e] * kScaleLog2;
                if (diag) {
                    if (!(j <= pe0 && ((w0 >> (2 * nt)) & 1u))) x0 = -INFINITY;
                    if (!(j <= pe1 && ((w1 >> (2 * nt)) & 1u))) x1 = -INFINITY;
                } else if (qsa) {
                    if (!((w0 >> (2 * nt)) & 1u)) x0 = -INFINITY;
                    if (!((w1 >> (2 * nt)) & 1u)) x1 = -INFINITY;
                }
                s[nt][e] = x0;
                s[nt][2 + e] = x1;
                mx0 = fmaxf(mx0, x0);
                mx1 = fmaxf(mx1, x1);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mu0 = mx0 == -INFINITY ? 0.f : mx0, mu1 = mx1 == -INFINITY ? 0.f : mx1;
        const float al0 = exp2f(m0 - mu0), al1 = exp2f(m1 - mu1);
        m0 = mx0;
        m1 = mx1;
        float rs0 = 0.f, rs1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                float p0 = exp2f(s[nt][e] - mu0), p1 = exp2f(s[nt][2 + e] - mu1);
                if (RD) {
                    p0 = __bfloat162float(__float2bfloat16_rn(p0));
                    p1 = __bfloat162float(__float2bfloat16_rn(p1));
                }
                rs0 += p0;
                rs1 += p1;
                s[nt][e] = p0;
                s[nt][2 + e] = p1;
            }
        }
        l0 = l0 * al0 + rs0;
        l1 = l1 * al1 + rs1;
        if (__any_sync(0xffffffffu, al0 != 1.f || al1 != 1.f)) {  // max unchanged: alpha is exactly 1
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                o[i][0] *= al0; o[i][1] *= al0;
                o[i][2] *= al1; o[i][3] *= al1;
            }
        }

        cp_wait_all();
        __syncthreads();  // V_t landed; all warps are done with K_t
        if (next < ntk) load_rows(sK, k, next);
        cp_commit();
        const bool nvis = sel_load(next);

        #pragma unroll
        for (int ks = 0; ks < BN / 16; ++ks) {
            const unsigned a[4] = {pack_bf16(s[2 * ks][0], s[2 * ks][1]),
                                   pack_bf16(s[2 * ks][2], s[2 * ks][3]),
                                   pack_bf16(s[2 * ks + 1][0], s[2 * ks + 1][1]),
                                   pack_bf16(s[2 * ks + 1][2], s[2 * ks + 1][3])};
            #pragma unroll
            for (int dp = 0; dp < 16; ++dp) {
                unsigned b[4];
                ldsm_x4_t(sV + swz(ks * 16 + vr, 2 * dp + vc), b);
                mma16816(o[2 * dp], a, b[0], b[1]);
                mma16816(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
        sel_store(next, nvis);
        t = next;
    }
    cp_wait_all();

    // Epilogue: normalize, round to BF16, multiply by the BF16 sigmoid gate.
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv[2] = {l0 > 0.f ? 1.0f / l0 : 0.f, l1 > 0.f ? 1.0f / l1 : 0.f};
    const int h = lane >> 2;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int pos = pos0 + pp0 + half;
        if (pos >= n) continue;
        const size_t row = size_t(pos) * 16 + g * 8 + h;
        const B* gate = qg + row * 512 + 256;
        B* out = y + row * 256;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            const int d = dt * 8 + (lane & 3) * 2;
            const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + d);
            const float g0 = float(B(1.0f / (1.0f + expf(-__bfloat162float(gv.x)))));
            const float g1 = float(B(1.0f / (1.0f + expf(-__bfloat162float(gv.y)))));
            const float x0 = float(B(o[dt][2 * half] * inv[half]));
            const float x1 = float(B(o[dt][2 * half + 1] * inv[half]));
            *reinterpret_cast<__nv_bfloat162*>(out + d) = __floats2bfloat162_rn(x0 * g0, x1 * g1);
        }
    }
}

// Query positions [lo, hi) of KV group `group` (both groups when negative); lo must start a query tile.
template<int NW, int BN, bool RD>
inline void launch(const B* q, const B* k, const B* v, const B* qg, const uint8_t* mask, B* y, int n,
                   int group = -1, int lo = 0, int hi = -1) {
    constexpr int smem = (NW * 16 + 2 * BN) * 512 + kMaxGroupWords * 4 + (NW * BN / 64 + 1) * 4;
    static bool init = [] {
        CUDA_TRY(cudaFuncSetAttribute(flash_kernel<NW, BN, RD>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        return true;
    }();
    (void)init;
    if (hi < 0) hi = n;
    if (lo % (2 * NW) || lo < 0 || hi > n || lo > hi || group > 1) throw std::runtime_error("Invalid Clef-2 flash query range");
    if (lo == hi) return;
    const int tile_begin = lo / (2 * NW), tile_end = (hi + 2 * NW - 1) / (2 * NW), gn = group < 0 ? 2 : 1;
    flash_kernel<NW, BN, RD><<<(tile_end - tile_begin) * gn, NW * 32, smem>>>(q, k, v, qg, mask, y, n, tile_end,
                                                                               group < 0 ? 0 : group, gn);
    CUDA_TRY(cudaGetLastError());
}

// Four ranks' halves of a KV group's queries, about equal in cost (a tile: its QSA-bounded keys + 64); 16-aligned.
inline int cut(int n) {
    const int tiles = (n + 15) / 16;
    long total = 0;
    for (int t = 0; t < tiles; ++t) total += std::min((t + 1) * 16, 2048) + 64;
    long tail = 0;
    int t = tiles;
    while (t > 0 && 2 * (tail + std::min(t * 16, 2048) + 64) <= total) tail += std::min(t-- * 16, 2048) + 64;
    return t * 16;
}
} // namespace flash_impl

// Same signature and meaning as sdpa; with `group` only its heads, over query positions [lo, hi) (lo a multiple of 16).
inline void flash(Ctx& c, const B* q, const B* k, const B* v, const B* qg, const uint8_t* mask,
                  B* y, int n, int group = -1, int lo = 0, int hi = -1) {
    (void)c;  // needs no scratch; q/k/v 16-byte aligned, qg/y 4-byte aligned
    if (n <= 0 || n > 8192) throw std::runtime_error("Clef-2 flash attention supports 1 to 8192 tokens");
    flash_impl::launch<8, 32, false>(q, k, v, qg, mask, y, n, group, lo, hi);
}
} // namespace full_attn
} // namespace clef
