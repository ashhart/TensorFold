// Two adjacent prompt rows share one K/V tile. Each row keeps the segmented chunk's FP32 fold.
#ifndef PAIR_VLANE
#define PAIR_VLANE 0
#endif
#ifndef PAIR_TILE
#define PAIR_TILE pair_tile
#endif

namespace {

// Only a block-uniform branch may select this body. Both arms execute the same barriers and shuffles.
template <bool Full>
__device__ __forceinline__ void PAIR_TILE(
    const __nv_bfloat16* kc, const __nv_bfloat16* vc,
#ifdef PAIR_REUSE_KV
    const float (&qs)[12][128], uint32_t (&kv)[TILE * 66], float (&ps)[12][TILE],
#else
    const float (&qs)[12][128], uint32_t (&kw)[TILE][66], uint32_t (&vw)[TILE][64], float (&ps)[12][TILE],
#endif
    int64_t page, int tile, int key0, int hk, int HK, float scale, bool paired, int limit0, int limit1,
    float& m, float& den, float (&o)[8]) {
    constexpr int D = 128, G = 6, T = 192;
    const int t = threadIdx.x, group = t / 16, lane = t % 16;
    const int key = t % TILE, first_group = (t / TILE) * 4;
    const int limit = group < G ? limit0 : limit1;
    const bool real = group < G || paired;
    __syncthreads();
    for (int i = t; i < TILE * (D / 2); i += T) {
        const int j = i / (D / 2), w = i % (D / 2);
        if (Full || key0 + j < limit1) {
            const int64_t at = page + (static_cast<int64_t>(tile + j) * HK + hk) * D;
#ifdef PAIR_REUSE_KV
            kv[j * 66 + w] = reinterpret_cast<const uint32_t*>(kc + at)[w];
#else
            kw[j][w] = reinterpret_cast<const uint32_t*>(kc + at)[w];
            vw[j][w] = reinterpret_cast<const uint32_t*>(vc + at)[w];
#endif
        }
    }
    __syncthreads();

    float acc[4] = {};
#pragma unroll 4
    for (int w = 0; w < D / 2; w += 2) {
        if (!Full && key0 + key >= limit1) break;
#ifdef PAIR_REUSE_KV
        const uint2 kk = *reinterpret_cast<const uint2*>(&kv[key * 66 + w]);
#else
        const uint2 kk = *reinterpret_cast<const uint2*>(&kw[key][w]);
#endif
        const float k0 = lo(kk.x), k1 = hi(kk.x), k2 = lo(kk.y), k3 = hi(kk.y);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int g = first_group + h;
            if (!Full && (g < G ? key0 + key >= limit0 : !paired)) continue;
            const float4 q = *reinterpret_cast<const float4*>(&qs[g][2 * w]);
            acc[h] = __fmaf_rn(q.x, k0, acc[h]);
            acc[h] = __fmaf_rn(q.y, k1, acc[h]);
            acc[h] = __fmaf_rn(q.z, k2, acc[h]);
            acc[h] = __fmaf_rn(q.w, k3, acc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int g = first_group + h;
        const bool live = Full || (key0 + key < (g < G ? limit0 : limit1) && (g < G || paired));
        ps[g][key] = live ? __fmul_rn(acc[h], scale) : -INFINITY;
    }
    __syncthreads();

#ifdef PAIR_REUSE_KV
    // Scores have finished reading K. Stage V before the softmax's existing closing barrier.
    for (int i = t; i < TILE * (D / 2); i += T) {
        const int j = i / (D / 2), w = i % (D / 2);
        if (Full || key0 + j < limit1) {
            const int64_t at = page + (static_cast<int64_t>(tile + j) * HK + hk) * D;
            kv[i] = reinterpret_cast<const uint32_t*>(vc + at)[w];
        }
    }
#endif
    float sc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) sc[u] = ps[group][lane + 16 * u];
    const float tm = half_max(fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3])));
    const bool active = tm != -INFINITY;
    const float next = active ? fmaxf(m, tm) : m;
    const float alpha = active ? (m == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m, next))) : 1.0f;
    float local = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int j = lane + 16 * u;
        const float p = active && (Full || key0 + j < limit) ? tf_exp(__fsub_rn(sc[u], next)) : 0.0f;
        ps[group][j] = p;
        local = __fadd_rn(local, p);
    }
    // Every lane enters both half-warp shuffles, even when its row has no key in this tile.
    const float sum = half_sum(local);
    __syncthreads();
    if (!Full && (!real || key0 >= limit)) return;
    den = __fmaf_rn(den, alpha, sum);
    m = next;
    float pv[8] = {};
    const int visible = Full ? TILE : min(TILE, limit - key0);
    for (int j = 0; j < visible; ++j) {
        const float p = ps[group][j];
#ifdef PAIR_REUSE_KV
        const uint4 v = *reinterpret_cast<const uint4*>(&kv[j * 64 + 4 * (lane ^ PAIR_VLANE)]);
#else
        const uint4 v = *reinterpret_cast<const uint4*>(&vw[j][4 * (lane ^ PAIR_VLANE)]);
#endif
        const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            pv[2 * e] = __fmaf_rn(p, lo(vv[e]), pv[2 * e]);
            pv[2 * e + 1] = __fmaf_rn(p, hi(vv[e]), pv[2 * e + 1]);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        // The old tail executes +0 * +0 FMAs; one has the same effect, including on -0.
        if (!Full && visible < TILE) pv[e] = __fmaf_rn(0.0f, 0.0f, pv[e]);
        o[e] = __fmaf_rn(o[e], alpha, pv[e]);
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(192) PAIR_CHUNK(
    const AttnSegs sg, const __nv_bfloat16* __restrict__ Q,
    float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
    int NQ, int H, int HK, int NCH, float scale, int rows) {
    constexpr int D = 128, G = 6, NG = 2 * G, T = NG * 16;
    __shared__ __align__(16) float qs[NG][D];
#ifdef PAIR_REUSE_KV
    __shared__ __align__(16) uint32_t kv[TILE * (D / 2 + 2)];
#define PAIR_STORAGE kv
#else
    __shared__ __align__(16) uint32_t kw[TILE][D / 2 + 2], vw[TILE][D / 2];
#define PAIR_STORAGE kw, vw
#endif
    __shared__ float ps[NG][TILE];
    const int row0 = 2 * blockIdx.x, hk = blockIdx.y, t = threadIdx.x;
    const bool paired = row0 + 1 < rows;
    const int limit0 = sg.META[0][0] + row0 + 1, limit1 = limit0 + paired;
    if (static_cast<int>(blockIdx.z) * PAGE >= limit1) return;
    const int group = t / 16, lane = t % 16;
    const int limit = group < G ? limit0 : limit1;
    const bool real = group < G || paired;
    for (int i = t; i < NG * D; i += T) {
        const int g = i / D, d = i % D;
        const int r = row0 + g / G, h = hk * G + g % G;
        qs[g][d] = r < rows ? bf(Q[static_cast<int64_t>(r) * NQ + h * D + d]) : 0.0f;
    }

    for (int c = blockIdx.z; c * PAGE < limit1; c += gridDim.z) {
        float m = -INFINITY, den = 0.0f, o[8] = {};
        const int64_t page = chunk_at(sg.PT[0], sg.PS, c, HK * D);
        for (int tile = 0; tile < PAGE && c * PAGE + tile < limit1; tile += TILE) {
            const int key0 = c * PAGE + tile;
            if (paired && key0 + TILE <= limit0)
                PAIR_TILE<true>(sg.KC[0], sg.VC[0], qs, PAIR_STORAGE, ps, page, tile, key0, hk, HK, scale,
                                paired, limit0, limit1, m, den, o);
            else
                PAIR_TILE<false>(sg.KC[0], sg.VC[0], qs, PAIR_STORAGE, ps, page, tile, key0, hk, HK, scale,
                                 paired, limit0, limit1, m, den, o);
        }
        if (!real || c * PAGE >= limit) continue;
        const int row = row0 + group / G, h = hk * G + group % G;
        const int64_t at = (static_cast<int64_t>(row) * NCH + c) * H + h;
        float4* out = reinterpret_cast<float4*>(PO + at * D + 8 * lane);
        out[0] = make_float4(o[0], o[1], o[2], o[3]);
        out[1] = make_float4(o[4], o[5], o[6], o[7]);
        if (lane == 0) {
            PM[at] = m;
            PL[at] = den;
        }
    }
}

#undef PAIR_CHUNK
#undef PAIR_VLANE
#undef PAIR_TILE
#undef PAIR_STORAGE
#undef PAIR_REUSE_KV
