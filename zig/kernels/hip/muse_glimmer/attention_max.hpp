// Chunk-max and exclusive prefix-max passes for Muse Glimmer multi-chunk decode/verify attention on gfx12.
// Precomputes each chunk's starting running max so multi-chunk decode and verify match 32-key online softmax bit-exact.
#pragma once

namespace mg_attn {

#if TF_DEVICE_WMMA_GFX12

// Computes max(K Q^T * sm_scale) over one 64-key page into running `m` (same WMMA & scaling as half_tile).
template <bool PART, int KM, class KF>
__device__ __forceinline__ void tile_max_step(const bf16x8 (&qf)[8], float& m, int k0, int lo, int P, float sm_scale,
                                              KF kf) {
    const int hi = (threadIdx.x & 31) >> 4;
#pragma unroll
    for (int b0 = 0; b0 < 4; b0 += 2) {
        f32x8 s0 = f32x8{}, s1 = f32x8{};
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            const bf16x8 k0f = kf(b0, st), k1f = kf(b0 + 1, st);
            __builtin_amdgcn_sched_barrier(0);
            s0 = mma(k0f, qf[st], s0);
            s1 = mma(k1f, qf[st], s1);
        }
        float tm = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key0 = k0 + 16 * b0 + 8 * hi + i;
            const int key1 = k0 + 16 * (b0 + 1) + 8 * hi + i;
            const float v0 = (PART && (key0 < lo || key0 > P)) ? -INFINITY : s0[i] * sm_scale;
            const float v1 = (PART && (key1 < lo || key1 > P)) ? -INFINITY : s1[i] * sm_scale;
            tm = fmaxf(tm, fmaxf(v0, v1));
        }
        tm = fmaxf(tm, swap16(tm));
        m = fmaxf(m, tm);
    }
}

template <int KM, class KF>
__device__ __forceinline__ void tile_max(const bf16x8 (&qf)[8], float& m, int k0, int lo, int P, float sm_scale,
                                         KF kf) {
    if (k0 >= lo && k0 + 63 <= P) tile_max_step<false, KM>(qf, m, k0, lo, P, sm_scale, kf);
    else tile_max_step<true, KM>(qf, m, k0, lo, P, sm_scale, kf);
}

__device__ __forceinline__ void store_chunk_max(const DecodeArgs& a, int row, int kvh, int j, float m) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    if (hi == 0) {
        const long long slot = (static_cast<long long>(row) * kHeads + kvh * kG + c16) * a.max_chunks + j;
        a.part_ml[slot * 2] = m;
    }
}

// grid (ceil(max_chunks / 4), 2, rows), 128 threads: per-chunk max for c < P / Ck into part_ml[slot * 2].
__device__ __forceinline__ void decode_max(const DecodeArgs& a) {
    const int row = blockIdx.z, kvh = blockIdx.y, wave = threadIdx.x >> 5;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window);
    const int j = blockIdx.x * 4 + wave;
    const int c = lo / Ck + j;
    if (c >= P / Ck) return;
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    bf16x8 qf[8];
    load_q(a.q, a.q_ld, row, kvh, qf);
    float m = -INFINITY;
    const int t0 = max(c * Ck, lo) >> 6, t1 = min(c * Ck + Ck - 1, P) >> 6;
#pragma unroll 1
    for (int t = t0; t <= t1; ++t) {
        const int k0 = t * 64;
        const long long base = page_base(page_of(table, a.wrap, k0), a.count, kvh);
        const auto kf = [&](int b, int s) { return page_frag(a.kpool, base, 8 * b + s); };
        tile_max<kVm>(qf, m, k0, lo, P, a.sm_scale, kf);
    }
    store_chunk_max(a, row, kvh, j, m);
}

// grid (supers, 2, groups), W * 32 threads: shared-K per-chunk max for c < P / Ck into part_ml[slot * 2].
template <int W = kVerifyWaves>
__device__ __forceinline__ void verify_max(const DecodeArgs& a) {
    __shared__ u32x4 sK[1024];
    const int kvh = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int2 g = a.groups[blockIdx.z];
    const RowMeta first = a.meta[g.x];
    const int glo = row_lo(first.pos, a.window);
    const int plast = a.meta[g.x + g.y - 1].pos;
    const int S = super_keys_for(a.window, plast);
    const int sc = glo / S + blockIdx.x;
    if (sc * S > plast) return;
    const bool live = wave < g.y;
    const int row = g.x + min(wave, g.y - 1);
    const int P = a.meta[row].pos, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window);
    const unsigned* table = a.tables + static_cast<long long>(first.seq) * a.table_ld;
    bf16x8 qf[8];
    load_q(a.q, a.q_ld, row, kvh, qf);
    float m = -INFINITY;
    int cur = -1;
    const int t0 = max(sc * S, glo) >> 6, t1 = min(sc * S + S - 1, plast) >> 6;
    Stage<W * 32> st;
    long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
    st.fetch(a.kpool, base);
    const auto kf = [&](int b, int s) { return __builtin_bit_cast(bf16x8, sK[(8 * b + s) * 32 + lane]); };
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        st.stash(sK);
        __syncthreads();
        if (t < t1) {
            base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
            st.fetch(a.kpool, base);
        }
        const int k0 = t * 64;
        if (!live || k0 + 63 < lo || k0 > P || (k0 / Ck) >= (P / Ck)) continue;
        if (k0 / Ck != cur) {
            if (cur >= 0) {
                store_chunk_max(a, row, kvh, cur - lo / Ck, m);
                m = -INFINITY;
            }
            cur = k0 / Ck;
        }
        tile_max<kDs>(qf, m, k0, lo, P, a.sm_scale, kf);
    }
    if (cur >= 0) store_chunk_max(a, row, kvh, cur - lo / Ck, m);
}

// grid (rows, 1, 1), 32 threads (1 lane per Q head): in-place exclusive prefix max over part_ml[(slot + j) * 2].
__device__ __forceinline__ void prefix_max(const DecodeArgs& a) {
    const int row = blockIdx.x, h = threadIdx.x;
    const int P = a.meta[row].pos;
    const int n = row_chunks(P, a.window);
    const long long slot = (static_cast<long long>(row) * kHeads + h) * a.max_chunks;
    float run = -INFINITY;
    for (int j = 0; j < n; ++j) {
        const float cj = (j + 1 < n) ? a.part_ml[(slot + j) * 2] : -INFINITY;
        a.part_ml[(slot + j) * 2] = run;
        if (j + 1 < n) run = fmaxf(run, cj);
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace mg_attn
