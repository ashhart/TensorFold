// TF_QWEN_DECODE_W2: attn_rows' arithmetic with a warp a 16-line m-tile and cp.async keys; whole e4m3 caches only.
#pragma once
namespace tf_q35_tc {
// WholeFp8Tiles with the keys copied by cp.async into raw (widened on put), the values still through registers.
template <int THREADS>
struct WholeFp8TilesKRaw : WholeFp8Tiles<THREADS> {
    using Base = WholeFp8Tiles<THREADS>;
    using Base::PER;
    uint4* raw;  // [TK][16] codes of the next tile's keys
    __device__ WholeFp8TilesKRaw(TileStore store, uint4* raw_, const Seg& sg, int layer, int kvh) : Base(store, sg, layer, kvh), raw(raw_) {}
    template <class Row>
    __device__ void fetch(int t0, Row row) {
        const int tid = threadIdx.x, part = tid & 15;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int u = (tid >> 4) + THREADS / 16 * i;
            const int r = row(t0 + u);
            this->vr[i] = make_uint4(0u, 0u, 0u, 0u);
            qmm_frag::cp16z(raw + u * 16 + part, this->K + (size_t)(r >= 0 ? r : 0) * HD + part * 16, r >= 0);
            if (r >= 0) this->vr[i] = *reinterpret_cast<const uint4*>(this->V + (size_t)r * HD + part * 16);
        }
        qmm_frag::commit();
        const int r = row(t0 + (tid & 31));
        this->sr = 0.0f;
        if (tid < 64 && r >= 0) this->sr = (tid < 32 ? this->KS : this->VS)[r];
    }
    // the caller has passed a barrier after waiting for the copies (wait_keys + __syncthreads)
    __device__ void put(bool keys) {
        const int tid = threadIdx.x, part = tid & 15;
        TileStore& s = this->s;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int u = (tid >> 4) + THREADS / 16 * i;
            if (keys) widen16(raw[u * 16 + part], &s.kt[swz(u, 2 * part)], &s.kt[swz(u, 2 * part + 1)]);
            widen16(this->vr[i], &s.vt[swz(u, 2 * part)], &s.vt[swz(u, 2 * part + 1)]);
        }
        if (keys && tid < 32) s.ksc[tid] = this->sr;
        else if (tid >= 32 && tid < 64) s.vsc[tid - 32] = this->sr;
    }
    __device__ static void wait_keys() { qmm_frag::wait<0>(); }
};
// attn_rows (no JOIN) with one warp a 16-line m-tile over both key halves (qwen35_attn_rows.cuh's pieces).
template <int MT, class Tiles>
__device__ __forceinline__ void attn_rows_w2(TileStore store, Geo geo, const __nv_bfloat16* __restrict__ Q, const Seg* __restrict__ segs,
                                                                      const int* __restrict__ rowseg, const Ancestor* __restrict__ rowanc, int layer,
                                                                      const int* __restrict__ P, float scale, int total,
                                                                      float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO) {
    constexpr int LINES = 16 * MT, NT = HD / 8;  // a warp's lines take every value fragment
    __shared__ __align__(16) __nv_bfloat16 pt[LINES][TK + 8];
    __shared__ int r_k0[32], r_k1[32], r_seg[32], r_ck[32];
    __shared__ Ancestor r_anc[32];
    __shared__ __align__(16) uint4 raw[TK * 16];
    const int QH = geo.qh, KVH = geo.kvh, G = QH / KVH, RB = LINES / G;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
    const int c = blockIdx.y, h = blockIdx.z, m0 = blockIdx.x * RB;
    if (c >= MAXCH) return;
    // the group's rows of long streams (a short stream's rows are attn_one's)
    if (tid < RB) {
        const int m = m0 + tid;
        r_seg[tid] = -1;
        if (m < total && !past_rows(P, m) && segs[rowseg[m]].len >= GROUP_LEN) {
            const Seg sg = segs[rowseg[m]];
            const Ancestor anc = rowanc[m];
            const int keys = sg.len + rows_seen(anc), ck = chunk_keys(keys);
            r_seg[tid] = rowseg[m];
            r_ck[tid] = ck;
            r_k0[tid] = c * ck;
            r_k1[tid] = min(c * ck + ck, keys);
            r_anc[tid] = anc;
        }
    }
    __syncthreads();
    if (!any_row(r_seg, RB)) return;
    const int mt = warp;  // this warp's m16 tile, both key halves
    uint32_t qa[HD / 16][4];
    query_frags(qa, Q, r_seg, RB, G, QH, m0, h, mt, g, qd);
    for (unsigned done = 0;;) {
        const int lead = first_left(r_seg, done, RB);
        if (lead < 0) break;
        unsigned cls = 0;
        int kend = 0;
        class_of<false>(cls, kend, lead, done, r_seg, r_ck, r_k1, nullptr, RB);
        done |= cls;
        const int k0 = r_k0[lead];
        const Seg sg = segs[r_seg[lead]];
        Tiles tiles(store, raw, sg, layer, KVH);
        const ClassRows<Tiles::paged_layout> rows{sg, h, kend, r_k1, r_anc};
        auto rowof = [&](int j, int t) -> int { return rows.rowof(j, t); };
        auto fetch = [&](int t0, int j) { tiles.fetch(t0, [&](int t) { return rows.source(j, t); }); };
        float o[NT][4];
#pragma unroll
        for (int n = 0; n < NT; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
        const int la = 16 * mt + g, lb = la + 8, ja = la / G, jb = lb / G;
        const bool ina = ja < RB && (cls >> ja & 1), inb = jb < RB && (cls >> jb & 1);
        float mxa = -INFINITY, mxb = -INFINITY, sa = 0.0f, sb = 0.0f;
        if (k0 + TK <= sg.len) fetch(k0, -1);
        for (int t0 = k0; t0 < kend; t0 += TK) {
            const bool shared = t0 + TK <= sg.len;
            float sh[2][2][4];  // [key half][n][e]: attn_rows' s of its two warps
            if (shared) {
                Tiles::wait_keys();
                __syncthreads();
                tiles.put(true);
                __syncthreads();
                if (t0 + 2 * TK <= sg.len && t0 + TK < kend) fetch(t0 + TK, -1);
                tile_scores(sh[0], qa, tiles.keys(), 0, lane);
                tile_scores(sh[1], qa, tiles.keys(), 1, lane);
            } else {
                // a tile holding window keys: each row of the class over its own keys, its lines kept
                for (int j = 0; j < RB; j++) {
                    if (!(cls >> j & 1)) continue;
                    __syncthreads();
                    fetch(t0, j);
                    Tiles::wait_keys();
                    __syncthreads();
                    tiles.put(true);
                    __syncthreads();
#pragma unroll
                    for (int hf = 0; hf < 2; hf++) {
                        float x[2][4];
                        tile_scores(x, qa, tiles.keys(), hf, lane);
#pragma unroll
                        for (int n = 0; n < 2; n++) {
                            if (ja == j) { sh[hf][n][0] = x[n][0]; sh[hf][n][1] = x[n][1]; }
                            if (jb == j) { sh[hf][n][2] = x[n][2]; sh[hf][n][3] = x[n][3]; }
                        }
                    }
                }
#pragma unroll
                for (int hf = 0; hf < 2; hf++) {
                    if (!ina) for (int n = 0; n < 2; n++) sh[hf][n][0] = sh[hf][n][1] = 0.0f;
                    if (!inb) for (int n = 0; n < 2; n++) sh[hf][n][2] = sh[hf][n][3] = 0.0f;
                }
            }
            float hma[2], hmb[2];
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                float ka[2][2], kb[2][2];
                key_scales(ka, kb, tiles, rowof, shared, hf, qd, t0, ina, inb, ja, jb);
                mask_max(sh[hf], hma[hf], hmb[hf], ka, kb, hf, qd, t0, ina, inb, ja, jb, r_k1, scale);
            }
            const float tma = fmaxf(hma[0], hma[1]), tmb = fmaxf(hmb[0], hmb[1]);  // attn_rows: fmaxf(red[0], red[1])
            const bool acta = tma != -INFINITY, actb = tmb != -INFINITY;
            float na, nb, aa, ab, hpa[2], hpb[2];
            step_max(acta, actb, tma, tmb, mxa, mxb, na, nb, aa, ab);
#pragma unroll
            for (int hf = 0; hf < 2; hf++) exp_scores(sh[hf], hpa[hf], hpb[hf], acta, actb, na, nb);
            sa = fmaf(sa, aa, hpa[0] + hpa[1]);  // attn_rows: red[0] + red[1]
            sb = fmaf(sb, ab, hpb[0] + hpb[1]);
            mxa = na;
            mxb = nb;
            // the values: rescale this warp's lines once, then each tile of values (a window tile's, row by row)
#pragma unroll
            for (int n = 0; n < NT; n++) {
                o[n][0] *= aa;
                o[n][1] *= aa;
                o[n][2] *= ab;
                o[n][3] *= ab;
            }
            auto values = [&](int only) {
#pragma unroll
                for (int hf = 0; hf < 2; hf++) stage_p(pt, sh[hf], tiles, hf, qd, only, la, lb, ja, jb);
                __syncwarp();
                const int mq = lane >> 3;
                const uint4* vt = tiles.values();
#pragma unroll
                for (int j = 0; j < TK / 16; j++) {
                    uint32_t pa4[4];
                    qmm_frag::ldmatrix4(pa4, &pt[16 * mt + lane % 16][16 * j + 8 * (lane / 16)]);
#pragma unroll
                    for (int n = 0; n < NT; n += 2) {
                        uint32_t b[4];
                        ldmatrix4t(b, vt + swz(16 * j + 8 * (mq % 2) + lane % 8, n + mq / 2));
                        qmm_frag::mma(o[n], pa4, b[0], b[1]);
                        qmm_frag::mma(o[n + 1], pa4, b[2], b[3]);
                    }
                }
                __syncwarp();
            };
            if (shared) values(-1);
            else
                for (int j = 0; j < RB; j++) {
                    if (!(cls >> j & 1)) continue;
                    __syncthreads();
                    fetch(t0, j);
                    Tiles::wait_keys();
                    __syncthreads();
                    tiles.put(false);
                    __syncthreads();
                    values(j);
                }
            if (!shared && t0 + TK < kend && t0 + 2 * TK <= sg.len) fetch(t0 + TK, -1);
        }
        if (qd == 0) store_stats(PM, PL, m0, QH, h, G, c, k0, r_k1, ina, inb, ja, jb, la, lb, mxa, mxb, sa, sb);
        store_values(PO, o, mt, 0, g, qd, m0, QH, h, G, RB, c, k0, cls, r_k1);
        __syncthreads();
    }
}
}  // namespace tf_q35_tc
