// Ours: attn_rows' pieces, shared with qwen35_attn_w2.cuh's attn_rows_w2: one arithmetic, one order.
#pragma once


__device__ __forceinline__ bool any_row(const int* r_seg, int RB) {
    bool any = false;
    for (int j = 0; j < RB; j++) any |= r_seg[j] >= 0;
    return any;
}

// m16 tile mt's query fragments for this thread's lines (16 mt + g and + 8), zero past the group's rows.
__device__ __forceinline__ void query_frags(uint32_t (&qa)[HD / 16][4], const __nv_bfloat16* __restrict__ Q, const int* r_seg, int RB, int G,
                                            int QH, int m0, int h, int mt, int g, int qd) {
    const int l0 = 16 * mt + g, l1 = l0 + 8;
    const int j0 = l0 / G, j1 = l1 / G;
    const bool in0 = j0 < RB && r_seg[j0] >= 0, in1 = j1 < RB && r_seg[j1] >= 0;
    const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Q + ((size_t)(m0 + j0) * QH + h * G + l0 % G) * HD);
    const uint32_t* q1 = reinterpret_cast<const uint32_t*>(Q + ((size_t)(m0 + j1) * QH + h * G + l1 % G) * HD);
#pragma unroll
    for (int k = 0; k < HD / 16; k++) {
        qa[k][0] = in0 ? q0[8 * k + qd] : 0u;
        qa[k][1] = in1 ? q1[8 * k + qd] : 0u;
        qa[k][2] = in0 ? q0[8 * k + qd + 4] : 0u;
        qa[k][3] = in1 ? q1[8 * k + qd + 4] : 0u;
    }
}

// The first row left (-1: none): a class's lead.
__device__ __forceinline__ int first_left(const int* r_seg, unsigned done, int RB) {
    int lead = -1;
    for (int j = 0; j < RB && lead < 0; j++)
        if (r_seg[j] >= 0 && !(done >> j & 1)) lead = j;
    return lead;
}

// Row lead's class into cls and kend: its stream's rows of its chunk width (JOIN: its mates left, r_mate).
template <bool JOIN>
__device__ __forceinline__ void class_of(unsigned& cls, int& kend, int lead, unsigned done, const int* r_seg, const int* r_ck, const int* r_k1,
                                         const unsigned* r_mate, int RB) {
    for (int j = lead; j < RB; j++)
        if (JOIN ? !(done >> j & 1) && (r_mate[lead] >> j & 1) : r_seg[j] == r_seg[lead] && r_ck[j] == r_ck[lead]) {
            cls |= 1u << j;
            kend = max(kend, r_k1[j]);
        }
}

// A class's cache rows: logical key t of row j (-1: past its keys), and a tile's source row (j < 0: stream keys only).
template <bool PAGED>
struct ClassRows {
    const Seg& sg;
    int h;
    const int& kend;
    const int* r_k1;
    const Ancestor* r_anc;
    __device__ int rowof(int j, int t) const {
        if (t >= r_k1[j]) return -1;
        if constexpr (PAGED) return t < sg.len ? t : sg.len + seen_row(r_anc[j], t - sg.len);
        else return h * sg.cap + (t < sg.len ? t : sg.len + seen_row(r_anc[j], t - sg.len));
    }
    __device__ int source(int j, int t) const {
        if constexpr (PAGED) return t >= kend ? -1 : j < 0 ? t : rowof(j, t);
        else return t >= kend ? -1 : j < 0 ? h * sg.cap + t : rowof(j, t);
    }
};

// Scores of one m-tile's lines over key half `half` (16 keys) of the staged tile kt.
__device__ __forceinline__ void tile_scores(float (&s)[2][4], const uint32_t (&qa)[HD / 16][4], const uint4* kt, int half, int lane) {
#pragma unroll
    for (int k = 0; k < HD / 16; k++) {
        uint32_t b[4];
        qmm_frag::ldmatrix4(b, kt + swz(16 * half + 8 * (lane >> 4) + lane % 8, 2 * k + (lane >> 3 & 1)));
        if (k == 0) {
            qmm_frag::mma0(s[0], qa[k], b[0], b[1]);
            qmm_frag::mma0(s[1], qa[k], b[2], b[3]);
        } else {
            qmm_frag::mma(s[0], qa[k], b[0], b[1]);
            qmm_frag::mma(s[1], qa[k], b[2], b[3]);
        }
    }
}

// Key half `half`'s key scales of lines a and b: a shared tile's staged ones, a window tile's from each line's row.
template <class Tiles, class RowOf>
__device__ __forceinline__ void key_scales(float (&ka)[2][2], float (&kb)[2][2], Tiles& tiles, RowOf rowof, bool shared, int half, int qd, int t0, bool ina,
                                           bool inb, int ja, int jb) {
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int u = 16 * half + 8 * n + 2 * qd + e;
            if (shared) {
                ka[n][e] = kb[n][e] = tiles.kscale(u);
            } else {
                const int ra = ina ? rowof(ja, t0 + u) : -1, rb = inb ? rowof(jb, t0 + u) : -1;
                ka[n][e] = ra >= 0 ? tiles.key_scale(ra) : 0.0f;
                kb[n][e] = rb >= 0 ? tiles.key_scale(rb) : 0.0f;
            }
        }
}

// Key half `half`'s scores scaled and masked (a key counts while below its line's row's k1), each line's max.
__device__ __forceinline__ void mask_max(float (&s)[2][4], float& tma, float& tmb, const float (&ka)[2][2], const float (&kb)[2][2], int half, int qd,
                                         int t0, bool ina, bool inb, int ja, int jb, const int* r_k1, float scale) {
    tma = -INFINITY;
    tmb = -INFINITY;
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int t = t0 + 16 * half + 8 * n + 2 * qd + e;
            s[n][e] = ina && t < r_k1[ja] ? s[n][e] * ka[n][e] * scale : -INFINITY;
            s[n][2 + e] = inb && t < r_k1[jb] ? s[n][2 + e] * kb[n][e] * scale : -INFINITY;
            tma = fmaxf(tma, s[n][e]);
            tmb = fmaxf(tmb, s[n][2 + e]);
        }
    for (int x = 1; x <= 2; x *= 2) {
        tma = fmaxf(tma, __shfl_xor_sync(0xffffffffu, tma, x));
        tmb = fmaxf(tmb, __shfl_xor_sync(0xffffffffu, tmb, x));
    }
}

// Lines a and b's new running maxima after a tile's (acta: a key counted) and the factors their old sums take.
__device__ __forceinline__ void step_max(bool acta, bool actb, float tma, float tmb, float mxa, float mxb, float& na, float& nb, float& aa, float& ab) {
    na = acta ? fmaxf(mxa, tma) : mxa;
    nb = actb ? fmaxf(mxb, tmb) : mxb;
    aa = acta ? (mxa == -INFINITY ? 0.0f : texp(mxa - na)) : 1.0f;
    ab = actb ? (mxb == -INFINITY ? 0.0f : texp(mxb - nb)) : 1.0f;
}

// One key half's probabilities of lines a and b in place and their sums over the half (the qd butterfly).
__device__ __forceinline__ void exp_scores(float (&s)[2][4], float& pa, float& pb, bool acta, bool actb, float na, float nb) {
    pa = 0.0f;
    pb = 0.0f;
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            s[n][e] = acta && s[n][e] != -INFINITY ? texp(s[n][e] - na) : 0.0f;
            s[n][2 + e] = actb && s[n][2 + e] != -INFINITY ? texp(s[n][2 + e] - nb) : 0.0f;
            pa += s[n][e];
            pb += s[n][2 + e];
        }
    for (int x = 1; x <= 2; x *= 2) {
        pa += __shfl_xor_sync(0xffffffffu, pa, x);
        pb += __shfl_xor_sync(0xffffffffu, pb, x);
    }
}

// pt: key half `half`'s p of lines a and b times each key's value scale, lines of row `only` (-1: all), others zero.
template <class Tiles, int W>
__device__ __forceinline__ void stage_p(__nv_bfloat16 (*pt)[W], const float (&s)[2][4], Tiles& tiles, int half, int qd, int only, int la, int lb,
                                        int ja, int jb) {
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int u = 16 * half + 8 * n + 2 * qd + e;
            const bool wa = only < 0 || ja == only, wb = only < 0 || jb == only;
            pt[la][u] = __float2bfloat16_rn(wa ? s[n][e] * tiles.vscale(u) : 0.0f);
            pt[lb][u] = __float2bfloat16_rn(wb ? s[n][2 + e] * tiles.vscale(u) : 0.0f);
        }
}

// The class's max and sum partials of lines a and b (a row whose chunk is past its keys: empty).
__device__ __forceinline__ void store_stats(float* __restrict__ PM, float* __restrict__ PL, int m0, int QH, int h, int G, int c, int k0, const int* r_k1,
                                            bool ina, bool inb, int ja, int jb, int la, int lb, float mxa, float mxb, float sa, float sb) {
    if (ina) {
        const size_t sl = ((size_t)(m0 + ja) * QH + h * G + la % G) * MAXCH + c;
        PM[sl] = r_k1[ja] > k0 ? mxa : -INFINITY;
        PL[sl] = r_k1[ja] > k0 ? sa : 0.0f;
    }
    if (inb) {
        const size_t sl = ((size_t)(m0 + jb) * QH + h * G + lb % G) * MAXCH + c;
        PM[sl] = r_k1[jb] > k0 ? mxb : -INFINITY;
        PL[sl] = r_k1[jb] > k0 ? sb : 0.0f;
    }
}

// m-tile a's output partials, NT fragments of value columns from fragment n0, for the class's rows with keys.
template <int NT>
__device__ __forceinline__ void store_values(float* __restrict__ PO, const float (&o)[NT][4], int a, int n0, int g, int qd, int m0, int QH, int h, int G,
                                             int RB, int c, int k0, unsigned cls, const int* r_k1) {
    const int l0 = 16 * a + g, l1 = l0 + 8, j0 = l0 / G, j1 = l1 / G;
#pragma unroll
    for (int n = 0; n < NT; n++) {
        const int d = 8 * (n0 + n) + 2 * qd;
        if (j0 < RB && (cls >> j0 & 1) && r_k1[j0] > k0)
            *reinterpret_cast<float2*>(PO + (((size_t)(m0 + j0) * QH + h * G + l0 % G) * MAXCH + c) * HD + d) = make_float2(o[n][0], o[n][1]);
        if (j1 < RB && (cls >> j1 & 1) && r_k1[j1] > k0)
            *reinterpret_cast<float2*>(PO + (((size_t)(m0 + j1) * QH + h * G + l1 % G) * MAXCH + c) * HD + d) = make_float2(o[n][2], o[n][3]);
    }
}
