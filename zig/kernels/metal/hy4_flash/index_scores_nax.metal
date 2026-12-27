// tf_hy4_group_scores on the tensor units, 16 heads by 32 groups a product, and each block's best score.
#include "../nax.h"
using namespace metal;
using namespace tfp;

struct Hy4RecallShape { uint rows, score_groups, group_budget; };
struct Hy4RecallRow { uint group_base, token; }; // group_base is always 0 here; only the portable kernels add it

[[kernel]] void tf_hy4_group_scores_nax(const device bfloat* query [[buffer(0)]], const device bfloat* keys [[buffer(1)]],
                                        const device bfloat* head_weights [[buffer(2)]],
                                        const device Hy4RecallRow* rows [[buffer(3)]], device float* scores [[buffer(4)]],
                                        constant Hy4RecallShape& a [[buffer(5)]], constant float& head_scale [[buffer(6)]],
                                        device float* tops [[buffer(7)]],
                                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const short2 home = frag_home(ushort(lane));
    const uint first = (tg.y * 4 + sg) * 4, g0 = tg.x * 32;
    uint closed[4];
    bool any = false;
    for (uint i = 0; i < 4; ++i) {
        const uint n = first + i < a.rows ? rows[first + i].token / 4 : 0;
        closed[i] = n >= a.group_budget && n <= a.score_groups ? n : 0;
        any = any || g0 < closed[i];
    }
    if (!any) return;
    frag<float> lo[4], hi[4];
    TF_UNROLL
    for (int i = 0; i < 4; ++i) { lo[i] = 0.0f; hi[i] = 0.0f; }
    const device bfloat* k = keys + long(g0) * 128;
    for (int d = 0; d < 128; d += 16) {
        frag<bfloat> k0, k1;
        frag_get_t(k0, k, 128, 0, d, home);
        frag_get_t(k1, k, 128, 16, d, home);
        TF_UNROLL
        for (int i = 0; i < 4; ++i) {
            if (g0 >= closed[i]) continue;
            frag<bfloat> q;
            frag_get(q, query + long(first + i) * 16 * 128, 128, 0, d, home);
            mma_16x32<false, true>(lo[i], hi[i], q, k0, k1);
        }
    }
    for (uint i = 0; i < 4; ++i) {
        if (g0 >= closed[i]) continue;
        const device bfloat* w = head_weights + ulong(first + i) * 16;
        const float w0 = float(w[home.y]) * head_scale, w1 = float(w[home.y + 8]) * head_scale;
        float4 s[2];
        for (short c = 0; c < 4; ++c) {
            s[0][c] = fma(w1, max(lo[i][4 + c], 0.0f), w0 * max(lo[i][c], 0.0f));
            s[1][c] = fma(w1, max(hi[i][4 + c], 0.0f), w0 * max(hi[i][c], 0.0f));
        }
        for (ushort bit : {ushort(2), ushort(4), ushort(16)}) {
            s[0] += simd_shuffle_xor(s[0], bit);
            s[1] += simd_shuffle_xor(s[1], bit);
        }
        float best = -INFINITY;
        for (short c = 0; c < 4; ++c) {
            const uint col = home.x + TF_COL(c);
            // a NaN keeps its block
            if (g0 + col < closed[i] && !(s[0][c] <= best)) best = s[0][c];
            if (g0 + 16 + col < closed[i] && !(s[1][c] <= best)) best = s[1][c];
        }
        const bool nan = simd_any(best != best);
        best = simd_max(best);
        if (lane == 0) tops[ulong(first + i) * ((a.score_groups + 31) / 32) + tg.x] = nan ? INFINITY : best;
        if (home.y != 0) continue;
        device float* out = scores + ulong(first + i) * a.score_groups + g0;
        for (short c = 0; c < 4; ++c) {
            const uint col = home.x + TF_COL(c);
            if (g0 + col < closed[i]) out[col] = s[0][c];
            if (g0 + 16 + col < closed[i]) out[16 + col] = s[1][c];
        }
    }
}
