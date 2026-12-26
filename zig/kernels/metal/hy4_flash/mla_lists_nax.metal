// Attention over each prompt row's own key list on the tensor units: a row's 16 heads by 32 listed keys a product.
#include "../nax.h"
using namespace tfp;

constant constexpr int hy4_tk = 32, hy4_kw = 576, hy4_lw = 512;
struct Hy4ListShape { uint rows, heads, key_stride; float scale; };

[[kernel]] void tf_hy4_attend_lists_nax(const device bfloat* query [[buffer(0)]], const device bfloat* cache [[buffer(1)]],
                                        const device uint* slots [[buffer(2)]], const device uint* counts [[buffer(3)]],
                                        const device float* sinks [[buffer(4)]], device bfloat* out [[buffer(5)]],
                                        constant Hy4ListShape& a [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4][16][hy4_tk];
    const short2 home = frag_home(ushort(lane));
    const int h0 = int(group.x) * 16, r = int(group.y), live = min(16, int(a.heads) - h0);
    const uint count = min(counts[r], a.key_stride);
    const device uint* list = slots + ulong(r) * a.key_stride;
    const device bfloat* q = query + (long(r) * a.heads + h0) * hy4_kw;
    frag<float> o[4][2];
    TF_UNROLL
    for (int j = 0; j < 4; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (uint first = 0; first < count; first += hy4_tk) {
        // a key past the list reads the first one's row; its score is dropped below
        const device bfloat* down[2][2];
#ifdef TF_SIMD_FRAGS // before the M5 a transposed operand keeps its keys on the columns
        const device bfloat* across[2][4];
#endif
        TF_UNROLL
        for (short side = 0; side < 2; ++side) {
#ifdef TF_SIMD_FRAGS
            TF_UNROLL
            for (short c = 0; c < 4; ++c) {
                const uint j = first + side * 16 + home.x + TF_COL(c);
                across[side][c] = cache + long(list[j < count ? j : 0]) * hy4_kw;
            }
#endif
            TF_UNROLL
            for (short c = 0; c < 2; ++c) {
                const uint j = first + side * 16 + home.y + c * 8;
                down[side][c] = cache + long(list[j < count ? j : 0]) * hy4_kw;
            }
        }
        frag<float> slo = 0.0f, shi = 0.0f;
        for (int d = int(sg) * 144; d < int(sg) * 144 + 144; d += 16) {
            frag<bfloat> qa, k0, k1;
            frag_get_in(qa, q, hy4_kw, 0, d, home, live, hy4_kw);
            TF_UNROLL
            for (short e = 0; e < 8; ++e) {
#ifdef TF_SIMD_FRAGS
                k0[e] = across[0][e & 3][d + home.y + (e >> 2) * 8];
                k1[e] = across[1][e & 3][d + home.y + (e >> 2) * 8];
#else
                k0[e] = down[0][e >> 2][d + home.x + (e & 3)];
                k1[e] = down[1][e >> 2][d + home.x + (e & 3)];
#endif
            }
            mma_16x32<false, true>(slo, shi, qa, k0, k1);
        }
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
            part[sg][rr][cc] = slo[e];
            part[sg][rr][16 + cc] = shi[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p[2][8];
        float tmax[2] = {-INFINITY, -INFINITY};
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2, rr = home.y + i * 8, cc = home.x + TF_COL(e);
            for (int side = 0; side < 2; ++side) {
                const int col = side * 16 + cc;
                const float s = part[0][rr][col] + part[1][rr][col] + part[2][rr][col] + part[3][rr][col];
                p[side][e] = rr < live && first + col < count ? s * a.scale : -INFINITY;
                tmax[i] = max(tmax[i], p[side][e]);
            }
        }
        float alpha[2];
        for (int i = 0; i < 2; ++i) {
            tmax[i] = max(tmax[i], simd_shuffle_xor(tmax[i], ushort(1)));
            tmax[i] = max(tmax[i], simd_shuffle_xor(tmax[i], ushort(8)));
            const float next = max(m[i], tmax[i]);
            alpha[i] = next == -INFINITY ? 1.0f : precise::exp(m[i] - next);
            m[i] = next;
        }
        float sum[2] = {0.0f, 0.0f};
        frag<bfloat> plo, phi;
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2;
            for (int side = 0; side < 2; ++side) {
                p[side][e] = m[i] == -INFINITY ? 0.0f : precise::exp(p[side][e] - m[i]);
                sum[i] += p[side][e];
            }
            plo[e] = bfloat(p[0][e]);
            phi[e] = bfloat(p[1][e]);
        }
        for (int i = 0; i < 2; ++i) {
            sum[i] += simd_shuffle_xor(sum[i], ushort(1));
            sum[i] += simd_shuffle_xor(sum[i], ushort(8));
            l[i] = l[i] * alpha[i] + sum[i];
        }
        TF_UNROLL
        for (int j = 0; j < 4; ++j) {
            TF_UNROLL
            for (short e = 0; e < 8; e++) {
                o[j][0][e] *= alpha[e >> 2];
                o[j][1][e] *= alpha[e >> 2];
            }
            const int n = int(sg) * 128 + j * 32;
            TF_UNROLL
            for (short side = 0; side < 2; ++side) {
                frag<bfloat> v0, v1;
                TF_UNROLL
                for (short e = 0; e < 8; ++e) {
                    const device bfloat* k = down[side][e >> 2] + n + home.x + TF_COL(e);
                    v0[e] = k[0];
                    v1[e] = k[16];
                }
                mma_16x32<false, false>(o[j][0], o[j][1], side ? phi : plo, v0, v1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float keep[2], denom[2];
    for (int i = 0; i < 2; ++i) {
        const float sink = sinks[h0 + min(home.y + 8 * i, live - 1)], top = max(m[i], sink);
        keep[i] = m[i] == -INFINITY ? 0.0f : precise::exp(m[i] - top);
        denom[i] = l[i] * keep[i] + precise::exp(sink - top);
    }
    TF_UNROLL
    for (int j = 0; j < 4; ++j) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2, rr = home.y + i * 8;
            if (rr >= live) continue;
            device bfloat* to = out + (long(r) * a.heads + h0 + rr) * hy4_lw + int(sg) * 128 + j * 32 + home.x + TF_COL(e);
            to[0] = bfloat(precise::divide(o[j][0][e] * keep[i], denom[i]));
            to[16] = bfloat(precise::divide(o[j][1][e] * keep[i], denom[i]));
        }
    }
}
