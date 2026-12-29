// Muse Glimmer verbatim BF16 GQA-16 chunk merge (512-thread and 32-thread 0-LDS) and fragment-order KV write.
#pragma once

namespace mg_attn {

// grid (32 heads, rows), 512 threads: 4 groups of 128 take chunks j = group mod 4 in order, then add in group order.
template <class F>
__device__ __forceinline__ void merge(const MergeArgs& a) {
    __shared__ float smax[4], sl[4], so[4][kD];
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x & 127, gq = threadIdx.x >> 7;
    const int P = a.meta[row].pos;
    const int n = row_chunks(P, a.window) - (F::merge_drop_last ? 1 : 0);
    const long long slot = (static_cast<long long>(row) * kHeads + h) * a.max_chunks;
    float M = -INFINITY;
    for (int j = gq; j < n; j += 4) M = fmaxf(M, a.part_ml[(slot + j) * 2]);
    if (d == 0) smax[gq] = M;
    __syncthreads();
    M = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    float L = 0.f, O = 0.f;
    for (int j = gq; j < n; j += 4) {
        const float mj = a.part_ml[(slot + j) * 2];
        const float e = mj == -INFINITY ? 0.f : exp2f(mj - M);
        L = fmaf(a.part_ml[(slot + j) * 2 + 1], e, L);
        O = fmaf(a.part_o[(slot + j) * kD + d], e, O);
    }
    so[gq][d] = O;
    if (d == 0) sl[gq] = L;
    __syncthreads();
    if (gq != 0) return;
    const float Lt = ((sl[0] + sl[1]) + sl[2]) + sl[3];
    const float Ot = ((so[0][d] + so[1][d]) + so[2][d]) + so[3][d];
    const float inv = 1.f / Lt;
    float v = Ot * inv;
    if (a.gate) v *= sigmoid(static_cast<float>(a.gate[static_cast<long long>(row) * a.g_ld + h * kD + d]));
    a.out[static_cast<long long>(row) * a.o_ld + h * kD + d] = static_cast<__bf16>(v);
}

// grid (32 heads, rows), 32 threads (1 wave/head): bit-exact chunk merge with 0 LDS and 0 barriers.
template <class F>
__device__ __forceinline__ void merge128(const MergeArgs& a) {
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int d0 = lane * 4;
    const int P = a.meta[row].pos;
    const int n = row_chunks(P, a.window) - (F::merge_drop_last ? 1 : 0);
    const long long slot = (static_cast<long long>(row) * kHeads + h) * a.max_chunks;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (n == 1 && isfinite(a.part_ml[slot * 2])) {
        const float4 po = *reinterpret_cast<const float4*>(a.part_o + slot * kD + d0);
        const float inv = 1.f / (a.part_ml[slot * 2 + 1] + 0.f);
        v[0] = (po.x + 0.f) * inv;
        v[1] = (po.y + 0.f) * inv;
        v[2] = (po.z + 0.f) * inv;
        v[3] = (po.w + 0.f) * inv;
    } else {
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        for (int j = 0; j < n; j += 4) m0 = fmaxf(m0, a.part_ml[(slot + j) * 2]);
        for (int j = 1; j < n; j += 4) m1 = fmaxf(m1, a.part_ml[(slot + j) * 2]);
        for (int j = 2; j < n; j += 4) m2 = fmaxf(m2, a.part_ml[(slot + j) * 2]);
        for (int j = 3; j < n; j += 4) m3 = fmaxf(m3, a.part_ml[(slot + j) * 2]);
        const float M = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        float L[4] = {0.f, 0.f, 0.f, 0.f};
        float O0[4] = {0.f, 0.f, 0.f, 0.f}, O1[4] = {0.f, 0.f, 0.f, 0.f};
        float O2[4] = {0.f, 0.f, 0.f, 0.f}, O3[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int gq = 0; gq < 4; ++gq) {
            for (int j = gq; j < n; j += 4) {
                const float mj = a.part_ml[(slot + j) * 2];
                const float e = mj == -INFINITY ? 0.f : exp2f(mj - M);
                L[gq] = fmaf(a.part_ml[(slot + j) * 2 + 1], e, L[gq]);
                const float4 po = *reinterpret_cast<const float4*>(a.part_o + (slot + j) * kD + d0);
                O0[gq] = fmaf(po.x, e, O0[gq]);
                O1[gq] = fmaf(po.y, e, O1[gq]);
                O2[gq] = fmaf(po.z, e, O2[gq]);
                O3[gq] = fmaf(po.w, e, O3[gq]);
            }
        }
        const float inv = 1.f / (((L[0] + L[1]) + L[2]) + L[3]);
        v[0] = (((O0[0] + O0[1]) + O0[2]) + O0[3]) * inv;
        v[1] = (((O1[0] + O1[1]) + O1[2]) + O1[3]) * inv;
        v[2] = (((O2[0] + O2[1]) + O2[2]) + O2[3]) * inv;
        v[3] = (((O3[0] + O3[1]) + O3[2]) + O3[3]) * inv;
    }
    if (a.gate) {
        const uint2 gv = *reinterpret_cast<const uint2*>(a.gate + static_cast<long long>(row) * a.g_ld + h * kD + d0);
        const uint16_t* g16 = reinterpret_cast<const uint16_t*>(&gv);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] *= sigmoid(bf16_bits_to_f32(g16[k]));
    }
    __bf16 ov[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) ov[k] = static_cast<__bf16>(v[k]);
    *reinterpret_cast<uint2*>(a.out + static_cast<long long>(row) * a.o_ld + h * kD + d0) =
        *reinterpret_cast<const uint2*>(ov);
}

// grid ceil(rows * 32 / 256), 256 threads: a thread a (row, KV head, 8-dim piece) into its pages' fragment order.
template <class F>
__device__ __forceinline__ void kv_write(const KvWriteArgs& a) {
    const int e = blockIdx.x * 256 + threadIdx.x;
    if (e >= a.rows * 2 * 16) return;
    const int row = e / 32, kvh = (e / 16) % 2, ch = e % 16;
    const RowMeta mt = a.meta[row];
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    int t = mt.pos >> 6;
    if (a.wrap > 0) t %= a.wrap;
    const long long base = (static_cast<long long>(kvh) * a.count + table[t]) * (kPage * kD);
    const int slot = mt.pos & 63;
    const long long src = static_cast<long long>(row) * a.ld + kvh * kD + 8 * ch;
    *reinterpret_cast<uint4*>(a.kpool + base + k_at(slot, 8 * ch)) = *reinterpret_cast<const uint4*>(a.k + src);
    const uint4 w = *reinterpret_cast<const uint4*>(a.v + src);
    const unsigned short* vv = reinterpret_cast<const unsigned short*>(&w);
    unsigned short* vp = reinterpret_cast<unsigned short*>(a.vpool + base);
#pragma unroll
    for (int i = 0; i < 8; ++i) vp[F::kv_plain_v ? k_at(slot, 8 * ch + i) : v_at(slot, 8 * ch + i)] = vv[i];
}

}  // namespace mg_attn
