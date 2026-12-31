// Muse Glimmer verbatim BF16 GQA-16 sequential chunk merge (512-thread and 32-thread 0-LDS) and fragment-order KV write.
// Both merge kernels fold chunks 0..n-1 with fold_init_scale/fold_step_scales, bit-exact with prefill's chunk fold.
#pragma once

namespace mg_attn {

// grid (32 heads, rows), 512 threads (0 LDS): group 0 (128 threads, one per dim) folds chunks 0..n-1 in order.
template <class F>
__device__ __forceinline__ void merge(const MergeArgs& a) {
    const int gq = threadIdx.x >> 7;
    if (gq != 0) return;
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x & 127;
    const int P = a.meta[row].pos;
    const int n = row_chunks(P, a.window) - (F::merge_drop_last ? 1 : 0);
    const long long slot = (static_cast<long long>(row) * kHeads + h) * a.max_chunks;
    float M = -INFINITY, L = 0.f, O = 0.f;
    if (n > 0) {
        const float m0 = a.part_ml[slot * 2];
        const float l0 = a.part_ml[slot * 2 + 1];
        const float e0 = fold_init_scale(m0);
        M = m0;
        L = fmaf(l0, e0, 0.f);
        O = fmaf(a.part_o[slot * kD + d], e0, 0.f);
        for (int j = 1; j < n; ++j) {
            const float mj = a.part_ml[(slot + j) * 2];
            const float lj = a.part_ml[(slot + j) * 2 + 1];
            float mn, e_old, e_new;
            fold_step_scales(M, mj, mn, e_old, e_new);
            L = fmaf(L, e_old, lj * e_new);
            O = fmaf(O, e_old, a.part_o[(slot + j) * kD + d] * e_new);
            M = mn;
        }
    }
    const float inv = 1.f / L;
    float v = O * inv;
    if (a.gate) v *= tf_sigmoid(static_cast<float>(a.gate[static_cast<long long>(row) * a.g_ld + h * kD + d]));
    a.out[static_cast<long long>(row) * a.o_ld + h * kD + d] = static_cast<__bf16>(v);
}

// grid (32 heads, rows), 32 threads (1 wave/head, 0 LDS): bit-exact sequential chunk merge matching merge & prefill.
template <class F>
__device__ __forceinline__ void merge128(const MergeArgs& a) {
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int d0 = lane * 4;
    const int P = a.meta[row].pos;
    const int n = row_chunks(P, a.window) - (F::merge_drop_last ? 1 : 0);
    const long long slot = (static_cast<long long>(row) * kHeads + h) * a.max_chunks;
    float M = -INFINITY, L = 0.f;
    float O[4] = {0.f, 0.f, 0.f, 0.f};
    if (n > 0) {
        const float m0 = a.part_ml[slot * 2];
        const float l0 = a.part_ml[slot * 2 + 1];
        const float e0 = fold_init_scale(m0);
        const float4 po0 = *reinterpret_cast<const float4*>(a.part_o + slot * kD + d0);
        M = m0;
        L = fmaf(l0, e0, 0.f);
        O[0] = fmaf(po0.x, e0, 0.f);
        O[1] = fmaf(po0.y, e0, 0.f);
        O[2] = fmaf(po0.z, e0, 0.f);
        O[3] = fmaf(po0.w, e0, 0.f);
        for (int j = 1; j < n; ++j) {
            const float mj = a.part_ml[(slot + j) * 2];
            const float lj = a.part_ml[(slot + j) * 2 + 1];
            const float4 po = *reinterpret_cast<const float4*>(a.part_o + (slot + j) * kD + d0);
            float mn, e_old, e_new;
            fold_step_scales(M, mj, mn, e_old, e_new);
            L = fmaf(L, e_old, lj * e_new);
            O[0] = fmaf(O[0], e_old, po.x * e_new);
            O[1] = fmaf(O[1], e_old, po.y * e_new);
            O[2] = fmaf(O[2], e_old, po.z * e_new);
            O[3] = fmaf(O[3], e_old, po.w * e_new);
            M = mn;
        }
    }
    const float inv = 1.f / L;
    float v[4] = {O[0] * inv, O[1] * inv, O[2] * inv, O[3] * inv};
    if (a.gate) {
        const uint2 gv = *reinterpret_cast<const uint2*>(a.gate + static_cast<long long>(row) * a.g_ld + h * kD + d0);
        const uint16_t* g16 = reinterpret_cast<const uint16_t*>(&gv);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] *= tf_sigmoid(bf16_bits_to_f32(g16[k]));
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
