#pragma once

// Batch ordered stream rows through sparse QSA preparation, index scoring and gated gfx12 attention.

namespace {

template <int kKind>
__device__ void sp_prep_batch_impl(const void* __restrict__ qg, const void* __restrict__ keys,
                                   const void* __restrict__ values, const void* __restrict__ idx,
                                   const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                   const float* __restrict__ iq_norm, const float* __restrict__ ik_norm,
                                   const int* __restrict__ pos, float* __restrict__ q32, float* __restrict__ iq,
                                   const FnSparseSlot* __restrict__ slots, int heads, int kv_heads, int iheads,
                                   int ratio, float theta, float eps) {
    constexpr int kHd = 256;
    constexpr int kDi = 128;
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x;
    const int r = blockIdx.y;
    const int p = pos[r];
    const FnSparseSlot sl = slots[r];

    if (w < heads) {
        const long long at = (static_cast<long long>(r) * heads + w) * (2 * kHd);
        float* out = q32 + (static_cast<long long>(r) * heads + w) * kHd;
        sp_norm_rope<kKind, 8>(qg, at, q_norm, eps, p, theta, out, nullptr, 0);
        return;
    }
    const int w1 = w - heads;
    if (w1 < kv_heads) {
        const long long at = (static_cast<long long>(r) * kv_heads + w1) * kHd;
        const long long slot = (static_cast<long long>(w1) * sl.cap + p) * kHd;
        sp_norm_rope<kKind, 8>(keys, at, k_norm, eps, p, theta, nullptr, sl.kv_k, slot);
        return;
    }
    const int w2 = w1 - kv_heads;
    if (w2 < kv_heads) {
        const uint16_t* src = static_cast<const uint16_t*>(values) + (static_cast<long long>(r) * kv_heads + w2) * kHd;
        uint16_t* dst = static_cast<uint16_t*>(sl.kv_v) + (static_cast<long long>(w2) * sl.cap + p) * kHd;
        *reinterpret_cast<uint4*>(dst + lane * 8) = *reinterpret_cast<const uint4*>(src + lane * 8);
        return;
    }
    const int w3 = w2 - kv_heads;
    const int idx_stride = (iheads + 1) * kDi;
    if (w3 < iheads) {
        const long long at = static_cast<long long>(r) * idx_stride + static_cast<long long>(w3) * kDi;
        float* out = iq + (static_cast<long long>(r) * iheads + w3) * kDi;
        sp_norm_rope<kKind, 4>(idx, at, iq_norm, eps, p, theta, out, nullptr, 0);
        return;
    }
    // Each row updates its raw ring entry and pools complete blocks directly from this launch’s idx rows.
    const uint16_t* idx16 = static_cast<const uint16_t*>(idx);
    uint16_t* raw16 = static_cast<uint16_t*>(sl.raw);
    const long long src_row = static_cast<long long>(r) * idx_stride + static_cast<long long>(iheads) * kDi;
    const long long dst_row = static_cast<long long>(p % sl.raw_cap) * kDi;
    *reinterpret_cast<uint2*>(raw16 + dst_row + lane * 4) =
        *reinterpret_cast<const uint2*>(idx16 + src_row + lane * 4);
    const int end = p + 1;
    if (end % ratio != 0) return;
    const int b = end / ratio - 1;
    const long long ring0 = static_cast<long long>((b * ratio) % sl.raw_cap);
    int here = 1;
    while (here < ratio && here <= r && slots[r - here].raw == sl.raw && pos[r - here] == p - here) ++here;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        float m = 0.f;
        for (int k = 0; k < ratio; ++k) {
            const int back = ratio - 1 - k;
            m += back < here ? load(idx, kKind, src_row - static_cast<long long>(back) * idx_stride + d)
                             : load(sl.raw, kKind, (ring0 + k) * kDi + d);
        }
        x[j] = rounded(m / static_cast<float>(ratio), kKind);
    }
    const float s0 = sp_wave_sum(x[0] * x[0]);
    const float s1 = sp_wave_sum(x[1] * x[1]);
    const float s2 = sp_wave_sum(x[2] * x[2]);
    const float s3 = sp_wave_sum(x[3] * x[3]);
    const float rinv = rsqrtf((((s0 + s1) + s2) + s3) / static_cast<float>(kDi) + eps);
    float nv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) nv[j] = rounded(x[j] * rinv * ik_norm[lane + 32 * j], kKind);
    const float freq = 1.f / powf(theta, static_cast<float>(lane) / 32.f);
    const float ang = static_cast<float>(b * ratio) * freq;
    const float c = cosf(ang);
    const float sn = sinf(ang);
    const long long slot = static_cast<long long>(b) * kDi;
    store(sl.pooled, kKind, slot + lane, rounded(nv[0] * c - nv[1] * sn, kKind));
    store(sl.pooled, kKind, slot + 32 + lane, rounded(nv[0] * sn + nv[1] * c, kKind));
    store(sl.pooled, kKind, slot + 64 + lane, rounded(nv[2], kKind));
    store(sl.pooled, kKind, slot + 96 + lane, rounded(nv[3], kKind));
}

}  // namespace

extern "C" __global__ void __launch_bounds__(32)
tf_fn_sparse_prep_batch(const void* __restrict__ qg, const void* __restrict__ keys, const void* __restrict__ values,
                        const void* __restrict__ idx, const float* __restrict__ q_norm,
                        const float* __restrict__ k_norm, const float* __restrict__ iq_norm,
                        const float* __restrict__ ik_norm, const int* __restrict__ pos, float* __restrict__ q32,
                        float* __restrict__ iq, const FnSparseSlot* __restrict__ slots, int kind, int heads,
                        int kv_heads, int iheads, int ratio, float theta, float eps) {
    if (kind == 2) {
        sp_prep_batch_impl<2>(qg, keys, values, idx, q_norm, k_norm, iq_norm, ik_norm, pos, q32, iq, slots, heads,
                              kv_heads, iheads, ratio, theta, eps);
    } else {
        sp_prep_batch_impl<1>(qg, keys, values, idx, q_norm, k_norm, iq_norm, ik_norm, pos, q32, iq, slots, heads,
                              kv_heads, iheads, ratio, theta, eps);
    }
}

extern "C" __global__ void __launch_bounds__(64)
tf_fn_idx_scores_batch_bf16_128_h4(const float* __restrict__ q, const FnSparseSlot* __restrict__ slots,
                                   const int* __restrict__ complete, float* __restrict__ scores, int rows,
                                   long long stride, int bound, int top) {
    constexpr int kDims = 128;
    constexpr int kBlk = 4;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int nb = complete[r];
    if (nb <= top) return;
    const int b0 = (blockIdx.x * 2 + wave) * kBlk;
    if (b0 >= nb || b0 >= bound) return;

    float q0[4], q1[4], q2[4], q3[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qh = q + (static_cast<long long>(r) * 4 + h) * kDims;
        q0[h] = fn_ld_g(qh + lane + 0);
        q1[h] = fn_ld_g(qh + lane + 32);
        q2[h] = fn_ld_g(qh + lane + 64);
        q3[h] = fn_ld_g(qh + lane + 96);
    }

    const float norm = sqrtf(static_cast<float>(kDims));
    const __attribute__((address_space(1))) uint16_t* gp =
        (const __attribute__((address_space(1))) uint16_t*)slots[r].pooled;

    float res[kBlk];
#pragma unroll
    for (int k = 0; k < kBlk; ++k) {
        const int b = b0 + k;
        if (b >= nb) {
            res[k] = 0.f;
            continue;
        }
        const long long base = static_cast<long long>(b) * kDims;
        const float kv0 = bf16_to_float(gp[base + lane + 0]);
        const float kv1 = bf16_to_float(gp[base + lane + 32]);
        const float kv2 = bf16_to_float(gp[base + lane + 64]);
        const float kv3 = bf16_to_float(gp[base + lane + 96]);
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0.f;
            dot += q0[h] * kv0;
            dot += q1[h] * kv1;
            dot += q2[h] * kv2;
            dot += q3[h] * kv3;
            dot = fn_wave_sum_dpp(dot);
            total += fmaxf(dot, 0.f);
        }
        res[k] = total / norm;
    }
    if (lane == 0) {
        float* dst = scores + r * stride + b0;
        if (b0 + 4 <= nb && ((b0 & 3) == 0)) {
            FnF32x4 v = {res[0], res[1], res[2], res[3]};
            fn_st_g_f4(dst, v);
        } else {
#pragma unroll
            for (int k = 0; k < kBlk; ++k) {
                if (b0 + k < nb) dst[k] = res[k];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_sparse_vreg1_gate_batch_f16(FnSparseVreg1GateArgs a, const FnSparseSlot* __restrict__ slots) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    const FnSparseSlot sl = slots[blockIdx.y];
    a.k = sl.kv_k;
    a.v = sl.kv_v;
    a.cap = sl.cap;
    sparse_vreg1_gate_impl<1>(a);
#else
    (void)a;
    (void)slots;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_sparse_vreg1_gate_batch_bf16(FnSparseVreg1GateArgs a, const FnSparseSlot* __restrict__ slots) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    const FnSparseSlot sl = slots[blockIdx.y];
    a.k = sl.kv_k;
    a.v = sl.kv_v;
    a.cap = sl.cap;
    sparse_vreg1_gate_impl<2>(a);
#else
    (void)a;
    (void)slots;
    __builtin_trap();
#endif
}

#if defined(__gfx942__)
#define TF_FN_LANES_BATCH_BOUND64 __launch_bounds__(64)
#else
#define TF_FN_LANES_BATCH_BOUND64 __launch_bounds__(64, 4)
#endif

__device__ __forceinline__ const void* fn_uniform_ptr(const void* p) {
    const unsigned long long u = reinterpret_cast<unsigned long long>(p);
    const unsigned lo = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const unsigned hi = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32)));
    return reinterpret_cast<const void*>(static_cast<unsigned long long>(lo) | (static_cast<unsigned long long>(hi) << 32));
}

// Batched multi-stream group-8 BF16 sparse_lanes reading per-row KV descriptors from FnSparseSlot.
extern "C" __global__ void TF_FN_LANES_BATCH_BOUND64
tf_fn_sparse_lanes8_batch_bf16(const float* q, const FnSparseSlot* __restrict__ slots, const int* ids,
                               long long id_stride, const int* count, const int* sparse, float* parts_o,
                               float* parts_ms, int heads, int kv_heads, int dims, float scale, int parts) {
    const FnSparseSlot sl = slots[blockIdx.y];
    const void* k = fn_uniform_ptr(sl.kv_k);
    const void* v = fn_uniform_ptr(sl.kv_v);
    const long long cap = static_cast<long long>(__builtin_amdgcn_readfirstlane(sl.cap));
    sparse_lanes<8, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

#undef TF_FN_LANES_BATCH_BOUND64
