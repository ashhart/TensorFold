// Wave32 row-wise QK-norm + RoPE + BF16 KV write kernel for Muse Glimmer prefill on gfx12 (muse_glimmer/text.hip).
#pragma once

// Row-wise wave32 tf_mg_qk_kv for prefill (grid=(rows), 256 threads): cos/sin once a row, bit-exact with tf_mg_qk_kv.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_qk_kv_row(QkKvArgs a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float rc[64], rs[64];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int2 mt = a.meta[row];
    if (a.inv) {
        if (tid < 64) {
            const float f = static_cast<float>(mt.x) * a.inv[tid];
            rc[tid] = cosf(f);
            rs[tid] = sinf(f);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
    const float c0 = a.inv ? rc[lane] : 1.f, s0 = a.inv ? rs[lane] : 0.f;
    const float c1 = a.inv ? rc[lane + 32] : 1.f, s1 = a.inv ? rs[lane + 32] : 0.f;
    const long long qbase = static_cast<long long>(row) * 32 * kHeadDim;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int h = wave + it * 8;
        const long long at = qbase + h * kHeadDim + lane;
        const float x0 = float(a.q[at]), x1 = float(a.q[at + 32]);
        const float x2 = float(a.q[at + 64]), x3 = float(a.q[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float inv_rms = rsqrtf(total / kHeadDim + a.eps);
        const float sc0 = (x0 * inv_rms) * a.qk_scale, sc1 = (x1 * inv_rms) * a.qk_scale;
        const float sc2 = (x2 * inv_rms) * a.qk_scale, sc3 = (x3 * inv_rms) * a.qk_scale;
        a.q_out[at] = B(a.inv ? (sc0 * c0 - sc2 * s0) : sc0);
        a.q_out[at + 32] = B(a.inv ? (sc1 * c1 - sc3 * s1) : sc1);
        a.q_out[at + 64] = B(a.inv ? (sc2 * c0 + sc0 * s0) : sc2);
        a.q_out[at + 96] = B(a.inv ? (sc3 * c1 + sc1 * s1) : sc3);
    }
    if (wave < 2) {
        const int kvh = wave;
        const long long at = static_cast<long long>(row) * kKvHeads * kHeadDim + kvh * kHeadDim + lane;
        const float x0 = float(a.k[at]), x1 = float(a.k[at + 32]);
        const float x2 = float(a.k[at + 64]), x3 = float(a.k[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float fac = rsqrtf(total / kHeadDim + a.eps);
        const float sc0 = x0 * fac, sc1 = x1 * fac, sc2 = x2 * fac, sc3 = x3 * fac;
        int page = mt.x >> 6;
        if (a.wrap > 0) page %= a.wrap;
        const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
        const long long base = (static_cast<long long>(kvh) * a.count + pg) * (64 * kHeadDim);
        const int slot = mt.x & 63;
        a.kpool[base + kv_k_at(slot, lane)] = B(a.inv ? (sc0 * c0 - sc2 * s0) : sc0);
        a.kpool[base + kv_k_at(slot, lane + 32)] = B(a.inv ? (sc1 * c1 - sc3 * s1) : sc1);
        a.kpool[base + kv_k_at(slot, lane + 64)] = B(a.inv ? (sc2 * c0 + sc0 * s0) : sc2);
        a.kpool[base + kv_k_at(slot, lane + 96)] = B(a.inv ? (sc3 * c1 + sc1 * s1) : sc3);
        a.vpool[base + kv_v_at(slot, lane)] = a.v[at];
        a.vpool[base + kv_v_at(slot, lane + 32)] = a.v[at + 32];
        a.vpool[base + kv_v_at(slot, lane + 64)] = a.v[at + 64];
        a.vpool[base + kv_v_at(slot, lane + 96)] = a.v[at + 96];
    }
#else
    (void)a;
    __builtin_trap();
#endif
}
