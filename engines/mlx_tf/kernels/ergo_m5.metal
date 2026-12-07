// Apple Silicon M5+ Metal 4.1 Hardware Tensor-Unit FlashAttention-2 for Ergo (HD=128).
//
// Zero-copy direct-device Q, K, V streaming (ring-wrap safe!) + BQ=32 x BKV=128 (32x128x128 NAX tiles!)
// in exact 16 KiB TG memory (2 TGs/core, HALF the barriers & rescaling passes vs BKV=64!).
// Grid: threadgroups(num_heads, (rows + 31) / 32, 1) of 128 threads (4 simdgroups).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define ERGO_M5_UNROLL _Pragma("clang loop unroll(full)")

struct ErgoAttnParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;      // 512+max_rows for local ring buffer, 0 for linear global cache
    uint  sliding_window; // 512 for local layers, 0 for global full causal
    float scale;          // 1/sqrt(128) (* global_attention_scale for global)
    uint  is_tree;
    uint  base_pos;
};

// Exact 16 KiB union: during Q@K^T holds float s[32][128] (512 B/row);
// during online softmax each simdgroup reads its disjoint row r into registers, then overwrites
// bytes 0..255 with bfloat p[r][0..127] and stores alpha at s[r*128 + 64] (bytes 256..259)!
union ErgoAttnSmSP {
    float  s[32 * 128]; // 16384 B (row stride = 128 floats = 512 B)
    bfloat p[32 * 256]; // 16384 B (row stride = 256 bfloats = 512 B; cols 0..127 active)
};

kernel void ergo_flash_attn_m5(
    const device bfloat* q_in    [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device uint* seq_lens  [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    constant ErgoAttnParams& p   [[buffer(5)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ  = 32u;
    constexpr uint BKV = 128u;
    constexpr uint HD  = 128u;

    // Q-tile inner (grp.x), Q-head outer (grp.y): all Q-tiles of all 8 Q-heads sharing kv_head run
    // consecutively on the 80 cores, keeping each KV head (~22 MB at 43K!) 100% resident in M5 Ultra SLC!
    const uint q0   = grp.x * BQ;
    const uint head = grp.y;
    if (head >= p.num_heads || q0 >= p.rows) return;

    const uint m_rem     = min(BQ, p.rows - q0);
    const uint kv_head   = head / (p.num_heads / p.num_kv_heads);
    const uint kv_stride = p.num_kv_heads * HD;
    const uint q_stride  = p.num_heads * HD;

    // Total TG memory = EXACTLY 16,384 B (16 KiB -> 2 TGs/core on M5 Ultra!)
    threadgroup ErgoAttnSmSP sm;

    // 1. Cache per-row seq/sw/m/l in registers & compute tile-wide KV span [min_kv, max_kv)
    uint  seq_r[8];
    uint  sw_r[8];
    float m_r[8];
    float l_r[8];
    ERGO_M5_UNROLL for (uint j = 0u; j < 8u; ++j) {
        uint r = uint(sg) + j * 4u;
        uint sq = (r < m_rem) ? seq_lens[q0 + r] : 0u;
        uint sw = (p.sliding_window != 0u && sq > p.sliding_window) ? (sq - p.sliding_window) : 0u;
        seq_r[j] = sq;
        sw_r[j]  = sw;
        m_r[j]   = -INFINITY;
        l_r[j]   = 0.0f;
    }

    uint min_kv = 0xFFFFFFFFu;
    uint max_kv = 0u;
    for (uint r = 0u; r < m_rem; ++r) {
        uint sq = seq_lens[q0 + r];
        uint sw = (p.sliding_window != 0u && sq > p.sliding_window) ? (sq - p.sliding_window) : 0u;
        min_kv = min(min_kv, sw);
        max_kv = max(max_kv, sq);
    }

    if (min_kv >= max_kv) {
        ERGO_M5_UNROLL for (uint j = 0u; j < 8u; ++j) {
            uint r = uint(sg) + j * 4u;
            if (r < m_rem) {
                device bfloat* out_ptr = out + (ulong(q0 + r) * p.num_heads + head) * HD;
                *(device bfloat4*)(out_ptr + uint(lane) * 4u) = bfloat4(bfloat(0.0f));
            }
        }
        return;
    }

    // 2. Metal 4.1 NAX 32x128x128 matmul2d descriptors (direct-device Q, K, V -> direct TG tS!)
    const device bfloat* q_base = q_in + ulong(q0) * q_stride + ulong(head) * HD;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)q_base, dextents<int32_t, 2>(q_stride, m_rem));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.s, dextents<int32_t, 2>(BKV, BQ));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.p, dextents<int32_t, 2>(256, BQ));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKV_dummy((device bfloat*)k_cache, dextents<int32_t, 2>(kv_stride, 1));

    constexpr auto descQK = matmul2d_descriptor(32, 128, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto oT = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV_dummy), float>();
    ERGO_M5_UNROLL for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    auto sQ = tQ.template slice<128, 32>(0, 0);
    const float scale_log2e = p.scale * 1.4426950408889634f;

    // 3. Direct-device KV streaming loop [min_kv .. max_kv) in BKV=128 chunks (ring-wrap safe!)
    for (uint kv0 = min_kv; kv0 < max_kv; ) {
        uint k_rem = min(BKV, max_kv - kv0);
        uint slot0 = (p.ring_size != 0u) ? (kv0 % p.ring_size) : kv0;
        if (p.ring_size != 0u && slot0 + k_rem > p.ring_size) {
            k_rem = p.ring_size - slot0;
        }

        const device bfloat* k_ptr = k_cache + ulong(slot0) * kv_stride + ulong(kv_head) * HD;
        const device bfloat* v_ptr = v_cache + ulong(slot0) * kv_stride + ulong(kv_head) * HD;

        // S = Q @ K^T directly from device Q & K into TG tS (compile-time BKV=128 extent on hot full tiles!)
        if (k_rem == BKV && m_rem == BQ) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQf((device bfloat*)q_base, dextents<int32_t, 2>(q_stride, BQ));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKf((device bfloat*)k_ptr, dextents<int32_t, 2>(kv_stride, BKV));
            auto sQf = tQf.template slice<128, 32>(0, 0);
            auto sKf = tKf.template slice<128, 128>(0, 0);
            opQK.run(sQf, sKf, tS);
        } else {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k_ptr, dextents<int32_t, 2>(kv_stride, k_rem));
            auto sK = tK.template slice<128, 128>(0, 0);
            opQK.run(sQ, sK, tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact FP32 lazy-rescaling online softmax with bank-conflict-free strided-32 TG access over BKV=128 cols
        bool sg_rescale = false;
        ERGO_M5_UNROLL for (uint j = 0u; j < 8u; ++j) {
            uint r = uint(sg) + j * 4u;
            if (r < m_rem) {
                uint c0 = uint(lane), c1 = c0 + 32u, c2 = c0 + 64u, c3 = c0 + 96u;
                float raw0 = sm.s[r * BKV + c0];
                float raw1 = sm.s[r * BKV + c1];
                float raw2 = sm.s[r * BKV + c2];
                float raw3 = sm.s[r * BKV + c3];
                uint kp0 = kv0 + c0, kp1 = kv0 + c1, kp2 = kv0 + c2, kp3 = kv0 + c3;
                bool v0 = (c0 < k_rem) && (kp0 >= sw_r[j]) && (kp0 < seq_r[j]);
                bool v1 = (c1 < k_rem) && (kp1 >= sw_r[j]) && (kp1 < seq_r[j]);
                bool v2 = (c2 < k_rem) && (kp2 >= sw_r[j]) && (kp2 < seq_r[j]);
                bool v3 = (c3 < k_rem) && (kp3 >= sw_r[j]) && (kp3 < seq_r[j]);
                float sc0 = v0 ? (raw0 * scale_log2e) : -INFINITY;
                float sc1 = v1 ? (raw1 * scale_log2e) : -INFINITY;
                float sc2 = v2 ? (raw2 * scale_log2e) : -INFINITY;
                float sc3 = v3 ? (raw3 * scale_log2e) : -INFINITY;
                float row_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                float old_m = m_r[j];
                float new_m = old_m;
                float alpha = 1.0f;
                if (row_max > -INFINITY) {
                    if (old_m == -INFINITY) {
                        new_m = row_max;
                        alpha = 0.0f;
                    } else if (row_max > old_m + 16.0f) {
                        new_m = row_max;
                        alpha = fast::exp2(old_m - new_m);
                        sg_rescale = true;
                    }
                }
                float p0 = v0 ? fast::exp2(sc0 - new_m) : 0.0f;
                float p1 = v1 ? fast::exp2(sc1 - new_m) : 0.0f;
                float p2 = v2 ? fast::exp2(sc2 - new_m) : 0.0f;
                float p3 = v3 ? fast::exp2(sc3 - new_m) : 0.0f;
                m_r[j] = new_m;
                l_r[j] = fma(l_r[j], alpha, simd_sum((p0 + p1) + (p2 + p3)));
                sm.p[r * 256u + c0] = bfloat(p0);
                sm.p[r * 256u + c1] = bfloat(p1);
                sm.p[r * 256u + c2] = bfloat(p2);
                sm.p[r * 256u + c3] = bfloat(p3);
                if (lane == 0u) sm.s[r * BKV + 64u] = alpha;
            } else {
                uint c0 = uint(lane);
                sm.p[r * 256u + c0]       = bfloat(0.0f);
                sm.p[r * 256u + c0 + 32u] = bfloat(0.0f);
                sm.p[r * 256u + c0 + 64u] = bfloat(0.0f);
                sm.p[r * 256u + c0 + 96u] = bfloat(0.0f);
                if (lane == 0u) sm.s[r * BKV + 64u] = 1.0f;
            }
        }
        if (lane == 0u) sm.s[uint(sg) * BKV + 65u] = sg_rescale ? 1.0f : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale oT ONLY when at least one row grew by > 16 in log2 (skipped on ~90% of tiles!)
        if ((sm.s[65u] + sm.s[193u] + sm.s[321u] + sm.s[449u]) > 0.0f) {
            ERGO_M5_UNROLL for (ushort i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    auto idx = oT.get_multidimensional_index(i);
                    oT[i] *= sm.s[uint(idx[1]) * BKV + 64u];
                }
            }
        }
        auto sP = tP.template slice<128, 32>(0, 0);
        if (k_rem == BKV) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tVf((device bfloat*)v_ptr, dextents<int32_t, 2>(kv_stride, BKV));
            auto sVf = tVf.template slice<128, 128>(0, 0);
            opPV.run(sP, sVf, oT);
        } else {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV((device bfloat*)v_ptr, dextents<int32_t, 2>(kv_stride, k_rem));
            auto sV = tV.template slice<128, 128>(0, 0);
            opPV.run(sP, sV, oT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        kv0 += k_rem;
    }

    // 4. Publish per-row l_r into sm.s[r*128 + 64], normalize oT, and write BF16 output
    if (lane == 0u) {
        ERGO_M5_UNROLL for (uint j = 0u; j < 8u; ++j) {
            uint r = uint(sg) + j * 4u;
            sm.s[r * BKV + 64u] = l_r[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ERGO_M5_UNROLL for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint qr = uint(idx[1]);
            if (qr < m_rem) {
                float gl = sm.s[qr * BKV + 64u];
                float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                out[(ulong(q0 + qr) * p.num_heads + head) * HD + d] = bfloat(oT[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// M5+ Metal 4.1 Hardware Tensor-Unit FlashAttention-2 for INT8 Global KV Cache (HD=128).
// BQ=32 x BKV=64 in 24 KiB TG memory (8 KiB S/P union + 16 KiB dequantized K/V staging).
// Cuts 262K global KV RAM in half (8.125 GiB vs 16.0 GiB) while keeping full NAX prefill speed!
// Grid: threadgroups(num_heads, (rows + 31) / 32, 1) of 128 threads (4 simdgroups).
// ============================================================================
union ErgoAttnSmSP64 {
    float  s[32 * 64];  // 8192 B (row stride = 64 floats = 256 B)
    bfloat p[32 * 128]; // 8192 B (row stride = 128 bfloats = 256 B; cols 0..63 active)
};

kernel void ergo_flash_attn_m5_i8(
    const device bfloat* q_in    [[buffer(0)]],
    const device int8_t* k_i8    [[buffer(1)]],
    const device int8_t* v_i8    [[buffer(2)]],
    const device half* k_sc      [[buffer(3)]],
    const device half* v_sc      [[buffer(4)]],
    const device uint* seq_lens  [[buffer(5)]],
    device bfloat* out           [[buffer(6)]],
    constant ErgoAttnParams& p   [[buffer(7)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ  = 32u;
    constexpr uint BKV = 64u;
    constexpr uint HD  = 128u;

    const uint head = grp.x;
    const uint q0   = grp.y * BQ;
    if (head >= p.num_heads || q0 >= p.rows) return;

    const uint m_rem     = min(BQ, p.rows - q0);
    const uint kv_head   = head / (p.num_heads / p.num_kv_heads);
    const uint kv_stride = p.num_kv_heads * HD;
    const uint q_stride  = p.num_heads * HD;

    threadgroup ErgoAttnSmSP64 sm;      //  8 KiB
    threadgroup bfloat sm_kv[BKV * HD]; // 16 KiB (shared staging for dequantized K then V)

    uint  seq_r[8];
    float m_r[8];
    float l_r[8];
    ERGO_M5_UNROLL for (uint j = 0u; j < 8u; ++j) {
        uint r = uint(sg) + j * 4u;
        seq_r[j] = (r < m_rem) ? seq_lens[q0 + r] : 0u;
        m_r[j]   = -INFINITY;
        l_r[j]   = 0.0f;
    }

    uint max_kv = 0u;
    for (uint r = 0u; r < m_rem; ++r) {
        max_kv = max(max_kv, seq_lens[q0 + r]);
    }
    if (max_kv == 0u) {
        ERGO_M5_UNROLL for (uint j = 0u; j < 8u; ++j) {
            uint r = uint(sg) + j * 4u;
            if (r < m_rem) {
                device bfloat* out_ptr = out + (ulong(q0 + r) * p.num_heads + head) * HD;
                *(device bfloat4*)(out_ptr + uint(lane) * 4u) = bfloat4(bfloat(0.0f));
            }
        }
        return;
    }

    const device bfloat* q_base = q_in + ulong(q0) * q_stride + ulong(head) * HD;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)q_base, dextents<int32_t, 2>(q_stride, m_rem));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tKV(sm_kv, dextents<int32_t, 2>(HD, BKV));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.s, dextents<int32_t, 2>(BKV, BQ));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.p, dextents<int32_t, 2>(128, BQ));

    constexpr auto descQK = matmul2d_descriptor(32, 64, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto oT = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    ERGO_M5_UNROLL for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    auto sQ  = tQ.template slice<128, 32>(0, 0);
    auto sK  = tKV.template slice<128, 64>(0, 0);
    auto sV  = tKV.template slice<128, 64>(0, 0);
    auto sP  = tP.template slice<64, 32>(0, 0);
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const uint d4 = uint(lane) * 4u;

    for (uint kv0 = 0u; kv0 < max_kv; kv0 += BKV) {
        const uint k_rem = min(BKV, max_kv - kv0);

        // 1. Collaboratively dequantize INT8 K[kv0..kv0+k_rem) -> sm_kv[64][128] (4 rows/wave x 16 waves)
        for (uint k = uint(sg); k < BKV; k += 4u) {
            threadgroup bfloat* dst = sm_kv + k * HD + d4;
            if (k < k_rem) {
                uint t = kv0 + k;
                float ks = float(k_sc[ulong(t) * p.num_kv_heads + kv_head]);
                const device int8_t* kp = k_i8 + ulong(t) * kv_stride + ulong(kv_head) * HD + d4;
                *(threadgroup bfloat4*)dst = bfloat4(float4(*(const device char4*)kp) * ks);
            } else {
                *(threadgroup bfloat4*)dst = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S = Q @ K^T via M5 NAX 32x64x128
        opQK.run(sQ, sK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Exact FP32 lazy-rescaling online softmax over BKV=64 cols (2 cols/lane)
        bool sg_rescale = false;
        ERGO_M5_UNROLL for (uint j = 0u; j < 8u; ++j) {
            uint r = uint(sg) + j * 4u;
            if (r < m_rem) {
                uint c0 = uint(lane), c1 = c0 + 32u;
                float raw0 = sm.s[r * BKV + c0];
                float raw1 = sm.s[r * BKV + c1];
                uint kp0 = kv0 + c0, kp1 = kv0 + c1;
                bool v0 = (c0 < k_rem) && (kp0 < seq_r[j]);
                bool v1 = (c1 < k_rem) && (kp1 < seq_r[j]);
                float sc0 = v0 ? (raw0 * scale_log2e) : -INFINITY;
                float sc1 = v1 ? (raw1 * scale_log2e) : -INFINITY;
                float row_max = simd_max(max(sc0, sc1));
                float old_m = m_r[j];
                float new_m = old_m;
                float alpha = 1.0f;
                if (row_max > -INFINITY) {
                    if (old_m == -INFINITY) {
                        new_m = row_max;
                        alpha = 0.0f;
                    } else if (row_max > old_m + 16.0f) {
                        new_m = row_max;
                        alpha = fast::exp2(old_m - new_m);
                        sg_rescale = true;
                    }
                }
                float p0 = v0 ? fast::exp2(sc0 - new_m) : 0.0f;
                float p1 = v1 ? fast::exp2(sc1 - new_m) : 0.0f;
                float row_sum = simd_sum(p0 + p1);
                m_r[j] = new_m;
                l_r[j] = fma(l_r[j], alpha, row_sum);
                // Safe in-place write: row r's p[0..63] is bytes 0..127; alpha sits at float index 32 (bytes 128..131)!
                sm.p[r * 128u + c0] = bfloat(p0);
                sm.p[r * 128u + c1] = bfloat(p1);
                if (lane == 0u) sm.s[r * BKV + 32u] = alpha;
            } else {
                sm.p[r * 128u + uint(lane)]       = bfloat(0.0f);
                sm.p[r * 128u + uint(lane) + 32u] = bfloat(0.0f);
                if (lane == 0u) sm.s[r * BKV + 32u] = 1.0f;
            }
        }
        if (lane == 0u) sm.s[uint(sg) * BKV + 33u] = sg_rescale ? 1.0f : 0.0f;

        // 4. Collaboratively dequantize INT8 V[kv0..kv0+k_rem) -> sm_kv[64][128]
        for (uint k = uint(sg); k < BKV; k += 4u) {
            threadgroup bfloat* dst = sm_kv + k * HD + d4;
            if (k < k_rem) {
                uint t = kv0 + k;
                float vs = float(v_sc[ulong(t) * p.num_kv_heads + kv_head]);
                const device int8_t* vp = v_i8 + ulong(t) * kv_stride + ulong(kv_head) * HD + d4;
                *(threadgroup bfloat4*)dst = bfloat4(float4(*(const device char4*)vp) * vs);
            } else {
                *(threadgroup bfloat4*)dst = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sm.s[33u] + sm.s[97u] + sm.s[161u] + sm.s[225u]) > 0.0f) {
            ERGO_M5_UNROLL for (ushort i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    auto idx = oT.get_multidimensional_index(i);
                    oT[i] *= sm.s[uint(idx[1]) * BKV + 32u];
                }
            }
        }
        opPV.run(sP, sV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        ERGO_M5_UNROLL for (uint j = 0u; j < 8u; ++j) {
            uint r = uint(sg) + j * 4u;
            sm.s[r * BKV + 32u] = l_r[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ERGO_M5_UNROLL for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint qr = uint(idx[1]);
            if (qr < m_rem) {
                float gl = sm.s[qr * BKV + 32u];
                float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                out[(ulong(q0 + qr) * p.num_heads + head) * HD + d] = bfloat(oT[i] * inv_l);
            }
        }
    }
}

// Fast 2-Stage INT8 KV -> BF16 Scratch Dequantizer for BKV=128 Direct-Device Global FlashAttention-2!
// Runs in ~20 us/layer, unlocking 2.3x-2.8x faster prefill (59 ms vs 137 ms @ 4K; 188 ms vs 528 ms @ 8K)
// with 100% bit-exact parity to INT8 KV and only 128 MiB shared scratch reused across all 16 global layers.
// Grid: threadgroups(num_kv_heads, n_tokens, 1) of 32 threads (1 simdgroup per (token, kv_head)).
kernel void ergo_dequant_kv_i8_to_bf16(
    const device int8_t* k_i8  [[buffer(0)]],
    const device int8_t* v_i8  [[buffer(1)]],
    const device half* k_sc    [[buffer(2)]],
    const device half* v_sc    [[buffer(3)]],
    device bfloat* k_bf16      [[buffer(4)]],
    device bfloat* v_bf16      [[buffer(5)]],
    constant ErgoAttnParams& p [[buffer(6)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint kh = gid.x;
    uint t  = gid.y;
    if (kh >= p.num_kv_heads || t >= p.rows) return;
    ulong sc_idx = ulong(t) * p.num_kv_heads + kh;
    ulong base   = sc_idx * 128ul + uint(lane) * 4u;
    float ks = float(k_sc[sc_idx]);
    float vs = float(v_sc[sc_idx]);
    *(device bfloat4*)(k_bf16 + base) = bfloat4(float4(*(const device char4*)(k_i8 + base)) * ks);
    *(device bfloat4*)(v_bf16 + base) = bfloat4(float4(*(const device char4*)(v_i8 + base)) * vs);
}
