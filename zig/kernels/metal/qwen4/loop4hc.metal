// Strict-FP32 Metal kernels for Loop4-HC v3.0 Depth-AttnRes workspace entry, cross-pass mixer and LoopCD-Hidden.
#include <metal_stdlib>
using namespace metal;

struct DepthAttendParams { uint rows; uint hc_count; uint hidden; uint query_dim; uint prev_count; uint is_entry; float eps; };
struct LowRankAParams { uint rows; uint in_dim; uint rank; };
struct LowRankBParams { uint rows; uint hc_count; uint hidden; uint rank; float eps; };
struct CdHiddenParams { uint rows; uint hc_count; uint hidden; float omega; float eps; };

inline ushort bf16_bits(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_value(ushort h) { return as_type<float>(uint(h) << 16); }

inline float tg_sum(float v, uint tid, threadgroup float* sdata) {
    sdata[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float out = sdata[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_loop4hc_depth_attend(
    device const ushort* base [[buffer(0)]],
    device const ushort* prev0 [[buffer(1)]],
    device const ushort* prev1 [[buffer(2)]],
    device const ushort* prev2 [[buffer(3)]],
    device const float* q_proj_t [[buffer(4)]],
    device const float* k_proj_t [[buffer(5)]],
    device const float* q_emb [[buffer(6)]],
    device const float* slot_bias [[buffer(7)]],
    device const float* norm_s_w1 [[buffer(8)]],
    device const float* norm_a_w1 [[buffer(9)]],
    device float* tilde_out [[buffer(10)]],
    device float* cat_out [[buffer(11)]],
    device float* base_rms_out [[buffer(12)]],
    constant DepthAttendParams& p [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sdata[256];
    threadgroup float q_shared[128];
    threadgroup float logits[4];
    threadgroup float alpha[4];
    const uint row = gid.x, h = gid.y, H = p.hc_count, D = p.hidden, S = H * D, Q = p.query_dim, K = 1u + p.prev_count;
    const uint stream_off = h * D, base_off = row * S + stream_off, proj_h = h * Q * D, emb_h = h * Q;

    float bsq = 0.0f;
    for (uint d = tid; d < D; d += 256u) { float v = bf16_value(base[base_off + d]); bsq = fma(v, v, bsq); }
    const float base_rms = metal::precise::sqrt(tg_sum(bsq, tid, sdata) / float(D) + p.eps);
    if (tid == 0u) base_rms_out[row * H + h] = base_rms;
    const float base_inv = 1.0f / base_rms;

    for (uint qi = 0u; qi < Q; ++qi) {
        float acc = 0.0f;
        const uint row_off = proj_h + qi * D;
        for (uint d = tid; d < D; d += 256u) acc = fma(bf16_value(base[base_off + d]) * base_inv, q_proj_t[row_off + d], acc);
        float sum = tg_sum(acc, tid, sdata);
        if (tid == 0u) q_shared[qi] = sum + q_emb[emb_h + qi];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mscale[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    const float q_scale = 1.0f / metal::precise::sqrt(float(Q));
    for (uint ci = 0u; ci < K; ++ci) {
        device const ushort* cptr = (ci == 0u) ? base : ((ci == 1u) ? prev0 : ((ci == 2u) ? prev1 : prev2));
        float ms = 1.0f, c_inv = base_inv;
        if (ci > 0u) {
            float psq = 0.0f;
            for (uint d = tid; d < D; d += 256u) { float v = bf16_value(cptr[base_off + d]); psq = fma(v, v, psq); }
            ms = base_rms / metal::precise::sqrt(tg_sum(psq, tid, sdata) / float(D) + p.eps);
            mscale[ci] = ms;
            float msq = 0.0f;
            for (uint d = tid; d < D; d += 256u) { float v = bf16_value(cptr[base_off + d]) * ms; msq = fma(v, v, msq); }
            c_inv = 1.0f / metal::precise::sqrt(tg_sum(msq, tid, sdata) / float(D) + p.eps);
        }
        float dot = 0.0f;
        for (uint qi = 0u; qi < Q; ++qi) {
            float acc = 0.0f;
            const uint row_off = proj_h + qi * D;
            for (uint d = tid; d < D; d += 256u) acc = fma((bf16_value(cptr[base_off + d]) * ms) * c_inv, k_proj_t[row_off + d], acc);
            float k_qi = tg_sum(acc, tid, sdata);
            if (tid == 0u) dot = fma(q_shared[qi], k_qi, dot);
        }
        if (tid == 0u) logits[ci] = dot * q_scale + slot_bias[ci * H + h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float max_l = logits[0];
        for (uint ci = 1u; ci < K; ++ci) max_l = max(max_l, logits[ci]);
        float denom = 0.0f;
        for (uint ci = 0u; ci < K; ++ci) { alpha[ci] = metal::precise::exp(logits[ci] - max_l); denom += alpha[ci]; }
        for (uint ci = 0u; ci < K; ++ci) alpha[ci] /= denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tsq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float tv = alpha[0] * bf16_value(base[base_off + d]);
        if (K > 1u) tv = fma(alpha[1], bf16_value(prev0[base_off + d]) * mscale[1], tv);
        if (K > 2u) tv = fma(alpha[2], bf16_value(prev1[base_off + d]) * mscale[2], tv);
        if (K > 3u) tv = fma(alpha[3], bf16_value(prev2[base_off + d]) * mscale[3], tv);
        tilde_out[base_off + d] = tv;
        tsq = fma(tv, tv, tsq);
    }
    const float tilde_inv = 1.0f / metal::precise::sqrt(tg_sum(tsq, tid, sdata) / float(D) + p.eps);
    const uint cat_base = row * ((p.is_entry != 0u) ? (2u * S) : S) + stream_off;
    for (uint d = tid; d < D; d += 256u) {
        cat_out[cat_base + d] = tilde_out[base_off + d] * tilde_inv * norm_s_w1[stream_off + d];
        if (p.is_entry != 0u) cat_out[cat_base + S + d] = bf16_value(base[base_off + d]) * base_inv * norm_a_w1[stream_off + d];
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_loop4hc_lowrank_a(
    device const float* cat [[buffer(0)]],
    device const float* down_a [[buffer(1)]],
    device float* mid [[buffer(2)]],
    constant LowRankAParams& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sdata[256];
    const uint r = gid.x, row = gid.y, x_off = row * p.in_dim, w_off = r * p.in_dim;
    float acc = 0.0f;
    for (uint i = tid; i < p.in_dim; i += 256u) acc = fma(cat[x_off + i], down_a[w_off + i], acc);
    const float sum = tg_sum(acc, tid, sdata);
    if (tid == 0u) mid[row * p.rank + r] = sum;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_loop4hc_lowrank_b_gate(
    device const ushort* base [[buffer(0)]],
    device const float* tilde [[buffer(1)]],
    device const float* mid [[buffer(2)]],
    device const float* up_b [[buffer(3)]],
    device const float* base_rms [[buffer(4)]],
    device const float* g_a [[buffer(5)]],
    device const float* g_b [[buffer(6)]],
    device ushort* out [[buffer(7)]],
    constant LowRankBParams& p [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sdata[256];
    threadgroup float smid[256];
    const uint row = gid.x, h = gid.y, D = p.hidden, S = p.hc_count * D, stream_off = h * D, row_off = row * S + stream_off;
    if (tid < p.rank) smid[tid] = mid[row * p.rank + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_delta[16];
    float dsq = 0.0f;
    uint iter = 0u;
    for (uint d = tid; d < D; d += 256u, ++iter) {
        const uint w_off = (stream_off + d) * p.rank;
        float acc = 0.0f;
        for (uint r = 0u; r < p.rank; ++r) acc = fma(smid[r], up_b[w_off + r], acc);
        if (iter < 16u) local_delta[iter] = acc;
        dsq = fma(acc, acc, dsq);
    }
    const float scale = base_rms[row * p.hc_count + h] / metal::precise::sqrt(tg_sum(dsq, tid, sdata) / float(D) + p.eps);

    iter = 0u;
    for (uint d = tid; d < D; d += 256u, ++iter) {
        const uint sidx = stream_off + d;
        const float ga = g_a[sidx], gb = g_b[sidx];
        if (ga == 0.0f && gb == 0.0f) {
            out[row_off + d] = base[row_off + d];
        } else {
            float dd = 0.0f;
            if (iter < 16u) dd = local_delta[iter];
            else {
                const uint w_off = sidx * p.rank;
                for (uint r = 0u; r < p.rank; ++r) dd = fma(smid[r], up_b[w_off + r], dd);
            }
            const float bf = bf16_value(base[row_off + d]);
            out[row_off + d] = bf16_bits(bf + ga * (tilde[row_off + d] - bf) + gb * (dd * scale));
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_loop4hc_cd_hidden(
    device const ushort* final_s [[buffer(0)]],
    device const ushort* ref_s [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant CdHiddenParams& p [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sdata[256];
    const uint row = gid.x, h = gid.y, D = p.hidden, row_off = row * (p.hc_count * D) + h * D;
    if (p.omega == 0.0f) {
        for (uint d = tid; d < D; d += 256u) out[row_off + d] = final_s[row_off + d];
        return;
    }
    float msq = 0.0f, esq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        const float mf = bf16_value(final_s[row_off + d]), rf = bf16_value(ref_s[row_off + d]);
        const float ex = mf + p.omega * (mf - rf);
        msq = fma(mf, mf, msq);
        esq = fma(ex, ex, esq);
    }
    const float scale = metal::precise::sqrt(tg_sum(msq, tid, sdata) / float(D) + p.eps) /
        metal::precise::sqrt(tg_sum(esq, tid, sdata) / float(D) + p.eps);
    for (uint d = tid; d < D; d += 256u) {
        const float mf = bf16_value(final_s[row_off + d]), rf = bf16_value(ref_s[row_off + d]);
        out[row_off + d] = bf16_bits((mf + p.omega * (mf - rf)) * scale);
    }
}
