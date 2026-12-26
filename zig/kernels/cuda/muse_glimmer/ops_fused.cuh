// Fast FP64-exact RoPE+QK-norm+KV-write and 512-thread register-cached Split-K+post_norm+cvec+tap+next_norm (0-spill).
#pragma once

// Per-(head,row) 64-thread weightless QK-norm + FP64-range-reduced NeoX RoPE/NoPE + verbatim KV cache write.
extern "C" __global__ void __launch_bounds__(64)
tf_mg_rope_neox_kv_write_fast(uint16_t* __restrict__ q_io, const uint16_t* __restrict__ k_in,
                              const uint16_t* __restrict__ v_in, uint16_t* __restrict__ k_cache,
                              uint16_t* __restrict__ v_cache, const int64_t* __restrict__ positions,
                              const double* __restrict__ inv_freq, int q_heads, int kv_heads,
                              int head_dim, int64_t kv_slots, int ring_window,
                              float qk_scale, float eps, int is_fp16) {
    __shared__ float s_warp[2];
    const int head_idx = static_cast<int>(blockIdx.x);
    const int64_t row = blockIdx.y;
    const int p = threadIdx.x;
    const int half = head_dim >> 1;
    if (head_idx >= q_heads + kv_heads || p >= half) return;

    const int64_t pos = positions[row];
    if (pos < 0 || kv_slots <= 0) return;
    const int64_t slot = ring_window > 0 ? (pos % kv_slots) : pos;
    if (slot < 0 || slot >= kv_slots) return;

    const bool is_q = (head_idx < q_heads);
    const int h = is_q ? head_idx : (head_idx - q_heads);
    const int64_t src_off = (row * static_cast<int64_t>(is_q ? q_heads : kv_heads) + h) * head_dim;
    const uint16_t* src = is_q ? q_io : k_in;

    const float a0 = mg_cuda::load_f16_or_bf16(src, src_off + p, is_fp16);
    const float a1 = mg_cuda::load_f16_or_bf16(src, src_off + p + half, is_fp16);
    float ss = __fmaf_rn(a0, a0, __fmul_rn(a1, a1));
    ss = mg_cuda::warp_sum(ss);
    if ((p & 31) == 0) s_warp[p >> 5] = ss;
    __syncthreads();
    const float total_ss = (half > 32) ? __fadd_rn(s_warp[0], s_warp[1]) : s_warp[0];

    const float mult = is_q ? __fmul_rn(mg_cuda::rms_scale(total_ss, head_dim, eps), qk_scale)
                            : mg_cuda::rms_scale(total_ss, head_dim, eps);
    const float x0 = mg_cuda::round_f16_or_bf16(__fmul_rn(a0, mult), is_fp16);
    const float x1 = mg_cuda::round_f16_or_bf16(__fmul_rn(a1, mult), is_fp16);

    float y0 = x0;
    float y1 = x1;
    if (inv_freq != nullptr) {
        constexpr double kInvTwoPi = 0.15915494309189533577;
        constexpr double kTwoPi = 6.28318530717958647692;
        const double ang = static_cast<double>(pos) * __ldg(inv_freq + p);
        const double red = ang - rint(ang * kInvTwoPi) * kTwoPi;
        float s_ang, c_ang;
        __sincosf(static_cast<float>(red), &s_ang, &c_ang);
        y0 = __fsub_rn(__fmul_rn(x0, c_ang), __fmul_rn(x1, s_ang));
        y1 = __fadd_rn(__fmul_rn(x0, s_ang), __fmul_rn(x1, c_ang));
    }

    if (is_q) {
        q_io[src_off + p] = mg_cuda::store_f16_or_bf16(y0, is_fp16);
        q_io[src_off + p + half] = mg_cuda::store_f16_or_bf16(y1, is_fp16);
    } else {
        const int64_t dst_off = (slot * static_cast<int64_t>(kv_heads) + h) * head_dim;
        k_cache[dst_off + p] = mg_cuda::store_f16_or_bf16(y0, is_fp16);
        k_cache[dst_off + p + half] = mg_cuda::store_f16_or_bf16(y1, is_fp16);
        v_cache[dst_off + p] = v_in[src_off + p];
        v_cache[dst_off + p + half] = v_in[src_off + p + half];
    }
}

namespace mg_cuda {

// Shared 512-thread post-norm + residual (+ opt-in Split-K/cvec/tap/next-norm) body; tap writes never alter bits.
__device__ __forceinline__ void post_norm_residual_body(
    float* __restrict__ residual, const uint16_t* __restrict__ sublayer,
    const uint16_t* __restrict__ post_w, const float* __restrict__ cvec_dir,
    float cvec_scale, uint16_t* __restrict__ tap_out, int ntaps, int tap_idx,
    const uint16_t* __restrict__ next_w, uint16_t* __restrict__ next_out,
    int hidden, float post_eps, float next_eps, int next_centered, int is_fp16,
    const float* __restrict__ sk_part, int sk_splits, int sk_rows) {
    __shared__ float scratch[16];
    const int64_t row = blockIdx.x;
    const int64_t base = row * static_cast<int64_t>(hidden);
    const bool use_cv = (cvec_dir != nullptr) && (cvec_scale != 0.0f);
    const bool write_tap = (tap_out != nullptr) && (tap_idx >= 0) && (tap_idx < ntaps);
    const int64_t tap_base = write_tap ? ((row * static_cast<int64_t>(ntaps) + tap_idx) * static_cast<int64_t>(hidden)) : 0;

    auto reduce512 = [&](float v) {
        v = mg_cuda::warp_sum(v);
        if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = scratch[0];
            for (int w = 1; w < 16; ++w) tot = __fadd_rn(tot, scratch[w]);
            scratch[0] = tot;
        }
        __syncthreads();
        return scratch[0];
    };

    if (!is_fp16 && ((hidden & 3) == 0) && ((hidden >> 2) <= 2048)) {
        const int h4 = hidden >> 2;
        const uint2* pw4 = reinterpret_cast<const uint2*>(post_w);
        float4* res4 = reinterpret_cast<float4*>(residual + base);
        uint2 r_buf[4];
        float ss_sub = 0.0f;

        if (sk_splits > 1 && sk_part != nullptr) {
            const int64_t stride4 = static_cast<int64_t>(sk_rows) * h4;
            const float4* sp0 = reinterpret_cast<const float4*>(sk_part + base);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + k * 512;
                if (i < h4) {
                    float4 acc = __ldg(sp0 + i);
                    for (int s = 1; s < sk_splits; ++s) {
                        const float4 v = __ldg(sp0 + static_cast<int64_t>(s) * stride4 + i);
                        acc.x = __fadd_rn(acc.x, v.x);
                        acc.y = __fadd_rn(acc.y, v.y);
                        acc.z = __fadd_rn(acc.z, v.z);
                        acc.w = __fadd_rn(acc.w, v.w);
                    }
                    const uint16_t q0 = __bfloat16_as_ushort(__float2bfloat16_rn(acc.x));
                    const uint16_t q1 = __bfloat16_as_ushort(__float2bfloat16_rn(acc.y));
                    const uint16_t q2 = __bfloat16_as_ushort(__float2bfloat16_rn(acc.z));
                    const uint16_t q3 = __bfloat16_as_ushort(__float2bfloat16_rn(acc.w));
                    r_buf[k] = make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                                          static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
                    const float s0 = __bfloat162float(__ushort_as_bfloat16(q0));
                    const float s1 = __bfloat162float(__ushort_as_bfloat16(q1));
                    const float s2 = __bfloat162float(__ushort_as_bfloat16(q2));
                    const float s3 = __bfloat162float(__ushort_as_bfloat16(q3));
                    ss_sub = __fmaf_rn(s0, s0, __fmaf_rn(s1, s1, __fmaf_rn(s2, s2, __fmaf_rn(s3, s3, ss_sub))));
                }
            }
        } else {
            const uint2* sub4 = reinterpret_cast<const uint2*>(sublayer + base);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + k * 512;
                if (i < h4) {
                    const uint2 v = __ldg(sub4 + i);
                    r_buf[k] = v;
                    const float s0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v.x & 0xFFFFu)));
                    const float s1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v.x >> 16)));
                    const float s2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v.y & 0xFFFFu)));
                    const float s3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v.y >> 16)));
                    ss_sub = __fmaf_rn(s0, s0, __fmaf_rn(s1, s1, __fmaf_rn(s2, s2, __fmaf_rn(s3, s3, ss_sub))));
                }
            }
        }
        const float inv_sub = mg_cuda::rms_scale(reduce512(ss_sub), hidden, post_eps);

        float dot_cv = 0.0f;
        float ss_next = 0.0f;
        const float4* cv4 = use_cv ? reinterpret_cast<const float4*>(cvec_dir) : nullptr;
        uint2* tp4 = write_tap ? reinterpret_cast<uint2*>(tap_out + tap_base) : nullptr;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x + k * 512;
            if (i < h4) {
                const uint2 sv = r_buf[k];
                const uint2 pv = __ldg(pw4 + i);
                const float4 rv = res4[i];
                const float s0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(sv.x & 0xFFFFu)));
                const float s1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(sv.x >> 16)));
                const float s2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(sv.y & 0xFFFFu)));
                const float s3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(sv.y >> 16)));
                const float p0 = __fadd_rn(1.0f, __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(pv.x & 0xFFFFu))));
                const float p1 = __fadd_rn(1.0f, __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(pv.x >> 16))));
                const float p2 = __fadd_rn(1.0f, __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(pv.y & 0xFFFFu))));
                const float p3 = __fadd_rn(1.0f, __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(pv.y >> 16))));
                const float u0 = tf_glue::rbf(__fadd_rn(rv.x, tf_glue::rbf(__fmul_rn(__fmul_rn(s0, inv_sub), p0))));
                const float u1 = tf_glue::rbf(__fadd_rn(rv.y, tf_glue::rbf(__fmul_rn(__fmul_rn(s1, inv_sub), p1))));
                const float u2 = tf_glue::rbf(__fadd_rn(rv.z, tf_glue::rbf(__fmul_rn(__fmul_rn(s2, inv_sub), p2))));
                const float u3 = tf_glue::rbf(__fadd_rn(rv.w, tf_glue::rbf(__fmul_rn(__fmul_rn(s3, inv_sub), p3))));
                const uint2 upk = make_uint2(
                    static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(u0))) |
                        (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(u1))) << 16),
                    static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(u2))) |
                        (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(u3))) << 16));
                r_buf[k] = upk;
                if (use_cv) {
                    const float4 c = __ldg(cv4 + i);
                    dot_cv = __fmaf_rn(u0, c.x, __fmaf_rn(u1, c.y, __fmaf_rn(u2, c.z, __fmaf_rn(u3, c.w, dot_cv))));
                } else {
                    res4[i] = make_float4(u0, u1, u2, u3);
                    if (write_tap) tp4[i] = upk;
                    ss_next = __fmaf_rn(u0, u0, __fmaf_rn(u1, u1, __fmaf_rn(u2, u2, __fmaf_rn(u3, u3, ss_next))));
                }
            }
        }
        if (use_cv) {
            const float coeff = __fmul_rn(cvec_scale, reduce512(dot_cv));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + k * 512;
                if (i < h4) {
                    const uint2 upk0 = r_buf[k];
                    const float r0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(upk0.x & 0xFFFFu)));
                    const float r1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(upk0.x >> 16)));
                    const float r2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(upk0.y & 0xFFFFu)));
                    const float r3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(upk0.y >> 16)));
                    const float4 c = __ldg(cv4 + i);
                    const float u0 = tf_glue::rbf(__fsub_rn(r0, __fmul_rn(coeff, c.x)));
                    const float u1 = tf_glue::rbf(__fsub_rn(r1, __fmul_rn(coeff, c.y)));
                    const float u2 = tf_glue::rbf(__fsub_rn(r2, __fmul_rn(coeff, c.z)));
                    const float u3 = tf_glue::rbf(__fsub_rn(r3, __fmul_rn(coeff, c.w)));
                    res4[i] = make_float4(u0, u1, u2, u3);
                    const uint2 upk = make_uint2(
                        static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(u0))) |
                            (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(u1))) << 16),
                        static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(u2))) |
                            (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(u3))) << 16));
                    r_buf[k] = upk;
                    if (write_tap) tp4[i] = upk;
                    ss_next = __fmaf_rn(u0, u0, __fmaf_rn(u1, u1, __fmaf_rn(u2, u2, __fmaf_rn(u3, u3, ss_next))));
                }
            }
        }
        if (next_w != nullptr && next_out != nullptr) {
            const float inv_next = mg_cuda::rms_scale(reduce512(ss_next), hidden, next_eps);
            const uint2* nw4 = reinterpret_cast<const uint2*>(next_w);
            uint2* no4 = reinterpret_cast<uint2*>(next_out + base);
            const float bias = next_centered ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + k * 512;
                if (i < h4) {
                    const uint2 upk = r_buf[k];
                    const float r0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(upk.x & 0xFFFFu)));
                    const float r1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(upk.x >> 16)));
                    const float r2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(upk.y & 0xFFFFu)));
                    const float r3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(upk.y >> 16)));
                    const uint2 nv = __ldg(nw4 + i);
                    const float w0 = __fadd_rn(bias, __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(nv.x & 0xFFFFu))));
                    const float w1 = __fadd_rn(bias, __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(nv.x >> 16))));
                    const float w2 = __fadd_rn(bias, __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(nv.y & 0xFFFFu))));
                    const float w3 = __fadd_rn(bias, __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(nv.y >> 16))));
                    no4[i] = make_uint2(
                        static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(r0, inv_next), w0)))) |
                            (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(r1, inv_next), w1)))) << 16),
                        static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(r2, inv_next), w2)))) |
                            (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(r3, inv_next), w3)))) << 16));
                }
            }
        }
        return;
    }

    float ss_sub = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float sv = mg_cuda::load_f16_or_bf16(sublayer, base + d, is_fp16);
        ss_sub = __fmaf_rn(sv, sv, ss_sub);
    }
    const float inv_sub = mg_cuda::rms_scale(reduce512(ss_sub), hidden, post_eps);
    float dot_cv = 0.0f;
    float ss_next = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float sv = mg_cuda::load_f16_or_bf16(sublayer, base + d, is_fp16);
        const float pw = mg_cuda::norm_weight(post_w, d, 1, is_fp16);
        const float delta = mg_cuda::round_f16_or_bf16(__fmul_rn(__fmul_rn(sv, inv_sub), pw), is_fp16);
        const float updated = mg_cuda::round_f16_or_bf16(__fadd_rn(residual[base + d], delta), is_fp16);
        residual[base + d] = updated;
        if (use_cv) {
            dot_cv = __fmaf_rn(updated, cvec_dir[d], dot_cv);
        } else {
            if (write_tap) tap_out[tap_base + d] = mg_cuda::store_f16_or_bf16(updated, is_fp16);
            ss_next = __fmaf_rn(updated, updated, ss_next);
        }
    }
    if (use_cv) {
        const float coeff = __fmul_rn(cvec_scale, reduce512(dot_cv));
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            const float updated = mg_cuda::round_f16_or_bf16(__fsub_rn(residual[base + d], __fmul_rn(coeff, cvec_dir[d])), is_fp16);
            residual[base + d] = updated;
            if (write_tap) tap_out[tap_base + d] = mg_cuda::store_f16_or_bf16(updated, is_fp16);
            ss_next = __fmaf_rn(updated, updated, ss_next);
        }
    }
    if (next_w != nullptr && next_out != nullptr) {
        const float inv_next = mg_cuda::rms_scale(reduce512(ss_next), hidden, next_eps);
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            const float w = mg_cuda::norm_weight(next_w, d, next_centered, is_fp16);
            next_out[base + d] = mg_cuda::store_f16_or_bf16(__fmul_rn(__fmul_rn(residual[base + d], inv_next), w), is_fp16);
        }
    }
}

}  // namespace mg_cuda

// 512-thread fused Split-K reduce + post-norm + residual + opt-in cvec + tap + next norm (0-spill).
extern "C" __global__ void __launch_bounds__(512)
tf_mg_post_norm_residual_fused(float* __restrict__ residual, const uint16_t* __restrict__ sublayer,
                               const uint16_t* __restrict__ post_w, const float* __restrict__ cvec_dir,
                               float cvec_scale, uint16_t* __restrict__ tap_out, int ntaps, int tap_idx,
                               const uint16_t* __restrict__ next_w, uint16_t* __restrict__ next_out,
                               int hidden, float post_eps, float next_eps, int next_centered, int is_fp16,
                               const float* __restrict__ sk_part, int sk_splits, int sk_rows) {
    mg_cuda::post_norm_residual_body(residual, sublayer, post_w, cvec_dir, cvec_scale, tap_out, ntaps, tap_idx,
                                     next_w, next_out, hidden, post_eps, next_eps, next_centered, is_fp16,
                                     sk_part, sk_splits, sk_rows);
}

// Tree-mode NeoX RoPE + KV write: RoPE uses rope_pos[row] while K/V writes to contiguous slot (kv_base + row).
extern "C" __global__ void __launch_bounds__(64)
tf_mg_rope_neox_kv_write_tree(uint16_t* __restrict__ q_io, const uint16_t* __restrict__ k_in,
                              const uint16_t* __restrict__ v_in, uint16_t* __restrict__ k_cache,
                              uint16_t* __restrict__ v_cache, const int64_t* __restrict__ rope_pos,
                              const int64_t* __restrict__ kv_base_dev, const double* __restrict__ inv_freq,
                              int q_heads, int kv_heads, int head_dim, int64_t kv_slots, int ring_window,
                              float qk_scale, float eps, int is_fp16) {
    __shared__ float s_warp[2];
    const int head_idx = static_cast<int>(blockIdx.x);
    const int64_t row = blockIdx.y;
    const int p = threadIdx.x;
    const int half = head_dim >> 1;
    if (head_idx >= q_heads + kv_heads || p >= half) return;

    const int64_t pos = rope_pos[row];
    const int64_t kv_pos = kv_base_dev[0] + row;
    if (pos < 0 || kv_pos < 0 || kv_slots <= 0) return;
    const int64_t slot = ring_window > 0 ? (kv_pos % kv_slots) : kv_pos;
    if (slot < 0 || slot >= kv_slots) return;

    const bool is_q = (head_idx < q_heads);
    const int h = is_q ? head_idx : (head_idx - q_heads);
    const int64_t src_off = (row * static_cast<int64_t>(is_q ? q_heads : kv_heads) + h) * head_dim;
    const uint16_t* src = is_q ? q_io : k_in;

    const float a0 = mg_cuda::load_f16_or_bf16(src, src_off + p, is_fp16);
    const float a1 = mg_cuda::load_f16_or_bf16(src, src_off + p + half, is_fp16);
    float ss = __fmaf_rn(a0, a0, __fmul_rn(a1, a1));
    ss = mg_cuda::warp_sum(ss);
    if ((p & 31) == 0) s_warp[p >> 5] = ss;
    __syncthreads();
    const float total_ss = (half > 32) ? __fadd_rn(s_warp[0], s_warp[1]) : s_warp[0];

    const float mult = is_q ? __fmul_rn(mg_cuda::rms_scale(total_ss, head_dim, eps), qk_scale)
                            : mg_cuda::rms_scale(total_ss, head_dim, eps);
    const float x0 = mg_cuda::round_f16_or_bf16(__fmul_rn(a0, mult), is_fp16);
    const float x1 = mg_cuda::round_f16_or_bf16(__fmul_rn(a1, mult), is_fp16);

    float y0 = x0;
    float y1 = x1;
    if (inv_freq != nullptr) {
        constexpr double kInvTwoPi = 0.15915494309189533577;
        constexpr double kTwoPi = 6.28318530717958647692;
        const double ang = static_cast<double>(pos) * __ldg(inv_freq + p);
        const double red = ang - rint(ang * kInvTwoPi) * kTwoPi;
        float s_ang, c_ang;
        __sincosf(static_cast<float>(red), &s_ang, &c_ang);
        y0 = __fsub_rn(__fmul_rn(x0, c_ang), __fmul_rn(x1, s_ang));
        y1 = __fadd_rn(__fmul_rn(x0, s_ang), __fmul_rn(x1, c_ang));
    }

    if (is_q) {
        q_io[src_off + p] = mg_cuda::store_f16_or_bf16(y0, is_fp16);
        q_io[src_off + p + half] = mg_cuda::store_f16_or_bf16(y1, is_fp16);
    } else {
        const int64_t dst_off = (slot * static_cast<int64_t>(kv_heads) + h) * head_dim;
        k_cache[dst_off + p] = mg_cuda::store_f16_or_bf16(y0, is_fp16);
        k_cache[dst_off + p + half] = mg_cuda::store_f16_or_bf16(y1, is_fp16);
        v_cache[dst_off + p] = v_in[src_off + p];
        v_cache[dst_off + p + half] = v_in[src_off + p + half];
    }
}

struct KvLayerDesc {
    uint64_t k_off;
    uint64_t v_off;
    int64_t kv_slots;
    int32_t ring_window;
    int32_t pad;
};

// In-place compaction across all 52 target KV layers: moves kept tree path slots [base + path[i]] -> [base + i].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_kv_compact_path(uint8_t* __restrict__ stream_base, const KvLayerDesc* __restrict__ layers,
                      int64_t kv_base, uint64_t path_nibbles, int kept_len, int kv_elems) {
    const int li = static_cast<int>(blockIdx.x);
    const KvLayerDesc desc = layers[li];
    const int stride_u2 = kv_elems >> 2;
    uint2* k_ptr = reinterpret_cast<uint2*>(stream_base + desc.k_off);
    uint2* v_ptr = reinterpret_cast<uint2*>(stream_base + desc.v_off);
    for (int i = 1; i < kept_len; ++i) {
        const int src = static_cast<int>((path_nibbles >> (i * 4)) & 0xFULL);
        if (src == i) continue;
        const int64_t s_pos = kv_base + src;
        const int64_t d_pos = kv_base + i;
        const int64_t s_slot = (desc.ring_window > 0) ? (s_pos % desc.kv_slots) : s_pos;
        const int64_t d_slot = (desc.ring_window > 0) ? (d_pos % desc.kv_slots) : d_pos;
        for (int c = threadIdx.x; c < stride_u2; c += 256) {
            k_ptr[d_slot * stride_u2 + c] = k_ptr[s_slot * stride_u2 + c];
            v_ptr[d_slot * stride_u2 + c] = v_ptr[s_slot * stride_u2 + c];
        }
    }
}
