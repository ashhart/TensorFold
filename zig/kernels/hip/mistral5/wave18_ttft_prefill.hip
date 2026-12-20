// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 18C exact-row small-N prefill TTFT kernels (<25-30ms TTFT).
#include "exl3_common.hpp"

namespace {

__device__ __forceinline__ float w18_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float w18_grp8_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    return fmaxf(v, __shfl_xor(v, 4, 32));
}

__device__ __forceinline__ uint32_t w18_pack_fp8_4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f); b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f); d = fminf(fmaxf(d, -448.0f), 448.0f);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false), true);
}

__device__ __forceinline__ uint32_t w18_pack_i8_4(float a, float b, float c, float d, float inv) {
    const int q0 = __float2int_rn(a * inv), q1 = __float2int_rn(b * inv);
    const int q2 = __float2int_rn(c * inv), q3 = __float2int_rn(d * inv);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

__device__ __forceinline__ void w18_conv1d_silu_exact(
    const uint16_t* x, uint16_t* st_base, const uint16_t* w, uint16_t* out,
    int c, int C, int actual_rows) {
    uint16_t* st = st_base + static_cast<int64_t>(c) * 3;
    const uint16_t* wc = w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_to_f32(wc[0]), w1 = bf16_to_f32(wc[1]);
    const float w2 = bf16_to_f32(wc[2]), w3 = bf16_to_f32(wc[3]);
    float h0 = bf16_to_f32(st[0]), h1 = bf16_to_f32(st[1]), h2 = bf16_to_f32(st[2]);
    for (int r = 0; r < actual_rows; ++r) {
        const int64_t idx = static_cast<int64_t>(r) * C + c;
        const float xr = bf16_to_f32(x[idx]);
        const float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xr * w3)));
        out[idx] = f32_to_bf16_rn(silu_f32(acc));
        h0 = h1; h1 = h2; h2 = xr;
    }
    st[0] = f32_to_bf16_rn(h0);
    st[1] = f32_to_bf16_rn(h1);
    st[2] = f32_to_bf16_rn(h2);
}

__device__ __forceinline__ void w18_gdp_norm128_w32(
    const uint16_t* __restrict__ src, float* dst, float extra_scale, int lane) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
    const float x0 = bf16_to_f32(raw.x & 0xffffu), x1 = bf16_to_f32(raw.x >> 16);
    const float x2 = bf16_to_f32(raw.y & 0xffffu), x3 = bf16_to_f32(raw.y >> 16);
    const float sq = wave_reduce_sum(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
    const float inv = rsqrtf(sq + 1e-6f) * extra_scale;
    *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
    lds_fence();
}

}  // namespace

extern "C" {

// Exact-row indirect FP8 KV + DSA indexer K writer for bucketed small-N prefill HIP graphs (d_meta[3] = actual_rows).
__global__ void __launch_bounds__(256) tf_ml5_w18_kv_write_fp8_rows_exact(
    const uint16_t* __restrict__ k_in, const uint16_t* __restrict__ v_in, const uint16_t* __restrict__ k_idx_in,
    uint8_t* __restrict__ k_cache, float* __restrict__ k_scale, uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scale, uint8_t* __restrict__ k_idx_cache, float* __restrict__ k_idx_scale,
    const int32_t* __restrict__ d_meta, int32_t max_rows, int32_t head_dim, int32_t idx_dim) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t act = (d_meta != nullptr && d_meta[3] > 0) ? min(max_rows, d_meta[3]) : max_rows;
    if (r >= act) return;
    const int32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t row = r;
    const int64_t pos = static_cast<int64_t>(d_meta[1]) + row;
    const bool do_idx = (k_idx_in != nullptr && k_idx_cache != nullptr && k_idx_scale != nullptr);
    const float kv = (tid < head_dim) ? bf16_to_f32(k_in[row * head_dim + tid]) : 0.0f;
    const float vv = (tid < head_dim) ? bf16_to_f32(v_in[row * head_dim + tid]) : 0.0f;
    const float iv = (do_idx && tid < idx_dim) ? bf16_to_f32(k_idx_in[row * idx_dim + tid]) : 0.0f;

    __shared__ float sk[8], sv[8], si[8];
    const float wk = w18_wave_max(fabsf(kv));
    const float wv = w18_wave_max(fabsf(vv));
    const float wi = w18_wave_max(fabsf(iv));
    if (lane == 0) { sk[warp] = wk; sv[warp] = wv; si[warp] = wi; }
    __syncthreads();

    float amk = sk[0], amv = sv[0], ami = si[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        amk = fmaxf(amk, sk[w]);
        amv = fmaxf(amv, sv[w]);
        ami = fmaxf(ami, si[w]);
    }
    const float ks = (amk > 0.0f) ? (amk / 448.0f) : 1.0f;
    const float vs = (amv > 0.0f) ? (amv / 448.0f) : 1.0f;
    const float is = (ami > 0.0f) ? (ami / 448.0f) : 1.0f;
    if (tid == 0) {
        k_scale[pos] = ks;
        v_scale[pos] = vs;
        if (do_idx) k_idx_scale[pos] = is;
    }
    if (tid < head_dim) {
        k_cache[pos * head_dim + tid] = f32_to_fp8_e4m3(fminf(fmaxf(kv / ks, -448.0f), 448.0f));
        v_cache[pos * head_dim + tid] = f32_to_fp8_e4m3(fminf(fmaxf(vv / vs, -448.0f), 448.0f));
    }
    if (do_idx && tid < idx_dim) {
        k_idx_cache[pos * idx_dim + tid] = f32_to_fp8_e4m3(fminf(fmaxf(iv / is, -448.0f), 448.0f));
    }
}

// Exact-row fused Q/K/V depthwise conv1d+SiLU updating recurrent state strictly at d_meta[3] = actual_rows.
__global__ void __launch_bounds__(256) tf_ml5_w18_gdp_conv1d_silu_ind_qkv(
    const uint16_t* __restrict__ q_in, uint16_t* __restrict__ q_st, const uint16_t* __restrict__ q_w,
    uint16_t* __restrict__ q_out, int32_t q_dim,
    const uint16_t* __restrict__ k_in, uint16_t* __restrict__ k_st, const uint16_t* __restrict__ k_w,
    uint16_t* __restrict__ k_out, int32_t k_dim,
    const uint16_t* __restrict__ v_in, uint16_t* __restrict__ v_st, const uint16_t* __restrict__ v_w,
    uint16_t* __restrict__ v_out, int32_t v_dim,
    const int32_t* __restrict__ d_meta, int32_t max_rows) {
    const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int kofs = q_dim + k_dim, total = kofs + v_dim;
    if (gid >= total) return;
    const int act = (d_meta != nullptr && d_meta[3] > 0) ? min(max_rows, d_meta[3]) : max_rows;
    if (act <= 0) return;
    if (gid < q_dim) w18_conv1d_silu_exact(q_in, q_st, q_w, q_out, gid, q_dim, act);
    else if (gid < kofs) w18_conv1d_silu_exact(k_in, k_st, k_w, k_out, gid - q_dim, k_dim, act);
    else w18_conv1d_silu_exact(v_in, v_st, v_w, v_out, gid - kofs, v_dim, act);
}

// Exact-row single-Wave32 zero-barrier GDP-3 prefill recurrence updating s_mat strictly at d_meta[3] = actual_rows.
__global__ void __launch_bounds__(32) tf_ml5_w18_gdp_prefill_wave32_ind(
    float* __restrict__ s_mat, const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const float* __restrict__ g, const uint16_t* __restrict__ beta_logit,
    uint16_t* __restrict__ out, const int32_t* __restrict__ d_meta, int32_t max_rows, int32_t n_heads) {
    const int hd = static_cast<int>(blockIdx.x), vt = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x), dvl = lane & 3, dkp = lane >> 2;
    const int dv = vt * 4 + dvl, dk0 = dkp * 16;
    if (hd >= n_heads || vt >= 16) return;
    const int32_t act = (d_meta != nullptr && d_meta[3] > 0) ? min(max_rows, d_meta[3]) : max_rows;
    if (act <= 0) return;
    __shared__ __align__(16) float sh_vec[128];
    float* S = s_mat + static_cast<int64_t>(hd) * (128 * 64);
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = S[static_cast<int64_t>(dk0 + j) * 64 + dv];
    for (int32_t r = 0; r < act; ++r) {
        const int64_t rh = static_cast<int64_t>(r) * n_heads + hd;
        const uint16_t* q_ptr = q + rh * 128;
        const uint16_t* k_base = k + rh * 384;
        const uint16_t* v_base = v + rh * 192;
        const uint16_t* beta_base = beta_logit + rh * 3;
        const float decay = expf(g[rh]);
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] *= decay;
        for (int u = 0; u < 3; ++u) {
            w18_gdp_norm128_w32(k_base + u * 128, sh_vec, 1.0f, lane);
            const float4 k0 = *reinterpret_cast<const float4*>(sh_vec + dk0);
            const float4 k1 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 4);
            const float4 k2 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 8);
            const float4 k3 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 12);
            const float kv[16] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w,
                                  k2.x, k2.y, k2.z, k2.w, k3.x, k3.y, k3.z, k3.w};
            float pred = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) pred = fmaf(s_reg[j], kv[j], pred);
            pred += __shfl_xor(pred, 4, 32);
            pred += __shfl_xor(pred, 8, 32);
            pred += __shfl_xor(pred, 16, 32);
            const float delta = sigmoid_f32(bf16_to_f32(beta_base[u])) * (bf16_to_f32(v_base[u * 64 + dv]) - pred);
#pragma unroll
            for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(delta, kv[j], s_reg[j]);
        }
        w18_gdp_norm128_w32(q_ptr, sh_vec, kHadScale, lane);
        const float4 q0 = *reinterpret_cast<const float4*>(sh_vec + dk0);
        const float4 q1 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 4);
        const float4 q2 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 8);
        const float4 q3 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 12);
        const float qv[16] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w,
                              q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) acc = fmaf(s_reg[j], qv[j], acc);
        acc += __shfl_xor(acc, 4, 32);
        acc += __shfl_xor(acc, 8, 32);
        acc += __shfl_xor(acc, 16, 32);
        if (dkp == 0) out[rh * 64 + dv] = f32_to_bf16_rn(acc);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) S[static_cast<int64_t>(dk0 + j) * 64 + dv] = s_reg[j];
}

// Fused last-row wide-residual read + RMSNorm + mtp_last_norm + FP8/INT8 quant for 1-row lm_head.
__global__ void __launch_bounds__(256) tf_ml5_w18_wide_read_norm_last_ind(
    const float* __restrict__ streams, const uint16_t* __restrict__ read_logit,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ mtp_last_norm, uint8_t* __restrict__ q_out, float* __restrict__ q_sc,
    const int32_t* __restrict__ d_meta, int32_t q_mode, int32_t max_rows, int32_t nres, int32_t dim, float eps) {
    if (blockIdx.x != 0 || nres <= 0 || nres > 8 || (dim & 31) != 0 || dim > 4096) return;
    const int32_t act = (d_meta != nullptr && d_meta[3] > 0) ? min(max_rows, d_meta[3]) : max_rows;
    if (act <= 0) return;
    const int32_t last_r = act - 1;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float wred[8];
    float fac[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) fac[s] = (s < nres) ? sigmoid_f32(bf16_to_f32(read_logit[s])) : 0.0f;
    const float* sbase = streams + static_cast<int64_t>(last_r) * nres * dim;
    float4 mix[4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int base = (g * 256 + tid) * 4;
        mix[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (base < dim) {
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            for (int s = 0; s < nres; ++s) {
                const float4 sv = *reinterpret_cast<const float4*>(sbase + static_cast<int64_t>(s) * dim + base);
                const float rf = fac[s];
                ax = fmaf(rf, sv.x, ax); ay = fmaf(rf, sv.y, ay);
                az = fmaf(rf, sv.z, az); aw = fmaf(rf, sv.w, aw);
            }
            const float r0 = bf16r(ax), r1 = bf16r(ay), r2 = bf16r(az), r3 = bf16r(aw);
            mix[g] = make_float4(r0, r1, r2, r3);
            sum_sq += (r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3);
        }
    }
    sum_sq = wave_reduce_sum(sum_sq);
    if (lane == 0) wred[warp] = sum_sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += wred[w];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    float4 nv[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int base = (g * 256 + tid) * 4;
        nv[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (base < dim) {
            const uint2 nw = *reinterpret_cast<const uint2*>(norm_w + base);
            nv[g] = make_float4(bf16r(mix[g].x * inv * bf16_to_f32(nw.x & 0xffffu)),
                                bf16r(mix[g].y * inv * bf16_to_f32(nw.x >> 16)),
                                bf16r(mix[g].z * inv * bf16_to_f32(nw.y & 0xffffu)),
                                bf16r(mix[g].w * inv * bf16_to_f32(nw.y >> 16)));
            const uint32_t o0 = f32_to_bf16_rn(nv[g].x) | (static_cast<uint32_t>(f32_to_bf16_rn(nv[g].y)) << 16);
            const uint32_t o1 = f32_to_bf16_rn(nv[g].z) | (static_cast<uint32_t>(f32_to_bf16_rn(nv[g].w)) << 16);
            const uint2 packed = make_uint2(o0, o1);
            if (out_bf16 != nullptr) *reinterpret_cast<uint2*>(out_bf16 + base) = packed;
            if (mtp_last_norm != nullptr) *reinterpret_cast<uint2*>(mtp_last_norm + base) = packed;
        }
    }
    if (q_out == nullptr || q_sc == nullptr || q_mode == 0) return;
    if (q_mode == 1) {
        float amax = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int base = (g * 256 + tid) * 4;
            if (base < dim) {
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv[g].x), fabsf(nv[g].y)), fmaxf(fabsf(nv[g].z), fabsf(nv[g].w))));
            }
        }
        amax = w18_wave_max(amax);
        __syncthreads();
        if (lane == 0) wred[warp] = amax;
        __syncthreads();
        float atot = wred[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) atot = fmaxf(atot, wred[w]);
        const float sc = (atot > 0.0f) ? (atot * (1.0f / 448.0f)) : 0.0f;
        const float qinv = (atot > 0.0f) ? (448.0f / atot) : 0.0f;
        if (tid == 0) q_sc[0] = sc;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int base = (g * 256 + tid) * 4;
            if (base < dim) {
                *reinterpret_cast<uint32_t*>(q_out + base) =
                    w18_pack_fp8_4(nv[g].x * qinv, nv[g].y * qinv, nv[g].z * qinv, nv[g].w * qinv);
            }
        }
    } else if (q_mode == 2) {
        const int sub = tid & 7;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int base = (g * 256 + tid) * 4;
            if (base < dim) {
                const float amax = w18_grp8_max(
                    fmaxf(fmaxf(fabsf(nv[g].x), fabsf(nv[g].y)), fmaxf(fabsf(nv[g].z), fabsf(nv[g].w))));
                const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                *reinterpret_cast<uint32_t*>(q_out + base) = w18_pack_i8_4(nv[g].x, nv[g].y, nv[g].z, nv[g].w, qinv);
                if (sub == 0) q_sc[g * 32 + (tid >> 3)] = sc;
            }
        }
    }
}

}  // extern "C"
