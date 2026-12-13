#pragma once

// Helpers for fused small-M EXL3 mm16_rot + GDN conv + a/b + plan1(_f16) state update matching recurrence/gdn_conv_plan1.hpp and gdn_state_f16.hpp.

#include "decode/plan.hpp"
#include "exl3/exl3_m24_common.hpp"

namespace tf_exl3 {


struct Exl3MmGdnArgs {
    const void* x;           // [M, K] input (1=f16, 2=bf16)
    const __half* suh[2];    // [0]=qkv, [1]=z
    const uint32_t* T[2];    // [0]=qkv, [1]=z
    long long stride_k[2];
    long long stride_nb[2];
    const __half* svh[2];
    void* y_z;               // [M, N[1]] output z in y_kind
    float* z_sk;             // Split-K partials [SK, M, nb_total * 128]
    unsigned int* flags;     // [nb_total + 2 * M * value_heads] zero-init arrival counters
    const float* conv_weight;
    const float* qw;
    const float* kw_w;
    const void* wa;          // [value_heads, K] fp16
    const void* wb;          // [value_heads, K] fp16
    const float* a_log;
    const float* dt_bias;
    float* qkv_norm;         // [M, ch] scratch
    float* gb_buf;           // [M, value_heads, 2] scratch
    float* y_gdn;            // [M, value_heads, 128] fp32 output
    PlanArgs plan;
    int N[2];
    int nb0;                 // N[0] / 128
    int nb_total;            // (N[0] + N[1]) / 128
    int x_kind;
    int y_kind;
    int M;
    int K;
    int SK;
    int layer;
    int kernel;
    int key_heads;
    int value_heads;
    float qk_eps;
};

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ float mm_gdn_bf16_up(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float mm_gdn_round_kind(float v, int kind) {
    if (kind == 1) return __half2float(__float2half_rn(v));
    if (kind == 2) {
        if (v != v) return __uint_as_float(0x7fc00000u);
        const uint32_t u = __float_as_uint(v);
        return __uint_as_float(((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16) << 16);
    }
    return v;
}

__device__ __forceinline__ float mm_gdn_lane0_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor(x, mask, 32);
    return __shfl(x, 0, 32);
}

__device__ __forceinline__ float mm_gdn_half_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float mm_gdn_clamp_f16(float x) {
    return fminf(fmaxf(x, -65504.f), 65504.f);
}

__device__ __forceinline__ tf::exl3::u32x4 mm_gdn_f16_raw_load8_nt(const uint16_t* row_ptr, int hlane) {
    return __builtin_nontemporal_load(tf::exl3::gl(reinterpret_cast<const tf::exl3::u32x4*>(row_ptr + 8 * hlane)));
}

__device__ __forceinline__ void mm_gdn_f16_unpack8(tf::exl3::u32x4 raw, float (&s)[8]) {
    const uint32_t w0 = raw[0], w1 = raw[1], w2 = raw[2], w3 = raw[3];
    const float2 a = __half22float2(__builtin_bit_cast(__half2, w0));
    const float2 b = __half22float2(__builtin_bit_cast(__half2, w1));
    const float2 c = __half22float2(__builtin_bit_cast(__half2, w2));
    const float2 d = __half22float2(__builtin_bit_cast(__half2, w3));
    s[0] = a.x; s[1] = a.y; s[2] = b.x; s[3] = b.y;
    s[4] = c.x; s[5] = c.y; s[6] = d.x; s[7] = d.y;
}

__device__ __forceinline__ void mm_gdn_f16_store8_nt(uint16_t* row_ptr, int hlane, const float (&s)[8]) {
    float s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
    float s4 = s[4], s5 = s[5], s6 = s[6], s7 = s[7];
#ifdef __HIP_DEVICE_COMPILE__
    asm("" : "+v"(s0), "+v"(s1), "+v"(s2), "+v"(s3), "+v"(s4), "+v"(s5), "+v"(s6), "+v"(s7));
#endif
    tf::exl3::u32x4 raw;
    raw[0] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(mm_gdn_clamp_f16(s0), mm_gdn_clamp_f16(s1))));
    raw[1] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(mm_gdn_clamp_f16(s2), mm_gdn_clamp_f16(s3))));
    raw[2] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(mm_gdn_clamp_f16(s4), mm_gdn_clamp_f16(s5))));
    raw[3] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(mm_gdn_clamp_f16(s6), mm_gdn_clamp_f16(s7))));
    __attribute__((address_space(1))) tf::exl3::u32x4* g =
        (__attribute__((address_space(1))) tf::exl3::u32x4*)(row_ptr + 8 * hlane);
    __builtin_nontemporal_store(raw, g);
}

__device__ __forceinline__ void mm_gdn_f16_step8(
    float (&s)[8], const float4 k0, const float4 k1, float decay, float step_beta, float value) {
    s[0] = s[0] * decay; s[1] = s[1] * decay; s[2] = s[2] * decay; s[3] = s[3] * decay;
    s[4] = s[4] * decay; s[5] = s[5] * decay; s[6] = s[6] * decay; s[7] = s[7] * decay;
    float rem = 0.f;
    rem = rem + s[0] * k0.x; rem = rem + s[1] * k0.y; rem = rem + s[2] * k0.z; rem = rem + s[3] * k0.w;
    rem = rem + s[4] * k1.x; rem = rem + s[5] * k1.y; rem = rem + s[6] * k1.z; rem = rem + s[7] * k1.w;
    const float delta = (value - mm_gdn_half_sum(rem)) * step_beta;
    s[0] = s[0] + k0.x * delta; s[1] = s[1] + k0.y * delta; s[2] = s[2] + k0.z * delta; s[3] = s[3] + k0.w * delta;
    s[4] = s[4] + k1.x * delta; s[5] = s[5] + k1.y * delta; s[6] = s[6] + k1.z * delta; s[7] = s[7] + k1.w * delta;
}

__device__ __forceinline__ float mm_gdn_f16_readout8(const float (&s)[8], const float4 q0, const float4 q1) {
    float ro = 0.f;
    ro = ro + s[0] * q0.x; ro = ro + s[1] * q0.y; ro = ro + s[2] * q0.z; ro = ro + s[3] * q0.w;
    ro = ro + s[4] * q1.x; ro = ro + s[5] * q1.y; ro = ro + s[6] * q1.z; ro = ro + s[7] * q1.w;
    return mm_gdn_half_sum(ro);
}

__device__ __forceinline__ void mm_gdn_ab_dot_128t(
    const Exl3MmGdnArgs& a, int slot, int hv, int lt, int lw, int lane, float* sh_a, float* sh_b) {
    const long long row0 = a.plan.first[slot];
    const int K = a.K, kv = K >> 3;
    const __attribute__((address_space(1))) tf::exl3::u32x4* wa_g =
        tf::exl3::gl(reinterpret_cast<const tf::exl3::u32x4*>(static_cast<const __half*>(a.wa) + static_cast<long long>(hv) * K));
    const __attribute__((address_space(1))) tf::exl3::u32x4* wb_g =
        tf::exl3::gl(reinterpret_cast<const tf::exl3::u32x4*>(static_cast<const __half*>(a.wb) + static_cast<long long>(hv) * K));
    const __attribute__((address_space(1))) tf::exl3::u32x4* x_g = tf::exl3::gl(reinterpret_cast<const tf::exl3::u32x4*>(a.x)) + row0 * kv;
    float aa = 0.f, ab = 0.f;
    for (int iv = lt; iv < kv; iv += 128) {
        const tf::exl3::u32x4 va = wa_g[iv], vb = wb_g[iv], vx = x_g[iv];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ua = va[j], ub = vb[j], ux = vx[j];
            const __half2 ha = __builtin_bit_cast(__half2, ua);
            const __half2 hb = __builtin_bit_cast(__half2, ub);
            float fx0, fx1;
            if (a.x_kind == 2) { fx0 = mm_gdn_bf16_up(ux & 0xffffu); fx1 = mm_gdn_bf16_up(ux >> 16); }
            else { const __half2 hx = __builtin_bit_cast(__half2, ux); fx0 = __low2float(hx); fx1 = __high2float(hx); }
            aa = fmaf(fx1, __high2float(ha), fmaf(fx0, __low2float(ha), aa));
            ab = fmaf(fx1, __high2float(hb), fmaf(fx0, __low2float(hb), ab));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        aa += __shfl_xor(aa, off, 32);
        ab += __shfl_xor(ab, off, 32);
    }
    if (lane == 0) { sh_a[lw] = aa; sh_b[lw] = ab; }
}

__device__ __forceinline__ void mm_gdn_write_gb(
    const Exl3MmGdnArgs& a, int slot, int hv, const float* sh_a, const float* sh_b) {
    const float a_val = mm_gdn_round_kind((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3]), a.x_kind);
    const float b_val = mm_gdn_round_kind((sh_b[0] + sh_b[1]) + (sh_b[2] + sh_b[3]), a.x_kind);
    const float step_beta = 1.f / (1.f + expf(-b_val));
    const float xg = a_val + a.dt_bias[hv];
    const float soft = xg > 20.f ? xg : log1pf(expf(xg));
    const float decay = expf(-expf(a.a_log[hv]) * soft);
    const long long gi = (static_cast<long long>(slot) * a.value_heads + hv) * 2;
    a.gb_buf[gi] = decay; a.gb_buf[gi + 1] = step_beta;
}

__device__ __forceinline__ void mm_gdn_conv_ch(
    const Exl3MmGdnArgs& a, float* __restrict__ conv_state, int ch, int c, float smp, float& out_silu) {
    const float* taps = a.conv_weight + static_cast<long long>(c) * a.kernel;
    float cacc = 0.f;
    if (a.kernel == 4) {
        const float4 w = *reinterpret_cast<const float4*>(taps);
        const float h0 = conv_state[0LL * ch + c], h1 = conv_state[1LL * ch + c], h2 = conv_state[2LL * ch + c];
        conv_state[0LL * ch + c] = h1; conv_state[1LL * ch + c] = h2; conv_state[2LL * ch + c] = smp;
        cacc = h0 * w.x; cacc += h1 * w.y; cacc += h2 * w.z; cacc += smp * w.w;
    } else {
        const int kept = a.kernel - 1;
        for (int tap = 0; tap < kept; ++tap) {
            const float h = conv_state[static_cast<long long>(tap) * ch + c];
            cacc += h * taps[tap];
            if (tap > 0) conv_state[static_cast<long long>(tap - 1) * ch + c] = h;
        }
        cacc += smp * taps[kept];
        if (kept > 0) conv_state[static_cast<long long>(kept - 1) * ch + c] = smp;
    }
    out_silu = cacc / (1.f + expf(-cacc));
}

template <bool F16_STATE>
__device__ __forceinline__ void mm_gdn_run_half(
    const Exl3MmGdnArgs& a, int slot, int hv, int half_idx,
    float* __restrict__ q_sh, float* __restrict__ k_sh, float* __restrict__ v_sh) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (a.plan.count[slot] == 0) return;
    const long long row0 = a.plan.first[slot];
    const auto* desc = plan_desc(a.plan, slot);
    void* __restrict__ gdn_state_raw = reinterpret_cast<void*>(desc[plan_second(a.layer)]);
    const int hk = hv / (a.value_heads / a.key_heads);
    const int kw = a.key_heads * 128, ch = 2 * kw + a.value_heads * 128;
    const long long nr_base = static_cast<long long>(slot) * ch;
    const int row_off = half_idx * 64;

    tf::exl3::u32x4 f16_raw[4];
    float f32_s[8][4];
    if constexpr (!F16_STATE) {
        const float* __restrict__ gdn_state = reinterpret_cast<const float*>(gdn_state_raw);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const size_t sr = (static_cast<size_t>(hv) * 128 + row_off + p * 8 + wave) * 128;
            const __attribute__((address_space(1))) float* gs = tf::exl3::gl(gdn_state + sr);
#pragma unroll
            for (int i = 0; i < 4; ++i) f32_s[p][i] = __builtin_nontemporal_load(gs + lane + i * 32);
        }
    }

    if (tid < 128) q_sh[tid] = a.qkv_norm[nr_base + hk * 128 + tid];
    else k_sh[tid - 128] = a.qkv_norm[nr_base + kw + hk * 128 + (tid - 128)];
    if (tid < 64) v_sh[tid] = a.qkv_norm[nr_base + 2 * kw + hv * 128 + row_off + tid];

    const long long gb_i = (static_cast<long long>(slot) * a.value_heads + hv) * 2;
    const float decay = a.gb_buf[gb_i], step_beta = a.gb_buf[gb_i + 1];

    if constexpr (F16_STATE) {
        const uint16_t* __restrict__ st16 = reinterpret_cast<const uint16_t*>(gdn_state_raw);
        const int hlane = lane & 15, hlocal = wave * 2 + (lane >> 4);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const size_t sr = (static_cast<size_t>(hv) * 128 + row_off + hlocal * 4 + r) * 128;
            f16_raw[r] = mm_gdn_f16_raw_load8_nt(st16 + sr, hlane);
        }
    }
    __syncthreads();

    const size_t step = static_cast<size_t>(row0) * a.value_heads + hv;
    if constexpr (F16_STATE) {
        uint16_t* __restrict__ st16 = reinterpret_cast<uint16_t*>(gdn_state_raw);
        const int hlane = lane & 15, hlocal = wave * 2 + (lane >> 4);
        const float4 k0 = *reinterpret_cast<const float4*>(&k_sh[8 * hlane]);
        const float4 k1 = *reinterpret_cast<const float4*>(&k_sh[8 * hlane + 4]);
        const float4 q0 = *reinterpret_cast<const float4*>(&q_sh[8 * hlane]);
        const float4 q1 = *reinterpret_cast<const float4*>(&q_sh[8 * hlane + 4]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int lr = hlocal * 4 + r, row = row_off + lr;
            const size_t sr = (static_cast<size_t>(hv) * 128 + row) * 128;
            float s[8];
            mm_gdn_f16_unpack8(f16_raw[r], s);
            mm_gdn_f16_step8(s, k0, k1, decay, step_beta, v_sh[lr]);
            mm_gdn_f16_store8_nt(st16 + sr, hlane, s);
            const float ro = mm_gdn_f16_readout8(s, q0, q1);
            if (hlane == 0) a.y_gdn[step * 128 + row] = ro;
        }
        return;
    }

    float* __restrict__ gdn_state = reinterpret_cast<float*>(gdn_state_raw);
    float qv[4], kv_r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { kv_r[i] = k_sh[lane + i * 32]; qv[i] = q_sh[lane + i * 32]; }
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int cur = p, local_r = p * 8 + wave, row = row_off + local_r;
        const size_t state_row = (static_cast<size_t>(hv) * 128 + row) * 128;
        __attribute__((address_space(1))) float* gstate =
            (__attribute__((address_space(1))) float*)(gdn_state + state_row);
        float remembered = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f32_s[cur][i] = f32_s[cur][i] * decay;
            remembered = remembered + f32_s[cur][i] * kv_r[i];
        }
        const float delta = (v_sh[local_r] - mm_gdn_lane0_sum(remembered)) * step_beta;
        float readout = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f32_s[cur][i] = f32_s[cur][i] + kv_r[i] * delta;
            __builtin_nontemporal_store(f32_s[cur][i], gstate + lane + i * 32);
            readout = readout + f32_s[cur][i] * qv[i];
        }
        readout = mm_gdn_lane0_sum(readout);
        if (lane == 0) a.y_gdn[step * 128 + row] = readout;
    }
}

__device__ __forceinline__ int mm_gdn_signal(
    unsigned int* flag, unsigned int bit, unsigned int mask, int slot, int hv, int half, uint16_t* work, int nw) {
    const unsigned int prev = __scoped_atomic_fetch_or(flag, bit, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    if ((prev & mask) == (mask ^ bit)) {
        __scoped_atomic_store_n(flag, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        work[nw++] = static_cast<uint16_t>((slot << 8) | (hv << 1) | half);
    }
    return nw;
}

#endif // TF_DEVICE_WMMA_GFX12

} // namespace tf_exl3
