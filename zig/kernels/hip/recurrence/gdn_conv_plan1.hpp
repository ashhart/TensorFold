#pragma once

// Fuse one-token convolution, SiLU, Q/K normalization, FP16 a/b products and FP32 Gated DeltaNet updates.

#include "decode/plan.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace tf {
namespace rocm {

struct GdnConvPlan1Args {
    const void* x;        // qkv input [rows, channels] in kind (1=f16, 2=bf16)
    int kind;
    const float* weight;  // conv weights [channels, kernel]
    const float* qw;      // q head rms weight [128]
    const float* kw_w;    // k head rms weight [128]
    float eps;
    const void* x_in;     // mixed hidden [rows, x_k] for fused gdn.a+b (null -> read precomputed ga/gb)
    const void* ga;       // wa [value_heads, x_k] fp16 when x_in!=null, else precomputed a [rows, value_heads]
    const void* gb;       // wb [value_heads, x_k] fp16 when x_in!=null, else precomputed b [rows, value_heads]
    const float* a_log;   // [value_heads]
    const float* dt_bias; // [value_heads]
    float* y;             // output [rows, value_heads, dv]
    unsigned int* flags;  // zero-WAR-race q/k conv_state arrival counters [slots * key_heads]
    PlanArgs plan;
    int layer;
    int channels;
    int kernel;
    int key_heads;
    int value_heads;
    int dv;
    int x_k;
    const float* norm_w;  // optional fused gnorm_out RMS weight [128] (null -> no weight)
    const void* z_gate;   // optional fused gnorm_out gate [rows, value_heads, 128]
    void* out;
    float norm_eps;
    int sigmoid_gate;
};

__device__ __forceinline__ float gcp_bf16_up(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float gcp_round_kind(float v, int kind) {
    if (kind == 1) return __half2float(__float2half_rn(v));
    if (v != v) return __uint_as_float(0x7fc00000u);
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16) << 16);
}

__device__ __forceinline__ float gcp_lane0_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor(x, mask, 32);
    return __shfl(x, 0, 32);
}

__device__ __forceinline__ float gcp_load_kind(const void* p, int kind, long long i) {
    if (kind == 1) return __half2float(static_cast<const __half*>(p)[i]);
    return gcp_bf16_up(static_cast<const uint16_t*>(p)[i]);
}

__device__ __forceinline__ void gcp_store_kind(void* p, int kind, long long i, float v) {
    if (kind == 1) {
        static_cast<__half*>(p)[i] = __float2half_rn(v);
        return;
    }
    uint16_t h;
    if (v != v) {
        h = 0x7fc0u;
    } else {
        const uint32_t u = __float_as_uint(v);
        h = static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
    }
    static_cast<uint16_t*>(p)[i] = h;
}

// Grid = (dv / 32, value_heads, slots), 256T (8 waves): 100% bit-exact to tf_conv_split + tf_gdn_plan1_128.
template <int ROWS_PER_WG = 32>
__device__ __forceinline__ void gdn_conv_plan1_128_body(const GdnConvPlan1Args a) {
    const int slot = blockIdx.z;
    if (a.plan.count[slot] == 0) return;
    const long long row0 = a.plan.first[slot];
    const auto* desc = plan_desc(a.plan, slot);
    float* __restrict__ conv_state = reinterpret_cast<float*>(desc[plan_first(a.layer)]);
    void* __restrict__ gdn_state_raw = reinterpret_cast<void*>(desc[plan_second(a.layer)]);

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int hv = blockIdx.y;
    const int v_per_k = a.value_heads / a.key_heads;
    const int hk = hv / v_per_k;
    const int kw = a.key_heads * 128;
    const int kept = a.kernel - 1;
    const long long x_row_base = row0 * a.channels;

    __shared__ __attribute__((aligned(16))) float q_sh[128];
    __shared__ __attribute__((aligned(16))) float k_sh[128];
    __shared__ float v_sh[ROWS_PER_WG];
    __shared__ float sq_q[128];
    __shared__ float sq_k[128];
    __shared__ float sh_a[4];
    __shared__ float sh_b[4];
    __shared__ float inv_q, inv_k, decay_sh, beta_sh;

    // 1. Depthwise conv + SiLU + L2 RMS norm for q[hk] (tid 0..127) and k[hk] (tid 128..255).
    {
        const bool is_q = (tid < 128);
        const int d = tid & 127;
        const int ch = (is_q ? 0 : kw) + hk * 128 + d;
        const float* taps = a.weight + static_cast<long long>(ch) * a.kernel;
        float hist[7];
        float acc = 0.f;
        for (int tap = 0; tap < kept; ++tap) {
            hist[tap] = conv_state[static_cast<long long>(tap) * a.channels + ch];
            acc += hist[tap] * taps[tap];
        }
        const float sample = gcp_load_kind(a.x, a.kind, x_row_base + ch);
        acc += sample * taps[kept];
        const float yv = acc * (1.f / (1.f + expf(-acc)));
        if (is_q) sq_q[d] = yv * yv;
        else sq_k[d] = yv * yv;

        // 2. Depthwise conv + SiLU + conv_state update for this WG's ROWS_PER_WG value rows of v[hv].
        if (tid < ROWS_PER_WG) {
            const int v_row = bx * ROWS_PER_WG + tid;
            const int v_ch = 2 * kw + hv * a.dv + v_row;
            const float* vtaps = a.weight + static_cast<long long>(v_ch) * a.kernel;
            float vhist[7];
            float vacc = 0.f;
            for (int tap = 0; tap < kept; ++tap) {
                vhist[tap] = conv_state[static_cast<long long>(tap) * a.channels + v_ch];
                vacc += vhist[tap] * vtaps[tap];
            }
            const float vsample = gcp_load_kind(a.x, a.kind, x_row_base + v_ch);
            vacc += vsample * vtaps[kept];
            v_sh[tid] = vacc * (1.f / (1.f + expf(-vacc)));
            if (kept > 0) {
                for (int tap = 0; tap < kept - 1; ++tap) {
                    conv_state[static_cast<long long>(tap) * a.channels + v_ch] = vhist[tap + 1];
                }
                conv_state[static_cast<long long>(kept - 1) * a.channels + v_ch] = vsample;
            }
        }
        __syncthreads();

        // Only the last value workgroup updates q/k convolution state after every workgroup has read it.
        if (kept > 0) {
            __shared__ int is_qk_last;
            const int fidx = slot * a.key_heads + hk;
            const int total_wgs = static_cast<int>(gridDim.x) * v_per_k;
            if (tid == 0) {
                const unsigned int prev =
                    __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                is_qk_last = (static_cast<int>(prev) == total_wgs - 1) ? 1 : 0;
                if (is_qk_last) __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            __syncthreads();
            if (is_qk_last) {
                for (int tap = 0; tap < kept - 1; ++tap) {
                    conv_state[static_cast<long long>(tap) * a.channels + ch] = hist[tap + 1];
                }
                conv_state[static_cast<long long>(kept - 1) * a.channels + ch] = sample;
            }
        }

        // Exact 128-elem RMS norm reduction matching conv_split_body.
        if (wave == 0) {
            float sum = 0.f;
            for (int j = 0; j < 4; ++j) sum += sq_q[lane + 32 * j];
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
            if (lane == 0) inv_q = rsqrtf(sum / 128.f + a.eps);
        } else if (wave == 1) {
            float sum = 0.f;
            for (int j = 0; j < 4; ++j) sum += sq_k[lane + 32 * j];
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
            if (lane == 0) inv_k = rsqrtf(sum / 128.f + a.eps);
        }
        __syncthreads();
        if (is_q) q_sh[d] = yv * inv_q * a.qw[d];
        else k_sh[d] = yv * inv_k * a.kw_w[d];
    }

    // Preserve the 128-thread a/b product order and prefetch the FP32 state after loading a/b inputs.
    float f32_s_cur[4] = {0.f, 0.f, 0.f, 0.f};
    auto prefetch_state = [&]() {
        const int row_p0 = bx * ROWS_PER_WG + wave;
        const size_t sr0 = (static_cast<size_t>(hv) * a.dv + row_p0) * 128;
        __attribute__((address_space(1))) float* gs0 =
            (__attribute__((address_space(1))) float*)(reinterpret_cast<float*>(gdn_state_raw) + sr0);
#pragma unroll
        for (int i = 0; i < 4; ++i) f32_s_cur[i] = __builtin_nontemporal_load(gs0 + lane + i * 32);
    };
    if (a.x_in != nullptr && a.x_k > 0) {
        if (tid < 128) {
            typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
            const int kv = a.x_k >> 3;
            const __attribute__((address_space(1))) u32x4* wa_g =
                (const __attribute__((address_space(1))) u32x4*)(static_cast<const __half*>(a.ga) +
                                                                 static_cast<long long>(hv) * a.x_k);
            const __attribute__((address_space(1))) u32x4* wb_g =
                (const __attribute__((address_space(1))) u32x4*)(static_cast<const __half*>(a.gb) +
                                                                 static_cast<long long>(hv) * a.x_k);
            const __attribute__((address_space(1))) u32x4* x_g =
                (const __attribute__((address_space(1))) u32x4*)a.x_in + row0 * kv;
            float aa = 0.f, ab = 0.f;
            for (int iv = tid; iv < kv; iv += 128) {
                const u32x4 va = wa_g[iv];
                const u32x4 vb = wb_g[iv];
                const u32x4 vx = x_g[iv];
                float fa[8], fb[8], fx[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t ua = va[j];
                    const uint32_t ub = vb[j];
                    const uint32_t ux = vx[j];
                    const __half2 ha = __builtin_bit_cast(__half2, ua);
                    const __half2 hb = __builtin_bit_cast(__half2, ub);
                    fa[2 * j] = __low2float(ha);
                    fa[2 * j + 1] = __high2float(ha);
                    fb[2 * j] = __low2float(hb);
                    fb[2 * j + 1] = __high2float(hb);
                    if (a.kind == 2) {
                        fx[2 * j] = gcp_bf16_up(ux & 0xffffu);
                        fx[2 * j + 1] = gcp_bf16_up(ux >> 16);
                    } else {
                        const __half2 hx = __builtin_bit_cast(__half2, ux);
                        fx[2 * j] = __low2float(hx);
                        fx[2 * j + 1] = __high2float(hx);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    aa = fmaf(fx[j], fa[j], aa);
                    ab = fmaf(fx[j], fb[j], ab);
                }
            }
            prefetch_state();
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                aa += __shfl_xor(aa, off, 32);
                ab += __shfl_xor(ab, off, 32);
            }
            if (lane == 0) {
                sh_a[wave] = aa;
                sh_b[wave] = ab;
            }
        } else {
            prefetch_state();
        }
        __syncthreads();
        if (tid == 0) {
            const float a_val = gcp_round_kind((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3]), a.kind);
            const float b_val = gcp_round_kind((sh_b[0] + sh_b[1]) + (sh_b[2] + sh_b[3]), a.kind);
            beta_sh = 1.f / (1.f + expf(-b_val));
            const float xg = a_val + a.dt_bias[hv];
            const float soft = xg > 20.f ? xg : log1pf(expf(xg));
            decay_sh = expf(-expf(a.a_log[hv]) * soft);
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            const long long gi = row0 * a.value_heads + hv;
            beta_sh = 1.f / (1.f + expf(-gcp_load_kind(a.gb, a.kind, gi)));
            const float xg = gcp_load_kind(a.ga, a.kind, gi) + a.dt_bias[hv];
            const float soft = xg > 20.f ? xg : log1pf(expf(xg));
            decay_sh = expf(-expf(a.a_log[hv]) * soft);
        }
        prefetch_state();
        __syncthreads();
    }

    // 4. Exact tf_gdn_plan1_128 recurrence over ROWS_PER_WG value rows + optional fused gnorm_out.
    const float decay = decay_sh;
    const float step_beta = beta_sh;
    const size_t step = static_cast<size_t>(row0) * a.value_heads + hv;
    const bool fuse_gnorm = (ROWS_PER_WG == 128 && a.out != nullptr);
    {
        float* __restrict__ gdn_state = reinterpret_cast<float*>(gdn_state_raw);
        float qv[4], kv_r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = lane + i * 32;
            kv_r[i] = k_sh[idx];
            qv[i] = q_sh[idx];
        }
        constexpr int kP = ROWS_PER_WG / 8;
#pragma unroll 4
        for (int p = 0; p < kP; ++p) {
            const int local_r = p * 8 + wave;
            const int row = bx * ROWS_PER_WG + local_r;
            const float value = v_sh[local_r];
            const size_t state_row = (static_cast<size_t>(hv) * a.dv + row) * 128;
            __attribute__((address_space(1))) float* gstate =
                (__attribute__((address_space(1))) float*)(gdn_state + state_row);
            float s_nxt[4];
            if (p + 1 < kP) {
                const size_t nxt_row = (static_cast<size_t>(hv) * a.dv + (row + 8)) * 128;
                __attribute__((address_space(1))) float* gnxt =
                    (__attribute__((address_space(1))) float*)(gdn_state + nxt_row);
#pragma unroll
                for (int i = 0; i < 4; ++i) s_nxt[i] = __builtin_nontemporal_load(gnxt + lane + i * 32);
            }
            float remembered = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                f32_s_cur[i] = f32_s_cur[i] * decay;
                remembered = remembered + f32_s_cur[i] * kv_r[i];
            }
            const float delta = (value - gcp_lane0_sum(remembered)) * step_beta;
            float readout = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                f32_s_cur[i] = f32_s_cur[i] + kv_r[i] * delta;
                __builtin_nontemporal_store(f32_s_cur[i], gstate + lane + i * 32);
                readout = readout + f32_s_cur[i] * qv[i];
            }
            readout = gcp_lane0_sum(readout);
            if (lane == 0) {
                if (fuse_gnorm) sq_q[local_r] = readout;
                else a.y[step * a.dv + row] = readout;
            }
            if (p + 1 < kP) {
#pragma unroll
                for (int i = 0; i < 4; ++i) f32_s_cur[i] = s_nxt[i];
            }
        }
    }
    if constexpr (ROWS_PER_WG == 128) {
        if (a.out != nullptr) {
            __syncthreads();
            if (wave == 0) {
                float sum = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float vj = sq_q[lane + 32 * j];
                    sum += vj * vj;
                }
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
                if (lane == 0) inv_q = rsqrtf(sum / 128.f + a.norm_eps);
            }
            __syncthreads();
            if (tid < 128) {
                float val = sq_q[tid] * inv_q;
                if (a.norm_w != nullptr) val *= a.norm_w[tid];
                const long long at = static_cast<long long>(step) * 128 + tid;
                const float zv = gcp_load_kind(a.z_gate, a.kind, at);
                const float gate = a.sigmoid_gate ? (1.f / (1.f + expf(-zv))) : (zv / (1.f + expf(-zv)));
                gcp_store_kind(a.out, a.kind, at, val * gcp_round_kind(gate, a.kind));
            }
        }
    }
}

}  // namespace rocm
}  // namespace tf
