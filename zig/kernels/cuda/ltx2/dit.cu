// Native CUDA kernels for LTX-2.5 Gemma 4 text encoder glue, DiT, connector, and rectangular FA2.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"
#include "fa2.cuh"
#include "gemma4_te.cuh"

namespace tf_ltx2_dit {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ bf16 to_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float bf_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

using tf_common::block_sum_serial;

}  // namespace tf_ltx2_dit

using namespace tf_ltx2_dit;

// Gemma 4 embed scale: gather src[token_ids[t], d] (or src[t, d] if token_ids is null) * bf16(scale).
extern "C" __global__ void __launch_bounds__(256)
ltx2_g4_embed_scale(const bf16* src, const int32_t* __restrict__ token_ids, bf16* dst, int T, int D, float scale) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t >= T || d >= D) return;
    const int64_t src_row = token_ids ? static_cast<int64_t>(token_ids[t]) : static_cast<int64_t>(t);
    const float s = bf_round(scale);
    dst[static_cast<int64_t>(t) * D + d] = to_bf16(ld(src + src_row * D + d) * s);
}

// Gemma 4 layer scalar multiply: h[i] = bf16(f32(h[i]) * f32(scalar[0])).
extern "C" __global__ void __launch_bounds__(256)
ltx2_g4_mul_scalar(bf16* __restrict__ h, const bf16* __restrict__ scalar, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    const float s = ld(scalar);
    h[i] = to_bf16(ld(h + i) * s);
}

// Zero rows [t, :] where mask[t] == 0; grid (T, ceil(D/256)), block 256.
extern "C" __global__ void __launch_bounds__(256)
ltx2_g4_zero_pad_rows(bf16* __restrict__ x, const uint8_t* __restrict__ mask, int T, int D) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t >= T || d >= D || mask[t] != 0) return;
    x[static_cast<int64_t>(t) * D + d] = to_bf16(0.0f);
}

// Gemma 4 feature extractor v2: [L, T, D] -> per-(t,l) RMSNorm -> [T, D*L] (d*L + l) * scale, mask-zeroed.
extern "C" __global__ void __launch_bounds__(256)
ltx2_g4_feat_extract_v2(const bf16* __restrict__ hidden, const uint8_t* __restrict__ mask,
                        bf16* __restrict__ out, int L, int T, int D, float eps, float scale) {
    __shared__ float scratch[8];
    const int t = blockIdx.x;
    const int l = blockIdx.y;
    if (t >= T || l >= L) return;

    const int64_t out_row = static_cast<int64_t>(t) * (static_cast<int64_t>(D) * L);
    if (mask && mask[t] == 0) {
        const bf16 zero = to_bf16(0.0f);
        for (int d = threadIdx.x; d < D; d += 256) {
            out[out_row + static_cast<int64_t>(d) * L + l] = zero;
        }
        return;
    }

    const bf16* x = hidden + (static_cast<int64_t>(l) * T + t) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = ld(x + d);
        ss += v * v;
    }
    const float total = block_sum_serial(ss, scratch);
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(D)), eps)));
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = (ld(x + d) * inv) * scale;
        out[out_row + static_cast<int64_t>(d) * L + l] = to_bf16(v);
    }
}

// DiT weightless RMSNorm + (1 + scale) * norm(x) + shift; mod_stride=0 broadcasts [D], else per-token stride.
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_rms_modulate(const bf16* x, const bf16* __restrict__ shift_in, const bf16* __restrict__ scale_in,
                      const float* __restrict__ table_shift, const float* __restrict__ table_scale,
                      bf16* y, int T, int D, int mod_stride, float eps) {
    __shared__ float scratch[8];
    const int t = blockIdx.x;
    if (t >= T) return;

    const bf16* xr = x + static_cast<int64_t>(t) * D;
    bf16* yr = y + static_cast<int64_t>(t) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = ld(xr + d);
        ss += v * v;
    }
    const float total = block_sum_serial(ss, scratch);
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(D)), eps)));

    const int64_t mod_off = static_cast<int64_t>(t) * mod_stride;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float sh = (shift_in ? ld(shift_in + mod_off + d) : 0.0f) + (table_shift ? table_shift[d] : 0.0f);
        const float sc = (scale_in ? ld(scale_in + mod_off + d) : 0.0f) + (table_scale ? table_scale[d] : 0.0f);
        const float nv = ld(xr + d) * inv;
        yr[d] = to_bf16((1.0f + sc) * nv + sh);
    }
}

// DiT final weightless LayerNorm (mean subtracted) + (1 + scale) * ln(x) + shift; mod_stride=0 broadcasts [D].
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_ln_modulate(const bf16* x, const bf16* __restrict__ shift_in, const bf16* __restrict__ scale_in,
                     const float* __restrict__ table_shift, const float* __restrict__ table_scale,
                     bf16* y, int T, int D, int mod_stride, float eps) {
    __shared__ float scratch[8];
    const int t = blockIdx.x;
    if (t >= T) return;

    const bf16* xr = x + static_cast<int64_t>(t) * D;
    bf16* yr = y + static_cast<int64_t>(t) * D;
    float s = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) s += ld(xr + d);
    const float mean = __fdiv_rn(block_sum_serial(s, scratch), static_cast<float>(D));

    float vv = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float diff = ld(xr + d) - mean;
        vv += diff * diff;
    }
    const float var = __fdiv_rn(block_sum_serial(vv, scratch), static_cast<float>(D));
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(var, eps)));

    const int64_t mod_off = static_cast<int64_t>(t) * mod_stride;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float sh = (shift_in ? ld(shift_in + mod_off + d) : 0.0f) + (table_shift ? table_shift[d] : 0.0f);
        const float sc = (scale_in ? ld(scale_in + mod_off + d) : 0.0f) + (table_scale ? table_scale[d] : 0.0f);
        const float nv = (ld(xr + d) - mean) * inv;
        yr[d] = to_bf16((1.0f + sc) * nv + sh);
    }
}

// DiT gated residual: x += y * (gate_in + table_gate); gate_stride=0 broadcasts [D], else per-token stride.
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_gate_residual(bf16* __restrict__ x, const bf16* __restrict__ y, const bf16* __restrict__ gate_in,
                       const float* __restrict__ table_gate, int T, int D, int gate_stride) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t >= T || d >= D) return;
    const int64_t idx = static_cast<int64_t>(t) * D + d;
    const float g = (gate_in ? ld(gate_in + static_cast<int64_t>(t) * gate_stride + d) : 0.0f) +
                    (table_gate ? table_gate[d] : 0.0f);
    x[idx] = to_bf16(ld(x + idx) + ld(y + idx) * g);
}

// Add keyframes_abs_pos_embedding [D] to rows 0..n_frame0-1 of vx [T, D]; grid (n_frame0, ceil(D/256)).
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_add_row0_bias(bf16* __restrict__ vx, const bf16* __restrict__ bias, int n_frame0, int D) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (r >= n_frame0 || d >= D) return;
    const int64_t idx = static_cast<int64_t>(r) * D + d;
    vx[idx] = to_bf16(ld(vx + idx) + ld(bias + d));
}

// Full-dim Q/K RMSNorm across D_inner (4096 or 2048) with learnable BF16 weight [D_inner]; in-place safe.
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_full_qk_norm(const bf16* x, const bf16* __restrict__ weight, bf16* y, int T, int D_inner, float eps) {
    __shared__ float scratch[8];
    const int t = blockIdx.x;
    if (t >= T) return;

    const bf16* xr = x + static_cast<int64_t>(t) * D_inner;
    bf16* yr = y + static_cast<int64_t>(t) * D_inner;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D_inner; d += 256) {
        const float v = ld(xr + d);
        ss += v * v;
    }
    const float total = block_sum_serial(ss, scratch);
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(D_inner)), eps)));
    for (int d = threadIdx.x; d < D_inner; d += 256) {
        yr[d] = to_bf16((ld(xr + d) * inv) * ld(weight + d));
    }
}

// Split-half RoPE (x1*c - x2*s, x2*c + x1*s) on [T, H, D_head] with cos/sin [H_cs, T, D_head/2] BF16.
extern "C" __global__ void __launch_bounds__(64)
ltx2_dit_apply_split_rope(bf16* __restrict__ x, const bf16* __restrict__ cos_buf,
                          const bf16* __restrict__ sin_buf, int T, int H, int D_head, int H_cs) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= H) return;

    const int half_d = D_head >> 1;
    const int h_cs = (H_cs > 1) ? h : 0;
    const int64_t x_base = (static_cast<int64_t>(t) * H + h) * D_head;
    const int64_t cs_base = (static_cast<int64_t>(h_cs) * T + t) * half_d;
    for (int i = threadIdx.x; i < half_d; i += 64) {
        const float x1 = ld(x + x_base + i);
        const float x2 = ld(x + x_base + half_d + i);
        const float c = ld(cos_buf + cs_base + i);
        const float s = ld(sin_buf + cs_base + i);
        x[x_base + i] = to_bf16(x1 * c - x2 * s);
        x[x_base + half_d + i] = to_bf16(x2 * c + x1 * s);
    }
}

// Multiply attn_out [T, H, D_head] by 2.0f * sigmoid(gate_logits[t, h]) in FP32 -> BF16; grid (T, H), block 128.
extern "C" __global__ void __launch_bounds__(128)
ltx2_dit_head_gate(bf16* __restrict__ attn_out, const bf16* __restrict__ gate_logits,
                   int T, int H, int D_head) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= H) return;

    const float g = ld(gate_logits + static_cast<int64_t>(t) * H + h);
    const float scale = __fdiv_rn(2.0f, __fadd_rn(1.0f, expf(-g)));
    bf16* row = attn_out + (static_cast<int64_t>(t) * H + h) * D_head;
    for (int d = threadIdx.x; d < D_head; d += 128) {
        row[d] = to_bf16(ld(row + d) * scale);
    }
}

// In-place tanh GELU (gelu_pytorch_tanh) on BF16 tensor.
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_gelu_tanh(bf16* __restrict__ x, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    const float v = ld(x + i);
    const float k = 0.7978845608028654f;
    const float y = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    x[i] = to_bf16(y);
}

// In-place SiLU on BF16 tensor.
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_silu(bf16* __restrict__ x, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    const float v = ld(x + i);
    x[i] = to_bf16(__fdiv_rn(v, __fadd_rn(1.0f, expf(-v))));
}

// Euler x0 estimate from flow velocity: x0[i] = latent[i] - vel[i] * sigma (FP32, in-place safe for x0 == latent).
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_x0_from_vel(const float* latent, const float* __restrict__ vel, float* x0, int64_t count, float sigma) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    x0[i] = latent[i] - vel[i] * sigma;
}

// Euler x0 estimate from BF16 velocity: x0[i] = latent[i] - f32(vel_bf16[i]) * sigma (in-place safe).
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_x0_from_vel_bf16(const float* latent, const bf16* __restrict__ vel, float* x0, int64_t count, float sigma) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    x0[i] = latent[i] - ld(vel + i) * sigma;
}

// Affine AdaLN modulate without norm: y = bf16(x * (1 + scale) + shift); mod_stride=0 broadcasts [D].
extern "C" __global__ void __launch_bounds__(256)
ltx2_dit_modulate_only(const bf16* x, const bf16* __restrict__ shift_in, const bf16* __restrict__ scale_in,
                       const float* __restrict__ table_shift, const float* __restrict__ table_scale,
                       bf16* y, int T, int D, int mod_stride) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t >= T || d >= D) return;
    const int64_t idx = static_cast<int64_t>(t) * D + d;
    const int64_t mod_off = static_cast<int64_t>(t) * mod_stride;
    const float sh = (shift_in ? ld(shift_in + mod_off + d) : 0.0f) + (table_shift ? table_shift[d] : 0.0f);
    const float sc = (scale_in ? ld(scale_in + mod_off + d) : 0.0f) + (table_scale ? table_scale[d] : 0.0f);
    y[idx] = to_bf16(ld(x + idx) * (1.0f + sc) + sh);
}

// Add 1D BF16 bias [D] in-place to [rows, D]; grid (rows, ceil(D/256)), block 256.
extern "C" __global__ void __launch_bounds__(256)
ltx2_add_bias_bf16(bf16* __restrict__ x, const bf16* __restrict__ bias, int rows, int D) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || d >= D) return;
    const int64_t idx = static_cast<int64_t>(r) * D + d;
    x[idx] = to_bf16(ld(x + idx) + ld(bias + d));
}

// Connector right-pad compaction + register tile-overwrite: pos >= valid_count reads registers[pos % R].
extern "C" __global__ void __launch_bounds__(256)
ltx2_connector_pack_registers(const bf16* __restrict__ src, const bf16* __restrict__ registers,
                              const uint8_t* __restrict__ mask, bf16* __restrict__ dst,
                              int T, int D, int R) {
    __shared__ int s_src_row;
    const int pos = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (pos >= T) return;

    if (threadIdx.x < 32) {
        int seen = 0;
        int found = -1;
        for (int base = 0; base < T; base += 32) {
            const int idx = base + threadIdx.x;
            const unsigned ball = __ballot_sync(0xffffffffu, idx < T && mask[idx] != 0);
            const int cnt = __popc(ball);
            if (seen <= pos && seen + cnt > pos) {
                const int need = pos - seen;
                const unsigned before = ball & ((1u << threadIdx.x) - 1u);
                if ((ball & (1u << threadIdx.x)) && __popc(before) == need) found = idx;
            }
            seen += cnt;
        }
        const unsigned fmask = __ballot_sync(0xffffffffu, found >= 0);
        const int src_lane = fmask ? (__ffs(fmask) - 1) : 0;
        found = __shfl_sync(0xffffffffu, found, src_lane);
        if (threadIdx.x == 0) s_src_row = found;
    }
    __syncthreads();

    if (d >= D) return;
    const int src_row = s_src_row;
    const int64_t dst_idx = static_cast<int64_t>(pos) * D + d;
    if (src_row >= 0) {
        dst[dst_idx] = src[static_cast<int64_t>(src_row) * D + d];
    } else {
        dst[dst_idx] = registers[static_cast<int64_t>(pos % R) * D + d];
    }
}
