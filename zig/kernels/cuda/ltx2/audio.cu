// Native CUDA kernels for LTX-2.5 Audio VAE (BF16) and VocoderWithBWE (FP32, [C, L] layout).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace tf_ltx2_audio {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ bf16 to_bf16(float x) { return __float2bfloat16_rn(x); }

}  // namespace tf_ltx2_audio

using namespace tf_ltx2_audio;

// Audio VAE latent unnorm + transpose: in [T, C*F] (c*F + f) -> out [T, F, C] channels-last BF16.
extern "C" __global__ void __launch_bounds__(256)
ltx2_audio_unnorm(const bf16* __restrict__ in, const float* __restrict__ mean,
                  const float* __restrict__ std_val, bf16* __restrict__ out, int T, int F, int C) {
    const int64_t total = static_cast<int64_t>(T) * F * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx % C);
    const int64_t tmp = idx / C;
    const int f = static_cast<int>(tmp % F);
    const int t = static_cast<int>(tmp / F);
    const int cf = c * F + f;
    const float v = ld(in + static_cast<int64_t>(t) * (C * F) + cf);
    out[idx] = to_bf16(v * std_val[cf] + mean[cf]);
}

// Audio VAE latent unnorm + transpose from F32 [T, C*F] -> BF16 [T, F, C] channels-last.
extern "C" __global__ void __launch_bounds__(256)
ltx2_audio_unnorm_f32(const float* __restrict__ in, const float* __restrict__ mean,
                      const float* __restrict__ std_val, bf16* __restrict__ out, int T, int F, int C) {
    const int64_t total = static_cast<int64_t>(T) * F * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx % C);
    const int64_t tmp = idx / C;
    const int f = static_cast<int>(tmp % F);
    const int t = static_cast<int>(tmp / F);
    const int cf = c * F + f;
    const float v = in[static_cast<int64_t>(t) * (C * F) + cf];
    out[idx] = to_bf16(v * std_val[cf] + mean[cf]);
}

// Bridge Audio VAE BF16 [T, F, C] -> FP32 VocoderWithBWE input [C*F, T].
extern "C" __global__ void __launch_bounds__(256)
ltx2_audio_vae_to_vocoder_f32(const bf16* __restrict__ src, float* __restrict__ dst, int T, int F, int C) {
    const int64_t total = static_cast<int64_t>(T) * F * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx % C);
    const int64_t tmp = idx / C;
    const int f = static_cast<int>(tmp % F);
    const int t = static_cast<int>(tmp / F);
    dst[static_cast<int64_t>(c * F + f) * T + t] = ld(src + idx);
}

// Causal 2D im2col [T, F, C_in] -> [T*F, 9*C_in] BF16 with zero-pad (pad_top=2, bottom=0, pad_left=1, right=1).
extern "C" __global__ void __launch_bounds__(256)
ltx2_causal_im2col_2d(const bf16* __restrict__ x, bf16* __restrict__ col, int T, int F, int C_in,
                      int pad_top, int pad_left) {
    const int pix = blockIdx.x;
    const int kcol = blockIdx.y * 256 + threadIdx.x;
    const int64_t n_pix = static_cast<int64_t>(T) * F;
    const int K = 9 * C_in;
    if (pix >= n_pix || kcol >= K) return;

    const int t = pix / F;
    const int f = pix % F;
    const int tap = kcol / C_in;
    const int c = kcol % C_in;
    const int kt = tap / 3;
    const int kf = tap % 3;
    const int it = t + kt - pad_top;
    const int ifreq = f + kf - pad_left;

    bf16 val = to_bf16(0.0f);
    if (it >= 0 && it < T && ifreq >= 0 && ifreq < F) {
        val = x[(static_cast<int64_t>(it) * F + ifreq) * C_in + c];
    }
    col[static_cast<int64_t>(pix) * K + kcol] = val;
}

// 2D nearest upsample [T, F, C] -> [T*scale_t, F*scale_f, C] BF16 (default 2x on T and F).
extern "C" __global__ void __launch_bounds__(256)
ltx2_nearest_up2d(const bf16* __restrict__ in, bf16* __restrict__ out, int T, int F, int C,
                  int scale_t, int scale_f) {
    const int T_out = T * scale_t;
    const int F_out = F * scale_f;
    const int64_t total = static_cast<int64_t>(T_out) * F_out * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx % C);
    const int64_t tmp = idx / C;
    const int fo = static_cast<int>(tmp % F_out);
    const int to = static_cast<int>(tmp / F_out);
    const int ti = to / scale_t;
    const int fi = fo / scale_f;
    out[idx] = in[(static_cast<int64_t>(ti) * F + fi) * C + c];
}

// Drop leading drop_t time frames from [T_out + drop_t, F, C] -> [T_out, F, C] BF16.
extern "C" __global__ void __launch_bounds__(256)
ltx2_drop_t0(const bf16* __restrict__ in, bf16* __restrict__ out, int T_out, int F, int C, int drop_t) {
    const int64_t total = static_cast<int64_t>(T_out) * F * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    out[idx] = in[idx + static_cast<int64_t>(drop_t) * F * C];
}

// FP32 Conv1d over [C_in, L_in] with w [C_out, C_in, K], optional bias [C_out] -> [C_out, L_out].
extern "C" __global__ void __launch_bounds__(256)
ltx2_conv1d_f32(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                float* __restrict__ y, int C_in, int L_in, int C_out, int L_out,
                int K, int stride, int pad, int dilation) {
    const int lo = blockIdx.x * 256 + threadIdx.x;
    const int co = blockIdx.y;
    if (lo >= L_out || co >= C_out) return;

    float acc = bias ? bias[co] : 0.0f;
    const float* w_co = w + static_cast<int64_t>(co) * C_in * K;
    const int base_i = lo * stride - pad;
    for (int ci = 0; ci < C_in; ++ci) {
        const float* x_ci = x + static_cast<int64_t>(ci) * L_in;
        const float* w_ci = w_co + static_cast<int64_t>(ci) * K;
        for (int j = 0; j < K; ++j) {
            const int li = base_i + j * dilation;
            if (li >= 0 && li < L_in) acc += x_ci[li] * w_ci[j];
        }
    }
    y[static_cast<int64_t>(co) * L_out + lo] = acc;
}

// FP32 ConvTranspose1d over [C_in, L_in] with w [C_in, C_out, K], optional bias [C_out] -> [C_out, L_out].
extern "C" __global__ void __launch_bounds__(256)
ltx2_conv_transpose1d_f32(const float* __restrict__ x, const float* __restrict__ w,
                          const float* __restrict__ bias, float* __restrict__ y,
                          int C_in, int L_in, int C_out, int L_out, int K, int stride, int pad) {
    const int lo = blockIdx.x * 256 + threadIdx.x;
    const int co = blockIdx.y;
    if (lo >= L_out || co >= C_out) return;

    float acc = bias ? bias[co] : 0.0f;
    const int r = lo + pad;
    int rem = r % stride;
    if (rem < 0) rem += stride;
    const int li0 = (r - rem) / stride;

    for (int ci = 0; ci < C_in; ++ci) {
        const float* x_ci = x + static_cast<int64_t>(ci) * L_in;
        const float* w_c = w + (static_cast<int64_t>(ci) * C_out + co) * K;
        int li = li0;
        for (int j = rem; j < K; j += stride, --li) {
            if (li >= 0 && li < L_in) acc += x_ci[li] * w_c[j];
        }
    }
    y[static_cast<int64_t>(co) * L_out + lo] = acc;
}

// FP32 anti-aliased 2x UpSample1d: replicate(pad_rep=5), 2x depthwise convT (K=12, gain=2), crop [15:-15].
extern "C" __global__ void __launch_bounds__(256)
ltx2_upsample1d_f32(const float* __restrict__ x, const float* __restrict__ filt, float* __restrict__ y,
                    int C, int L_in, int L_out, int K, int pad_rep, int crop, float gain) {
    const int lo = blockIdx.x * 256 + threadIdx.x;
    const int c = blockIdx.y;
    if (lo >= L_out || c >= C) return;

    const float* x_c = x + static_cast<int64_t>(c) * L_in;
    const int L_pad = L_in + 2 * pad_rep;
    const int r = lo + crop;
    const int j0 = r & 1;
    int p = (r - j0) >> 1;
    float acc = 0.0f;
    for (int j = j0; j < K; j += 2, --p) {
        if (p >= 0 && p < L_pad) {
            const int li = min(max(p - pad_rep, 0), L_in - 1);
            acc += x_c[li] * filt[j];
        }
    }
    y[static_cast<int64_t>(c) * L_out + lo] = acc * gain;
}

// FP32 SnakeBeta over [C, L]: y = x + sin(x * exp(a))^2 / (exp(b) + 1e-9) (in-place safe).
extern "C" __global__ void __launch_bounds__(256)
ltx2_snakebeta_f32(const float* x, const float* __restrict__ alpha, const float* __restrict__ beta,
                   float* y, int C, int L) {
    const int l = blockIdx.x * 256 + threadIdx.x;
    const int c = blockIdx.y;
    if (l >= L || c >= C) return;

    const int64_t idx = static_cast<int64_t>(c) * L + l;
    const float ea = expf(alpha[c]);
    const float inv_eb = __fdiv_rn(1.0f, __fadd_rn(expf(beta[c]), 1e-9f));
    const float xv = x[idx];
    const float s = sinf(xv * ea);
    y[idx] = xv + (s * s) * inv_eb;
}

// FP32 anti-aliased DownSample1d: replicate(pad_left=5, right=6), stride-2 depthwise conv (K=12).
extern "C" __global__ void __launch_bounds__(256)
ltx2_downsample1d_f32(const float* __restrict__ x, const float* __restrict__ filt, float* __restrict__ y,
                      int C, int L_in, int L_out, int K, int stride, int pad_left) {
    const int lo = blockIdx.x * 256 + threadIdx.x;
    const int c = blockIdx.y;
    if (lo >= L_out || c >= C) return;

    const float* x_c = x + static_cast<int64_t>(c) * L_in;
    const int base_p = lo * stride - pad_left;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int li = min(max(base_p + j, 0), L_in - 1);
        acc += x_c[li] * filt[j];
    }
    y[static_cast<int64_t>(c) * L_out + lo] = acc;
}

// FP32 MelSTFT post-op: mag = sqrt(re^2 + im^2), log_mel = log(max(mel_basis @ mag, clamp_min)).
extern "C" __global__ void __launch_bounds__(256)
ltx2_mel_stft_post_f32(const float* __restrict__ re, const float* __restrict__ im,
                       const float* __restrict__ mel_basis, float* __restrict__ log_mel,
                       int B_ch, int n_freqs, int n_mels, int T_frames,
                       int64_t stft_ch_stride, float clamp_min) {
    const int t = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    const int ch = blockIdx.z;
    if (t >= T_frames || m >= n_mels || ch >= B_ch) return;

    const float* re_ch = re + static_cast<int64_t>(ch) * stft_ch_stride;
    const float* im_ch = im + static_cast<int64_t>(ch) * stft_ch_stride;
    const float* mb = mel_basis + static_cast<int64_t>(m) * n_freqs;
    float acc = 0.0f;
    for (int f = 0; f < n_freqs; ++f) {
        const float w = mb[f];
        if (w != 0.0f) {
            const int64_t off = static_cast<int64_t>(f) * T_frames + t;
            const float r = re_ch[off];
            const float iv = im_ch[off];
            acc += w * sqrtf(r * r + iv * iv);
        }
    }
    log_mel[(static_cast<int64_t>(ch) * n_mels + m) * T_frames + t] = logf(fmaxf(acc, clamp_min));
}

// FP32 BWE 43-tap 3x Hann-sinc upsample (rep pad_rep=7, crop_left=42, gain=3) + residual + clamp + interleave.
extern "C" __global__ void __launch_bounds__(256)
ltx2_hann_sinc_3x_add_clamp_f32(const float* __restrict__ in_low, const float* __restrict__ filt,
                                const float* __restrict__ residual, float* __restrict__ out_interleaved,
                                int n_ch, int L_in, int L_out, int K, int pad_rep, int crop_left, float gain) {
    const int lo = blockIdx.x * 256 + threadIdx.x;
    const int ch = blockIdx.y;
    if (lo >= L_out || ch >= n_ch) return;

    const float* x_ch = in_low + static_cast<int64_t>(ch) * L_in;
    const int L_pad = L_in + 2 * pad_rep;
    const int r = lo + crop_left;
    const int j0 = r % 3;
    int p = (r - j0) / 3;
    float acc = 0.0f;
    for (int j = j0; j < K; j += 3, --p) {
        if (p >= 0 && p < L_pad) {
            const int li = min(max(p - pad_rep, 0), L_in - 1);
            acc += x_ch[li] * filt[j];
        }
    }
    float v = acc * gain;
    if (residual) v += residual[static_cast<int64_t>(ch) * L_out + lo];
    v = fminf(fmaxf(v, -1.0f), 1.0f);
    out_interleaved[static_cast<int64_t>(lo) * n_ch + ch] = v;
}

// FP32 elementwise out = scale * (a + b) (in-place safe; scale=1 for residual, 1/3 for resblock mean).
extern "C" __global__ void __launch_bounds__(256)
ltx2_add_scale_f32(const float* a, const float* b, float* out, int64_t count, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    out[i] = (a[i] + b[i]) * scale;
}

// FP32 clamp in-place: x[i] = clamp(x[i], lo, hi).
extern "C" __global__ void __launch_bounds__(256)
ltx2_clamp_f32(float* __restrict__ x, int64_t count, float lo, float hi) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    x[i] = fminf(fmaxf(x[i], lo), hi);
}
