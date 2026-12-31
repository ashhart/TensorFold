// LTX-2.5 Audio VAE (BF16 channels-last [T, F, C]) and FP32 VocoderWithBWE ([C, L] channels-first) kernels.
#include <metal_stdlib>
using namespace metal;

struct Ltx2AudioUnnormParams {
  uint t_lat;
  uint c_lat;
  uint f_lat;
};

// Audio latent unnorm + transpose: F32 [T_lat, 8, 16] with [128] mean/std -> BF16 [T_lat, 16, 8] channels-last.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_audio_unnorm(
    const device float* x [[buffer(0)]], const device float* mean [[buffer(1)]],
    const device float* std_dev [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant Ltx2AudioUnnormParams& p [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
  const uint c = at.x, f = at.y, t = at.z;
  if (c >= p.c_lat || f >= p.f_lat || t >= p.t_lat) return;
  const uint stat_idx = c * p.f_lat + f;
  const ulong in_idx = ulong(t) * (p.c_lat * p.f_lat) + stat_idx;
  const ulong out_idx = (ulong(t) * p.f_lat + f) * p.c_lat + c;
  out[out_idx] = bfloat(x[in_idx] * std_dev[stat_idx] + mean[stat_idx]);
}

// Audio latent unnorm + transpose from BF16 [T_lat, 8, 16] -> BF16 [T_lat, 16, 8].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_audio_unnorm_bf16(
    const device bfloat* x [[buffer(0)]], const device float* mean [[buffer(1)]],
    const device float* std_dev [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant Ltx2AudioUnnormParams& p [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
  const uint c = at.x, f = at.y, t = at.z;
  if (c >= p.c_lat || f >= p.f_lat || t >= p.t_lat) return;
  const uint stat_idx = c * p.f_lat + f;
  const ulong in_idx = ulong(t) * (p.c_lat * p.f_lat) + stat_idx;
  const ulong out_idx = (ulong(t) * p.f_lat + f) * p.c_lat + c;
  out[out_idx] = bfloat(float(x[in_idx]) * std_dev[stat_idx] + mean[stat_idx]);
}

struct Ltx2AudioIm2ColParams {
  uint t_len;
  uint f_len;
  uint c_in;
  uint pad_t_top;
};

// Audio VAE CausalConv2d im2col: [T, F, C] with top=pad_t_top (2), bottom=0, left/right=1 zero-pad -> [T*F, 9*C].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_causal_im2col_2d(
    const device bfloat* src [[buffer(0)]], device bfloat* col [[buffer(1)]],
    constant Ltx2AudioIm2ColParams& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
  const uint col_x = at.x, f = at.y, t = at.z;
  const uint col_w = 9 * p.c_in;
  if (p.c_in == 0 || p.f_len == 0 || p.t_len == 0 || col_x >= col_w || f >= p.f_len || t >= p.t_len) return;
  const uint k_idx = col_x / p.c_in;
  const uint c = col_x - k_idx * p.c_in;
  const int st = int(t) + int(k_idx / 3) - int(p.pad_t_top);
  const int sf = int(f) + int(k_idx % 3) - 1;
  const ulong out_idx = (ulong(t) * p.f_len + f) * col_w + col_x;
  if (st < 0 || st >= int(p.t_len) || sf < 0 || sf >= int(p.f_len)) {
    col[out_idx] = bfloat(0.0f);
    return;
  }
  col[out_idx] = src[(ulong(st) * p.f_len + uint(sf)) * p.c_in + c];
}

struct Ltx2NearestUp2dParams {
  uint t_in;
  uint f_in;
  uint channels;
  uint drop0;
};

// 2x nearest upsample on T and F: [T, F, C] -> [2*T - drop0, 2*F, C] (drop0=0 before conv, drop0=1 drops t==0).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_nearest_up2d_drop0(
    const device bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant Ltx2NearestUp2dParams& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
  if (p.t_in == 0 || p.f_in == 0 || p.channels == 0 || p.t_in * 2 <= p.drop0) return;
  const uint t_out_len = p.t_in * 2 - p.drop0;
  const uint f_out_len = p.f_in * 2;
  const uint c = at.x, fo = at.y, to = at.z;
  if (c >= p.channels || fo >= f_out_len || to >= t_out_len) return;
  const uint ti = (to + p.drop0) >> 1;
  const uint fi = fo >> 1;
  dst[(ulong(to) * f_out_len + fo) * p.channels + c] = src[(ulong(ti) * p.f_in + fi) * p.channels + c];
}

struct Ltx2AudioToVocParams {
  uint t_len;
  uint f_len;
  uint channels;
};

// Bridge Audio VAE output BF16 [T, F, C] -> FP32 VocoderWithBWE input [C * F, T].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_audio_vae_to_vocoder_f32(
    const device bfloat* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant Ltx2AudioToVocParams& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
  const uint t = at.x, f = at.y, c = at.z;
  if (t >= p.t_len || f >= p.f_len || c >= p.channels) return;
  const ulong in_idx = (ulong(t) * p.f_len + f) * p.channels + c;
  const ulong out_idx = ulong(c * p.f_len + f) * p.t_len + t;
  dst[out_idx] = float(src[in_idx]);
}

struct Ltx2Conv1dParams {
  uint c_in;
  uint c_out;
  uint l_in;
  uint l_out;
  uint k;
  uint stride;
  int pad_left;
  uint dilation;
  uint groups;
  uint pad_mode;
  uint has_bias;
};

// General FP32 Conv1d [C_in, L_in] -> [C_out, L_out] (pad_mode: 0 zero, 1 reflect, 2 replicate).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_conv1d_f32(
    const device float* x [[buffer(0)]], const device float* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device float* y [[buffer(3)]],
    constant Ltx2Conv1dParams& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint t_out = at.x, co = at.y;
  if (t_out >= p.l_out || co >= p.c_out || p.c_in == 0 || p.l_in == 0 || p.k == 0) return;
  if (p.stride == 0 || p.dilation == 0 || p.groups == 0 || p.pad_mode > 2) return;
  if ((p.c_in % p.groups) != 0 || (p.c_out % p.groups) != 0) return;
  const uint in_g = p.c_in / p.groups;
  const uint out_g = p.c_out / p.groups;
  const uint ci0 = (co / out_g) * in_g;
  float acc = p.has_bias != 0 ? bias[co] : 0.0f;
  const ulong w_co = ulong(co) * in_g * p.k;
  for (uint ci = 0; ci < in_g; ci++) {
    const device float* xc = x + ulong(ci0 + ci) * p.l_in;
    const device float* wc = w + w_co + ulong(ci) * p.k;
    for (uint ki = 0; ki < p.k; ki++) {
      int ti = int(t_out) * int(p.stride) + int(ki) * int(p.dilation) - p.pad_left;
      float xv = 0.0f;
      if (p.pad_mode == 0) {
        if (ti >= 0 && ti < int(p.l_in)) xv = xc[ti];
      } else if (p.pad_mode == 1) {
        if (ti < 0) ti = -ti;
        if (ti >= int(p.l_in)) ti = 2 * int(p.l_in) - 2 - ti;
        xv = xc[clamp(ti, 0, int(p.l_in) - 1)];
      } else {
        xv = xc[clamp(ti, 0, int(p.l_in) - 1)];
      }
      acc = fma(xv, wc[ki], acc);
    }
  }
  y[ulong(co) * p.l_out + t_out] = acc;
}

struct Ltx2ConvT1dParams {
  uint c_in;
  uint c_out;
  uint l_in;
  uint l_out;
  uint k;
  uint stride;
  int pad;
  uint groups;
  uint has_bias;
};

// General FP32 ConvTranspose1d [C_in, L_in] -> [C_out, L_out] with PyTorch weight layout [C_in, C_out/groups, k].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_conv_transpose1d_f32(
    const device float* x [[buffer(0)]], const device float* w [[buffer(1)]],
    const device float* bias [[buffer(2)]], device float* y [[buffer(3)]],
    constant Ltx2ConvT1dParams& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint t_out = at.x, co = at.y;
  if (t_out >= p.l_out || co >= p.c_out || p.c_in == 0 || p.l_in == 0 || p.k == 0) return;
  if (p.stride == 0 || p.groups == 0 || (p.c_in % p.groups) != 0 || (p.c_out % p.groups) != 0) return;
  const uint in_g = p.c_in / p.groups;
  const uint out_g = p.c_out / p.groups;
  const uint g = co / out_g;
  const uint co_loc = co - g * out_g;
  const uint ci0 = g * in_g;
  const int base = int(t_out) + p.pad;
  int rem = base % int(p.stride);
  if (rem < 0) rem += int(p.stride);
  float acc = p.has_bias != 0 ? bias[co] : 0.0f;
  for (uint ci = 0; ci < in_g; ci++) {
    const device float* xc = x + ulong(ci0 + ci) * p.l_in;
    const device float* wc = w + (ulong(ci0 + ci) * out_g + co_loc) * p.k;
    for (int ki = rem; ki < int(p.k); ki += int(p.stride)) {
      const int t_in = (base - ki) / int(p.stride);
      if (t_in >= 0 && t_in < int(p.l_in)) acc = fma(xc[t_in], wc[ki], acc);
    }
  }
  y[ulong(co) * p.l_out + t_out] = acc;
}

struct Ltx2Up1dParams {
  uint channels;
  uint l_in;
  uint l_out;
  uint k;
  uint stride;
  uint pad_rep;
  uint crop_left;
  float gain;
};

// FP32 UpSample1d: replicate pad (pad_rep, pad_rep) + gain * depthwise ConvTranspose1d + crop [crop_left:-right].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_upsample1d_f32(
    const device float* x [[buffer(0)]], const device float* filt [[buffer(1)]],
    device float* y [[buffer(2)]], constant Ltx2Up1dParams& p [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint t_out = at.x, c = at.y;
  if (t_out >= p.l_out || c >= p.channels || p.l_in == 0 || p.k == 0 || p.stride == 0) return;
  const int t_raw = int(t_out) + int(p.crop_left);
  int rem = t_raw % int(p.stride);
  if (rem < 0) rem += int(p.stride);
  const int pad_lim = int(p.l_in + 2 * p.pad_rep);
  const device float* xc = x + ulong(c) * p.l_in;
  float acc = 0.0f;
  for (int ki = rem; ki < int(p.k); ki += int(p.stride)) {
    const int t_pad = (t_raw - ki) / int(p.stride);
    if (t_pad >= 0 && t_pad < pad_lim) {
      const int ti = clamp(t_pad - int(p.pad_rep), 0, int(p.l_in) - 1);
      acc = fma(xc[ti], filt[ki], acc);
    }
  }
  y[ulong(c) * p.l_out + t_out] = acc * p.gain;
}

struct Ltx2SnakeParams {
  uint channels;
  uint length;
  uint logscale;
};

// FP32 SnakeBeta: y = x + sin(x * exp(a))^2 / (exp(b) + 1e-9) when logscale!=0 (in-place safe).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_snakebeta_f32(
    const device float* x [[buffer(0)]], const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]], device float* y [[buffer(3)]],
    constant Ltx2SnakeParams& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint t = at.x, c = at.y;
  if (t >= p.length || c >= p.channels) return;
  const float a = p.logscale != 0 ? metal::precise::exp(alpha[c]) : alpha[c];
  const float b = p.logscale != 0 ? metal::precise::exp(beta[c]) : beta[c];
  const ulong idx = ulong(c) * p.length + t;
  const float v = x[idx];
  const float s = metal::precise::sin(v * a);
  y[idx] = v + (s * s) / (b + 1e-9f);
}

struct Ltx2Down1dParams {
  uint channels;
  uint l_in;
  uint l_out;
  uint k;
  uint stride;
  uint pad_left;
};

// FP32 DownSample1d: replicate pad (pad_left=5, right=6) + stride-2 depthwise Conv1d.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_downsample1d_f32(
    const device float* x [[buffer(0)]], const device float* filt [[buffer(1)]],
    device float* y [[buffer(2)]], constant Ltx2Down1dParams& p [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint t_out = at.x, c = at.y;
  if (t_out >= p.l_out || c >= p.channels || p.l_in == 0 || p.k == 0 || p.stride == 0) return;
  const device float* xc = x + ulong(c) * p.l_in;
  const int base = int(t_out) * int(p.stride) - int(p.pad_left);
  float acc = 0.0f;
  for (uint ki = 0; ki < p.k; ki++) {
    const int ti = clamp(base + int(ki), 0, int(p.l_in) - 1);
    acc = fma(xc[ti], filt[ki], acc);
  }
  y[ulong(c) * p.l_out + t_out] = acc;
}

struct Ltx2MelPostParams {
  uint batch;
  uint n_freq;
  uint n_mels;
  uint t_frames;
  float clamp_min;
};

// FP32 MelSTFT post: mag = sqrt(re^2 + im^2), log_mel = log(max(mel_basis @ mag, clamp_min)).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_mel_stft_post_f32(
    const device float* stft [[buffer(0)]], const device float* mel_basis [[buffer(1)]],
    device float* log_mel [[buffer(2)]], constant Ltx2MelPostParams& p [[buffer(3)]],
    uint3 at [[thread_position_in_grid]]) {
  const uint t = at.x, m = at.y, b = at.z;
  if (t >= p.t_frames || m >= p.n_mels || b >= p.batch || p.n_freq == 0) return;
  const ulong base = ulong(b) * (2 * p.n_freq) * p.t_frames;
  const device float* mb = mel_basis + ulong(m) * p.n_freq;
  float acc = 0.0f;
  for (uint f = 0; f < p.n_freq; f++) {
    const float re = stft[base + ulong(f) * p.t_frames + t];
    const float im = stft[base + ulong(p.n_freq + f) * p.t_frames + t];
    const float mag = metal::precise::sqrt(fma(re, re, im * im));
    acc = fma(mb[f], mag, acc);
  }
  log_mel[(ulong(b) * p.n_mels + m) * p.t_frames + t] = metal::precise::log(max(acc, p.clamp_min));
}

struct Ltx2Hann3xParams {
  uint channels;
  uint l_in;
  uint l_out;
  uint bwe_stride;
  uint k;
  uint stride;
  uint pad_rep;
  uint crop_left;
  uint has_bwe;
  float gain;
};

// FP32 43-tap 3x Hann-sinc upsample (rep 7,7; gain 3; crop [42:-40]), add BWE residual, clamp [-1,1], interleave.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_hann_sinc_3x_add_clamp_f32(
    const device float* x_16k [[buffer(0)]], const device float* filt [[buffer(1)]],
    const device float* bwe_res [[buffer(2)]], device float* pcm_out [[buffer(3)]],
    constant Ltx2Hann3xParams& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint t_out = at.x, ch = at.y;
  if (t_out >= p.l_out || ch >= p.channels || p.l_in == 0 || p.k == 0 || p.stride == 0) return;
  const int t_raw = int(t_out) + int(p.crop_left);
  int rem = t_raw % int(p.stride);
  if (rem < 0) rem += int(p.stride);
  const int pad_lim = int(p.l_in + 2 * p.pad_rep);
  const device float* xc = x_16k + ulong(ch) * p.l_in;
  float up = 0.0f;
  for (int ki = rem; ki < int(p.k); ki += int(p.stride)) {
    const int t_pad = (t_raw - ki) / int(p.stride);
    if (t_pad >= 0 && t_pad < pad_lim) {
      const int ti = clamp(t_pad - int(p.pad_rep), 0, int(p.l_in) - 1);
      up = fma(xc[ti], filt[ki], up);
    }
  }
  float val = up * p.gain;
  if (p.has_bwe != 0) val += bwe_res[ulong(ch) * p.bwe_stride + t_out];
  pcm_out[ulong(t_out) * p.channels + ch] = clamp(val, -1.0f, 1.0f);
}

// Elementwise FP32 add: dst[i] = a[i] + b[i] (in-place safe).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_add_f32(
    const device float* a [[buffer(0)]], const device float* b [[buffer(1)]],
    device float* dst [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  dst[i] = a[i] + b[i];
}

struct Ltx2ScaleClampParams {
  uint count;
  float scale;
  float lo;
  float hi;
};

// Elementwise FP32 scale + clamp: dst[i] = clamp(x[i] * scale, lo, hi) (in-place safe).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_scale_clamp_f32(
    const device float* x [[buffer(0)]], device float* dst [[buffer(1)]],
    constant Ltx2ScaleClampParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.count) return;
  dst[i] = clamp(x[i] * p.scale, p.lo, p.hi);
}

struct Ltx2PadRightParams {
  uint channels;
  uint l_in;
  uint l_out;
};

// Zero-pad FP32 [channels, l_in] on the right to [channels, l_out].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_pad_right_f32(
    const device float* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant Ltx2PadRightParams& p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.l_out || at.y >= p.channels) return;
  dst[ulong(at.y) * p.l_out + at.x] = at.x < p.l_in ? src[ulong(at.y) * p.l_in + at.x] : 0.0f;
}
