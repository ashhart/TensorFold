// SpectroStream FP32 streaming Metal kernels: coalesced simdgroup Conv2D/Conv2DTranspose, shortcuts, stereo, RVQ.
#include "mrt3_common.h"

struct Conv2dArgs {
  uint T_in, T_out, F_in, F_out, C_in, C_out;
  uint kt, kf, st, sf, pad_f, hist_len, pre_elu, add_res;
};

// Coalesced causal Conv2D: w laid out [C_out, kt, kf, C_in], 1 simdgroup (32 lanes) per (co, fo, to), 4 sg/group.
[[max_total_threads_per_threadgroup(128)]] kernel void mrt3_conv2d_causal_f32(
    device const float* x [[buffer(0)]], device const float* hist [[buffer(1)]],
    device const float* w [[buffer(2)]], device const float* b [[buffer(3)]], device float* y [[buffer(4)]],
    constant Conv2dArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint co = tg.x * 4 + sg;
  const uint fo = tg.y, to = tg.z;
  if (co >= a.C_out || fo >= a.F_out || to >= a.T_out) return;
  const uint total_t = a.hist_len + a.T_in;
  const int t_start = int(to * a.st);
  const int f_start = int(fo * a.sf) - int(a.pad_f);
  const ulong w_co = (ulong)co * a.kt * a.kf * a.C_in;
  float acc = 0.0f;
  for (uint dt = 0; dt < a.kt; ++dt) {
    const int ti = t_start + int(dt);
    if (ti < 0 || uint(ti) >= total_t) continue;
    device const float* row_t = (uint(ti) < a.hist_len)
                                    ? hist + (ulong)uint(ti) * a.F_in * a.C_in
                                    : x + (ulong)(uint(ti) - a.hist_len) * a.F_in * a.C_in;
    for (uint df = 0; df < a.kf; ++df) {
      const int fi = f_start + int(df);
      if (fi < 0 || uint(fi) >= a.F_in) continue;
      device const float* px = row_t + (ulong)uint(fi) * a.C_in;
      device const float* pw = w + w_co + (ulong)(dt * a.kf + df) * a.C_in;
      for (uint ci = lane; ci < a.C_in; ci += 32) {
        const float v = a.pre_elu ? mrt3_elu(px[ci]) : px[ci];
        acc = fma(v, pw[ci], acc);
      }
    }
  }
  const float sum = simd_sum(acc);
  if (lane == 0) {
    const ulong out_i = ((ulong)to * a.F_out + fo) * a.C_out + co;
    const float val = sum + b[co];
    y[out_i] = a.add_res ? (y[out_i] + val) : val;
  }
}

// Coalesced causal Conv2DTranspose: w laid out [C_out, kt, kf, C_in], 1 simdgroup per (co, fo, to), 4 sg/group.
[[max_total_threads_per_threadgroup(128)]] kernel void mrt3_conv2d_transpose_f32(
    device const float* x [[buffer(0)]], device const float* hist [[buffer(1)]],
    device const float* w [[buffer(2)]], device const float* b [[buffer(3)]], device float* y [[buffer(4)]],
    constant Conv2dArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint co = tg.x * 4 + sg;
  const uint fo = tg.y, to = tg.z;
  if (co >= a.C_out || fo >= a.F_out || to >= a.T_out) return;
  const uint total_t = a.hist_len + a.T_in;
  const int base_t = int(a.hist_len * a.st) + int(to);
  const ulong w_co = (ulong)co * a.kt * a.kf * a.C_in;
  float acc = 0.0f;
  for (uint dt = 0; dt < a.kt; ++dt) {
    const int num_t = base_t - int(dt);
    if (num_t < 0 || (num_t % int(a.st)) != 0) continue;
    const uint ti = uint(num_t / int(a.st));
    if (ti >= total_t) continue;
    device const float* row_t = (ti < a.hist_len)
                                    ? hist + (ulong)ti * a.F_in * a.C_in
                                    : x + (ulong)(ti - a.hist_len) * a.F_in * a.C_in;
    for (uint df = 0; df < a.kf; ++df) {
      const int num_f = int(fo + a.pad_f) - int(df);
      if (num_f < 0 || (num_f % int(a.sf)) != 0) continue;
      const uint fi = uint(num_f / int(a.sf));
      if (fi >= a.F_in) continue;
      device const float* px = row_t + (ulong)fi * a.C_in;
      device const float* pw = w + w_co + (ulong)(dt * a.kf + df) * a.C_in;
      for (uint ci = lane; ci < a.C_in; ci += 32) {
        const float v = a.pre_elu ? mrt3_elu(px[ci]) : px[ci];
        acc = fma(v, pw[ci], acc);
      }
    }
  }
  const float sum = simd_sum(acc);
  if (lane == 0) {
    const ulong out_i = ((ulong)to * a.F_out + fo) * a.C_out + co;
    const float val = sum + b[co];
    y[out_i] = a.add_res ? (y[out_i] + val) : val;
  }
}

struct ShiftHistArgs {
  uint hist_len, T_in, stride_elems;
};

// Shift causal history buffer forward by T_in frames (single thread per elem, forward order is race-free).
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_shift_hist_f32(
    device float* hist [[buffer(0)]], device const float* x [[buffer(1)]],
    constant ShiftHistArgs& a [[buffer(2)]], uint elem [[thread_position_in_grid]]) {
  if (elem >= a.stride_elems) return;
  const uint total = a.hist_len + a.T_in;
  for (uint t = 0; t < a.hist_len; ++t) {
    const uint src_t = total - a.hist_len + t;
    const float v = (src_t < a.hist_len) ? hist[(ulong)src_t * a.stride_elems + elem]
                                         : x[(ulong)(src_t - a.hist_len) * a.stride_elems + elem];
    hist[(ulong)t * a.stride_elems + elem] = v;
  }
}

struct ShortcutArgs {
  uint T_in, T_out, F_in, F_out, C_in, C_out, st, sf, has_proj;
};

// Encoder shortcut: AvgPool2D(st, sf) + optional 1x1 conv (w [C_out, C_in]) + residual add into y.
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_shortcut_down_f32(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]], constant ShortcutArgs& a [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
  const uint co = at.x, fo = at.y, to = at.z;
  if (co >= a.C_out || fo >= a.F_out || to >= a.T_out) return;
  const float inv = 1.0f / float(a.st * a.sf);
  float acc = a.has_proj ? b[co] : 0.0f;
  if (a.has_proj) {
    device const float* pw = w + (ulong)co * a.C_in;
    for (uint ci = 0; ci < a.C_in; ++ci) {
      float p = 0.0f;
      for (uint dt = 0; dt < a.st; ++dt) {
        for (uint df = 0; df < a.sf; ++df) {
          const uint ti = min(to * a.st + dt, a.T_in - 1);
          const uint fi = min(fo * a.sf + df, a.F_in - 1);
          p += x[((ulong)ti * a.F_in + fi) * a.C_in + ci];
        }
      }
      acc = fma(p * inv, pw[ci], acc);
    }
  } else {
    float p = 0.0f;
    for (uint dt = 0; dt < a.st; ++dt) {
      for (uint df = 0; df < a.sf; ++df) {
        const uint ti = min(to * a.st + dt, a.T_in - 1);
        const uint fi = min(fo * a.sf + df, a.F_in - 1);
        p += x[((ulong)ti * a.F_in + fi) * a.C_in + co];
      }
    }
    acc = p * inv;
  }
  y[((ulong)to * a.F_out + fo) * a.C_out + co] += acc;
}

// Decoder shortcut: optional 1x1 conv (w [C_out, C_in]) + nearest Upsample2D(st, sf) + residual add into y.
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_shortcut_up_f32(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]], constant ShortcutArgs& a [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
  const uint co = at.x, fo = at.y, to = at.z;
  if (co >= a.C_out || fo >= a.F_out || to >= a.T_out) return;
  const uint ti = min(to / a.st, a.T_in - 1);
  const uint fi = min(fo / a.sf, a.F_in - 1);
  device const float* px = x + ((ulong)ti * a.F_in + fi) * a.C_in;
  float acc = 0.0f;
  if (a.has_proj) {
    device const float* pw = w + (ulong)co * a.C_in;
    acc = b[co];
    for (uint ci = 0; ci < a.C_in; ++ci) acc = fma(px[ci], pw[ci], acc);
  } else {
    acc = px[co];
  }
  y[((ulong)to * a.F_out + fo) * a.C_out + co] += acc;
}

struct StereoArgs {
  uint rows, half_c;
};

// Concatenate two [rows, half_c] stereo group tensors along channels into [rows, 2 * half_c] on GPU.
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_stereo_concat_f32(
    device const float* g0 [[buffer(0)]], device const float* g1 [[buffer(1)]], device float* dst [[buffer(2)]],
    constant StereoArgs& a [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  const uint c = at.x, r = at.y;
  if (c >= a.half_c || r >= a.rows) return;
  const ulong src_i = (ulong)r * a.half_c + c;
  const ulong dst_r = (ulong)r * (2u * a.half_c);
  dst[dst_r + c] = g0[src_i];
  dst[dst_r + a.half_c + c] = g1[src_i];
}

// Split [rows, 2 * half_c] along channels into two [rows, half_c] stereo group tensors on GPU.
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_stereo_split_f32(
    device const float* src [[buffer(0)]], device float* g0 [[buffer(1)]], device float* g1 [[buffer(2)]],
    constant StereoArgs& a [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  const uint c = at.x, r = at.y;
  if (c >= a.half_c || r >= a.rows) return;
  const ulong src_r = (ulong)r * (2u * a.half_c);
  const ulong dst_i = (ulong)r * a.half_c + c;
  g0[dst_i] = src[src_r + c];
  g1[dst_i] = src[src_r + a.half_c + c];
}

struct RvqArgs {
  uint num_levels, codebook_size, dim;
};

// Decode `num_levels` (12) RVQ codes into one 256-d FP32 embedding vector by summing quantizer[l, code[l], :].
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_rvq_decode_f32(
    device const uint* codes [[buffer(0)]], device const float* table [[buffer(1)]], device float* out [[buffer(2)]],
    constant RvqArgs& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= a.dim) return;
  float acc = 0.0f;
  for (uint l = 0; l < a.num_levels; ++l) {
    const ulong idx = ((ulong)l * a.codebook_size + codes[l]) * a.dim + i;
    acc += table[idx];
  }
  out[i] = acc;
}

// Encode one 256-d FP32 vector into `num_levels` (8) RVQ codes via greedy sequential L2 nearest-codebook search.
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_rvq_encode_f32(
    device const float* latent [[buffer(0)]], device const float* table [[buffer(1)]],
    device uint* out_codes [[buffer(2)]], constant RvqArgs& a [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float resid[256];
  threadgroup float best_d[256];
  threadgroup uint best_i[256];
  if (t < a.dim) resid[t] = latent[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint l = 0; l < a.num_levels; ++l) {
    float md = INFINITY;
    uint mi = 0;
    const ulong base_l = (ulong)l * a.codebook_size * a.dim;
    for (uint c = t; c < a.codebook_size; c += nt) {
      device const float* cb = table + base_l + (ulong)c * a.dim;
      float d2 = 0.0f;
      for (uint j = 0; j < a.dim; ++j) {
        const float diff = resid[j] - cb[j];
        d2 = fma(diff, diff, d2);
      }
      if (d2 < md) {
        md = d2;
        mi = c;
      }
    }
    best_d[t] = md;
    best_i[t] = mi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      float gd = INFINITY;
      uint gi = 0;
      for (uint k = 0; k < nt; ++k) {
        if (best_d[k] < gd || (best_d[k] == gd && best_i[k] < gi)) {
          gd = best_d[k];
          gi = best_i[k];
        }
      }
      out_codes[l] = gi;
      best_i[0] = gi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chosen = best_i[0];
    if (t < a.dim) resid[t] -= table[base_l + (ulong)chosen * a.dim + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
