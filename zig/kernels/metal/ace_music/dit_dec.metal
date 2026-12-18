// DiT refiner, DiT input/pack helpers, DSpark Markov bias, and EAR-VAE2 decoder kernels.
struct RefinerArgs { uint audio_len, audio_start, H, D, q_stride, reverse_q, total_rows; float scale; };
[[max_total_threads_per_threadgroup(256)]]
kernel void am_dit_refiner(
    device const bf16* Q [[buffer(0)]],
    device const bf16* K [[buffer(1)]],
    device const bf16* V [[buffer(2)]],
    device bf16* mixed [[buffer(3)]],
    constant RefinerArgs& a [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[32];
  threadgroup float scores[16];
  const uint t = gid.x;
  const uint h = gid.y;
  if (t >= a.audio_len || h >= a.H) return;
  const uint row = a.audio_start + t;
  const uint q_row = a.reverse_q ? (a.total_rows - 1u - row) : row;
  const uint width = a.H * a.D;
  const float inv_sqrt_d = am_rsqrt(float(a.D));
  const float qv = (tid < a.D) ? float(Q[(ulong)q_row * a.q_stride + h * a.D + tid]) : 0.0f;
  for (uint j = 0; j < 16u; ++j) {
    const float kv = (tid < a.D) ? float(K[(ulong)j * width + h * a.D + tid]) : 0.0f;
    const float s = am_block_sum(qv * kv, part, a.D >> 5, lane, sg);
    if (tid == 0) scores[j] = s * inv_sqrt_d;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float m = scores[0];
    for (uint j = 1; j < 16u; ++j) m = max(m, scores[j]);
    float total = 0.0f;
    for (uint j = 0; j < 16u; ++j) {
      scores[j] = am_exp(scores[j] - m);
      total += scores[j];
    }
    const float inv_t = 1.0f / total;
    for (uint j = 0; j < 16u; ++j) scores[j] *= inv_t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.D) {
    float acc = 0.0f;
    for (uint j = 0; j < 16u; ++j) {
      acc = fma(scores[j], float(V[(ulong)j * width + h * a.D + tid]), acc);
    }
    const ulong dst = (ulong)row * width + h * a.D + tid;
    mixed[dst] = bf16(float(mixed[dst]) + float(bf16(acc * a.scale)));
  }
}

struct SinTimeArgs { float t; };
kernel void am_dit_time_sin(
    device bf16* out [[buffer(0)]],
    constant SinTimeArgs& a [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= 128u) return;
  const float freq = am_exp(-am_log(10000.0f) * float(i) / 128.0f);
  const float arg = a.t * freq;
  out[i] = bf16(am_cos(arg));
  out[i + 128u] = bf16(am_sin(arg));
}

struct SiluArgs { uint n; };
kernel void am_silu_bf16(
    device bf16* x [[buffer(0)]],
    constant SiluArgs& a [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= a.n) return;
  x[i] = bf16(am_silu(float(x[i])));
}

struct PackDitArgs { uint Lp, Ll, La, D; };
kernel void am_dit_pack(
    device const bf16* prompt_h [[buffer(0)]],
    device const bf16* lyric_h [[buffer(1)]],
    device const bf16* vocal [[buffer(2)]],
    device const bf16* time_h [[buffer(3)]],
    device const bf16* audio_static [[buffer(4)]],
    device const bf16* audio_dyn [[buffer(5)]],
    device bf16* packed [[buffer(6)]],
    constant PackDitArgs& a [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x;
  const uint row = gid.y;
  const uint total = a.Lp + a.Ll + 2u + a.La;
  if (col >= a.D || row >= total) return;
  bf16 v;
  if (row < a.Lp) {
    v = prompt_h[(ulong)row * a.D + col];
  } else if (row < a.Lp + a.Ll) {
    v = lyric_h[(ulong)(row - a.Lp) * a.D + col];
  } else if (row == a.Lp + a.Ll) {
    v = vocal[col];
  } else if (row == a.Lp + a.Ll + 1u) {
    v = time_h[col];
  } else {
    const ulong ar = (ulong)(row - a.Lp - a.Ll - 2u) * a.D + col;
    v = bf16(float(audio_static[ar]) + float(audio_dyn[ar]));
  }
  packed[(ulong)row * a.D + col] = v;
}

// Writes static audio features [src_emb, mask_emb, time_emb] into columns [D..4*D] of [La, 4*D].
struct Cat4Args { uint La, D; };
kernel void am_dit_cat4_static(
    device const bf16* src_emb [[buffer(0)]],
    device const bf16* mask_tbl [[buffer(1)]],
    device const bf16* time_tbl [[buffer(2)]],
    device const uint* mask_ids [[buffer(3)]],
    device const uint* time_ids [[buffer(4)]],
    device bf16* out4 [[buffer(5)]],
    constant Cat4Args& a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x;
  const uint row = gid.y;
  if (col >= a.D || row >= a.La) return;
  const ulong base = (ulong)row * (4u * a.D);
  out4[base + a.D + col] = src_emb[(ulong)row * a.D + col];
  out4[base + 2u * a.D + col] = mask_tbl[(ulong)mask_ids[row] * a.D + col];
  out4[base + 3u * a.D + col] = time_tbl[(ulong)time_ids[row] * a.D + col];
}

// Copies [T, D] tapped hidden state into column slice [slot*D .. (slot+1)*D] of [T, n_slots*D].
struct CopyTapArgs { uint T, D, slot, n_slots; };
kernel void am_copy_tap(
    device const bf16* src [[buffer(0)]],
    device bf16* dst [[buffer(1)]],
    constant CopyTapArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x;
  const uint row = gid.y;
  if (col >= a.D || row >= a.T) return;
  dst[(ulong)row * (a.n_slots * a.D) + a.slot * a.D + col] = src[(ulong)row * a.D + col];
}

// DSpark Markov rank-256 bias: logits[j] += dot(markov_w2[row_id], markov_w1[prev_tok]).
struct MarkovArgs { uint n, rank, prev_tok, use_subset; };
[[max_total_threads_per_threadgroup(256)]]
kernel void am_dspark_markov(
    device const bf16* w1 [[buffer(0)]],
    device const bf16* w2 [[buffer(1)]],
    device const uint* indices [[buffer(2)]],
    device float* logits [[buffer(3)]],
    constant MarkovArgs& a [[buffer(4)]],
    uint j [[thread_position_in_grid]]) {
  if (j >= a.n) return;
  const uint row_id = a.use_subset ? indices[j] : j;
  device const bf16* v1 = w1 + (ulong)a.prev_tok * a.rank;
  device const bf16* v2 = w2 + (ulong)row_id * a.rank;
  float acc = 0.0f;
  for (uint r = 0; r < a.rank; ++r) acc = fma(float(v2[r]), float(v1[r]), acc);
  logits[j] += acc;
}

// Audio Decoder: SnakeBeta1d on [T, C] FP32 (per-channel alpha and inverse_beta).
struct Snake1dArgs { uint T, C; };
kernel void am_snake1d(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Snake1dArgs& a [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= a.T * a.C) return;
  const uint c = idx % a.C;
  const float xv = x[idx];
  const float s = am_sin(xv * alpha[c]);
  y[idx] = fma(inv_beta[c] * s, s, xv);
}

// Audio Decoder: SnakeBeta2d on [T, F, C] FP32 (per-frequency-bin alpha and inverse_beta).
struct Snake2dArgs { uint T, F, C; };
kernel void am_snake2d(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Snake2dArgs& a [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = a.T * a.F * a.C;
  if (idx >= total) return;
  const uint f = (idx / a.C) % a.F;
  const float xv = x[idx];
  const float s = am_sin(xv * alpha[f]);
  y[idx] = fma(inv_beta[f] * s, s, xv);
}

// Reshapes bottleneck [T, 8192] (stored as [T, 1024, 8]) to NHWC [T, 8, 1024].
struct ReshapeBnArgs { uint T, C, F; };
kernel void am_bottleneck_to_2d(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant ReshapeBnArgs& a [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = a.T * a.F * a.C;
  if (idx >= total) return;
  const uint c = idx % a.C;
  const uint tf = idx / a.C;
  const uint f = tf % a.F;
  const uint t = tf / a.F;
  out[idx] = in[(ulong)t * (a.C * a.F) + (ulong)c * a.F + f];
}

// Splits [T, F, 2*C] into side=0 (left) or side=1 (right) [T, F, C].
struct SplitStereoArgs { uint T, F, C, side; };
kernel void am_split_stereo(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant SplitStereoArgs& a [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = a.T * a.F * a.C;
  if (idx >= total) return;
  const uint c = idx % a.C;
  const uint tf = idx / a.C;
  out[idx] = in[(ulong)tf * (2u * a.C) + a.side * a.C + c];
}

// Time-tiled im2col for Conv2d [T, F, C] -> [t_cnt*F, kT*kF*C] with symmetric pad (pT, pF).
struct Im2ColArgs { uint T, F, C, kT, kF, pT, pF, t0, t_cnt; };
kernel void am_im2col_2d(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant Im2ColArgs& a [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const uint K = a.kT * a.kF * a.C;
  const uint total = a.t_cnt * a.F * K;
  if (idx >= total) return;
  const uint k_idx = idx % K;
  const uint pixel = idx / K;
  const uint lt = pixel / a.F;
  const uint f = pixel % a.F;
  const uint c = k_idx % a.C;
  const uint tap = k_idx / a.C;
  const uint kt = tap / a.kF;
  const uint kf = tap % a.kF;
  const int it = int(a.t0 + lt) + int(kt) - int(a.pT);
  const int ifreq = int(f) + int(kf) - int(a.pF);
  float v = 0.0f;
  if (it >= 0 && it < int(a.T) && ifreq >= 0 && ifreq < int(a.F)) {
    v = x[((ulong)it * a.F + uint(ifreq)) * a.C + c];
  }
  col[idx] = v;
}

// Time-tiled im2col for one ConvTranspose2d phase (shift_t, shift_f): [t_cnt*F, nt*nf*C].
struct Im2ColPhaseArgs { uint T, F, C, nt, nf, t0, t_cnt; int shift_t, shift_f; };
kernel void am_im2col_phase(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant Im2ColPhaseArgs& a [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
  const uint K = a.nt * a.nf * a.C;
  const uint total = a.t_cnt * a.F * K;
  if (idx >= total) return;
  const uint k_idx = idx % K;
  const uint pixel = idx / K;
  const uint lt = pixel / a.F;
  const uint q_f = pixel % a.F;
  const uint c = k_idx % a.C;
  const uint tap = k_idx / a.C;
  const uint mt = tap / a.nf;
  const uint mf = tap % a.nf;
  const int it = int(a.t0 + lt) + a.shift_t - int(mt);
  const int ifreq = int(q_f) + a.shift_f - int(mf);
  float v = 0.0f;
  if (it >= 0 && it < int(a.T) && ifreq >= 0 && ifreq < int(a.F)) {
    v = x[((ulong)it * a.F + uint(ifreq)) * a.C + c];
  }
  col[idx] = v;
}

// Scatters one time-tiled phase output [t_cnt, F_in, C] + shortcut + tconv bias into [T_in*sT, F_in*sF, C].
struct ScatterPhaseArgs { uint T_in, F_in, C, sT, sF, rt, rf, t0, t_cnt; };
kernel void am_scatter_phase(
    device const float* phase_out [[buffer(0)]],
    device const float* shortcut [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant ScatterPhaseArgs& a [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = a.t_cnt * a.F_in * a.C;
  if (idx >= total) return;
  const uint c = idx % a.C;
  const uint pixel = idx / a.C;
  const uint lt = pixel / a.F_in;
  const uint qf = pixel % a.F_in;
  const uint qt = a.t0 + lt;
  const uint ot = qt * a.sT + a.rt;
  const uint of = qf * a.sF + a.rf;
  const uint F_out = a.F_in * a.sF;
  const ulong sc_idx = ((ulong)qt * a.F_in + qf) * a.C + c;
  dst[((ulong)ot * F_out + of) * a.C + c] = phase_out[idx] + shortcut[sc_idx] + bias[c];
}

// Direct 7x7 output convolution (C_in=128 -> C_out=2, pad=3) avoiding large im2col buffer on 512x2048.
struct OutConvArgs { uint T, F, C_in; };
kernel void am_output_conv7x7(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant OutConvArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint f = gid.x;
  const uint t = gid.y;
  if (f >= a.F || t >= a.T) return;
  float acc0 = bias[0];
  float acc1 = bias[1];
  const uint stride_w = 49u * a.C_in;
  for (int kt = 0; kt < 7; ++kt) {
    const int it = int(t) + kt - 3;
    if (it < 0 || it >= int(a.T)) continue;
    for (int kf = 0; kf < 7; ++kf) {
      const int ifreq = int(f) + kf - 3;
      if (ifreq < 0 || ifreq >= int(a.F)) continue;
      device const float* xp = x + ((ulong)it * a.F + uint(ifreq)) * a.C_in;
      const uint w_off = (uint(kt) * 7u + uint(kf)) * a.C_in;
      device const float* w0 = w + w_off;
      device const float* w1 = w + stride_w + w_off;
      for (uint c = 0; c < a.C_in; ++c) {
        const float xv = xp[c];
        acc0 = fma(xv, w0[c], acc0);
        acc1 = fma(xv, w1[c], acc1);
      }
    }
  }
  const ulong out_idx = ((ulong)t * a.F + f) * 2u;
  y[out_idx + 0u] = acc0;
  y[out_idx + 1u] = acc1;
}
