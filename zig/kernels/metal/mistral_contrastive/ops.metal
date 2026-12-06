// Mistral-Contrastive elementwise, norm, RoPE, unfold and pool kernels (precise math, after core/activations.metal).

struct RmsArgs {
  uint width;
  float eps;
};

struct LnArgs {
  uint width;
  float eps;
};

struct Rope1dArgs {
  uint rows;
  uint heads;
  uint head_dim;
  uint row_offset;
  float theta;
};

struct Rope2dArgs {
  uint rows;
  uint frame_rows;
  uint gw;
  uint heads;
  uint head_dim;
  float theta;
};

struct Rope3dArgs {
  uint rows;
  uint mh;
  uint mw;
  uint heads;
  uint head_dim;
  float theta;
};

struct UnfoldArgs {
  uint frames;
  uint mh;
  uint mw;
  uint dim;
};

struct AmaxArgs {
  uint rows;
  uint dim;
};

inline float mc_sum(float v, threadgroup float* part, uint sg, uint lane) {
  v = simd_sum(v);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float s = (lane < 8) ? part[lane] : 0.0f;
    s = simd_sum(s);
    if (lane == 0) part[0] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return part[0];
}

inline float mc_erf(float value) {
  const float a = fabs(value), t = 1.0f / (1.0f + 0.3275911f * a);
  const float poly =
      t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  const float res = 1.0f - poly * metal::precise::exp(-a * a);
  return value < 0.0f ? -res : res;
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_embed_rows(const device bfloat* table [[buffer(0)]], const device uint* tokens [[buffer(1)]],
                              device bfloat* out [[buffer(2)]], constant uint& dim [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= dim) return;
  out[ulong(gid.y) * dim + gid.x] = table[ulong(tokens[gid.y]) * dim + gid.x];
}

// RMSNorm matching F.rms_norm(x.float()).type_as(x) * weight (bf16 cast before scaling).
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_rms_norm(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                            device bfloat* y [[buffer(2)]], constant RmsArgs& p [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const device bfloat* xr = x + ulong(row) * p.width;
  device bfloat* yr = y + ulong(row) * p.width;
  float s = 0.0f;
  for (uint i = t; i < p.width; i += 256) {
    const float v = float(xr[i]);
    s += v * v;
  }
  threadgroup float part[8];
  const float inv = metal::precise::rsqrt(mc_sum(s, part, sg, lane) / float(p.width) + p.eps);
  for (uint i = t; i < p.width; i += 256) {
    const bfloat normed = bfloat(float(xr[i]) * inv);
    yr[i] = bfloat(float(normed) * float(w[i]));
  }
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_layer_norm(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                              const device bfloat* b [[buffer(2)]], device bfloat* y [[buffer(3)]],
                              constant LnArgs& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const device bfloat* xr = x + ulong(row) * p.width;
  device bfloat* yr = y + ulong(row) * p.width;
  float s = 0.0f;
  for (uint i = t; i < p.width; i += 256) s += float(xr[i]);
  threadgroup float part[8];
  const float mean = mc_sum(s, part, sg, lane) / float(p.width);
  float sq = 0.0f;
  for (uint i = t; i < p.width; i += 256) {
    const float d = float(xr[i]) - mean;
    sq += d * d;
  }
  const float inv = metal::precise::rsqrt(mc_sum(sq, part, sg, lane) / float(p.width) + p.eps);
  for (uint i = t; i < p.width; i += 256) {
    yr[i] = bfloat((float(xr[i]) - mean) * inv * float(w[i]) + float(b[i]));
  }
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_rope_1d_interleaved(device bfloat* qk [[buffer(0)]], constant Rope1dArgs& p [[buffer(1)]],
                                       uint3 gid [[thread_position_in_grid]]) {
  const uint half_dim = p.head_dim / 2;
  if (gid.x >= half_dim || gid.y >= p.heads || gid.z >= p.rows) return;
  const float freq = metal::precise::pow(p.theta, -float(2 * gid.x) / float(p.head_dim));
  const float angle = float(p.row_offset + gid.z) * freq;
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  const ulong idx = (ulong(gid.z) * p.heads + gid.y) * p.head_dim + 2 * gid.x;
  const float x0 = float(qk[idx]), x1 = float(qk[idx + 1]);
  qk[idx] = bfloat(x0 * c - x1 * s);
  qk[idx + 1] = bfloat(x0 * s + x1 * c);
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_rope_2d_interleaved(device bfloat* qk [[buffer(0)]], constant Rope2dArgs& p [[buffer(1)]],
                                       uint3 gid [[thread_position_in_grid]]) {
  const uint half_dim = p.head_dim / 2;
  if (gid.x >= half_dim || gid.y >= p.heads || gid.z >= p.rows) return;
  const uint qh = half_dim / 2;
  const uint local = gid.z % p.frame_rows;
  const uint gy = local / p.gw;
  const uint gx = local % p.gw;
  const uint pos = (gid.x < qh) ? gy : gx;
  const uint freq_idx = (gid.x < qh) ? (2 * gid.x) : (2 * (gid.x - qh) + 1);
  const float freq = metal::precise::pow(p.theta, -float(2 * freq_idx) / float(p.head_dim));
  const float angle = float(pos) * freq;
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);
  const ulong idx = (ulong(gid.z) * p.heads + gid.y) * p.head_dim + 2 * gid.x;
  const float x0 = float(qk[idx]), x1 = float(qk[idx + 1]);
  qk[idx] = bfloat(x0 * c - x1 * s);
  qk[idx + 1] = bfloat(x0 * s + x1 * c);
}

// Temporal 3D rotate-half RoPE: casts cos/sin to bfloat before multiplying halves.
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_rope_3d_rotate_half(device bfloat* qk [[buffer(0)]], constant Rope3dArgs& p [[buffer(1)]],
                                       uint3 gid [[thread_position_in_grid]]) {
  const uint half_dim = p.head_dim / 2;
  if (gid.x >= half_dim || gid.y >= p.heads || gid.z >= p.rows) return;
  const uint n_h = half_dim / 3;
  const uint n_w = half_dim / 3;
  const uint n_t = half_dim - n_h - n_w;
  const uint area = p.mh * p.mw;
  const uint frame = gid.z / area;
  const uint patch = gid.z % area;
  const uint py = patch / p.mw;
  const uint px = patch % p.mw;
  uint pos = px, fi = gid.x - n_t - n_h, nf = n_w;
  if (gid.x < n_t) {
    pos = frame;
    fi = gid.x;
    nf = n_t;
  } else if (gid.x < n_t + n_h) {
    pos = py;
    fi = gid.x - n_t;
    nf = n_h;
  }
  const float freq = metal::precise::pow(p.theta, -float(fi) / float(max(nf, 1u)));
  const float angle = float(pos) * freq;
  const float c = float(bfloat(metal::precise::cos(angle)));
  const float s = float(bfloat(metal::precise::sin(angle)));
  const ulong idx0 = (ulong(gid.z) * p.heads + gid.y) * p.head_dim + gid.x;
  const ulong idx1 = idx0 + half_dim;
  const float x0 = float(qk[idx0]), x1 = float(qk[idx1]);
  qk[idx0] = bfloat(x0 * c - x1 * s);
  qk[idx1] = bfloat(x0 * s + x1 * c);
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_swiglu(const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
                          device bfloat* out [[buffer(2)]], constant uint& count [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  out[i] = bfloat(tf_silu_bf(float(gate[i])) * float(up[i]));
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_gelu_exact(device bfloat* x [[buffer(0)]], constant uint& count [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  const float v = float(x[i]);
  x[i] = bfloat(0.5f * v * (1.0f + mc_erf(v * 0.70710678118654752f)));
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_add_residual(device bfloat* x [[buffer(0)]], const device bfloat* y [[buffer(1)]],
                                constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  x[i] = bfloat(float(x[i]) + float(y[i]));
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_add_bias(device bfloat* y [[buffer(0)]], const device bfloat* b [[buffer(1)]],
                            constant uint& width [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= width) return;
  const ulong i = ulong(at.y) * width + at.x;
  y[i] = bfloat(float(y[i]) + float(b[at.x]));
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_unfold_2x2(const device bfloat* in [[buffer(0)]], device bfloat* out [[buffer(1)]],
                              constant UnfoldArgs& p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  const uint out_w = 4 * p.dim;
  const uint per = p.mh * p.mw;
  if (at.x >= out_w || at.y >= p.frames * per) return;
  const uint d = at.x >> 2;
  const uint sub = at.x & 3u;
  const uint kh = sub >> 1;
  const uint kw = sub & 1u;
  const uint frame = at.y / per;
  const uint local = at.y % per;
  const uint mr = local / p.mw;
  const uint mc = local % p.mw;
  const uint gh = 2 * p.mh;
  const uint gw = 2 * p.mw;
  const uint src_row = frame * gh * gw + (2 * mr + kh) * gw + (2 * mc + kw);
  out[ulong(at.y) * out_w + at.x] = in[ulong(src_row) * p.dim + d];
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void mc_amax_pool(const device bfloat* x [[buffer(0)]], device bfloat* out [[buffer(1)]],
                             constant AmaxArgs& p [[buffer(2)]], uint col [[thread_position_in_grid]]) {
  if (col >= p.dim || p.rows == 0) return;
  float best = float(x[col]);
  for (uint r = 1; r < p.rows; r++) {
    const float v = float(x[ulong(r) * p.dim + col]);
    if (isnan(v) || v > best) best = v;
  }
  out[col] = bfloat(best);
}

// Small-M BF16 linear projections (mc_matvec_1..32, fp32 accumulators).
TF_BF16_MATVECS(mc)
