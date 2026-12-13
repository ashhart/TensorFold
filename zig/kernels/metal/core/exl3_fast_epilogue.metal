// Fast 4-warp rotate_in/rotate_out, fused Split-K reduce+rotate_out, and fused MoE epilogues.

inline bool tf_fast_active(const device uint* routes, constant TfExl3FastArgs& a, uint row) {
  return row < a.rows && (a.indexed ? routes[row] < a.experts : (!a.routed || routes[row] == a.expert_id));
}

inline float tf_fast_bf(ushort x) { return as_type<float>(uint(x) << 16u); }

inline ushort tf_fast_round_bf16(float x) {
  uint u = as_type<uint>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

inline float tf_fast_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }
inline float tf_fast_silu(float g) { return g / (1.0f + precise::exp(-g)); }

inline int tf_fast_e4m3_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline float tf_fast_pow2(int e) { return as_type<float>(uint(e + 127) << 23u); }

inline uint tf_fast_e4m3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  return neg ? (c | 0x80u) : c;
}

inline float tf_fast_e4m3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f;
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_fast_rotate_in(
    const device ushort* x [[buffer(0)]],
    const device ushort* su [[buffer(1)]],
    device half* rotated [[buffer(2)]],
    constant TfExl3FastArgs& a [[buffer(3)]],
    const device uint* input_ids [[buffer(4)]],
    const device uint* routes [[buffer(5)]],
    const device TfExl3FastExpert* descriptors [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * (tptg.x / 32u) + sg) * 128u;
  if (base >= a.k || !tf_fast_active(routes, a, row)) return;
  const device ushort* scales = a.indexed ? descriptors[routes[row]].su : su;
  const uint signs = a.indexed ? descriptors[routes[row]].su_signs : a.su_signs;
  const uint source = a.input_ids ? input_ids[row] : row / a.repeat;
  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = tf_fast_bf(x[ulong(source) * a.x_stride + k]) * tf_fast_scale(scales, k, signs);
  }
  tf_fast_hadamard(v, lane);
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_fast_rotate_out(
    const device float* sums [[buffer(0)]],
    const device ushort* sv [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device uint* output_ids [[buffer(5)]],
    const device uint* routes [[buffer(6)]],
    const device TfExl3FastExpert* descriptors [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * (tptg.x / 32u) + sg) * 128u;
  if (base >= a.n || !tf_fast_active(routes, a, row)) return;
  const uint id = a.indexed ? routes[row] : 0u;
  const device ushort* scales = a.indexed ? descriptors[id].sv : sv;
  const device half* biases = a.indexed ? descriptors[id].bias : bias;
  const uint signs = a.indexed ? descriptors[id].sv_signs : a.sv_signs;
  const uint has_bias = a.indexed ? descriptors[id].has_bias : a.has_bias;
  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(row) * a.n + base + lane + 32u * j];
  tf_fast_hadamard(v, lane);
  const uint dest = a.output_ids ? output_ids[row] : row;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(scales, n, signs);
    if (has_bias) out += float(biases[n]);
    const ulong at = ulong(dest) * a.y_stride + n;
    if (a.output_f32) reinterpret_cast<device float*>(y)[at] = out;
    else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_rotate_out_reduce(
    const device float* partials [[buffer(0)]],
    const device ushort* sv [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device uint* output_ids [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * (tptg.x / 32u) + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  const ulong row_off = ulong(row) * a.n + base + lane;
  float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint s = 0u; s < a.splits; ++s) {
    const device float* p = partials + ulong(s) * stride + row_off;
    v[0] += p[0u];
    v[1] += p[32u];
    v[2] += p[64u];
    v[3] += p[96u];
  }
  tf_fast_hadamard(v, lane);
  const uint dest = a.output_ids ? output_ids[row] : row;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(sv, n, a.sv_signs);
    if (a.has_bias) out += float(bias[n]);
    const ulong at = ulong(dest) * a.y_stride + n;
    if (a.output_f32) reinterpret_cast<device float*>(y)[at] = out;
    else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
  }
}

struct TfExl3RotSwiGLU {
  uint rows, k, weighted, experts, gateup_experts, up_row_off, act_quant;
  float limit;
};
static_assert(sizeof(TfExl3RotSwiGLU) == 32, "TfExl3RotSwiGLU ABI mismatch");

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_rot_swiglu_prerotate(
    const device float* sums_gate [[buffer(0)]],
    const device float* sums_up [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    const device uint* routes [[buffer(3)]],
    const device uint* gateup_routes [[buffer(4)]],
    const device TfExl3FastExpert* gateup_desc [[buffer(5)]],
    const device TfExl3FastExpert* down_desc [[buffer(6)]],
    device half* rotated [[buffer(7)]],
    constant TfExl3RotSwiGLU& d [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  if (row >= d.rows) return;
  const uint expert = (d.experts == 1u) ? 0u : routes[row];
  if (expert >= d.experts) return;
  const uint gid = gateup_routes[row];
  const uint uid = gateup_routes[row + d.up_row_off];
  if (gid >= d.gateup_experts || uid >= d.gateup_experts) return;
  const uint base = (tg.x * (tptg.x / 32u) + sg) * 128u;
  if (base >= d.k) return;

  const device TfExl3FastExpert* gd = gateup_desc + gid;
  const device TfExl3FastExpert* ud = gateup_desc + uid;
  const device TfExl3FastExpert* dd = down_desc + expert;
  const device ushort* g_sv = gd->sv;
  const device half* g_bias = gd->bias;
  const uint g_signs = gd->sv_signs, g_has_bias = gd->has_bias;
  const device ushort* u_sv = ud->sv;
  const device half* u_bias = ud->bias;
  const uint u_signs = ud->sv_signs, u_has_bias = ud->has_bias;
  const device ushort* d_su = dd->su;
  const uint d_signs = dd->su_signs;
  const float weight = (d.weighted && TF_FAST_CTL != 4) ? weights[row] : 1.0f;
  const float lim = (d.limit > 0.0f) ? (TF_FAST_CTL == 6 ? d.limit * 0.5f : d.limit) : 10.0f;

  float vg[4], vu[4];
  const ulong row_base = ulong(row) * d.k + base + lane;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    vg[j] = sums_gate[row_base + 32u * j];
    vu[j] = sums_up[row_base + 32u * j];
  }
  tf_fast_hadamard(vg, lane);
  tf_fast_hadamard(vu, lane);

  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float go = (vg[j] * 0.08838834764831845f) * tf_fast_scale(g_sv, col, g_signs);
    if (g_has_bias) go += float(g_bias[col]);
    const float g = tf_fast_clip(float(bfloat(go)), -INFINITY, lim);

    float uo = (vu[j] * 0.08838834764831845f) * tf_fast_scale(u_sv, col, u_signs);
    if (u_has_bias) uo += float(u_bias[col]);
    const float u = tf_fast_clip(float(bfloat(uo)), -lim, lim);

    float s = tf_fast_silu(g) * u;
    if (d.weighted && TF_FAST_CTL != 4) s = weight * s;
    float act_val;
    if (d.act_quant != 0u && TF_FAST_CTL != 6) {
      const float vq = float(bfloat(s));
      const float amax = simd_max(isfinite(vq) ? fabs(vq) : 0.0f);
      const float bad = simd_max(isfinite(vq) ? 0.0f : 1.0f);
      const int e = tf_fast_e4m3_exp(amax);
      const float q = tf_fast_e4m3_val(tf_fast_e4m3_code(min(fabs(vq) * tf_fast_pow2(-e), 448.0f), signbit(vq))) * tf_fast_pow2(e);
      act_val = tf_fast_bf(tf_fast_round_bf16(bad != 0.0f ? NAN : q));
    } else {
      act_val = tf_fast_bf(tf_fast_round_bf16(s));
    }
    v[j] = act_val * tf_fast_scale(d_su, col, d_signs);
  }
  tf_fast_hadamard(v, lane);
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    rotated[row_base + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
  if (TF_FAST_CTL == 7 && row == 0u && base == 0u && lane == 0u) {
    rotated[ulong(d.rows) * d.k] = half(1.0h);
  }
}

struct TfExl3RotCombine {
  uint rows, n, picks, experts, shared_stride, y_stride, has_shared, reserved;
};
static_assert(sizeof(TfExl3RotCombine) == 32, "TfExl3RotCombine ABI mismatch");

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_rot_combine(
    const device float* sums [[buffer(0)]],
    const device ushort* shared_down [[buffer(1)]],
    const device uint* route_ids [[buffer(2)]],
    const device TfExl3FastExpert* down_desc [[buffer(3)]],
    device ushort* y [[buffer(4)]],
    constant TfExl3RotCombine& d [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= d.rows || base >= d.n) return;

  threadgroup float tmp[8u][128u];
  threadgroup uint slots[8];
  threadgroup uint bad_flag;
  const ulong id_base = ulong(row) * d.picks;
  if (sg == 0u && lane == 0u) {
    uint exs[8];
    uint bad = 0u;
    for (uint a = 0u; a < d.picks; ++a) {
      slots[a] = a;
      exs[a] = route_ids[id_base + a];
      if (exs[a] >= d.experts) bad = 1u;
    }
    bad_flag = bad;
    if (!bad) {
      for (uint a = 1u; a < d.picks; ++a) {
        const uint s_cur = slots[a], e_cur = exs[a];
        uint j = a;
        while (j > 0u && exs[j - 1u] > e_cur) {
          slots[j] = slots[j - 1u];
          exs[j] = exs[j - 1u];
          --j;
        }
        slots[j] = s_cur;
        exs[j] = e_cur;
      }
    }
  }
  if (sg < d.picks) {
    const uint ex = route_ids[id_base + sg];
    if (ex < d.experts) {
      const device TfExl3FastExpert* dd = down_desc + ex;
      const device ushort* sv = dd->sv;
      const device half* bias = dd->bias;
      const uint sv_signs = dd->sv_signs, has_bias = dd->has_bias;
      const ulong s_base = (ulong(row) * d.picks + sg) * d.n + base + lane;
      float v[4];
      TF_FAST_UNROLL
      for (uint j = 0u; j < 4u; ++j) v[j] = sums[s_base + 32u * j];
      tf_fast_hadamard(v, lane);
      TF_FAST_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(sv, col, sv_signs);
        if (has_bias) out += float(bias[col]);
        tmp[sg][lane + 32u * j] = float(bfloat(out));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const ulong y_base = ulong(row) * d.y_stride + base + lane;
  if (bad_flag != 0u) {
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) y[y_base + 32u * j] = tf_fast_round_bf16(NAN);
    return;
  }
  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  const uint pick_lim = (TF_FAST_CTL == 5 && !d.has_shared && d.picks > 1u) ? (d.picks - 1u) : d.picks;
  for (uint rank = 0u; rank < pick_lim; ++rank) {
    const uint slot = slots[rank];
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) acc[j] += tmp[slot][lane + 32u * j];
  }
  if (d.has_shared && TF_FAST_CTL != 5) {
    const ulong sh_base = ulong(row) * d.shared_stride + base + lane;
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) acc[j] += tf_fast_bf(shared_down[sh_base + 32u * j]);
  }
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) y[y_base + 32u * j] = tf_fast_round_bf16(acc[j]);
  if (TF_FAST_CTL == 7 && row == 0u && base == 0u && lane == 0u) {
    y[ulong(d.rows) * d.y_stride] = tf_fast_round_bf16(1.0f);
  }
}

// Fused MoE epilogue 2 + mHC post-mix: down rotate_out + combine + shared add + hc_post in one pass.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_rot_combine_hcpost(
    const device float* sums [[buffer(0)]],
    const device ushort* shared_down [[buffer(1)]],
    const device uint* route_ids [[buffer(2)]],
    const device TfExl3FastExpert* down_desc [[buffer(3)]],
    device ushort* y [[buffer(4)]],
    constant TfExl3RotCombine& d [[buffer(5)]],
    const device ushort* res [[buffer(6)]],
    const device float* post [[buffer(7)]],
    const device float* comb [[buffer(8)]],
    device ushort* hc_out [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= d.rows || base >= d.n) return;

  threadgroup float tmp[8u][128u];
  threadgroup uint slots[8];
  threadgroup uint bad_flag;
  const ulong id_base = ulong(row) * d.picks;
  if (sg == 0u && lane == 0u) {
    uint exs[8];
    uint bad = 0u;
    for (uint a = 0u; a < d.picks; ++a) {
      slots[a] = a;
      exs[a] = route_ids[id_base + a];
      if (exs[a] >= d.experts) bad = 1u;
    }
    bad_flag = bad;
    if (!bad) {
      for (uint a = 1u; a < d.picks; ++a) {
        const uint s_cur = slots[a], e_cur = exs[a];
        uint j = a;
        while (j > 0u && exs[j - 1u] > e_cur) { slots[j] = slots[j - 1u]; exs[j] = exs[j - 1u]; --j; }
        slots[j] = s_cur; exs[j] = e_cur;
      }
    }
  }
  if (sg < d.picks) {
    const uint ex = route_ids[id_base + sg];
    if (ex < d.experts) {
      const device TfExl3FastExpert* dd = down_desc + ex;
      const ulong s_base = (ulong(row) * d.picks + sg) * d.n + base + lane;
      float v[4];
      TF_FAST_UNROLL
      for (uint j = 0u; j < 4u; ++j) v[j] = sums[s_base + 32u * j];
      tf_fast_hadamard(v, lane);
      TF_FAST_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(dd->sv, col, dd->sv_signs);
        if (dd->has_bias) out += float(dd->bias[col]);
        tmp[sg][lane + 32u * j] = float(bfloat(out));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const ulong y_base = ulong(row) * d.y_stride + base + lane;
  const device float* c = comb + row * 16u;
  const device float* p = post + row * 4u;
  const ulong st_row = ulong(row) * 4u * d.n;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    float b_val;
    if (bad_flag != 0u) {
      b_val = NAN;
    } else {
      float acc = 0.0f;
      for (uint rank = 0u; rank < d.picks; ++rank) acc += tmp[slots[rank]][lane + 32u * j];
      if (d.has_shared) acc += tf_fast_bf(shared_down[ulong(row) * d.shared_stride + base + lane + 32u * j]);
      b_val = acc;
    }
    const ushort bv = tf_fast_round_bf16(b_val);
    y[y_base + 32u * j] = bv;
    const float b = tf_fast_bf(bv);
    const ulong col = base + lane + 32u * j;
    const device ushort* rb = res + st_row + col;
    const float r0 = tf_fast_bf(rb[0u]), r1 = tf_fast_bf(rb[d.n]), r2 = tf_fast_bf(rb[2u * d.n]), r3 = tf_fast_bf(rb[3u * d.n]);
    for (uint k = 0u; k < 4u; ++k) {
      const float mm = ((c[k] * r0 + c[4u + k] * r1) + c[8u + k] * r2) + c[12u + k] * r3;
      hc_out[st_row + ulong(k) * d.n + col] = tf_fast_round_bf16(p[k] * b + mm);
    }
  }
}

inline float tf_fast_actq_val(float vq) {
  const float amax = simd_max(isfinite(vq) ? fabs(vq) : 0.0f);
  const float bad = simd_max(isfinite(vq) ? 0.0f : 1.0f);
  const int e = tf_fast_e4m3_exp(amax);
  const float q = tf_fast_e4m3_val(tf_fast_e4m3_code(min(fabs(vq) * tf_fast_pow2(-e), 448.0f), signbit(vq))) * tf_fast_pow2(e);
  return tf_fast_bf(tf_fast_round_bf16(bad != 0.0f ? NAN : q));
}

struct TfExl3WoGroup {
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong rot_off;
  ulong sum_off;
  uint su_signs, sv_signs, has_bias, pad;
};

struct TfExl3WoArgs {
  uint rows, kg, ol, groups;
  const device ushort* wob_su;
  uint wob_su_signs, pad0;
  TfExl3WoGroup g[16];
};
static_assert(sizeof(TfExl3WoGroup) == 56 && sizeof(TfExl3WoArgs) == 928, "TfExl3WoArgs ABI mismatch");

// Fused attention output act_quant + transpose + all-group wo_a rotate_in (replaces actq + G rotate_ins + 1 barrier).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_woa_actq_rot_in(
    const device ushort* o [[buffer(0)]],
    device uchar* scratch [[buffer(1)]],
    constant TfExl3WoArgs& a [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, gi = tg.z;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || gi >= a.groups || base >= a.kg) return;
  const ulong row_stride = ulong(a.groups) * a.kg;
  const ulong src_base = ulong(row) * row_stride + ulong(gi) * a.kg + base + lane;
  const device ushort* su = a.g[gi].su;
  const uint signs = a.g[gi].su_signs;
  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    v[j] = tf_fast_actq_val(tf_fast_bf(o[src_base + 32u * j])) * tf_fast_scale(su, col, signs);
  }
  tf_fast_hadamard(v, lane);
  device half* dst = reinterpret_cast<device half*>(scratch + a.g[gi].rot_off) + ulong(row) * a.kg + base + lane;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) dst[32u * j] = half(v[j] * 0.08838834764831845f);
}

// Fused all-group wo_a rotate_out + act_quant + transpose + wo_b rotate_in (kills G+2 launches & 2 barriers).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_woa_out_actq_wob_in(
    device uchar* scratch [[buffer(0)]],
    device half* wob_rot [[buffer(1)]],
    constant TfExl3WoArgs& a [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, gi = tg.z;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || gi >= a.groups || base >= a.ol) return;
  const device float* sums = reinterpret_cast<const device float*>(scratch + a.g[gi].sum_off) + ulong(row) * a.ol + base + lane;
  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[32u * j];
  tf_fast_hadamard(v, lane);
  const device ushort* sv = a.g[gi].sv;
  const device half* bias = a.g[gi].bias;
  const uint sv_signs = a.g[gi].sv_signs, has_bias = a.g[gi].has_bias;
  const uint wob_k = a.groups * a.ol;
  const uint wob_off = gi * a.ol;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(sv, col, sv_signs);
    if (has_bias) out += float(bias[col]);
    const float aq = tf_fast_actq_val(float(bfloat(out)));
    v[j] = aq * tf_fast_scale(a.wob_su, wob_off + col, a.wob_su_signs);
  }
  tf_fast_hadamard(v, lane);
  device half* dst = wob_rot + ulong(row) * wob_k + wob_off + base + lane;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) dst[32u * j] = half(v[j] * 0.08838834764831845f);
}
