// MOSS-Image's steps after attention_nax.metal, each rounded to bf16 where the publisher's torch code rounds.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#endif

inline float mi_bf(float x) { return float(bfloat(x)); }

struct MiRows {
  uint width;
  float eps;
  uint modulated;
};

// y = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w), then if modulated bf16(bf16(y * s) + b); a threadgroup a row.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_norm(
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]], const device bfloat* s [[buffer(2)]],
    const device bfloat* b [[buffer(3)]], device bfloat* y [[buffer(4)]], constant MiRows& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[33];
  const device bfloat* xr = x + ulong(row) * p.width;
  device bfloat* yr = y + ulong(row) * p.width;
  float a = 0.0f;
  for (uint i = t; i < p.width; i += n) a += float(xr[i]) * float(xr[i]);
  const float inv = metal::precise::rsqrt(tf_vis_sum(a, part, n, lane, sg) / float(p.width) + p.eps);
  for (uint i = t; i < p.width; i += n) {
    float v = mi_bf(mi_bf(float(xr[i]) * inv) * float(w[i]));
    if (p.modulated) v = mi_bf(v * float(s[i])) + float(b[i]);
    yr[i] = bfloat(v);
  }
}

struct MiHeads {
  uint rows;
  uint heads;
  uint stride;
  float eps;
};

// q, k: head RMSNorm, then halves (c, c + 64) rotated by cs, sn; q, k, v to [heads, rows, 128]. A simdgroup a head.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_qk(
    const device bfloat* qr [[buffer(0)]], const device bfloat* kr [[buffer(1)]], const device bfloat* vr [[buffer(2)]],
    const device bfloat* nq [[buffer(3)]], const device bfloat* nk [[buffer(4)]], const device float* cs [[buffer(5)]],
    const device float* sn [[buffer(6)]], device bfloat* Q [[buffer(7)]], device bfloat* K [[buffer(8)]],
    device bfloat* V [[buffer(9)]], constant MiHeads& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint r = tg.x, h = tg.y * 8 + sg;
  if (h >= p.heads) return;
  const ulong from = ulong(r) * p.stride + h * 128 + lane * 4;
  const bfloat4 qv = *(const device bfloat4*)(qr + from);
  const bfloat4 kv = *(const device bfloat4*)(kr + from);
  const bfloat4 vv = *(const device bfloat4*)(vr + from);
  float q[4], k[4];
  float qq = 0.0f, kk = 0.0f;
  for (uint i = 0; i < 4; i++) {
    q[i] = float(qv[i]);
    k[i] = float(kv[i]);
    qq += q[i] * q[i];
    kk += k[i] * k[i];
  }
  const float qn = metal::precise::rsqrt(simd_sum(qq) / 128.0f + p.eps);
  const float kn = metal::precise::rsqrt(simd_sum(kk) / 128.0f + p.eps);
  const bfloat4 nqv = *(const device bfloat4*)(nq + lane * 4);
  const bfloat4 nkv = *(const device bfloat4*)(nk + lane * 4);
  for (uint i = 0; i < 4; i++) {
    q[i] = mi_bf(mi_bf(q[i] * qn) * float(nqv[i]));
    k[i] = mi_bf(mi_bf(k[i] * kn) * float(nkv[i]));
  }
  // lane l holds channels 4l..4l+3; its partner half sits 16 lanes away. The first half turns by -partner.
  const float sign = lane < 16 ? -1.0f : 1.0f;
  const ulong to = (ulong(h) * p.rows + r) * 128 + lane * 4;
  const ulong r_off = ulong(r) * 64 + (lane % 16) * 4;
  const float4 cv = *(const device float4*)(cs + r_off);
  const float4 sv = *(const device float4*)(sn + r_off);
  bfloat4 qo, ko;
  for (uint i = 0; i < 4; i++) {
    const float qp = sign * simd_shuffle_xor(q[i], ushort(16));
    const float kp = sign * simd_shuffle_xor(k[i], ushort(16));
    qo[i] = bfloat(mi_bf(q[i] * cv[i]) + mi_bf(qp * sv[i]));
    ko[i] = bfloat(mi_bf(k[i] * cv[i]) + mi_bf(kp * sv[i]));
  }
  *(device bfloat4*)(Q + to) = qo;
  *(device bfloat4*)(K + to) = ko;
  *(device bfloat4*)(V + to) = vv;
}

struct MiSitu {
  uint width;
  uint stride;
};

// o = situ(h, g) = (4 tanh(g / 4) sigmoid(g)) (25 tanh(h / 25)), each op rounded to bf16; h and g rows of `stride`.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_situ(
    const device bfloat* h [[buffer(0)]], const device bfloat* g [[buffer(1)]], device bfloat* o [[buffer(2)]],
    constant MiSitu& p [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  const ulong i = ulong(at.y) * p.stride + at.x;
  const float gv = float(g[i]), hv = float(h[i]);
  const float sig = mi_bf(1.0f / (1.0f + metal::precise::exp(-gv)));
  const float left = mi_bf(mi_bf(4.0f * mi_bf(metal::precise::tanh(mi_bf(gv * 0.25f)))) * sig);
  // torch divides by a host scalar as a product with its fp32 reciprocal
  const float right = mi_bf(25.0f * mi_bf(metal::precise::tanh(mi_bf(hv * (1.0f / 25.0f)))));
  o[ulong(at.y) * p.width + at.x] = bfloat(left * right);
}

// x = bf16(x + bf16(g * y)) by column; g is a modulation gate, or ones for an ungated residual.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_gate_add(
    device bfloat* x [[buffer(0)]], const device bfloat* y [[buffer(1)]], const device bfloat* g [[buffer(2)]],
    constant uint& width [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  const ulong i = ulong(at.y) * width + at.x;
  x[i] = bfloat(float(x[i]) + mi_bf(float(g[at.x]) * float(y[i])));
}

// y = bf16(c + b) by column: a projection's fp32 sums and its bias, rounded once (the bias epilogue of a bf16 GEMM).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_bias(
    const device float* c [[buffer(0)]], const device bfloat* b [[buffer(1)]], device bfloat* y [[buffer(2)]],
    constant uint& width [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  const ulong i = ulong(at.y) * width + at.x;
  y[i] = bfloat(c[i] + float(b[at.x]));
}

// tfp::attention_nax, full (every row sees every row): forms for L % 32 > 0, L % 32 = 0, and L % 64 = 0.
#define MI_ATTENTION(NAME, AQ, AK)                                                                                 \
  [[max_total_threads_per_threadgroup(128)]] [[kernel]] void NAME(                                               \
      const device bfloat16_t* Q [[buffer(0)]], const device bfloat16_t* K [[buffer(1)]],                       \
      const device bfloat16_t* V [[buffer(2)]], const device int32_t* P [[buffer(3)]],                          \
      const device float* F [[buffer(4)]], device bfloat16_t* O [[buffer(5)]],                                   \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                       \
      uint3 tg [[threadgroup_position_in_grid]]) {                                                               \
    tfp::attention_nax<bfloat16_t, AQ, AK, false>(Q, K, V, O, P, F, tg, sg, lane);                               \
  }
MI_ATTENTION(mi_attention_00, false, false)
MI_ATTENTION(mi_attention_01, false, true)
MI_ATTENTION(mi_attention_11, true, true)

// Vectorized bfloat4 situ for width % 4 == 0: exact per-element bf16 arithmetic as mi_situ, 4x fewer threads.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_situ_v4(
    const device bfloat* h [[buffer(0)]], const device bfloat* g [[buffer(1)]], device bfloat* o [[buffer(2)]],
    constant MiSitu& p [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  const uint col = at.x * 4;
  const ulong src = ulong(at.y) * p.stride + col;
  const ulong dst = ulong(at.y) * p.width + col;
  const bfloat4 hv4 = *(const device bfloat4*)(h + src);
  const bfloat4 gv4 = *(const device bfloat4*)(g + src);
  bfloat4 out;
  for (uint k = 0; k < 4; k++) {
    const float gv = float(gv4[k]), hv = float(hv4[k]);
    const float sig = mi_bf(1.0f / (1.0f + metal::precise::exp(-gv)));
    const float left = mi_bf(mi_bf(4.0f * mi_bf(metal::precise::tanh(mi_bf(gv * 0.25f)))) * sig);
    const float right = mi_bf(25.0f * mi_bf(metal::precise::tanh(mi_bf(hv * (1.0f / 25.0f)))));
    out[k] = bfloat(left * right);
  }
  *(device bfloat4*)(o + dst) = out;
}

// Fused gate_add + modulated RMSNorm for width == 3072 (3 bfloat4/thread, 256 threads): bit-exact to separate ops.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_gate_add_norm(
    device bfloat* x [[buffer(0)]], const device bfloat* y [[buffer(1)]], const device bfloat* g [[buffer(2)]],
    const device bfloat* w [[buffer(3)]], const device bfloat* s [[buffer(4)]], const device bfloat* b [[buffer(5)]],
    device bfloat* xn [[buffer(6)]], constant MiRows& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[33];
  device bfloat* xr = x + ulong(row) * p.width;
  const device bfloat* yr = y + ulong(row) * p.width;
  device bfloat* xnr = xn + ulong(row) * p.width;
  bfloat4 vals[3];
  float a = 0.0f;
  const uint n4 = p.width >> 2;
  if (n4 > 3u * n) return;
  uint k = 0;
  for (uint i = t; i < n4; i += n, k++) {
    const uint off = i << 2;
    const bfloat4 xv0 = *(device bfloat4*)(xr + off);
    const bfloat4 yv0 = *(const device bfloat4*)(yr + off);
    const bfloat4 gv0 = *(const device bfloat4*)(g + off);
    bfloat4 xv;
    for (uint j = 0; j < 4; j++) {
      const bfloat v = bfloat(float(xv0[j]) + mi_bf(float(gv0[j]) * float(yv0[j])));
      xv[j] = v;
      const float xf = float(v);
      a += xf * xf;
    }
    *(device bfloat4*)(xr + off) = xv;
    vals[k] = xv;
  }
  const float inv = metal::precise::rsqrt(tf_vis_sum(a, part, n, lane, sg) / float(p.width) + p.eps);
  k = 0;
  for (uint i = t; i < n4; i += n, k++) {
    const uint off = i << 2;
    const bfloat4 wv = *(const device bfloat4*)(w + off);
    const bfloat4 sv = p.modulated ? *(const device bfloat4*)(s + off) : bfloat4(bfloat(1.0f));
    const bfloat4 bv = p.modulated ? *(const device bfloat4*)(b + off) : bfloat4(bfloat(0.0f));
    bfloat4 out;
    for (uint j = 0; j < 4; j++) {
      float v = mi_bf(mi_bf(float(vals[k][j]) * inv) * float(wv[j]));
      if (p.modulated) v = mi_bf(v * float(sv[j])) + float(bv[j]);
      out[j] = bfloat(v);
    }
    *(device bfloat4*)(xnr + off) = out;
  }
}

struct MiLoraA {
  uint rows;
  uint rank;
  uint k;
  uint add;
};

// low [rows, rank] fp32 (+)= x [rows, k] bf16 . A [rank, k]^T bf16; one simdgroup per (row, c).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_lora_a(
    const device bfloat* x [[buffer(0)]], const device bfloat* a [[buffer(1)]], device float* low [[buffer(2)]],
    constant MiLoraA& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = tg.x;
  const uint c = tg.y * 8 + sg;
  if (row >= p.rows || c >= p.rank) return;
  const device bfloat* xr = x + ulong(row) * p.k;
  const device bfloat* ar = a + ulong(c) * p.k;
  float sum = 0.0f;
  for (uint i = lane; i < p.k; i += 32) sum += float(xr[i]) * float(ar[i]);
  const float tot = simd_sum(sum);
  if (lane == 0) {
    const ulong dst = ulong(row) * p.rank + c;
    low[dst] = p.add ? (low[dst] + tot) : tot;
  }
}

struct MiLoraB {
  uint rows;
  uint n;
  uint rank;
  float scale;
};

// sums [rows, n] fp32 += scale * low [rows, rank] fp32 . B [n, rank]^T fp32.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_lora_b(
    const device float* low [[buffer(0)]], const device float* b [[buffer(1)]], device float* sums [[buffer(2)]],
    constant MiLoraB& p [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.n || at.y >= p.rows) return;
  const device float* lr = low + ulong(at.y) * p.rank;
  const device float* br = b + ulong(at.x) * p.rank;
  float sum = 0.0f;
  for (uint c = 0; c < p.rank; c++) sum = fma(lr[c], br[c], sum);
  const ulong dst = ulong(at.y) * p.n + at.x;
  sums[dst] += p.scale * sum;
}

// y [rows, width] bf16 = bf16(sums [rows, width] fp32), rounded once.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_round_f32_bf16(
    const device float* sums [[buffer(0)]], device bfloat* y [[buffer(1)]],
    constant uint& width [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  const ulong i = ulong(at.y) * width + at.x;
  y[i] = bfloat(sums[i]);
}

struct MiNaxGemm {
  uint rows;
  uint n;
  uint k;
  uint ldy;
};

inline uint2 mi_swizzle_tg(uint2 tg, uint2 tgs, uint gm_max) {
  const uint lin = tg.y * tgs.x + tg.x;
  const uint band_tiles = gm_max * tgs.x;
  const uint band = lin / band_tiles;
  const uint m_start = band * gm_max;
  const uint gm = min(gm_max, tgs.y - m_start);
  const uint rem = lin - band * band_tiles;
  const uint tn = rem / gm;
  const uint tm = m_start + (rem - tn * gm);
  return uint2(tn, tm);
}

#if !defined(TF_SIMD_FRAGS) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Native Metal 4 tensor matmul2d BF16 GEMM (BM=64, BN=128, 2D L2 swizzle, 0 B TG SRAM).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void mi_nax_gemm(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant MiNaxGemm& a [[buffer(3)]], uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]) {
  constexpr int BM = 64, BN = 128;
  const uint2 tg = mi_swizzle_tg(tg_in, tgs, 8u);
  const uint m0 = tg.y * uint(BM);
  const uint n0 = tg.x * uint(BN);
  if (m0 >= a.rows || n0 >= a.n) return;

  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.k), int(a.rows)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.k), int(a.n)));
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sA = tA.slice(0, int(m0));
  auto sB = tB.slice(0, int(n0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);

  const ulong ldy = ulong(a.ldy);
  const bool interior = (m0 + uint(BM) <= a.rows) && (n0 + uint(BN) <= a.n);
  if (interior) {
    device bfloat* Yb = Y + ulong(m0) * ldy + n0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i]);
      }
    }
    return;
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint r = m0 + uint(idx[1]);
      const uint c = n0 + uint(idx[0]);
      if (r < a.rows && c < a.n) Y[ulong(r) * ldy + c] = bfloat(acc[i]);
    }
  }
}

#endif

// Vectorized f32 -> bf16 latent conversion on GPU (4 elements/thread).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_f32_to_bf16(
    const device float* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant uint& count4 [[buffer(2)]], uint at [[thread_position_in_grid]]) {
  if (at >= count4) return;
  const float4 v = ((const device float4*)src)[at];
  ((device bfloat4*)dst)[at] = bfloat4(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3]));
}

struct MiCfgEuler {
  uint count;
  uint write_preview;
  float guidance;
  float dt;
  float sigma_next;
};

// GPU-resident CFG + Euler update: x += (uncond + guidance * (cond - uncond)) * dt; optional preview_x.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_cfg_euler(
    device float* x [[buffer(0)]], const device bfloat* cond [[buffer(1)]],
    const device bfloat* uncond [[buffer(2)]], device float* preview_x [[buffer(3)]],
    constant MiCfgEuler& p [[buffer(4)]], uint at [[thread_position_in_grid]]) {
  if (at >= p.count) return;
  const float vc = float(cond[at]);
  const float v = (p.guidance == 1.0f) ? vc : (float(uncond[at]) + p.guidance * (vc - float(uncond[at])));
  const float nx = x[at] + v * p.dt;
  x[at] = nx;
  if (p.write_preview) preview_x[at] = nx - p.sigma_next * v;
}

struct MiCfgDpm2m {
  uint count;
  uint write_preview;
  uint has_prev;
  float guidance;
  float dt;
  float c_curr;
  float c_prev;
  float sigma_next;
};

// GPU-resident 2nd-order FlowMatch DPM++ 2M (variable-step AB2): x += dt * (c_curr * v + c_prev * v_prev).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_cfg_dpmpp2m(
    device float* x [[buffer(0)]], const device bfloat* cond [[buffer(1)]],
    const device bfloat* uncond [[buffer(2)]], device float* prev_v [[buffer(3)]],
    device float* preview_x [[buffer(4)]], constant MiCfgDpm2m& p [[buffer(5)]],
    uint at [[thread_position_in_grid]]) {
  if (at >= p.count) return;
  const float vc = float(cond[at]);
  const float v = (p.guidance == 1.0f) ? vc : (float(uncond[at]) + p.guidance * (vc - float(uncond[at])));
  const float v_eff = p.has_prev ? (p.c_curr * v + p.c_prev * prev_v[at]) : v;
  prev_v[at] = v;
  const float nx = x[at] + v_eff * p.dt;
  x[at] = nx;
  if (p.write_preview) preview_x[at] = nx - p.sigma_next * v;
}

// TeaCache residual helpers: dst = a - b (bf16), x += res (bf16), and partial L1 diff/ref sums.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_sub_bf16_v4(
    const device bfloat* a [[buffer(0)]], const device bfloat* b [[buffer(1)]], device bfloat* dst [[buffer(2)]],
    constant uint& count4 [[buffer(3)]], uint at [[thread_position_in_grid]]) {
  if (at >= count4) return;
  const float4 va = float4(((const device bfloat4*)a)[at]);
  const float4 vb = float4(((const device bfloat4*)b)[at]);
  const float4 d = va - vb;
  ((device bfloat4*)dst)[at] = bfloat4(bfloat(d[0]), bfloat(d[1]), bfloat(d[2]), bfloat(d[3]));
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_add_bf16_v4(
    device bfloat* x [[buffer(0)]], const device bfloat* res [[buffer(1)]],
    constant uint& count4 [[buffer(2)]], uint at [[thread_position_in_grid]]) {
  if (at >= count4) return;
  const float4 vx = float4(((device bfloat4*)x)[at]);
  const float4 vr = float4(((const device bfloat4*)res)[at]);
  const float4 s = vx + vr;
  ((device bfloat4*)x)[at] = bfloat4(bfloat(s[0]), bfloat(s[1]), bfloat(s[2]), bfloat(s[3]));
}

// Partial reduction for TeaCache relative L1: out[tg*2 + 0] = sum |curr - prev|, out[tg*2 + 1] = sum |prev|.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_rel_l1_part(
    const device bfloat* curr [[buffer(0)]], const device bfloat* prev [[buffer(1)]], device float* out [[buffer(2)]],
    constant uint& count4 [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tgs [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_diff[8];
  threadgroup float s_ref[8];
  float d_acc = 0.0f;
  float r_acc = 0.0f;
  const uint stride = tgs * 256u;
  for (uint i = tg * 256u + tid; i < count4; i += stride) {
    const float4 vc = float4(((const device bfloat4*)curr)[i]);
    const float4 vp = float4(((const device bfloat4*)prev)[i]);
    const float4 ad = abs(vc - vp);
    const float4 ar = abs(vp);
    d_acc += (ad[0] + ad[1]) + (ad[2] + ad[3]);
    r_acc += (ar[0] + ar[1]) + (ar[2] + ar[3]);
  }
  d_acc = simd_sum(d_acc);
  r_acc = simd_sum(r_acc);
  if (lane == 0) {
    s_diff[sg] = d_acc;
    s_ref[sg] = r_acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float td = simd_sum(lane < 8 ? s_diff[lane] : 0.0f);
    const float tr = simd_sum(lane < 8 ? s_ref[lane] : 0.0f);
    if (lane == 0) {
      out[tg * 2u + 0u] = td;
      out[tg * 2u + 1u] = tr;
    }
  }
}

// Vectorized bf16 copy inside the active compute encoder (4 elements/thread).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void mi_copy_bf16_v4(
    const device bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant uint& count4 [[buffer(2)]], uint at [[thread_position_in_grid]]) {
  if (at >= count4) return;
  ((device bfloat4*)dst)[at] = ((const device bfloat4*)src)[at];
}
