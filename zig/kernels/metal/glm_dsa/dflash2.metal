// GLM-5.3 DFlash2 speculative block-diffusion drafter kernels (Q4_g32 + BF16, zero-barrier W_FIRST GEMM).
#include <metal_stdlib>
using namespace metal;

struct Df2TapRingArgs {
  uint rows, hidden, ntaps, tap_idx, pos0, window, pad0, pad1;
};

struct Df2NormArgs {
  uint rows, width, pad0, pad1;
  float eps;
};

struct Df2ConvArgs {
  uint rows, width, block, groups, branch, pad0;
};

struct Df2ConvNormArgs {
  uint rows, width, block, groups, branch, pad0;
  float eps;
};

struct Df2KvArgs {
  uint rows, layers, kv_heads, pos0, ring, stride_kv, pad0, pad1;
  float eps, theta;
};

struct Df2PrepArgs {
  uint rows, heads, kv_heads, pos0, ring, qkv_stride, pad0, pad1;
  float eps, theta;
};

struct Df2AttnArgs {
  uint rows, pos0, heads, kv_heads, blocks, first, hi, window, ring, floor_pos;
  float scale;
};

struct Df2TopkEntry {
  uint token, score_bits;
};

struct Df2TopkRow {
  uint nonfinite, count;
  Df2TopkEntry entries[16];
};

struct Df2WalkArgs {
  uint slots, rank, top, vocab;
  float edge_w;
};

inline float df2_sg_sum(float v) {
  for (ushort d = 16; d > 0; d >>= 1) v += simd_shuffle_xor(v, d);
  return v;
}

// Captures fp32 target residual H[rows, hidden] into decode tap buffer F[rows, ntaps, hidden] as bf16.
kernel void df2_tap_win(const device float* H [[buffer(0)]], constant uint4& a [[buffer(1)]],
                        device bfloat* F [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]]) {
  const uint hidden = a.y, ntaps = a.z, tap_idx = a.w;
  const device float* src = H + ulong(r) * hidden;
  device bfloat* dst = F + (ulong(r) * ntaps + tap_idx) * hidden;
  for (uint i = t * 4u; i + 3u < hidden; i += 1024u) {
    *reinterpret_cast<device bfloat4*>(dst + i) = bfloat4(*reinterpret_cast<const device float4*>(src + i));
  }
}

// Captures fp32 prompt residual H[rows, hidden] into rolling tap ring F[window, ntaps, hidden] as bf16.
kernel void df2_tap_ring(const device float* H [[buffer(0)]], constant Df2TapRingArgs& a [[buffer(1)]],
                         device bfloat* F [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
  const uint slot = (a.pos0 + r) % a.window;
  const device float* src = H + ulong(r) * a.hidden;
  device bfloat* dst = F + (ulong(slot) * a.ntaps + a.tap_idx) * a.hidden;
  for (uint i = t * 4u; i + 3u < a.hidden; i += 1024u) {
    *reinterpret_cast<device bfloat4*>(dst + i) = bfloat4(*reinterpret_cast<const device float4*>(src + i));
  }
}

// Gathers bf16 embeddings E[ids[r], 0..hidden) directly into bf16 block residual.
kernel void df2_embed_bf16(const device uint* ids [[buffer(0)]], const device bfloat* E [[buffer(1)]],
                           constant uint4& a [[buffer(2)]], device bfloat* out [[buffer(3)]],
                           uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint hidden = a.y;
  const device bfloat* src = E + ulong(ids[r]) * hidden;
  device bfloat* dst = out + ulong(r) * hidden;
  for (uint i = t * 4u; i + 3u < hidden; i += 1024u) {
    *reinterpret_cast<device bfloat4*>(dst + i) = *reinterpret_cast<const device bfloat4*>(src + i);
  }
}

// Quantizes bf16 W[N, K] into symmetric Q4_g32 (uint4[N, K/32] + half[N, K/32]), matching vocab.draft_q4.
kernel void df2_quant_q4(const device bfloat* W [[buffer(0)]], constant uint4& dims [[buffer(1)]],
                         device uint4* q4 [[buffer(2)]], device half* sc [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y * 8u + sg, g = tg.x;
  if (row >= dims.x || g >= dims.z) return;
  const float v = float(W[ulong(row) * dims.y + g * 32u + lane]);
  float amax = abs(v);
  for (ushort d = 16; d > 0; d >>= 1) amax = max(amax, simd_shuffle_xor(amax, d));
  const half s = half(amax / 7.0f);
  const float sf = float(s);
  const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
  const uint q = uint(clamp(int(rint(v * inv)), -7, 7) + 8);
  uint word = q << ((lane & 7u) * 4u);
  word |= simd_shuffle_xor(word, ushort(1));
  word |= simd_shuffle_xor(word, ushort(2));
  word |= simd_shuffle_xor(word, ushort(4));
  const uint w0 = simd_shuffle(word, ushort(0));
  const uint w1 = simd_shuffle(word, ushort(8));
  const uint w2 = simd_shuffle(word, ushort(16));
  const uint w3 = simd_shuffle(word, ushort(24));
  if (lane == 0u) {
    const ulong idx = ulong(row) * dims.z + g;
    q4[idx] = uint4(w0, w1, w2, w3);
    sc[idx] = s;
  }
}

// Tensor-unit 4-SG Q4_g32 GEMM (32 out rows/TG, K_TILE=64, double-buffered sX for 1 barrier/iter).
[[max_total_threads_per_threadgroup(128)]]
kernel void df2_q4_gemm(const device bfloat* X [[buffer(0)]], const device uint4* q4 [[buffer(1)]],
                        const device half* sc [[buffer(2)]], constant uint4& dims [[buffer(3)]],
                        device bfloat* Y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint M = dims.x, K = dims.y, N = dims.z, ng = dims.w;
  const uint r0 = tg.y * 8u;
  const uint n_base = tg.x * 32u + sg * 8u;
  if (r0 >= M || tg.x * 32u >= N) return;
  const uint rc = min(8u, M - r0);
  const uint tid = sg * 32u + lane;
  threadgroup half sX[2][8][72];
  threadgroup half sW[4][8][72];
  threadgroup float sO[4][64];
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const uint xr = tid >> 4;
  const uint xc4 = (tid & 15u) * 4u;
  const uint wr = lane >> 2;
  const uint ch = lane & 3u;
  const uint kg = ch >> 1;
  const uint hg = ch & 1u;
  const uint row_w = n_base + wr;
  const bool w_ok = row_w < N;
  const device uint4* qp = q4 + ulong(w_ok ? row_w : 0u) * ng;
  const device half* sp = sc + ulong(w_ok ? row_w : 0u) * ng;
  uint buf = 0u;
  for (uint g0 = 0u; g0 < ng; g0 += 2u) {
    if (xr < rc) {
      const float4 v = float4(*reinterpret_cast<const device bfloat4*>(X + ulong(r0 + xr) * K + g0 * 32u + xc4));
      *reinterpret_cast<threadgroup half4*>(&sX[buf][xr][xc4]) = half4(v);
    } else {
      *reinterpret_cast<threadgroup half4*>(&sX[buf][xr][xc4]) = half4(0.0h);
    }
    threadgroup half* wdst = &sW[sg][wr][ch * 16u];
    if (w_ok) {
      const uint2 w2 = reinterpret_cast<const device uint2*>(qp + g0 + kg)[hg];
      const half s = sp[g0 + kg];
      const half4 h0 = (half4(ushort4(w2.x & 0xFu, (w2.x >> 4) & 0xFu, (w2.x >> 8) & 0xFu, (w2.x >> 12) & 0xFu)) - 8.0h) * s;
      const half4 h1 = (half4(ushort4((w2.x >> 16) & 0xFu, (w2.x >> 20) & 0xFu, (w2.x >> 24) & 0xFu, (w2.x >> 28) & 0xFu)) - 8.0h) * s;
      const half4 h2 = (half4(ushort4(w2.y & 0xFu, (w2.y >> 4) & 0xFu, (w2.y >> 8) & 0xFu, (w2.y >> 12) & 0xFu)) - 8.0h) * s;
      const half4 h3 = (half4(ushort4((w2.y >> 16) & 0xFu, (w2.y >> 20) & 0xFu, (w2.y >> 24) & 0xFu, (w2.y >> 28) & 0xFu)) - 8.0h) * s;
      *reinterpret_cast<threadgroup half4*>(wdst + 0u) = h0;
      *reinterpret_cast<threadgroup half4*>(wdst + 4u) = h1;
      *reinterpret_cast<threadgroup half4*>(wdst + 8u) = h2;
      *reinterpret_cast<threadgroup half4*>(wdst + 12u) = h3;
    } else {
      *reinterpret_cast<threadgroup half4*>(wdst + 0u) = half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(wdst + 4u) = half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(wdst + 8u) = half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(wdst + 12u) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 64u; kk += 8u) {
      simdgroup_half8x8 a, b;
      simdgroup_load(a, &sX[buf][0][kk], 72u);
      simdgroup_load(b, &sW[sg][0][kk], 72u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }
  simdgroup_store(acc, &sO[sg][0], 8u);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < 64u; i += 32u) {
    const uint r = i >> 3, c = i & 7u;
    if (r < rc && n_base + c < N) Y[ulong(r0 + r) * N + (n_base + c)] = bfloat(sO[sg][i]);
  }
}

// Zero-barrier W_FIRST 8-SG BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (hproj and BF16 drafter mode).
kernel void df2_bf16_gemm(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                          constant uint4& dims [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint M = dims.x, K = dims.y, N = dims.z;
  const uint row_w = tg.x * 8u + sg;
  const uint r0 = tg.y * 8u;
  if (row_w >= N || r0 >= M) return;
  const uint rc = min(8u, M - r0);
  const uint k4_stride = K >> 2;
  const device bfloat4* X4 = reinterpret_cast<const device bfloat4*>(X);
  const device bfloat4* W4 = reinterpret_cast<const device bfloat4*>(W) + ulong(row_w) * k4_stride;
  float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k4 = lane * 2u; k4 < k4_stride; k4 += 64u) {
    const float4 w0 = float4(W4[k4]);
    const float4 w1 = float4(W4[k4 + 1u]);
    for (uint r = 0u; r < rc; ++r) {
      const device bfloat4* xp = X4 + ulong(r0 + r) * k4_stride + k4;
      acc[r] += dot(w0, float4(xp[0])) + dot(w1, float4(xp[1]));
    }
  }
  for (uint r = 0u; r < rc; ++r) {
    const float sum = df2_sg_sum(acc[r]);
    if (lane == 0u) Y[ulong(r0 + r) * N + row_w] = bfloat(sum);
  }
}

// Qwen3 bf16 RMSNorm: Y = bf16(W * bf16(X * rsqrt(mean(X^2) + eps))).
kernel void df2_rmsnorm(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                        constant Df2NormArgs& a [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                        uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const device bfloat* xr = X + ulong(r) * a.width;
  device bfloat* yr = Y + ulong(r) * a.width;
  float s = 0.0f;
  for (uint i = t * 4u; i < a.width; i += 1024u) {
    const float4 v = float4(*reinterpret_cast<const device bfloat4*>(xr + i));
    s = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, s))));
  }
  s = df2_sg_sum(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0u; g < 8u; ++g) var += part[g];
  const float inv = precise::rsqrt(var / float(a.width) + a.eps);
  for (uint i = t * 4u; i < a.width; i += 1024u) {
    const float4 v = float4(bfloat4(float4(*reinterpret_cast<const device bfloat4*>(xr + i)) * inv));
    const float4 w = float4(*reinterpret_cast<const device bfloat4*>(W + i));
    *reinterpret_cast<device bfloat4*>(yr + i) = bfloat4(v * w);
  }
}

// Pre-sublayer grouped two-tap dynamic block convolution (branch 0): Y = bf16(c0*x[r] + c1*x[r-1]).
kernel void df2_conv2(const device bfloat* X [[buffer(0)]], const device bfloat* D [[buffer(1)]],
                      const device bfloat* base [[buffer(2)]], constant Df2ConvArgs& a [[buffer(3)]],
                      device bfloat* Y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
  const uint col = tg.x * 256u + t, r = tg.y;
  if (col >= a.width || r >= a.rows) return;
  const uint g = col / (a.width / a.groups);
  const device bfloat* d = D + ulong(r) * 4u * a.groups + a.branch * 2u * a.groups;
  const float c0 = float(bfloat(float(base[(a.branch * 2u) * a.width + col]) + float(d[g])));
  const float c1 = float(bfloat(float(base[(a.branch * 2u + 1u) * a.width + col]) + float(d[a.groups + g])));
  float y = float(bfloat(c0 * float(X[ulong(r) * a.width + col])));
  if (r % a.block >= 1u) y = float(bfloat(y + float(bfloat(c1 * float(X[ulong(r - 1u) * a.width + col])))));
  Y[ulong(r) * a.width + col] = bfloat(y);
}

// Fused post-sublayer conv2 (branch 1) + in-place bf16 residual add + next RMSNorm in one launch.
kernel void df2_conv2_resid_norm(const device bfloat* X [[buffer(0)]], const device bfloat* D [[buffer(1)]],
                                 const device bfloat* base [[buffer(2)]], device bfloat* R [[buffer(3)]],
                                 const device bfloat* nw [[buffer(4)]], constant Df2ConvNormArgs& a [[buffer(5)]],
                                 device bfloat* Y [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const uint gsz = a.width / a.groups;
  const device bfloat* d = D + ulong(r) * 4u * a.groups + a.branch * 2u * a.groups;
  const device bfloat* b0 = base + ulong(a.branch * 2u) * a.width;
  const device bfloat* b1 = base + ulong(a.branch * 2u + 1u) * a.width;
  const bool has_prev = (r % a.block) >= 1u;
  device bfloat* rr = R + ulong(r) * a.width;
  float s = 0.0f;
  for (uint col = t; col < a.width; col += 256u) {
    const uint g = col / gsz;
    const float c0 = float(bfloat(float(b0[col]) + float(d[g])));
    const float c1 = float(bfloat(float(b1[col]) + float(d[a.groups + g])));
    float cv = float(bfloat(c0 * float(X[ulong(r) * a.width + col])));
    if (has_prev) cv = float(bfloat(cv + float(bfloat(c1 * float(X[ulong(r - 1u) * a.width + col])))));
    const bfloat h = bfloat(float(rr[col]) + cv);
    rr[col] = h;
    const float hf = float(h);
    s = fma(hf, hf, s);
  }
  s = df2_sg_sum(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0u; g < 8u; ++g) var += part[g];
  const float inv = precise::rsqrt(var / float(a.width) + a.eps);
  device bfloat* yr = Y + ulong(r) * a.width;
  for (uint col = t; col < a.width; col += 256u) {
    const float nrm = float(bfloat(float(rr[col]) * inv));
    yr[col] = bfloat(nrm * float(nw[col]));
  }
}

// Qwen3 MLP activation on stacked gate|up rows: A = bf16(bf16(silu(gate)) * up).
kernel void df2_silu_mul(const device bfloat* GU [[buffer(0)]], constant uint4& a [[buffer(1)]],
                         device bfloat* A [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
  const uint col = tg.x * 256u + t, r = tg.y, w = a.y;
  if (col >= w || r >= a.x) return;
  const ulong at = ulong(r) * 2u * w + col;
  const float g = float(GU[at]);
  const float e = precise::exp(-fabs(g)), y = 1.0f / (1.0f + e);
  const float s = g < 0.0f ? e * y : y;
  A[ulong(r) * w + col] = bfloat(float(bfloat(g * s)) * float(GU[at + w]));
}

// Absorbs all 6 layers' K/V from fused ctx_kv output into rolling ring buffers in one launch (k_norm + full RoPE).
kernel void df2_kv_append(const device bfloat* KV [[buffer(0)]], const device bfloat* KW [[buffer(1)]],
                          constant Df2KvArgs& a [[buffer(2)]], device bfloat* RK [[buffer(3)]],
                          device bfloat* RV [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y, layer = tg.z;
  if (head >= a.kv_heads || row >= a.rows || layer >= a.layers) return;
  const uint kvw = a.kv_heads * 128u;
  const device bfloat* ks = KV + ulong(row) * a.stride_kv + ulong(layer) * 2u * kvw + ulong(head) * 128u;
  const device bfloat* vs = ks + kvw;
  const device bfloat* kw = KW + ulong(layer) * 128u;
  float v[4];
  float sum = 0.0f;
  for (uint j = 0u; j < 4u; ++j) {
    v[j] = float(ks[lane + 32u * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + a.eps);
  threadgroup float nrm[128];
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    nrm[d] = float(bfloat(float(kw[d]) * float(bfloat(v[j] * inv))));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const uint p = a.pos0 + row;
  const ulong slot = p % a.ring;
  const ulong lstride = ulong(a.ring) * kvw;
  device bfloat* kd = RK + ulong(layer) * lstride + (slot * a.kv_heads + head) * 128u;
  device bfloat* vd = RV + ulong(layer) * lstride + (slot * a.kv_heads + head) * 128u;
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    const uint i = d % 64u;
    const float angle = float(p) * (1.0f / precise::pow(a.theta, float(2u * i) / 128.0f));
    const float cs = float(bfloat(precise::cos(angle))), sn = float(bfloat(precise::sin(angle)));
    const float rot = d < 64u ? -nrm[d + 64u] : nrm[d - 64u];
    kd[d] = bfloat(float(bfloat(nrm[d] * cs)) + float(bfloat(rot * sn)));
    vd[d] = vs[d];
  }
}

// Block QKV prep: q_norm + RoPE -> Q, k_norm + RoPE -> ring K[pos%ring], V -> ring V[pos%ring].
kernel void df2_qkv_prep(const device bfloat* QKV [[buffer(0)]], const device bfloat* QW [[buffer(1)]],
                         const device bfloat* KW [[buffer(2)]], constant Df2PrepArgs& a [[buffer(3)]],
                         device bfloat* Q [[buffer(4)]], device bfloat* RK [[buffer(5)]],
                         device bfloat* RV [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const uint qw = a.heads * 128u, kvw = a.kv_heads * 128u;
  const device bfloat* src = QKV + ulong(row) * a.qkv_stride + (is_q ? 0u : qw) + ulong(head) * 128u;
  const device bfloat* w = is_q ? QW : KW;
  float v[4];
  float sum = 0.0f;
  for (uint j = 0u; j < 4u; ++j) {
    v[j] = float(src[lane + 32u * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + a.eps);
  threadgroup float nrm[128];
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    nrm[d] = float(bfloat(float(w[d]) * float(bfloat(v[j] * inv))));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const uint p = a.pos0 + row;
  const ulong slot = p % a.ring;
  device bfloat* dst = is_q ? (Q + (ulong(row) * a.heads + head) * 128u) : (RK + (slot * a.kv_heads + head) * 128u);
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    const uint i = d % 64u;
    const float angle = float(p) * (1.0f / precise::pow(a.theta, float(2u * i) / 128.0f));
    const float cs = float(bfloat(precise::cos(angle))), sn = float(bfloat(precise::sin(angle)));
    const float rot = d < 64u ? -nrm[d + 64u] : nrm[d - 64u];
    dst[d] = bfloat(float(bfloat(nrm[d] * cs)) + float(bfloat(rot * sn)));
  }
  if (is_q) return;
  const device bfloat* vs = QKV + ulong(row) * a.qkv_stride + qw + kvw + ulong(head) * 128u;
  device bfloat* vd = RV + (slot * a.kv_heads + head) * 128u;
  for (uint j = 0u; j < 4u; ++j) vd[lane + 32u * j] = vs[lane + 32u * j];
}

// Bidirectional sliding-window GQA attention over ring K/V (128 keys/chunk, 8 query heads/TG sharing K/V in L1).
kernel void df2_attend(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
                       const device bfloat* V [[buffer(2)]], constant Df2AttnArgs& a [[buffer(3)]],
                       device float* PM [[buffer(4)]], device float* PL [[buffer(5)]],
                       device float* PO [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, row = tg.y, z = tg.z;
  const uint G = a.heads / a.kv_heads, head = kv * G + g;
  const ulong slot = (ulong(head) * a.rows + row) * a.blocks + z;
  const uint p = a.pos0 + row;
  const uint lo = max(p + 1u > a.window ? p + 1u - a.window : 0u, a.floor_pos);
  const uint blk = a.first + z;
  const uint from = max(lo, blk * 128u), to = min(a.hi, blk * 128u + 128u);
  if (from >= to) {
    if (lane == 0u) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    return;
  }
  const ulong ld = ulong(a.kv_heads) * 128u;
  const float4 qv = a.scale * float4(*reinterpret_cast<const device bfloat4*>(Q + (ulong(row) * a.heads + head) * 128u + 4u * lane));
  float4 acc = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float score[4];
    float4 vr[4];
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = (i0 + u) < to;
      const ulong at = ulong((live ? (i0 + u) : from) % a.ring) * ld + ulong(kv) * 128u + 4u * lane;
      vr[u] = float4(*reinterpret_cast<const device bfloat4*>(V + at));
      const float sc = simd_sum(dot(qv, float4(*reinterpret_cast<const device bfloat4*>(K + at))));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = fast::exp(top - peak);
    mass *= rescale;
    acc *= rescale;
    for (uint u = 0u; u < 4u; ++u) {
      const float w = fast::exp(score[u] - peak);
      mass += w;
      acc += w * vr[u];
    }
    top = peak;
  }
  if (lane == 0u) { PM[slot] = top; PL[slot] = mass; }
  *reinterpret_cast<device float4*>(PO + slot * 128u + 4u * lane) = acc;
}

// Merges split-KV attention partials into bf16 output O[rows, heads, 128].
kernel void df2_attend_merge(const device float* PM [[buffer(0)]], const device float* PL [[buffer(1)]],
                             const device float* PO [[buffer(2)]], constant Df2AttnArgs& a [[buffer(3)]],
                             device bfloat* O [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  const ulong base = (ulong(head) * a.rows + row) * a.blocks;
  float top = -INFINITY;
  for (uint z = 0u; z < a.blocks; ++z) top = max(top, PM[base + z]);
  float mass = 0.0f;
  float4 acc = 0.0f;
  for (uint z = 0u; z < a.blocks; ++z) {
    const float m = PM[base + z];
    const float l = PL[base + z];
    if (l <= 0.0f) continue;
    const float w = fast::exp(m - top);
    mass += w * l;
    acc += w * (*reinterpret_cast<const device float4*>(PO + (base + z) * 128u + 4u * lane));
  }
  const float inv = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
  *reinterpret_cast<device bfloat4*>(O + (ulong(row) * a.heads + head) * 128u + 4u * lane) = bfloat4(acc * inv);
}

// DFlash2 CandidateSelector greedy chain walk over glm_draft_topk Row ABI + top-16 softmax confidence.
kernel void df2_walk(const device Df2TopkRow* rows [[buffer(0)]], const device bfloat* H [[buffer(1)]],
                     const device bfloat* A [[buffer(2)]], const device bfloat* B [[buffer(3)]],
                     constant Df2WalkArgs& a [[buffer(4)]], device uint* seq [[buffer(5)]],
                     device float* conf [[buffer(6)]], uint t [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8][16];
  threadgroup uint prev;
  if (t == 0u) prev = seq[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0u; e < a.slots; ++e) {
    const float ah = float(bfloat(float(A[ulong(prev) * a.rank + t]) * float(H[ulong(e) * a.rank + t])));
    const device Df2TopkRow& row = rows[e];
    for (uint c = 0u; c < a.top; ++c) {
      const uint cand = row.entries[c].token;
      const float s = simd_sum(ah * float(B[ulong(min(cand, a.vocab - 1u)) * a.rank + t]));
      if (lane == 0u) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float scores[16];
      float best = -INFINITY;
      uint bi = 0u;
      for (uint c = 0u; c < a.top; ++c) {
        float pair = 0.0f;
        for (uint k = 0u; k < a.rank / 32u; ++k) pair += part[k][c];
        const float u = as_type<float>(row.entries[c].score_bits);
        const float sc = u + a.edge_w * float(bfloat(pair));
        scores[c] = sc;
        if (row.entries[c].token < a.vocab && sc > best) { best = sc; bi = c; }
      }
      float denom = 0.0f;
      for (uint c = 0u; c < a.top; ++c) {
        if (row.entries[c].token < a.vocab) denom += fast::exp(scores[c] - best);
      }
      prev = row.entries[bi].token;
      seq[1u + e] = prev;
      conf[e] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
