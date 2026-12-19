//! Self-contained headerless CUDA C kernels for Day-0 MLX 2/3/4/6/8-bit affine quant, QK-Norm, and Top-K MoE.
const std = @import("std");
const Driver = @import("../driver.zig").Driver;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const nvrtc = @import("nvrtc.zig");
const dk = @import("day0_cuda_kernels.zig");
const Allocator = std.mem.Allocator;

pub const QmvArgs = extern struct { n: u32, k: u32, bits: u32, group: u32, has_bias: u32 };
pub const QmmArgs = extern struct { m: u32, n: u32, k: u32, bits: u32, group: u32, has_bias: u32 };
pub const QEmbedArgs = extern struct { m: u32, hidden: u32, bits: u32, group: u32 };
pub const QkNormArgs = extern struct { heads: u32, head_dim: u32, rows: u32, eps: f32, flags: u32 };
pub const MoeRouteArgs = extern struct {
    experts: u32,
    top_k: u32,
    flags: u32,
    scaling: f32,
    logit_scale: f32,
    has_bias: u32,
};
pub const MoeLinearArgs = extern struct {
    n: u32,
    k: u32,
    bits: u32,
    group: u32,
    slot: u32,
    w_stride_elems: u64,
    sb_stride_elems: u64,
};
pub const MoeAccumArgs = extern struct { hidden: u32, slot: u32, first: u32 };

pub const quant_structs =
    \\struct QmvArgs { u32_t n, k, bits, group, has_bias; };
    \\struct QmmArgs { u32_t m, n, k, bits, group, has_bias; };
    \\struct QEmbedArgs { u32_t m, hidden, bits, group; };
    \\struct QkNormArgs { u32_t heads, head_dim, rows; float eps; u32_t flags; };
    \\struct MoeRouteArgs { u32_t experts, top_k, flags; float scaling, logit_scale; u32_t has_bias; };
    \\struct MoeLinearArgs { u32_t n, k, bits, group, slot; u64_t w_stride_elems, sb_stride_elems; };
    \\struct MoeAccumArgs { u32_t hidden, slot, first; };
    \\
;

pub const qdot_helpers =
    \\__device__ __forceinline__ float day0_unpack3(const u32_t* ws, u32_t i) {
    \\  const u32_t bit = i * 3u;
    \\  const u32_t wi = bit >> 5u, sh = bit & 31u;
    \\  u32_t q = ws[wi] >> sh;
    \\  if (sh > 29u) q |= ws[wi + 1u] << (32u - sh);
    \\  return (float)(q & 7u);
    \\}
    \\__device__ __forceinline__ float day0_unpack6(const u32_t* ws, u32_t i) {
    \\  const u32_t bit = i * 6u;
    \\  const u32_t wi = bit >> 5u, sh = bit & 31u;
    \\  u32_t q = ws[wi] >> sh;
    \\  if (sh > 26u) q |= ws[wi + 1u] << (32u - sh);
    \\  return (float)(q & 0x3Fu);
    \\}
    \\__device__ __forceinline__ float qdot4_step(const bf16_t* x, float q0, float q1, float q2, float q3, float* xs_out) {
    \\  const float x0 = bf16_to_f32(x[0]), x1 = bf16_to_f32(x[1]), x2 = bf16_to_f32(x[2]), x3 = bf16_to_f32(x[3]);
    \\  *xs_out += (x0 + x1) + (x2 + x3);
    \\  float d = x0 * q0;
    \\  d = fmaf(x1, q1, d);
    \\  d = fmaf(x2, q2, d);
    \\  return fmaf(x3, q3, d);
    \\}
    \\__device__ __forceinline__ float day0_qdot_row(const bf16_t* X, const u32_t* wr, const bf16_t* sr, const bf16_t* br, u32_t k, u32_t bits, u32_t group, u32_t lane) {
    \\  const u32_t ng = k / group;
    \\  float acc = 0.0f;
    \\  if (bits == 4u) {
    \\    const u32_t wpg = group >> 3u, g_step = 32u / wpg, sub_g = lane / wpg, sub_w = lane - sub_g * wpg;
    \\    for (u32_t g = sub_g; g < ng; g += g_step) {
    \\      const float s = bf16_to_f32(sr[g]), b = bf16_to_f32(br[g]);
    \\      const u32_t w = wr[g * wpg + sub_w];
    \\      const u32_t k0 = g * group + sub_w * 8u;
    \\      float xs = 0.0f;
    \\      float d = qdot4_step(X + k0, (float)(w & 0xFu), (float)((w >> 4u) & 0xFu), (float)((w >> 8u) & 0xFu), (float)((w >> 12u) & 0xFu), &xs);
    \\      d += qdot4_step(X + k0 + 4u, (float)((w >> 16u) & 0xFu), (float)((w >> 20u) & 0xFu), (float)((w >> 24u) & 0xFu), (float)((w >> 28u) & 0xFu), &xs);
    \\      acc = fmaf(s, d, fmaf(b, xs, acc));
    \\    }
    \\  } else if (bits == 8u) {
    \\    const u32_t wpg = group >> 2u, g_step = 32u / wpg, sub_g = lane / wpg, sub_w = lane - sub_g * wpg;
    \\    for (u32_t g = sub_g; g < ng; g += g_step) {
    \\      const float s = bf16_to_f32(sr[g]), b = bf16_to_f32(br[g]);
    \\      const u32_t w = wr[g * wpg + sub_w];
    \\      const u32_t k0 = g * group + sub_w * 4u;
    \\      float xs = 0.0f;
    \\      float d = qdot4_step(X + k0, (float)(w & 0xFFu), (float)((w >> 8u) & 0xFFu), (float)((w >> 16u) & 0xFFu), (float)((w >> 24u) & 0xFFu), &xs);
    \\      acc = fmaf(s, d, fmaf(b, xs, acc));
    \\    }
    \\  } else if (bits == 2u) {
    \\    const u32_t wpg = group >> 4u, g_step = 32u / wpg, sub_g = lane / wpg, sub_w = lane - sub_g * wpg;
    \\    for (u32_t g = sub_g; g < ng; g += g_step) {
    \\      const float s = bf16_to_f32(sr[g]), b = bf16_to_f32(br[g]);
    \\      const u32_t w = wr[g * wpg + sub_w];
    \\      const u32_t k0 = g * group + sub_w * 16u;
    \\      float d = 0.0f, xs = 0.0f;
    \\      #pragma unroll
    \\      for (u32_t j = 0u; j < 4u; ++j) {
    \\        const u32_t sh = j * 8u;
    \\        d += qdot4_step(X + k0 + j * 4u, (float)((w >> sh) & 3u), (float)((w >> (sh + 2u)) & 3u), (float)((w >> (sh + 4u)) & 3u), (float)((w >> (sh + 6u)) & 3u), &xs);
    \\      }
    \\      acc = fmaf(s, d, fmaf(b, xs, acc));
    \\    }
    \\  } else if (bits == 3u) {
    \\    const u32_t bpg = group >> 5u, g_step = 32u / bpg, sub_g = lane / bpg, sub_b = lane - sub_g * bpg;
    \\    for (u32_t g = sub_g; g < ng; g += g_step) {
    \\      const float s = bf16_to_f32(sr[g]), b = bf16_to_f32(br[g]);
    \\      const u32_t wb = (g * bpg + sub_b) * 3u;
    \\      const u32_t ws[3] = { wr[wb], wr[wb + 1u], wr[wb + 2u] };
    \\      const u32_t k0 = g * group + sub_b * 32u;
    \\      float d = 0.0f, xs = 0.0f;
    \\      #pragma unroll
    \\      for (u32_t j = 0u; j < 8u; ++j) {
    \\        d += qdot4_step(X + k0 + j * 4u, day0_unpack3(ws, j * 4u), day0_unpack3(ws, j * 4u + 1u), day0_unpack3(ws, j * 4u + 2u), day0_unpack3(ws, j * 4u + 3u), &xs);
    \\      }
    \\      acc = fmaf(s, d, fmaf(b, xs, acc));
    \\    }
    \\  } else {
    \\    const u32_t bpg = group >> 4u, g_step = 32u / bpg, sub_g = lane / bpg, sub_b = lane - sub_g * bpg;
    \\    for (u32_t g = sub_g; g < ng; g += g_step) {
    \\      const float s = bf16_to_f32(sr[g]), b = bf16_to_f32(br[g]);
    \\      const u32_t wb = (g * bpg + sub_b) * 3u;
    \\      const u32_t ws[3] = { wr[wb], wr[wb + 1u], wr[wb + 2u] };
    \\      const u32_t k0 = g * group + sub_b * 16u;
    \\      float d = 0.0f, xs = 0.0f;
    \\      #pragma unroll
    \\      for (u32_t j = 0u; j < 4u; ++j) {
    \\        d += qdot4_step(X + k0 + j * 4u, day0_unpack6(ws, j * 4u), day0_unpack6(ws, j * 4u + 1u), day0_unpack6(ws, j * 4u + 2u), day0_unpack6(ws, j * 4u + 3u), &xs);
    \\      }
    \\      acc = fmaf(s, d, fmaf(b, xs, acc));
    \\    }
    \\  }
    \\  return warp_sum(acc);
    \\}
    \\
;

/// Baseline MLX 2/3/4/6/8-bit affine QMV kernel (0-ULP oracle for OpenKind.day0_qmv).
pub const qmv_body =
    \\// MYELIN_BLOCK: 128, 1, 1
    \\// MYELIN_COLS: 1
    \\extern "C" __global__ void day0_cuda_qmv_affine(
    \\    const bf16_t* __restrict__ X,
    \\    const u32_t* __restrict__ W,
    \\    const bf16_t* __restrict__ S,
    \\    const bf16_t* __restrict__ B,
    \\    const bf16_t* __restrict__ BIAS,
    \\    bf16_t* __restrict__ Y,
    \\    QmvArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, nwarps = blockDim.x >> 5u;
    \\  const u32_t row = blockIdx.x * nwarps + wid;
    \\  if (row >= a.n) return;
    \\  const u32_t ng = a.k / a.group;
    \\  const u64_t nw = ((u64_t)a.k * a.bits) / 32u;
    \\  float sum = day0_qdot_row(X, W + (u64_t)row * nw, S + (u64_t)row * ng, B + (u64_t)row * ng, a.k, a.bits, a.group, lane);
    \\  if (lane == 0u) {
    \\    if (a.has_bias) sum += bf16_to_f32(BIAS[row]);
    \\    Y[row] = f32_to_bf16(sum);
    \\  }
    \\}
    \\
;

/// Baseline batched M>1 MLX affine QMM kernel (0-ULP oracle for OpenKind.day0_qmm).
pub const qmm_body =
    \\// MYELIN_BLOCK: 128, 1, 1
    \\// MYELIN_COLS: 1
    \\// MYELIN_TILE: 4, 1, 16
    \\extern "C" __global__ void day0_cuda_qmm_affine(
    \\    const bf16_t* __restrict__ X,
    \\    const u32_t* __restrict__ W,
    \\    const bf16_t* __restrict__ S,
    \\    const bf16_t* __restrict__ B,
    \\    const bf16_t* __restrict__ BIAS,
    \\    bf16_t* __restrict__ Y,
    \\    QmmArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, nwarps = blockDim.x >> 5u;
    \\  const u32_t col = blockIdx.x * nwarps + wid;
    \\  const u32_t r0 = blockIdx.y * 4u;
    \\  if (col >= a.n || r0 >= a.m) return;
    \\  const u32_t nr = (a.m - r0 < 4u) ? (a.m - r0) : 4u;
    \\  const u32_t ng = a.k / a.group;
    \\  const u64_t nw = ((u64_t)a.k * a.bits) / 32u;
    \\  const u32_t* wr = W + (u64_t)col * nw;
    \\  const bf16_t* sr = S + (u64_t)col * ng;
    \\  const bf16_t* br = B + (u64_t)col * ng;
    \\  const float bv = a.has_bias ? bf16_to_f32(BIAS[col]) : 0.0f;
    \\  for (u32_t r = 0u; r < nr; ++r) {
    \\    const float sum = day0_qdot_row(X + (u64_t)(r0 + r) * a.k, wr, sr, br, a.k, a.bits, a.group, lane);
    \\    if (lane == 0u) Y[(u64_t)(r0 + r) * a.n + col] = f32_to_bf16(sum + bv);
    \\  }
    \\}
    \\
;

pub const qmv_source = dk.cuda_prelude ++ quant_structs ++ qdot_helpers ++ qmv_body;
pub const qmm_source = dk.cuda_prelude ++ quant_structs ++ qdot_helpers ++ qmm_body;

pub const all_quant_source = dk.cuda_prelude ++ quant_structs ++ qdot_helpers ++ qmv_body ++ qmm_body ++
    \\extern "C" __global__ void day0_cuda_embed_quant_rows(const u32_t* __restrict__ W, const bf16_t* __restrict__ S, const bf16_t* __restrict__ B, const u32_t* __restrict__ IDS, bf16_t* __restrict__ OUT, QEmbedArgs a) {
    \\  const u32_t d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    \\  if (d >= a.hidden || r >= a.m) return;
    \\  const u32_t tok = IDS[r], ng = a.hidden / a.group, g = d / a.group;
    \\  const float s = bf16_to_f32(S[(u64_t)tok * ng + g]), b = bf16_to_f32(B[(u64_t)tok * ng + g]);
    \\  const u32_t bit = d * a.bits, wi = bit >> 5u, sh = bit & 31u;
    \\  const u64_t nw = ((u64_t)a.hidden * a.bits) / 32u;
    \\  const u32_t* wr = W + (u64_t)tok * nw;
    \\  u32_t code = wr[wi] >> sh;
    \\  if (sh + a.bits > 32u) code |= wr[wi + 1u] << (32u - sh);
    \\  code &= (1u << a.bits) - 1u;
    \\  OUT[(u64_t)r * a.hidden + d] = f32_to_bf16(fmaf((float)code, s, b));
    \\}
    \\extern "C" __global__ void day0_cuda_qk_norm(bf16_t* __restrict__ X, const bf16_t* __restrict__ W, QkNormArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u, h = blockIdx.x, r = blockIdx.y;
    \\  if (h >= a.heads || r >= a.rows) return;
    \\  bf16_t* row = X + ((u64_t)r * a.heads + h) * a.head_dim;
    \\  const bool add_one = (a.flags & 1u) != 0u;
    \\  float reg[8], ss = 0.0f;
    \\  u32_t c = 0u;
    \\  for (u32_t d = lane; d < a.head_dim; d += 32u, ++c) {
    \\    const float v = bf16_to_f32(row[d]);
    \\    if (c < 8u) reg[c] = v;
    \\    ss = fmaf(v, v, ss);
    \\  }
    \\  const float inv = rsqrtf(warp_sum(ss) / (float)a.head_dim + a.eps);
    \\  c = 0u;
    \\  for (u32_t d = lane; d < a.head_dim; d += 32u, ++c) {
    \\    const float v = (c < 8u) ? reg[c] : bf16_to_f32(row[d]);
    \\    const float wv = add_one ? (1.0f + bf16_to_f32(W[d])) : bf16_to_f32(W[d]);
    \\    row[d] = f32_to_bf16(wv * (v * inv));
    \\  }
    \\}
    \\extern "C" __global__ void day0_cuda_moe_route(const bf16_t* __restrict__ LOGITS, const bf16_t* __restrict__ BIAS, u32_t* __restrict__ OUT_IDS, float* __restrict__ OUT_W, MoeRouteArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u;
    \\  const u32_t E = a.experts < 256u ? a.experts : 256u;
    \\  const u32_t K = a.top_k < 16u ? a.top_k : 16u;
    \\  const bool use_sig = (a.flags & 2u) != 0u, do_renorm = (a.flags & 1u) != 0u;
    \\  float vals[8], scores[8], m_loc = neg_inf_f32();
    \\  u32_t cnt = 0u;
    \\  for (u32_t e = lane; e < E; e += 32u, ++cnt) {
    \\    const float v = bf16_to_f32(LOGITS[e]) * a.logit_scale;
    \\    vals[cnt] = v;
    \\    m_loc = fmaxf(m_loc, v);
    \\  }
    \\  if (use_sig) {
    \\    for (u32_t j = 0u; j < cnt; ++j) {
    \\      const u32_t e = lane + j * 32u;
    \\      const float s = 1.0f / (1.0f + expf(-vals[j]));
    \\      vals[j] = s;
    \\      scores[j] = a.has_bias ? (s + bf16_to_f32(BIAS[e])) : s;
    \\    }
    \\  } else {
    \\    const float m_all = warp_max(m_loc);
    \\    float sl = 0.0f;
    \\    for (u32_t j = 0u; j < cnt; ++j) { vals[j] = expf(vals[j] - m_all); sl += vals[j]; }
    \\    const float denom = warp_sum(sl), inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    \\    for (u32_t j = 0u; j < cnt; ++j) {
    \\      const u32_t e = lane + j * 32u;
    \\      vals[j] *= inv;
    \\      scores[j] = a.has_bias ? (vals[j] + bf16_to_f32(BIAS[e])) : vals[j];
    \\    }
    \\  }
    \\  float sel_sum = 0.0f;
    \\  for (u32_t k = 0u; k < K; ++k) {
    \\    float bv = neg_inf_f32();
    \\    u32_t be = 0xFFFFFFFFu;
    \\    for (u32_t j = 0u; j < cnt; ++j) {
    \\      const u32_t e = lane + j * 32u;
    \\      if (scores[j] > bv) { bv = scores[j]; be = e; }
    \\    }
    \\    const float gmax = warp_max(bv);
    \\    const u32_t win = warp_min_u32((bv == gmax && be != 0xFFFFFFFFu) ? be : 0xFFFFFFFFu);
    \\    float w_win = 0.0f;
    \\    for (u32_t j = 0u; j < cnt; ++j) {
    \\      if (lane + j * 32u == win) { w_win = vals[j]; scores[j] = neg_inf_f32(); }
    \\    }
    \\    const float w_bc = warp_sum(w_win);
    \\    if (lane == 0u) {
    \\      OUT_IDS[k] = (win == 0xFFFFFFFFu) ? 0u : win;
    \\      OUT_W[k] = w_bc;
    \\      sel_sum += w_bc;
    \\    }
    \\  }
    \\  if (lane == 0u) {
    \\    const float mult = (do_renorm && sel_sum > 0.0f) ? (a.scaling / sel_sum) : a.scaling;
    \\    for (u32_t k = 0u; k < K; ++k) OUT_W[k] *= mult;
    \\  }
    \\}
    \\extern "C" __global__ void day0_cuda_moe_linear_bf16(const bf16_t* __restrict__ X, const bf16_t* __restrict__ W, const u32_t* __restrict__ IDS, bf16_t* __restrict__ Y, MoeLinearArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, nwarps = blockDim.x >> 5u;
    \\  const u32_t row = blockIdx.x * nwarps + wid;
    \\  if (row >= a.n) return;
    \\  const u32_t eid = IDS[a.slot];
    \\  const bf16_t* wrow = W + (u64_t)eid * a.w_stride_elems + (u64_t)row * a.k;
    \\  float acc = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (u32_t j = lane * 8u; j < a.k; j += 256u) acc += bf16_dot4(X + j, wrow + j) + bf16_dot4(X + j + 4u, wrow + j + 4u);
    \\  } else {
    \\    for (u32_t j = lane; j < a.k; j += 32u) acc = fmaf(bf16_to_f32(X[j]), bf16_to_f32(wrow[j]), acc);
    \\  }
    \\  const float sum = warp_sum(acc);
    \\  if (lane == 0u) Y[row] = f32_to_bf16(sum);
    \\}
    \\extern "C" __global__ void day0_cuda_moe_linear_quant(const bf16_t* __restrict__ X, const u32_t* __restrict__ W, const bf16_t* __restrict__ S, const bf16_t* __restrict__ B, const u32_t* __restrict__ IDS, bf16_t* __restrict__ Y, MoeLinearArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, nwarps = blockDim.x >> 5u;
    \\  const u32_t row = blockIdx.x * nwarps + wid;
    \\  if (row >= a.n) return;
    \\  const u32_t eid = IDS[a.slot], ng = a.k / a.group;
    \\  const u64_t nw = ((u64_t)a.k * a.bits) / 32u;
    \\  const u32_t* wr = W + (u64_t)eid * a.w_stride_elems + (u64_t)row * nw;
    \\  const bf16_t* sr = S + (u64_t)eid * a.sb_stride_elems + (u64_t)row * ng;
    \\  const bf16_t* br = B + (u64_t)eid * a.sb_stride_elems + (u64_t)row * ng;
    \\  const float sum = day0_qdot_row(X, wr, sr, br, a.k, a.bits, a.group, lane);
    \\  if (lane == 0u) Y[row] = f32_to_bf16(sum);
    \\}
    \\extern "C" __global__ void day0_cuda_moe_accum(bf16_t* __restrict__ DST, const bf16_t* __restrict__ SRC, const float* __restrict__ WEIGHTS, MoeAccumArgs a) {
    \\  const u32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\  if (gid >= a.hidden) return;
    \\  const float v = WEIGHTS[a.slot] * bf16_to_f32(SRC[gid]);
    \\  DST[gid] = a.first ? f32_to_bf16(v) : f32_to_bf16(bf16_to_f32(DST[gid]) + v);
    \\}
    \\
;

pub const QuantModule = struct {
    mod: Module,
    embed_quant: Function,
    qk_norm: Function,
    qmv_affine: Function,
    qmm_affine: Function,
    moe_route: Function,
    moe_bf16: Function,
    moe_quant: Function,
    moe_accum: Function,

    const sym_names = [_][:0]const u8{
        "day0_cuda_embed_quant_rows",
        "day0_cuda_qk_norm",
        "day0_cuda_qmv_affine",
        "day0_cuda_qmm_affine",
        "day0_cuda_moe_route",
        "day0_cuda_moe_linear_bf16",
        "day0_cuda_moe_linear_quant",
        "day0_cuda_moe_accum",
    };

    pub fn init(gpa: Allocator, d: *const Driver, nv: *const nvrtc.Nvrtc, sm: u32) !QuantModule {
        var log_buf: [2048]u8 = undefined;
        var log_len: usize = 0;
        const ptx = try nv.compileToPtx(gpa, all_quant_source, sm, &log_buf, &log_len);
        defer gpa.free(ptx);
        var jit_log: [1024]u8 = @splat(0);
        var mod = try Module.loadPtx(d, ptx, &jit_log);
        errdefer mod.unload();
        var funcs: [sym_names.len]Function = undefined;
        for (sym_names, 0..) |nm, i| funcs[i] = try mod.function(nm);
        return .{
            .mod = mod,
            .embed_quant = funcs[0],
            .qk_norm = funcs[1],
            .qmv_affine = funcs[2],
            .qmm_affine = funcs[3],
            .moe_route = funcs[4],
            .moe_bf16 = funcs[5],
            .moe_quant = funcs[6],
            .moe_accum = funcs[7],
        };
    }

    pub fn deinit(self: *QuantModule) void {
        self.mod.unload();
    }
};
