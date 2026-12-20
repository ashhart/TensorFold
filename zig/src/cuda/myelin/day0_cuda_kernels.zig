//! Headerless CUDA C Day-0 kernels: BF16/FP16 prelude, norms, GEMV, GQA attention, RoPE, gating, argmax.
const std = @import("std");
const Driver = @import("../driver.zig").Driver;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const nvrtc = @import("nvrtc.zig");
const hw_cg = @import("day0_cuda_codegen_hw.zig");
const Allocator = std.mem.Allocator;

pub const NormArgs = extern struct { hidden: u32, rows: u32, eps: f32 };
pub const NormExtArgs = extern struct { hidden: u32, rows: u32, eps: f32, flags: u32, res_scale: f32 };
pub const AddScaledArgs = extern struct { total: u32, res_scale: f32 };
pub const ScaleArgs = extern struct { total: u32, scale: f32 };
pub const ActMulArgs = extern struct { n: u32, act: u32 };
pub const GemvArgs = extern struct { n: u32, k: u32, has_bias: u32 };
pub const RopeTblArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    pos: u32,
    max_seq: u32,
    mscale: f32,
    no_rope: u32,
    kv_fp16: u32,
};
pub const AttnArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    max_seq: u32,
    scale: f32,
    window: u32,
    softcap: f32,
    kv_fp16: u32,
};
pub const SplitGateArgs = extern struct { heads: u32, head_dim: u32, rows: u32, mode: u32 };
pub const LogitPostArgs = extern struct { vocab: u32, softcap: f32, scale: f32 };
pub const ArgmaxArgs = extern struct { vocab: u32, blocks: u32 };
pub const SharedGateAccumArgs = extern struct { hidden: u32, rows: u32 };

/// Pure IEEE-754 headerless CUDA C++ prelude shared by every Day-0 baseline and NVRTC synthesized variant.
pub const cuda_prelude =
    \\typedef unsigned short bf16_t;
    \\typedef unsigned short fp16_t;
    \\typedef unsigned int u32_t;
    \\typedef unsigned long long u64_t;
    \\__device__ __forceinline__ float neg_inf_f32() { return __int_as_float(0xFF800000); }
    \\__device__ __forceinline__ float clamp_f(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
    \\__device__ __forceinline__ float bf16_to_f32(bf16_t v) { return __uint_as_float(((u32_t)v) << 16u); }
    \\__device__ __forceinline__ bf16_t f32_to_bf16(float f) {
    \\  u32_t u = __float_as_uint(f);
    \\  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (bf16_t)((u >> 16u) | 0x0040u);
    \\  u32_t lsb = (u >> 16u) & 1u;
    \\  u += 0x7FFFu + lsb;
    \\  return (bf16_t)(u >> 16u);
    \\}
    \\__device__ __forceinline__ float fp16_to_f32(fp16_t h) {
    \\  u32_t s = ((u32_t)(h & 0x8000u)) << 16u;
    \\  u32_t e = (h >> 10u) & 0x1Fu;
    \\  u32_t m = h & 0x03FFu;
    \\  if (e == 0u) {
    \\    if (m == 0u) return __uint_as_float(s);
    \\    float v = (float)m * 5.9604644775390625e-8f;
    \\    return s ? -v : v;
    \\  }
    \\  if (e == 31u) return __uint_as_float(s | 0x7F800000u | (m << 13u));
    \\  return __uint_as_float(s | ((e + 112u) << 23u) | (m << 13u));
    \\}
    \\__device__ __forceinline__ fp16_t f32_to_fp16(float f) {
    \\  u32_t u = __float_as_uint(f);
    \\  u32_t s = (u >> 16u) & 0x8000u;
    \\  u32_t a = u & 0x7FFFFFFFu;
    \\  if (a > 0x7F800000u) return (fp16_t)(s | 0x7E00u);
    \\  if (a >= 0x47800000u) return (fp16_t)(s | 0x7C00u);
    \\  if (a < 0x38800000u) {
    \\    if (a < 0x33000000u) return (fp16_t)s;
    \\    u32_t shift = 113u - (a >> 23u);
    \\    u32_t mant = (a & 0x007FFFFFu) | 0x00800000u;
    \\    u32_t half_bit = 1u << (shift + 12u);
    \\    u32_t lsb = (mant >> (shift + 13u)) & 1u;
    \\    return (fp16_t)(s | ((mant + half_bit - 1u + lsb) >> (shift + 13u)));
    \\  }
    \\  u32_t e = (a >> 23u) - 112u;
    \\  u32_t m = a & 0x007FFFFFu;
    \\  u32_t lsb = (m >> 13u) & 1u;
    \\  u32_t r = m + 0x0FFFu + lsb;
    \\  if (r >= 0x00800000u) { r = 0u; e += 1u; }
    \\  if (e >= 31u) return (fp16_t)(s | 0x7C00u);
    \\  return (fp16_t)(s | (e << 10u) | (r >> 13u));
    \\}
    \\__device__ __forceinline__ float kv_load(const bf16_t* p, u64_t idx, u32_t kv_fp16) {
    \\  return kv_fp16 ? fp16_to_f32(p[idx]) : bf16_to_f32(p[idx]);
    \\}
    \\__device__ __forceinline__ bf16_t kv_store(float v, u32_t kv_fp16) {
    \\  return kv_fp16 ? f32_to_fp16(v) : f32_to_bf16(v);
    \\}
    \\__device__ __forceinline__ float warp_sum(float v) {
    \\  v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    \\  v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    \\  v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    \\  v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    \\  v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    \\  return __shfl_sync(0xFFFFFFFFu, v, 0);
    \\}
    \\__device__ __forceinline__ float warp_max(float v) {
    \\  v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 16));
    \\  v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 8));
    \\  v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 4));
    \\  v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 2));
    \\  v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 1));
    \\  return __shfl_sync(0xFFFFFFFFu, v, 0);
    \\}
    \\__device__ __forceinline__ u32_t warp_min_u32(u32_t v) {
    \\  u32_t o;
    \\  o = __shfl_down_sync(0xFFFFFFFFu, v, 16); v = o < v ? o : v;
    \\  o = __shfl_down_sync(0xFFFFFFFFu, v, 8); v = o < v ? o : v;
    \\  o = __shfl_down_sync(0xFFFFFFFFu, v, 4); v = o < v ? o : v;
    \\  o = __shfl_down_sync(0xFFFFFFFFu, v, 2); v = o < v ? o : v;
    \\  o = __shfl_down_sync(0xFFFFFFFFu, v, 1); v = o < v ? o : v;
    \\  return __shfl_sync(0xFFFFFFFFu, v, 0);
    \\}
    \\__device__ __forceinline__ float day0_erff(float x) {
    \\  const float ax = fabsf(x);
    \\  const float t = 1.0f / (1.0f + 0.3275911f * ax);
    \\  const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    \\  const float r = 1.0f - poly * expf(-ax * ax);
    \\  return x >= 0.0f ? r : -r;
    \\}
    \\__device__ __forceinline__ float day0_activate(float x, u32_t act) {
    \\  if (act == 0u) return x / (1.0f + expf(-x));
    \\  if (act == 1u) {
    \\    if (x >= 10.0f) return x;
    \\    if (x <= -10.0f) return 0.0f;
    \\    const float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    \\    return 0.5f * x * (1.0f + tanhf(clamp_f(c, -15.0f, 15.0f)));
    \\  }
    \\  if (act == 2u) return 0.5f * x * (1.0f + day0_erff(x * 0.7071067811865475f));
    \\  if (act == 3u) return fmaxf(x, 0.0f);
    \\  const float r = fmaxf(x, 0.0f);
    \\  return r * r;
    \\}
    \\__device__ __forceinline__ float bf16_dot4(const bf16_t* a, const bf16_t* b) {
    \\  float s = bf16_to_f32(a[0]) * bf16_to_f32(b[0]);
    \\  s = fmaf(bf16_to_f32(a[1]), bf16_to_f32(b[1]), s);
    \\  s = fmaf(bf16_to_f32(a[2]), bf16_to_f32(b[2]), s);
    \\  return fmaf(bf16_to_f32(a[3]), bf16_to_f32(b[3]), s);
    \\}
    \\
;

pub const core_structs =
    \\struct NormArgs { u32_t hidden, rows; float eps; };
    \\struct NormExtArgs { u32_t hidden, rows; float eps; u32_t flags; float res_scale; };
    \\struct AddScaledArgs { u32_t total; float res_scale; };
    \\struct ScaleArgs { u32_t total; float scale; };
    \\struct ActMulArgs { u32_t n, act; };
    \\struct GemvArgs { u32_t n, k, has_bias; };
    \\struct RopeTblArgs { u32_t heads, kv_heads, head_dim, rot_dim, pos, max_seq; float mscale; u32_t no_rope, kv_fp16; };
    \\struct AttnArgs { u32_t heads, kv_heads, head_dim, seq_len, max_seq; float scale; u32_t window; float softcap; u32_t kv_fp16; };
    \\struct SplitGateArgs { u32_t heads, head_dim, rows, mode; };
    \\struct LogitPostArgs { u32_t vocab; float softcap, scale; };
    \\struct ArgmaxArgs { u32_t vocab, blocks; };
    \\struct SharedGateAccumArgs { u32_t hidden, rows; };
    \\
;

/// Baseline fused residual add + RMSNorm kernel (0-ULP oracle for OpenKind.day0_add_norm).
pub const add_norm_body =
    \\// MYELIN_BLOCK: 256, 1, 1
    \\extern "C" __global__ void day0_cuda_fused_add_norm(
    \\    const bf16_t* H,
    \\    const bf16_t* __restrict__ R,
    \\    const bf16_t* __restrict__ W,
    \\    bf16_t* HO,
    \\    bf16_t* __restrict__ XO,
    \\    NormArgs a) {
    \\  __shared__ float red[8];
    \\  const u32_t tid = threadIdx.x;
    \\  const u32_t lane = tid & 31u, wid = tid >> 5u;
    \\  const u64_t base = (u64_t)blockIdx.y * a.hidden;
    \\  float ss = 0.0f;
    \\  for (u32_t blk = tid * 4u; blk < a.hidden; blk += 1024u) {
    \\    for (u32_t u = 0u; u < 4u && blk + u < a.hidden; ++u) {
    \\      const u32_t i = blk + u;
    \\      const bf16_t h = f32_to_bf16(bf16_to_f32(H[base + i]) + bf16_to_f32(R[base + i]));
    \\      HO[base + i] = h;
    \\      const float hf = bf16_to_f32(h);
    \\      ss = fmaf(hf, hf, ss);
    \\    }
    \\  }
    \\  ss = warp_sum(ss);
    \\  if (lane == 0u) red[wid] = ss;
    \\  __syncthreads();
    \\  float total = 0.0f;
    \\  for (u32_t w = 0u; w < 8u; ++w) total += red[w];
    \\  const float inv = rsqrtf(total / (float)a.hidden + a.eps);
    \\  for (u32_t blk = tid * 4u; blk < a.hidden; blk += 1024u) {
    \\    for (u32_t u = 0u; u < 4u && blk + u < a.hidden; ++u) {
    \\      const u32_t i = blk + u;
    \\      XO[base + i] = f32_to_bf16(bf16_to_f32(W[i]) * (bf16_to_f32(HO[base + i]) * inv));
    \\    }
    \\  }
    \\}
    \\
;

/// Baseline BF16 warp-per-row GEMV kernel (0-ULP oracle for OpenKind.day0_gemv).
pub const gemv_body =
    \\// MYELIN_BLOCK: 128, 1, 1
    \\// MYELIN_COLS: 1
    \\extern "C" __global__ void day0_cuda_gemv_bf16(
    \\    const bf16_t* __restrict__ X,
    \\    const bf16_t* __restrict__ W,
    \\    const bf16_t* __restrict__ B,
    \\    bf16_t* __restrict__ Y,
    \\    GemvArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u;
    \\  const u32_t wid = threadIdx.x >> 5u;
    \\  const u32_t nwarps = blockDim.x >> 5u;
    \\  const u32_t row = blockIdx.x * nwarps + wid;
    \\  if (row >= a.n) return;
    \\  const bf16_t* wrow = W + (u64_t)row * a.k;
    \\  float acc = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (u32_t j = lane * 8u; j < a.k; j += 256u) {
    \\      acc += bf16_dot4(X + j, wrow + j) + bf16_dot4(X + j + 4u, wrow + j + 4u);
    \\    }
    \\  } else {
    \\    const u32_t k4 = a.k & ~3u;
    \\    for (u32_t j = lane * 4u; j < k4; j += 128u) acc += bf16_dot4(X + j, wrow + j);
    \\    for (u32_t j = k4 + lane; j < a.k; j += 32u) acc = fmaf(bf16_to_f32(X[j]), bf16_to_f32(wrow[j]), acc);
    \\  }
    \\  float sum = warp_sum(acc);
    \\  if (lane == 0u) {
    \\    if (a.has_bias) sum += bf16_to_f32(B[row]);
    \\    Y[row] = f32_to_bf16(sum);
    \\  }
    \\}
    \\
;

/// Baseline GQA decode attention kernel (0-ULP oracle for OpenKind.day0_attn; exact BF16/FP16 KV).
pub const attn_body =
    \\// MYELIN_BLOCK: 128, 1, 1
    \\extern "C" __global__ void day0_cuda_gqa_attn(
    \\    const bf16_t* __restrict__ Q,
    \\    const bf16_t* __restrict__ K_CACHE,
    \\    const bf16_t* __restrict__ V_CACHE,
    \\    bf16_t* __restrict__ OUT,
    \\    AttnArgs a) {
    \\  const u32_t tid = threadIdx.x;
    \\  const u32_t lane = tid & 31u, wid = tid >> 5u;
    \\  const u32_t qh = blockIdx.x;
    \\  if (qh >= a.heads) return;
    \\  const u32_t kh = qh / (a.heads / a.kv_heads);
    \\  const u32_t D = a.head_dim;
    \\  const u32_t t_start = (a.window > 0u && a.seq_len > a.window) ? (a.seq_len - a.window) : 0u;
    \\  const bf16_t* q = Q + (u64_t)qh * D;
    \\  const bf16_t* kc = K_CACHE + (u64_t)kh * a.max_seq * D;
    \\  const bf16_t* vc = V_CACHE + (u64_t)kh * a.max_seq * D;
    \\  __shared__ float q_sh[256];
    \\  __shared__ float sg_out[4 * 256];
    \\  __shared__ float sg_m[4];
    \\  __shared__ float sg_l[4];
    \\  for (u32_t d = tid; d < D; d += 128u) q_sh[d] = bf16_to_f32(q[d]);
    \\  __syncthreads();
    \\  float m_sg = neg_inf_f32();
    \\  float l_sg = 0.0f;
    \\  float os[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    \\  for (u32_t t = t_start + wid; t < a.seq_len; t += 4u) {
    \\    const u64_t tbase = (u64_t)t * D;
    \\    float dotp = 0.0f;
    \\    for (u32_t d = lane; d < D; d += 32u) dotp = fmaf(q_sh[d], kv_load(kc, tbase + d, a.kv_fp16), dotp);
    \\    float score = warp_sum(dotp) * a.scale;
    \\    if (a.softcap > 0.0f) score = a.softcap * tanhf(clamp_f(score / a.softcap, -15.0f, 15.0f));
    \\    const float m_new = fmaxf(m_sg, score);
    \\    const float alpha = (m_sg > neg_inf_f32()) ? expf(m_sg - m_new) : 0.0f;
    \\    const float p = expf(score - m_new);
    \\    l_sg = l_sg * alpha + p;
    \\    m_sg = m_new;
    \\    u32_t c = 0u;
    \\    for (u32_t d = lane; d < D; d += 32u, ++c) os[c] = fmaf(p, kv_load(vc, tbase + d, a.kv_fp16), os[c] * alpha);
    \\  }
    \\  u32_t c = 0u;
    \\  for (u32_t d = lane; d < D; d += 32u, ++c) sg_out[wid * 256u + d] = os[c];
    \\  if (lane == 0u) { sg_m[wid] = m_sg; sg_l[wid] = l_sg; }
    \\  __syncthreads();
    \\  float m_all = neg_inf_f32();
    \\  for (u32_t s = 0u; s < 4u; ++s) if (sg_l[s] > 0.0f) m_all = fmaxf(m_all, sg_m[s]);
    \\  float sc[4], l_all = 0.0f;
    \\  for (u32_t s = 0u; s < 4u; ++s) {
    \\    sc[s] = (sg_l[s] > 0.0f) ? expf(sg_m[s] - m_all) : 0.0f;
    \\    l_all += sg_l[s] * sc[s];
    \\  }
    \\  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    \\  for (u32_t d = tid; d < D; d += 128u) {
    \\    float acc = 0.0f;
    \\    for (u32_t s = 0u; s < 4u; ++s) acc = fmaf(sc[s], sg_out[s * 256u + d], acc);
    \\    OUT[(u64_t)qh * D + d] = f32_to_bf16(acc * inv_l);
    \\  }
    \\}
    \\
;

pub const add_norm_source = cuda_prelude ++ core_structs ++ add_norm_body;
pub const gemv_source = cuda_prelude ++ core_structs ++ gemv_body;
pub const gate_up_source = cuda_prelude ++ core_structs ++ hw_cg.baseline_gate_up_body;
pub const attn_source = cuda_prelude ++ core_structs ++ attn_body;

pub const all_core_source = cuda_prelude ++ core_structs ++ add_norm_body ++ gemv_body ++ hw_cg.baseline_gate_up_body ++ attn_body ++
    \\extern "C" __global__ void day0_cuda_embed(const bf16_t* __restrict__ E, bf16_t* __restrict__ OUT, u32_t token_id, u32_t hidden) {
    \\  const u32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\  if (gid < hidden) OUT[gid] = E[(u64_t)token_id * hidden + gid];
    \\}
    \\extern "C" __global__ void day0_cuda_scale_bf16(bf16_t* __restrict__ X, ScaleArgs a) {
    \\  const u32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\  if (gid < a.total) X[gid] = f32_to_bf16(bf16_to_f32(X[gid]) * a.scale);
    \\}
    \\extern "C" __global__ void day0_cuda_add(const bf16_t* H, const bf16_t* __restrict__ R, bf16_t* HO, u32_t n) {
    \\  const u32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\  if (gid < n) HO[gid] = f32_to_bf16(bf16_to_f32(H[gid]) + bf16_to_f32(R[gid]));
    \\}
    \\extern "C" __global__ void day0_cuda_add_scaled(const bf16_t* H, const bf16_t* __restrict__ R, bf16_t* HO, AddScaledArgs a) {
    \\  const u32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\  if (gid < a.total) HO[gid] = f32_to_bf16(fmaf(a.res_scale, bf16_to_f32(R[gid]), bf16_to_f32(H[gid])));
    \\}
    \\extern "C" __global__ void day0_cuda_rms_norm(const bf16_t* X, const bf16_t* __restrict__ W, bf16_t* XO, NormArgs a) {
    \\  __shared__ float red[8];
    \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
    \\  const u64_t base = (u64_t)blockIdx.y * a.hidden;
    \\  float ss = 0.0f;
    \\  for (u32_t i = tid; i < a.hidden; i += 256u) { const float v = bf16_to_f32(X[base + i]); ss = fmaf(v, v, ss); }
    \\  ss = warp_sum(ss);
    \\  if (lane == 0u) red[wid] = ss;
    \\  __syncthreads();
    \\  float total = 0.0f;
    \\  for (u32_t w = 0u; w < 8u; ++w) total += red[w];
    \\  const float inv = rsqrtf(total / (float)a.hidden + a.eps);
    \\  for (u32_t i = tid; i < a.hidden; i += 256u) XO[base + i] = f32_to_bf16(bf16_to_f32(W[i]) * (bf16_to_f32(X[base + i]) * inv));
    \\}
    \\extern "C" __global__ void day0_cuda_rms_norm_ext(const bf16_t* X, const bf16_t* __restrict__ W, const bf16_t* __restrict__ BIAS, bf16_t* XO, NormExtArgs a) {
    \\  __shared__ float red[8];
    \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
    \\  const u64_t base = (u64_t)blockIdx.y * a.hidden;
    \\  const bool add_one = (a.flags & 1u) != 0u, is_ln = (a.flags & 2u) != 0u;
    \\  float mean = 0.0f;
    \\  if (is_ln) {
    \\    float sm = 0.0f;
    \\    for (u32_t i = tid; i < a.hidden; i += 256u) sm += bf16_to_f32(X[base + i]);
    \\    sm = warp_sum(sm);
    \\    if (lane == 0u) red[wid] = sm;
    \\    __syncthreads();
    \\    float tm = 0.0f;
    \\    for (u32_t w = 0u; w < 8u; ++w) tm += red[w];
    \\    mean = tm / (float)a.hidden;
    \\    __syncthreads();
    \\  }
    \\  float ss = 0.0f;
    \\  for (u32_t i = tid; i < a.hidden; i += 256u) { const float v = bf16_to_f32(X[base + i]) - mean; ss = fmaf(v, v, ss); }
    \\  ss = warp_sum(ss);
    \\  if (lane == 0u) red[wid] = ss;
    \\  __syncthreads();
    \\  float total = 0.0f;
    \\  for (u32_t w = 0u; w < 8u; ++w) total += red[w];
    \\  const float inv = rsqrtf(total / (float)a.hidden + a.eps);
    \\  for (u32_t i = tid; i < a.hidden; i += 256u) {
    \\    const float v = bf16_to_f32(X[base + i]) - mean;
    \\    const float wv = add_one ? (1.0f + bf16_to_f32(W[i])) : bf16_to_f32(W[i]);
    \\    const float y = is_ln ? fmaf(wv, v * inv, bf16_to_f32(BIAS[i])) : (wv * (v * inv));
    \\    XO[base + i] = f32_to_bf16(y);
    \\  }
    \\}
    \\extern "C" __global__ void day0_cuda_fused_add_norm_ext(const bf16_t* H, const bf16_t* __restrict__ R, const bf16_t* __restrict__ W, const bf16_t* __restrict__ BIAS, bf16_t* HO, bf16_t* __restrict__ XO, NormExtArgs a) {
    \\  __shared__ float red[8];
    \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
    \\  const u64_t base = (u64_t)blockIdx.y * a.hidden;
    \\  const bool add_one = (a.flags & 1u) != 0u, is_ln = (a.flags & 2u) != 0u;
    \\  float mean = 0.0f;
    \\  if (is_ln) {
    \\    float sm = 0.0f;
    \\    for (u32_t i = tid; i < a.hidden; i += 256u) {
    \\      const bf16_t h = f32_to_bf16(fmaf(a.res_scale, bf16_to_f32(R[base + i]), bf16_to_f32(H[base + i])));
    \\      HO[base + i] = h;
    \\      sm += bf16_to_f32(h);
    \\    }
    \\    sm = warp_sum(sm);
    \\    if (lane == 0u) red[wid] = sm;
    \\    __syncthreads();
    \\    float tm = 0.0f;
    \\    for (u32_t w = 0u; w < 8u; ++w) tm += red[w];
    \\    mean = tm / (float)a.hidden;
    \\    __syncthreads();
    \\  } else {
    \\    for (u32_t i = tid; i < a.hidden; i += 256u) {
    \\      HO[base + i] = f32_to_bf16(fmaf(a.res_scale, bf16_to_f32(R[base + i]), bf16_to_f32(H[base + i])));
    \\    }
    \\    __syncthreads();
    \\  }
    \\  float ss = 0.0f;
    \\  for (u32_t i = tid; i < a.hidden; i += 256u) { const float v = bf16_to_f32(HO[base + i]) - mean; ss = fmaf(v, v, ss); }
    \\  ss = warp_sum(ss);
    \\  if (lane == 0u) red[wid] = ss;
    \\  __syncthreads();
    \\  float total = 0.0f;
    \\  for (u32_t w = 0u; w < 8u; ++w) total += red[w];
    \\  const float inv = rsqrtf(total / (float)a.hidden + a.eps);
    \\  for (u32_t i = tid; i < a.hidden; i += 256u) {
    \\    const float v = bf16_to_f32(HO[base + i]) - mean;
    \\    const float wv = add_one ? (1.0f + bf16_to_f32(W[i])) : bf16_to_f32(W[i]);
    \\    const float y = is_ln ? fmaf(wv, v * inv, bf16_to_f32(BIAS[i])) : (wv * (v * inv));
    \\    XO[base + i] = f32_to_bf16(y);
    \\  }
    \\}
    \\extern "C" __global__ void day0_cuda_act_mul(const bf16_t* __restrict__ G, const bf16_t* __restrict__ U, bf16_t* __restrict__ OUT, ActMulArgs a) {
    \\  const u32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\  if (gid < a.n) OUT[gid] = f32_to_bf16(day0_activate(bf16_to_f32(G[gid]), a.act) * bf16_to_f32(U[gid]));
    \\}
    \\extern "C" __global__ void day0_cuda_rope_kv_tbl(bf16_t* __restrict__ Q, const bf16_t* __restrict__ K, const bf16_t* __restrict__ V, bf16_t* __restrict__ K_CACHE, bf16_t* __restrict__ V_CACHE, const float* __restrict__ INV_FREQ, RopeTblArgs a) {
    \\  const u32_t half_d = a.head_dim >> 1u, half_rot = a.rot_dim >> 1u;
    \\  const u32_t d = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y;
    \\  if (d >= half_d || h >= a.heads + a.kv_heads) return;
    \\  const bool do_rot = (a.no_rope == 0u) && (d < half_rot);
    \\  const u32_t i0 = (d < half_rot) ? d : (a.rot_dim + (d - half_rot) * 2u);
    \\  const u32_t i1 = (d < half_rot) ? (d + half_rot) : (i0 + 1u);
    \\  float c = 1.0f, s = 0.0f;
    \\  if (do_rot) { const float ang = (float)a.pos * INV_FREQ[d]; c = cosf(ang) * a.mscale; s = sinf(ang) * a.mscale; }
    \\  if (h < a.heads) {
    \\    if (do_rot) {
    \\      const u32_t base = h * a.head_dim;
    \\      const float q0 = bf16_to_f32(Q[base + i0]), q1 = bf16_to_f32(Q[base + i1]);
    \\      Q[base + i0] = f32_to_bf16(q0 * c - q1 * s);
    \\      Q[base + i1] = f32_to_bf16(q1 * c + q0 * s);
    \\    }
    \\  } else {
    \\    const u32_t kh = h - a.heads, kbase = kh * a.head_dim;
    \\    const u64_t dst = ((u64_t)kh * a.max_seq + a.pos) * a.head_dim;
    \\    const float k0 = bf16_to_f32(K[kbase + i0]), k1 = bf16_to_f32(K[kbase + i1]);
    \\    K_CACHE[dst + i0] = kv_store(do_rot ? (k0 * c - k1 * s) : k0, a.kv_fp16);
    \\    K_CACHE[dst + i1] = kv_store(do_rot ? (k1 * c + k0 * s) : k1, a.kv_fp16);
    \\    V_CACHE[dst + i0] = kv_store(bf16_to_f32(V[kbase + i0]), a.kv_fp16);
    \\    V_CACHE[dst + i1] = kv_store(bf16_to_f32(V[kbase + i1]), a.kv_fp16);
    \\  }
    \\}
    \\extern "C" __global__ void day0_cuda_split_q_gate(const bf16_t* __restrict__ QG, bf16_t* __restrict__ Q, SplitGateArgs a) {
    \\  const u32_t d = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y, r = blockIdx.z;
    \\  if (d >= a.head_dim || h >= a.heads || r >= a.rows) return;
    \\  const u64_t hi = (u64_t)r * a.heads + h;
    \\  Q[hi * a.head_dim + d] = QG[hi * 2u * a.head_dim + d];
    \\}
    \\extern "C" __global__ void day0_cuda_apply_attn_gate(bf16_t* __restrict__ OUT, const bf16_t* __restrict__ GATE, SplitGateArgs a) {
    \\  const u32_t d = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y, r = blockIdx.z;
    \\  if (d >= a.head_dim || h >= a.heads || r >= a.rows) return;
    \\  const u64_t hi = (u64_t)r * a.heads + h;
    \\  const u64_t oi = hi * a.head_dim + d;
    \\  float g = 0.0f;
    \\  if (a.mode == 0u) g = bf16_to_f32(GATE[hi * 2u * a.head_dim + a.head_dim + d]);
    \\  else if (a.mode == 1u) g = bf16_to_f32(GATE[oi]);
    \\  else g = bf16_to_f32(GATE[hi]);
    \\  const float sig = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-g))));
    \\  OUT[oi] = f32_to_bf16(bf16_to_f32(OUT[oi]) * sig);
    \\}
    \\extern "C" __global__ void day0_cuda_logit_post(bf16_t* __restrict__ LOGITS, LogitPostArgs a) {
    \\  const u32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\  if (gid >= a.vocab) return;
    \\  float v = bf16_to_f32(LOGITS[gid]) * a.scale;
    \\  if (a.softcap > 0.0f) v = a.softcap * tanhf(clamp_f(v / a.softcap, -15.0f, 15.0f));
    \\  LOGITS[gid] = f32_to_bf16(v);
    \\}
    \\extern "C" __global__ void day0_cuda_argmax_stage1(const bf16_t* __restrict__ LOGITS, float* __restrict__ BVALS, u32_t* __restrict__ BIDS, ArgmaxArgs a) {
    \\  __shared__ float sv[8];
    \\  __shared__ u32_t si[8];
    \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
    \\  const u32_t stride = a.blocks * blockDim.x;
    \\  float bv = neg_inf_f32();
    \\  u32_t bi = 0xFFFFFFFFu;
    \\  for (u32_t i = blockIdx.x * blockDim.x + tid; i < a.vocab; i += stride) {
    \\    const float v = bf16_to_f32(LOGITS[i]);
    \\    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    \\  }
    \\  const float sm = warp_max(bv);
    \\  const u32_t win = warp_min_u32((bv == sm && bi != 0xFFFFFFFFu) ? bi : 0xFFFFFFFFu);
    \\  if (lane == 0u) { sv[wid] = sm; si[wid] = win; }
    \\  __syncthreads();
    \\  if (wid == 0u) {
    \\    const float v = (lane < 8u) ? sv[lane] : neg_inf_f32();
    \\    const u32_t id = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
    \\    const float gm = warp_max(v);
    \\    const u32_t gw = warp_min_u32((v == gm && id != 0xFFFFFFFFu) ? id : 0xFFFFFFFFu);
    \\    if (lane == 0u) { BVALS[blockIdx.x] = gm; BIDS[blockIdx.x] = gw; }
    \\  }
    \\}
    \\extern "C" __global__ void day0_cuda_argmax_stage2(const float* __restrict__ BVALS, const u32_t* __restrict__ BIDS, u32_t* __restrict__ OUT_ID, ArgmaxArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u;
    \\  float bv = neg_inf_f32();
    \\  u32_t bi = 0xFFFFFFFFu;
    \\  for (u32_t i = lane; i < a.blocks; i += 32u) {
    \\    const float v = BVALS[i];
    \\    const u32_t id = BIDS[i];
    \\    if (id != 0xFFFFFFFFu && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
    \\  }
    \\  const float gm = warp_max(bv);
    \\  const u32_t gw = warp_min_u32((bv == gm && bi != 0xFFFFFFFFu) ? bi : 0xFFFFFFFFu);
    \\  if (lane == 0u) OUT_ID[0] = (gw == 0xFFFFFFFFu) ? 0u : gw;
    \\}
    \\extern "C" __global__ void day0_cuda_shared_gate_accum(bf16_t* __restrict__ RES, const bf16_t* __restrict__ SHARED, const bf16_t* __restrict__ X, const bf16_t* __restrict__ GW, SharedGateAccumArgs a) {
    \\  __shared__ float red[8];
    \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
    \\  const u64_t base = (u64_t)blockIdx.y * a.hidden;
    \\  float acc = 0.0f;
    \\  for (u32_t i = tid; i < a.hidden; i += 256u) acc = fmaf(bf16_to_f32(X[base + i]), bf16_to_f32(GW[i]), acc);
    \\  acc = warp_sum(acc);
    \\  if (lane == 0u) red[wid] = acc;
    \\  __syncthreads();
    \\  float dotv = 0.0f;
    \\  for (u32_t w = 0u; w < 8u; ++w) dotv += red[w];
    \\  const float gate = 1.0f / (1.0f + expf(-dotv));
    \\  for (u32_t i = tid; i < a.hidden; i += 256u) RES[base + i] = f32_to_bf16(fmaf(gate, bf16_to_f32(SHARED[base + i]), bf16_to_f32(RES[base + i])));
    \\}
    \\
;

pub const CoreModule = struct {
    mod: Module,
    embed: Function,
    scale_bf16: Function,
    add: Function,
    add_scaled: Function,
    rms_norm: Function,
    rms_norm_ext: Function,
    fused_add_norm: Function,
    fused_add_norm_ext: Function,
    fused_gate_up_silu: Function,
    gemv_bf16: Function,
    act_mul: Function,
    rope_kv_tbl: Function,
    gqa_attn: Function,
    split_q_gate: Function,
    apply_attn_gate: Function,
    logit_post: Function,
    argmax_stage1: Function,
    argmax_stage2: Function,
    shared_gate_accum: Function,

    pub fn init(gpa: Allocator, d: *const Driver, nv: *const nvrtc.Nvrtc, sm: u32) !CoreModule {
        var log_buf: [2048]u8 = undefined;
        var log_len: usize = 0;
        const ptx = try nv.compileToPtx(gpa, all_core_source, sm, &log_buf, &log_len);
        defer gpa.free(ptx);
        var jit_log: [1024]u8 = @splat(0);
        var mod = try Module.loadPtx(d, ptx, &jit_log);
        errdefer mod.unload();
        var out: CoreModule = undefined;
        out.mod = mod;
        inline for (@typeInfo(CoreModule).@"struct".field_names) |name| {
            if (comptime !std.mem.eql(u8, name, "mod")) {
                const sym: [:0]const u8 = "day0_cuda_" ++ name;
                @field(out, name) = try mod.function(sym);
            }
        }
        return out;
    }

    pub fn deinit(self: *CoreModule) void {
        self.mod.unload();
    }
};
