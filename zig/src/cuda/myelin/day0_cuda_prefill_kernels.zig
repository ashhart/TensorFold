//! Self-contained headerless CUDA C batched prefill kernels: BF16 GEMM, batched RoPE+KV write, causal GQA prefill.
const std = @import("std");
const Driver = @import("../driver.zig").Driver;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const nvrtc = @import("nvrtc.zig");
const dk = @import("day0_cuda_kernels.zig");
const Allocator = std.mem.Allocator;

pub const max_prefill_chunk: u32 = 128;

pub const GemmArgs = extern struct { m: u32, n: u32, k: u32, has_bias: u32 };
pub const EmbedRowsArgs = extern struct { m: u32, hidden: u32 };
pub const RopePrefillTblArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    start_pos: u32,
    m: u32,
    max_seq: u32,
    mscale: f32,
    no_rope: u32,
    kv_fp16: u32,
};
pub const AttnPrefillArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    m: u32,
    max_seq: u32,
    scale: f32,
    window: u32,
    softcap: f32,
    kv_fp16: u32,
};

pub const prefill_structs =
    \\struct GemmArgs { u32_t m, n, k, has_bias; };
    \\struct EmbedRowsArgs { u32_t m, hidden; };
    \\struct RopePrefillTblArgs { u32_t heads, kv_heads, head_dim, rot_dim, start_pos, m, max_seq; float mscale; u32_t no_rope, kv_fp16; };
    \\struct AttnPrefillArgs { u32_t heads, kv_heads, head_dim, start_pos, m, max_seq; float scale; u32_t window; float softcap; u32_t kv_fp16; };
    \\
;

/// Baseline tiled shared-memory BF16 GEMM (0-ULP oracle for OpenKind.day0_gemm, sequential K FMA order).
pub const gemm_body =
    \\// MYELIN_BLOCK: 128, 1, 1
    \\// MYELIN_TILE: 32, 32, 16
    \\extern "C" __global__ void day0_cuda_gemm_bf16(
    \\    const bf16_t* __restrict__ X,
    \\    const bf16_t* __restrict__ W,
    \\    const bf16_t* __restrict__ B,
    \\    bf16_t* __restrict__ Y,
    \\    GemmArgs a) {
    \\  const u32_t r0 = blockIdx.y * 32u;
    \\  const u32_t c0 = blockIdx.x * 32u;
    \\  if (r0 >= a.m || c0 >= a.n) return;
    \\  __shared__ float xs[32 * 17];
    \\  __shared__ float ws[32 * 17];
    \\  const u32_t tid = threadIdx.x;
    \\  const u32_t tx = tid & 15u;
    \\  const u32_t ty = tid >> 4u;
    \\  float acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    \\  for (u32_t k0 = 0u; k0 < a.k; k0 += 16u) {
    \\    for (u32_t i = tid; i < 32u * 16u; i += 128u) {
    \\      const u32_t r = i >> 4u, c = i & 15u;
    \\      xs[r * 17u + c] = (r0 + r < a.m && k0 + c < a.k) ? bf16_to_f32(X[(u64_t)(r0 + r) * a.k + k0 + c]) : 0.0f;
    \\      ws[r * 17u + c] = (c0 + r < a.n && k0 + c < a.k) ? bf16_to_f32(W[(u64_t)(c0 + r) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    __syncthreads();
    \\    const u32_t klim = (a.k - k0 < 16u) ? (a.k - k0) : 16u;
    \\    for (u32_t kk = 0u; kk < klim; ++kk) {
    \\      const float b0 = ws[(tx * 2u) * 17u + kk];
    \\      const float b1 = ws[(tx * 2u + 1u) * 17u + kk];
    \\      #pragma unroll
    \\      for (u32_t mi = 0u; mi < 4u; ++mi) {
    \\        const float av = xs[(ty * 4u + mi) * 17u + kk];
    \\        acc[mi][0] = fmaf(av, b0, acc[mi][0]);
    \\        acc[mi][1] = fmaf(av, b1, acc[mi][1]);
    \\      }
    \\    }
    \\    __syncthreads();
    \\  }
    \\  #pragma unroll
    \\  for (u32_t mi = 0u; mi < 4u; ++mi) {
    \\    const u32_t row = r0 + ty * 4u + mi;
    \\    if (row >= a.m) continue;
    \\    #pragma unroll
    \\    for (u32_t ni = 0u; ni < 2u; ++ni) {
    \\      const u32_t col = c0 + tx * 2u + ni;
    \\      if (col < a.n) {
    \\        float v = acc[mi][ni];
    \\        if (a.has_bias) v += bf16_to_f32(B[col]);
    \\        Y[(u64_t)row * a.n + col] = f32_to_bf16(v);
    \\      }
    \\    }
    \\  }
    \\}
    \\
;

/// Baseline causal online-softmax GQA prefill kernel (0-ULP oracle for OpenKind.day0_prefill).
pub const prefill_attn_body =
    \\// MYELIN_BLOCK: 128, 1, 1
    \\extern "C" __global__ void day0_cuda_gqa_prefill(
    \\    const bf16_t* __restrict__ Q,
    \\    const bf16_t* __restrict__ K_CACHE,
    \\    const bf16_t* __restrict__ V_CACHE,
    \\    bf16_t* __restrict__ OUT,
    \\    AttnPrefillArgs a) {
    \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
    \\  const u32_t qh = blockIdx.x, r = blockIdx.y;
    \\  if (qh >= a.heads || r >= a.m) return;
    \\  const u32_t seq_len = a.start_pos + r + 1u;
    \\  const u32_t t_start = (a.window > 0u && seq_len > a.window) ? (seq_len - a.window) : 0u;
    \\  const u32_t kh = qh / (a.heads / a.kv_heads);
    \\  const u32_t D = a.head_dim;
    \\  const bf16_t* q = Q + ((u64_t)r * a.heads + qh) * D;
    \\  const bf16_t* kc = K_CACHE + (u64_t)kh * a.max_seq * D;
    \\  const bf16_t* vc = V_CACHE + (u64_t)kh * a.max_seq * D;
    \\  __shared__ float q_sh[256];
    \\  __shared__ float sg_out[4 * 256];
    \\  __shared__ float sg_m[4];
    \\  __shared__ float sg_l[4];
    \\  for (u32_t d = tid; d < D; d += 128u) q_sh[d] = bf16_to_f32(q[d]);
    \\  __syncthreads();
    \\  float m_sg = neg_inf_f32(), l_sg = 0.0f;
    \\  float os[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    \\  for (u32_t t = t_start + wid; t < seq_len; t += 4u) {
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
    \\  bf16_t* out_row = OUT + ((u64_t)r * a.heads + qh) * D;
    \\  for (u32_t d = tid; d < D; d += 128u) {
    \\    float acc = 0.0f;
    \\    for (u32_t s = 0u; s < 4u; ++s) acc = fmaf(sc[s], sg_out[s * 256u + d], acc);
    \\    out_row[d] = f32_to_bf16(acc * inv_l);
    \\  }
    \\}
    \\
;

pub const gemm_source = dk.cuda_prelude ++ prefill_structs ++ gemm_body;
pub const prefill_attn_source = dk.cuda_prelude ++ prefill_structs ++ prefill_attn_body;

pub const all_prefill_source = dk.cuda_prelude ++ prefill_structs ++ gemm_body ++ prefill_attn_body ++
    \\extern "C" __global__ void day0_cuda_embed_rows(const bf16_t* __restrict__ E, const u32_t* __restrict__ IDS, bf16_t* __restrict__ OUT, EmbedRowsArgs a) {
    \\  const u32_t d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    \\  if (d >= a.hidden || r >= a.m) return;
    \\  OUT[(u64_t)r * a.hidden + d] = E[(u64_t)IDS[r] * a.hidden + d];
    \\}
    \\extern "C" __global__ void day0_cuda_rope_kv_rows_tbl(bf16_t* __restrict__ Q, const bf16_t* __restrict__ K, const bf16_t* __restrict__ V, bf16_t* __restrict__ K_CACHE, bf16_t* __restrict__ V_CACHE, const float* __restrict__ INV_FREQ, RopePrefillTblArgs a) {
    \\  const u32_t half_d = a.head_dim >> 1u, half_rot = a.rot_dim >> 1u;
    \\  const u32_t d = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y, r = blockIdx.z;
    \\  if (d >= half_d || h >= a.heads + a.kv_heads || r >= a.m) return;
    \\  const u32_t pos = a.start_pos + r;
    \\  const bool do_rot = (a.no_rope == 0u) && (d < half_rot);
    \\  const u32_t i0 = (d < half_rot) ? d : (a.rot_dim + (d - half_rot) * 2u);
    \\  const u32_t i1 = (d < half_rot) ? (d + half_rot) : (i0 + 1u);
    \\  float c = 1.0f, s = 0.0f;
    \\  if (do_rot) { const float ang = (float)pos * INV_FREQ[d]; c = cosf(ang) * a.mscale; s = sinf(ang) * a.mscale; }
    \\  if (h < a.heads) {
    \\    if (do_rot) {
    \\      const u64_t base = ((u64_t)r * a.heads + h) * a.head_dim;
    \\      const float q0 = bf16_to_f32(Q[base + i0]), q1 = bf16_to_f32(Q[base + i1]);
    \\      Q[base + i0] = f32_to_bf16(q0 * c - q1 * s);
    \\      Q[base + i1] = f32_to_bf16(q1 * c + q0 * s);
    \\    }
    \\  } else {
    \\    const u32_t kh = h - a.heads;
    \\    const u64_t kbase = ((u64_t)r * a.kv_heads + kh) * a.head_dim;
    \\    const u64_t dst = ((u64_t)kh * a.max_seq + pos) * a.head_dim;
    \\    const float k0 = bf16_to_f32(K[kbase + i0]), k1 = bf16_to_f32(K[kbase + i1]);
    \\    K_CACHE[dst + i0] = kv_store(do_rot ? (k0 * c - k1 * s) : k0, a.kv_fp16);
    \\    K_CACHE[dst + i1] = kv_store(do_rot ? (k1 * c + k0 * s) : k1, a.kv_fp16);
    \\    V_CACHE[dst + i0] = kv_store(bf16_to_f32(V[kbase + i0]), a.kv_fp16);
    \\    V_CACHE[dst + i1] = kv_store(bf16_to_f32(V[kbase + i1]), a.kv_fp16);
    \\  }
    \\}
    \\
;

pub const PrefillModule = struct {
    mod: Module,
    embed_rows: Function,
    gemm_bf16: Function,
    rope_kv_rows_tbl: Function,
    gqa_prefill: Function,

    const sym_names = [_][:0]const u8{
        "day0_cuda_embed_rows",
        "day0_cuda_gemm_bf16",
        "day0_cuda_rope_kv_rows_tbl",
        "day0_cuda_gqa_prefill",
    };

    pub fn init(gpa: Allocator, d: *const Driver, nv: *const nvrtc.Nvrtc, sm: u32) !PrefillModule {
        var log_buf: [2048]u8 = undefined;
        var log_len: usize = 0;
        const ptx = try nv.compileToPtx(gpa, all_prefill_source, sm, &log_buf, &log_len);
        defer gpa.free(ptx);
        var jit_log: [1024]u8 = @splat(0);
        var mod = try Module.loadPtx(d, ptx, &jit_log);
        errdefer mod.unload();
        var funcs: [sym_names.len]Function = undefined;
        for (sym_names, 0..) |nm, i| funcs[i] = try mod.function(nm);
        return .{
            .mod = mod,
            .embed_rows = funcs[0],
            .gemm_bf16 = funcs[1],
            .rope_kv_rows_tbl = funcs[2],
            .gqa_prefill = funcs[3],
        };
    }

    pub fn deinit(self: *PrefillModule) void {
        self.mod.unload();
    }
};
