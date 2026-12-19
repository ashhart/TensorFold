//! Headerless CUDA C GatedDeltaNet kernels: depthwise conv1d+SiLU, FP32 delta recurrence, gated RMSNorm.
const std = @import("std");
const Driver = @import("../driver.zig").Driver;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const nvrtc = @import("nvrtc.zig");
const dk = @import("day0_cuda_kernels.zig");
const Allocator = std.mem.Allocator;

pub const ConvSiluArgs = extern struct { m: u32, conv_dim: u32, taps: u32, has_bias: u32 };
pub const GdnStepArgs = extern struct { m: u32, nk: u32, nv: u32, dk: u32, dv: u32 };
pub const GdnNormGateArgs = extern struct { m: u32, nv: u32, dv: u32, eps: f32 };

pub const deltanet_structs =
    \\struct ConvSiluArgs { u32_t m, conv_dim, taps, has_bias; };
    \\struct GdnStepArgs { u32_t m, nk, nv, dk, dv; };
    \\struct GdnNormGateArgs { u32_t m, nv, dv; float eps; };
    \\
;

/// Baseline FP32 GatedDeltaNet recurrence step (0-ULP oracle for OpenKind.day0_deltanet).
pub const gdn_step_body =
    \\// MYELIN_BLOCK: 32, 1, 1
    \\extern "C" __global__ void day0_cuda_gdn_step(
    \\    const bf16_t* __restrict__ QKV_ACT,
    \\    const bf16_t* __restrict__ A_IN,
    \\    const bf16_t* __restrict__ B_IN,
    \\    const float* __restrict__ A_LOG,
    \\    const float* __restrict__ DT_BIAS,
    \\    float* __restrict__ STATE,
    \\    bf16_t* __restrict__ Y_REC,
    \\    GdnStepArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u;
    \\  const u32_t vh = blockIdx.x, vd = blockIdx.y;
    \\  if (vh >= a.nv || vd >= a.dv) return;
    \\  const u32_t kh = vh / (a.nv / a.nk);
    \\  const u32_t count = a.dk >> 5u;
    \\  const u32_t conv_dim = 2u * a.nk * a.dk + a.nv * a.dv;
    \\  const u64_t scol = ((u64_t)vh * a.dv + vd) * a.dk + lane * count;
    \\  float state[8];
    \\  for (u32_t p = 0u; p < count; ++p) state[p] = STATE[scol + p];
    \\  const float a_log = A_LOG[vh], dt_b = DT_BIAS[vh];
    \\  const float q_sc = bf16_to_f32(f32_to_bf16(1.0f / (float)a.dk));
    \\  const float k_sc = bf16_to_f32(f32_to_bf16(rsqrtf((float)a.dk)));
    \\  for (u32_t r = 0u; r < a.m; ++r) {
    \\    const u64_t rbase = (u64_t)r * conv_dim;
    \\    const u64_t qbase = rbase + (u64_t)kh * a.dk + lane * count;
    \\    const u64_t kbase = rbase + (u64_t)(a.nk + kh) * a.dk + lane * count;
    \\    float qv[8], kv[8], q_sq = 0.0f, k_sq = 0.0f;
    \\    for (u32_t p = 0u; p < count; ++p) {
    \\      qv[p] = bf16_to_f32(QKV_ACT[qbase + p]);
    \\      kv[p] = bf16_to_f32(QKV_ACT[kbase + p]);
    \\      q_sq = fmaf(qv[p], qv[p], q_sq);
    \\      k_sq = fmaf(kv[p], kv[p], k_sq);
    \\    }
    \\    const float q_inv = rsqrtf(warp_sum(q_sq) / (float)a.dk + 1e-6f);
    \\    const float k_inv = rsqrtf(warp_sum(k_sq) / (float)a.dk + 1e-6f);
    \\    for (u32_t p = 0u; p < count; ++p) {
    \\      qv[p] = bf16_to_f32(f32_to_bf16(q_sc * bf16_to_f32(f32_to_bf16(qv[p] * q_inv))));
    \\      kv[p] = bf16_to_f32(f32_to_bf16(k_sc * bf16_to_f32(f32_to_bf16(kv[p] * k_inv))));
    \\    }
    \\    const u64_t at = (u64_t)r * a.nv + vh;
    \\    const float shifted = bf16_to_f32(f32_to_bf16(bf16_to_f32(A_IN[at]) + dt_b));
    \\    const float sp = bf16_to_f32(f32_to_bf16(fmaxf(shifted, 0.0f) + logf(1.0f + expf(-fabsf(shifted)))));
    \\    const float forget = expf(-expf(a_log) * sp);
    \\    const float mix = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-bf16_to_f32(B_IN[at])))));
    \\    const float val = bf16_to_f32(QKV_ACT[rbase + (u64_t)(2u * a.nk * a.dk) + (u64_t)vh * a.dv + vd]);
    \\    float remembered = 0.0f;
    \\    for (u32_t p = 0u; p < count; ++p) {
    \\      state[p] *= forget;
    \\      remembered = fmaf(state[p], kv[p], remembered);
    \\    }
    \\    remembered = warp_sum(remembered);
    \\    const float corr = (val - remembered) * mix;
    \\    float res = 0.0f;
    \\    for (u32_t p = 0u; p < count; ++p) {
    \\      state[p] = fmaf(kv[p], corr, state[p]);
    \\      res = fmaf(state[p], qv[p], res);
    \\    }
    \\    res = warp_sum(res);
    \\    if (lane == 0u) Y_REC[at * a.dv + vd] = f32_to_bf16(res);
    \\  }
    \\  for (u32_t p = 0u; p < count; ++p) STATE[scol + p] = state[p];
    \\}
    \\
;

pub const deltanet_step_source = dk.cuda_prelude ++ deltanet_structs ++ gdn_step_body;

pub const all_deltanet_source = dk.cuda_prelude ++ deltanet_structs ++ gdn_step_body ++
    \\extern "C" __global__ void day0_cuda_gdn_conv_silu(
    \\    const bf16_t* __restrict__ QKV_IN,
    \\    const bf16_t* __restrict__ CONV_W,
    \\    const bf16_t* __restrict__ CONV_B,
    \\    bf16_t* __restrict__ CONV_STATE,
    \\    bf16_t* __restrict__ QKV_OUT,
    \\    ConvSiluArgs a) {
    \\  const u32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    \\  if (c >= a.conv_dim) return;
    \\  const u32_t taps = a.taps < 8u ? a.taps : 8u;
    \\  const u32_t keep = taps - 1u;
    \\  float w[8], hist[7];
    \\  const u64_t wbase = (u64_t)c * taps;
    \\  for (u32_t t = 0u; t < taps; ++t) w[t] = bf16_to_f32(CONV_W[wbase + t]);
    \\  for (u32_t t = 0u; t < keep; ++t) hist[t] = bf16_to_f32(CONV_STATE[(u64_t)t * a.conv_dim + c]);
    \\  const float bias = a.has_bias ? bf16_to_f32(CONV_B[c]) : 0.0f;
    \\  for (u32_t r = 0u; r < a.m; ++r) {
    \\    const float cur = bf16_to_f32(QKV_IN[(u64_t)r * a.conv_dim + c]);
    \\    float acc = bias;
    \\    for (u32_t t = 0u; t < keep; ++t) acc = fmaf(w[t], hist[t], acc);
    \\    acc = fmaf(w[keep], cur, acc);
    \\    for (u32_t t = 0u; t + 1u < keep; ++t) hist[t] = hist[t + 1u];
    \\    if (keep > 0u) hist[keep - 1u] = cur;
    \\    const float rounded = bf16_to_f32(f32_to_bf16(acc));
    \\    const float sig = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-rounded))));
    \\    QKV_OUT[(u64_t)r * a.conv_dim + c] = f32_to_bf16(rounded * sig);
    \\  }
    \\  for (u32_t t = 0u; t < keep; ++t) CONV_STATE[(u64_t)t * a.conv_dim + c] = f32_to_bf16(hist[t]);
    \\}
    \\extern "C" __global__ void day0_cuda_gdn_norm_gate(
    \\    const bf16_t* __restrict__ Y_REC,
    \\    const bf16_t* __restrict__ Z,
    \\    const bf16_t* __restrict__ NORM_W,
    \\    bf16_t* __restrict__ OUT,
    \\    GdnNormGateArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u, vh = blockIdx.x, r = blockIdx.y;
    \\  if (vh >= a.nv || r >= a.m) return;
    \\  const u64_t base = ((u64_t)r * a.nv + vh) * a.dv;
    \\  float vals[8], ss = 0.0f;
    \\  u32_t c = 0u;
    \\  for (u32_t d = lane; d < a.dv; d += 32u, ++c) {
    \\    const float v = bf16_to_f32(Y_REC[base + d]);
    \\    if (c < 8u) vals[c] = v;
    \\    ss = fmaf(v, v, ss);
    \\  }
    \\  const float inv = rsqrtf(warp_sum(ss) / (float)a.dv + a.eps);
    \\  c = 0u;
    \\  for (u32_t d = lane; d < a.dv; d += 32u, ++c) {
    \\    const float v = (c < 8u) ? vals[c] : bf16_to_f32(Y_REC[base + d]);
    \\    const float normed = bf16_to_f32(f32_to_bf16(bf16_to_f32(NORM_W[d]) * (v * inv)));
    \\    const float z = bf16_to_f32(Z[base + d]);
    \\    OUT[base + d] = f32_to_bf16((z / (1.0f + expf(-z))) * normed);
    \\  }
    \\}
    \\
;

pub const DeltaNetModule = struct {
    mod: Module,
    conv_silu: Function,
    gdn_step: Function,
    norm_gate: Function,

    const sym_names = [_][:0]const u8{
        "day0_cuda_gdn_conv_silu",
        "day0_cuda_gdn_step",
        "day0_cuda_gdn_norm_gate",
    };

    pub fn init(gpa: Allocator, d: *const Driver, nv: *const nvrtc.Nvrtc, sm: u32) !DeltaNetModule {
        var log_buf: [2048]u8 = undefined;
        var log_len: usize = 0;
        const ptx = try nv.compileToPtx(gpa, all_deltanet_source, sm, &log_buf, &log_len);
        defer gpa.free(ptx);
        var jit_log: [1024]u8 = @splat(0);
        var mod = try Module.loadPtx(d, ptx, &jit_log);
        errdefer mod.unload();
        var funcs: [sym_names.len]Function = undefined;
        for (sym_names, 0..) |nm, i| funcs[i] = try mod.function(nm);
        return .{
            .mod = mod,
            .conv_silu = funcs[0],
            .gdn_step = funcs[1],
            .norm_gate = funcs[2],
        };
    }

    pub fn deinit(self: *DeltaNetModule) void {
        self.mod.unload();
    }
};
