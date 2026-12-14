//! Amazon-FMR/Ergo (`ErgoForCausalLM`) architecture utilities, load-time checkpoint
//! transpose helpers, CPU numerical references, and unit tests.
//!
//! Matches ERGO_TENSORFOLD_SPEC.md & vLLM#71117 1:1:
//!   - 3:1 local/global attention schedule: `isLocalLayer(l) = ((l + 1) % 4 != 0)`
//!   - Local layers: 512-token sliding window + interleaved-pair FP32 RoPE (`theta = 1e6`)
//!   - Global layers (`3, 7, 11, ..., 63`): full causal + NoPE
//!   - `rms_norm_eps = 1e-12` across all RMSNorms
//!   - FP32 residual stream with gated spherical residual (numerically stable `s < 1` vs `s >= 1`)
//!   - Layer 0 dense non-gated ReLU^2 FFN; Layers 1..63 routed 256-expert ReLU^2 MoE (top-8,
//!     sigmoid + router_bias, scaling factor 2*sqrt(2), per-expert output RMSNorm) + shared expert
//!   - Checkpoint `[in, out]` transposes on load: `gate_kernel`, `shared_up_proj`, `shared_down_proj`
const std = @import("std");
const cfg_mod = @import("config.zig");
const st = @import("safetensors.zig");
const tfq5_mod = @import("tfq5.zig");
const ref = @import("ergo_ref.zig"); // the reference math, host-testable: bf16, router and rope
pub const bf16ToF32 = ref.bf16ToF32;
pub const f32ToBf16 = ref.f32ToBf16;
pub const bf16Round = ref.bf16Round;
pub const qkScale = ref.qkScale;
pub const qkScaled = ref.qkScaled;
pub const sigmoidTopkRouterCpu = ref.sigmoidTopkRouterCpu;
pub const interleavedRopeCpu = ref.interleavedRopeCpu;
pub const ropeTable = ref.ropeTable;
pub const fillInvFreq = ref.fillInvFreq;
pub const ropeTableWithInvFreq = ref.ropeTableWithInvFreq;
pub const invFreq = ref.invFreq;

pub const default_rms_norm_eps: f32 = 1e-12;
pub const default_rope_theta: f64 = 1_000_000.0;
pub const default_routed_scaling_factor: f32 = 2.8284271247461903; // 2 * sqrt(2)
pub const default_local_window: usize = 512;
pub const default_global_every_n: usize = 4;
pub const dspark_target_layers = [5]usize{ 1, 16, 31, 46, 61 };

pub inline fn isLocalLayer(layer_idx: usize, global_every_n: usize) bool {
    const n = @max(@as(usize, 1), global_every_n);
    return ((layer_idx + 1) % n) != 0;
}

pub inline fn isMoeLayer(layer_idx: usize, num_dense_blocks: usize) bool {
    return layer_idx >= num_dense_blocks;
}

pub inline fn localRingSlot(pos: u32, ring_size: u32) u32 {
    return if (ring_size != 0) (pos % ring_size) else pos;
}

pub const SphericalCoefs = struct {
    branch_coef: f32,
    res_coef: f32,
};

/// Numerically stable gated spherical residual coefficients matching `kernels/ergo.metal`:
///   branch_coef = sigmoid(s)
///   res_coef    = sqrt(1 - sig^2)               for s < 1
///               = sig * sqrt(2*e^-s + e^-2s)    for s >= 1
pub fn sphericalCoefs(s: f32) SphericalCoefs {
    const sig: f32 = if (s >= 0.0)
        1.0 / (1.0 + @exp(-s))
    else blk: {
        const ep = @exp(s);
        break :blk ep / (1.0 + ep);
    };
    const res_coef: f32 = if (s < 1.0)
        @sqrt(@max(1.0 - sig * sig, 0.0))
    else blk: {
        const es = @exp(-s);
        break :blk sig * @sqrt(@mulAdd(f32, 2.0, es, es * es));
    };
    return .{ .branch_coef = sig, .res_coef = res_coef };
}

pub inline fn roundBf16(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

pub inline fn relu2Bf16(x: f32) u16 {
    const r = @max(x, 0.0);
    return f32ToBf16(r * r);
}

/// Transpose a raw 2D `[in_rows, in_cols]` BF16/F16/F32 safetensor into row-major `[in_cols, in_rows]` BF16.
/// Used on load for verified Ergo `[in, out]` checkpoint tensors:
///   - `gate_kernel`      [H, E] -> [E, H]
///   - `shared_up_proj`   [H, S] -> [S, H]
///   - `shared_down_proj` [S, H] -> [H, S]
pub fn transposeTensorToBf16(t: st.Tensor, dst_bf16: []u16, in_rows: usize, in_cols: usize) void {
    std.debug.assert(dst_bf16.len >= in_rows * in_cols);
    switch (t.dtype) {
        .bf16 => {
            const src = t.asSlice(u16);
            for (0..in_rows) |r| {
                const row_base = r * in_cols;
                for (0..in_cols) |c| {
                    dst_bf16[c * in_rows + r] = src[row_base + c];
                }
            }
        },
        .f16 => {
            const src = t.asSlice(u16);
            for (0..in_rows) |r| {
                const row_base = r * in_cols;
                for (0..in_cols) |c| {
                    const h: f16 = @bitCast(src[row_base + c]);
                    dst_bf16[c * in_rows + r] = f32ToBf16(@floatCast(h));
                }
            }
        },
        .f32 => {
            const src = t.asSlice(f32);
            for (0..in_rows) |r| {
                const row_base = r * in_cols;
                for (0..in_cols) |c| {
                    dst_bf16[c * in_rows + r] = f32ToBf16(src[row_base + c]);
                }
            }
        },
        else => @panic("Unsupported Ergo tensor dtype for transpose"),
    }
}

pub fn rmsNormF32(x: []const f32, weight: []const f32, eps: f32, out: []f32) void {
    var sq: f32 = 0.0;
    for (x) |v| sq = @mulAdd(f32, v, v, sq);
    const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, weight, out) |v, w, *dst| {
        dst.* = v * inv * w;
    }
}

/// Exact CPU reference for `ergo_residual_norm_f32_bf16`.
pub fn residualNormCpu(
    branch_bf16: []const u16,
    shared_bf16: ?[]const u16,
    shared_scale: ?[]const f32,
    post_w: []const f32,
    res_scale: []const f32,
    next_w: []const f32,
    residual_f32: []f32,
    next_in_bf16: []u16,
    eps: f32,
) void {
    const H = residual_f32.len;
    var inv_s: f32 = 0.0;
    if (shared_bf16) |sh| {
        var sq_s: f32 = 0.0;
        for (sh) |b| {
            const fv = bf16ToF32(b);
            sq_s = @mulAdd(f32, fv, fv, sq_s);
        }
        inv_s = 1.0 / @sqrt(sq_s / @as(f32, @floatFromInt(H)) + eps);
    }

    var sq_b: f32 = 0.0;
    for (0..H) |c| {
        var b_val = bf16ToF32(branch_bf16[c]);
        if (shared_bf16) |sh| {
            const s_norm = roundBf16(bf16ToF32(sh[c]) * inv_s * shared_scale.?[c]);
            b_val = roundBf16(b_val + s_norm);
        }
        sq_b = @mulAdd(f32, b_val, b_val, sq_b);
    }
    const inv_b = 1.0 / @sqrt(sq_b / @as(f32, @floatFromInt(H)) + eps);

    var sq_r: f32 = 0.0;
    for (0..H) |c| {
        var b_val = bf16ToF32(branch_bf16[c]);
        if (shared_bf16) |sh| {
            const s_norm = roundBf16(bf16ToF32(sh[c]) * inv_s * shared_scale.?[c]);
            b_val = roundBf16(b_val + s_norm);
        }
        const b_norm = b_val * inv_b * post_w[c];
        const coefs = sphericalCoefs(res_scale[c]);
        const r_new = @mulAdd(f32, coefs.branch_coef, b_norm, coefs.res_coef * residual_f32[c]);
        residual_f32[c] = r_new;
        sq_r = @mulAdd(f32, r_new, r_new, sq_r);
    }

    const inv_r = 1.0 / @sqrt(sq_r / @as(f32, @floatFromInt(H)) + eps);
    for (0..H) |c| {
        next_in_bf16[c] = f32ToBf16(residual_f32[c] * inv_r * next_w[c]);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================
test {
    _ = @import("ergo_test.zig");
    _ = @import("weights.zig");
    _ = @import("tfq3.zig");
}

test {
    _ = @import("ergo_batched_test.zig");
}
