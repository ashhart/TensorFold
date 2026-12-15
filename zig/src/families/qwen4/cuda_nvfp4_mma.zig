//! Opt-in Qwen4 NVFP4 experts on Blackwell's block-scaled FP4 mma (nvfp4_experts_mma.cu): switch, admission, layouts.
const std = @import("std");

/// Exactly 0 or 1; unset is 0. 1 runs routed NVFP4 experts as NVFP4 rows times NVFP4 weights on sm_120 / sm_121.
pub const env_name = "TF_QWEN4_CUDA_NVFP4_MMA";
/// Output columns a kernel block covers: four warps of four n8 tiles.
pub const block_columns: usize = 128;
/// Inputs one m16n8k64 step reads, and the packed tiles' column count.
pub const step_inputs: usize = 64;
/// Pairs a plan item may hold: the kernel stages 16 rows.
pub const item_rows: usize = 16;
/// Threads a kernel block runs.
pub const block_threads: u32 = 128;
/// Blocks an SM takes at most in the persistent grid.
pub const blocks_per_sm: usize = 8;

pub const Refusal = error{ Qwen4Nvfp4MmaDevice, Qwen4Nvfp4MmaImage, Qwen4Nvfp4MmaShape };

/// Whether TF_QWEN4_CUDA_NVFP4_MMA=1 asks for the path; blank and every other value refuse at load.
pub fn requested() !bool {
    return @import("sys").environment.read(bool, env_name, false);
}

/// Whether a load takes the opt-in path: NVFP4 routed experts and the switch at 1, nothing else.
pub fn selected(nvfp4: bool, switch_on: bool) bool {
    return nvfp4 and switch_on;
}

/// sm_120 and sm_121 alone: the image holds sm_120a and sm_121a SASS and nothing that runs elsewhere.
pub fn device(capability: u32) bool {
    return capability == 120 or capability == 121;
}

pub const Shape = struct { hidden: usize, intermediate: usize, experts: usize, tile: usize };

/// Bytes a layer's packed experts take: gate and up planes, the down plane, their alphas (fp32: 2 E then E).
pub const LayerBytes = struct { up: usize, up_scales: usize, down: usize, down_scales: usize, alpha: usize };

/// Admits the path for a device, its two images (this unit's and the packer's) and a shape, or names the refusal.
pub fn admit(capability: u32, image_len: usize, packer_len: usize, s: Shape) Refusal!LayerBytes {
    if (!device(capability)) return error.Qwen4Nvfp4MmaDevice;
    if (image_len == 0 or packer_len == 0) return error.Qwen4Nvfp4MmaImage;
    if (s.tile == 0 or s.tile > item_rows or s.experts == 0) return error.Qwen4Nvfp4MmaShape;
    for ([_]usize{ s.hidden, s.intermediate }) |d| {
        if (d == 0 or d % block_columns != 0 or d % step_inputs != 0 or d > std.math.maxInt(i32)) return error.Qwen4Nvfp4MmaShape;
    }
    if (s.experts > std.math.maxInt(i32)) return error.Qwen4Nvfp4MmaShape;
    return layerBytes(s) catch error.Qwen4Nvfp4MmaShape;
}

pub fn layerBytes(s: Shape) error{Overflow}!LayerBytes {
    const m = std.math.mul;
    const plane = try m(usize, try m(usize, s.experts, s.intermediate), s.hidden);
    return .{ .up = plane, .up_scales = try m(usize, plane / 16, 2), .down = plane / 2, .down_scales = plane / 16, .alpha = try m(usize, s.experts, 12) };
}

/// NVFP4 rows' bytes (codes, then an e4m3 scale a 16), as tf_ck_quant4 writes them.
pub fn rowsBytes(rows: usize, k: usize) error{Overflow}!usize {
    const codes = try std.math.mul(usize, rows, k / 2);
    return std.math.add(usize, codes, try std.math.mul(usize, rows, k / 16));
}

/// Scratch a forward takes: token rows quantized at the hidden width at 0, then pair rows at the expert width.
pub const Scratch = struct { pairs_at: usize, total: usize };

pub fn scratch(rows: usize, top: usize, s: Shape) error{Overflow}!Scratch {
    const tokens = try std.math.add(usize, try rowsBytes(rows, s.hidden), 255) & ~@as(usize, 255);
    const pairs = try rowsBytes(try std.math.mul(usize, rows, top), s.intermediate);
    return .{ .pairs_at = tokens, .total = try std.math.add(usize, tokens, pairs) };
}

/// Byte offsets of plane m, expert e's packed words and scale tiles (n outputs from k inputs a plane).
pub fn planeAt(m: usize, experts: usize, e: usize, n: usize, k: usize) [2]usize {
    const at = (m * experts + e) * n * k;
    return .{ at / 2, at / 16 };
}

/// A persistent grid: a block a (plan item, 128 columns), at most blocks_per_sm an SM.
pub fn grid(items: usize, n: usize, sms: usize) usize {
    return @max(1, @min(items * (n / block_columns), sms * blocks_per_sm));
}

/// The input scale one quantizer applies to every expert's rows: the largest of the experts' checkpoint scales.
pub fn activationScale(scales: []const f32) f32 {
    var most: f32 = 0;
    for (scales) |v| most = @max(most, v);
    return most;
}
