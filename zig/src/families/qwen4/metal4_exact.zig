//! TF_METAL4 picks only Qwen4's command queue; kernels that sum in another order also need TF_QWEN4_METAL4_INEXACT=1.
const std = @import("std");

pub const env_name = "TF_QWEN4_METAL4_INEXACT";

/// Attention pipelines loaded only for a Metal 4 queue on a GPU with tensor units (metal_attention.zig).
pub const attention_fields = [_][]const u8{ "flash_nax", "sparse_nax", "idx_scores_nax" };
/// DeltaNet pipelines loaded only for a Metal 4 queue on a GPU with tensor units (metal_gdn.zig).
pub const gdn_fields = [_][]const u8{ "chunk_nax", "fast_r1", "fast_step", "fast_norm", "fast_norm_b4", "fast_batch_r1", "fast_batch_step" };
/// The two-pass greedy argmax slots metal_draw.zig fills only for a Metal 4 queue on a GPU with tensor units.
pub const draw_slots = [_]usize{ 3, 4 };

/// True only under TF_QWEN4_METAL4_INEXACT=1 (exactly 0 or 1; unset is 0); startup refuses other text by name.
pub fn inexact() !bool {
    return @import("sys").environment.read(bool, env_name, false);
}

/// Whether a queue may take Metal-4-only kernels or wide EXL3 prompt windows: Metal 4 and the explicit opt-in.
pub fn allowed(metal4: bool, opted: bool) bool {
    return metal4 and opted;
}

/// Releases a loaded GPU's Metal-4-only kernels so it computes as on Metal 3; a Metal 3 GPU has none to release.
pub fn exact(gpu: anytype) void {
    const Bf16 = @typeInfo(@TypeOf(gpu.bf16)).optional.child;
    if (comptime Bf16 != void) if (gpu.bf16) |*k| k.deinit();
    gpu.bf16 = null;
    if (gpu.pre_normed) |b| gpu.backend.release(b);
    gpu.pre_normed = null;
    gpu.pre_normed_rows = 0;
    if (gpu.attention) |*k| inline for (attention_fields) |f| release(k, f);
    if (gpu.gdn) |*k| inline for (gdn_fields) |f| release(k, f);
}

/// Releases the drawer's two-pass argmax so greedy draws take the single-pass argmax that Metal 3 runs.
pub fn exactDraw(d: anytype) void {
    inline for (draw_slots) |i| {
        if (d.pipes[i]) |p| p.deinit();
        d.pipes[i] = null;
    }
}

/// Releases the DFlash2 drafter's Metal 4 quantized heads so draft proposals match a Metal 3 queue's.
pub fn exactDraft(k: anytype) void {
    if (comptime @TypeOf(k.quant) == void) return;
    if (k.quant) |*q| q.deinit();
    k.quant = null;
}

fn release(k: anytype, comptime field: []const u8) void {
    if (@field(k, field)) |*p| p.deinit();
    @field(k, field) = null;
}
