//! What `tensorfold serve` answers for a minicpm5_moe folder: its host admission, then that no kernels serve it yet.
const std = @import("std");
pub const config = @import("config.zig");
pub const names = @import("names.zig");
pub const checkpoint = @import("checkpoint.zig");
pub const sidecars = @import("sidecars.zig");
pub const fit = @import("fit.zig");

pub const model_type = config.model_type;
pub const recipe = "docs/recipes/minicpm5-moe.md";

/// The refusal for the folder `dir`: the first admission problem by name, or the admitted shape and its plan.
pub fn refusal(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![]const u8 {
    var why: []const u8 = "";
    const k = (try checkpoint.admit(a, io, dir, &why)) orelse
        return std.fmt.allocPrint(a, "no TensorFold release serves {s} checkpoints yet, and this one fails host admission: {s} (see {s})", .{ model_type, why, recipe });
    const p = (try fit.plan(a, k, null, 1, &why)).?;
    const c = k.config;
    const stored = switch (k.layout) {
        .tfq => "TFQ-4.50 expert sidecars",
        .bf16 => "BF16 experts",
    };
    return std.fmt.allocPrint(a, "no TensorFold release serves {s} checkpoints yet: this checkpoint passes host admission ({d} layers, {d} dense, {d} routed experts top {d} plus {d} shared, {s}; {d} weight bytes, {d} key/value bytes a token over a {d}-token window), but no Metal or CUDA kernels run it (see {s})", .{ model_type, c.layers, c.dense_layers, c.experts, c.top_k, c.shared, stored, p.weights, fit.kvPerToken(c), c.window, recipe });
}
