//! DeepSeek-V4.1 serving's TF_DSV41_LAYERS, _CONTEXT and _OWN_PREFILL readers, re-exported by cuda_model.zig.

const std = @import("std");

/// TF_DSV41_LAYERS=<lo>-<hi>: load and run only that backbone prefix (a reference prefix's model; null: every layer)
pub fn layersEnv(gpa: std.mem.Allocator) !?[]const u32 {
    const lo, const hi = (try @import("sys").environment.range("TF_DSV41_LAYERS", @import("sys").environment.rawText("TF_DSV41_LAYERS"))) orelse return null;
    const ls = try gpa.alloc(u32, @as(usize, hi) - lo + 1);
    for (ls, 0..) |*l, i| l.* = lo + @as(u32, @intCast(i));
    return ls;
}

/// TF_DSV41_CONTEXT: the slot's positions; null: block.Options' 4,096
pub fn contextEnv() !?i64 {
    return @import("sys").environment.read(?i64, "TF_DSV41_CONTEXT", null);
}

/// TF_DSV41_OWN_PREFILL=0: prompts as 16-row decode windows (every rank must agree: the plans differ)
pub fn ownPrefillEnv() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_OWN_PREFILL", true);
}
