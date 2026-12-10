//! Shared HC-Cascade v4.0 flag checks before a backend or non-Qwen4 family opens a checkpoint.
const std = @import("std");
const Open = @import("engine_api.zig").Open;

/// True when an explicit adapter path requests loading (non-empty and not "off"/"none" after trim).
pub fn isActivePath(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return t.len > 0 and !std.ascii.eqlIgnoreCase(t, "off") and !std.ascii.eqlIgnoreCase(t, "none");
}

/// Non-null when `o` passes HC-Cascade flags to a backend or family that does not serve them.
pub fn refusal(o: Open) ?[]const u8 {
    if (isActivePath(o.hc_cascade)) return "--hc-cascade: supported for Qwen4-MoE checkpoints on Metal only; serve without it";
    if (o.hc_cascade_phase_gated != null) return "--hc-cascade-mode: supported for Qwen4-MoE checkpoints on Metal only; serve without it";
    return null;
}

test "HC-Cascade open refusal trims whitespace, skips off/none, and catches mode flags" {
    try std.testing.expect(!isActivePath(null));
    try std.testing.expect(!isActivePath("   "));
    try std.testing.expect(!isActivePath(" off "));
    try std.testing.expect(!isActivePath("\tNONE\n"));
    try std.testing.expect(isActivePath(" adapter.safetensors "));
    try std.testing.expect(refusal(.{ .dir = "d", .model_type = "qwen3_5", .hc_cascade = " off " }) == null);
    try std.testing.expectStringStartsWith(refusal(.{ .dir = "d", .model_type = "qwen3_5", .hc_cascade = " a.safetensors " }).?, "--hc-cascade:");
    try std.testing.expectStringStartsWith(refusal(.{ .dir = "d", .model_type = "qwen3_5", .hc_cascade_phase_gated = false }).?, "--hc-cascade-mode:");
}
