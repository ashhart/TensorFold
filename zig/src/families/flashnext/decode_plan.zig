//! Decode depth planning for Flash Next replies.
const std = @import("std");
const platform = @import("sys");
const Engine = @import("engine.zig").Engine;

pub const Handoff = struct { yielded: bool = false, cache: usize = 0 };

pub const DecodePlan = struct {
    adaptive: bool,
    arm: usize,
    depth: ?usize,
    started: u64 = 0,

    pub fn adapts(requested: ?usize, handoff: bool, pooled: bool, tree: bool, gate: bool, max_tokens: usize) bool {
        return requested == null and !handoff and pooled and !tree and !gate and max_tokens >= 32;
    }

    pub fn select(e: *Engine, requested: ?usize, max_tokens: usize, handoff: ?*Handoff) DecodePlan {
        const pooled = e.r.fsr != null and e.r.fsr.?.pool != null;
        const adaptive = adapts(requested, handoff != null, pooled, e.tree != null, e.gate != null, max_tokens);
        const arm = if (adaptive) e.ssd_depth.pick() else 0;
        return .{
            .adaptive = adaptive,
            .arm = arm,
            .depth = if (adaptive) @import("drafts_cost.zig").SsdDepth.depth(arm) else requested,
            .started = if (adaptive) platform.machAbsoluteTime() else 0,
        };
    }

    pub fn promptKeys(p: DecodePlan, retain: bool, from: usize, marks: usize, paired: bool) bool {
        return p.depth != 0 or retain or from != 0 or marks != 0 or paired;
    }

    pub fn observe(p: DecodePlan, e: *Engine, emitted: usize) void {
        if (p.adaptive) e.ssd_depth.observe(p.arm, platform.machAbsoluteTime() - p.started, emitted);
    }
};

test "FSR native prompt MTP keys are retained for reusable and drafted requests" {
    const plain: DecodePlan = .{ .adaptive = true, .arm = 0, .depth = 0 };
    try std.testing.expect(!plain.promptKeys(false, 0, 0, false));
    try std.testing.expect(plain.promptKeys(true, 0, 0, false));
    try std.testing.expect(plain.promptKeys(false, 128, 0, false));
    try std.testing.expect(plain.promptKeys(false, 0, 1, false));
    try std.testing.expect(plain.promptKeys(false, 0, 0, true));
    const head: DecodePlan = .{ .adaptive = true, .arm = 1, .depth = 1 };
    const automatic: DecodePlan = .{ .adaptive = true, .arm = 2, .depth = null };
    try std.testing.expect(head.promptKeys(false, 0, 0, false));
    try std.testing.expect(automatic.promptKeys(false, 0, 0, false));
}

test "FSR native SSD depth adapts only for unconstrained pooled replies of 32 tokens or more" {
    const adapts = DecodePlan.adapts;
    try std.testing.expect(adapts(null, false, true, false, false, 32));
    try std.testing.expect(!adapts(null, false, true, false, false, 31));
    try std.testing.expect(!adapts(0, false, true, false, false, 32));
    try std.testing.expect(!adapts(2, false, true, false, false, 4096));
    try std.testing.expect(!adapts(null, true, true, false, false, 32));
    try std.testing.expect(!adapts(null, false, false, false, false, 32));
    try std.testing.expect(!adapts(null, false, true, true, false, 32));
    try std.testing.expect(!adapts(null, false, true, false, true, 32));
}
