//! The Qwen27, LFM and pick suites of the Metal contract; the runner keeps them until every gate has run.
const std = @import("std");
const mtl = @import("metal");
const g = @import("contract").gates;

/// Collected kernels point into these suites, so `deinit` follows the last gate.
pub const Mixed = struct {
    cache: @import("metal_q27_qk_cache.zig").Suite,
    qk: @import("metal_q27_qk.zig").Suite,
    mixed: @import("metal_q27_mixed.zig").Suite,
    lfm3: @import("metal_lfm3_suite.zig").Suite,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel)) Mixed {
        return .{
            .cache = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .qk = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .mixed = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .lfm3 = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
        };
    }

    pub fn collect(s: *Mixed, only: ?[]const u8) !void {
        try s.cache.collect(only);
        try s.qk.collect(only);
        try s.mixed.collect(only);
        try s.lfm3.collect(only);
    }

    pub fn deinit(s: *Mixed) void {
        s.lfm3.deinit();
        s.mixed.deinit();
        s.qk.deinit();
        s.cache.deinit();
    }
};

/// Collected kernels point into these suites, so `deinit` follows the last gate.
pub const Stack = struct {
    picks: @import("metal_tree_round_picks.zig").Suite = .{},
    stack: @import("metal_q27_stack.zig").Suite = .{},
    lfm2: @import("metal_lfm2_suite.zig").Suite,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel)) Stack {
        return .{ .lfm2 = .{ .a = a, .device = device, .queue = queue, .kernels = kernels } };
    }

    pub fn collect(s: *Stack, only: ?[]const u8) !void {
        const l = &s.lfm2;
        try s.picks.collect(l.a, l.device, l.queue, only, l.kernels);
        try s.stack.collect(l.a, l.device, l.queue, only, l.kernels);
        try l.collect(only);
    }

    pub fn deinit(s: *Stack) void {
        const a = s.lfm2.a;
        s.lfm2.deinit();
        s.stack.deinit(a);
        s.picks.deinit(a);
    }
};
