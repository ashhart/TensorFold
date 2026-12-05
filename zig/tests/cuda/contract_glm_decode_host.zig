//! Descriptor inventory and independent accumulator stress for GLM's actual CUDA contract cases, without a GPU.
const std = @import("std");
const core = @import("core");
const gather = @import("contract_glm_gather_post.zig");
const shared = @import("contract_glm_shared.zig");
const c = core.contract.spec;
const t = std.testing;

test "GLM decode contract: every gather shape, rank, stripe and planted peer control is registered" {
    try t.expectEqual(@as(usize, 16), @typeInfo(@FieldType(gather.Set, "cases")).array.len);
    var seen: [16]bool = @splat(false);
    for (gather.entries) |e| {
        const at = @as(usize, @intFromBool(e.hc)) * 8 + @as(usize, e.rank) * 4 + (e.stripes - 1) * 2 + @intFromBool(e.bad);
        try t.expect(!seen[at]);
        seen[at] = true;
    }
    for (seen) |v| try t.expect(v);
    inline for (.{ true, false }) |hc| {
        var x: gather.Case = .{ .rig = undefined, .raw = undefined, .fused = undefined, .baseline = undefined, .hc = hc, .rank = 0, .bad_peer = false, .stripes = 1, .name = "inventory" };
        const spec = x.kernel().spec;
        try t.expectEqual(@as(usize, 32), spec.served.len);
        for (spec.served, 1..) |s, i| try t.expectEqual(i, s.rows);
        try t.expect(spec.in_place);
        x.bad_peer = true;
        try t.expectEqual(core.contract.gates.Gate.shapes, x.kernel().control.?);
    }
}
test "GLM decode contract: both replacements' FP64 stress rejects BF16 and FP16 by over 100 bounds" {
    var parts: [16]f32 = undefined;
    @memset(parts[0..8], 1048576);
    @memset(parts[8..], -1047552);
    var x: [32]u16 = @splat(0);
    var post: [4]f32 = @splat(1);
    var comb: [16]f32 = @splat(0);
    var want: [32]f64 = undefined;
    var mag: [32]f64 = undefined;
    var bad: [32]f64 = undefined;
    inline for (.{ true, false }) |hc| {
        var a: gather.Case = .{ .rig = undefined, .raw = undefined, .fused = undefined, .baseline = undefined, .hc = hc, .rank = 0, .bad_peer = false, .stripes = 1, .name = "stress", .shape = .{ .rows = 1, .n = 8, .k = if (hc) 4 else 1 }, .parts = &parts, .x = &x, .post = &post, .comb = &comb };
        const n = a.count();
        try a.reference(want[0..n], mag[0..n]);
        for ([_]c.Accum{ .bf16, .f16 }) |acc| {
            try a.simulate(acc, .sequential, bad[0..n]);
            try t.expectEqual(@as(f64, 1024), want[0]);
            try t.expect(!std.math.isFinite(bad[0]) or @abs(want[0] - bad[0]) > 100 * c.bound(a.kernel().spec, a.shape, want[0], mag[0]));
        }
    }
    var y: [72]f32 = @splat(0);
    @memset(y[0..8], 1048576);
    @memset(y[8..16], -1047552);
    var tail: [8]f32 = @splat(2);
    var weights: [9]f32 = @splat(1);
    var b: shared.Case = .{ .rig = undefined, .side = undefined, .fork = undefined, .join = undefined, .raw = undefined, .fused = undefined, .put = undefined, .bad = false, .shape = .{ .rows = 1, .n = 8, .k = 9 }, .routed = &y, .shared = &tail, .weights = &weights };
    try b.reference(want[0..8], mag[0..8]);
    for ([_]c.Accum{ .bf16, .f16 }) |acc| {
        try b.simulate(acc, .sequential, bad[0..8]);
        try t.expectEqual(@as(f64, 1026), want[0]);
        try t.expect(!std.math.isFinite(bad[0]) or @abs(want[0] - bad[0]) > 100 * c.bound(b.kernel().spec, b.shape, want[0], mag[0]));
    }
    try t.expectEqual(@as(usize, 64), b.kernel().spec.served.len);
    b.bad = true;
    try t.expectEqual(core.contract.gates.Gate.shapes, b.kernel().control.?);
}

// Exported compile-only roots force analysis of device hooks even when the local runner has no embedded fatbins.
export fn e571_gather_hook_types(x: *gather.Case) void {
    _ = x.prepare(.{ .rows = 1, .n = 4096, .k = 4 }, .random, 1) catch return;
    x.run() catch return;
    _ = x.replaced() catch return;
    _ = x.check(.nonfinite) catch return;
}

export fn e571_shared_hook_types(x: *shared.Case) void {
    _ = x.prepare(.{ .rows = 1, .n = 4096, .k = 9 }, .random, 1) catch return;
    x.run() catch return;
    _ = x.replaced() catch return;
    _ = x.check(.nonfinite) catch return;
}
