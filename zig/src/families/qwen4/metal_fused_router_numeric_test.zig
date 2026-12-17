//! Source-derived Metal bodies compared with the unchanged unfused projection's logits and shared gate.
const std = @import("std");
const t = std.testing;
const r = @import("metal_fused_router.zig");
const order = @import("metal_router_order.zig");
extern fn tf_fused_router_math(*const fn (f32) callconv(.c) f32) void;
extern fn tf_fused_router_unfused([*]const u16, [*]const u16, [*]u16, c_uint, c_uint, c_uint) void;
extern fn tf_fused_router_router(c_int, [*]const u16, [*]const u16, [*]const u16, [*]i32, [*]u16, [*]u16, c_uint, c_uint, c_uint, c_uint) void;
const wo = @import("core").weight_only;
extern fn tf_fused_router_head([*]const u16, [*]const u16, [*]u32, c_uint, c_uint, c_uint, c_uint) void;
extern fn tf_weight_only_argmax_metal_fused_cpu([*]const u16, [*]const u8, [*]u32, wo.Params, c_int) void;

fn exp(x: f32) callconv(.c) f32 {
    return @exp(x);
}

fn check(rows: usize, hidden: usize, experts: usize, cancellation: bool) !void {
    const x = try t.allocator.alignedAlloc(u16, .@"16", rows * hidden);
    defer t.allocator.free(x);
    const w = try t.allocator.alignedAlloc(u16, .@"16", experts * hidden);
    defer t.allocator.free(w);
    var rng = std.Random.DefaultPrng.init(117149);
    for (x) |*v| v.* = r.f32ToBf16(@as(f32, @floatFromInt(rng.random().intRangeAtMost(i16, -64, 64))) / 32);
    for (w) |*v| v.* = r.f32ToBf16(@as(f32, @floatFromInt(rng.random().intRangeAtMost(i16, -64, 64))) / 16);
    if (cancellation) {
        @memset(x, r.f32ToBf16(1));
        @memset(w, 0);
        w[0] = r.f32ToBf16(16777216);
        w[8] = r.f32ToBf16(1);
        w[1024] = r.f32ToBf16(-16777216);
        w[1032] = r.f32ToBf16(1);
        w[hidden] = r.f32ToBf16(1.5);
    }
    const logits = try t.allocator.alloc(u16, rows * experts);
    defer t.allocator.free(logits);
    const gate = try t.allocator.alloc(u16, rows);
    defer t.allocator.free(gate);
    tf_fused_router_unfused(x.ptr, w.ptr, logits.ptr, @intCast(rows), @intCast(experts), @intCast(hidden));
    tf_fused_router_unfused(x.ptr, w.ptr, gate.ptr, @intCast(rows), 1, @intCast(hidden));
    for (0..rows) |row| {
        for (0..experts) |e| {
            const reference = order.unfused(x[row * hidden ..][0..hidden], w[e * hidden ..][0..hidden]);
            try t.expectEqual(r.f32ToBf16(reference), logits[row * experts + e]);
        }
    }
    const top = @min(experts, 8);
    const picks = try t.allocator.alloc(i32, rows * top + 2);
    defer t.allocator.free(picks);
    const weights = try t.allocator.alloc(u16, rows * top + 2);
    defer t.allocator.free(weights);
    const got_gate = try t.allocator.alloc(u16, rows + 2);
    defer t.allocator.free(got_gate);
    @memset(picks, -91);
    @memset(weights, 0xaaaa);
    @memset(got_gate, 0xbbbb);
    tf_fused_router_math(&exp);
    tf_fused_router_router(0, x.ptr, w.ptr, w.ptr, picks.ptr + 1, weights.ptr + 1, got_gate.ptr + 1, @intCast(rows), @intCast(experts), @intCast(hidden), @intCast(top));
    try t.expectEqual(@as(i32, -91), picks[0]);
    try t.expectEqual(@as(i32, -91), picks[picks.len - 1]);
    try t.expectEqual(@as(u16, 0xaaaa), weights[0]);
    try t.expectEqual(@as(u16, 0xaaaa), weights[weights.len - 1]);
    try t.expectEqual(@as(u16, 0xbbbb), got_gate[0]);
    try t.expectEqual(@as(u16, 0xbbbb), got_gate[got_gate.len - 1]);
    try t.expectEqualSlices(u16, gate, got_gate[1 .. got_gate.len - 1]);
    for (0..rows) |row| {
        var used: [256]bool = @splat(false);
        var want_ids: [8]usize = undefined;
        var values: [8]f32 = undefined;
        for (0..top) |rank| {
            var best: usize = experts;
            for (0..experts) |e| {
                if (used[e]) continue;
                if (best == experts or r.bf16ToF32(logits[row * experts + e]) > r.bf16ToF32(logits[row * experts + best])) best = e;
            }
            used[best] = true;
            want_ids[rank] = best;
            values[rank] = r.bf16ToF32(logits[row * experts + best]);
        }
        const hi = values[0];
        var sum: f32 = 0;
        for (values[0..top]) |*value| {
            value.* = @exp(value.* - hi);
            sum += value.*;
        }
        for (0..top) |rank| {
            try t.expectEqual(@as(i32, @intCast(want_ids[rank])), picks[1 + row * top + rank]);
            try t.expectEqual(r.f32ToBf16(values[rank] / sum), weights[1 + row * top + rank]);
        }
    }
    if (cancellation) {
        tf_fused_router_router(1, x.ptr, w.ptr, w.ptr, picks.ptr + 1, weights.ptr + 1, got_gate.ptr + 1, @intCast(rows), @intCast(experts), @intCast(hidden), @intCast(top));
        try t.expectEqual(@as(i32, 1), picks[1]);
        try t.expectEqual(r.f32ToBf16(1), got_gate[1]);
        try t.expect(got_gate[1] != gate[0]);
    }
}

test "Qwen4 fused closure: actual shader bodies equal unfused BF16 bytes and reject the serial control" {
    for ([_]usize{ 8, 512, 1024, 2048 }) |hidden| try check(1, hidden, 3, false);
    for ([_]usize{ 1, 4, 9, 17 }) |rows| try check(rows, 2048, 3, true);
    try check(1, 2048, 256, false);
}

test "Qwen4 fused closure: head shader equals the serving adapter's existing exact-order reference" {
    var rng = std.Random.DefaultPrng.init(120099);
    for ([_]usize{ 7, 64, 256, 512, 2048 }) |hidden| {
        for ([_]usize{ 1, 3 }) |rows| {
            for ([_]bool{ false, true }) |aligned| {
                const shift: usize = if (aligned) 0 else 1;
                const storage = try t.allocator.alignedAlloc(u16, .@"16", rows * hidden + shift);
                defer t.allocator.free(storage);
                const x = storage[shift..];
                const w = try t.allocator.alignedAlloc(u16, .@"16", 3 * hidden);
                defer t.allocator.free(w);
                for (x) |*v| v.* = (rng.random().int(u16) & 0x807f) | 0x3f00;
                for (w) |*v| v.* = (rng.random().int(u16) & 0x807f) | 0x4b00;
                var want: [3]u32 = undefined;
                var got: [3]u32 = undefined;
                const p: wo.Params = .{ .rows = @intCast(rows), .n = 3, .k = @intCast(hidden), .format = .bf16, .group = 64, .scale_kind = .bf16 };
                tf_weight_only_argmax_metal_fused_cpu(x.ptr, @ptrCast(w.ptr), &want, p, 256);
                tf_fused_router_head(x.ptr, w.ptr, &got, @intCast(rows), 3, @intCast(hidden), @intFromBool(aligned and hidden % 8 == 0));
                try t.expectEqualSlices(u32, want[0..rows], got[0..rows]);
            }
        }
    }
    var x: [2048]u16 align(16) = @splat(r.f32ToBf16(1));
    var w: [2 * 2048]u16 align(16) = @splat(0);
    w[0] = r.f32ToBf16(16777216);
    w[8] = r.f32ToBf16(1);
    w[256] = r.f32ToBf16(-16777216);
    w[264] = r.f32ToBf16(1);
    w[2048] = r.f32ToBf16(1.5);
    var got: [1]u32 = undefined;
    tf_fused_router_head(&x, &w, &got, 1, 2, 2048, 1);
    try t.expectEqual(@as(u32, 1), got[0]);
    for ([_]u16{ 0x7f80, 0xff80, 0x7fc1 }) |bad| {
        w[0] = bad;
        tf_fused_router_head(&x, &w, &got, 1, 2, 2048, 1);
        try t.expectEqual(std.math.maxInt(u32), got[0]);
    }
}
