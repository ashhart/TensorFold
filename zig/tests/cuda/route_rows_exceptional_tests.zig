//! Exact original-block comparisons for exceptional standalone, EP and both fused selectors.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

const State = struct {
    gpu: check.Gpu,
    a: std.mem.Allocator,
    stream: cuda.Stream,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    fn dev(s: *State, bytes: []const u8) !u64 {
        const b = try cuda.DeviceBuffer.fromHost(s.gpu.d, bytes);
        try s.buffers.append(s.gpu.gpa, b);
        return b.ptr;
    }
    fn out(s: *State, bytes: usize) !u64 {
        const b = try cuda.DeviceBuffer.alloc(s.gpu.d, bytes);
        try s.buffers.append(s.gpu.gpa, b);
        try b.fill8(0xa5, s.stream.handle);
        return b.ptr;
    }
    fn back(s: *State, comptime T: type, ptr: u64, n: usize) ![]T {
        const data = try s.a.alloc(T, n);
        try s.stream.synchronize();
        const b: cuda.DeviceBuffer = .{ .d = s.gpu.d, .ptr = ptr, .len = n * @sizeOf(T) };
        try b.download(0, std.mem.sliceAsBytes(data));
        return data;
    }
    fn same(s: *State, what: []const u8, got: u64, want: u64, n: usize) !void {
        try check.sameBytes(what, try s.back(u8, got, n), try s.back(u8, want, n));
    }
};

/// Expert i's logit in exceptional row kind 0-6 (the contract's gate-1 rows too).
pub fn value(kind: usize, i: usize) f32 {
    const nan: f32 = @bitCast(@as(u32, 0x7fc00000));
    const inf = std.math.inf(f32);
    return switch (kind) {
        0 => if (i % 3 == 0) nan else @floatFromInt(i % 7),
        1 => if (i % 2 == 0) nan else @as(f32, @bitCast(@as(u32, 0xffc00000))),
        2 => if (i % 2 == 0) inf else -inf,
        3 => if (i == 0) 0 else -inf,
        4 => if (i % 2 == 0) @as(f32, @bitCast(@as(u32, 0x80000000))) else 0,
        5 => -inf,
        else => @floatFromInt(i % 3),
    };
}

fn epExpected(s: *State, picks: u64, rows: usize, slots: usize, k: usize, shared: bool, ne: usize) ![]i32 {
    const expected = try s.back(i32, picks, rows * slots);
    for (0..rows) |r| {
        for (0..k) |j| {
            const d = expected[r * slots + j] - 1;
            const local: i32 = @intCast(ne / 2);
            expected[r * slots + j] = if (d >= 0 and @mod(d, 2) == 0 and @divTrunc(d, 2) < local) @divTrunc(d, 2) else local;
        }
        if (shared) expected[r * slots + k] = @intCast(ne / 2);
    }
    return expected;
}

fn direct(s: *State, g: *const cuda.route_rows.RouteRows, ne: usize, k: usize, shared: bool) !void {
    const rows = 5;
    const ld = ne + 1;
    const slots = k + @intFromBool(shared) + 2;
    const data = try s.a.alloc(f32, rows * ld);
    for (0..7) |kind| {
        for (0..rows) |r| {
            for (0..ne) |i| data[r * ld + i] = value(kind, i);
            data[r * ld + ne] = 1;
        }
        const logits = try s.dev(std.mem.sliceAsBytes(data));
        const pref = try s.out(rows * slots * 4);
        const wref = try s.out(rows * slots * 4);
        try g.topkOn(.block, s.stream, logits, ld, ne, k, pref, wref, slots, rows, shared);
        const picks = try s.out(rows * slots * 4);
        const weights = try s.out(rows * slots * 4);
        try g.topkOn(.warp, s.stream, logits, ld, ne, k, picks, weights, slots, rows, shared);
        try s.same("exceptional warp/block picks and guards", picks, pref, rows * slots * 4);
        try s.same("exceptional warp/block weight bytes and guards", weights, wref, rows * slots * 4);
        const ep = try s.out(rows * slots * 4);
        try g.topkEp(s.stream, logits, ld, ne, k, picks, weights, slots, rows, shared, ep, 1, 2, ne / 2);
        try s.same("exceptional EP/block picks and guards", picks, pref, rows * slots * 4);
        try s.same("exceptional EP/block weight bytes and guards", weights, wref, rows * slots * 4);
        const expected = try epExpected(s, pref, rows, slots, k, shared, ne);
        try check.sameBytes("exceptional EP ids and guards", std.mem.sliceAsBytes(try s.back(i32, ep, rows * slots)), std.mem.sliceAsBytes(expected));
        if (kind == 1) {
            const p = try s.back(i32, pref, rows * slots);
            for (0..rows) |r| for (0..k) |j| try check.expect(p[r * slots + j] == @as(i32, @intCast(ne)), "all-NaN uses padded candidate {d}", .{ne});
        }
        if (kind == 3 and k > 1) {
            const p = try s.back(i32, pref, rows * slots);
            for (0..rows) |r| for (0..k) |j| try check.expect(p[r * slots + j] == 0, "exhausted finite picks reset to the block sentinel value", .{});
        }
    }
}

fn fused(s: *State, g: *const cuda.route_rows.RouteRows, ne: usize, rows: usize, kind: usize) !void {
    const d = 16;
    const e = ne + 1;
    const k = @min(ne, 32);
    const slots = k + 3;
    const x = try s.a.alloc(u16, rows * d);
    @memset(x, 0x3f80);
    const w = try s.a.alloc(u16, e * d);
    @memset(w, 0);
    for (0..ne) |i| w[i * d] = @truncate(@as(u32, @bitCast(value(kind, i))) >> 16);
    w[ne * d] = 0x3f80;
    const dx = try s.dev(std.mem.sliceAsBytes(x));
    const dw = try s.dev(std.mem.sliceAsBytes(w));
    const arrive = try s.dev(&@as([cuda.route_rows.arrive_bytes]u8, @splat(0)));
    var legacy = g.*;
    legacy.fused_v2_fn = g.fused_fn;
    for ([_]*const cuda.route_rows.RouteRows{ &legacy, g }) |selector| {
        for (0..3) |_| {
            const logits = try s.out(rows * e * 4);
            const picks = try s.out(rows * slots * 4);
            const weights = try s.out(rows * slots * 4);
            const ep = try s.out(rows * slots * 4);
            try selector.fusedDecode(s.stream, dx, d, dw, logits, rows, d, e, ne, k, picks, weights, slots, true, ep, 1, 2, ne / 2, arrive);
            const pref = try s.out(rows * slots * 4);
            const wref = try s.out(rows * slots * 4);
            try g.topkOn(.block, s.stream, logits, e, ne, k, pref, wref, slots, rows, true);
            try s.same("exceptional fused/block picks and guards", picks, pref, rows * slots * 4);
            try s.same("exceptional fused/block weight bytes and guards", weights, wref, rows * slots * 4);
            const expected = try epExpected(s, pref, rows, slots, k, true, ne);
            try check.sameBytes("exceptional fused EP ids and guards", std.mem.sliceAsBytes(try s.back(i32, ep, rows * slots)), std.mem.sliceAsBytes(expected));
            const counters = try s.back(u8, arrive, cuda.route_rows.arrive_bytes);
            try check.expect(std.mem.allEqual(u8, counters, 0), "exceptional fused arrivals return to zero", .{});
        }
    }
}

pub fn run(gpu: check.Gpu, g: *const cuda.route_rows.RouteRows) !void {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    var state: State = .{ .gpu = gpu, .a = arena.allocator(), .stream = try cuda.Stream.init(gpu.d, false) };
    defer {
        for (state.buffers.items) |*b| b.free();
        state.buffers.deinit(gpu.gpa);
        state.stream.deinit();
    }
    for ([_]usize{ 2, 31, 32, 33, 511, 512 }) |ne| {
        for ([_]usize{ 1, @min(ne, 8), @min(ne, 32) }) |k| {
            try direct(&state, g, ne, k, false);
            try direct(&state, g, ne, k, true);
        }
    }
    for ([_]usize{ 2, 33, 512 }) |ne| for ([_]usize{ 1, 3, 8, 16 }) |rows| for (0..7) |kind| try fused(&state, g, ne, rows, kind);
    check.pass("route rows: exceptional selectors equal original block pick/weight bytes, guards and EP; arrivals zero", .{});
}
