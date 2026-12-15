//! The disabled selection is main's entry; enabled operator checks bound error against FP64, not byte equality.
const std = @import("std");
const t = std.testing;
const rows = @import("cpu_rows.zig");
const select = @import("cpu_projection.zig");
const avx2 = @import("cpu_rows_avx2.zig");
const g = @import("core").gguf;

const Record = struct {
    asked: bool = false,
    eligible: bool = true,
    bad: bool = false,
    reads: usize = 0,
    probes: usize = 0,
    diagnostics: usize = 0,
    fn get(p: *anyopaque) *Record {
        return @ptrCast(@alignCast(p));
    }
    fn read(p: *anyopaque) !bool {
        const r = get(p);
        r.reads += 1;
        if (r.bad) return error.InvalidEnvironment;
        return r.asked;
    }
    fn probe(p: *anyopaque) bool {
        const r = get(p);
        r.probes += 1;
        return r.eligible;
    }
    fn describe(p: *anyopaque, _: avx2.Mode) void {
        get(p).diagnostics += 1;
    }
    fn setup(r: *Record) !select.Selection {
        return select.setupWith(.{ .context = r, .read = read, .probe = probe, .describe = describe });
    }
};

test "Ling AVX2 setup: disabled sessions select the main entry with zero optional projection work" {
    var r: Record = .{};
    const selection = try r.setup();
    try t.expectEqual(avx2.Mode.off, selection.mode);
    try t.expect(selection.range == rows.projectRange and selection.project == rows.projectOn);
    const weights = [_]f32{ 1, -1, 2, 4, 1, 3 };
    const matrix: rows.Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ 2, 3, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&weights) };
    var expected: [4]f32 = undefined;
    var actual: [4]f32 = undefined;
    const x = [_]f32{ 1, 3, -2, 2, -1, 4 };
    r.bad = true;
    for ([_]usize{ 1, 2, 3, 4, 8 }) |threads| {
        try rows.projectOn(matrix, &x, &expected, 2, 3, 2, true, threads);
        try selection.project(matrix, &x, &actual, 2, 3, 2, true, threads);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected), std.mem.sliceAsBytes(&actual));
    }
    try t.expectEqual(@as(usize, 1), r.reads);
    try t.expectEqual(@as(usize, 0), r.probes);
    try t.expectEqual(@as(usize, 0), r.diagnostics);
}

test "Ling AVX2 setup: invalid reads never probe, and unsupported requests retain the portable entry" {
    var r: Record = .{ .asked = true, .bad = true };
    try t.expectError(error.InvalidEnvironment, r.setup());
    try t.expectEqual(@as(usize, 0), r.probes);
    try t.expectEqual(@as(usize, 0), r.diagnostics);
    r.bad = false;
    r.eligible = false;
    const selection = try r.setup();
    try t.expectEqual(avx2.Mode.no_avx2, selection.mode);
    try t.expect(selection.range == rows.projectRange and selection.project == rows.projectOn);
    try t.expectEqualStrings("exact portable", selection.label());
    try t.expectEqual(@as(usize, 1), r.probes);
    try t.expectEqual(@as(usize, 1), r.diagnostics);
}

fn active() !select.Selection {
    if (!avx2.hostAvx2()) return error.SkipZigTest;
    var r: Record = .{ .asked = true };
    const selection = try r.setup();
    try t.expectEqual(avx2.Mode.on, selection.mode);
    try t.expect(std.mem.indexOf(u8, selection.label(), "approximate") != null);
    return selection;
}
fn store(bytes: []u8, index: usize, value: f32, bf16: bool) void {
    if (bf16) {
        const bits: u32 = @bitCast(rows.round(value));
        std.mem.writeInt(u16, bytes[index * 2 ..][0..2], @intCast(bits >> 16), .little);
    } else std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(value), .little);
}
fn load(bytes: []const u8, index: usize, bf16: bool) f64 {
    const bits: u32 = if (bf16) @as(u32, std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little)) << 16 else std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);
    return @as(f32, @bitCast(bits));
}

fn finiteCase(selection: select.Selection, width: usize, bf16: bool, rounded: bool) !void {
    const n = 9;
    const count = 2;
    const storage = try t.allocator.alloc(u8, n * width * (if (bf16) @as(usize, 2) else 4) + 1);
    defer t.allocator.free(storage);
    const weights = storage[1..];
    for (0..n * width) |i| store(weights, i, @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) / 7, bf16);
    const input = try t.allocator.alloc(f32, count * width + 1);
    defer t.allocator.free(input);
    const x = input[1..];
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) / 9;
    var output: [count * n + 2]f32 = @splat(98765);
    const matrix: rows.Tensor = .{ .dtype = if (bf16) .bf16 else .f32, .rank = 2, .shape = .{ n, width, 1, 1, 1 }, .bytes = weights };
    const threads: []const usize = if (width == 65) &.{ 1, 2, 3, 4, 8 } else &.{1};
    var serial: [count * n]f32 = undefined;
    for (threads, 0..) |thread, j| {
        try selection.project(matrix, x, output[1..][0 .. count * n], count, width, n, rounded, thread);
        try t.expectEqual(@as(f32, 98765), output[0]);
        try t.expectEqual(@as(f32, 98765), output[count * n + 1]);
        if (j == 0) @memcpy(&serial, output[1..][0 .. count * n]) else try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&serial), std.mem.sliceAsBytes(output[1..][0 .. count * n]));
        for (0..count) |row| for (0..n) |column| {
            var want: f64 = 0;
            var magnitude: f64 = 0;
            for (0..width) |i| {
                const product = load(weights, column * width + i, bf16) * @as(f64, x[row * width + i]);
                want += product;
                magnitude += @abs(product);
            }
            const u = 0x1p-24;
            const nu = @as(f64, @floatFromInt(width + 16)) * u;
            const bound = nu / (1 - nu) * magnitude;
            const round_bound: f64 = if (rounded) (1.0 / 256.0) * (@abs(want) + bound) + 0x1p-133 else 0;
            try t.expect(@abs(@as(f64, output[1 + row * n + column]) - want) <= bound + round_bound + 0x1p-149);
        };
    }
}

test "Ling AVX2 numeric: BF16 and F32 tails, unaligned views and thread counts meet the FP64 error bound" {
    const selection = try active();
    for ([_]bool{ false, true }) |bf16| for ([_]bool{ false, true }) |rounded| {
        for (32..64) |width| try finiteCase(selection, width, bf16, rounded);
        for ([_]usize{ 1, 7, 8, 9, 31, 64, 65, 95, 96, 97, 127, 128, 129 }) |width| try finiteCase(selection, width, bf16, rounded);
    };
}

test "Ling AVX2 numeric: cancellation proves the explicit mode differs while actual file workers preserve their selected path" {
    const selection = try active();
    const n = 9;
    const width = 64;
    const weights: [n * width]f32 = @splat(1);
    var x: [width]f32 = @splat(0);
    x[0] = 1e8;
    x[8] = 1;
    x[32] = -1e8;
    const matrix: rows.Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ n, width, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&weights) };
    var portable: [n]f32 = undefined;
    var reordered: [n]f32 = undefined;
    try rows.project(matrix, &x, &portable, 1, width, n, false);
    try selection.project(matrix, &x, &reordered, 1, width, n, false, 1);
    for (portable, reordered) |a, b| {
        try t.expectEqual(@as(f32, 0), a);
        try t.expectEqual(@as(f32, 1), b);
    }
    // BF16 one weights retain the same cancellation witness and independent FP64 reference.
    var b16: [n * width * 2]u8 = undefined;
    for (0..n * width) |i| store(&b16, i, 1, true);
    const bf16: rows.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ n, width, 1, 1, 1 }, .bytes = &b16 };
    var exact: f64 = 0;
    for (x) |value| exact += value;
    try t.expectEqual(@as(f64, 1), exact);
    var bf_portable: [n]f32 = undefined;
    var bf_reordered: [n]f32 = undefined;
    try rows.project(bf16, &x, &bf_portable, 1, width, n, false);
    try selection.project(bf16, &x, &bf_reordered, 1, width, n, false, 1);
    for (bf_portable, bf_reordered) |a, b| {
        try t.expectEqual(@as(f32, 0), a);
        try t.expectEqual(exact, @as(f64, b));
    }
    const tensor: g.Tensor = .{ .name = "f32", .kind = .f32, .rank = 2, .shape = .{ width, n, 1, 1 }, .offset = 0, .len = n * width * 4, .bytes = std.mem.sliceAsBytes(&weights) };
    for ([_]bool{ false, true }) |enabled| {
        var file: @import("cpu_gguf.zig").File = .{
            .source = undefined,
            .arena = .init(t.allocator),
            .plan = &.{},
            .io = t.io,
            .projection = if (enabled) selection else .{},
        };
        defer {
            if (file.pool) |p| p.destroy();
            file.arena.deinit();
        }
        for ([_]usize{ 1, 2, 3, 4, 8 }) |threads| {
            const pool = try file.workers(threads);
            pool.min_weights = 0;
            try t.expect(pool.f32_range == file.projection.range);
            var result: [n]f32 = undefined;
            try pool.project(tensor, &x, &result, 1, false);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(if (enabled) &reordered else &portable), std.mem.sliceAsBytes(&result));
        }
    }
}

test "Ling AVX2 numeric: the workers' whole-expert dots keep the selected path's bytes at every thread count" {
    const selection = try active();
    const pool_ = @import("cpu_gguf_pool.zig");
    const hidden: usize = 128;
    const inter: usize = 64;
    var x: [hidden]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) / 11;
    const gate_w = try t.allocator.alloc(f32, inter * hidden);
    defer t.allocator.free(gate_w);
    const up_w = try t.allocator.alloc(f32, inter * hidden);
    defer t.allocator.free(up_w);
    const down_w = try t.allocator.alloc(f32, hidden * inter);
    defer t.allocator.free(down_w);
    for (gate_w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) / 7;
    for (up_w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) / 5;
    for (down_w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) / 9;
    const gate_r: rows.Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ inter, hidden, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(gate_w) };
    const up_r: rows.Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ inter, hidden, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(up_w) };
    const down_r: rows.Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ hidden, inter, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(down_w) };
    const gate_t: g.Tensor = .{ .name = "gate", .kind = .f32, .rank = 2, .shape = .{ hidden, inter, 1, 1 }, .offset = 0, .len = gate_w.len * 4, .bytes = std.mem.sliceAsBytes(gate_w) };
    const up_t: g.Tensor = .{ .name = "up", .kind = .f32, .rank = 2, .shape = .{ hidden, inter, 1, 1 }, .offset = 0, .len = up_w.len * 4, .bytes = std.mem.sliceAsBytes(up_w) };
    const down_t: g.Tensor = .{ .name = "down", .kind = .f32, .rank = 2, .shape = .{ inter, hidden, 1, 1 }, .offset = 0, .len = down_w.len * 4, .bytes = std.mem.sliceAsBytes(down_w) };
    var list = [_]pool_.Expert{.{ .gate = gate_t, .up = up_t, .down = down_t, .out = undefined }};
    const want = try t.allocator.alloc(f32, hidden);
    defer t.allocator.free(want);
    {
        var gate: [inter]f32 = undefined;
        var up: [inter]f32 = undefined;
        selection.range(gate_r, &x, &gate, 1, hidden, inter, true, 0, inter);
        selection.range(up_r, &x, &up, 1, hidden, inter, true, 0, inter);
        for (&gate, &up) |*v, *u| {
            var silu = rows.round(v.* * rows.sigmoid(v.*));
            silu = @min(silu, 0.25);
            u.* = std.math.clamp(u.*, -0.25, 0.25);
            v.* = rows.round(silu * u.*);
        }
        selection.range(down_r, &gate, want, 1, inter, hidden, true, 0, hidden);
    }
    for ([_]usize{ 1, 2, 3, 4, 8 }) |threads| {
        const pool = try pool_.Pool.create(t.allocator, t.io, threads);
        defer pool.destroy();
        pool.f32_range = selection.range;
        pool.min_weights = 0;
        var got: [hidden]f32 = undefined;
        list[0].out = got[0..].ptr;
        try pool.experts(&list, &x, hidden, inter, 0.25);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(&got));
    }
}

test "Ling AVX2 numeric: nonfinite and subnormal inputs retain their stated classes in vector blocks and tails" {
    const selection = try active();
    for ([_]bool{ false, true }) |bf16| {
        var bytes: [65 * 4 + 1]u8 = undefined;
        const weights = bytes[1..][0 .. 65 * (if (bf16) @as(usize, 2) else 4)];
        for (0..65) |i| store(weights, i, 1, bf16);
        const matrix: rows.Tensor = .{ .dtype = if (bf16) .bf16 else .f32, .rank = 2, .shape = .{ 1, 65, 1, 1, 1 }, .bytes = weights };
        for ([_]usize{ 0, 7, 8, 31, 32, 64 }) |at| for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), -0.0, @bitCast(@as(u32, 1)) }) |value| {
            var x: [65]f32 = @splat(0);
            x[at] = value;
            var y: [1]f32 = undefined;
            try selection.project(matrix, &x, &y, 1, 65, 1, false, 1);
            if (std.math.isNan(value)) try t.expect(std.math.isNan(y[0])) else try t.expectEqual(value, y[0]);
        };
        var x: [65]f32 = @splat(0);
        x[0] = std.math.inf(f32);
        x[64] = -std.math.inf(f32);
        var y: [1]f32 = undefined;
        try selection.project(matrix, &x, &y, 1, 65, 1, false, 1);
        try t.expect(std.math.isNan(y[0]));
    }
}
