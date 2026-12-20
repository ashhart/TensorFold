//! Host execution of the biased projection path, including a case that detects premature BF16 rounding.
const std = @import("std");
const core = @import("core");
const bias = @import("bias.zig");
const t = std.testing;
const bits = core.quant.convert.bf16;
const Kind = enum {
    bf16,
    f32,
    pub fn size(k: @This()) usize {
        return if (k == .f32) 4 else 2;
    }
};
const Tensor = struct { ptr: u64, kind: Kind };
const Arena = struct {
    out: [4]u16 = undefined,
    takes: usize = 0,
    pub fn take(a: *@This(), n: usize) !u64 {
        try t.expect(n <= @sizeOf(@TypeOf(a.out)));
        a.takes += 1;
        return @intFromPtr(&a.out);
    }
};
const Ops = struct {
    arena: *Arena,
    acc: [4]f32 = .{ 1.00390625, -1.00390625, 2, -2 },
    plain: [4]u16 = undefined,
    wide: bool = false,
    adds: usize = 0,
    casts: usize = 0,

    pub fn project(o: *@This(), _: Tensor, _: void, rows: usize, f32_out: bool) !Tensor {
        o.wide = f32_out;
        if (f32_out) return .{ .ptr = @intFromPtr(&o.acc), .kind = .f32 };
        for (o.acc[0 .. rows * 2], o.plain[0 .. rows * 2]) |v, *out| out.* = bits(v);
        return .{ .ptr = @intFromPtr(&o.plain), .kind = .bf16 };
    }
    pub fn add(o: *@This(), x: Tensor, y: Tensor, out: Tensor, n: usize) !void {
        try t.expect(x.kind == .f32 and y.kind == .f32 and out.kind == .f32);
        try t.expectEqual(x.ptr, out.ptr);
        const a: [*]f32 = @ptrFromInt(x.ptr);
        const b: [*]const f32 = @ptrFromInt(y.ptr);
        for (a[0..n], b[0..n]) |*v, w| v.* += w;
        o.adds += 1;
    }
    pub fn cast(o: *@This(), src: Tensor, out: Tensor, n: usize) !void {
        try t.expect(src.kind == .f32 and out.kind == .bf16);
        const a: [*]const f32 = @ptrFromInt(src.ptr);
        const b: [*]u16 = @ptrFromInt(out.ptr);
        for (a[0..n], b[0..n]) |v, *w| w.* = bits(v);
        o.casts += 1;
    }
};

test "Qwen3 attention bias: output bias precedes BF16 rounding for every prompt row" {
    const values = [_]f32{ 0.00390625, -0.00390625 };
    for ([_]usize{ 1, 2 }) |rows| {
        var arena: Arena = .{};
        var ops: Ops = .{ .arena = &arena };
        const out = try bias.project(&ops, Tensor{ .ptr = 0, .kind = .bf16 }, {}, @as(?u64, @intFromPtr(&values)), rows, 2);
        const want = [_]u16{ 0x3f81, 0xbf81, 0x4000, 0xc000 };
        const got: [*]const u16 = @ptrFromInt(out.ptr);
        try t.expectEqualSlices(u16, want[0 .. rows * 2], got[0 .. rows * 2]);
        try t.expect(ops.wide);
        try t.expectEqual(rows, ops.adds);
        try t.expectEqual(@as(usize, 1), ops.casts);
        try t.expect(bits(@as(f32, @bitCast(@as(u32, bits(@as(f32, 1.00390625))) << 16)) + values[0]) != want[0]);
    }
}

test "Qwen3 attention bias: absent bias leaves the original projection and all its bits untouched" {
    var arena: Arena = .{};
    var ops: Ops = .{ .arena = &arena };
    const out = try bias.project(&ops, Tensor{ .ptr = 0, .kind = .bf16 }, {}, null, 2, 2);
    try t.expectEqual(@intFromPtr(&ops.plain), out.ptr);
    try t.expectEqualSlices(u16, &.{ 0x3f80, 0xbf80, 0x4000, 0xc000 }, &ops.plain);
    try t.expect(!ops.wide);
    try t.expectEqual(@as(usize, 0), arena.takes + ops.adds + ops.casts);
}

test "Qwen3 attention bias: malformed bias dtype, rank, width or payload refuses" {
    var tensor: core.safetensors.Tensor = .{ .dtype = .bf16, .rank = 1, .shape = .{ 2, 1, 1, 1, 1 }, .bytes = &.{ 0, 0, 0, 0 } };
    try bias.check(tensor, 2);
    try t.expectError(error.UnexpectedTensor, bias.check(tensor, 3));
    tensor.rank = 2;
    try t.expectError(error.UnexpectedTensor, bias.check(tensor, 2));
    tensor.rank = 1;
    tensor.dtype = .f16;
    try t.expectError(error.UnexpectedTensor, bias.check(tensor, 2));
    tensor.dtype = .bf16;
    tensor.bytes = &.{ 0, 0 };
    try t.expectError(error.UnexpectedTensor, bias.check(tensor, 2));
}
