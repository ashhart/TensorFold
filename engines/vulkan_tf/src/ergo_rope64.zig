//! FP64 RoPE phase and reduced-interval trig, narrowed to FP32 coefficients.
const std = @import("std");
const spv = @import("spv.zig");

pub const default_attention_scaling: f64 = 1.0;

fn Pair(comptime V: type) type {
    return struct { cos: V, sin: V };
}

fn coefficient(comptime degree: usize) f64 {
    var factorial: f64 = 1;
    for (1..degree + 1) |i| factorial *= @floatFromInt(i);
    return (if ((degree / 2) % 2 == 0) @as(f64, 1) else -1) / factorial;
}

/// The same arithmetic is evaluated on the host and emitted as explicit, uncontracted FP64 instructions.
pub fn trig(ops: anytype, angle: anytype) Pair(@TypeOf(angle)) {
    const n = ops.round(ops.mul(angle, ops.constant(2.0 / std.math.pi)));
    const high = ops.sub(angle, ops.mul(n, ops.constant(0x1.921fb54400000p0)));
    const r = ops.sub(high, ops.mul(n, ops.constant(0x1.0b4611a626331p-34)));
    const r2 = ops.mul(r, r);
    var s = ops.constant(comptime coefficient(21));
    inline for (0..10) |i| s = ops.add(ops.constant(comptime coefficient(19 - 2 * i)), ops.mul(r2, s));
    s = ops.mul(r, s);
    var c = ops.constant(comptime coefficient(22));
    inline for (0..11) |i| c = ops.add(ops.constant(comptime coefficient(20 - 2 * i)), ops.mul(r2, c));
    const minus_s = ops.sub(ops.constant(0), s);
    const minus_c = ops.sub(ops.constant(0), c);
    const q = ops.quadrant(n);
    return .{ .cos = ops.choose(q, c, minus_s, minus_c, s), .sin = ops.choose(q, s, c, minus_s, minus_c) };
}

pub fn scaledTrig(ops: anytype, angle: anytype, attention_scaling: @TypeOf(angle)) Pair(@TypeOf(angle)) {
    const cs = trig(ops, angle);
    return .{ .cos = ops.mul(cs.cos, attention_scaling), .sin = ops.mul(cs.sin, attention_scaling) };
}

pub const Host = struct {
    pub fn constant(_: Host, x: f64) f64 {
        return x;
    }
    pub fn mul(_: Host, x: f64, y: f64) f64 {
        return x * y;
    }
    pub fn add(_: Host, x: f64, y: f64) f64 {
        return x + y;
    }
    pub fn sub(_: Host, x: f64, y: f64) f64 {
        return x - y;
    }
    pub fn round(_: Host, x: f64) f64 {
        const lo = @floor(x);
        if (x - lo == 0.5) return if (@mod(lo, 2) == 0) lo else lo + 1.0;
        return @round(x);
    }
    pub fn quadrant(_: Host, n: f64) u32 {
        return @as(u32, @intFromFloat(@mod(n, 4.0))) & 3;
    }
    pub fn choose(_: Host, q: u32, a: f64, b: f64, c: f64, d: f64) f64 {
        return switch (q) {
            0 => a,
            1 => b,
            2 => c,
            else => d,
        };
    }
};

fn emit(b: *spv.Builder, list: *std.ArrayList(u32), op: u16, words: []const u32) void {
    list.append(b.a, (@as(u32, @intCast(words.len + 1)) << 16) | op) catch {
        b.oom = true;
        return;
    };
    list.appendSlice(b.a, words) catch {
        b.oom = true;
    };
}

pub fn noContraction(b: *spv.Builder, id: u32) u32 {
    emit(b, &b.annotations, spv.Op.decorate, &.{ id, 42 });
    return id;
}

pub const Shader = struct {
    b: *spv.Builder,
    ty: u32,

    pub fn init(b: *spv.Builder) Shader {
        b.addCap(10); // SPIR-V Float64
        const ty = b.allocId();
        emit(b, &b.types_globals, spv.Op.type_float, &.{ ty, 64 });
        return .{ .b = b, .ty = ty };
    }
    pub fn constant(s: Shader, x: f64) u32 {
        const bits: u64 = @bitCast(x);
        const id = s.b.allocId();
        emit(s.b, &s.b.types_globals, spv.Op.constant, &.{ s.ty, id, @truncate(bits), @truncate(bits >> 32) });
        return id;
    }
    fn separate(s: Shader, id: u32) u32 {
        return noContraction(s.b, id);
    }
    pub fn mul(s: Shader, x: u32, y: u32) u32 {
        return s.separate(s.b.fmulT(s.ty, x, y));
    }
    pub fn add(s: Shader, x: u32, y: u32) u32 {
        return s.separate(s.b.faddT(s.ty, x, y));
    }
    pub fn sub(s: Shader, x: u32, y: u32) u32 {
        return s.separate(s.b.fsubT(s.ty, x, y));
    }
    pub fn round(s: Shader, x: u32) u32 {
        return s.b.extInst(s.ty, spv.Glsl.round_even, &.{x});
    }
    pub fn quadrant(s: Shader, x: u32) u32 {
        const quarter = s.b.extInst(s.ty, spv.Glsl.floor, &.{s.mul(x, s.constant(0.25))});
        const reduced = s.sub(x, s.mul(quarter, s.constant(4.0))); // exact n mod 4, as in Host
        return s.b.and32(s.b.fToU(s.b.typeU32(), reduced), s.b.constU32(3));
    }
    pub fn choose(s: Shader, q: u32, a: u32, b: u32, c: u32, d: u32) u32 {
        const z = s.b;
        return z.select(s.ty, z.iEqual(q, z.constU32(0)), a, z.select(s.ty, z.iEqual(q, z.constU32(1)), b, z.select(s.ty, z.iEqual(q, z.constU32(2)), c, d)));
    }
};

test "ergo_rope64 Host.round uses round-to-even for negative half-integers and Host.quadrant handles negative and wide n" {
    const h = Host{};
    try std.testing.expectEqual(@as(f64, 0.0), h.round(0.5));
    try std.testing.expectEqual(@as(f64, 2.0), h.round(1.5));
    try std.testing.expectEqual(@as(f64, 2.0), h.round(2.5));
    try std.testing.expectEqual(@as(f64, 0.0), h.round(-0.5));
    try std.testing.expectEqual(@as(f64, -2.0), h.round(-1.5));
    try std.testing.expectEqual(@as(f64, -2.0), h.round(-2.5));

    try std.testing.expectEqual(@as(u32, 3), h.quadrant(-1.0));
    try std.testing.expectEqual(@as(u32, 2), h.quadrant(-2.0));
    try std.testing.expectEqual(@as(u32, 1), h.quadrant(4294967297.0));

    for ([_]f64{ -3.7, -1.6, -0.5, 0.0, 1.6, 1048575.0 }) |angle| {
        const cs = trig(h, angle);
        try std.testing.expectEqual(@as(f32, @floatCast(@cos(angle))), @as(f32, @floatCast(cs.cos)));
        try std.testing.expectEqual(@as(f32, @floatCast(@sin(angle))), @as(f32, @floatCast(cs.sin)));
    }
}

fn emittedQuadrant(n: f64) !u32 {
    var b = spv.Builder.init(std.testing.allocator, 1, 1, 1);
    defer b.deinit();
    const shader = Shader.init(&b);
    const result = shader.quadrant(shader.constant(n));
    if (b.oom) return error.OutOfMemory;
    var values: [64]f64 = @splat(0);
    if (b.next_id > values.len) return error.TestUnexpectedResult;
    var i: usize = 0;
    while (i < b.types_globals.items.len) : (i += b.types_globals.items[i] >> 16) {
        const w = b.types_globals.items[i..][0 .. b.types_globals.items[i] >> 16];
        if (w[0] & 0xffff != spv.Op.constant) continue;
        values[w[2]] = if (w.len == 5) @bitCast(@as(u64, w[3]) | @as(u64, w[4]) << 32) else @floatFromInt(w[3]);
    }
    i = 0;
    while (i < b.body.items.len) : (i += b.body.items[i] >> 16) {
        const w = b.body.items[i..][0 .. b.body.items[i] >> 16];
        const x = values[w[3]];
        values[w[2]] = switch (w[0] & 0xffff) {
            spv.Op.f_mul => x * values[w[4]],
            spv.Op.f_sub => x - values[w[4]],
            spv.Op.ext_inst => if (w[4] == spv.Glsl.floor) @floor(values[w[5]]) else return error.UnexpectedGlslOp,
            spv.Op.convert_f_to_u => if (x >= 0 and x < 0x1p32) @floor(x) else return error.UnrepresentableConversion,
            spv.Op.bitwise_and => @floatFromInt(@as(u32, @intFromFloat(x)) & @as(u32, @intFromFloat(values[w[4]]))),
            else => return error.UnexpectedQuadrantInstruction,
        };
    }
    return @intFromFloat(values[result]);
}

test "ergo_rope64 emitted Shader.quadrant agrees with Host.quadrant for negative and wide n" {
    for ([_]f64{ 0, 1, 2, 3, 4, 1048575, -1, -2, -3, -4, 4294967295.0, 4294967297.0, -4294967297.0, 0x1p52 + 3 }) |n| {
        try std.testing.expectEqual((Host{}).quadrant(n), try emittedQuadrant(n));
    }
}
