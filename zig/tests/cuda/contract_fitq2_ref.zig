//! FITQ 2.0 matrices for the contract: random stored tiles, decoded by core's own reader, as the kernels read them.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

const codes = core.fitq.v2.codes;
const exl3 = cuda.exl3;
pub const fitq = exl3.fitq;
const Record = std.meta.Elem(@FieldType(core.fitq.v2.Head, "records"));
pub const rotate = core.exl3_format.rotate;
pub const root = @sqrt(128.0);

/// The experts' fixtures: a layer of four, two picked a row.
pub const experts = 4;
pub const slots = 2;
pub const Side = enum { gate_up, down };

pub fn sh(rows: usize, n: usize, k: usize) core.contract.spec.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

/// Blocks of the split axis expert `e` holds of `all`: every other expert one fewer, as an uneven rank's.
pub fn held(all: usize, e: usize) usize {
    return if (all > 1 and e % 2 == 1) all - 1 else all;
}

/// The same for an expert's up matrix: other experts fall short, so gate and up hold unequal shares in two of four.
pub fn heldUp(all: usize, e: usize) usize {
    return if (all > 1 and e % 4 >= 2) all - 1 else all;
}

/// The blocks both of an expert's gate and up hold.
pub fn heldBoth(all: usize, e: usize) usize {
    return @min(held(all, e), heldUp(all, e));
}

pub fn picks(rng: std.Random, out: []i32) void {
    for (0..out.len / slots) |r| {
        const first = rng.uintLessThan(usize, experts);
        for (0..slots) |i| out[r * slots + i] = @intCast((first + i) % experts);
    }
}

fn codeOf(halves: u32) codes.Code {
    return switch (halves - fitq) {
        4 => .fq2,
        5 => .fq2p5,
        8 => .fq4,
        12 => .fq6,
        else => unreachable,
    };
}

/// The reader's record of a K x N matrix at `halves`, as a pack the kernels take gives it.
pub fn record(halves: u32, k: usize, n: usize) Record {
    const plain = halves == fitq + 16;
    var r: Record = .{ .name = "w", .kind = if (plain) .plain8 else .@"packed", .layer = 0, .role = "core", .rank = 2, .shape = @splat(1), .rot_in = 128, .rot_out = if (plain) 1 else 128 };
    r.shape[0], r.shape[1] = .{ n, k };
    if (!plain) {
        r.code2 = codeOf(halves);
        r.unit = codeOf(halves).spec().unit32();
    }
    return r;
}

/// A K x N matrix: its words as the kernels read them (`paired`: false plants the stored order), and its values.
pub const Matrix = struct {
    words: []u32 = &.{},
    w: []f64 = &.{}, // [k][n], less the code's centre and before any scale
    q: []u8 = &.{}, // [k][n], as stored

    pub fn random(a: std.mem.Allocator, rng: std.Random, halves: u32, k: usize, n: usize, paired: bool) !Matrix {
        const per = exl3.tileWords(halves);
        const words = try a.alloc(u32, k / 16 * (n / 16) * per);
        errdefer a.free(words);
        const w = try a.alloc(f64, k * n);
        errdefer a.free(w);
        const all = try a.alloc(u8, k * n);
        errdefer a.free(all);
        rng.bytes(std.mem.sliceAsBytes(words));
        if (halves == fitq + 16) { // plain8: output by output, its 16 inputs in order
            const b = std.mem.sliceAsBytes(words);
            for (0..k / 16) |kt| for (0..n) |j| for (0..16) |i| {
                all[(16 * kt + i) * n + j] = b[(kt * n + j) * 16 + i];
                w[(16 * kt + i) * n + j] = @as(f64, @floatFromInt(b[(kt * n + j) * 16 + i])) - 128;
            };
            return .{ .words = words, .w = w, .q = all };
        }
        const code = codeOf(halves);
        var q: [256]u8 = undefined;
        var stored: [64]u32 = undefined;
        for (0..k / 16) |kt| for (0..n / 16) |nt| {
            const tile = words[(kt * (n / 16) + nt) * per ..][0..per];
            codes.decodeTile(code, std.mem.sliceAsBytes(tile), &q);
            for (0..16) |j| for (0..16) |i| {
                all[(16 * kt + i) * n + 16 * nt + j] = q[16 * j + i];
                w[(16 * kt + i) * n + 16 * nt + j] = @as(f64, @floatFromInt(q[16 * j + i])) - code.spec().centre32();
            };
            if (!paired) continue;
            @memcpy(stored[0..per], tile);
            exl3.fitq2_tiles.pairWords(halves, tile, stored[0..per]);
        };
        return .{ .words = words, .w = w, .q = all };
    }

    pub fn deinit(m: *Matrix, a: std.mem.Allocator) void {
        a.free(m.words);
        a.free(m.w);
        a.free(m.q);
        m.* = .{};
    }
};

/// The reader's own weight of stored value `q` under its row's scale, FP32 as it rounds it (before signs and rotation).
pub fn weight(halves: u32, q: u8, s_row: f32) f32 {
    if (halves == fitq + 16) return codes.plain8Weight(q, s_row);
    const s = codeOf(halves).spec();
    return codes.weight(s, q, s.unit32(), s_row);
}

/// The unit a kernel applies: the width's, which must be the reader's.
pub fn unit(halves: u32) f32 {
    const u = exl3.fitq2_tiles.unit(halves).?;
    std.debug.assert(halves == fitq + 16 or u == codeOf(halves).spec().unit32());
    return u;
}

/// The kernels' FP32 rotation of 128 values: radix-2 stages from the lowest index bit up, each sum rounded.
pub fn walsh(v: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h *= 2) for (0..128) |i| if (i & h == 0) {
        const a, const b = .{ v[i], v[i + h] };
        v[i] = a + b;
        v[i + h] = a - b;
    };
}

pub const had: f32 = 0.08838834764831845; // HAD_SCALE, 1 / sqrt(128)

/// A row of bf16 inputs as tf_exl3_rot_in leaves it, bit for bit: signs, rotation, 1 / sqrt(128), one fp16 rounding.
pub fn rotated(x: []const u16, sign: []const u16, out: []f64) void {
    var at: usize = 0;
    while (at < x.len) : (at += 128) {
        var v: [128]f32 = undefined;
        for (&v, x[at..][0..128], sign[at..][0..128]) |*o, b, s| o.* = @as(f32, @bitCast(@as(u32, b) << 16)) * @as(f32, @floatCast(f16Of(s)));
        walsh(&v);
        for (out[at..][0..128], v) |*o, w| o.* = @as(f16, @floatCast(w * had));
    }
}

pub fn f16Of(bits: u16) f64 {
    return @as(f16, @bitCast(bits));
}

pub fn bitsOf(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// Output scales [n]: 0.5 to 1 in size, each with its output's sign.
pub fn scales(rng: std.Random, out: []f32) void {
    for (out) |*v| v.* = (0.5 + rng.float(f32) / 2) * @as(f32, if (rng.boolean()) -1 else 1);
}

/// Input signs as the fp16 factors a rotation takes.
pub fn signs(rng: std.Random, out: []u16) void {
    for (out) |*v| v.* = if (rng.boolean()) 0xbc00 else 0x3c00;
}

/// FITQ's output step in float64 on scaled sums: the rotation, then the outputs' signs; `mag` follows the terms.
pub fn finish(row: []f64, mag: ?[]f64, s: []const f32) void {
    rotate(row, 1, row.len, 1);
    if (mag) |m| spread(m);
    for (row, s) |*o, v| o.* = if (v < 0) -o.* else o.*;
}

/// Each output of `mag` as the size of the terms its rotation sums: its block's, over sqrt(128).
pub fn spread(mag: []f64) void {
    var at: usize = 0;
    while (at < mag.len) : (at += 128) {
        var sum: f64 = 0;
        for (mag[at..][0..128]) |v| sum += v;
        @memset(mag[at..][0..128], sum / root);
    }
}
