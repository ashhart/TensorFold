//! #11798: the INT8 prompt indexer against the scalar indexer's stated order, bit for bit, and planted faults.
const std = @import("std");
const sources = @import("kernel_sources");
const index = @import("index.zig");
const t = std.testing;

const heads = 32;
const qrow = 2048; // a query row's FP4 bytes: 32 heads x 64
const qsrow = 128; // a query row's e8m0 scales: 32 heads x 4 groups
const ik_stride = 68; // a key row: 64 FP4 bytes, then 4 e8m0 scales
pub const marker = "// DeepSeek-V4.1 Metal 4 INT8 prompt indexer";

/// Both tables as the kernels' own sources declare them: the scalar E2M1 values and the INT8 kernel's doubles.
pub const Luts = struct { f: [16]f32, q: [16]i8 };

fn lutText(src: []const u8, name: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, src, name) orelse return error.NoTable;
    const open = at + (std.mem.indexOfScalar(u8, src[at..], '{') orelse return error.NoTable);
    const close = open + (std.mem.indexOfScalar(u8, src[open..], '}') orelse return error.NoTable);
    return src[open + 1 .. close];
}

pub fn parseLuts(scalar_src: []const u8, int8_src: []const u8) !Luts {
    var l: Luts = undefined;
    var it = std.mem.tokenizeAny(u8, try lutText(scalar_src, "tf_ix_flut[16]"), ", \n");
    for (&l.f) |*v| v.* = try std.fmt.parseFloat(f32, std.mem.trimEnd(u8, it.next() orelse return error.Short, "f"));
    if (it.next() != null) return error.Long;
    it = std.mem.tokenizeAny(u8, try lutText(int8_src, "tf_ix_i8lut[16]"), ", \n");
    for (&l.q) |*v| v.* = try std.fmt.parseInt(i8, it.next() orelse return error.Short, 10);
    if (it.next() != null) return error.Long;
    // each INT8 entry is exactly twice its E2M1 value (-0.0 as 0), so an INT32 dot is 4x the exact group sum
    for (l.f, l.q) |f, q| if (@as(f32, @floatFromInt(q)) != 2.0 * f) return error.TableMismatch;
    return l;
}

pub fn luts() !Luts {
    return parseLuts(sources.dsv41.index, sources.dsv41.index_i8);
}

/// One launch's inputs in the kernels' layouts: Q, QS, W (bf16 bits), IK and an optional candidate mask.
pub const Fx = struct {
    rows: u32,
    keys: u32,
    start: u32 = 1,
    ratio: u32 = 1,
    w_stride: u32 = heads,
    w_scale: f32 = 0x1p-6,
    mask_stride: u32 = 0,
    q: []u8,
    qs: []u8,
    w: []u16,
    ik: []u8,
    cm: []u8,

    pub fn init(rows: u32, keys: u32) !Fx {
        const f: Fx = .{
            .rows = rows,
            .keys = keys,
            .q = try t.allocator.alloc(u8, rows * qrow),
            .qs = try t.allocator.alloc(u8, rows * qsrow),
            .w = try t.allocator.alloc(u16, rows * heads),
            .ik = try t.allocator.alloc(u8, keys * ik_stride),
            .cm = try t.allocator.alloc(u8, 0),
        };
        @memset(f.q, 0);
        @memset(f.qs, 127);
        @memset(f.w, 0x3F80);
        @memset(f.ik, 0);
        for (0..keys) |k| @memset(f.ik[k * ik_stride + 64 ..][0..4], 127);
        return f;
    }

    pub fn deinit(f: *Fx) void {
        for ([_][]u8{ f.q, f.qs, f.ik, f.cm }) |b| t.allocator.free(b);
        t.allocator.free(f.w);
    }

    fn qn(f: *const Fx, row: usize, h: usize, d: usize) u4 {
        return @truncate(f.q[row * qrow + h * 64 + d / 2] >> @intCast(4 * (d & 1)));
    }

    fn kn(f: *const Fx, key: usize, d: usize) u4 {
        return @truncate(f.ik[key * ik_stride + d / 2] >> @intCast(4 * (d & 1)));
    }

    fn qsb(f: *const Fx, row: usize, h: usize, g: usize) u8 {
        return f.qs[row * qsrow + h * 4 + g];
    }

    fn ksb(f: *const Fx, key: usize, g: usize) u8 {
        return f.ik[key * ik_stride + 64 + g];
    }

    fn wv(f: *const Fx, row: usize, h: usize) f32 {
        const bits: u32 = f.w[row * f.w_stride + h];
        return @as(f32, @bitCast(bits << 16)) * f.w_scale;
    }

    pub fn live(f: *const Fx, row: usize, key: usize) bool {
        if (key >= (f.start + row) / f.ratio) return false;
        return f.mask_stride == 0 or f.cm[row * f.mask_stride + key / 8] != 0;
    }
};

fn e8m0(c: u8) f32 {
    if (c == 255) return @bitCast(@as(u32, 0x7FC00000));
    if (c == 0) return @bitCast(@as(u32, 0x00400000));
    return @bitCast(@as(u32, c) << 23);
}

fn ext(qsb: u8) bool {
    return qsb < 3 or qsb > 243;
}

fn relu(x: f32) f32 {
    return if (x != x or x > 0.0) x else 0.0;
}

/// tf_ix_ext_group: each query value scaled, then multiplied and summed in dimension order.
fn extGroup(f: *const Fx, l: Luts, row: usize, key: usize, h: usize, g: usize) f32 {
    const qsg = e8m0(f.qsb(row, h, g));
    var acc: f32 = 0.0;
    for (0..32) |i| {
        const qv = l.f[f.qn(row, h, 32 * g + i)] * qsg;
        acc += qv * l.f[f.kn(key, 32 * g + i)];
    }
    return acc;
}

/// The scalar kernel's fp16 MMA over a group: four 8-wide fragments into a +0-seeded fp32 sum.
fn mmaGroup(f: *const Fx, l: Luts, row: usize, key: usize, h: usize, g: usize) f32 {
    var acc: f32 = 0.0;
    for (0..4) |kk| {
        var part: f32 = 0.0;
        for (0..8) |j| part += l.f[f.qn(row, h, 32 * g + 8 * kk + j)] * l.f[f.kn(key, 32 * g + 8 * kk + j)];
        acc += part;
    }
    return acc;
}

/// The stated order, as tf_ix_tile scores one row and key: either branch of its simdgroup-wide ext test.
pub fn contract(f: *const Fx, l: Luts, row: usize, key: usize) f32 {
    var sacc: f32 = 0.0;
    const blk = row / 8 * 8;
    for (0..heads) |h| {
        var any_ext = false;
        for (0..8) |j| for (0..4) |g| {
            any_ext = any_ext or ext(f.qsb(@min(blk + j, f.rows - 1), h, g));
        };
        var p: [4]f32 = undefined;
        var qs: [4]f32 = undefined;
        var sk: [4]f32 = undefined;
        for (0..4) |g| {
            p[g] = mmaGroup(f, l, row, key, h, g);
            qs[g] = e8m0(f.qsb(row, h, g));
            sk[g] = e8m0(f.ksb(key, g));
        }
        var prod: f32 = undefined;
        if (!any_ext) {
            prod = (((p[0] * qs[0]) * sk[0]) + ((p[1] * qs[1]) * sk[1])) + (((p[2] * qs[2]) * sk[2]) + ((p[3] * qs[3]) * sk[3]));
        } else {
            for (0..4) |g| p[g] = if (ext(f.qsb(row, h, g))) extGroup(f, l, row, key, h, g) else p[g] * qs[g];
            prod = ((p[0] * sk[0]) + (p[1] * sk[1])) + ((p[2] * sk[2]) + (p[3] * sk[3]));
        }
        sacc += relu(prod) * f.wv(row, h);
    }
    return sacc;
}

/// Planted faults in the INT8 model; `none` is the kernel as written.
pub const Fault = enum { none, fma_heads, serial_groups, scales_first, no_ext_guard, half_groups, reversed_heads, fold_11525 };

/// The INT8 kernel's arithmetic for one row and key (the launch's clamped indices), optionally with a fault.
pub fn int8(f: *const Fx, l: Luts, row: usize, key: usize, fault: Fault) f32 {
    var sacc: f32 = 0.0;
    for (0..heads) |hi| {
        const h = if (fault == .reversed_heads) heads - 1 - hi else hi;
        var p: [4]f32 = undefined;
        var ks: [4]f32 = undefined;
        var d: [4]i32 = @splat(0);
        for (0..4) |g| {
            for (0..32) |i| d[g] += @as(i32, l.q[f.qn(row, h, 32 * g + i)]) * l.q[f.kn(key, 32 * g + i)];
            const qsb = f.qsb(row, h, g);
            const qs = e8m0(qsb);
            ks[g] = e8m0(f.ksb(key, g));
            const sum = @as(f32, @floatFromInt(d[g])) * 0.25;
            p[g] = if (ext(qsb) and fault != .no_ext_guard and fault != .fold_11525)
                extGroup(f, l, row, key, h, g)
            else if (fault == .half_groups)
                @as(f32, @floatCast(@as(f16, @floatCast(sum)))) * qs
            else if (fault == .scales_first)
                @as(f32, @floatFromInt(d[g])) * ((0.25 * qs) * ks[g])
            else
                sum * qs;
            if (fault == .scales_first and !ext(qsb)) ks[g] = 1.0;
        }
        const wv = f.wv(row, h);
        if (fault == .fold_11525) { // #11525: one scale product a group, an fma chain over groups and heads
            var s: [4]f32 = undefined;
            for (0..4) |g| s[g] = (e8m0(f.qsb(row, h, g)) * 0.25) * ks[g];
            var pr = @as(f32, @floatFromInt(d[0])) * s[0];
            for (1..4) |g| pr = @mulAdd(f32, @floatFromInt(d[g]), s[g], pr);
            sacc = @mulAdd(f32, if (!(pr <= 0.0)) pr else 0.0, wv, sacc);
            continue;
        }
        const prod = if (fault == .serial_groups)
            (((p[0] * ks[0]) + (p[1] * ks[1])) + (p[2] * ks[2])) + (p[3] * ks[3])
        else
            ((p[0] * ks[0]) + (p[1] * ks[1])) + ((p[2] * ks[2]) + (p[3] * ks[3]));
        sacc = if (fault == .fma_heads) @mulAdd(f32, relu(prod), wv, sacc) else sacc + relu(prod) * wv;
    }
    return sacc;
}

/// tf_dsv41_ix_scores_i8 over index.grid's launch: tile skips, clamped loads and the live mask, into `out`.
fn int8Launch(f: *const Fx, l: Luts, fault: Fault, out: []f32) void {
    const c: index.Call = .{ .rows = f.rows, .keys = f.keys, .start = f.start, .ratio = f.ratio, .w_stride = f.w_stride, .mask_stride = f.mask_stride, .w_scale = f.w_scale };
    const at = index.grid(.int8, c, 0);
    for (0..at.groups[1]) |ty| for (0..at.groups[0]) |tx| {
        const k0 = tx * 64;
        const r0 = ty * 32;
        if (r0 >= f.rows or k0 >= f.keys) continue;
        const r_lim = @min(32, f.rows - r0);
        const k_lim = @min(64, f.keys - k0);
        var skip = k0 >= (f.start + r0 + r_lim - 1) / f.ratio;
        if (!skip and f.mask_stride != 0) {
            const b0 = k0 / 8;
            const nb = (k0 + k_lim - 1) / 8 - b0 + 1;
            var hit = false;
            for (0..r_lim) |rl| for (0..nb) |bl| {
                const vis = (f.start + r0 + rl) / f.ratio;
                hit = hit or ((b0 + bl) * 8 < vis and f.cm[(r0 + rl) * f.mask_stride + b0 + bl] != 0);
            };
            skip = !hit;
        }
        for (0..r_lim) |rl| for (0..k_lim) |kl| {
            const row = r0 + rl;
            const key = k0 + kl;
            out[row * f.keys + key] = if (skip or !f.live(row, key)) -std.math.inf(f32) else int8(f, l, row, key, fault);
        };
    };
}

/// The scalar kernel's scores: live keys in the stated order, the rest -inf.
fn contractAll(f: *const Fx, l: Luts, out: []f32) void {
    for (0..f.rows) |row| for (0..f.keys) |key| {
        out[row * f.keys + key] = if (f.live(row, key)) contract(f, l, row, key) else -std.math.inf(f32);
    };
}

/// Bits that differ from the stated order (with `fault`); any NaN meets NaN, as IEEE 754 leaves payloads open.
pub fn mismatches(f: *const Fx, l: Luts, fault: Fault) !usize {
    const n = f.rows * f.keys;
    const want = try t.allocator.alloc(f32, n);
    defer t.allocator.free(want);
    const got = try t.allocator.alloc(f32, n);
    defer t.allocator.free(got);
    @memset(got, @bitCast(@as(u32, 0x7FBADBAD))); // a sentinel no score can be: every output must be written
    contractAll(f, l, want);
    int8Launch(f, l, fault, got);
    var bad: usize = 0;
    for (want, got) |a, b| {
        const nans = std.math.isNan(a) and std.math.isNan(b);
        bad += @intFromBool(!nans and @as(u32, @bitCast(a)) != @as(u32, @bitCast(b)));
    }
    return bad;
}
