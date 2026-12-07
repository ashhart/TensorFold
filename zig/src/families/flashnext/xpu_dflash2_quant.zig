//! ! Host quantization, Xe2 DPAS tile views, RoPE frequencies, TP gather math and weight loading for Flash Next
const std = @import("std");
const core = @import("core");
const ld = @import("xpu_load.zig");
const weights = @import("xpu_weights.zig");
const host_pool = @import("host_pool.zig");

const Dev = ld.Dev;
pub const Projection = ld.Projection;
const off = ld.off;

pub const max_block: usize = 16;

pub fn bfVal(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// f32 to BF16 bits, rounding to nearest even (a NaN stays a quiet NaN).
pub fn toBf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (std.math.isNan(f)) return @intCast((u >> 16) | 0x40);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

pub fn rbf(f: f32) f32 {
    return bfVal(toBf(f));
}

/// Clipping factors the quantizer tries on a group's [min, max] range; the least squared error wins.
const shrink = [_]f32{ 1.0, 0.96, 0.92, 0.88, 0.84, 0.80 };

/// One group of 32 to MLX affine 4-bit: element i is nibble i % 8 of word i / 8, value q * scale + bias.
pub fn quantGroup(x: *const [32]f32, words: *[4]u32) struct { s: u16, b: u16 } {
    var lo = x[0];
    var hi = x[0];
    for (x[1..]) |v| {
        lo = @min(lo, v);
        hi = @max(hi, v);
    }
    var best_err = std.math.inf(f32);
    var best_s: u16 = 0;
    var best_b: u16 = toBf(lo);
    for (shrink) |f| {
        const mid = 0.5 * (lo + hi);
        const half = 0.5 * (hi - lo) * f;
        const s_bits = toBf(2.0 * half / 15.0);
        const b_bits = toBf(mid - half);
        const s = bfVal(s_bits);
        const b = bfVal(b_bits);
        var err: f32 = 0;
        for (x) |v| {
            const d = @as(f32, @floatFromInt(level(v, s, b))) * s + b - v;
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_s = s_bits;
            best_b = b_bits;
        }
        if (hi == lo) break;
    }
    const s = bfVal(best_s);
    const b = bfVal(best_b);
    words.* = @splat(0);
    for (x, 0..) |v, i| words[i / 8] |= @as(u32, level(v, s, b)) << @intCast(4 * (i % 8));
    return .{ .s = best_s, .b = best_b };
}

fn level(v: f32, s: f32, b: f32) u4 {
    if (!(s > 0)) return 0;
    return @intFromFloat(std.math.clamp(@round((v - b) / s), 0, 15));
}

/// Element `i` of MLX Q4 row `row` (`k` columns): q * scale + bias as the kernels compute it.
pub fn dequant(w: []const u32, s: []const u16, b: []const u16, k: usize, row: usize, i: usize) f32 {
    const q: f32 = @floatFromInt((w[(row * k + i) / 8] >> @intCast(4 * (i % 8))) & 15);
    const g = (row * k + i) / 32;
    return q * bfVal(s[g]) + bfVal(b[g]);
}

/// BF16 rows [n, k] (little-endian bytes) to MLX Q4-G32: w [n, k / 8] u32, scales and biases [n, k / 32] bf16.
pub const QuantJob = struct {
    src: []const u8,
    k: usize,
    w: []u32,
    s: []u16,
    b: []u16,
    n: usize,
    per: usize,

    pub fn rows(j: *const QuantJob, lo: usize, hi: usize) void {
        const groups = j.k / 32;
        var x: [32]f32 = undefined;
        for (lo..hi) |row| for (0..groups) |g| {
            const at = (row * j.k + g * 32) * 2;
            for (&x, 0..) |*v, i| v.* = bfVal(std.mem.readInt(u16, j.src[at + 2 * i ..][0..2], .little));
            const gi = row * groups + g;
            const r = quantGroup(&x, j.w[gi * 4 ..][0..4]);
            j.s[gi] = r.s;
            j.b[gi] = r.b;
        };
    }

    fn part(ctx: *const anyopaque, idx: usize) anyerror!void {
        const j: *const QuantJob = @ptrCast(@alignCast(ctx));
        const lo = @min(j.n, idx * j.per);
        j.rows(lo, @min(j.n, lo + j.per));
    }
};

pub fn quantize(pool: ?*host_pool.Pool, src: []const u8, n: usize, k: usize, w: []u32, s: []u16, b: []u16) !void {
    if (k == 0 or k % 32 != 0 or src.len != n * k * 2) return error.UnexpectedTensor;
    const parts = if (pool != null and n >= 128) @min(@as(usize, 32), n / 32) else 1;
    const job: QuantJob = .{ .src = src, .k = k, .w = w, .s = s, .b = b, .n = n, .per = (n + parts - 1) / parts };
    if (parts > 1) try pool.?.run(parts, .{ .ctx = &job, .run = QuantJob.part }) else job.rows(0, n);
}

/// Output rows [lo, lo + len) of a tile-packed Q4 or dense BF16 matrix (`lo` a multiple of 16): a view at byte
pub fn rowView(q: Projection, lo: usize, len: usize) Projection {
    std.debug.assert(lo % 16 == 0 and lo + len <= q.n);
    if (q.s == null) return .{ .w = off(q.w.?, lo * q.k * 2), .n = len, .k = q.k };
    const at = viewOffsets(q.k, lo);
    return .{ .w = off(q.w.?, at.w), .s = off(q.s.?, at.sb), .b = off(q.b.?, at.sb), .n = len, .k = q.k };
}

/// Byte offsets of output row `lo` (a multiple of 16) in the [ceil(n / 16), k / 32, 4, 16] tile layout.
pub fn viewOffsets(k: usize, lo: usize) struct { w: usize, sb: usize } {
    const groups = k / 32;
    return .{ .w = (lo / 16) * groups * 64 * 4, .sb = (lo / 16) * groups * 16 * 2 };
}

/// TP > 1 drafting: the drafter runs on rank 0, every rank projects the draft rows on its contiguous LM-head slice
pub fn tpCheck(vocab: usize, tp: usize, block: usize) !void {
    if (tp == 0 or vocab % tp != 0) return error.DrafterVocabSplit;
    if (block < 2 or block - 1 > ld.max_verify_rows or block > max_block) return error.DrafterBlockTooWide;
}

/// Byte offsets of one gather copy: row `row` of rank `src_rk`'s [rows, vp] bf16 shard into the [rows, vocab] logits.
pub const ShardCopy = struct { dst: usize, src: usize, len: usize };

pub fn shardCopy(row: usize, src_rk: usize, vocab: usize, vp: usize) ShardCopy {
    return .{ .dst = (row * vocab + src_rk * vp) * 2, .src = row * vp * 2, .len = vp * 2 };
}

/// RoPE inverse frequencies of a 128-wide head (HF default rope): 1 / theta^(2i / 128), i < 64.
pub fn invFreq(theta: f64) [64]f32 {
    var inv: [64]f32 = undefined;
    for (&inv, 0..) |*v, i| v.* = @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / 128.0));
    return inv;
}

pub const Loader = struct {
    gpa: std.mem.Allocator,
    pool: ?*host_pool.Pool,
    d: *Dev,
    file: *const core.safetensors.File,

    pub fn bf16(l: *Loader, name: []const u8, shape: []const usize) ![]const u8 {
        const t = l.file.get(name) orelse {
            std.log.err("dflash2 drafter: {s} is missing", .{name});
            return error.MissingTensor;
        };
        if (!t.is(.bf16, shape)) {
            std.log.err("dflash2 drafter: {s} is not BF16 {any}", .{ name, shape });
            return error.UnexpectedTensor;
        }
        return t.bytes;
    }

    pub fn raw(l: *Loader, name: []const u8, shape: []const usize) !*anyopaque {
        return l.d.upload(try l.bf16(name, shape));
    }

    /// The named [rows[i], k] BF16 matrices stacked by rows, packed into the target image's DPAS tile layout
    pub fn proj(l: *Loader, names: []const []const u8, rows: []const usize, k: usize) !Projection {
        var n: usize = 0;
        for (rows) |r| n += r;
        if (l.d.model.fp8) {
            const raw_all = try l.gpa.alloc(u8, n * k * 2);
            defer l.gpa.free(raw_all);
            var at: usize = 0;
            for (names, rows) |name, r| {
                const src = try l.bf16(name, &.{ r, k });
                @memcpy(raw_all[at * k * 2 ..][0 .. r * k * 2], src);
                at += r;
            }
            return weights.dense(l.gpa, l.d, raw_all, n, k);
        }
        const w = try l.gpa.alloc(u32, n * k / 8);
        defer l.gpa.free(w);
        const s = try l.gpa.alloc(u16, n * k / 32);
        defer l.gpa.free(s);
        const b = try l.gpa.alloc(u16, n * k / 32);
        defer l.gpa.free(b);
        var at: usize = 0;
        for (names, rows) |name, r| {
            const src = try l.bf16(name, &.{ r, k });
            try quantize(l.pool, src, r, k, w[at * k / 8 ..][0 .. r * k / 8], s[at * k / 32 ..][0 .. r * k / 32], b[at * k / 32 ..][0 .. r * k / 32]);
            at += r;
        }
        return weights.packAndUploadQ4(l.gpa, l.pool, l.d, std.mem.sliceAsBytes(w), std.mem.sliceAsBytes(s), std.mem.sliceAsBytes(b), n, k);
    }
};
