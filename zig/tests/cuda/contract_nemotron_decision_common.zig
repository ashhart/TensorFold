//! Shared launches, block sums and FP8/FP4 codes for the Nemotron 3.5 Decision contract fixtures.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("core").contract.spec;
const g = @import("core").contract.gates;
pub const Rig = @import("contract_rig.zig").Rig;
pub const gm = @import("nemotron").glue_math;
pub const fam = @import("nemotron_decision");
pub const nd = fam.kernels;

/// The model's widths: hidden 4096, ffn 14336, 32 query and 8 key heads of 128.
pub const hidden = 4096;
pub const ffn = 14336;
pub const heads = 32;
pub const kv_heads = 8;
pub const head_dim = 128;
pub const eps: f32 = 1e-5;
pub const threads = 256;

/// Release both the device allocations and the host arena after each kernel's gates.
pub fn hooks(comptime T: type) g.VTable {
    const H = struct {
        fn release(ctx: *anyopaque) void {
            const self: *T = @ptrCast(@alignCast(ctx));
            self.rig.finishGates();
            _ = self.arena.reset(.free_all);
        }
    };
    var vt = g.hooks(T);
    vt.release = H.release;
    return vt;
}

pub fn launch(rig: *Rig, f: cuda.Function, gx: usize, gy: usize, smem: u32, values: anytype) !void {
    var args: cuda.Args = .{};
    inline for (values) |v| args.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(gx), .y = @intCast(gy) }, .block = .{ .x = threads }, .shared = smem }, rig.s, &args);
    try rig.s.synchronize();
}

/// Segment and tile tables from the engine's own packer: a trunkless group of reads, or a trunk and its branches.
pub fn segments(a: std.mem.Allocator, shared: bool, rows: usize, most: usize) !struct { seg: []i32, tile: []i32 } {
    var lens: std.ArrayList(usize) = .empty;
    const trunk: usize = if (shared and rows > 1) @min(rows - 1, @max(1, most - @max(1, most / 4))) else 0;
    const room = if (trunk > 0) @max(1, most -| trunk) else most;
    const cycle = [_]usize{ room, 1, room / 2 + 1, 3, room };
    var at = trunk;
    var i: usize = 0;
    while (at < rows) : (i += 1) {
        const len = @min(rows - at, @max(1, @min(room, cycle[i % cycle.len])));
        try lens.append(a, len);
        at += len;
    }
    const toks = try a.alloc(u32, rows);
    @memset(toks, 0);
    const branches = try a.alloc([]const u32, lens.items.len);
    var off = trunk;
    for (lens.items, branches) |n, *b| {
        b.* = toks[off..][0..n];
        off += n;
    }
    const counts = try a.alloc(usize, branches.len);
    @memset(counts, 1);
    const labels = try a.alloc(u32, branches.len);
    @memset(labels, 0);
    const host = try a.alloc(i32, 11 * rows + 32);
    const groups = [_]fam.model.Group{.{ .trunk = toks[0..trunk], .branches = branches }};
    const p = try fam.model.pack(&groups, counts, labels, 1, rows, host);
    const segs = branches.len + @intFromBool(trunk > 0);
    return .{ .seg = host[p.at[2]..][0 .. 4 * segs], .tile = host[p.at[3]..][0 .. 2 * p.tiles] };
}

/// Restore an in-place destination from a guarded, immutable input before each repeat.
pub fn copy(rig: *Rig, dst: u64, src: u64, bytes: usize) !void {
    const buffer: cuda.DeviceBuffer = .{ .d = rig.gpu.d, .ptr = dst, .len = bytes, .borrowed = true };
    try buffer.copyFrom(0, src, bytes, rig.s.handle);
}

pub fn val(b: u16) f32 {
    return c.fromBf16(b);
}

pub fn rbf(x: f32) f32 {
    return gm.rbf(x);
}

/// 256-thread fp32 block sum matching tf_common::block_sum_serial: butterflies, then warp 0 plus each warp.
pub fn blockSum(v: *[threads]f32) f32 {
    var o: usize = 16;
    while (o > 0) : (o >>= 1) {
        var w: usize = 0;
        while (w < threads) : (w += 32) {
            var next: [32]f32 = undefined;
            for (0..32) |l| next[l] = v[w + l] + v[w + (l ^ o)];
            @memcpy(v[w..][0..32], &next);
        }
    }
    var s: f32 = 0;
    var w: usize = 0;
    while (w < threads) : (w += 32) s += v[w];
    return s;
}

/// tf_common::rms_scale: 1 / sqrt(ss / width + eps), each step rounded.
pub fn rmsScale(ss: f32, width: usize, e: f32) f32 {
    return 1.0 / @sqrt(ss / @as(f32, @floatFromInt(width)) + e);
}

/// e4m3 with satfinite, round to nearest even (cvt.rn.satfinite.e4m3x2.f32); NaN is 0x7f.
pub fn e4m3(x: f32) u8 {
    if (std.math.isNan(x)) return 0x7f;
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const a = @abs(x);
    if (a >= 448) return sign | 0x7e;
    var best: u8 = 0;
    var dist: f64 = std.math.inf(f64);
    for (0..0x7f) |code| {
        const d = @abs(@as(f64, e4m3Value(@intCast(code))) - a);
        if (d < dist or (d == dist and code % 2 == 0)) {
            best = @intCast(code);
            dist = d;
        }
    }
    return sign | best;
}

/// An e4m3 code's value (0x7f and 0xff: NaN).
pub fn e4m3Value(code: u8) f32 {
    const e: i32 = (code >> 3) & 0xf;
    const m: f32 = @floatFromInt(code & 7);
    if (code & 0x7f == 0x7f) return std.math.nan(f32);
    const v = if (e == 0) m * 0x1p-9 else (1 + m / 8) * std.math.pow(f32, 2, @floatFromInt(e - 7));
    return if (code & 0x80 != 0) -v else v;
}

/// The kernel's e2m1: nearest of 0, .5, 1, 1.5, 2, 3, 4, 6, ties to the even code, saturating; NaN reads as 6.
pub fn e2m1(v: f32) u8 {
    const a = @abs(v);
    const code: u8 = if (a <= 0.25) 0 else if (a < 0.75) 1 else if (a <= 1.25) 2 else if (a < 1.75) 3 else if (a <= 2.5) 4 else if (a < 3.5) 5 else if (a <= 5.0) 6 else 7;
    return code | (if (v < 0 and code != 0) @as(u8, 8) else 0);
}

/// One 16-value NVFP4 block as quant16 (nvfp4q.cuh) writes it: two code words and an e4m3 scale byte.
pub fn quant16(x: *const [16]f32, gs: f32) struct { codes: [8]u8, sf: u8 } {
    var amax: f32 = 0;
    for (x) |v| amax = maxNan(amax, @abs(v));
    const inv6: f32 = 1.0 / 6.0;
    const sf = e4m3(gs * (amax * inv6));
    const sv = e4m3Value(sf);
    const os: f32 = if (sv == 0) 0 else gs / sv;
    var out: [8]u8 = @splat(0);
    for (x, 0..) |v, j| out[j / 2] |= e2m1(v * os) << @intCast(4 * (j % 2));
    return .{ .codes = out, .sf = sf };
}

/// The larger, or a NaN when either is (fmaxf drops it): a block holding a NaN gets a NaN scale.
pub fn maxNan(a: f32, b: f32) f32 {
    return if (a > b or std.math.isNan(a)) a else b;
}

/// Byte offset of NVFP4 block scale (r, c) in the 128x4-tiled layout with `cp` (a multiple of 4) columns.
pub fn sfAt(r: usize, col: usize, cp: usize) usize {
    return (r / 128 * (cp / 4) + col / 4) * 512 + (r % 32) * 16 + (r % 128) / 32 * 4 + col % 4;
}

/// Bytes of the tiled scales for `rows` rows of `cp` columns.
pub fn sfBytes(rows: usize, cp: usize) usize {
    return (rows + 127) / 128 * 128 * cp;
}

/// Compare a run's bytes with the emulation's, NaN payloads aside, and name the first difference.
pub fn same(got: []const u8, want: []const u8, elem: c.Elem, msg: []u8) !?[]const u8 {
    if (got.len != want.len) return "output size differs";
    const w = c.size(elem);
    var i: usize = 0;
    while (i < got.len) : (i += w) {
        if (std.mem.eql(u8, got[i..][0..w], want[i..][0..w])) continue;
        if (elem != .raw) {
            const x = c.read(elem, got, i / w);
            const y = c.read(elem, want, i / w);
            if (std.math.isNan(x) and std.math.isNan(y)) continue;
            return try std.fmt.bufPrint(msg, "element {d} is {e} where the kernel's steps give {e}", .{ i / w, x, y });
        }
        return try std.fmt.bufPrint(msg, "byte {d} is 0x{x:0>2} where the kernel's steps give 0x{x:0>2}", .{ i, got[i], want[i] });
    }
    return null;
}

test "e4m3 codes round to nearest even and saturate" {
    try std.testing.expectEqual(@as(u8, 0x38), e4m3(1.0));
    try std.testing.expectEqual(@as(u8, 0x7e), e4m3(1e6));
    try std.testing.expectEqual(@as(u8, 0xfe), e4m3(-std.math.inf(f32)));
    try std.testing.expectEqual(@as(u8, 0x7f), e4m3(std.math.nan(f32)));
    try std.testing.expectEqual(@as(u8, 0x38), e4m3(1.0625)); // halfway to 1.125: the even code
    for (0..0x7f) |code| try std.testing.expectEqual(@as(u8, @intCast(code)), e4m3(e4m3Value(@intCast(code))));
}

test "e2m1 is the kernel's comparator ladder" {
    try std.testing.expectEqual(@as(u8, 0), e2m1(0.25));
    try std.testing.expectEqual(@as(u8, 2), e2m1(1.25));
    try std.testing.expectEqual(@as(u8, 0xf), e2m1(-100));
    try std.testing.expectEqual(@as(u8, 7), e2m1(std.math.nan(f32)));
}

test "quant16 propagates NaN into the scale and matches nvfp4q::block_scale at e4m3 ties" {
    var nan_blk: [16]f32 = @splat(1.0);
    nan_blk[3] = std.math.nan(f32);
    try std.testing.expectEqual(@as(u8, 0x7f), quant16(&nan_blk, 1.0).sf);
    var tie_blk: [16]f32 = @splat(0.0);
    tie_blk[0] = 0.048828125;
    try std.testing.expectEqual(e4m3(0.025390625), quant16(&tie_blk, 3.0).sf);
}
