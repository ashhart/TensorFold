//! --drafter-bits 4: a draft's BF16 matrices rounded to NVFP4 on the device at load (glm_quant.cu), as lane weights.
const std = @import("std");
const cuda = @import("cuda");
const quant = @import("core").quant;
const bf16 = @import("bf16_weights.zig");

const group = quant.nvfp4.group;

pub const Rounder = struct {
    mod: cuda.Module,
    amax: cuda.Function,
    codes: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Rounder {
        var mod = try cuda.Module.load(d, cuda.kernels.glm_quant);
        errdefer mod.unload();
        return .{ .mod = mod, .amax = try mod.function("tf_glm_nvfp4_amax"), .codes = try mod.function("tf_glm_nvfp4_quantize") };
    }

    pub fn unload(r: *Rounder) void {
        r.mod.unload();
    }

    /// The BF16 rows [n, k] at the start of `l`'s stage as one lane weight; its codes and scales pass through the rest.
    pub fn lane(r: *const Rounder, l: bf16.Loader, n: usize, k: usize) !cuda.qmmf.Weight {
        const at = try Stage.of(n, k, l.stage.len);
        const p = l.stage.ptr;
        var a: cuda.Args = .{};
        a.add(p);
        a.add(@as(c_longlong, @intCast(n * k)));
        a.add(p + at.scale);
        try cuda.launch.launch(r.amax, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, l.s, &a);
        const groups = n * k / group;
        var b: cuda.Args = .{};
        b.add(p);
        b.add(p + at.scale);
        b.add(@as(c_longlong, @intCast(groups))); // the groups under one scale: all
        b.add(@as(c_longlong, @intCast(groups)));
        b.add(p + at.codes);
        b.add(p + at.scales);
        try cuda.launch.launch(r.codes, .{ .grid = .{ .x = @intCast((groups + 255) / 256) }, .block = .{ .x = 256 } }, l.s, &b);
        const npad = cuda.modelopt.padded(n);
        const words = try l.buffers.alloc(l.a, l.s.d, npad * k / 2);
        const tiles = try l.buffers.alloc(l.a, l.s.d, npad * k / group);
        try l.pack.fp4Lane(l.s, p + at.codes, p + at.scales, words.ptr, tiles.ptr, n, k);
        try l.s.synchronize(); // the next projection reuses the stage
        var scale: f32 = undefined;
        try l.stage.download(at.scale, std.mem.asBytes(&scale));
        return cuda.nvfp4.weight(words.ptr, tiles.ptr, scale, n, k);
    }

    /// An NVFP4 copy of the bf16 lane weight `w`: its rows come back through the host, `step` at a time.
    pub fn copy(r: *const Rounder, l: bf16.Loader, w: cuda.qmmf.Weight) !cuda.qmmf.Weight {
        if (w.mode != .bf16) return error.DraftOperatorShape;
        const step = 1024;
        const n: usize = w.n;
        const k: usize = w.k;
        const host = try l.a.alloc(u16, 2 * step * k);
        defer l.a.free(host);
        var own = l;
        own.stage = try cuda.DeviceBuffer.alloc(l.s.d, Stage.bytes(n, k));
        defer own.stage.free();
        defer own.settle();
        const from: cuda.DeviceBuffer = .{ .d = l.s.d, .ptr = w.codes, .len = @as(usize, w.npad) * k * 2, .borrowed = true };
        var at: usize = 0;
        while (at < n) : (at += step) {
            const tiles = host[0 .. @min(step, w.npad - at) * k];
            const rows = host[step * k ..][0..tiles.len];
            try from.download(at * k * 2, std.mem.sliceAsBytes(tiles));
            untile(tiles, rows, k);
            try own.stage.upload(at * k * 2, std.mem.sliceAsBytes(rows[0 .. @min(step, n - at) * k]));
        }
        return r.lane(own, n, k);
    }
};

/// A bf16 lane weight's tiles [rows / 64][k / 64][8][4][32][4] (modelopt.Packer.bf16Lane) back into rows [rows, k].
fn untile(tiles: []const u16, rows: []u16, k: usize) void {
    std.debug.assert(tiles.len == rows.len and tiles.len % (64 * k) == 0);
    for (0..tiles.len / 4) |i| {
        const lane = i % 32;
        const tile = i / 1024;
        const row = tile / (k / 64) * 64 + i / 128 % 8 * 8 + lane / 4;
        const at = row * k + tile % (k / 64) * 64 + i / 32 % 4 * 16 + lane % 4 * 2;
        rows[at..][0..2].* = tiles[4 * i ..][0..2].*;
        rows[at + 8 ..][0..2].* = tiles[4 * i + 2 ..][0..2].*;
    }
}

/// The stage that a weight of n x k and any smaller one rounds in.
pub const stageBytes = Stage.bytes;

/// Where a weight's scale, codes and group scales sit in the stage, behind its BF16 rows.
const Stage = struct {
    scale: usize,
    codes: usize,
    scales: usize,

    fn of(n: usize, k: usize, len: usize) !Stage {
        if (n == 0 or k == 0 or k % cuda.qmmf.group != 0) return error.DraftOperatorShape;
        const rows = n * k * 2;
        const codes = rows + 16; // the scale, on 16 bytes
        if (bytes(n, k) > len) return error.DraftStageTooSmall;
        return .{ .scale = rows, .codes = codes, .scales = codes + n * k / 2 };
    }

    fn bytes(n: usize, k: usize) usize {
        return n * k * 2 + 16 + n * k / 2 + n * k / group;
    }
};

/// The rounding by name, for the drafter's preparation: this file's rule, which the device check holds the kernels to.
pub fn signature() [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(@embedFile("nvfp4_draft.zig"), &out, .{});
    return out;
}

/// The kernels' rule on the host: codes [n * k / 2], low nibble first, and e4m3 scales [n * k / 16]; returns the scale.
pub fn reference(w: []const u16, codes: []u8, scales: []u8) f32 {
    std.debug.assert(w.len % group == 0 and codes.len == w.len / 2 and scales.len == w.len / group);
    var most: f32 = 0;
    for (w) |v| most = @max(most, @abs(wide(v)));
    const scale = @max(most * @as(f32, 1.0 / 2688.0), 1e-30);
    for (scales, 0..) |*s, i| {
        const x = w[i * group ..][0..group];
        var top: f32 = 0;
        for (x) |v| top = @max(top, @abs(wide(v)));
        s.* = e4m3(@min(top * @as(f32, 1.0 / 6.0) / scale, 448));
        const step = @as(f32, @floatCast(quant.fp8.e4m3(s.*))) * scale;
        for (x, 0..) |v, j| {
            const q: f32 = if (step > 0) wide(v) / @max(step, 1e-30) else 0;
            var best: u8 = 0;
            for (1..8) |c| if (away(q, @intCast(c)) < away(q, best)) {
                best = @intCast(c);
            };
            const code = best | @as(u8, if (q < 0) 8 else 0);
            const byte = &codes[(i * group + j) / 2];
            byte.* = if (j % 2 == 0) code else byte.* | code << 4;
        }
    }
    return scale;
}

fn wide(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// x in [0, 448] to the nearest e4m3, ties to the even mantissa.
fn e4m3(x: f32) u8 {
    if (x < 1.0 / 64.0) return @intFromFloat(even(x * 512)); // the subnormals, 2^-9 apart, and 2^-6 itself
    const e = std.math.frexp(x).exponent - 1;
    const m: u32 = @intFromFloat(even(std.math.ldexp(x, 3 - e))); // 8 to 16
    return @intCast(@as(u32, @intCast(e + 7)) * 8 + m - 8);
}

fn away(q: f32, code: u8) f32 {
    return @abs(@abs(q) - @as(f32, @floatCast(quant.nvfp4.e2m1(code))));
}

fn even(x: f32) f32 {
    const f = @floor(x);
    const d = x - f;
    return if (d > 0.5 or (d == 0.5 and @mod(f, 2) == 1)) f + 1 else f;
}

test "the host rule: e4m3 scales round to even, codes take the first of two equal distances and keep the sign" {
    const t = std.testing;
    for (0..0x7f) |s| try t.expectEqual(@as(u8, @intCast(s)), e4m3(@floatCast(quant.fp8.e4m3(@intCast(s)))));
    try t.expectEqual([2]u8{ 0x38, 0x3a }, .{ e4m3(1.0625), e4m3(1.1875) }); // halfway: 1 and 1.25 are the even ones
    var w: [32]u16 = @splat(0);
    // the first group's largest is the weight's: its step is 1 where the scale is 6 / 2688
    for ([_]f32{ 6, -6, 0.25, -0.75, 2.5, 5, 5.5, -0.0 }, 0..) |v, i| w[i] = @intCast(@as(u32, @bitCast(v)) >> 16);
    var codes: [16]u8 = undefined;
    var scales: [2]u8 = undefined;
    const scale = reference(&w, &codes, &scales);
    try t.expectEqual(@as(f32, 6) * @as(f32, 1.0 / 2688.0), scale);
    try t.expectEqual([2]u8{ 0x7e, 0 }, scales);
    try t.expectEqualSlices(u8, &.{ 0xf7, 0x90, 0x64, 0x07 }, codes[0..4]);
    try t.expectEqualSlices(u8, &@as([12]u8, @splat(0)), codes[4..]);
}

test "a weight's codes and scales sit behind its rows in the stage, or it is refused" {
    const t = std.testing;
    const need = 128 * 64 * 2 + group + 128 * 64 / 2 + 128 * 64 / group;
    try t.expectEqual(Stage{ .scale = 16384, .codes = 16400, .scales = 20496 }, try Stage.of(128, 64, need));
    try t.expectError(error.DraftStageTooSmall, Stage.of(128, 64, need - 1));
    try t.expectError(error.DraftOperatorShape, Stage.of(128, 80, 1 << 20));
}

test "a lane weight's rows come back out of its tiles, the padding ones zero" {
    const t = std.testing;
    const n, const k = .{ 130, 192 };
    var w: [n * k]u16 = undefined;
    for (&w, 1..) |*v, i| v.* = @truncate(i * 40503);
    const tiles = try t.allocator.alloc(u16, cuda.modelopt.padded(n) * k);
    defer t.allocator.free(tiles);
    cuda.qmmf.packBf16(tiles, &w, n, k);
    const rows = try t.allocator.alloc(u16, tiles.len);
    defer t.allocator.free(rows);
    untile(tiles, rows, k);
    try t.expectEqualSlices(u16, &w, rows[0..w.len]);
    try t.expect(std.mem.allEqual(u16, rows[w.len..], 0));
}
