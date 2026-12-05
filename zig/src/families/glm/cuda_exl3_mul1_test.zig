//! GLM EXL3 mul1 experts: the loader's uploads decode, in float64 by core's reference, to the stored weights' rank cut.
const std = @import("std");
const core = @import("core");
const x3 = @import("cuda_exl3.zig");
const Mock = @import("cuda_exl3_test.zig").Mock;
const Span = @import("cuda_shard.zig").Span;
const fmt = core.exl3_format;
const testing = std.testing;

const projs = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
const tables = [_][]const u8{ "gt", "ut", "dt" };
const suhs = [_][]const u8{ "suh_g", "suh_u", "suh_d" };
const svhs = [_][]const u8{ "svh_g", "svh_u", "svh_d" };

/// `n` fp16 scales of either sign between 1/2 and 2, as bytes (random bytes would hold NaN and infinity).
fn scales(a: std.mem.Allocator, rng: std.Random, n: usize) ![]u8 {
    const out = try a.alloc(f16, n);
    for (out) |*v| v.* = @floatCast((0.5 + 1.5 * rng.float(f64)) * @as(f64, if (rng.boolean()) -1 else 1));
    return std.mem.sliceAsBytes(out);
}

/// Layer `i`'s experts at `k2` half-bits with `book`'s marker: random trellis words, finite scales.
fn synth(m: *Mock, rng: std.Random, i: u32, count: usize, dims: usize, inter: usize, k2: u32, book: x3.Codebook) !void {
    const a = m.arena.allocator();
    for (projs, 0..) |proj, p| {
        const k = if (p < 2) dims else inter;
        const n = if (p < 2) inter else dims;
        for (0..count) |e| {
            var buf: [128]u8 = undefined;
            const words = try a.alloc(u8, k / 16 * (n / 16) * 16 * k2);
            rng.bytes(words);
            try m.add(try std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.{d}.{s}.trellis", .{ i, e, proj }), .i16, &.{ k / 16, n / 16, 8 * k2 }, words);
            var marker: [4]u8 = undefined;
            std.mem.writeInt(u32, &marker, x3.magic(book).?, .little);
            try m.add(try std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.{d}.{s}.{t}", .{ i, e, proj, book }), .i32, &.{1}, &marker);
            try m.add(try std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.{d}.{s}.suh", .{ i, e, proj }), .f16, &.{k}, try scales(a, rng, k));
            try m.add(try std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.{d}.{s}.svh", .{ i, e, proj }), .f16, &.{n}, try scales(a, rng, n));
        }
    }
}

/// W [k, n] in float64 from trellis bytes and fp16 scale bytes, by core's reference decoder.
fn decode(a: std.mem.Allocator, k2: u32, words: []const u8, suh: []const u8, svh: []const u8, k: usize, n: usize) ![]f64 {
    const t = try a.alloc(i16, words.len / 2);
    @memcpy(std.mem.sliceAsBytes(t), words);
    const su = try a.alloc(f16, k);
    @memcpy(std.mem.sliceAsBytes(su), suh);
    const sv = try a.alloc(f16, n);
    @memcpy(std.mem.sliceAsBytes(sv), svh);
    const out = try a.alloc(f64, k * n);
    const scratch = try a.alloc(f64, 2 * k * n);
    fmt.dequantize(.{ .halves = @intCast(k2) }, .mul1, t, k / 16, n / 16, su, sv, out, scratch);
    return out;
}

test "GLM EXL3: mul1 experts at 2, 3 and 5 bits upload what core's float64 decoder reads as the stored rank cut, bit for bit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const count = 2;
    const dims = 256;
    const inter = 256;
    const i = 7;
    for ([_]u32{ 4, 6, 10 }, 0..) |k2, seed| {
        var m = Mock.init(testing.allocator);
        defer m.deinit();
        var prng = std.Random.DefaultPrng.init(0x6d756c31 + seed);
        try synth(&m, prng.random(), i, count, dims, inter, k2, .mul1);
        // each stored projection decoded whole, once
        var whole: [3][count][]f64 = undefined;
        for (projs, 0..) |proj, p| for (0..count) |e| {
            var b: [3][128]u8 = undefined;
            const t = m.tensors.get(try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.experts.{d}.{s}.trellis", .{ i, e, proj })).?;
            const su = m.tensors.get(try std.fmt.bufPrint(&b[1], "layers.{d}.mlp.experts.{d}.{s}.suh", .{ i, e, proj })).?;
            const sv = m.tensors.get(try std.fmt.bufPrint(&b[2], "layers.{d}.mlp.experts.{d}.{s}.svh", .{ i, e, proj })).?;
            whole[p][e] = try decode(a, k2, t.bytes, su.bytes, sv.bytes, t.dim(0) * 16, t.dim(1) * 16);
        };
        for ([_]Span{ .{ .lo = 0, .hi = 256 }, .{ .lo = 128, .hi = 256 } }) |cut| {
            m.puts.clearRetainingCapacity();
            const w = try x3.loadAs(&m, i, count, dims, inter, cut, false, .mul1);
            try testing.expectEqual(x3.Codebook.mul1, w.codebook);
            try testing.expectEqual(x3.Codebook.mul1, x3.layer(w, count, dims, cut.len(), 0).codebook);
            try testing.expect(w.uniform_gu == k2 and w.uniform_d == k2);
            for (tables, suhs, svhs, 0..) |tw, su_name, sv_name, p| {
                var b: [3][64]u8 = undefined;
                const words = m.find(try std.fmt.bufPrint(&b[0], "layers.{d}.moe.exl3.{s}", .{ i, tw })).?.bytes;
                const su = m.find(try std.fmt.bufPrint(&b[1], "layers.{d}.moe.exl3.{s}", .{ i, su_name })).?.bytes;
                const sv = m.find(try std.fmt.bufPrint(&b[2], "layers.{d}.moe.exl3.{s}", .{ i, sv_name })).?.bytes;
                const k = if (p < 2) dims else cut.len(); // the rank's rows and columns
                const n = if (p < 2) cut.len() else dims;
                const per = k / 16 * (n / 16) * x3.tileBytes(k2);
                try testing.expectEqual(count * per, words.len);
                for (0..count) |e| {
                    const got = try decode(a, k2, words[e * per ..][0..per], su[e * k * 2 ..][0 .. k * 2], sv[e * n * 2 ..][0 .. n * 2], k, n);
                    const full_n: usize = if (p < 2) inter else dims;
                    const r0: usize = if (p < 2) 0 else cut.lo;
                    const c0: usize = if (p < 2) cut.lo else 0;
                    for (0..k) |r| {
                        const want = whole[p][e][(r0 + r) * full_n + c0 ..][0..n];
                        try testing.expectEqualSlices(u64, @ptrCast(want), @ptrCast(got[r * n ..][0..n]));
                    }
                }
            }
        }
    }
}

test "GLM EXL3: an expert's marker must be the codebook it is loaded as" {
    var prng = std.Random.DefaultPrng.init(31);
    for ([_]x3.Codebook{ .mcg, .mul1 }) |stored| {
        var m = Mock.init(testing.allocator);
        defer m.deinit();
        try synth(&m, prng.random(), 2, 1, 128, 128, 6, stored);
        const cut: Span = .{ .lo = 0, .hi = 128 };
        const other: x3.Codebook = if (stored == .mcg) .mul1 else .mcg;
        try testing.expectError(error.UnreadableExl3, x3.loadAs(&m, 2, 1, 128, 128, cut, false, other));
        try testing.expectError(error.UnreadableExl3, x3.loadAs(&m, 2, 1, 128, 128, cut, false, .inst3));
        const w = try x3.loadAs(&m, 2, 1, 128, 128, cut, false, stored);
        try testing.expectEqual(stored, w.codebook);
        if (stored == .mcg) try testing.expectEqual(x3.Codebook.mcg, (try x3.load(&m, 2, 1, 128, 128, cut, false)).codebook);
    }
    try testing.expectEqual(@as(?u32, 0xCBAC1FED), x3.magic(.mcg));
    try testing.expectEqual(@as(?u32, 0x83DCD12D), x3.magic(.mul1));
    try testing.expectEqual(@as(?u32, null), x3.magic(.inst3));
}
