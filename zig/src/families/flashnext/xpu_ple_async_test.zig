//! Host checks for XPU_PLE_ASYNC=1: SIMD BF16 rounding bit-exactness, computeIds/fillIds parity, and PleAsync worker.
const std = @import("std");
const core = @import("core");
const ple = @import("xpu_ple.zig");
const ple_async = @import("xpu_ple_async.zig");

fn makeTinyNgram(gpa: std.mem.Allocator, io: std.Io) !ple.Ngram {
    const h = try ple.Hash.init(.{
        .vocab = 1024,
        .ngram = 3,
        .per = 2,
        .base = 17,
        .divisor = 4,
        .shards = 2,
        .seed = 42,
        .eos = 0,
        .ple_dim = 128,
        .ple_index = 0,
    });
    var w: [ple.max_shards][]const u8 = @splat(&.{});
    var s: [ple.max_shards][]const u8 = @splat(&.{});
    var b: [ple.max_shards][]const u8 = @splat(&.{});
    for (0..h.shards) |sh| {
        const rows: usize = @intCast(h.starts[sh + 1] - h.starts[sh]);
        const wb = try gpa.alloc(u8, rows * (h.dh / 8) * 4);
        const sb = try gpa.alloc(u8, rows * (h.dh / 32) * 2);
        const bb = try gpa.alloc(u8, rows * (h.dh / 32) * 2);
        for (wb, 0..) |*byte, idx| byte.* = @truncate((idx * 37 + sh * 13 + 5) & 0xFF);
        for (0..rows * (h.dh / 32)) |gi| {
            sb[gi * 2] = 0x80;
            sb[gi * 2 + 1] = 0x3F;
            bb[gi * 2] = 0x00;
            bb[gi * 2 + 1] = 0x00;
        }
        w[sh] = wb;
        s[sh] = sb;
        b[sh] = bb;
    }
    return .{
        .gpa = gpa,
        .io = io,
        .hash = h,
        .scale = 1.0,
        .w = w,
        .s = s,
        .b = b,
        .total_bytes = 0,
        .pool = null,
    };
}

fn freeTinyNgram(g: *ple.Ngram) void {
    for (0..g.hash.shards) |sh| {
        g.gpa.free(g.w[sh]);
        g.gpa.free(g.s[sh]);
        g.gpa.free(g.b[sh]);
    }
}

test "ple async: toBf16Vec8 matches core.bf16_round.bits on normal, tie, subnormal, inf and NaN" {
    const cases = [_]u32{
        0x0000_0000, 0x8000_0000, 0x3f80_0000, 0x3f80_7fff,
        0x3f80_8000, 0x3f81_8000, 0x7f7f_ffff, 0x7f80_0000,
        0xff80_0000, 0x7fc0_0001, 0x7f80_0001, 0x0000_8000,
        0xbf80_8000, 0xbf81_8000, 0x4049_0fdb, 0xc2c8_0000,
    };
    for (0..2) |chunk| {
        var v: @Vector(8, f32) = undefined;
        inline for (0..8) |j| v[j] = @bitCast(cases[chunk * 8 + j]);
        const got = ple.toBf16Vec8(v);
        inline for (0..8) |j| try std.testing.expectEqual(core.bf16_round.bits(v[j]), got[j]);
    }
}

test "ple async: computeIds and fillIds match synchronous rows bit for bit" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ng = try makeTinyNgram(gpa, io);
    defer freeTinyNgram(&ng);

    const toks = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    const dims = ng.hash.heads * ng.hash.dh;

    var hist_sync = [_]i64{ 0, 0 };
    var out_sync: [8 * 128]u16 = undefined;
    try ng.rows(&hist_sync, &toks, &out_sync);

    var hist_async = [_]i64{ 0, 0 };
    var ids: [8 * 4]i64 = undefined;
    try ple_async.computeIds(ng.hash, &hist_async, &toks, &ids);
    try std.testing.expectEqualSlices(i64, &[_]i64{ 0, 0 }, &hist_async);
    ple_async.advanceHistory(&hist_async, &toks);
    try std.testing.expectEqualSlices(i64, &hist_sync, &hist_async);

    var out_async: [8 * 128]u16 = undefined;
    try ng.fillIds(&ids, &out_async);
    try std.testing.expectEqualSlices(u16, out_sync[0 .. 8 * dims], out_async[0 .. 8 * dims]);
}

test "ple async: double-buffered worker bit-exact with sync rows, hit/miss and discard" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ng = try makeTinyNgram(gpa, io);
    defer freeTinyNgram(&ng);

    const c0 = [_]u32{ 10, 20, 30, 40 };
    const c1 = [_]u32{ 50, 60, 70, 80 };
    const dims = ng.hash.heads * ng.hash.dh;

    var hist_ref = [_]i64{ 0, 0 };
    var ref0: [4 * 128]u16 = undefined;
    var ref1: [4 * 128]u16 = undefined;
    try ng.rows(&hist_ref, &c0, &ref0);
    try ng.rows(&hist_ref, &c1, &ref1);

    var pa = try ple_async.PleAsync.init(gpa, io, &ng, 8 * ple.max_heads);
    defer pa.deinit(gpa);
    try pa.spawnWorker();

    var slab0: [4 * 128]u16 = undefined;
    var slab1: [4 * 128]u16 = undefined;
    const hist0 = [_]i64{ 0, 0 };
    const hist1 = [_]i64{ 30, 40 };

    const g0 = try pa.startFromTokens(0, ng.hash, &hist0, &c0, &slab0, 0, 0x1234);
    const g1 = try pa.startFromTokens(1, ng.hash, &hist1, &c1, &slab1, 4, 0x1234);

    const h1 = ple_async.hashChunk(&hist1, &c1);
    const bad_hist = [_]i64{ 99, 40 };
    const bad_mid = [_]u32{ 50, 999, 70, 80 };
    try std.testing.expect(pa.findPrefetched(0x9999, 4, h1, 4 * dims) == null);
    try std.testing.expect(pa.findPrefetched(0x1234, 5, h1, 4 * dims) == null);
    try std.testing.expect(pa.findPrefetched(0x1234, 4, ple_async.hashChunk(&bad_hist, &c1), 4 * dims) == null);
    try std.testing.expect(pa.findPrefetched(0x1234, 4, ple_async.hashChunk(&hist1, &bad_mid), 4 * dims) == null);
    const m1 = pa.findPrefetched(0x1234, 4, h1, 4 * dims) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 1), m1.slot);
    try std.testing.expectEqual(g1, m1.gen);

    const got0 = try pa.awaitAndConsume(0, g0);
    const got1 = try pa.awaitAndConsume(m1.slot, m1.gen);
    try std.testing.expectEqualSlices(u16, &ref0, got0);
    try std.testing.expectEqualSlices(u16, &ref1, got1);

    _ = try pa.startFromTokens(0, ng.hash, &hist0, &c0, &slab0, 0, 0x1234);
    pa.discardPending();
    try std.testing.expect(pa.findPrefetched(0x1234, 0, ple_async.hashChunk(&hist0, &c0), 4 * dims) == null);
    try std.testing.expect(pa.busy_slot == null);
}
