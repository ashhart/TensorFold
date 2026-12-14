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

test "ple async: nextLookahead clamps to span end and ignores short tails" {
    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast(i + 1);

    const mid = ple_async.nextLookahead(&prompt, 20, 60, 24) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 24), mid.len);
    try std.testing.expectEqual(@as(u32, 21), mid[0]);

    // Span ends at 60 even though prompt has 80 tokens: last chunk must not prefetch past `to`.
    const tail = ple_async.nextLookahead(&prompt, 40, 60, 32) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 20), tail.len);
    try std.testing.expect(ple_async.nextLookahead(&prompt, 60, 60, 32) == null);
    try std.testing.expect(ple_async.nextLookahead(&prompt, 44, 60, 32) == null); // 16 rows <= 16
}

test "ple async: dedicated slabs isolate host_ple and sync pass discards pending prefetch" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ng = try makeTinyNgram(gpa, io);
    defer freeTinyNgram(&ng);

    const dims: usize = 128;
    var pa = try ple_async.PleAsync.init(gpa, io, &ng, 24 * ple.max_heads);
    defer pa.deinit(gpa);
    try pa.spawnWorker();

    var host_ple: [24 * dims]u16 = @splat(0xaaaa);
    var slab0: [24 * dims]u16 = @splat(0);
    var slab1: [24 * dims]u16 = @splat(0);
    pa.slabs = .{ &slab0, &slab1 };

    const MockDev = struct {
        uploaded: []u16,
        last_src: usize = 0,
        last_len: usize = 0,
        pub fn copy(self: *@This(), dst: *anyopaque, src: *const anyopaque, bytes: usize) !void {
            _ = dst;
            const n = bytes / 2;
            self.last_src = @intFromPtr(src);
            self.last_len = n;
            const ptr: [*]const u16 = @ptrCast(@alignCast(src));
            @memcpy(self.uploaded[0..n], ptr[0..n]);
        }
    };
    const MockSeq = struct {
        history: [2]i64 = .{ 0, 0 },
        ranks: [1]u8 = .{0},
    };
    const MockRunner = struct {
        tp: usize = 1,
        shp: struct { model: struct { hidden: usize = dims } = .{} } = .{},
        ngram: *ple.Ngram,
        host_ple: []u16,
        ple_async: ?*ple_async.PleAsync,
        ple_next_tokens: ?[]const u32 = null,
        devs: [1]MockDev,
        acts: [1]struct { ple_emb: *anyopaque },
        weights: [1]struct { layers: [2]u8 = .{ 0, 0 } } = .{.{}},
        pub fn pleRank(_: *@This(), _: usize, _: *const u8, _: *u8, _: usize, _: bool) !void {}
    };

    var dummy_emb: u8 = 0;
    var uploaded: [24 * dims]u16 = @splat(0);
    var r: MockRunner = .{
        .ngram = &ng,
        .host_ple = &host_ple,
        .ple_async = &pa,
        .devs = .{.{ .uploaded = &uploaded }},
        .acts = .{.{ .ple_emb = &dummy_emb }},
    };
    var seq: MockSeq = .{};

    var c0: [18]u32 = undefined;
    var c1: [18]u32 = undefined;
    for (0..18) |i| {
        c0[i] = @intCast(10 + i);
        c1[i] = @intCast(40 + i);
    }
    const short_toks = [_]u32{ 7, 8, 9 };

    // Chunk 0 (async, >16 rows) prefetches c1 into slot 1; host_ple must remain untouched.
    r.ple_next_tokens = &c1;
    const m0 = try ple_async.beginChunk(&r, &seq, &c0, 0);
    try std.testing.expect(m0 != null);
    try ple_async.finishChunk(&r, &seq, m0, &c0, 0, true);
    try std.testing.expectEqual(@intFromPtr(&slab0), r.devs[0].last_src);
    try std.testing.expectEqual(@as(u16, 0xaaaa), host_ple[0]);

    // Short pass (rows <= 16) must discard pending slot 1 and upload exact rows via host_ple.
    r.ple_next_tokens = null;
    const hist_before_short = seq.history;
    var ref_short: [3 * dims]u16 = undefined;
    var ref_hist = hist_before_short;
    try ng.rows(&ref_hist, &short_toks, &ref_short);

    const m_short = try ple_async.beginChunk(&r, &seq, &short_toks, 18);
    try std.testing.expect(m_short == null);
    try ple_async.finishChunk(&r, &seq, m_short, &short_toks, 18, true);
    try std.testing.expectEqual(@intFromPtr(&host_ple), r.devs[0].last_src);
    try std.testing.expectEqualSlices(u16, &ref_short, uploaded[0 .. 3 * dims]);
    try std.testing.expect(pa.findPrefetched(@intFromPtr(&seq), 18, ple_async.hashChunk(&hist_before_short, &c1), 18 * dims) == null);
    try std.testing.expect(pa.busy_slot == null);
}
