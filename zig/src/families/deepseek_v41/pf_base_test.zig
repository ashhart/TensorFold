//! The prompt programs with every split off: the launches of the base, argument for argument (pf_split_test.zig: on).
const std = @import("std");
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const calls = @import("block_calls.zig");
const Config = @import("config.zig").Config;

pub const Shape = enum { encoder, decoder, whole, images, runs, tails, big, pair };
pub const Case = struct { shape: Shape, n: i64, start: i64 = 0, rank: u32 = 0, rb: i64 = 2 };

pub fn options(rank: u32, rb: i64) block.Options {
    const limit: i64 = 1 << 20;
    const pages = @divExact(limit, block.Pool.page);
    return .{
        .rank = rank,
        .limit = limit,
        .rope_rows = limit + 2048,
        .r1 = true,
        .taps = true,
        .expert_topp = 0.85,
        .branches = true,
        .kv_norm_store = true,
        .gm_v2 = .one,
        .stream_rb = rb,
        .index_budget = 64 << 20,
        .pool = .{ .comp_pages = pages + 2, .ik_pages = pages + 1, .pts = pages },
    };
}

/// One prompt program as the forward emits it.
pub fn emit(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, x: Case) ![]calls.Call {
    var all: [40]u32 = undefined;
    for (&all, 0..) |*l, i| l.* = @intCast(i);
    const enc = all[0..21];
    const dec = all[20..];
    var o = options(x.rank, x.rb);
    switch (x.shape) {
        .encoder => return bp.emitReplay(a, cfg, w, o, enc, x.n, x.start, .encoder),
        .decoder => return bp.emitReplay(a, cfg, w, o, dec, x.n, x.start, .decoder),
        .whole => return bp.emitPrefill(a, cfg, w, o, &all, x.n, x.start, true),
        .images => {
            o.image_rows = @divFloor(x.n, 3);
            o.image_keep = true;
            return bp.emitReplay(a, cfg, w, o, enc, x.n, x.start, .encoder);
        },
        .runs, .tails => {
            const m = @divFloor(x.n, 3);
            const spans = [_]bp.Span{ .{ .slot = 0, .start = x.start, .n = m }, .{ .slot = 1, .start = 0, .n = m }, .{ .slot = 2, .start = x.start + 5, .n = x.n - 2 * m } };
            return bp.emitMulti(a, cfg, w, o, if (x.shape == .runs) enc else dec, &spans, if (x.shape == .runs) .encoder else .decoder);
        },
        .big => {
            o.pf4k = true;
            o.prefill_rows = 4096;
            return bp.emitReplay(a, cfg, w, o, enc, x.n, x.start, .encoder);
        },
        .pair => {
            o.pf_tbo = true;
            return bp.emitTbo(a, cfg, w, o, enc, x.n, x.n, x.start);
        },
    }
}

pub const cases = blk: {
    var out: []const Case = &.{};
    for (.{ 0, 1 }) |rank| for (.{ 0, 1, 2, 4 }) |rb| {
        if (rb == 2) {
            for (.{ 6000, 98304, 900000 }) |start| for (.{ 1, 3, 6, 40, 127, 128, 130, 2047, 2048 }) |n| {
                out = out ++ .{Case{ .shape = .encoder, .n = n, .start = start, .rank = rank }};
            };
        } else out = out ++ .{Case{ .shape = .encoder, .n = 2047, .start = 98304, .rank = rank, .rb = rb }};
        if (rb == 2) for (.{ 0, 98304 }) |start| {
            for (.{ 1, 3, 6, 40, 100, 128 }) |n| out = out ++ .{Case{ .shape = .decoder, .n = n, .start = start, .rank = rank }};
            for (.{ 6, 300, 2048 }) |n| out = out ++ .{Case{ .shape = .whole, .n = n, .start = start, .rank = rank }};
            for (.{ 300, 2048 }) |n| out = out ++ .{Case{ .shape = .images, .n = n, .start = start, .rank = rank }};
            for (.{ 600, 2048 }) |n| out = out ++ .{Case{ .shape = .runs, .n = n, .start = start, .rank = rank }};
            out = out ++ .{ Case{ .shape = .tails, .n = 384, .start = start, .rank = rank }, Case{ .shape = .big, .n = 4096, .start = start, .rank = rank } };
            out = out ++ .{ Case{ .shape = .big, .n = 2100, .start = start, .rank = rank }, Case{ .shape = .pair, .n = 1024, .start = start, .rank = rank } };
        };
    };
    break :blk out[0..out.len].*;
};

/// The hash of every case's calls; a case the emitter refuses counts as its error's name.
pub fn digest(gpa: std.mem.Allocator, w: *const block.Widths) ![64]u8 {
    const cfg: Config = .{};
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (cases) |x| {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const cs = emit(a, &cfg, w, x) catch |err| {
            h.update(@errorName(err));
            continue;
        };
        var text: std.Io.Writer.Allocating = .init(a);
        for (cs) |c| try std.json.Stringify.value(c, .{}, &text.writer);
        h.update(text.written());
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return std.fmt.bytesToHex(d, .lower);
}

test "prompt programs with every split off are the base's, argument for argument" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const w = try @import("prefill_heads_test.zig").widths(arena.allocator());
    try std.testing.expectEqualStrings("00453202a3947e7b13004d2443eb3c485b8c69cdaa8499f87710a32d94dfd79f", &try digest(std.testing.allocator, &w));
}
