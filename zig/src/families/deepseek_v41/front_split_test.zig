//! TF_DSV41_FRONT_SPLIT on the decode emitter: off is the base's program, on splits at the whole group's K split.

const std = @import("std");
const testing = std.testing;
const block = @import("block.zig");
const br = @import("branches.zig");
const calls = @import("block_calls.zig");
const check = @import("calls_check.zig");
const front_split = @import("front_split.zig");
const rowmode = @import("rowmode.zig");
const Config = @import("config.zig").Config;

const linear = "tf_dsv41_dense3_v1.linear";
const site = "tf_dsv41_mhc_cuda_v1.run";

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    // the served pack: every dense projection at 5 bits, the compressor float
    var it = w.dense.iterator();
    while (it.next()) |x| x.value_ptr.* = if (std.mem.indexOf(u8, x.key_ptr.*, "comp_w") != null) 0 else 10;
    return w;
}

fn served(rank: u32) block.Options {
    const limit: i64 = 1 << 17;
    const pages = @divExact(limit, block.Pool.page);
    return .{
        .rank = rank,
        .limit = limit,
        .rope_rows = limit + 2048,
        .r1 = true,
        .taps = true,
        .expert_topp = 0.85,
        .branches = true,
        .mhc_defer = true,
        .kv_norm_store = true,
        .router_group_rot = true,
        .x3ld_epi = true,
        .index_bound = true,
        .index_budget = 64 << 20,
        .rows = true,
        .pool = .{ .comp_pages = pages + 2, .ik_pages = pages + 1, .pts = pages, .split = kv_split, .early = true },
    };
}

/// TF_DSV41_KV_SPLIT: 0 as served; 1 brings an exchange of its own to each index layer
var kv_split = false;

const Sha256 = std.crypto.hash.sha2.Sha256;

fn emit(a: std.mem.Allocator, mode: front_split.Mode, rank: u32, n: i64) ![]calls.Call {
    front_split.mode = mode;
    defer front_split.mode = .off;
    const cfg: Config = .{};
    const w = try widths(a);
    var backbone: [40]u32 = undefined;
    for (&backbone, 0..) |*l, i| l.* = @intCast(i);
    return block.emit(a, &cfg, &w, served(rank), &backbone, n, 98_000, true);
}

fn prefetched(a: std.mem.Allocator, mode: front_split.Mode, rank: u32, L: u32) ![]const block.Emitter.L2Src {
    front_split.mode = mode;
    defer front_split.mode = .off;
    const cfg: Config = .{};
    const w = try widths(a);
    var e: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = served(rank), .n = 1, .start = 0 };
    return e.l2pfSources(L, .x);
}

test "front split off: the served decode windows and prefetch sources keep the base's fingerprint" {
    var h = Sha256.init(.{});
    defer kv_split = false;
    for ([_]bool{ false, true }) |split| for (0..2) |rank| {
        kv_split = split;
        for ([_]i64{ 1, 2, 3, 4, 5, 6, 16, 24 }) |n| {
            var arena = std.heap.ArenaAllocator.init(testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var text: std.Io.Writer.Allocating = .init(a);
            try std.json.Stringify.value(try emit(a, .off, @intCast(rank), n), .{}, &text.writer);
            for (0..40) |L| try std.json.Stringify.value(try prefetched(a, .off, @intCast(rank), @intCast(L)), .{}, &text.writer);
            h.update(text.written());
        }
    };
    var digest: [32]u8 = undefined;
    h.final(&digest);
    try testing.expectEqualStrings("0c2d6435f7313d908f1a8cecd3bdbf2b3c8bdace061efea8711727db2aaa6773", &std.fmt.bytesToHex(digest, .lower));
}

const Cover = struct { cols: [2][1280]u8 = @splat(@splat(0)), splits: [2]i64 = @splat(0) };

/// The columns of layer `L`'s wq_a and wkv that `cs` computes, and each launch's K split.
fn cover(cs: []const calls.Call, L: u32, out: *Cover) !void {
    var nb: [2][32]u8 = undefined;
    const names = [_][]const u8{ try std.fmt.bufPrint(&nb[0], "s.L{d}.attn.wq_a.lanes", .{L}), try std.fmt.bufPrint(&nb[1], "s.L{d}.attn.wkv.lanes", .{L}) };
    for (cs) |c| if (std.mem.eql(u8, c.name, linear)) for (c.args[1].arg.list, c.args[2].arg.list, 0..) |T, svh, j| for (names, 0..) |name, i| {
        if (!std.mem.eql(u8, T.t.role.buf, name)) continue;
        const lo: usize = @intCast(128 * @divExact(T.t.offset, 4 * T.t.stride[0]));
        const n: usize = @intCast(128 * T.t.shape[0]);
        try testing.expectEqual(@as(i64, @intCast(2 * lo)), svh.t.offset);
        try testing.expectEqual(@as(i64, @intCast(n)), c.args[6].arg.list[11 * j + 1].i);
        for (out.cols[i][lo .. lo + n]) |*x| x.* += 1;
        const sk = c.args[6].arg.list[11 * j + 2].i;
        if (out.splits[i] != 0) try testing.expectEqual(out.splits[i], sk);
        out.splits[i] = sk;
    };
}

test "front split: the ranks' blocks cover each output column once, at the whole group's K split" {
    defer kv_split = false;
    for ([_]bool{ false, true }) |kv| {
        kv_split = kv;
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        for ([_]i64{ 1, 3, 4, 16 }) |n| {
            const whole = try emit(a, .off, 0, n);
            for ([_]front_split.Mode{ .wkv, .mhc_wkv, .all }) |mode| {
                const ranks = [_][]calls.Call{ try emit(a, mode, 0, n), try emit(a, mode, 1, n) };
                const cfg: Config = .{};
                for (0..40) |l| {
                    const L: u32 = @intCast(l);
                    var was: Cover = .{};
                    var now: Cover = .{};
                    try cover(whole, L, &was);
                    for (ranks) |cs| try cover(cs, L, &now);
                    const indexer = cfg.mode(L) == .full or cfg.mode(L) == .reindex;
                    try testing.expect(was.splits[0] > 0 and was.splits[1] > 0);
                    try testing.expectEqual(was.splits, now.splits);
                    for (now.cols[0]) |x| try testing.expectEqual(@as(u8, if (mode == .all) 1 else 2), x);
                    for (now.cols[1][0..512]) |x| try testing.expectEqual(@as(u8, if (mode == .all or !indexer) 1 else 2), x);
                }
            }
        }
    }
}

fn exchanges(cs: []const calls.Call) usize {
    var n: usize = 0;
    for (cs) |c| n += @intFromBool(std.mem.eql(u8, c.name, "glue.front_gather"));
    return n;
}

test "front split: both ranks issue the same exchanges at the same places with the same sizes" {
    defer kv_split = false;
    for ([_]bool{ false, true }) |kv| {
        kv_split = kv;
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        for ([_]i64{ 1, 4, 5, 6, 16, 17 }) |n| for ([_]front_split.Mode{ .off, .probe, .mhc, .wkv, .all, .mhc_wkv }) |mode| {
            const x = try emit(a, mode, 0, n);
            const y = try emit(a, mode, 1, n);
            const want: usize = if (n > front_split.rows_max) 0 else switch (mode) {
                .off, .mhc => 0,
                .probe, .all => 40,
                .wkv, .mhc_wkv => 32,
            };
            try testing.expectEqual(want, exchanges(x));
            // the exchanges and the stream each runs on, in order; within a fork only one stream may hold one
            var i: usize = 0;
            for (y) |c| if (isExchange(c)) {
                while (!isExchange(x[i])) i += 1;
                try testing.expectEqualStrings(c.name, x[i].name);
                try testing.expectEqual(c.side, x[i].side);
                for (c.args[0..2], x[i].args[0..2]) |p, q| if (p.arg == .t) try testing.expectEqualSlices(i64, p.arg.t.shape, q.arg.t.shape);
                i += 1;
            };
            for (x[i..]) |c| try testing.expect(!isExchange(c));
            for ([_][]calls.Call{ x, y }) |cs| {
                var side = false;
                var main = false;
                for (cs) |c| {
                    if (c.join) {
                        try testing.expect(!(side and main));
                        side = false;
                    }
                    if (c.fork and !side) main = false;
                    if (isExchange(c)) if (c.side) {
                        side = true;
                    } else {
                        main = true;
                    };
                    if (side) try testing.expect(c.side or !isExchange(c));
                }
                _ = try rowmode.transform(a, cs, @intCast(n), .{ .slots = 4, .rmax = 64, .pts = served(0).pool.?.pts });
            }
        };
    }
}

fn isExchange(c: calls.Call) bool {
    return c.glue and (std.mem.startsWith(u8, c.name, "glue.exchange") or std.mem.startsWith(u8, c.name, "glue.kx_") or
        std.mem.eql(u8, c.name, "glue.front_gather") or std.mem.eql(u8, c.name, "glue.engram_rows") or std.mem.eql(u8, c.name, "glue.engram_wkv_gather"));
}

test "front split probe: the base's launches in the base's order, plus one exchange behind each x group" {
    defer kv_split = false;
    for ([_]bool{ false, true }) |kv| {
        kv_split = kv;
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        for (0..2) |rank| for ([_]i64{ 1, 4 }) |n| {
            const off = try emit(a, .off, @intCast(rank), n);
            const on = try emit(a, .probe, @intCast(rank), n);
            var i: usize = 0;
            for (on) |c| {
                if (std.mem.eql(u8, c.name, "glue.front_gather")) {
                    for (c.args) |x| try testing.expect(std.mem.startsWith(u8, x.arg.t.role.buf, "L.fs."));
                    try testing.expectEqualSlices(i64, &.{ n, 896 }, c.args[0].arg.t.shape);
                    continue;
                }
                var want: std.Io.Writer.Allocating = .init(a);
                var got: std.Io.Writer.Allocating = .init(a);
                try std.json.Stringify.value(off[i], .{}, &want.writer);
                try std.json.Stringify.value(c, .{}, &got.writer);
                try testing.expectEqualStrings(want.written(), got.written());
                i += 1;
            }
            try testing.expectEqual(off.len, i);
        };
    }
}

const Range = struct { role: []const u8, at: i64, bytes: i64 };

fn range(x: calls.Arg) Range {
    var last: i64 = 0;
    for (x.t.shape, x.t.stride) |s, st| last += (s - 1) * st;
    return .{ .role = x.t.role.buf, .at = x.t.offset, .bytes = (last + 1) * @as(i64, if (x.t.dt == .bf16) 2 else 4) };
}

test "front split mhc: each rank's coefficients leave behind its rows and arrive where the next site reads them" {
    defer kv_split = false;
    for ([_]bool{ false, true }) |kv| {
        kv_split = kv;
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        for ([_]i64{ 1, 2, 5, 6, 16 }) |n| for ([_]front_split.Mode{ .mhc, .mhc_wkv }) |mode| {
            var parts: [2]usize = @splat(0);
            const D: i64 = 5120;
            const row = 2 * D + front_split.tail_bytes;
            for (0..2) |rank| {
                const cs = try emit(a, mode, @intCast(rank), n);
                var pending: ?[3]calls.Arg = null; // the split site's outputs, until the exchange that carries them
                var carried: ?[]const u8 = null; // the receive buffer that holds the current coefficients
                var deferred = false;
                for (cs) |c| {
                    if (c.defer_join) deferred = false;
                    if (c.defer_side) deferred = true;
                    if (std.mem.eql(u8, c.name, "glue.exchange")) {
                        if (pending) |out| {
                            try testing.expect(!deferred); // the coefficients are there before the rows leave
                            try testing.expectEqualSlices(i64, &.{ n, D + 32 }, c.args[0].arg.t.shape);
                            for (if (rank == 0) out[2..3] else out[0..2]) |x| {
                                const r = range(x);
                                try testing.expectEqualStrings(c.args[0].arg.t.role.buf, r.role);
                                try testing.expect(r.at >= 2 * n * D and r.at + r.bytes <= n * row);
                            }
                            carried = c.args[1].arg.t.role.buf;
                            pending = null;
                        } else try testing.expectEqualSlices(i64, &.{ n, D }, c.args[0].arg.t.shape);
                    }
                    if (std.mem.eql(u8, c.name, "tf_dsv41_mhc_cuda_v1.coef") and pending != null) {
                        for (pending.?, c.args[3..6]) |x, y| try testing.expectEqual(range(x).at, range(y.arg).at);
                    }
                    if (!std.mem.eql(u8, c.name, site)) continue;
                    if (carried) |role| {
                        // prev post, comb, pre: comb from rank 0's shard, pre and post from rank 1's
                        try testing.expectEqual(n * @divExact(row, 2), c.args[2].arg.t.stride[0]);
                        const where = [_]i64{ n * row + 2 * n * D + 16 * n, 2 * n * D, n * row + 2 * n * D };
                        for (c.args[3..6], where) |x, at| {
                            try testing.expectEqualStrings(role, x.arg.t.role.buf);
                            try testing.expectEqual(at, x.arg.t.offset);
                        }
                    }
                    carried = null;
                    try testing.expect(pending == null);
                    if (c.args.len == 27) {
                        try testing.expectEqual(@as(i64, @intCast(rank)) + 1, c.args[26].arg.i);
                        try testing.expectEqual(@as(i64, 0), c.args[19].arg.i);
                        pending = .{ c.args[14].arg, c.args[15].arg, c.args[16].arg };
                        parts[rank] += 1;
                    }
                }
                try testing.expect(pending == null and carried == null);
                // the deferred launches share a role with main only where the bytes were checked above
                for (try br.sharedDeferred(a, cs)) |role| try testing.expect(std.mem.eql(u8, role, "L.part") or std.mem.eql(u8, role, "L.moe"));
            }
            // 80 sites less layer 0's first, the two behind Engram and the two in front of it
            try testing.expectEqual([2]usize{ 75, 75 }, parts);
        };
        // wider than the split limit the projection stays whole
        for (try emit(a, .mhc, 0, 17)) |c| if (std.mem.eql(u8, c.name, site)) try testing.expect(c.args.len == 26);
    }
}

test "front split: settings it cannot work with leave the windows whole" {
    const cfg: Config = .{};
    var o = served(0);
    try testing.expect(front_split.problem(&cfg, o) == null);
    o.mhc_defer = false;
    try testing.expect(front_split.problem(&cfg, o) != null);
    o = served(0);
    o.world = 4;
    try testing.expect(front_split.problem(&cfg, o) != null);
}

test "front split: a setting that decides where a site splits changes the frame the ranks compare" {
    const Env = struct {
        var name: []const u8 = "";
        var value: ?[]const u8 = null;
        fn get(n: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, n, name)) value else null;
        }
    };
    const none = front_split.settingsWire(&Env.get);
    for ([_][]const u8{ "TF_DSV41_MHC_PROJ_MIN_ROWS", "TF_DSV41_KV_NORM_STORE", "TF_DSV41_MHC_DEFER", "TF_DSV41_BRANCHES" }) |name| {
        Env.name = name;
        Env.value = "";
        const blank = front_split.settingsWire(&Env.get);
        Env.value = "4";
        const four = front_split.settingsWire(&Env.get);
        try testing.expect(blank[1] != none[1] and four[1] != none[1] and four[1] != blank[1]);
        try testing.expectEqual(none[0], four[0]);
    }
    Env.name = "TF_DSV41_PROFILE"; // one rank may trace alone
    try testing.expectEqual(none, front_split.settingsWire(&Env.get));
}
