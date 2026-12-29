//! TF_DSV41_PF_ROUTER_SPLIT and _PF_SEARCH_SPLIT on the prompt emitter: rows, exchanges, roles, variants.
const std = @import("std");
const t = std.testing;
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const buffers = @import("buffers.zig");
const calls = @import("block_calls.zig");
const base = @import("pf_base_test.zig");
const split = @import("pf_split.zig");
const needs = @import("aot_needs.zig");
const Config = @import("config.zig").Config;

const Call = calls.Call;
const on: split.Settings = .{ .router = true, .search = .all };

fn with(a: std.mem.Allocator, w: *const block.Widths, s: split.Settings, x: base.Case) ![]Call {
    split.set = s;
    defer split.set = .{};
    const cfg: Config = .{};
    return base.emit(a, &cfg, w, x);
}

fn arg(c: *const Call, name: []const u8) ?calls.Arg {
    for (c.args) |x| if (std.mem.eql(u8, x.name, name)) return x.arg;
    return null;
}

fn is(c: *const Call, name: []const u8) bool {
    return std.mem.eql(u8, c.name, name);
}

/// The calls a split may change; every other one stays, in its place and with its arguments.
fn touched(c: *const Call, s: split.Settings) bool {
    if (is(c, "glue.pf_gather") or is(c, "glue.pf_gather_rows")) return true;
    if (s.router and (is(c, "tf_dsv41_router_gemv_v2.route") or is(c, "glue.gm_picks"))) return true;
    if (s.search == .off) return false;
    for ([_][]const u8{ "_scores", "_keys", "_block_keys", "glue.topk", "glue.stream_merge", "glue.cand_keys", "glue.block_pos" }) |n| if (is(c, n)) return true;
    return std.mem.startsWith(u8, c.name, "_stream");
}

fn same(x: anytype, y: @TypeOf(x)) bool {
    switch (@typeInfo(@TypeOf(x))) {
        .pointer => |p| {
            if (p.size != .slice) return x == y;
            if (x.len != y.len) return false;
            for (x, y) |u, v| if (!same(u, v)) return false;
            return true;
        },
        .@"struct" => |info| {
            inline for (info.field_names) |f| if (!same(@field(x, f), @field(y, f))) return false;
            return true;
        },
        .@"union" => {
            if (std.meta.activeTag(x) != std.meta.activeTag(y)) return false;
            switch (x) {
                inline else => |u, tag| return same(u, @field(y, @tagName(tag))),
            }
        },
        .optional => return if (x) |u| (if (y) |v| same(u, v) else false) else y == null,
        .array => return std.meta.eql(x, y),
        else => return x == y,
    }
}

/// What fills each row of a selection, of the candidates and of the routed picks: the inputs' rows and the key plan.
const Rows = struct {
    a: std.mem.Allocator,
    map: std.StringArrayHashMapUnmanaged([]const u8) = .empty,
    pos: std.StringHashMapUnmanaged(i64) = .empty,
    start: i64,
    search: struct { what: []const u8 = "", qi: i64 = 0, w: i64 = 0, pos: i64 = 0, plan: i64 = 0, keys: []const u8 = "" } = .{},
    site: usize = 0,
    route: struct { x: calls.Tensor = undefined, at: i64 = 0 } = .{},

    fn put(m: *Rows, key: []const u8, value: []const u8) !void {
        const got = try m.map.getOrPut(m.a, key);
        try t.expect(!got.found_existing); // a row is computed once
        got.value_ptr.* = value;
    }

    fn seeded(m: *Rows, c: *const Call) !void {
        const q = arg(c, "QI").?.t;
        const p = arg(c, "POS").?.t.role.buf;
        m.search = .{
            .what = c.name,
            .qi = @divExact(q.offset, 2 * q.stride[0]),
            .w = @divExact(arg(c, "W").?.t.offset, 4 * 32),
            .pos = m.pos.get(p) orelse m.start,
            .plan = (arg(c, "nsplit") orelse arg(c, "NK").?).i,
            .keys = arg(c, "IK").?.t.role.buf,
        };
        try t.expectEqual(m.search.qi, m.search.w);
    }

    fn filled(m: *Rows, out: calls.Tensor, what: []const u8) !void {
        const first = @divExact(out.offset, 4 * out.stride[0]);
        const s = m.search;
        for (0..@intCast(out.shape[0])) |i| {
            const r: i64 = @intCast(i);
            try m.put(try std.fmt.allocPrint(m.a, "{s}@{d}", .{ out.role.buf, first + r }), try std.fmt.allocPrint(m.a, "{s} {s} q{d} pos{d} plan{d} {s}", .{ what, s.what, s.qi + r, s.pos + r, s.plan, s.keys }));
        }
    }

    fn run(m: *Rows, cs: []const Call) !void {
        for (cs) |*c| {
            if (is(c, "glue.gm_ticket")) m.site += 1 else if (is(c, "glue.block_pos"))
                try m.pos.put(m.a, c.args[0].arg.t.role.buf, c.args[1].arg.i)
            else if (is(c, "_scores") or std.mem.startsWith(u8, c.name, "_stream"))
                try m.seeded(c)
            else if (is(c, "glue.stream_merge") or is(c, "glue.topk"))
                try m.filled(c.args[1].arg.t, if (is(c, "glue.topk")) c.args[0].arg.t.role.buf else "stream")
            else if (is(c, "tf_dsv41_router_gemv_v2.route")) {
                const x = c.args[0].arg.t;
                m.route = .{ .x = x, .at = @divExact(x.offset, 2 * x.shape[1]) };
                const pick = c.args[3].arg.t;
                // unsplit: the picks' rows are the call's; split: they are compared through gm_picks below
                if (std.mem.eql(u8, pick.role.buf, "L.pick")) try m.routed(@divExact(pick.offset, 4 * pick.stride[0]), x.shape[0]) else try m.routed(m.route.at, x.shape[0]);
            }
        }
    }

    fn routed(m: *Rows, first: i64, rows: i64) !void {
        for (0..@intCast(rows)) |i| {
            const r: i64 = @intCast(i);
            try m.put(try std.fmt.allocPrint(m.a, "moe{d} {d}", .{ m.site, first + r }), try std.fmt.allocPrint(m.a, "{s} {d}", .{ m.route.x.role.buf, m.route.at + r }));
        }
    }
};

/// Sizes of every exchange in order, which the two ranks must agree on.
fn exchanges(a: std.mem.Allocator, cs: []const Call) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    for (cs) |*c| if (is(c, "glue.pf_gather") or is(c, "glue.pf_gather_rows") or std.mem.startsWith(u8, c.name, "glue.exchange")) {
        try out.writer.print("{s} {any}", .{ c.name, c.args[0].arg.t.shape });
        if (c.args.len > 2 and c.args[2].arg == .i) try out.writer.print(" {d}", .{c.args[2].arg.i});
        try out.writer.writeAll("\n");
    };
    return out.written();
}

test "prompt splits: the two ranks' rows are the whole program's, each once, from the same inputs and key plan" {
    var wa = std.heap.ArenaAllocator.init(t.allocator);
    defer wa.deinit();
    const w = try @import("prefill_heads_test.zig").widths(wa.allocator());
    var halves: usize = 0;
    for (base.cases) |x| if (x.rank == 0 and x.shape != .runs and x.shape != .tails and x.shape != .pair and x.shape != .images) {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        for ([_]split.Settings{ .{ .router = true, .search = .all }, .{ .router = true }, .{ .search = .stream }, .{ .search = .all } }, 0..) |s, si| {
            if (si > 0 and x.start != 98304) continue;
            const off = try with(a, &w, .{}, x);
            var whole: Rows = .{ .a = a, .start = x.start };
            try whole.run(off);
            var both: Rows = .{ .a = a, .start = x.start };
            var sent: [2][]const u8 = undefined;
            for (0..2) |rank| {
                var y = x;
                y.rank = @intCast(rank);
                const cs = try with(a, &w, s, y);
                const alone = try with(a, &w, .{}, y);
                sent[rank] = try exchanges(a, cs);
                // every call no split may touch: the same, in the same order
                var i: usize = 0;
                for (alone) |*c| if (!touched(c, s)) {
                    while (touched(&cs[i], s)) i += 1;
                    try t.expect(same(c.*, cs[i]));
                    i += 1;
                };
                while (i < cs.len) : (i += 1) try t.expect(touched(&cs[i], s));
                var one: Rows = .{ .a = a, .start = x.start };
                try one.run(cs);
                const split_here = std.mem.indexOf(u8, sent[rank], "pf_gather") != null;
                halves += @intFromBool(split_here);
                // rows both ranks compute (calls too short to split) are in both; the split ones in one
                for (one.map.keys(), one.map.values()) |k, v| {
                    const got = try both.map.getOrPut(a, k);
                    if (got.found_existing) try t.expectEqualStrings(got.value_ptr.*, v) else got.value_ptr.* = v;
                }
                if (!split_here) try t.expectEqual(whole.map.count(), one.map.count());
            }
            try t.expectEqualStrings(sent[0], sent[1]);
            try t.expectEqual(whole.map.count(), both.map.count());
            for (whole.map.keys(), whole.map.values()) |k, v| try t.expectEqualStrings(v, both.map.get(k) orelse return error.RowMissing);
        }
    };
    try t.expect(halves > 40);
}

test "prompt splits: a routed half's picks land at its rows, and each half keeps the router's tiles and 64 rows" {
    var wa = std.heap.ArenaAllocator.init(t.allocator);
    defer wa.deinit();
    const w = try @import("prefill_heads_test.zig").widths(wa.allocator());
    var n: i64 = 100;
    while (n <= 4096) : (n += if (n < 170) 1 else 97) for (0..2) |rank| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const cs = try with(arena.allocator(), &w, .{ .router = true }, .{ .shape = if (n > 2048) .big else .encoder, .n = n, .rank = @intCast(rank) });
        var covered: i64 = 0;
        var parts: i64 = 0;
        for (cs, 0..) |*c, i| {
            if (is(c, "glue.gm_picks")) {
                const from = c.args[0].arg.t;
                const to = c.args[2].arg.t;
                try t.expectEqual(from.shape[0], to.shape[0]);
                try t.expectEqual(from.shape[0], c.args[1].arg.t.shape[0]);
                if (n >= split.router_least) {
                    try t.expectEqualStrings("L.rs.picks", from.role.buf);
                    try t.expectEqual(@divExact(to.offset, 4 * to.stride[0]), covered);
                }
                covered += to.shape[0];
                parts += 1;
                if (covered == n) covered = 0;
            }
            if (!is(c, "tf_dsv41_router_gemv_v2.route") or n < split.router_least) continue;
            const x = c.args[0].arg.t;
            const first = @divExact(x.offset, 2 * x.shape[1]);
            try t.expect(x.shape[0] >= 64 and x.shape[0] <= bp.router_chunk and @mod(first, 32) == 0);
            try t.expectEqual(first + x.shape[0], if (rank == 0) @divExact(cs[i + 2].args[2].arg.t.offset, 4 * 6) + cs[i + 2].args[2].arg.t.shape[0] else n);
        }
        try t.expectEqual(@as(i64, 0), covered);
        try t.expectEqual(@as(i64, if (n >= split.router_least) 40 else 20), parts);
    };
}

test "prompt splits: every segment's roles fit the buffers planned at the largest one" {
    var wa = std.heap.ArenaAllocator.init(t.allocator);
    defer wa.deinit();
    const w = try @import("prefill_heads_test.zig").widths(wa.allocator());
    const cfg: Config = .{};
    const top: i64 = (1 << 20) - 2048 - 1;
    var plan: buffers.Plan = .{ .a = wa.allocator() };
    var off_bytes: u64 = 0;
    for ([_]split.Settings{ .{}, on }) |s| for ([_]u32{ 0, 1 }) |rank| {
        for ([_]i64{ 0, top }) |start| for ([_]base.Shape{ .encoder, .images, .runs }) |shape| for ([_]i64{ 2048, 64, 32, 17, 16 }) |n| {
            if (shape != .encoder and n < 100) continue;
            var arena = std.heap.ArenaAllocator.init(t.allocator);
            defer arena.deinit();
            try plan.add(try with(arena.allocator(), &w, s, .{ .shape = shape, .n = n, .start = start, .rank = rank }));
        };
        for ([_]i64{ 0, top }) |start| for ([_]i64{ 16, 17, 32, 33, 64, 65, 128 }) |n| {
            var arena = std.heap.ArenaAllocator.init(t.allocator);
            defer arena.deinit();
            try plan.add(try with(arena.allocator(), &w, s, .{ .shape = .decoder, .n = n, .start = start, .rank = rank }));
        };
        try @import("index_scratch.zig").plan(&plan, 2048, base.options(rank, 2), &cfg, "");
        if (!s.any()) off_bytes = plan.totals().bytes[0] + plan.totals().bytes[1] + plan.totals().bytes[2];
    };
    const sum = plan.totals().bytes;
    // what the splits add: the exchanges' receive buffers
    try t.expect(sum[0] + sum[1] + sum[2] - off_bytes < 6 << 20);
    var n: i64 = 17;
    while (n <= 2048) : (n += if (n < 135) 1 else 157) for ([_]i64{ 0, 5000, 100_000, 700_001 }) |start| for ([_]base.Shape{ .encoder, .decoder }) |shape| {
        if (shape == .decoder and n > 128) continue;
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const cs = try with(arena.allocator(), &w, on, .{ .shape = shape, .n = n, .start = start, .rank = @intCast(@mod(n, 2)) });
        var own: buffers.Plan = .{ .a = arena.allocator() };
        try own.add(cs);
        for (own.sizes.keys(), own.sizes.values()) |k, v| if (v > (plan.sizes.get(k) orelse 0)) {
            std.debug.print("{s} of {t} {d} rows at {d}: {d} bytes, planned {d}\n", .{ k, shape, n, start, v, plan.sizes.get(k) orelse 0 });
            return error.RoleTooSmall;
        };
    };
}

test "prompt splits: no compiled Triton variant that whole segments do not launch already" {
    const parsed = try std.json.parseFromSlice(struct { kernels: needs.Sigs }, t.allocator, @embedFile("fixtures/aot-sigs.json"), .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    defer parsed.deinit();
    var wa = std.heap.ArenaAllocator.init(t.allocator);
    defer wa.deinit();
    const w = try @import("prefill_heads_test.zig").widths(wa.allocator());
    var have: needs.Needs = .{ .gpa = t.allocator, .sigs = &parsed.value.kernels };
    defer have.deinit();
    // the starts of a long prompt's 2,048-row segments and of its last one, whose row count is any
    var start: i64 = 0;
    while (start < 1 << 20) : (start += if (start < 1 << 14) 2048 else 1 << 15) for ([_]i64{ 2048, 1111, 1040, 200, 128, 97 }) |n| {
        if (start + n >= 1 << 20) continue;
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        _ = try have.program(try with(arena.allocator(), &w, .{}, .{ .shape = if (n <= 128) .decoder else .encoder, .n = n, .start = start }));
    };
    const known = have.keys.count();
    start = 0;
    while (start < 1 << 20) : (start += if (start < 1 << 14) 2048 else 1 << 15) for ([_]i64{ 2048, 2047, 200, 128, 97 }) |n| for (0..2) |rank| {
        if (start + n >= 1 << 20) continue;
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        _ = try have.program(try with(arena.allocator(), &w, on, .{ .shape = if (n <= 128) .decoder else .encoder, .n = n, .start = start, .rank = @intCast(rank) }));
    };
    for (have.keys.keys()[known..]) |k| std.debug.print("new variant: {s}\n", .{k});
    try t.expectEqual(known, have.keys.count());
}

test "prompt split settings: the frame differs with every setting that sizes an exchange" {
    const Env = struct {
        var name: []const u8 = "";
        fn get(n: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, n, name)) "1" else null;
        }
    };
    const plain = split.wire(on, &Env.get);
    for ([_][]const u8{ "TF_DSV41_STREAM_RB", "TF_DSV41_POOL_TOKENS", "TF_DSV41_PREFILL_ROWS" }) |n| {
        Env.name = n;
        try t.expect(!std.meta.eql(plain, split.wire(on, &Env.get)));
    }
    Env.name = "";
    try t.expect(!std.meta.eql(plain, split.wire(.{ .router = true }, &Env.get)));
    try t.expectEqual(plain, split.wire(on, &Env.get));
}
