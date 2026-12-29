//! What a row window's peers can change in its program: the row bucket and the context bucket (#8506).

const std = @import("std");
const testing = std.testing;
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const check = @import("calls_check.zig");
const graphs = @import("graphs.zig");
const rowtab = @import("rowtab.zig");
const rowmode = @import("rowmode.zig");
const Config = @import("config.zig").Config;

const S: u32 = 4;
const rmax: u32 = 16;
const limit: i64 = 1 << 20;
const attn_call = "tf_dsv41_attn_cuda_v1.attn";
const router_call = "tf_dsv41_router_gemv_v2.route";
const topk_calls = [_][]const u8{ "tf_dsv41_attn_cuda_v1.topk", "tf_dsv41_topk_b_v1.topk" };
const score_calls = [_][]const u8{ "_scores", "_scores_b" };

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    return w;
}

/// The served row window's options (rows_test.zig's: R1, expert top-p, a 64 MiB index budget, one slot's pool).
fn served(r1: bool) block.Options {
    var o: block.Options = .{ .limit = limit, .r1 = r1, .expert_topp = if (r1) 0.85 else null, .index_budget = 64 << 20, .rows = true, .rope_rows = limit + 2048 };
    const pages = @divExact(limit, block.Pool.page);
    o.pool = .{ .comp_pages = pages + 1, .ik_pages = pages + 1, .pts = pages };
    return o;
}

/// The window's end position: bucket R's start at the context bucket of a window ending at `last`, plus R.
fn windowEnd(R: u32, last: u64) i64 {
    const s: graphs.Settings = .{};
    return graphs.emitStart(R, graphs.bucketOf(last, s.bucket, s.grow), s, @intCast(limit)) + R;
}

/// Batch.program's calls for `layers` at bucket R and the context bucket of a window ending at `last`.
fn programLayers(a: std.mem.Allocator, w: *const block.Widths, o: block.Options, layers: []const u32, R: u32, last: u64, head: bool) ![]const calls.Call {
    const cfg: Config = .{};
    const one = try block.emit(a, &cfg, w, o, layers, R, windowEnd(R, last) - R, head);
    return rowmode.transform(a, one, R, .{ .slots = S, .rmax = rmax, .pts = o.pool.?.pts });
}

/// Batch.program's calls for bucket R at the context bucket of a window ending at `last`.
fn program(a: std.mem.Allocator, w: *const block.Widths, o: block.Options, R: u32, last: u64) ![]const calls.Call {
    var backbone: [40]u32 = undefined;
    for (&backbone, 0..) |*l, i| l.* = @intCast(i);
    return programLayers(a, w, o, &backbone, R, last, true);
}

/// Where a number sits: a grid component, a plain integer argument, or a tensor's shape, stride or offset.
const Place = enum { grid, int, shape, stride, offset };

/// A number with its place, its top-level argument (grid: none) and its order among that argument's numbers.
const Num = struct { v: i64, place: Place, arg: u32 = none, at: u32 = 0 };
const none = std.math.maxInt(u32);

/// One piece of a call: a number, or anything else by its bytes.
const Atom = union(enum) { num: Num, text: []const u8, tag: u64, float: f64 };

const Flat = struct {
    out: std.ArrayList(Atom) = .empty,
    a: std.mem.Allocator,
    top: u32 = none,
    at: u32 = 0,

    fn put(f: *Flat, x: Atom) !void {
        try f.out.append(f.a, x);
    }

    fn num(f: *Flat, v: i64, place: Place) !void {
        try f.put(.{ .num = .{ .v = v, .place = place, .arg = f.top, .at = f.at } });
        f.at += 1;
    }

    fn role(f: *Flat, r: calls.Role) !void {
        try f.put(.{ .tag = @backingInt(std.meta.activeTag(r)) });
        switch (r) {
            .weight, .buf => |x| try f.put(.{ .text = x }),
            .empty => {},
        }
    }

    fn arg(f: *Flat, x: calls.Arg) !void {
        try f.put(.{ .tag = 100 + @as(u64, @backingInt(std.meta.activeTag(x))) });
        switch (x) {
            .i => |v| try f.num(v, .int),
            .f => |v| try f.put(.{ .float = v }),
            .b => |v| try f.put(.{ .tag = @intFromBool(v) }),
            .none => {},
            .list => |xs| {
                try f.put(.{ .tag = 200 + xs.len });
                for (xs) |y| try f.arg(y);
            },
            .t, .opaque_table => |t| {
                try f.role(t.role);
                try f.put(.{ .tag = 300 + @as(u64, @backingInt(t.dt)) });
                try f.put(.{ .tag = 400 + t.shape.len * 10 + t.stride.len });
                for (t.shape) |d| try f.num(d, .shape);
                for (t.stride) |d| try f.num(d, .stride);
                try f.num(t.offset, .offset);
            },
        }
    }
};

/// A call as its atoms: kernel, flags, grid, then every argument (each with its name).
fn flat(a: std.mem.Allocator, c: calls.Call) ![]const Atom {
    var f: Flat = .{ .a = a };
    try f.put(.{ .text = c.name });
    const flags = [_]bool{ c.triton, c.glue, c.side, c.fork, c.join, c.defer_side, c.defer_join };
    for (flags, 0..) |x, i| try f.put(.{ .tag = 500 + 2 * i + @intFromBool(x) });
    try f.put(.{ .tag = 600 + @as(u64, @backingInt(c.begin)) });
    try f.put(.{ .tag = 700 + @as(u64, c.mark) * 256 + c.wait });
    for (c.grid) |g| try f.num(g, .grid);
    for (c.args, 0..) |x, i| {
        f.top = @intCast(i);
        f.at = 0;
        try f.put(.{ .text = x.name });
        try f.arg(x.arg);
    }
    return f.out.items;
}

fn atomEql(x: Atom, y: Atom) bool {
    if (std.meta.activeTag(x) != std.meta.activeTag(y)) return false;
    return switch (x) {
        .num => |n| n.v == y.num.v and n.place == y.num.place and n.arg == y.num.arg and n.at == y.num.at,
        .text => |t| std.mem.eql(u8, t, y.text),
        .tag => |t| t == y.tag,
        .float => |f| @as(u64, @bitCast(f)) == @as(u64, @bitCast(y.float)),
    };
}

fn isAny(name: []const u8, set: []const []const u8) bool {
    for (set) |s| if (std.mem.eql(u8, s, name)) return true;
    return false;
}

fn same(vals: []const i64) bool {
    for (vals) |v| if (v != vals[0]) return false;
    return true;
}

/// Each value is the first (R = 1) one times its bucket's row count.
fn rowMultiple(vals: []const i64, rs: []const u32) bool {
    for (vals, rs) |v, r| if (v != vals[0] * @as(i64, r)) return false;
    return true;
}

/// A grid or integer number a peer's rows scale, by call, place and argument (`every`: that place in each record).
const RowField = struct { call: []const u8, place: Place, arg: u32 = none, at: u32 = 0, every: u32 = 0, optional: bool = false };

/// Every grid or integer field that may follow the rows; any other must keep its R = 1 value at every bucket.
const row_fields = [_]RowField{
    .{ .call = "_fuse_dec", .place = .grid }, // grid x: a program a row
    .{ .call = "_index_k", .place = .grid },
    .{ .call = "_kv_store", .place = .grid },
    .{ .call = "_plain", .place = .grid },
    .{ .call = "glue.plain_linear", .place = .int, .arg = 3, .optional = true }, // M
    .{ .call = "_pool_norm", .place = .grid },
    .{ .call = "_rms", .place = .grid },
    .{ .call = "_rms2", .place = .grid },
    .{ .call = "_rope", .place = .grid },
    .{ .call = "_scores", .place = .grid },
    .{ .call = "_pool_norm", .place = .int, .arg = 5 }, // n
    .{ .call = "_site", .place = .int, .arg = 4 }, // g_rank: n x D
    .{ .call = "_site", .place = .int, .arg = 13 }, // R
    .{ .call = "tensorfold_exl3_experts_v1.group", .place = .int, .arg = 4, .optional = true }, // n (unfolded)
    .{ .call = "tensorfold_exl3_experts_v1.rot_in", .place = .int, .arg = 7 }, // n
    .{ .call = "tensorfold_exl3_experts_v1.gateup_epilogue", .place = .int, .arg = 6 }, // n
    .{ .call = "tensorfold_exl3_experts_v1.gateup_epilogue", .place = .int, .arg = 7 }, // P: n x slots
    .{ .call = "tensorfold_exl3_experts_v1.down_combine", .place = .int, .arg = 6 }, // n
    .{ .call = "tensorfold_exl3_experts_v1.down_combine", .place = .int, .arg = 7 }, // P
    .{ .call = "tf_dsv41_x3ld_v1.grouped", .place = .int, .arg = 13 }, // P
    .{ .call = "tensorfold_exl3_experts_v1.grouped", .place = .int, .arg = 13 }, // P
    .{ .call = "tf_dsv41_attn_cuda_v1.topk", .place = .int, .arg = 20 }, // n
    .{ .call = "tf_dsv41_mhc_cuda_v1.coef", .place = .int, .arg = 6 }, // n
    .{ .call = "tf_dsv41_mhc_cuda_v1.run", .place = .int, .arg = 18 }, // n
    .{ .call = "tf_dsv41_x3seg_v3.rot_in", .place = .int, .arg = 3, .every = 1 }, // each segment's xh offset
    .{ .call = "tf_dsv41_dense3_v1.linear", .place = .int, .arg = 6, .at = 6, .every = 11 }, // xh offset
    .{ .call = "tf_dsv41_dense3_v1.linear", .place = .int, .arg = 6, .at = 7, .every = 11 }, // z offset
};

fn rowField(name: []const u8, n: Num) ?usize {
    for (row_fields, 0..) |f, i| {
        if (!std.mem.eql(u8, f.call, name) or f.place != n.place or f.arg != n.arg) continue;
        if (if (f.every == 0) n.at == f.at else n.at % f.every == f.at) return i;
    }
    return null;
}

/// The two row-count choices; each is one argument of one call and must meet its kernel's contract.
const Allowed = enum { attn_split, router_tile };

const Allowance = struct { kind: Allowed, call: []const u8, arg: u32 };

const allowances = [_]Allowance{
    .{ .kind = .attn_split, .call = attn_call, .arg = 23 }, // R1's split, after attn's 23 arguments
    .{ .kind = .router_tile, .call = router_call, .arg = 10 }, // router_gemv's rt; its nw (arg 11) is fixed
};

fn allowanceOf(name: []const u8, n: Num) ?Allowed {
    if (n.place != .int) return null;
    for (allowances) |x| if (x.arg == n.arg and std.mem.eql(u8, x.call, name)) return x.kind;
    return null;
}

/// attn_split.cuh: a cluster of P = 4 CTAs a chunk up to 2 rows, else 1; router_gemv.cu: rt rows a tile in 1..16.
fn want(kind: Allowed, R: u32) i64 {
    return switch (kind) {
        .attn_split => if (R <= 2) 4 else 1,
        .router_tile => std.math.ceilPowerOfTwo(u32, R) catch unreachable,
    };
}

/// Every bucket's k-th call: each number fixed, a row multiple in a size or row field, or an allowance's contract.
fn sameOverRows(a: std.mem.Allocator, progs: []const []const calls.Call, rs: []const u32, k: usize, used: *[2]bool, hits: *[row_fields.len]bool) !void {
    const n = progs.len;
    var atoms: [rowtab.buckets.len][]const Atom = undefined;
    for (progs, atoms[0..n]) |p, *x| x.* = try flat(a, p[k]);
    const name = progs[0][k].name;
    for (atoms[1..n]) |x| if (x.len != atoms[0].len) return error.RowAtoms;
    var vals: [rowtab.buckets.len]i64 = undefined;
    for (atoms[0], 0..) |x0, j| {
        if (x0 != .num) {
            for (atoms[1..n]) |x| if (!atomEql(x0, x[j])) return error.RowCall;
            continue;
        }
        for (atoms[0..n], vals[0..n]) |x, *v| {
            const m = if (x[j] == .num) x[j].num else return error.RowKind;
            if (m.place != x0.num.place or m.arg != x0.num.arg or m.at != x0.num.at) return error.RowKind;
            v.* = m.v;
        }
        if (same(vals[0..n])) continue;
        if (allowanceOf(name, x0.num)) |kind| {
            for (vals[0..n], rs) |v, r| if (v != want(kind, r)) return error.RowAllowance;
            used[@backingInt(kind)] = true;
            continue;
        }
        if (!rowMultiple(vals[0..n], rs)) return error.RowControl;
        switch (x0.num.place) {
            .shape, .stride, .offset => {},
            .grid, .int => hits[rowField(name, x0.num) orelse return error.RowControl] = true,
        }
    }
}

/// The row buckets up to rmax (rs[0] = 1).
fn rowBuckets(rs: *[rowtab.buckets.len]u32) []const u32 {
    var nr: usize = 0;
    for (rowtab.buckets) |R| if (R <= rmax) {
        rs[nr] = R;
        nr += 1;
    };
    return rs[0..nr];
}

/// Programs over the row buckets `rs` at one context.
fn rowPrograms(a: std.mem.Allocator, w: *const block.Widths, r1: bool, rs: []const u32, last: u64, progs: [][]const calls.Call) !void {
    for (rs, progs) |R, *p| p.* = try program(a, w, served(r1), R, last);
    for (progs[1..]) |p| if (p.len != progs[0].len) return error.RowCalls;
}

fn checkRows(a: std.mem.Allocator, progs: []const []const calls.Call, rs: []const u32, used: *[2]bool, hits: *[row_fields.len]bool) !void {
    for (0..progs[0].len) |k| try sameOverRows(a, progs, rs, k, used, hits);
}

test "row mode: a peer's rows change a window's program only in row sizes, the attention split and the router's row tile" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    var rb: [rowtab.buckets.len]u32 = undefined;
    const rs = rowBuckets(&rb);
    try testing.expectEqual(@as(u32, 1), rs[0]);
    var progs: [rowtab.buckets.len][]const calls.Call = undefined;
    var hits: [row_fields.len]bool = @splat(false);
    for ([_]bool{ true, false }) |r1| for ([_]u64{ 1000, 3000, 9000 }) |last| {
        try rowPrograms(a, &w, r1, rs, last, progs[0..rs.len]);
        var used: [2]bool = @splat(false);
        try checkRows(a, progs[0..rs.len], rs, &used, &hits);
        // R1 is what puts the split in the attention call; the router's tile follows the rows either way
        try testing.expect(used[@backingInt(Allowed.attn_split)] == r1 and used[@backingInt(Allowed.router_tile)]);
    };
    // Mixed k2<=16 MTP layer routes to tensorfold_exl3_experts_v1.grouped and must also scale P with rows.
    var wide_w = try widths(a);
    try wide_w.experts.put(a, 40, .{ .{ 8, 16 }, .{ 8, 16 } });
    for (rs, progs[0..rs.len]) |R, *p| p.* = try programLayers(a, &wide_w, served(false), &.{40}, R, 1000, false);
    for (progs[1..rs.len]) |p| if (p.len != progs[0].len) return error.RowCalls;
    var wide_used: [2]bool = @splat(false);
    try checkRows(a, progs[0..rs.len], rs, &wide_used, &hits);
    try testing.expect(wide_used[@backingInt(Allowed.router_tile)]);
    for (hits, row_fields) |h, f| if (!h and !f.optional) {
        std.debug.print("row field {s} {t} arg {d} never scales\n", .{ f.call, f.place, f.arg });
        return error.TestUnexpectedResult;
    };
}

/// `p` with argument `i` of its call `k` replaced by `x` (the rest shared).
fn withArg(a: std.mem.Allocator, p: []const calls.Call, k: usize, i: usize, x: calls.Arg) ![]const calls.Call {
    const q = try a.dupe(calls.Call, p);
    const args = try a.dupe(calls.Named, p[k].args);
    args[i].arg = x;
    q[k].args = args;
    return q;
}

fn callIndex(p: []const calls.Call, name: []const u8) ?usize {
    for (p, 0..) |c, k| if (std.mem.eql(u8, c.name, name)) return k;
    return null;
}

test "row mode: router warps or a router tile that follow the rows outside the contract are refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    var rb: [rowtab.buckets.len]u32 = undefined;
    const rs = rowBuckets(&rb);
    var progs: [rowtab.buckets.len][]const calls.Call = undefined;
    try rowPrograms(a, &w, false, rs, 1000, progs[0..rs.len]);
    const k = callIndex(progs[0], router_call).?;
    // warps of rc[1] * n (2R, a row multiple) or n, and a tile of n rather than its next power of 2
    const plants = [_]struct { arg: usize, scale: i64, err: anyerror }{
        .{ .arg = 11, .scale = 2, .err = error.RowControl },
        .{ .arg = 11, .scale = 1, .err = error.RowControl },
        .{ .arg = 10, .scale = 1, .err = error.RowAllowance },
    };
    for (plants) |pl| {
        var bad: [rowtab.buckets.len][]const calls.Call = undefined;
        for (progs[0..rs.len], bad[0..rs.len], rs) |p, *q, R| q.* = try withArg(a, p, k, pl.arg, .{ .i = pl.scale * R });
        var used: [2]bool = @splat(false);
        var hits: [row_fields.len]bool = @splat(false);
        try testing.expectError(pl.err, checkRows(a, bad[0..rs.len], rs, &used, &hits));
    }
    var used: [2]bool = @splat(false);
    var hits: [row_fields.len]bool = @splat(false);
    try checkRows(a, progs[0..rs.len], rs, &used, &hits);
    try testing.expect(used[@backingInt(Allowed.router_tile)]);
}

/// topk_cuda.cu's launch plan for `nk` entries: (cluster CTAs <= 8, odd entries a thread) over 512 threads a CTA.
fn topkPlan(nk: i64, cl_in: ?i64) [2]i64 {
    const cl = cl_in orelse std.math.clamp(std.math.divCeil(i64, nk, 4096) catch unreachable, 1, 8);
    const ept = @max(1, std.math.divCeil(i64, nk, cl * 512) catch unreachable);
    return .{ cl, ept | 1 };
}

/// A selection number that follows the key count: where it sits and what it holds at a window's end.
const Keyed = struct { arg: u32, place: Place, at: u32, v: i64 };

const Selection = struct { nk: i64, dense: bool, fields: []const Keyed };

fn named(c: calls.Call, name: []const u8) !u32 {
    for (c.args, 0..) |x, i| if (std.mem.eql(u8, x.name, name)) return @intCast(i);
    return error.KeyCount;
}

fn intAt(c: calls.Call, i: u32) !i64 {
    return if (i < c.args.len and c.args[i].arg == .i) c.args[i].arg.i else error.KeyCount;
}

/// An [n, nk] score tensor's key-count numbers: shape[1] and stride[0].
fn scoreTensor(out: *std.ArrayList(Keyed), a: std.mem.Allocator, arg: u32, nk: i64) !void {
    try out.appendSlice(a, &.{ .{ .arg = arg, .place = .shape, .at = 1, .v = nk }, .{ .arg = arg, .place = .stride, .at = 2, .v = nk } });
}

/// Key-count fields of selection call `c` at window end `end`: end / RATIO keys, or Reindex's fixed gathered ones.
fn selection(a: std.mem.Allocator, c: calls.Call, end: i64) !?Selection {
    const cfg: Config = .{};
    const gathered: i64 = @as(i64, cfg.candidate_blocks) * cfg.candidate_block_size;
    var out: std.ArrayList(Keyed) = .empty;
    if (isAny(c.name, &score_calls)) {
        const g = c.args[try named(c, "GATHER")].arg;
        const dense = !(g == .b and g.b);
        const nk = if (dense) @divFloor(end, try intAt(c, try named(c, "RATIO"))) else gathered;
        try out.append(a, .{ .arg = none, .place = .grid, .at = 1, .v = std.math.divCeil(i64, nk, 64) catch unreachable });
        try scoreTensor(&out, a, try named(c, "OUT"), nk);
        if (dense) try scoreTensor(&out, a, try named(c, "KEYS"), nk);
        if (dense) try out.append(a, .{ .arg = try named(c, "k_stride"), .place = .int, .at = 0, .v = nk });
        for ([_][]const u8{ "NK", "o_stride" }) |f| try out.append(a, .{ .arg = try named(c, f), .place = .int, .at = 0, .v = nk });
        return .{ .nk = nk, .dense = dense, .fields = out.items };
    }
    if (!isAny(c.name, &topk_calls)) return null;
    // two 8-word jobs [scores, cand, out, cnt, nk, K, mode, ept], then [jobs, pos, ratio, cbs, rows, cluster]
    const dense = try intAt(c, 6) != 3;
    const nk = if (dense) @divFloor(end, try intAt(c, 18)) else gathered;
    const pl = topkPlan(nk, null);
    try scoreTensor(&out, a, 0, nk);
    try scoreTensor(&out, a, 8, nk);
    const blocks = try intAt(c, 16) == 2;
    const nb = if (blocks) std.math.divCeil(i64, nk, try intAt(c, 19)) catch unreachable else nk;
    try out.appendSlice(a, &.{
        .{ .arg = 4, .place = .int, .at = 0, .v = nk },
        .{ .arg = 7, .place = .int, .at = 0, .v = pl[1] },
        .{ .arg = 12, .place = .int, .at = 0, .v = nb },
        .{ .arg = 15, .place = .int, .at = 0, .v = topkPlan(nb, pl[0])[1] },
        .{ .arg = 21, .place = .int, .at = 0, .v = pl[0] },
    });
    return .{ .nk = nk, .dense = dense, .fields = out.items };
}

fn keyedAt(fs: []const Keyed, n: Num) ?usize {
    for (fs, 0..) |f, i| if (f.arg == n.arg and f.place == n.place and f.at == n.at) return i;
    return null;
}

const Moves = struct { dense: usize = 0, moved: usize = 0 };

/// Two contexts' programs: every number alike but selection key-count fields, each at its end's expected value.
fn sameOverContext(a: std.mem.Allocator, near: []const calls.Call, far: []const calls.Call, end_near: i64, end_far: i64) !Moves {
    if (near.len != far.len) return error.ContextCalls;
    var m: Moves = .{};
    for (near, far) |x, y| {
        const p = try flat(a, x);
        const q = try flat(a, y);
        if (p.len != q.len) return error.ContextChange;
        const sn = try selection(a, x, end_near);
        const sf = if (sn != null) try selection(a, y, end_far) else null;
        const fn_: []const Keyed = if (sn) |s| s.fields else &.{};
        const ff: []const Keyed = if (sf) |s| s.fields else &.{};
        if (fn_.len != ff.len) return error.ContextChange;
        var found: usize = 0;
        var off = false;
        for (p, q) |u, v| {
            const i = if (u == .num and v == .num) keyedAt(fn_, u.num) else null;
            const j = if (i != null) keyedAt(ff, v.num) else null;
            if (i == null or j == null or i != j) {
                if (!atomEql(u, v)) return error.ContextChange;
                continue;
            }
            off = off or u.num.v != fn_[i.?].v or v.num.v != ff[j.?].v;
            found += 1;
        }
        // a fixed field's change wins over a count it skews; every key-count field must be found in the call
        if (off or found != fn_.len) return error.KeyCount;
        const s = sn orelse continue;
        if (!s.dense) continue;
        m.dense += 1;
        if (s.nk != sf.?.nk) m.moved += 1;
    }
    return m;
}

const near_last: u64 = 1000;

test "row mode: a peer's later position changes a window's program only in the index selection's key count" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    for ([_]bool{ true, false }) |r1| for ([_]u32{ 1, 3, 8, 16 }) |R| {
        const near = try program(a, &w, served(r1), R, near_last);
        for ([_]u64{ 3000, 5000, 9000, 40_000 }) |last| {
            const far = try program(a, &w, served(r1), R, last);
            const m = try sameOverContext(a, near, far, windowEnd(R, near_last), windowEnd(R, last));
            // each dense selection scores a later bucket's more keys; Reindex's gathered count stays
            try testing.expect(m.dense > 0 and m.moved == m.dense);
        }
    };
}

test "row mode: a selection change beyond its key count, or a key count off its context, is refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const R: u32 = 3;
    const near = try program(a, &w, served(true), R, near_last);
    const far = try program(a, &w, served(true), R, 9000);
    const en = windowEnd(R, near_last);
    const ef = windowEnd(R, 9000);
    _ = try sameOverContext(a, near, far, en, ef);
    const ks = callIndex(far, "_scores").?;
    const kt = callIndex(far, topk_calls[0]) orelse callIndex(far, topk_calls[1]).?;
    const scale = try named(far[ks], "SCALE");
    const sc = far[ks].args[scale].arg.f;
    const nk = (try selection(a, far[ks], ef)).?.nk;
    const near_nk = (try selection(a, near[ks], en)).?.nk;
    try testing.expect(nk != near_nk);
    const plants = [_]struct { k: usize, arg: u32, x: calls.Arg, err: anyerror }{
        .{ .k = ks, .arg = scale, .x = .{ .f = sc * 2 }, .err = error.ContextChange }, // a scale by context
        .{ .k = ks, .arg = try named(far[ks], "RATIO"), .x = .{ .i = 2 * try intAt(far[ks], try named(far[ks], "RATIO")) }, .err = error.ContextChange },
        .{ .k = ks, .arg = try named(far[ks], "NK"), .x = .{ .i = near_nk }, .err = error.KeyCount }, // no move
        .{ .k = ks, .arg = try named(far[ks], "o_stride"), .x = .{ .i = nk + 1 }, .err = error.KeyCount },
        .{ .k = kt, .arg = 5, .x = .{ .i = 2 * try intAt(far[kt], 5) }, .err = error.ContextChange }, // top-k's K
        .{ .k = kt, .arg = 6, .x = .{ .i = 2 }, .err = error.ContextChange }, // top-k's dense mode
        .{ .k = kt, .arg = 7, .x = .{ .i = try intAt(far[kt], 7) + 2 }, .err = error.KeyCount }, // off plan
    };
    for (plants) |pl| try testing.expectError(pl.err, sameOverContext(a, near, try withArg(a, far, pl.k, pl.arg, pl.x), en, ef));
}

test "row mode: batch.rowOptions pins attention split and router tile across every row bucket (#8506)" {
    const batch = @import("batch.zig");
    const fwd = @import("forward.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    var rb: [rowtab.buckets.len]u32 = undefined;
    const rs = rowBuckets(&rb);
    var progs: [rowtab.buckets.len][]const calls.Call = undefined;
    for ([_]bool{ true, false }) |r1| {
        var f: fwd.Forward = undefined;
        f.opts = served(r1);
        f.opts.rows = false;
        f.opts.mhc_pf_rows = 8;
        const o = batch.rowOptions(&f);
        try testing.expect(o.rows and o.batch_invariant and o.mhc_pf_rows == 0);
        for (rs, progs[0..rs.len]) |R, *p| p.* = try program(a, &w, o, R, 1000);
        var used: [2]bool = @splat(false);
        var hits: [row_fields.len]bool = @splat(false);
        try checkRows(a, progs[0..rs.len], rs, &used, &hits);
        // Zero peer-dependent attention-split or router-tile switches across buckets 1..16.
        try testing.expect(!used[@backingInt(Allowed.attn_split)]);
        try testing.expect(!used[@backingInt(Allowed.router_tile)]);
        try testing.expect(hits[rowField("tensorfold_exl3_experts_v1.group", .{ .v = 1, .place = .int, .arg = 4 }).?]);
        for (progs[0..rs.len]) |cs| for (cs) |c| {
            if (r1 and std.mem.eql(u8, c.name, attn_call)) try testing.expectEqual(@as(i64, 1), c.args[23].arg.i);
            if (std.mem.eql(u8, c.name, router_call)) {
                try testing.expectEqual(@as(i64, 1), c.args[10].arg.i);
                try testing.expectEqual(@as(i64, 2), c.args[11].arg.i);
                try testing.expectEqual(@as(i64, 0), c.args[12].arg.i);
                try testing.expectEqual(false, c.args[19].arg.b);
            }
        };
    }
}

test "row mode: bounded candidate scoring covers the last peer and retains the original table stride" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    var o = served(true);
    o.index_bound = true;
    for ([_]u64{ 1000, 3000, 5000, 9000, 40_000 }) |last| {
        const cs = try program(a, &w, o, 8, last);
        const end = windowEnd(8, last);
        const expected = @min(16384, @divFloor(end + 63, 64) * 64);
        var found = false;
        for (cs) |c| {
            if (!isAny(c.name, &score_calls)) continue;
            const g = c.args[try named(c, "GATHER")].arg;
            if (g != .b or !g.b) continue;
            try testing.expectEqual(expected, try intAt(c, try named(c, "NK")));
            try testing.expectEqual(2048, try intAt(c, try named(c, "k_stride")));
            found = true;
        }
        try testing.expect(found);
    }
}
