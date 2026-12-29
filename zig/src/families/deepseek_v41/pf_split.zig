//! TF_DSV41_PF_ROUTER_SPLIT and _PF_SEARCH_SPLIT: prompt work both ranks do alike, halved by whole rows.
const std = @import("std");
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const run = @import("run.zig");
const buffers = @import("buffers.zig");
const Arg = calls.Arg;
const E = block.Emitter;

/// stream: the long searches (stream top-k); all: also the short ones, the candidates and the searches inside them.
pub const Search = enum(u8) { off, stream, all };
pub const Settings = struct {
    router: bool = false,
    search: Search = .off,

    pub fn any(s: Settings) bool {
        return s.router or s.search != .off;
    }
};

/// Set once at startup (serve_knobs_apply.zig), after both ranks agreed; outside block.Options, which names sessions.
pub var set: Settings = .{};

pub fn read() !Settings {
    const env = @import("sys").environment;
    return .{
        .router = try env.read(bool, "TF_DSV41_PF_ROUTER_SPLIT", false),
        .search = @fromBackingInt(@intCast(try env.read(u8, "TF_DSV41_PF_SEARCH_SPLIT", 0))),
    };
}

/// What sizes a rank's half beside the prompt itself: ranks that differ here would send exchanges of two sizes.
const decides = [_][:0]const u8{
    "TF_DSV41_PREFILL",     "TF_DSV41_PREFILL_ROWS", "TF_DSV41_PF_4K",      "TF_DSV41_PF_TBO",
    "TF_DSV41_KV_SPLIT",    "TF_DSV41_BIAS_VL",      "TF_DSV41_IMAGES",     "TF_DSV41_INDEX_TP_SHARD",
    "TF_DSV41_POOL_TOKENS", "TF_DSV41_CONTEXT",      "TF_DSV41_PIECE_RUNS", "TF_DSV41_REPLAY_RUNS",
    "TF_DSV41_STREAM_RB",
};

pub fn getenv(name: [:0]const u8) ?[]const u8 {
    return @import("sys").environment.Process.get(.{}, name);
}

/// Include row geometry in the existing TP bootstrap digest.
pub fn wire(s: Settings, get: *const fn ([:0]const u8) ?[]const u8) [2]i64 {
    var h = std.hash.Wyhash.init(0x5046);
    h.update(&.{ @intFromBool(s.router), @backingInt(s.search) });
    for (decides) |name| {
        const v = get(name);
        h.update(if (v == null) "-" else "=");
        h.update(v orelse "");
        h.update("\x00");
    }
    return .{ 0x44535634_50465253, @bitCast(h.final()) };
}

/// Why a configuration computes these rows whole; null: it splits.
pub fn problem(o: block.Options) ?[]const u8 {
    if (o.world != 2) return "it needs exactly two ranks";
    if (o.format != .exl3) return "it needs the EXL3 checkpoint";
    if (o.pool) |p| if (p.split) return "TF_DSV41_KV_SPLIT keeps each rank's keys apart";
    return null;
}

pub fn install(o: block.Options, rank: u32) !void {
    set = try read();
    if (!set.any()) return;
    const log = std.log.scoped(.dsv41);
    if (rank != 0 or @import("builtin").is_test) return;
    if (problem(o)) |why| log.warn("prompt split: no effect, {s}", .{why});
    log.info("prompt split: router {s}, search {t}", .{ if (set.router) "by rows" else "whole", set.search });
}

/// This rank's rows [lo, lo + n) of `rows`; `cut` is rank 1's first row, 0 when the rows are computed whole.
pub const Part = struct { lo: i64, n: i64, cut: i64 };

fn part(e: *const E, rows: i64, least: i64, unit: i64) Part {
    if (rows < least or problem(e.o) != null) return .{ .lo = 0, .n = rows, .cut = 0 };
    // half the rows to the nearest whole unit: both halves keep the kernels' tiles and at least least / 2 rows
    const cut = @divFloor(rows + unit, 2 * unit) * unit;
    return if (e.o.rank == 0) .{ .lo = 0, .n = cut, .cut = cut } else .{ .lo = cut, .n = rows - cut, .cut = cut };
}

/// The router over `rows` rows. 64 rows a half: the same kernel (kernels_ops.route) as over all of them.
pub const router_least: i64 = 128;
pub fn routerPart(e: *const E, rows: i64) Part {
    return if (set.router) part(e, rows, router_least, 32) else .{ .lo = 0, .n = rows, .cut = 0 };
}

/// A search's row block; the caller keeps its key count. Triton compiles counts divisible by 16 apart, hence the unit.
pub fn searchPart(e: *const E, rows: i64, long: bool) Part {
    const on = set.search == .all or (long and set.search == .stream);
    return if (on) part(e, rows, if (long) 64 else 32, 16) else .{ .lo = 0, .n = rows, .cut = 0 };
}

/// Rows of the larger half: what each rank sends.
pub fn most(rows: i64, cut: i64) i64 {
    return @max(cut, rows - cut);
}

/// `whole` (32-bit elements, contiguous rows) complete on both ranks, each having filled its rows on its side of `cut`.
pub fn gather(e: *E, whole: Arg, cut: i64) !void {
    const t = whole.t;
    const got = try e.buf("L.rs.rows", .{}, t.dt, &.{ e.o.world, most(t.shape[0], cut), t.shape[1] });
    try e.glue("pf_gather_rows", &.{ whole, got, .{ .i = cut } });
}

/// Both ranks' messages: `send` [half, ...] of any layout, all of it to `got` [world, half, ...].
pub fn swap(e: *E, send: Arg, got: Arg) !void {
    try e.glue("pf_gather", &.{ send, got });
}

fn numel(t: calls.Tensor) usize {
    var n: usize = 1;
    for (t.shape) |x| n *= @intCast(x);
    return n;
}

/// The runner's side of `gather` and `swap`; false: not one of them.
pub fn glue(comm: anytype, r: *run.Runner, c: *const calls.Call, step: []const u8) !bool {
    const swaps = std.mem.eql(u8, step, "pf_gather");
    if (!swaps and !std.mem.eql(u8, step, "pf_gather_rows")) return false;
    const x = c.args;
    if (comm.world() != 2 or x.len != @as(usize, if (swaps) 2 else 3)) return error.BadGlue;
    const a = x[0].arg.t;
    const b = x[1].arg.t;
    if (buffers.dtSize(a.dt) != 4 or buffers.dtSize(b.dt) != 4) return error.BadGlue;
    const from = try r.tensorAddr(a);
    const to = try r.tensorAddr(b);
    if (swaps) {
        if (numel(b) != 2 * numel(a)) return error.BadGlue;
        try comm.allGather(from, to, numel(a), .f32, r.stream.handle); // the bits only
        return true;
    }
    const p = try plan(a, b, x[2].arg.i, comm.rank());
    try comm.allGather(from + p.send, to, p.count, .f32, r.stream.handle);
    try r.d.check(r.d.api.cuMemcpyDtoDAsync_v2(from + p.put, to + p.take, p.bytes, r.stream.handle), "cuMemcpyDtoDAsync");
    return true;
}

/// Byte offsets of one `gather`: what a rank sends, and where the other rank's rows lie and go.
const Copy = struct { send: u64, count: usize, take: u64, put: u64, bytes: usize };

/// Each rank sends as many rows as the larger half, from its own end; the few that are not its own are never read.
fn plan(whole: calls.Tensor, got: calls.Tensor, cut_: i64, rank: usize) !Copy {
    if (whole.shape.len != 2 or got.shape.len != 3 or whole.stride[0] != whole.shape[1]) return error.BadGlue;
    const rows: u64 = @intCast(whole.shape[0]);
    const cols: u64 = @intCast(whole.shape[1]);
    if (cut_ <= 0 or cut_ >= whole.shape[0] or rank > 1) return error.BadGlue;
    const cut: u64 = @intCast(cut_);
    const send = @max(cut, rows - cut);
    if (got.shape[0] != 2 or got.shape[1] != whole.shape[0] - @as(i64, @intCast(rows - send)) or got.shape[2] != whole.shape[1]) return error.BadGlue;
    const row = 4 * cols;
    if (rank == 0) return .{ .send = 0, .count = send * cols, .take = (send + cut - (rows - send)) * row, .put = cut * row, .bytes = (rows - cut) * row };
    return .{ .send = (rows - send) * row, .count = send * cols, .take = 0, .put = 0, .bytes = cut * row };
}

/// `f` as the splits leave it, then with every row whole: segments too short to split use the whole programs' roles.
pub fn planBoth(comptime f: anytype, args: anytype) !void {
    try @call(.auto, f, args);
    if (!set.any()) return;
    const now = set;
    set = .{};
    defer set = now;
    try @call(.auto, f, args);
}

test {
    _ = @import("pf_split_test.zig");
}

test "a gather's copies put every row of the other rank in place, for every row count and cut" {
    const t = std.testing;
    const cols = 3;
    for (2..70) |rows| for (1..rows) |cut| {
        const most_: usize = @max(cut, rows - cut);
        var mem: [2][70 * cols]u32 = undefined;
        // each rank holds its own rows; the others hold what an earlier segment left
        for (&mem, 0..) |*m, rank| for (m[0 .. rows * cols], 0..) |*v, i| {
            const own = (i / cols < cut) == (rank == 0);
            v.* = if (own) @intCast(i) else 0xdead0000;
        };
        const whole: calls.Tensor = .{ .role = .{ .buf = "a" }, .dt = .i32, .shape = &.{ @intCast(rows), cols }, .stride = &.{ cols, 1 } };
        const got: calls.Tensor = .{ .role = .{ .buf = "b" }, .dt = .i32, .shape = &.{ 2, @intCast(most_), cols }, .stride = &.{ @intCast(most_ * cols), cols, 1 } };
        var wire_: [2 * 70 * cols]u32 = undefined;
        const p = [2]Copy{ try plan(whole, got, @intCast(cut), 0), try plan(whole, got, @intCast(cut), 1) };
        for (p, 0..) |q, rank| @memcpy(wire_[rank * q.count ..][0..q.count], mem[rank][q.send / 4 ..][0..q.count]);
        for (p, 0..) |q, rank| @memcpy(mem[rank][q.put / 4 ..][0 .. q.bytes / 4], wire_[q.take / 4 ..][0 .. q.bytes / 4]);
        for (&mem) |*m| for (m[0 .. rows * cols], 0..) |v, i| try t.expectEqual(@as(u32, @intCast(i)), v);
    };
}
