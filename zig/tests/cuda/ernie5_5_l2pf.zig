//! `ernie5_5-l2pf`: TF_ERNIE55_L2PF's table installed on a split model, its launches logged, off and on byte-equal.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");
const lg = @import("ernie5_5_l2pf_log.zig");

const l2pf = ernie.l2pf;
const abi = cuda.abi;
const Model = ernie.model.Model;
const Batch = ernie.batch;
const body_rows = Batch.width * Batch.max_windows;
/// Prompt chunks of 16 rows, so heads() is 8: 20 whole chunks (no prefetch), then a final cut of 5 (prefetch).
const rows = 16;
const prompt_len = 20 * rows + 5;
const positions = 1024;
const steps = 4;

fn fail(comptime fmt: []const u8, args: anytype) check.Failed {
    std.debug.print("FAIL " ++ fmt ++ "\n", args);
    return error.TestFailed;
}

fn h(x: anytype) usize {
    return if (x) |p| @intFromPtr(p) else 0;
}

/// The prefetch's driver: the real one, with launches, event records and stream waits logged before they run.
const Log = struct {
    var real: abi.Api = undefined;
    var ops: [1 << 15]lg.Op = undefined;
    var n: usize = 0;
    var over = false;

    fn put(op: lg.Op) void {
        if (n == ops.len) {
            over = true;
            return;
        }
        ops[n] = op;
        n += 1;
    }

    fn launch(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, s: abi.Stream, params: ?[*]?*anyopaque, extra: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const p = params.?; // l2pf.fork's arguments: the site's first table row, then its row count
        const first = @as(*const u64, @ptrCast(@alignCast(p[0].?))).*;
        const count = @as(*const c_int, @ptrCast(@alignCast(p[1].?))).*;
        put(.{ .launch = .{ .stream = h(s), .table = first, .rows = @intCast(count) } });
        return real.cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shared, s, params, extra);
    }

    fn record(e: abi.Event, s: abi.Stream) callconv(.c) abi.Result {
        put(.{ .record = .{ .event = h(e), .stream = h(s) } });
        return real.cuEventRecord(e, s);
    }

    fn wait(s: abi.Stream, e: abi.Event, flags: c_uint) callconv(.c) abi.Result {
        put(.{ .wait = .{ .stream = h(s), .event = h(e) } });
        return real.cuStreamWaitEvent(s, e, flags);
    }

    fn driver(d: *const cuda.Driver) cuda.Driver {
        real = d.api;
        var x = d.*;
        x.api.cuLaunchKernel = launch;
        x.api.cuEventRecord = record;
        x.api.cuStreamWaitEvent = wait;
        return x;
    }

    fn clear() void {
        n = 0;
    }
};

/// A run's logits (every read, in order), its stream's state bytes after it, and each forward call's prefetch gate.
const Run = struct { logits: std.ArrayList(f32) = .empty, state: []u8 = &.{}, eligible: [64]bool = undefined, calls: usize = 0 };

/// Before each forward call of `n` rows: its boundary in the log and its gate, so `lg.run` checks the call on its own.
fn note(r: *Run, m: *const Model, n: usize) void {
    Log.put(.call);
    r.eligible[r.calls] = l2pf.rowsPrefetch(n, m.heads());
    r.calls += 1;
}

/// The logits of `count` rows appended; with a table, its side stream idle once main is (the join waited for it).
fn read(a: std.mem.Allocator, r: *Run, m: *Model, count: usize) !void {
    const v: usize = m.w.config.vocab;
    const out = try r.logits.addManyAsSlice(a, count * v);
    try m.readLogits(out);
    if (m.l2) |*p| try check.expect(try p.side.done() and try p.join_ev.done(), "ernie5_5-l2pf: the side stream still runs after main's call", .{});
}

fn argmax(xs: []const f32) u32 {
    var best: usize = 0;
    for (xs, 0..) |x, i| if (x > xs[best]) {
        best = i;
    };
    return @intCast(best);
}

/// The prompt a chunk per call (a feed of at most `rows` ids is one), a verify window, a 9-row call, greedy steps.
fn sequence(a: std.mem.Allocator, m: *Model, prompt: []const u32, window: []const u32) !Run {
    var r: Run = .{};
    var st = try m.open();
    defer m.close(&st);
    for (st.buffers.items) |b| try b.fill8(0, m.s.handle); // unwritten rows compare too
    var at: usize = 0;
    while (at < prompt.len) : (at += rows) {
        const part = prompt[at..@min(at + rows, prompt.len)];
        note(&r, m, part.len);
        try m.feed(&st, part);
    }
    try read(a, &r, m, 1);
    note(&r, m, window.len);
    try m.feedWindow(&st, window);
    try read(a, &r, m, window.len);
    try m.rewind(&st, st.len - window.len);
    note(&r, m, m.heads() + 1);
    try m.feed(&st, prompt[0 .. m.heads() + 1]);
    try read(a, &r, m, 1);
    for (0..steps) |_| {
        const v: usize = m.w.config.vocab;
        note(&r, m, 1);
        try m.feed(&st, &.{argmax(r.logits.items[r.logits.items.len - v ..])});
        try read(a, &r, m, 1);
    }
    var bytes: std.ArrayList(u8) = .empty;
    for (st.buffers.items) |b| try b.download(0, try bytes.addManyAsSlice(a, b.len));
    r.state = bytes.items;
    return r;
}

fn same(x: Run, y: Run) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(x.logits.items), std.mem.sliceAsBytes(y.logits.items)) and std.mem.eql(u8, x.state, y.state);
}

/// The table's nonempty sites, in fork order (layer by layer, a, b, c).
fn sites(a: std.mem.Allocator, p: *const l2pf.L2pf) ![]lg.Site {
    var out: std.ArrayList(lg.Site) = .empty;
    for (p.spans) |sp| if (sp.rows > 0) try out.append(a, .{ .at = sp.at, .rows = sp.rows });
    return out.items;
}

fn ids(m: *const Model, p: *const l2pf.L2pf) lg.Ids {
    return .{ .main = h(m.s.handle), .side = h(p.side.handle), .fork = h(p.fork_ev.handle), .join = h(p.join_ev.handle), .table = p.rows.ptr };
}

/// The device table against the host's from the weights, each row inside its upload; a planted logits row refused.
fn table(a: std.mem.Allocator, m: *const Model, p: *const l2pf.L2pf, r: usize) !void {
    const w = m.w;
    const got = try a.alloc([2]i64, p.rows.len / 16);
    try p.rows.download(0, std.mem.sliceAsBytes(got));
    var host: std.ArrayList([2]i64) = .empty;
    const spans = try a.alloc(l2pf.Span, w.layers.len * 3);
    try check.expect(try l2pf.table(a, w.buffers.items, w.layers, .{ .world = 2, .index = r }, l2pf.budget, &host, spans), "ernie5_5-l2pf: the host table refused", .{});
    try check.expect(std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(host.items)) and std.mem.eql(u8, std.mem.sliceAsBytes(spans), std.mem.sliceAsBytes(p.spans)), "ernie5_5-l2pf: rank {d}'s device table is not the host's", .{r});
    const uploads = try a.alloc([2]u64, w.buffers.items.len);
    for (uploads, w.buffers.items) |*u, b| u.* = .{ b.ptr, b.len };
    const all = try a.alloc(lg.Site, p.spans.len);
    for (all, p.spans) |*s, sp| s.* = .{ .at = sp.at, .rows = sp.rows };
    lg.table(got, uploads, all, l2pf.budget) catch |e| return fail("ernie5_5-l2pf: rank {d}'s table: {t}", .{ r, e });
    got[0][0] = @bitCast(m.logits);
    const caught = if (lg.table(got, uploads, all, l2pf.budget)) false else |e| e == error.WrongSource;
    try check.expect(caught, "ernie5_5-l2pf: a planted row at the logits passed the table check", .{});
}

/// Off (no table) against on (rank `r`'s table) through the same calls: byte-equal logits and state, the log exact.
fn compare(a: std.mem.Allocator, off: *Model, on: *Model, r: usize, prompt: []const u32, window: []const u32) !usize {
    const p = &on.l2.?;
    try table(a, on, p, r);
    const want = try sequence(a, off, prompt, window);
    Log.clear();
    const got = try sequence(a, on, prompt, window);
    try check.expect(!Log.over, "ernie5_5-l2pf: the log overflowed", .{});
    const nonempty = try sites(a, p);
    lg.run(Log.ops[0..Log.n], ids(on, p), nonempty, got.eligible[0..got.calls]) catch |e| return fail("ernie5_5-l2pf: rank {d}'s launches: {t}", .{ r, e });
    var gated: usize = 0;
    for (got.eligible[0..got.calls]) |e| gated += @intFromBool(e);
    const launched = lg.launches(Log.ops[0..Log.n]);
    try check.expect(gated == steps + 2 and launched == gated * nonempty.len and launched > 0, "ernie5_5-l2pf: {d} launches, {d} gated calls, {d} sites", .{ launched, gated, nonempty.len });
    try check.expect(same(want, got), "ernie5_5-l2pf: rank {d}'s table changed logits or state", .{r});
    std.debug.print("ernie5_5-l2pf: rank {d}'s table: {d} rows, {d} of {d} sites, {d} launches over {d} of {d} calls; logits and {d} state bytes equal\n", .{ r, p.rows.len / 16, nonempty.len, p.spans.len, launched, gated, got.calls, got.state.len });
    return launched;
}

/// Check the driver's log independently of rowsPrefetch, including short groups of two windows.
fn verifyPrefetch(a: std.mem.Allocator, m: *Model, window: []const u32) !void {
    const p = &m.l2.?;
    const nonempty = try sites(a, p);
    var states: [Batch.max_windows]ernie.model.Stream = undefined;
    var streams: [Batch.max_windows]*ernie.model.Stream = undefined;
    var opened: usize = 0;
    defer for (streams[0..opened]) |st| m.close(st);
    for (&states, &streams) |*state, *st| {
        state.* = try m.openFor(window.len);
        st.* = state;
        opened += 1;
    }
    m.batch_ffn = true;
    defer m.batch_ffn = false;
    Log.clear();
    for (1..window.len + 1) |n| {
        Log.put(.call);
        try m.feedWindow(streams[0], window[0..n]);
        try m.rewind(streams[0], 0);
    }
    for (2..body_rows + 1) |total| {
        var group: Batch = .{};
        while (group.rows < total) {
            const left = if (group.len == 0) total - 1 else total - group.rows;
            try group.add(group.len, 0, window[0..@min(window.len, left)], false);
        }
        const live = streams[0..group.len];
        try check.expect(m.accepts(&group, live), "refused {d} verify rows", .{total});
        Log.put(.call);
        try m.batchBody(&group, live);
        for (live) |st| try m.rewind(st, 0);
    }
    try m.s.synchronize();
    try m.checkPeer();
    try check.expect(!Log.over and nonempty.len > 0, "invalid verify prefetch log", .{});
    // Eight lone windows and the seven short batches each prefetch once. Rows 9..32 must issue no ops.
    var eligible: [Batch.width + body_rows - 1]bool = @splat(false);
    @memset(eligible[0 .. 2 * Batch.width - 1], true);
    lg.run(Log.ops[0..Log.n], ids(m, p), nonempty, &eligible) catch |e| return fail("verify prefetch: {t}", .{e});
    std.debug.print("ernie5_5-l2pf: verify rows 1..8, shared rows 2..{d}, {d} launches\n", .{ body_rows, lg.launches(Log.ops[0..Log.n]) });
}

/// A fork with no join must fail the log check (the planted missing join); its join then passes it.
fn unjoined(on: *Model) !void {
    const p = &on.l2.?;
    const i = for (p.spans, 0..) |sp, i| {
        if (sp.rows > 0) break i;
    } else unreachable;
    const one = [_]lg.Site{.{ .at = p.spans[i].at, .rows = p.spans[i].rows }};
    Log.clear();
    Log.put(.call);
    try p.fork(on.s, i / 3, @fromBackingInt(@intCast(i % 3)));
    const caught = if (lg.run(Log.ops[0..Log.n], ids(on, p), &one, &.{true})) false else |e| e == error.JoinMissing;
    try check.expect(caught, "ernie5_5-l2pf: a fork without its join passed the log check", .{});
    try p.join(on.s);
    lg.run(Log.ops[0..Log.n], ids(on, p), &one, &.{true}) catch |e| return fail("ernie5_5-l2pf: a joined fork: {t}", .{e});
}

/// Every site forked three times and never joined, then the table torn down with that work queued; the model runs on.
fn teardown(a: std.mem.Allocator, off: *Model, on: *Model, prompt: []const u32) !void {
    const p = &on.l2.?;
    for (0..3) |_| for (p.spans, 0..) |_, i| try p.fork(on.s, i / 3, @fromBackingInt(@intCast(i % 3)));
    p.deinit(); // the side stream drains before its table frees
    on.l2 = null;
    Log.clear();
    var x: Run = .{};
    var y: Run = .{};
    for ([_]*Model{ off, on }, [_]*Run{ &x, &y }) |m, r| {
        var st = try m.open();
        defer m.close(&st);
        try m.feed(&st, prompt[0..m.heads()]);
        try read(a, r, m, 1);
    }
    try check.expect(lg.launches(Log.ops[0..Log.n]) == 0, "ernie5_5-l2pf: a torn-down table still launched", .{});
    try check.expect(std.mem.eql(u8, std.mem.sliceAsBytes(x.logits.items), std.mem.sliceAsBytes(y.logits.items)), "ernie5_5-l2pf: after the teardown the logits differ", .{});
}

/// A table whose first source starts no upload: init refuses it (null) and installs nothing.
fn refused(a: std.mem.Allocator, gpu: check.Gpu, d: *const cuda.Driver, w: *const ernie.weights.Weights, r: usize) !void {
    var host: std.ArrayList([2]i64) = .empty;
    const spans = try a.alloc(l2pf.Span, w.layers.len * 3);
    _ = try l2pf.table(a, w.buffers.items, w.layers, .{ .world = 2, .index = r }, l2pf.budget, &host, spans);
    var less: std.ArrayList(cuda.DeviceBuffer) = .empty;
    for (w.buffers.items) |b| if (b.ptr != @as(u64, @bitCast(host.items[0][0]))) try less.append(a, b);
    var cut = w.*;
    cut.buffers = less;
    Log.clear();
    const got = try l2pf.L2pf.init(gpu.gpa, d, &cut, .{ .world = 2, .index = r });
    try check.expect(got == null and Log.n == 0, "ernie5_5-l2pf: a table missing a source was installed", .{});
}

/// World 1: two virtual ranks, each rank's table in turn; world 2: the real split, this rank's table.
pub fn run(gpu: check.Gpu, ckpt: []const u8, rank: c_int, world: c_int) !void {
    try check.expect((world == 1 and rank == 0) or (world == 2 and (rank == 0 or rank == 1)), "ernie5_5-l2pf: rank {d} of world {d}: worlds 1 and 2", .{ rank, world });
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const fabric = ernie.tp.fabric;
    var lib: ?cuda.nccl.Library = if (world == 2) try cuda.nccl.Library.open() else null;
    defer if (lib) |*l| l.close();
    var net: ?fabric.nccl.Nccl = if (lib) |*l| try @import("ernie5_5_tp.zig").communicator(gpu, l, rank) else null;
    defer if (net) |*n| n.deinit();
    const peer: ?ernie.model.Peer = if (net) |*n| .{ .comm = n.iface(), .rank = @intCast(rank) } else null;
    var w = try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, ckpt, null);
    defer w.deinit();
    var k = try ernie.model.Kernels.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer k.unload();
    if (w.tfq6Layers() > 0) try k.withTfq6(gpu.d, body_rows * w.config.moe.topk);
    const d = Log.driver(gpu.d); // the prefetch's and the on model's main stream's calls are logged
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var s_on = try cuda.Stream.init(&d, false);
    defer s_on.deinit();
    var off = try Model.init(gpu.gpa, gpu.d, s, &w, &k, body_rows, positions, true);
    defer off.deinit();
    off.peer = peer;
    var on = try Model.init(gpu.gpa, gpu.d, s_on, &w, &k, body_rows, positions, true);
    defer on.deinit();
    on.peer = peer;
    try check.expect(off.heads() == 8, "ernie5_5-l2pf: heads() is {d}, not 8", .{off.heads()});

    var prng = std.Random.DefaultPrng.init(0x6c32_7066);
    const prompt = try a.alloc(u32, prompt_len);
    for (prompt) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const window = try a.alloc(u32, off.heads());
    for (window) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    var launched: usize = 0;
    const ranks: []const usize = if (world == 2) &.{@intCast(rank)} else &.{ 0, 1 };
    for (ranks) |r| {
        on.l2 = (try l2pf.L2pf.init(gpu.gpa, &d, &w, .{ .world = 2, .index = r })) orelse return fail("ernie5_5-l2pf: rank {d}'s table refused the release weights", .{r});
        launched += try compare(a, &off, &on, r, prompt, window);
        try verifyPrefetch(a, &on, window);
        try unjoined(&on);
        try teardown(a, &off, &on, prompt);
        try refused(a, gpu, &d, &w, r);
    }
    if (peer) |p| {
        // Both watchers expect a closed line before either rank leaves.
        cuda.tp_watch.ended();
        try p.comm.barrier();
        try p.comm.check();
    }
    check.pass("ernie5_5-l2pf: rank {d} of world {d}, {d} layers: {d} logged prefetch launches, every site in order and joined each call; logits and stream state byte-equal off and on across 16-row chunks, a 5-row cut, an 8-row window and a 9-row call; a missing join and a wrong-source row caught; a queued teardown and a missing source refused", .{ rank, world, w.config.layers, launched });
}
