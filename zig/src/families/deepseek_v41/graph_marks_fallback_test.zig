//! TF_DSV41_GRAPH_MARKS: each body invocation's mark cursor, through the real callback, runner and graph cache.

const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const calls = @import("block_calls.zig");
const fwd = @import("forward.zig");
const run = @import("run.zig");
const mk = @import("marks.zig");
const graphs = @import("graphs.zig");
const batch_mod = @import("batch.zig");
const batch_graph = @import("batch_graph.zig");

var capturing: bool = false;
var room: bool = true;
var launches: usize = 0;
var next_event: usize = 0;
var eager_records: [64]usize = @splat(0);
var external_records: [64]usize = @splat(0);

fn resetFakes() void {
    capturing = false;
    room = true;
    launches = 0;
    next_event = 0;
    @memset(&eager_records, 0);
    @memset(&external_records, 0);
}
fn beginCapture(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
    capturing = true;
    return 0;
}
fn endCapture(_: abi.Stream, out: *abi.Graph) callconv(.c) abi.Result {
    capturing = false;
    out.* = @ptrFromInt(1);
    return 0;
}
/// 800 is the capture-policy refusal: no executable is instantiated and the step runs eagerly.
fn refuseInstantiate(_: *abi.GraphExec, _: abi.Graph, _: u64) callconv(.c) abi.Result {
    return 800;
}
fn instantiate(out: *abi.GraphExec, _: abi.Graph, _: u64) callconv(.c) abi.Result {
    out.* = @ptrFromInt(1);
    return 0;
}
fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
    return 0;
}
fn graphLaunch(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
    launches += 1;
    return 0;
}
fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
    return 0;
}
/// The memory floor's verdict, set per part: a miss without room runs eagerly while held graphs still replay.
fn roomHere() bool {
    return room;
}
fn graphDestroy(_: abi.Graph) callconv(.c) abi.Result {
    return 0;
}
fn isCapturing(_: abi.Stream, out: *abi.CaptureStatus) callconv(.c) abi.Result {
    out.* = if (capturing) .active else .none;
    return 0;
}
fn eventCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
    next_event += 1;
    out.* = @ptrFromInt(next_event);
    return 0;
}
fn eventDestroy(_: abi.Event) callconv(.c) abi.Result {
    return 0;
}
fn recordEager(ev: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
    eager_records[@intFromPtr(ev.?) - 1] += 1;
    return 0;
}
fn recordExternal(ev: abi.Event, _: abi.Stream, _: c_uint) callconv(.c) abi.Result {
    external_records[@intFromPtr(ev.?) - 1] += 1;
    return 0;
}

/// Options a rig starts with: `instantiate` lets captures become replayable graphs, `hold` keeps them under the floor.
const Opts = struct { instantiate: bool = false, hold: bool = false };

fn fakeDriver(o: Opts) cuda.Driver {
    var d: cuda.Driver = undefined;
    d.api.cuStreamBeginCapture_v2 = beginCapture;
    d.api.cuStreamEndCapture = endCapture;
    d.api.cuGraphInstantiateWithFlags = if (o.instantiate) instantiate else refuseInstantiate;
    d.api.cuGraphUpload = upload;
    d.api.cuGraphLaunch = graphLaunch;
    d.api.cuGraphExecDestroy = execDestroy;
    d.api.cuGraphDestroy = graphDestroy;
    d.api.cuStreamIsCapturing = isCapturing;
    d.api.cuEventCreate = eventCreate;
    d.api.cuEventRecord = recordEager;
    d.api.cuEventRecordWithFlags = recordExternal;
    d.api.cuEventDestroy_v2 = eventDestroy;
    return d;
}

fn glueNoop(_: *anyopaque, _: *run.Runner, _: *const calls.Call) anyerror!void {}

/// A window of `blocks` block groups as two glue calls each: the plan counts the layer begins, the glue issues them.
fn glueProgram(a: std.mem.Allocator, blocks: usize) ![]calls.Call {
    const cs = try a.alloc(calls.Call, 2 + 2 * blocks + 1);
    cs[0] = .{ .triton = false, .glue = true, .name = "glue.positions", .args = &.{}, .begin = .window };
    cs[1] = .{ .triton = false, .glue = true, .name = "glue.embed", .args = &.{} };
    for (0..blocks) |i| {
        cs[2 + 2 * i] = .{ .triton = false, .glue = true, .name = "glue.block", .args = &.{}, .begin = if (i == 0) .none else .layer };
        cs[3 + 2 * i] = .{ .triton = false, .glue = true, .name = "glue.block", .args = &.{} };
    }
    cs[cs.len - 1] = .{ .triton = false, .glue = true, .name = "glue.block", .args = &.{} };
    return cs;
}

/// One test's real pieces on the fake driver, heap-held so the pointers inside stay valid: marks, runner, batch, cache.
const Rig = struct {
    arena: std.heap.ArenaAllocator,
    d: cuda.Driver = undefined,
    set: cuda.aot.Set = undefined,
    runner: run.Runner = undefined,
    f: fwd.Forward = undefined,
    b: batch_mod.Batch = undefined,
    engine: graphs.gc.CudaEngine = undefined,
    cache: graphs.Cache = undefined,
    m: *mk.Marks = undefined,
    cs: []calls.Call = &.{},
    glue_ctx: u8 = 0,

    /// `blocks` block groups, marks planned with `stride`: ten blocks at 3 place five marks.
    fn start(gpa: std.mem.Allocator, stride: u32, blocks: usize, o: Opts) !*Rig {
        const r = try gpa.create(Rig);
        errdefer gpa.destroy(r);
        r.* = .{ .arena = std.heap.ArenaAllocator.init(gpa) };
        r.d = fakeDriver(o);
        r.set = .{ .parsed = .{ .arena = &r.arena, .value = .{ .kernels = &.{} } }, .variants = &.{}, .gpa = gpa };
        r.m = try mk.Marks.create(gpa, &r.d, stride);
        errdefer r.m.destroy(gpa);
        r.cs = try glueProgram(gpa, blocks);
        errdefer gpa.free(r.cs);
        r.runner = .{ .gpa = gpa, .d = &r.d, .stream = .{ .d = &r.d, .handle = @ptrFromInt(1) }, .kernels = undefined, .triton = &r.set, .weights = undefined };
        r.runner.glue = .{ .ctx = &r.glue_ctx, .run = glueNoop };
        r.runner.marks = r.m;
        r.f = undefined;
        r.f.runner = &r.runner;
        r.b = undefined;
        r.b.f = &r.f;
        r.b.current = r.cs;
        r.engine = .{ .d = &r.d };
        r.cache = graphs.Cache.init(gpa, r.engine.engine(), .{ .on = true, .max = 8, .hold = o.hold });
        r.cache.room = roomHere;
        return r;
    }

    fn stop(r: *Rig, gpa: std.mem.Allocator) void {
        r.cache.deinit();
        r.m.destroy(gpa);
        r.runner.deinit();
        gpa.free(r.cs);
        r.arena.deinit();
        gpa.destroy(r);
    }

    /// The ring events' eager record count (the round pair's own events live past the ring).
    fn eagerRing(r: *const Rig) usize {
        var got: usize = 0;
        for (r.m.all[0..r.m.p.n]) |e| got += eager_records[@intFromPtr(e.handle.?) - 1];
        return got;
    }
    /// Ring event `k`'s eager and external record counts: one record per event is what a round's read expects.
    fn eagerAt(r: *const Rig, k: usize) usize {
        return eager_records[@intFromPtr(r.m.all[k].handle.?) - 1];
    }
    fn externalAt(r: *const Rig, k: usize) usize {
        return external_records[@intFromPtr(r.m.all[k].handle.?) - 1];
    }
    fn externalRing(r: *const Rig) usize {
        var got: usize = 0;
        for (r.m.all[0..r.m.p.n]) |e| got += external_records[@intFromPtr(e.handle.?) - 1];
        return got;
    }
};

test "graph marks: a refused capture's eager body re-records the span's planned marks" {
    resetFakes();
    const a = std.testing.allocator;
    const r = try Rig.start(a, 3, 10, .{});
    defer r.stop(a);
    r.b.span = .{ 0, r.cs.len };
    r.m.planWindow(r.cs); // the whole window's plan, as the round's runRows does
    try std.testing.expectEqual(@as(u32, 5), r.m.p.n);
    try r.m.roundStart(r.runner.stream);
    const out = try r.cache.run(.{ .rows = 8, .ctx = 0 }, r.runner.stream, 7, .{ .ctx = &r.b, .run = batch_graph.body });
    // the instantiation refusal sent the step to the eager fallback: the body's second invocation
    try std.testing.expectEqual(graphs.gc.Outcome.eager, out);
    try std.testing.expectEqual(@as(u32, 1), r.cache.failures);
    // the capture recorded its five marks as external nodes, which the refused graph took with it
    try std.testing.expectEqual(@as(usize, 5), r.externalRing());
    // the eager body starts from its span's first mark again: all five planned marks on record
    try std.testing.expectEqual(@as(usize, 5), r.eagerRing());
}

test "graph marks: split parts record their own span's marks through the real body" {
    resetFakes();
    const a = std.testing.allocator;
    const r = try Rig.start(a, 3, 10, .{});
    defer r.stop(a);
    r.m.planWindow(r.cs);
    try r.m.roundStart(r.runner.stream);
    // the split at call 6 names no mark: the head's span holds the leading two marks, the tail's the closing three
    r.b.span = .{ 0, 6 };
    try batch_graph.body(&r.b, r.runner.stream);
    r.b.span = .{ 6, r.cs.len };
    try batch_graph.body(&r.b, r.runner.stream);
    try std.testing.expectEqual(@as(usize, 5), r.eagerRing());
    try std.testing.expectEqual(@as(usize, 0), r.externalRing());
}

test "graph marks: a part's body starts from its span's first mark when the other part ran no body" {
    resetFakes();
    const a = std.testing.allocator;
    const r = try Rig.start(a, 3, 10, .{});
    defer r.stop(a);
    r.m.planWindow(r.cs);
    try r.m.roundStart(r.runner.stream);
    // as after a replayed head: its graph records its own marks and no body ran, so the cursor is at the plan's start
    r.b.span = .{ 6, r.cs.len };
    try batch_graph.body(&r.b, r.runner.stream);
    try std.testing.expectEqual(@as(usize, 3), r.eagerRing());
}

test "graph marks: a split on a planned mark records it once, as the head's closing mark, through the cache" {
    resetFakes();
    const a = std.testing.allocator;
    const r = try Rig.start(a, 3, 10, .{});
    defer r.stop(a);
    r.m.planWindow(r.cs);
    try std.testing.expectEqual(@as(u32, 4), r.m.p.at[1]); // the split at call 4 is a planned mark
    try r.m.roundStart(r.runner.stream);
    const body: graphs.gc.Body = .{ .ctx = &r.b, .run = batch_graph.body };
    // the head's capture is refused and runs eagerly; the pause after it sends the tail straight to its eager body
    r.b.span = .{ 0, 4 };
    try std.testing.expectEqual(graphs.gc.Outcome.eager, try r.cache.run(.{ .rows = 8, .ctx = 0, .part = 1 }, r.runner.stream, 7, body));
    r.b.span = .{ 4, r.cs.len };
    try std.testing.expectEqual(graphs.gc.Outcome.eager, try r.cache.run(.{ .rows = 8, .ctx = 0, .part = 2 }, r.runner.stream, 7, body));
    const external = [_]usize{ 1, 1, 0, 0, 0 };
    for (external, 0..) |want, k| {
        try std.testing.expectEqual(want, r.externalAt(k));
        try std.testing.expectEqual(@as(usize, 1), r.eagerAt(k));
    }
}

test "graph marks: an on-mark split's eager tail records only its own marks while the head's graph replays" {
    resetFakes();
    const a = std.testing.allocator;
    const r = try Rig.start(a, 3, 10, .{ .instantiate = true, .hold = true });
    defer r.stop(a);
    const body: graphs.gc.Body = .{ .ctx = &r.b, .run = batch_graph.body };
    for (0..2) |round| {
        r.m.planWindow(r.cs);
        try r.m.roundStart(r.runner.stream);
        // the head is captured in the first round and replayed in the second; the tail finds no room and runs eagerly
        room = true;
        r.b.span = .{ 0, 4 };
        const head = try r.cache.run(.{ .rows = 8, .ctx = 0, .part = 1 }, r.runner.stream, 7, body);
        try std.testing.expectEqual(if (round == 0) graphs.gc.Outcome.captured else .replayed, head);
        room = false;
        r.b.span = .{ 4, r.cs.len };
        try std.testing.expectEqual(graphs.gc.Outcome.eager, try r.cache.run(.{ .rows = 8, .ctx = 0, .part = 2 }, r.runner.stream, 7, body));
        try r.m.roundEnd(r.runner.stream, if (round == 0) .capture else .replay);
    }
    try std.testing.expectEqual(@as(usize, 2), launches);
    // the head's two marks went into its graph once; each round's tail body recorded the closing three
    const external = [_]usize{ 1, 1, 0, 0, 0 };
    const eager = [_]usize{ 0, 0, 2, 2, 2 };
    for (external, eager, 0..) |x, e, k| {
        try std.testing.expectEqual(x, r.externalAt(k));
        try std.testing.expectEqual(e, r.eagerAt(k));
    }
}
