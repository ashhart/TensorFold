//! A streamed load against a serial one: the same bytes and bits, its window, its first unit, and how it stops.
const std = @import("std");
const stream_load = @import("root.zig");
const Barrier = stream_load.Barrier;
const Buffer = stream_load.Buffer;
const Chunk = stream_load.Chunk;
const Extent = stream_load.Extent;
const Pipeline = stream_load.Pipeline;
const Plan = stream_load.Plan;
const block = stream_load.alignment;
const t = std.testing;

/// Two shard files in memory and a model of `unit_count` units over them; one unit in the middle has no tensors.
const Model = struct {
    const unit_count = 6;
    const empty_unit = 3;
    files: [][24 * block]u8,
    extents: [20]Extent,
    plan: Plan,

    fn init(seed: u64) !Model {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const files = try t.allocator.alloc([24 * block]u8, 2);
        errdefer t.allocator.free(files);
        for (files) |*f| r.bytes(f);
        var extents: [20]Extent = undefined;
        for (&extents, 0..) |*e, i| {
            const unit: u32 = @intCast(i % unit_count);
            e.* = .{
                .unit = if (unit == empty_unit) 0 else unit,
                .file = r.uintLessThan(u32, 2),
                .offset = r.uintLessThan(u64, 18 * block),
                .len = r.intRangeAtMost(u64, 1, 6 * block),
            };
        }
        const plan = try Plan.init(t.allocator, unit_count, &extents, .{ .chunk_bytes = 2 * block, .join_gap = block });
        return .{ .files = files, .extents = extents, .plan = plan };
    }

    fn deinit(m: *Model) void {
        m.plan.deinit();
        t.allocator.free(m.files);
    }

    fn tensor(m: *const Model, e: Extent) []const u8 {
        return m.files[e.file][@intCast(e.offset)..][0..@intCast(e.len)];
    }
};

/// The model's files as a source: units from `held` on wait for `gate`, and reads of `bad` fail.
const Shards = struct {
    model: *const Model,
    held: u32 = Model.unit_count,
    gate: std.Io.Event = .unset,
    bad: ?u32 = null,

    fn source(s: *Shards) stream_load.Source {
        return .{ .ptr = s, .read = read };
    }

    fn read(ptr: *anyopaque, chunk: Chunk, dst: Buffer) anyerror!void {
        const s: *Shards = @ptrCast(@alignCast(ptr));
        if (chunk.unit >= s.held) s.gate.waitUncancelable(t.io);
        if (s.bad == chunk.unit) return error.ReadFailed;
        // an aligned read also writes the rest of its last block, bytes no tensor may pick up
        @memset(dst, 0xa5);
        @memcpy(dst[0..chunk.len], s.model.files[chunk.file][@intCast(chunk.offset)..][0..chunk.len]);
    }
};

/// The resident weights: a unit lands in one of `ring`'s buffers and is copied out by tensor at its commit.
const Weights = struct {
    model: *const Model,
    ring: []Buffer,
    tensors: [20][]u8,
    committed: u32 = 0,
    bad: ?u32 = null,
    short: bool = false,

    fn init(model: *const Model, window: usize) !Weights {
        var w: Weights = .{ .model = model, .ring = try t.allocator.alloc(Buffer, window), .tensors = undefined };
        const most = std.mem.max(usize, model.plan.bytes);
        for (w.ring) |*b| b.* = try t.allocator.alignedAlloc(u8, .fromByteUnits(block), most);
        for (&w.tensors, model.extents) |*b, e| b.* = try t.allocator.alloc(u8, @intCast(e.len));
        return w;
    }

    fn deinit(w: *Weights) void {
        for (w.ring) |b| t.allocator.free(b);
        for (w.tensors) |b| t.allocator.free(b);
        t.allocator.free(w.ring);
    }

    fn sink(w: *Weights) stream_load.Sink {
        return .{ .ptr = w, .buffer = buffer, .commit = commit };
    }

    fn buffer(ptr: *anyopaque, unit: u32, len: usize) anyerror!Buffer {
        const w: *Weights = @ptrCast(@alignCast(ptr));
        // the unit that had this buffer is committed, or a later unit's reads would overwrite it
        if (unit >= w.committed + w.ring.len) return error.WindowBroken;
        const b = w.ring[unit % w.ring.len];
        @memset(b, 0xee);
        return b[0..if (w.short) len - 1 else len];
    }

    fn commit(ptr: *anyopaque, unit: u32, bytes: []const u8) anyerror!void {
        const w: *Weights = @ptrCast(@alignCast(ptr));
        if (unit != w.committed) return error.CommittedOutOfOrder;
        if (w.bad == unit) return error.CommitFailed;
        for (w.model.extents, w.model.plan.at, w.tensors) |e, at, tensor| {
            if (e.unit == unit) @memcpy(tensor, bytes[at..][0..tensor.len]);
        }
        w.committed += 1;
    }
};

const State = [8]f32;

/// A stand-in layer whose f32 sums depend on their order: a byte read early or wrong changes the result's bits.
fn layer(x: *State, bytes: []const u8) void {
    for (bytes, 0..) |byte, i| {
        const here = &x[i % x.len];
        here.* = here.* * 0.75 + @as(f32, @floatFromInt(byte)) * 0.0078125 - x[(i + 1) % x.len] * 0.125;
    }
}

/// The forward over the weights as they arrive: each unit's tensors only once the barrier has it.
fn forward(barrier: *Barrier, w: *const Weights) anyerror!State {
    var x: State = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    for (0..Model.unit_count) |unit| {
        try barrier.wait(@intCast(unit));
        for (w.model.extents, w.tensors) |e, tensor| if (e.unit == unit) layer(&x, tensor);
    }
    return x;
}

/// The same forward over the files themselves, nothing streamed.
fn serial(m: *const Model) State {
    var x: State = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    for (0..Model.unit_count) |unit| {
        for (m.extents) |e| if (e.unit == unit) layer(&x, m.tensor(e));
    }
    return x;
}

/// A load on a thread of its own, as an engine runs it.
const Load = struct {
    pipeline: *Pipeline,
    result: anyerror!void = {},

    fn run(l: *Load) void {
        l.result = l.pipeline.run();
    }
};

fn bits(x: State) [8]u32 {
    return @bitCast(x);
}

test "stream load: a forward run while the weights arrive has the serial forward's bits, at any readers and window" {
    var model = try Model.init(1);
    defer model.deinit();
    const want = bits(serial(&model));
    for ([_]usize{ 0, 1, 4 }) |readers| for ([_]u32{ 1, 2, 3, 8 }) |window| {
        var shards: Shards = .{ .model = &model };
        var weights = try Weights.init(&model, window);
        defer weights.deinit();
        var barrier = Barrier.init(t.io, Model.unit_count);
        const options: stream_load.Options = .{ .readers = readers, .window = window };
        var pipeline = try Pipeline.init(&model.plan, shards.source(), weights.sink(), &barrier, options);
        var load: Load = .{ .pipeline = &pipeline };
        const thread = try std.Thread.spawn(.{}, Load.run, .{&load});
        const got = forward(&barrier, &weights);
        thread.join();
        try load.result;
        try t.expect(barrier.complete());
        for (model.extents, weights.tensors) |e, tensor| try t.expectEqualSlices(u8, model.tensor(e), tensor);
        try t.expectEqual(want, bits(try got));
    };
}

test "stream load: the first unit is usable while every later unit is still on the disk" {
    var model = try Model.init(2);
    defer model.deinit();
    var shards: Shards = .{ .model = &model, .held = 1 };
    var weights = try Weights.init(&model, 2);
    defer weights.deinit();
    var barrier = Barrier.init(t.io, Model.unit_count);
    var pipeline = try Pipeline.init(&model.plan, shards.source(), weights.sink(), &barrier, .{ .readers = 3 });
    var load: Load = .{ .pipeline = &pipeline };
    const thread = try std.Thread.spawn(.{}, Load.run, .{&load});
    const first = barrier.wait(0);
    const early = barrier.ready(1); // its reads wait for the gate, so it cannot be
    shards.gate.set(t.io);
    const last = barrier.wait(Model.unit_count - 1);
    thread.join();
    try first;
    try t.expect(!early);
    try last;
    try load.result;
}

test "stream load: a failed read or commit stops the load with its own error, and no unit from it on is published" {
    var model = try Model.init(3);
    defer model.deinit();
    for ([_]usize{ 0, 4 }) |readers| for ([_]bool{ true, false }) |reading| {
        const bad = 2;
        const want = if (reading) error.ReadFailed else error.CommitFailed;
        var shards: Shards = .{ .model = &model, .bad = if (reading) bad else null };
        var weights = try Weights.init(&model, 2);
        defer weights.deinit();
        weights.bad = if (reading) null else bad;
        var barrier = Barrier.init(t.io, Model.unit_count);
        const options: stream_load.Options = .{ .readers = readers, .window = 2 };
        var pipeline = try Pipeline.init(&model.plan, shards.source(), weights.sink(), &barrier, options);
        var load: Load = .{ .pipeline = &pipeline };
        const thread = try std.Thread.spawn(.{}, Load.run, .{&load});
        const got = forward(&barrier, &weights);
        thread.join();
        try t.expectError(want, got);
        try t.expectError(want, load.result);
        try t.expect(!barrier.ready(bad));
        // a reader ahead can fail while an earlier unit commits; alone, the loading thread gets exactly this far
        if (readers == 0) try t.expect(barrier.ready(bad - 1));
        try t.expectError(want, barrier.wait(bad));
    };
}

test "stream load: a cancel ends the load and the waits, and the units already published stay usable" {
    var model = try Model.init(4);
    defer model.deinit();
    var shards: Shards = .{ .model = &model, .held = 1 };
    var weights = try Weights.init(&model, 2);
    defer weights.deinit();
    var barrier = Barrier.init(t.io, Model.unit_count);
    var pipeline = try Pipeline.init(&model.plan, shards.source(), weights.sink(), &barrier, .{ .readers = 2 });
    var load: Load = .{ .pipeline = &pipeline };
    const thread = try std.Thread.spawn(.{}, Load.run, .{&load});
    const first = barrier.wait(0);
    pipeline.cancel();
    const second = barrier.wait(1); // ends at the cancel: unit 1's reads are still held
    shards.gate.set(t.io);
    thread.join();
    try first;
    try t.expectError(error.LoadCancelled, second);
    try t.expectError(error.LoadCancelled, load.result);
    try barrier.wait(0);
}

test "stream load: a barrier for other units, no window, and a buffer too small for its unit are refused" {
    var model = try Model.init(5);
    defer model.deinit();
    var shards: Shards = .{ .model = &model };
    var weights = try Weights.init(&model, 2);
    defer weights.deinit();
    var other = Barrier.init(t.io, Model.unit_count + 1);
    try t.expectError(error.BadBarrier, Pipeline.init(&model.plan, shards.source(), weights.sink(), &other, .{}));
    var barrier = Barrier.init(t.io, Model.unit_count);
    for ([_]u32{ 0, 9 }) |window| {
        const refused = Pipeline.init(&model.plan, shards.source(), weights.sink(), &barrier, .{ .window = window });
        try t.expectError(error.BadWindow, refused);
    }
    weights.short = true;
    var pipeline = try Pipeline.init(&model.plan, shards.source(), weights.sink(), &barrier, .{ .readers = 2 });
    try t.expectError(error.BufferTooSmall, pipeline.run());
    try t.expectError(error.BufferTooSmall, barrier.wait(0));
}
