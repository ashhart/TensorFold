//! A family's Neural Engine prompt share: owns programs, surfaces, Dual-Die workers, events, and admission.
const std = @import("std");
const mtl = @import("metal.zig");
const ane = mtl.ane;

/// Program rows: 128 rows of a prompt pass a call, zero past its last (rows never depend on each other).
pub const width = 128;
pub const max_slices = 64;
/// Layers build on 8 threads: dequantizing dominates once the compiler's cache holds the programs.
pub const build_threads = 8;
/// Maximum parallel ANE streams per layer (4 streams = 2 per 16-core die on M1/M2/M3/M5 Ultra).
pub const max_streams: u32 = ane.max_replicas;

/// Selects the worker stream count for a chip core count and configured slice count.
pub fn streamCountFor(cores: u32, slices: u32) u32 {
    if (cores >= 32 and slices >= 2) return @min(max_streams, slices);
    return 1;
}

/// What a family's share programs consume and produce: one fp16 surface in, one out, per slice.
pub const Shape = struct {
    /// A request's input surface channels (the prompt rows' hidden size).
    input: u32,
    /// A request's output surface channels (hidden for a full MLP slice, columns for an activation slice).
    output: u32,
    layers: u32,
    /// fp16 weight elements one layer's program holds (accounting only).
    weights: u64,
};

/// Per-layer program builder: `make(ctx, thread, layer)`; `thread` picks a build_threads scratch slot.
pub const Maker = *const fn (ctx: *anyopaque, thread: usize, layer: usize) anyerror!ane.Program;

// The coordinator cannot publish another job until every helper active in this snapshot completes.
const Job = packed struct(u64) {
    epoch: u32,
    layer: u16,
    used: u16,

    fn take(job: Job, seen: *u32, worker_id: u32) bool {
        if (job.epoch == seen.*) return false;
        seen.* = job.epoch;
        return worker_id < job.used;
    }
};

const JobSlot = struct {
    word: std.atomic.Value(u64) = .init(0),

    fn load(slot: *const JobSlot, comptime order: std.builtin.AtomicOrder) Job {
        return @bitCast(slot.word.load(order));
    }

    fn store(slot: *JobSlot, job: Job, comptime order: std.builtin.AtomicOrder) void {
        slot.word.store(@bitCast(job), order);
    }
};

pub const Share = struct {
    allocator: std.mem.Allocator,
    /// Columns of the family's projection every layer's program covers; the GPU computes the rest.
    columns: u32,
    shape: Shape,
    programs: []ane.Program,
    /// A layer's request for each 128-row slice of a prompt pass: [layer][slice], each on its slice's surfaces.
    requests: []ane.Request,
    slices: u32,
    inputs: []ane.Surface,
    outputs: []ane.Surface,
    /// A family-owned fp32 scratch (qwen27's down-projection partials); null when the family merges on surfaces.
    partial: ?mtl.Buffer,
    event: mtl.SharedEvent,
    /// Orders the encoders a handoff ends and reopens: untracked buffers let a Metal 4 buffer's encoders overlap.
    fence: mtl.objc.Id,
    queue: mtl.Queue,
    /// Command buffers committed at handoffs during the current prompt chunk; drain() checks them.
    committed: std.ArrayList(mtl.CommandBuffer) = .empty,
    gpu_seconds: f64 = 0,
    calls: u64 = 0,
    ring: [256]std.atomic.Value(u32) = @splat(.init(0)),
    coordinator_stop: std.atomic.Value(bool) = .init(false),
    helpers_stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    /// Persistent Dual-Die parallel worker state: worker 0 is `thread`; workers 1..worker_count-1 are `helpers`.
    worker_count: u32 = 1,
    helpers: [max_streams - 1]?std.Thread = @splat(null),
    job: JobSlot = .{},
    job_remaining: std.atomic.Value(u32) = .init(0),
    parked: std.atomic.Value(u32) = .init(0),
    idle_mutex: std.Io.Mutex = .init,
    idle_cond: std.Io.Condition = .init,
    footprint_growth: ?u64 = null,

    /// The fp16 weight bytes every layer's programs hold.
    pub fn bytes(shape: Shape) u64 {
        return 2 * shape.weights * shape.layers;
    }

    /// Known persistent payload: program weights, the family's partial buffer and both fp16 surfaces for every slice.
    pub fn admissionBytes(shape: Shape, slices: u32, partial_bytes: u64) !u64 {
        const mul = std.math.mul;
        const weights = try mul(u64, 2, try mul(u64, shape.weights, shape.layers));
        const surfaces = try mul(u64, try mul(u64, @as(u64, shape.input) + shape.output, width), try mul(u64, slices, 2));
        return std.math.add(u64, weights, try std.math.add(u64, surfaces, partial_bytes));
    }

    /// An absent private build/runtime peak price refuses admission rather than silently pricing it at zero.
    pub fn totalBytes(shape: Shape, slices: u32, partial_bytes: u64, overhead: ?u64) !u64 {
        const known = try admissionBytes(shape, slices, partial_bytes);
        return std.math.add(u64, known, overhead orelse return error.MissingAneOverhead);
    }

    /// Reserve the full priced share less only the footprint growth observed across its successful construction.
    pub fn cacheBytes(s: *const Share, overhead: ?u64) !u64 {
        const total = try totalBytes(s.shape, s.slices, s.partialBytes(), overhead);
        return total -| (s.footprint_growth orelse 0);
    }

    fn partialBytes(s: *const Share) u64 {
        return if (s.partial) |p| p.length() else 0;
    }

    /// Active ANE worker streams for this share (1 on single-die, up to 4 across both dies on 32-core Ultra).
    pub fn streams(s: *const Share) u32 {
        return s.worker_count;
    }

    /// Every layer's program from the family's maker, then its request per slice on that slice's surfaces.
    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, ctx: *anyopaque, make: Maker, shape: Shape, columns: u32, slices: u32, partial: bool) !*Share {
        return initWithStreams(a, device, queue, ctx, make, shape, columns, slices, partial, null);
    }

    /// Same as `init`, with an optional explicit stream count override (`1..min(max_streams, slices)`).
    pub fn initWithStreams(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, ctx: *anyopaque, make: Maker, shape: Shape, columns: u32, slices: u32, partial: bool, stream_override: ?u32) !*Share {
        if (columns == 0 or slices == 0 or slices > max_slices or shape.layers == 0 or shape.input == 0 or shape.output == 0) return error.BadAneShare;
        if (comptime !ane.supported) return error.NoNeuralEngine;
        const memory_policy = @import("sys").memory_policy;
        const before = memory_policy.footprint();
        var loaded: ?*Share = null;
        defer if (loaded) |share| {
            share.footprint_growth = memory_policy.growth(before, memory_policy.footprint());
        };
        const s = try a.create(Share);
        errdefer a.destroy(s);
        const programs = try a.alloc(ane.Program, shape.layers);
        errdefer a.free(programs);
        const requests = try a.alloc(ane.Request, shape.layers * slices);
        errdefer a.free(requests);
        const part: ?mtl.Buffer = if (partial) try device.buffer(slices * width * shape.input * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked) else null;
        errdefer if (part) |p| p.deinit();
        const event = try device.sharedEvent();
        errdefer event.deinit();
        const fence = mtl.objc.msg(?mtl.objc.Id, device.id, "newFence", .{}) orelse return error.NoFence;
        errdefer mtl.objc.release(fence);
        const inputs = try a.alloc(ane.Surface, slices);
        errdefer a.free(inputs);
        const outputs = try a.alloc(ane.Surface, slices);
        errdefer a.free(outputs);
        var made: usize = 0;
        errdefer for (0..made) |i| {
            inputs[i].deinit();
            outputs[i].deinit();
        };
        while (made < slices) : (made += 1) {
            inputs[made] = try ane.Surface.init(device, shape.input * width * 2);
            outputs[made] = ane.Surface.init(device, shape.output * width * 2) catch |err| {
                inputs[made].deinit();
                return err;
            };
        }
        const workers: u32 = if (stream_override) |n|
            std.math.clamp(n, 1, @min(max_streams, slices))
        else
            streamCountFor(ane.numCores(), slices);
        s.* = .{
            .allocator = a,
            .columns = columns,
            .shape = shape,
            .programs = programs,
            .requests = requests,
            .slices = slices,
            .inputs = inputs,
            .outputs = outputs,
            .partial = part,
            .event = event,
            .fence = fence,
            .queue = queue,
            .worker_count = workers,
        };
        var b = Build{ .a = a, .s = s, .ctx = ctx, .make = make, .ready = try a.alloc(bool, shape.layers) };
        defer a.free(b.ready);
        @memset(b.ready, false);
        errdefer for (b.ready, 0..) |ok, layer| if (ok) {
            for (requests[layer * slices ..][0..slices]) |r| r.deinit();
            programs[layer].deinit();
        };
        var threads: [build_threads]std.Thread = undefined;
        var started: usize = 0;
        for (&threads, 0..) |*t, index| {
            t.* = std.Thread.spawn(.{}, Build.run, .{ &b, index }) catch |err| {
                b.failed.store(true, .release);
                for (threads[0..started]) |u| u.join();
                return err;
            };
            started += 1;
        }
        for (threads) |t| t.join();
        if (b.failed.load(.acquire)) return error.AneShareBuild;
        var spawned_helpers: usize = 0;
        errdefer {
            s.helpers_stop.store(true, .seq_cst);
            s.wakeHelpers();
            for (s.helpers[0..spawned_helpers]) |opt| if (opt) |t| t.join();
        }
        while (spawned_helpers + 1 < workers) : (spawned_helpers += 1) {
            s.helpers[spawned_helpers] = try std.Thread.spawn(.{}, workHelper, .{ s, @as(u32, @intCast(spawned_helpers + 1)), runStrided });
        }
        s.thread = try std.Thread.spawn(.{}, work, .{s});
        loaded = s;
        return s;
    }

    fn stopWorkers(s: *Share) void {
        s.coordinator_stop.store(true, .release);
        // A signaled input can still publish a snapshot. Keep every helper alive until it drains.
        if (s.thread) |t| t.join();
        s.helpers_stop.store(true, .seq_cst);
        s.wakeHelpers();
        for (s.helpers) |opt| if (opt) |t| t.join();
    }

    pub fn deinit(s: *Share) void {
        if (comptime ane.supported) s.stopWorkers();
        for (s.requests) |r| r.deinit();
        for (s.programs) |p| p.deinit();
        s.allocator.free(s.requests);
        s.allocator.free(s.programs);
        for (s.inputs, s.outputs) |i, o| {
            i.deinit();
            o.deinit();
        }
        s.allocator.free(s.inputs);
        s.allocator.free(s.outputs);
        if (s.partial) |p| p.deinit();
        s.event.deinit();
        mtl.objc.release(s.fence);
        releaseAll(&s.committed);
        s.committed.deinit(s.allocator);
        s.allocator.destroy(s);
    }

    /// A prompt pass's rows the share takes at most: its slices of 128.
    pub fn capacity(s: *const Share) u32 {
        return s.slices * width;
    }

    /// Queue the layer on each used slice; GPU signals input readiness and waits for the ANE output.
    pub fn next(s: *Share, layer: usize, used: u32) [2]u64 {
        const t = s.calls;
        s.calls += 1;
        s.ring[t % s.ring.len].store(@intCast(layer | (@as(usize, used) << 16)), .release);
        return .{ 2 * t + 1, 2 * t + 2 };
    }

    /// Signals `value` at the buffer's end and commits it, then opens the next behind the fence.
    pub fn signal(s: *Share, lane: anytype, value: u64, mode: mtl.DispatchType) !void {
        try handoff(&s.committed, s.allocator, s.queue, s.event, lane, value, mode);
    }

    /// The lane's later work waits for `value` (the program's output), between its encoders.
    pub fn wait(s: *Share, lane: anytype, value: u64, mode: mtl.DispatchType) void {
        lane.fence.update(lane.enc);
        lane.enc.end();
        lane.cb.waitFor(s.event, value);
        lane.enc = lane.cb.compute(mode);
        lane.fence.wait(lane.enc);
    }

    /// After a prompt chunk: the handoff buffers finished without error and the programs ran.
    pub fn drain(s: *Share) !void {
        defer releaseAll(&s.committed);
        for (s.committed.items) |cb| {
            cb.wait();
            if (gpuFailed(cb)) return error.GpuFailed;
            s.gpu_seconds += cb.gpuSeconds();
        }
        if (s.failed.swap(false, .acq_rel)) return error.AneFailed; // that chunk fails; the next one runs again
    }

    fn wakeHelpers(s: *Share) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        s.idle_mutex.lockUncancelable(io);
        s.idle_cond.broadcast(io);
        s.idle_mutex.unlock(io);
    }

    fn runStrided(s: *Share, layer: usize, used: u32, worker_id: u32) void {
        const base = layer * s.slices;
        const stride = s.worker_count;
        var si: u32 = worker_id;
        while (si < used) : (si += stride) {
            s.requests[base + si].run() catch s.failed.store(true, .release);
        }
    }

    fn dispatchLayer(s: *Share, layer: usize, used: u32, comptime run: fn (*Share, usize, u32, u32) void) void {
        if (used == 0) return;
        if (used == 1 or s.worker_count <= 1) {
            run(s, layer, used, 0);
            return;
        }
        const active = @min(s.worker_count, used);
        s.job_remaining.store(active - 1, .monotonic);
        s.job.store(.{
            .epoch = s.job.load(.monotonic).epoch +% 1,
            .layer = @intCast(layer),
            .used = @intCast(used),
        }, .seq_cst);
        if (s.parked.load(.seq_cst) != 0) s.wakeHelpers();
        run(s, layer, used, 0);
        while (s.job_remaining.load(.acquire) != 0) std.atomic.spinLoopHint();
    }

    fn work(s: *Share) void {
        var t: u64 = 0;
        while (true) : (t += 1) {
            // spin on the counter while prompt chunks run: a sleeping wait wakes too late for a per-layer handoff
            var spins: u64 = 0;
            while (s.event.value() < 2 * t + 1) : (spins += 1) {
                if (spins < 2_000_000) std.atomic.spinLoopHint() else if (s.event.wait(2 * t + 1, 100)) break else if (s.coordinator_stop.load(.acquire)) return;
            }
            const entry = s.ring[t % s.ring.len].load(.acquire);
            const layer = entry & 0xFFFF;
            const used: u32 = @intCast(@min(entry >> 16, s.slices));
            s.dispatchLayer(layer, used, runStrided);
            s.event.set(2 * t + 2);
        }
    }

    fn workHelper(s: *Share, worker_id: u32, comptime run: fn (*Share, usize, u32, u32) void) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var seen: u32 = 0;
        while (true) {
            var cur = s.job.load(.acquire);
            if (cur.epoch == seen) {
                var spins: u32 = 0;
                while (spins < 500_000) : (spins += 1) {
                    cur = s.job.load(.acquire);
                    if (cur.epoch != seen) break;
                    if (s.helpers_stop.load(.acquire)) {
                        cur = s.job.load(.acquire);
                        if (cur.epoch == seen) return;
                        break;
                    }
                    std.atomic.spinLoopHint();
                }
                if (cur.epoch == seen) {
                    s.idle_mutex.lockUncancelable(io);
                    _ = s.parked.fetchAdd(1, .seq_cst);
                    while (true) {
                        cur = s.job.load(.seq_cst);
                        if (cur.epoch != seen) break;
                        if (s.helpers_stop.load(.seq_cst)) {
                            _ = s.parked.fetchSub(1, .seq_cst);
                            s.idle_mutex.unlock(io);
                            return;
                        }
                        s.idle_cond.waitUncancelable(io, &s.idle_mutex);
                    }
                    _ = s.parked.fetchSub(1, .seq_cst);
                    s.idle_mutex.unlock(io);
                }
            }
            if (cur.take(&seen, worker_id)) {
                run(s, cur.layer, cur.used, worker_id);
                _ = s.job_remaining.fetchSub(1, .acq_rel);
            }
        }
    }
};

fn gpuFailed(cb: mtl.CommandBuffer) bool {
    if (cb.failure()) |message| {
        std.log.err("a prompt chunk's Neural Engine handoff failed: {s}", .{message});
        return true;
    }
    return false;
}

/// Commits the lane's buffer at `value` and keeps the share's own handle (`retain`: a Metal 4 slot keeps its use).
pub fn handoff(committed: anytype, a: std.mem.Allocator, queue: anytype, event: anytype, lane: anytype, value: u64, mode: anytype) !void {
    // Room first: a failed append must leave the lane's buffer open and uncommitted for the caller's abort.
    try committed.ensureUnusedCapacity(a, 1);
    lane.fence.update(lane.enc);
    lane.enc.end();
    lane.cb.signal(event, value);
    committed.appendAssumeCapacity(lane.cb.retain());
    lane.cb.commit();
    lane.cb = queue.commandBuffer();
    lane.enc = lane.cb.compute(mode);
    lane.fence.wait(lane.enc);
}

/// Drops every handle `handoff` kept, each through its own `release` (nothing for a Metal 4 slot).
pub fn releaseAll(committed: anytype) void {
    for (committed.items) |cb| cb.release();
    committed.clearRetainingCapacity();
}

const Build = struct {
    a: std.mem.Allocator,
    s: *Share,
    ctx: *anyopaque,
    make: Maker,
    ready: []bool,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),

    fn run(b: *Build, thread: usize) void {
        const prev = ane.setBuildReplicas(b.s.worker_count);
        defer _ = ane.setBuildReplicas(prev);
        while (!b.failed.load(.acquire)) {
            const layer = b.next.fetchAdd(1, .monotonic);
            if (layer >= b.ready.len) return;
            const program = b.make(b.ctx, thread, layer) catch |err| {
                std.log.err("Neural Engine share build: layer {d} program: {s}", .{ layer, @errorName(err) });
                b.failed.store(true, .release);
                return;
            };
            const own = b.s.requests[layer * b.s.slices ..][0..b.s.slices];
            for (own, b.s.inputs, b.s.outputs, 0..) |*r, i, o, slice| r.* = program.requestOn(slice % b.s.worker_count, i, o) catch |err| {
                std.log.err("Neural Engine share build: layer {d} request: {s}", .{ layer, @errorName(err) });
                for (own[0..slice]) |x| x.deinit();
                program.deinit();
                b.failed.store(true, .release);
                return;
            };
            b.s.programs[layer] = program;
            b.ready[layer] = true;
        }
    }
};

test {
    _ = @import("ane_share_test.zig");
}

test "ane share: delayed inactive helper takes the next job once" {
    var job: JobSlot = .{};
    job.store(.{ .epoch = 1, .layer = 5, .used = 2 }, .release);
    var seen: u32 = 0;
    const delayed = job.load(.acquire);
    job.store(.{ .epoch = 2, .layer = 9, .used = 4 }, .release);
    try std.testing.expect(!delayed.take(&seen, 3));
    const next = job.load(.acquire);
    try std.testing.expect(next.take(&seen, 3));
    try std.testing.expectEqual(@as(u16, 9), next.layer);
    try std.testing.expectEqual(@as(u16, 4), next.used);
    try std.testing.expect(!job.load(.acquire).take(&seen, 3));
}

test "ane share: shutdown drains a signaled input while the coordinator is delayed" {
    const Test = struct {
        fn run(s: *Share, layer: usize, used: u32, id: u32) void {
            if (layer == 7 and used == 2) _ = s.ring[1].fetchOr(@as(u32, 1) << @intCast(id), .monotonic);
        }

        fn coordinator(s: *Share) void {
            // Hold the coordinator after the input signal until shutdown begins.
            while (!s.coordinator_stop.load(.acquire)) std.atomic.spinLoopHint();
            if (s.helpers_stop.load(.acquire)) return;
            const entry = s.ring[0].load(.acquire);
            s.dispatchLayer(entry & 0xffff, entry >> 16, run);
        }
    };
    var s: Share = .{
        .allocator = std.testing.allocator,
        .columns = 0,
        .shape = undefined,
        .programs = &.{},
        .requests = &.{},
        .slices = 2,
        .inputs = &.{},
        .outputs = &.{},
        .partial = null,
        .event = undefined,
        .fence = undefined,
        .queue = undefined,
        .worker_count = 2,
    };
    s.helpers[0] = try std.Thread.spawn(.{}, Share.workHelper, .{ &s, 1, Test.run });
    defer s.stopWorkers();
    s.ring[0].store((2 << 16) | 7, .release);
    s.thread = try std.Thread.spawn(.{}, Test.coordinator, .{&s});
    s.stopWorkers();
    s.thread = null;
    s.helpers[0] = null;
    try std.testing.expectEqual(@as(u32, 3), s.ring[1].load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), s.job.load(.acquire).epoch);
    try std.testing.expectEqual(@as(u32, 0), s.job_remaining.load(.acquire));
}
