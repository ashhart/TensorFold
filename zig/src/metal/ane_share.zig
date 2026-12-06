//! A family's Neural Engine share of a prompt pass; this file owns programs, surfaces, the event dance and admission.
const std = @import("std");
const mtl = @import("metal.zig");
const ane = mtl.ane;

/// Program rows: 128 rows of a prompt pass a call, zero past its last (rows never depend on each other).
pub const width = 128;
pub const max_slices = 64;
/// Layers build on 8 threads: dequantizing dominates once the compiler's cache holds the programs.
pub const build_threads = 8;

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
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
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

    /// Every layer's program from the family's maker, then its request per slice on that slice's surfaces.
    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, ctx: *anyopaque, make: Maker, shape: Shape, columns: u32, slices: u32, partial: bool) !*Share {
        if (columns == 0 or slices == 0 or slices > max_slices or shape.layers == 0 or shape.input == 0 or shape.output == 0) return error.BadAneShare;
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
        s.* = .{ .allocator = a, .columns = columns, .shape = shape, .programs = programs, .requests = requests, .slices = slices, .inputs = inputs, .outputs = outputs, .partial = part, .event = event, .fence = fence, .queue = queue };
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
        s.thread = try std.Thread.spawn(.{}, work, .{s});
        loaded = s;
        return s;
    }

    pub fn deinit(s: *Share) void {
        s.stop.store(true, .release);
        if (s.thread) |t| t.join();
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

    fn work(s: *Share) void {
        var t: u64 = 0;
        while (true) : (t += 1) {
            // spin on the counter while prompt chunks run: a sleeping wait wakes too late for a per-layer handoff
            var spins: u64 = 0;
            while (s.event.value() < 2 * t + 1) : (spins += 1) {
                if (spins < 2_000_000) std.atomic.spinLoopHint() else if (s.event.wait(2 * t + 1, 100)) break else if (s.stop.load(.acquire)) return;
            }
            const entry = s.ring[t % s.ring.len].load(.acquire);
            const layer = entry & 0xFFFF;
            for (s.requests[layer * s.slices ..][0..@min(entry >> 16, s.slices)]) |r| r.run() catch s.failed.store(true, .release);
            s.event.set(2 * t + 2);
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
        while (!b.failed.load(.acquire)) {
            const layer = b.next.fetchAdd(1, .monotonic);
            if (layer >= b.ready.len) return;
            const program = b.make(b.ctx, thread, layer) catch |err| {
                std.log.err("Neural Engine share build: layer {d} program: {s}", .{ layer, @errorName(err) });
                b.failed.store(true, .release);
                return;
            };
            const own = b.s.requests[layer * b.s.slices ..][0..b.s.slices];
            for (own, b.s.inputs, b.s.outputs, 0..) |*r, i, o, made| r.* = program.request(i, o) catch |err| {
                std.log.err("Neural Engine share build: layer {d} request: {s}", .{ layer, @errorName(err) });
                for (own[0..made]) |x| x.deinit();
                program.deinit();
                b.failed.store(true, .release);
                return;
            };
            b.s.programs[layer] = program;
            b.ready[layer] = true;
        }
    }
};
