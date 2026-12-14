//! Exact demand and forecast ownership at the real router boundary, sharing the existing lane engine.
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const storage = @import("fsr_storage.zig");
const trace_file = @import("fsr_trace.zig");
const platform = @import("sys");
const Commands = @import("../../core/fsr/commands.zig").Commands(mtl);

/// The pool's counts as /stats shows them; the host copies these fields into engine_api's `Status.FsrCache`.
pub const Counts = struct {
    io_bytes: u64 = 0,
    io_calls: u64 = 0,
    io_size_checks: u64 = 0,
    io_logical_bytes: u64 = 0,
    demand_misses: u64 = 0,
    forecast_misses: u64 = 0,
    demand_keys: u64 = 0,
    unique_demand_keys: u64 = 0,
    worker_joins: u64 = 0,
    cancelled_forecasts: u64 = 0,
    occupancy: u64 = 0,
    capacity: u64 = 0,
    cache_hits: u64 = 0,
    evictions: u64 = 0,
};

/// Calls to `after` between clock reads: one MoE layer a call, so a few passes.
const sync_every: u32 = 256;

pub const Runtime = struct {
    commands: Commands = .{},
    gate: std.atomic.Value(u32) = .init(0), // guards `published`: the engine thread writes, HTTP threads read
    published: Counts = .{},
    published_on: bool = false,
    published_ms: i64 = 0, // monotonic ms of the last copy (engine thread only)
    sync_calls: u32 = 0, // `after` calls since the last clock read (engine thread only)
    trace: ?trace_file.Trace = null,
    trace_enabled: bool = false,
    trace_streams: usize = 1,
    fence: @import("../../core/fence.zig").Fence,
    pool: ?storage.Pool = null,
    ple: ?storage.Ple = null,
    source: storage.Source,
    keys: []usize,
    predicted: [fz.MAXR * 10]usize = undefined,
    predicted_count: usize = 0,
    forecast_enabled: bool = true,
    layer: usize = 0,
    forecast_lg: fz.Buf,
    forecast_pick: fz.Buf,
    forecast_wts: fz.Buf,
    forecast_union: fz.Buf,
    route_rows: [fz.MAXR + 1]fz.Buf,

    pub fn init(r: *fz.Run, io: std.Io, mtp: []const u8, ple_width: ?[2]usize, checkpoint: u64) !*Runtime {
        const s = try r.arena.create(Runtime);
        const fence = try @import("../../core/fence.zig").Fence.init(r.device);
        errdefer fence.deinit();
        var b: storage.Builder = .{ .r = r };
        const mode = try platform.environment.read(u32, "TF_FN_SSD_FORECAST", 1);
        var pool = if (r.window.ssd_experts) |budget| try storage.Pool.init(r, &b, mtp, budget) else null;
        if (mode == 2) {
            if (pool) |*p| p.arena.forecast_limit = fz.MAXR * 10;
        }
        const ple = if (r.window.ple_on_ssd) try storage.Ple.init(r, io, &b, ple_width) else null;
        var trace: ?trace_file.Trace = null;
        if (r.window.fsr_trace) |path| {
            const sink = try trace_file.Sink.open(r.arena, path);
            errdefer sink.close();
            var stride: usize = 0;
            if (pool) |p| stride = @intCast(p.plan.stride) else {
                const strides = try @import("../../core/fsr/catalog.zig").expertStrides(&b, fz.LAYERS, 512, mtp);
                for (strides) |n| stride = try std.math.add(usize, stride, n);
            }
            trace = try trace_file.Trace.init(sink, fz.LAYERS, 512, stride, checkpoint);
        }
        errdefer if (trace) |t| t.sink.close();
        s.* = .{
            .trace = trace,
            .fence = fence,
            .route_rows = undefined,
            .pool = pool,
            .forecast_enabled = mode != 0,
            .ple = ple,
            .source = .{ .files = b.files.items },
            .keys = try r.arena.alloc(usize, fz.PMAX * 10),
            .forecast_lg = .{ .b = try r.buffer(fz.MAXR * 513 * 4) },
            .forecast_pick = .{ .b = try r.buffer(fz.MAXR * 10 * 4) },
            .forecast_wts = .{ .b = try r.buffer(fz.MAXR * 10 * 4) },
            .forecast_union = .{ .b = try r.buffer((1 + 2 * 320 + 320 * 32) * 4) },
        };
        for (&s.route_rows, 0..) |*buffer, i| buffer.* = try fz.i32Buf(r, &.{@intCast(i)});
        return s;
    }

    /// Once per MoE layer a pass: the clock is read every `sync_every` calls, and the counts copied at 1 Hz at most.
    fn syncSnapshot(s: *Runtime) void {
        if (s.pool == null) return;
        s.sync_calls += 1;
        if (s.published_on and s.sync_calls < sync_every) return;
        s.sync_calls = 0;
        const now = monotonicMs();
        if (s.published_on and now - s.published_ms < 1000) return;
        s.published_ms = now;
        s.publish();
    }

    /// The engine thread copies the arena's counters (also when a reply ends); readers never touch the arena.
    pub fn publish(s: *Runtime) void {
        if (s.pool) |p| {
            const o = p.arena.clock.occupancy();
            const v = Counts{
                .io_bytes = p.arena.io.bytes,
                .io_calls = p.arena.io.calls,
                .io_size_checks = p.arena.io.size_checks,
                .io_logical_bytes = p.arena.io.logical_bytes,
                .demand_misses = p.arena.demand_misses,
                .forecast_misses = p.arena.forecast_misses,
                .demand_keys = p.arena.demand_keys,
                .unique_demand_keys = p.arena.unique_demand_keys,
                .worker_joins = p.arena.worker_joins,
                .cancelled_forecasts = p.arena.cancelled_forecasts,
                .occupancy = @intCast(o.held),
                .capacity = @intCast(o.capacity),
                .cache_hits = o.hits,
                .evictions = o.evictions,
            };
            while (s.gate.cmpxchgWeak(0, 1, .acq_rel, .acquire) != null) std.atomic.spinLoopHint();
            s.published = v;
            s.published_on = true;
            s.gate.store(0, .release);
        }
    }

    /// The copied snapshot, or null while the pool has not reported yet (hidden, not zeroed, in the page).
    pub fn snapshot(s: *Runtime) ?Counts {
        while (s.gate.cmpxchgWeak(0, 1, .acq_rel, .acquire) != null) std.atomic.spinLoopHint();
        defer s.gate.store(0, .release);
        if (!s.published_on) return null;
        return s.published;
    }

    pub fn deinit(s: *Runtime) void {
        if (s.trace) |*t| {
            t.close() catch |err| std.log.warn("FSR trace incomplete: {s}", .{@errorName(err)});
            t.sink.close();
            s.trace = null;
        }
        if (s.pool) |*p| {
            p.arena.join() catch {};
            const a = &p.arena;
            std.log.info("flash next FSR lifetime IO: {d} bytes, {d} read requests, {d} file checks; {d}/{d} demand/forecast reservations, {d} cancelled forecasts, {d}/{d} unique/raw demand keys, {d} worker joins, {d} command waits (includes startup)", .{ a.io.bytes, a.io.calls, a.io.size_checks, a.demand_misses, a.forecast_misses, a.cancelled_forecasts, a.unique_demand_keys, a.demand_keys, a.worker_joins, s.commands.waits });
            p.arena.deinit();
        }
        if (s.ple) |*p| p.deinit();
        s.fence.deinit();
    }

    pub fn pause(s: *Runtime, r: *fz.Run) !void {
        try s.commands.pause(r.queue, &r.enc);
    }

    fn route(r: *fz.Run, lg: fz.Buf, rows_buffer: fz.Buf, pick: fz.Buf, wts: fz.Buf, union_: fz.Buf, rows: usize) void {
        r.enc.setPipeline(r.route_pipe);
        for ([_]fz.Buf{ lg, rows_buffer, pick, wts, union_ }, 0..) |buffer, i|
            r.enc.setBuffer(buffer.b, buffer.off, i);
        r.enc.dispatchThreads(mtl.Size.of(32 * rows, 1, 1), mtl.Size.of(32 * rows, 1, 1));
        if (!r.serial) r.enc.barrier();
    }

    /// The union includes every actual row and cache hit. No forecast ID can enter this demand.
    pub fn prepare(s: *Runtime, r: *fz.Run, layer: usize, lg: fz.Buf, rows_buffer: fz.Buf, pick: fz.Buf, wts: fz.Buf, rows: usize, x: fz.Buf, next_router: ?fz.Buf, guarded_rows: bool) !void {
        if (s.pool == null and (!s.trace_enabled or s.trace == null)) return;
        if (rows == 0 or rows > fz.MAXR) return error.InvalidRowCount;
        // The six-bit resident kernel encodes the upper bound, including rows ignored by a gated verdict.
        route(r, lg, s.route_rows[rows], pick, wts, r.ul, rows);
        const forecast_router = if (s.pool != null and s.forecast_enabled) next_router else null;
        if (forecast_router) |router| {
            try r.router("q4_router_float@moe", x, router, s.route_rows[rows], s.forecast_lg, rows);
            route(r, s.forecast_lg, s.route_rows[rows], s.forecast_pick, s.forecast_wts, s.forecast_union, rows);
        }
        try s.pause(r);
        s.layer = layer;
        const encoded = @as([*]const u32, @ptrCast(@alignCast(rows_buffer.b.contents() + rows_buffer.off)))[0];
        if (encoded > rows) return error.InvalidRowCount;
        const active = if (guarded_rows) encoded else rows;
        s.predicted_count = 0;
        if (active == 0) {
            if (s.pool) |*p| {
                try p.arena.join();
                p.arena.clock.release();
            }
            return;
        }
        const ids = @as([*]const u32, @ptrCast(@alignCast(pick.b.contents() + pick.off)))[0 .. active * 10];
        for (ids, s.keys[0..ids.len]) |id, *key| {
            if (id >= 512) return error.InvalidExpert;
            key.* = layer * 512 + id;
        }
        if (s.trace_enabled) if (s.trace) |*t| try t.routeMeta(if (layer == fz.LAYERS) .mtp else if (s.trace_streams > 1) .batch else .decode, layer, ids, active, s.trace_streams);
        if (s.pool == null) return;
        try s.pool.?.arena.demand(s.keys[0..ids.len]);
        s.predicted_count = 0;
        if (forecast_router != null) {
            const predictions = s.forecast_pick.b.slice(u32, active * 10);
            for (predictions, s.predicted[0..predictions.len]) |id, *key| {
                if (id >= 512) return error.InvalidExpert;
                key.* = (layer + 1) * 512 + id;
            }
            s.predicted_count = predictions.len;
        }
    }

    /// Prompt routing keeps its existing full-precision router, sorting and row arithmetic.
    pub fn prompt(s: *Runtime, r: *fz.Run, layer: usize, pick: fz.Buf, rows: usize) !void {
        if (s.pool == null and (!s.trace_enabled or s.trace == null)) return;
        try s.pause(r);
        s.layer = layer;
        const ids = @as([*]const u32, @ptrCast(@alignCast(pick.b.contents() + pick.off)))[0 .. rows * 10];
        for (ids, s.keys[0..ids.len]) |id, *key| {
            if (id >= 512) return error.InvalidExpert;
            key.* = layer * 512 + id;
        }
        if (s.trace_enabled) if (s.trace) |*t| try t.routeMeta(.prompt, layer, ids, rows, 1);
        if (s.pool == null) return;
        try s.pool.?.arena.demand(s.keys[0..ids.len]);
        s.predicted_count = 0;
    }

    /// Slot publication never overlaps a writer or a GPU consumer of the same expert.
    pub fn after(s: *Runtime, r: *fz.Run) !void {
        s.syncSnapshot();
        if (s.predicted_count == 0) return;
        if (s.pool.?.arena.readingAhead()) {
            s.predicted_count = 0;
            return;
        }
        var missing = false;
        for (s.predicted[0..s.predicted_count]) |key| if (try s.pool.?.arena.clock.peek(key) == null) {
            missing = true;
            break;
        };
        if (!missing) {
            s.predicted_count = 0;
            return;
        }
        if (!s.pool.?.arena.clock.forecastRoom()) {
            s.predicted_count = 0;
            return;
        }
        try s.commands.overlap(r.queue, &r.enc, s.fence);
        try s.pool.?.arena.forecast(s.predicted[0..s.predicted_count]);
        s.predicted_count = 0;
    }

    pub fn bind(s: *const Runtime, r: *fz.Run, map_at: usize, stride_at: usize, part: usize) void {
        const p = &(s.pool orelse return);
        r.enc.setBuffer(p.map.b, p.map.off + s.layer * 512 * 4, map_at);
        r.enc.setBuffer(p.strides.b, p.strides.off + part * 4, stride_at);
    }

    pub fn tables(s: *Runtime, r: *fz.Run, ids: fz.Buf, rows: usize) !?[2 + 3 * fz.GROUPS]fz.Buf {
        if (s.ple) |*p| {
            try s.pause(r);
            return try p.gather(s.source, ids, rows);
        }
        return null;
    }
};

fn monotonicMs() i64 {
    var ts: platform.c.timespec = undefined;
    if (platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &ts) != 0) return 0;
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}

/// Only the all-four-bit recorded gate/up variant reads GROWS; other variants encode the upper bound.
pub fn guarded(widths: anytype) bool {
    const w = widths orelse return false;
    return std.mem.eql(usize, &w.gu, &.{ 4, 32, 4, 32 });
}
