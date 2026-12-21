//! Qwen3.5-2B on the CPU, served by the existing lane host and scheduler (qwen35.zig's twin without a device).
const std = @import("std");
const api = @import("engine_api");
const q = @import("qwen35_cpu");
const lanes = @import("lanes");
const admit = @import("cpu_admit.zig");
const cache_budget = @import("cache_budget.zig");

/// The host's memory counts for /health: the process footprint and its peak.
fn readMemory(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
    return admit.memory(reset_peak);
}

const Host = struct {
    gpa: std.mem.Allocator,
    model: *q.Model,
    cpu: *q.backend.Cpu,
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null,

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        h.config.deinit(h.gpa);
        h.cpu.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }
};

/// TF_QWEN35_CPU_THREADS=N: worker threads beside the engine thread (default: the logical CPUs less one).
fn threads() !?usize {
    return @import("sys").environment.read(?usize, "TF_QWEN35_CPU_THREADS", null);
}

/// TF_QWEN35_CPU_WINDOWS=1: verify windows of up to 16 rows (copy drafts) once the local exactness check passes.
fn wideWindows() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN35_CPU_WINDOWS", false);
}

/// TF_QWEN35_CPU_TRACE=1: each one-token draw's top two logits and their margin on stderr, read once at open.
fn tracing() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN35_CPU_TRACE", false);
}

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const started = std.Io.Timestamp.now(io, .awake);
    const model = q.Model.load(gpa, io, o.dir, try threads()) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the native Qwen engine cannot load this checkpoint ({s})", .{@errorName(err)});
        return null;
    };
    errdefer model.deinit();
    const window: i64 = o.context orelse @intCast(model.config.context);
    if (window < 1 or window > model.config.context) {
        model.deinit();
        problem.* = "--context must fit the Qwen checkpoint's positive context window";
        return null;
    }
    const chunk = 128;
    const stream_bytes = q.state.cacheBytes(@intCast(window));
    const served = try admitStreams(a, stream_bytes, o, @intCast(window), problem) orelse {
        model.deinit();
        return null;
    };
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.model = model;
    h.cpu = try q.backend.Cpu.init(gpa, model, .{ .capacity = @intCast(window), .chunk = chunk, .streams = @max(served, 2), .trace = try tracing() }, try wideWindows());
    errdefer h.cpu.deinit();
    h.config = try lanes.Config.init(gpa, h.cpu.facts(), q.state.window_rows, q.state.window_rows - 1);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, h.cpu.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = served, .context_window = @intCast(window), .prefill_step = chunk, .decode_share = o.decode_share, .structures = true });
    h.host.memory = .{ .ctx = h, .read = readMemory };
    h.cache = null;
    {
        const later = @as(u64, h.cpu.options.streams) * stream_bytes;
        const plan = try cacheBudget(a, o.prompt_cache_gib, o.prompt_cache_over_cap, later, problem);
        h.host.info_.prompt_cache_plan = plan;
        if (plan.budget_bytes > 0) {
            const S = q.backend.Snaps;
            h.cache = api.prompt_cache.Store.init(gpa, .{
                .ptr = h.cpu,
                .vtable = &.{ .bytes = S.bytes, .save = S.save, .restore = S.restore, .drop = S.drop },
            }, .{ .planned = true, .grid = chunk, .chunk = chunk }, plan.budget_bytes);
            h.host.cache = &h.cache.?;
            h.host.info_.prompt_cache = true;
        }
    }
    errdefer if (h.cache) |*store| store.deinit();
    const loaded = started.durationTo(std.Io.Timestamp.now(io, .awake));
    std.log.info("qwen3.5 on the CPU: {d:.2} GiB of weights, {d} worker threads, {d} streams at a {d}-token window, windows of {d} rows, loaded in {d:.1} s", .{ @as(f64, @floatFromInt(model.bytes)) / (1 << 30), model.pool.threads.len, served, window, h.cpu.width, @as(f64, @floatFromInt(loaded.nanoseconds)) / 1e9 });
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

/// Automatic --parallel reserves cache room past one stream so default or asked prompt caching is not starved.
fn automaticStreamRoom(room: u64, unit: u64, o: api.Open) u64 {
    if (o.lanes_fixed or o.lanes <= 1) return room;
    if (o.prompt_cache_gib) |g| {
        if (g <= 0) return room;
        const need = std.math.lossyCast(u64, g * @as(f64, @floatFromInt(cache_budget.GiB)));
        return @max(@min(room, unit), room -| need);
    }
    const avail = room -| unit;
    const reserve = @min(16 * cache_budget.GiB, avail / 2);
    return @max(@min(room, unit), room -| reserve);
}

fn admitStreams(a: std.mem.Allocator, stream_bytes: u64, o: api.Open, window: u64, problem: *[]const u8) !?u32 {
    return admitStreamsFrom(a, stream_bytes, o, window, admit.readings(), problem);
}

fn admitStreamsFrom(a: std.mem.Allocator, stream_bytes: u64, o: api.Open, window: u64, read: ?admit.Readings, problem: *[]const u8) !?u32 {
    const r = read orelse return admit.streamsFrom(a, "qwen3.5", stream_bytes, o, window, null, problem);
    const limit = r.total / 100 * admit.SHARE_PERCENT;
    const room = limit -| r.used -| admit.MARGIN;
    const stream_room = automaticStreamRoom(room, stream_bytes, o);
    const served = try admit.streamsFrom(a, "qwen3.5", stream_bytes, o, window, r, problem) orelse return null;
    if (o.lanes_fixed or o.lanes <= 1) return served;
    const capped: u32 = @intCast(@min(stream_room / @max(stream_bytes, 1), std.math.maxInt(u32)));
    return @min(served, @max(@as(u32, 1), capped));
}

/// Default or --prompt-cache-gib plan under the share of this host's RAM; no readings: nothing kept.
fn cacheBudget(a: std.mem.Allocator, gib: ?f64, over: bool, later: u64, problem: *[]const u8) !api.PromptCachePlan {
    return cacheBudgetFrom(a, gib, over, later, admit.readings(), problem);
}

fn cacheBudgetFrom(a: std.mem.Allocator, gib: ?f64, over: bool, later: u64, read: ?admit.Readings, problem: *[]const u8) !api.PromptCachePlan {
    const r = read orelse {
        std.log.warn("prompt cache: this host's RAM or this process's footprint could not be read; keeping no prompt states", .{});
        return .{ .source = .explicit, .budget_bytes = 0, .explicit_budget = gib != null };
    };
    const total = r.total;
    const loaded = r.used;
    const ready = loaded +| later;
    const cap = total / 100 * admit.SHARE_PERCENT;
    const policy: cache_budget.Policy = .{ .margin = admit.MARGIN, .ceiling = 16 * cache_budget.GiB };
    const f = cache_budget.fitUnder(cap, ready, gib, over, policy) catch |e| {
        const left = (cache_budget.fitUnder(cap, ready, null, false, policy) catch unreachable).room;
        problem.* = try std.fmt.allocPrint(a, "--prompt-cache-gib {d} would take this server past {d}% of this host's RAM: it holds {d:.1} GiB once loaded and {d:.1} GiB more for its streams, so {d:.1} GiB is left for kept prompt states. Pass a smaller one, serve a smaller --parallel, or add --prompt-cache-over-cap to keep {d} GiB anyway.", .{ gib.?, admit.SHARE_PERCENT, @as(f64, @floatFromInt(loaded)) / (1 << 30), @as(f64, @floatFromInt(later)) / (1 << 30), @as(f64, @floatFromInt(left)) / (1 << 30), gib.? });
        return e;
    };
    const note = if (gib != null) "" else "; default: up to 16 GiB under the RAM cap; --prompt-cache-gib overrides it";
    std.log.info("prompt cache: {d:.1} GiB from {d:.1} GiB free under the {d}% cap{s}", .{ @as(f64, @floatFromInt(f.budget)) / (1 << 30), @as(f64, @floatFromInt(f.room)) / (1 << 30), admit.SHARE_PERCENT, note });
    return .{ .source = .physical_footprint, .budget_bytes = f.budget, .explicit_budget = gib != null, .over_cap = f.budget > f.room, .ram_bytes = total, .ready_footprint_bytes = loaded, .cap_bytes = f.cap, .room_bytes = f.room, .margin_bytes = admit.MARGIN };
}

test "qwen3.5 CPU prompt cache: default enables safe auto-sized budget, 0 opts out, over-cap refuses" {
    const a = std.testing.allocator;
    var problem: []const u8 = "";
    const gib = cache_budget.GiB;
    const r: admit.Readings = .{ .total = 64 * gib, .used = 2 * gib };
    // Automatic --parallel reserves cache room past one stream so default prompt caching stays active.
    const auto_open: api.Open = .{ .dir = "", .model_type = "qwen3_5", .lanes = 64 };
    const served = (try admitStreamsFrom(a, gib, auto_open, 32768, r, &problem)).?;
    const later = @as(u64, @max(served, 2)) * gib;
    const auto_plan = try cacheBudgetFrom(a, null, false, later, r, &problem);
    try std.testing.expect(auto_plan.budget_bytes >= 16 * gib);
    try std.testing.expect(!auto_plan.explicit_budget and auto_plan.over_cap == false);

    // Explicit --prompt-cache-gib 0 cleanly disables caching and gives automatic --parallel full room.
    var off_open = auto_open;
    off_open.prompt_cache_gib = 0;
    const served_off = (try admitStreamsFrom(a, gib, off_open, 32768, r, &problem)).?;
    try std.testing.expect(served_off > served);
    const off_plan = try cacheBudgetFrom(a, 0, false, later, r, &problem);
    try std.testing.expectEqual(@as(u64, 0), off_plan.budget_bytes);
    try std.testing.expect(off_plan.explicit_budget);

    // Tight host memory never errors under default (clamps cleanly to available room or 0).
    const tight: admit.Readings = .{ .total = 8 * gib, .used = 4 * gib };
    const tight_plan = try cacheBudgetFrom(a, null, false, 2 * gib, tight, &problem);
    try std.testing.expectEqual(@as(u64, 0), tight_plan.budget_bytes);
    try std.testing.expect(!tight_plan.explicit_budget);

    // Explicit over-cap budget is refused by name unless --prompt-cache-over-cap is set.
    try std.testing.expectError(error.CacheOverCap, cacheBudgetFrom(a, 50, false, later, r, &problem));
    defer a.free(problem);
    try std.testing.expect(std.mem.indexOf(u8, problem, "--prompt-cache-gib") != null);
    const forced = try cacheBudgetFrom(a, 50, true, later, r, &problem);
    try std.testing.expectEqual(@as(u64, 50 * gib), forced.budget_bytes);
    try std.testing.expectEqual(@as(?bool, true), forced.over_cap);

    // Missing OS readings fail closed without error.
    const unread = try cacheBudgetFrom(a, null, false, later, null, &problem);
    try std.testing.expectEqual(@as(u64, 0), unread.budget_bytes);
    try std.testing.expect(!unread.explicit_budget);
}
