//! Spark2.5 on Metal served by the lane host: one-row rounds and copy-drafted windows, contexts within the budget.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const fl = tf.spark25_metal;
const lanes = tf.lanes;
const Resident = @import("resident.zig").Resident;
const cache_room = api.cache_room;
const metal_admit = @import("metal_admit.zig");

const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *fl.Model,
    metal: *fl.backend.Metal,
    warm: mtl.keepalive.Target = undefined, // the residency set's, or the bare queue's, for the lane host's idle ticker
    resident: ?Resident = null, // weights and scratch kept wired between requests, when they fit the 70% limit
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null, // kept prompt states, in what the streams' caches leave of the budget
    cache_cap: u64 = 0, // --prompt-cache-gib's bytes (the budget when unset)

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        h.config.deinit(h.gpa);
        fl.residency.drop(h);
        h.metal.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }
};

fn admittedStreams(a: std.mem.Allocator, stream_bytes: u64, left: u64, o: api.Open, window: u64, problem: *[]const u8) !?u32 {
    return metal_admit.streams(a, "spark2_5", stream_bytes, left, o, window, problem);
}

fn admittedWindow(a: std.mem.Allocator, left: u64, o: api.Open, window: u64, problem: *[]const u8) !?u32 {
    return admittedStreams(a, fl.state.cacheBytes(@intCast(window + 1)), left, o, window, problem);
}

fn longestWindow(budget: u64, most: usize) usize {
    return fl.budget.longest(budget, most + 1) -| 1;
}

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const model = fl.Model.load(gpa, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the native Spark2.5 engine cannot load this checkpoint ({s})", .{@errorName(err)});
        return null;
    };
    errdefer model.deinit();
    // refusals that return null free what they hold themselves: errdefer runs only for errors
    var ram: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (@import("sys").sysctlByName("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    const text: ?[]const u8 = if (std.c.getenv("SPARK_LOAD_LIMIT_GB")) |v| std.mem.span(v) else null;
    const budget = fl.budget.caches(ram, model.device.maxWorkingSet(), text, retainedBytes(model.checkpoint.residentBytes(), model.weights.stacked.items, model.inv) + fl.budget.scratch) catch {
        model.deinit();
        problem.* = "SPARK_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0 and at most this Mac's RAM, or unset it for 75% of RAM";
        return null;
    };
    const fits = longestWindow(budget, @min(model.config.context, fl.state.max_capacity));
    const window: i64 = o.context orelse @intCast(fits);
    if (window < 1 or window > fits) {
        problem.* = try std.fmt.allocPrint(a, "--context {d}: this Mac's Spark2.5 caches fit {d} tokens under its load limit (75% of RAM, or SPARK_LOAD_LIMIT_GB)", .{ window, fits });
        model.deinit(); // after the message, so a failed allocation leaves the model to the errdefer
        return null;
    }
    const served = try admittedWindow(a, budget, o, @intCast(window), problem) orelse {
        model.deinit();
        return null;
    };
    const held: [3]f64 = .{ @floatFromInt(model.checkpoint.residentBytes()), @floatFromInt(model.weights.stacked_bytes), @floatFromInt(fl.budget.scratch) };
    std.log.info("spark2_5: resident {d:.3} GB (shards {d:.3}, stacks {d:.3}, scratch {d:.3}), {d:.1} GiB for caches, context up to {d} tokens", .{ (held[0] + held[1] + held[2]) / 1e9, held[0] / 1e9, held[1] / 1e9, held[2] / 1e9, @as(f64, @floatFromInt(budget)) / (1 << 30), window });
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.resident = null;
    h.metal = try fl.backend.Metal.init(gpa, model, .{ .capacity = @intCast(window), .streams = served, .budget = budget });
    errdefer h.metal.deinit();
    try h.metal.warm();
    h.config = try lanes.Config.init(gpa, h.metal.facts(), fl.state.window_rows, fl.state.window_rows - 1);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = served, .context_window = @intCast(window), .prefill_step = fl.state.prompt_rows, .structures = true, .logprobs = true });
    h.cache = null;
    h.cache_cap = if (o.prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else budget;
    if (h.cache_cap > 0) {
        const M = fl.backend.Metal;
        // prompt chunks change arithmetic with their rows
        const rules: api.prompt_cache.Rules = .{ .lookahead = 0, .planned = true, .grid = fl.state.prompt_rows, .min_prompt = 0 };
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h.metal, .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop } }, rules, @min(h.cache_cap, budget));
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
        h.metal.room = .{ .ctx = h, .fit = cache_room.fit(Host) };
    }
    errdefer if (h.cache) |*store| store.deinit();
    try fl.residency.hold(h);
    errdefer fl.residency.drop(h);
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

test "spark metal host: cache callback updates the owned store rather than a temporary value" {
    try cache_room.expectUpdatesOwnedStore(Host);
}

test "spark metal host: cache callback evicts from the real store and preserves the restored entry" {
    try cache_room.expectEvictsAndPreservesRestored(Host);
}

test "spark metal host: cache callback with no configured cache leaves no state to mutate" {
    try cache_room.expectNoConfiguredCache(Host);
}

test "Metal capabilities: Spark25 admission fits automatic 64 and refuses explicit over-capacity" {
    const a = std.testing.allocator;
    const auto: api.Open = .{ .dir = "", .model_type = "spark2_5", .lanes = 64 };
    const exact: api.Open = .{ .dir = "", .model_type = "spark2_5", .lanes = 3, .lanes_fixed = true };
    const over: api.Open = .{ .dir = "", .model_type = "spark2_5", .lanes = 64, .lanes_fixed = true };
    var why: []const u8 = "";
    try std.testing.expectEqual(@as(?u32, 3), try admittedStreams(a, 3, 11, auto, 4096, &why));
    try std.testing.expectEqual(@as(?u32, 3), try admittedStreams(a, 3, 11, exact, 4096, &why));
    try std.testing.expectEqual(@as(?u32, null), try admittedStreams(a, 3, 11, over, 4096, &why));
    defer a.free(why);
    try std.testing.expect(std.mem.indexOf(u8, why, "--parallel 64") != null);
}

test "Metal capabilities: Spark25 default windows price the backend's extra position" {
    const budget = fl.state.cacheBytes(64);
    try std.testing.expectEqual(@as(usize, 63), longestWindow(budget, 4096));
    try std.testing.expect(fl.state.cacheBytes(longestWindow(budget, 4096) + 1) <= budget);
}

test "Metal capabilities: Spark25 admission reduces automatic streams and refuses explicit streams at window + 1" {
    const a = std.testing.allocator;
    const left = 2 * fl.state.cacheBytes(64) + 1;
    const auto: api.Open = .{ .dir = "", .model_type = "spark2_5", .lanes = 64 };
    const exact: api.Open = .{ .dir = "", .model_type = "spark2_5", .lanes = 2, .lanes_fixed = true };
    var why: []const u8 = "";
    const automatic = try admittedWindow(a, left, auto, 64, &why);
    const explicit = try admittedWindow(a, left, exact, 64, &why);
    defer if (why.len > 0) a.free(why);
    try std.testing.expectEqual(@as(?u32, 1), automatic);
    try std.testing.expectEqual(@as(?u32, null), explicit);
    try std.testing.expect(std.mem.indexOf(u8, why, "--parallel 2") != null);
}

const retainedBytes = @import("spark25_admission.zig").retainedBytes;
