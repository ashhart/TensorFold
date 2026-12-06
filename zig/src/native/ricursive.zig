//! Ripple on Metal served by the lane host: one-row rounds, windows of copied drafts, contexts budgeted.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const fr = tf.ricursive;
const lanes = tf.lanes;
const Resident = @import("resident.zig").Resident;
const metal_admit = @import("metal_admit.zig");
const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *fr.Model,
    metal: *fr.backend.Metal,
    draft: ?*fr.dflash2.Drafter = null, // --drafter: the publisher's DFlash2 drafter, reading the target's taps
    wrap: ?lanes.drafted.Drafted = null,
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
        drop(h);
        if (h.wrap) |*w| w.deinit();
        if (h.draft) |d| d.deinit();
        h.metal.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }
};

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const drafted = o.drafts and o.drafter != null;
    const lanes_n: u32 = if (drafted) fr.dflash2_config.streams(o.lanes, o.lanes_fixed) orelse {
        problem.* = try std.fmt.allocPrint(a, "--drafter with --parallel {d}: Ripple's DFlash2 drafter is served with up to {d} streams; each stream drafts in its own pass, so past that it ties plain decode on most replies and then falls behind it; lower --parallel, or serve without --drafter", .{ o.lanes, fr.dflash2_config.max_streams });
        return null;
    } else o.lanes;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const model = fr.Model.load(gpa, io, o.dir) catch |err| {
        problem.* = switch (err) {
            error.RicursiveNeedsTensorUnits => "the native Ripple engine needs Metal 4 tensor units (an M5 or later) for its prompt GEMM and attention: this Mac's GPU (M1 to M4) has none",
            error.UnqualifiedRicursiveCheckpoint => "the native Ripple engine serves only the checkpoints checked against the release (Ripple-65B-Preview): this ricursive checkpoint's geometry is not one of them",
            error.UnsupportedRicursivePrecision, error.UnmeasuredRicursiveBitrate => "the native Ripple engine serves the publisher's releases as published (ricursiveAI/Ripple-65B-Preview in bf16, or its -NVFP4 MLPs); this checkpoint is quantized otherwise",
            else => try std.fmt.allocPrint(a, "the native Ripple engine cannot load this checkpoint ({s})", .{@errorName(err)}),
        };
        return null;
    };
    errdefer model.deinit();
    const draft = try loadDrafter(a, gpa, io, o, model, problem) orelse if (drafted) {
        model.deinit();
        return null;
    } else null;
    errdefer if (draft) |d| d.deinit();
    var ram: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    // the decode window's and the prompt chunk's buffers
    var scratch: u64 = fr.state.scratchBytes(&model.config, fr.state.batch_rows) + fr.state.scratchBytes(&model.config, fr.state.prompt_rows);
    // a drafter's weights and scratch, and the target's tapped rows for it
    if (draft) |d| scratch += d.checkpoint.residentBytes() + fr.dflash2.Drafter.fixedBytes(&d.config) + (fr.state.batch_rows + fr.state.prompt_rows) * fr.dflash2_config.max_taps * model.config.hidden * 2;
    const budget = try fr.budget.caches(ram, model.device.maxWorkingSet(), null, model.checkpoint.residentBytes() + scratch);
    const most: usize = @min(model.config.context, fr.state.max_capacity);
    // with a drafter, the first stream's ring is held beside its caches: the window fits both
    const lane_bytes: u64 = if (draft) |d| fr.dflash2.Drafter.laneBytes(&d.config) else 0;
    const fits = fr.budget.longestDrafted(&model.config, budget, lane_bytes, most);
    if (o.context) |asked| if (asked > fr.config.max_context) {
        problem.* = try std.fmt.allocPrint(a, "--context {d}: the native Ripple engine is checked to {d} tokens; longer contexts are refused until a run at that length qualifies them", .{ asked, fr.config.max_context });
        if (draft) |d| d.deinit();
        model.deinit();
        return null;
    };
    const window: i64 = o.context orelse @intCast(@min(fits, fr.config.max_context));
    if (window < 1 or window > fits) {
        const beside: []const u8 = if (draft != null) " and a stream's drafter ring" else "";
        problem.* = if (o.context) |asked|
            try std.fmt.allocPrint(a, "--context {d}: this Mac's Ripple caches fit {d} tokens beside the weights{s} under its load limit (75% of RAM)", .{ asked, fits, beside })
        else
            try std.fmt.allocPrint(a, "this Mac's load limit (75% of RAM) leaves no room for a Ripple stream's caches beside the weights{s}", .{beside});
        if (draft) |d| d.deinit();
        model.deinit(); // after the message, so a failed allocation leaves the model to the errdefer
        return null;
    }
    std.log.info("ricursive: {d:.1} GiB for caches, context up to {d} tokens ({d:.2} GiB a full stream)", .{ @as(f64, @floatFromInt(budget)) / (1 << 30), window, @as(f64, @floatFromInt(fr.state.cacheBytes(&model.config, @intCast(window + 1)))) / (1 << 30) });
    var request = o;
    request.lanes = @max(lanes_n, 1);
    const per_stream = @as(u64, @intCast(fr.state.cacheBytes(&model.config, @intCast(window + 1)))) + lane_bytes;
    const streams = try admitStreams(a, per_stream, budget, request, @intCast(window), problem) orelse {
        if (draft) |d| d.deinit();
        model.deinit();
        return null;
    };
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.resident = null;
    h.draft = null;
    h.wrap = null;
    h.metal = try fr.backend.Metal.init(gpa, model, .{ .capacity = @intCast(window), .streams = streams, .budget = budget, .drafts = draft != null, .drafter_bytes = lane_bytes });
    errdefer h.metal.deinit();
    try h.metal.warm();
    if (draft) |d| {
        try h.metal.measure(); // the depth rule prices drafts against the window forward's cost by rows
        h.wrap = try fr.dflash2_config.wrap(gpa, h.metal.backend(), d.drafter());
        h.draft = d;
    }
    errdefer if (h.wrap) |*w| w.deinit();
    const facts = if (h.wrap) |*w| w.facts(h.metal.facts()) else h.metal.facts();
    h.config = try lanes.Config.init(gpa, facts, fr.state.window_rows, fr.state.window_rows - 1);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, if (h.wrap) |*w| w.backend() else h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = streams, .context_window = @intCast(window), .prefill_step = fr.state.prompt_rows, .draft_sources = .{ .drafter = if (draft != null) .{ .kind = "DFlash2 drafter", .name = o.drafter_name orelse o.drafter.? } else null }, .structures = true, .logprobs = true });
    h.host.info_.reasoning_optional = true; // Ripple writes `<think>` itself when it thinks, and answers bare otherwise
    h.host.info_.thinking_budget = false; // its think markers are spelled, not one token each: no close can be forced
    h.cache = null;
    h.cache_cap = if (o.prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else budget;
    if (h.cache_cap > 0) {
        const M = fr.backend.Metal;
        // prompt chunks change arithmetic with their rows
        const rules: api.prompt_cache.Rules = .{ .lookahead = 0, .planned = true, .grid = fr.state.prompt_rows, .min_prompt = 0 };
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h.metal, .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop } }, rules, @min(h.cache_cap, budget));
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
        h.metal.room = .{ .ctx = h, .fit = fitCache };
    }
    errdefer if (h.cache) |*store| store.deinit();
    try hold(h);
    errdefer drop(h);
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

fn admitStreams(a: std.mem.Allocator, per_stream: u64, left: u64, o: api.Open, window: u64, problem: *[]const u8) !?u32 {
    return metal_admit.streams(a, "ricursive", per_stream, left, o, window, problem);
}

/// Weights, tables and scratches in one residency set for the keepalive, under the 70% limit.
fn hold(h: *Host) !void {
    var list: std.ArrayList(mtl.Buffer) = .empty;
    defer list.deinit(h.gpa);
    const m = h.model;
    for (m.checkpoint.shards.items) |sh| try list.append(h.gpa, sh.buffer);
    try list.append(h.gpa, m.inv);
    try mtl.resident.fields.append(h.gpa, &list, &h.metal.scratch);
    try mtl.resident.fields.append(h.gpa, &list, &h.metal.prompt);
    if (h.draft) |d| try d.buffers(h.gpa, &list);
    h.resident = try Resident.hold(h.gpa, h.io, m.device, m.queue, list.items, "ricursive");
    if (h.resident) |*r| {
        h.metal.setResident(r.follow());
        if (h.draft) |d| d.setResident(r.follow());
    }
    h.warm = if (h.resident) |*r| r.target() else .{ .queue = m.queue };
}

fn drop(h: *Host) void {
    if (h.draft) |d| d.setResident(null);
    h.metal.setResident(null);
    if (h.resident) |*r| r.deinit();
    h.resident = null;
    h.warm = .{ .queue = h.model.queue };
}

/// Metal.room's fit: the kept states' budget is what the streams leave, at most the cap; the least valuable go first.
fn fitCache(ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void {
    const h: *Host = @ptrCast(@alignCast(ctx));
    const store = if (h.cache) |*owned| owned else return;
    store.budget = @min(h.cache_cap, bytes);
    const Left = struct {
        s: *const api.prompt_cache.Store,
        pub fn fits(l: @This()) bool {
            return l.s.held <= l.s.budget;
        }
    };
    _ = store.giveBack(restoring, prompt, Left{ .s = store });
}

/// --drafter's DFlash2 drafter for this target, loaded and warmed; null with `problem` set when it is refused.
fn loadDrafter(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, model: *fr.Model, problem: *[]const u8) !?*fr.dflash2.Drafter {
    if (!o.drafts) return null;
    const dir = o.drafter orelse return null;
    const c = fr.dflash2.Drafter.readConfig(gpa, io, dir, &model.config) catch |err| {
        problem.* = switch (err) {
            error.NotRippleDFlash2 => try std.fmt.allocPrint(a, "--drafter: {s} is not a DFlash2 drafter (DFlash2DraftModel); Ripple takes ricursiveAI/Ripple-65B-Preview-DFlash2", .{dir}),
            error.UnqualifiedRippleDFlash2 => try std.fmt.allocPrint(a, "--drafter: {s} is not the drafter checked against this Ripple (ricursiveAI/Ripple-65B-Preview-DFlash2's geometry and taps)", .{dir}),
            else => try std.fmt.allocPrint(a, "--drafter: {s}'s config.json cannot be read ({s})", .{ dir, @errorName(err) }),
        };
        return null;
    };
    const d = fr.dflash2.Drafter.init(gpa, io, model, dir, c) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "--drafter: the DFlash2 drafter in {s} cannot load ({s}); it is served bf16, as published", .{ dir, @errorName(err) });
        return null;
    };
    std.log.info("ricursive drafter: {s}: DFlash2, {d} layers, bf16, {d:.2} GiB of weights, {d}-row blocks over layers {any}", .{ dir, c.layers, @as(f64, @floatFromInt(d.checkpoint.residentBytes())) / (1 << 30), c.block, c.taps });
    return d;
}

test "ricursive host: automatic 64 fits cache memory before advertisement" {
    const a = std.testing.allocator;
    const per_stream: u64 = 3 << 30;
    const left: u64 = 10 << 30;
    var why: []const u8 = "";
    const auto: api.Open = .{ .dir = "", .model_type = "ricursive", .lanes = 64 };
    try std.testing.expectEqual(@as(?u32, 3), try admitStreams(a, per_stream, left, auto, 8192, &why));
    var three = auto;
    three.lanes = 3;
    three.lanes_fixed = true;
    try std.testing.expectEqual(@as(?u32, 3), try admitStreams(a, per_stream, left, three, 8192, &why));
    var fixed = auto;
    fixed.lanes_fixed = true;
    try std.testing.expectEqual(@as(?u32, null), try admitStreams(a, per_stream, left, fixed, 8192, &why));
    defer a.free(why);
    try std.testing.expect(std.mem.indexOf(u8, why, "--parallel 64") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "; 3 fit") != null);
}
