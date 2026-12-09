//! Dory 1.0 on Metal behind the lane host: elastic loops, per_loop KV, optional 2DSD-DFlash drafter.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const lanes = tf.lanes;
const cache_fit = @import("cache_fit.zig");

const Allocator = std.mem.Allocator;

const Host = struct {
    gpa: Allocator,
    io: std.Io,
    model: *dory.Model,
    metal: *dory.backend.Metal,
    draft: ?*dory.dflash2.Drafter = null,
    wrap: ?lanes.drafted.Drafted = null,
    resident: ?mtl.resident.Resident = null,
    warm: mtl.keepalive.Target = undefined,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null,
    cache_cap: u64 = 0,
    startup: []u8,

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.metal.setResident(null);
        if (h.draft) |d| d.setResident(null);
        if (h.resident) |*r| r.deinit();
        h.resident = null;
        h.core.deinit();
        h.cfg.deinit(h.gpa);
        if (h.wrap) |*w| w.deinit();
        if (h.draft) |d| d.deinit();
        h.metal.deinit();
        h.model.deinit();
        h.gpa.free(h.startup);
        h.gpa.destroy(h);
    }

    fn halt(ctx: *anyopaque, reason: []const u8) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.halt(reason);
    }
};

fn readMemory(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
    return cache_fit.hostMemory(0, reset_peak);
}

pub fn cacheRules(grid_step: u32) api.prompt_cache.Rules {
    return .{ .lookahead = 0, .planned = true, .grid = grid_step, .min_prompt = 0, .tail = true };
}

pub fn refusal(a: Allocator, o: api.Open) !?[]const u8 {
    if (o.loops) |l| {
        if (l == 0 or l > dory.config.max_loops) {
            return try std.fmt.allocPrint(a, "--loops {d}: Dory runs 1 to {d} passes over its recurrent block", .{ l, dory.config.max_loops });
        }
    }
    if (o.prompt_cache_gib) |g| {
        if (!std.math.isFinite(g) or g < 0 or g > 1024 * 1024) {
            return try a.dupe(u8, "--prompt-cache-gib must be a finite, nonnegative budget");
        }
    }
    return null;
}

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

/// The refusal text is made while `model` is live, then the model is freed once; on error the caller still owns it.
fn refuse(model: anytype, a: Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) !void {
    problem.* = try std.fmt.allocPrint(a, fmt, args);
    model.deinit();
}

fn loadDrafter(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, model: *dory.Model, capacity: usize, problem: *[]const u8) !?*dory.dflash2.Drafter {
    if (!o.drafts) return null;
    const dir = o.drafter orelse return null;
    const dc = dory.dflash2.Drafter.readConfig(gpa, io, dir, &model.config) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "--drafter: Dory 2DSD-DFlash cannot read {s}/config.json ({s})", .{ dir, @errorName(err) });
        return null;
    };
    return dory.dflash2.Drafter.initForCapacity(gpa, io, model, dir, dc, capacity) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "--drafter: Dory 2DSD-DFlash cannot load {s} ({s})", .{ dir, @errorName(err) });
        return null;
    };
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try refusal(a, o)) |why| {
        problem.* = why;
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const loops: ?usize = if (o.loops) |l| @intCast(l) else null;
    const model = dory.Model.load(gpa, io, o.dir, loops) catch |err| {
        problem.* = switch (err) {
            error.UnsupportedDoryMetalQuantization => "the native Metal Dory engine serves BF16 and EXL3-K4 + Block-FP8 checkpoints; this checkpoint uses another quantization",
            error.BadLoops => "--loops: Dory runs 1 to 4 passes over its recurrent block",
            error.UnsupportedKvMode => "this checkpoint asks for last_loop KV, whose output depends on chunk boundaries: Dory serves per_loop only",
            else => try std.fmt.allocPrint(a, "the native Metal Dory engine cannot load {s} ({s})", .{ o.dir, @errorName(err) }),
        };
        return null;
    };
    errdefer model.deinit();

    const max_pos: usize = @min(model.config.positions, dory.state.max_capacity);
    const default_ctx: usize = @min(max_pos, 32768);
    const window: usize = if (o.context) |asked| blk: {
        if (asked <= 0 or @as(usize, @intCast(asked)) > max_pos) {
            try refuse(model, a, problem, "--context {d} is outside 1 to {d} tokens for Dory", .{ asked, max_pos });
            return null;
        }
        break :blk @intCast(asked);
    } else default_ctx;
    const capacity: usize = window + dory.state.window_rows;

    const want_draft = o.drafts and o.drafter != null;
    const draft = try loadDrafter(a, gpa, io, o, model, capacity, problem);
    if (want_draft and draft == null) {
        model.deinit();
        return null;
    }
    errdefer if (draft) |d| d.deinit();

    const cap = try cache_fit.ceiling(cache_fit.ram() orelse 0, model.device.maxWorkingSet(), null);
    const fused_exl3 = dory.run.allFusedExl3(model);
    const cap_blocks = @max(dory.state.neededBlocks(model.config, capacity), dory.state.blocksFor(capacity));
    var scratch_bytes = dory.state.Scratch.bytesWith(
        model.config,
        model.batch_rows,
        model.batch_rows,
        model.exl3ScratchBytesFor(model.batch_rows, model.batch_rows),
        .{
            .fused_exl3 = fused_exl3,
            .max_blocks = cap_blocks,
            .multi_stream = true,
            .lazy_logits = true,
            .part_rows = dory.state.partRowsFor(model.device, model.config, model.batch_rows, cap_blocks),
        },
    ) + dory.state.Scratch.bytesWith(
        model.config,
        model.prompt_rows,
        1,
        model.exl3ScratchBytesFor(model.prompt_rows, 1),
        .{ .skip_decode_parts = model.prompt_attn_m3 and model.prompt_attn != null, .fused_exl3 = fused_exl3, .max_blocks = cap_blocks, .multi_stream = false, .lazy_logits = true },
    );
    const draft_lane_bytes: u64 = if (draft) |d| blk: {
        scratch_bytes += d.fixedBytes() + @as(u64, model.batch_rows + model.prompt_rows) * d.config.tap_count * model.config.hidden * 2;
        break :blk dory.dflash2.Drafter.laneBytesFor(&d.config, capacity);
    } else 0;

    const held = @max(model.residentBytes(), cache_fit.footprint() orelse 0) + scratch_bytes;
    const budget = cap.bytes -| held -| cache_fit.MARGIN;
    const want_r1_cascade = draft != null and model.config.loops >= 2;
    const per_stream = dory.state.cacheBytesWithR1(model.config, model.sched, capacity, model.sliding_ring, want_r1_cascade) + draft_lane_bytes;
    const fit_cap: u64 = if (draft) |d| d.stream_cap else model.batch_rows;
    const served: u32 = dory.memory.poolCappedLanes(o.lanes, budget, per_stream, fit_cap);
    if (served == 0) {
        problem.* = try std.fmt.allocPrint(a, "the Metal memory budget ({d:.2} GiB free) fits no Dory stream at --context {d} and --loops {d}", .{ @as(f64, @floatFromInt(budget)) / (1 << 30), window, model.config.loops });
        if (draft) |d| d.deinit();
        model.deinit();
        return null;
    }
    if (o.lanes_fixed and served < o.lanes) {
        std.log.warn("dory: capping --parallel {d} to {d} concurrent stream(s) inside the Metal memory budget at --context {d} and --loops {d}; extra requests queue", .{ o.lanes, served, window, model.config.loops });
    }

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.draft = draft;
    h.wrap = null;
    h.resident = null;
    h.warm = .{ .queue = model.queue };
    h.metal = try dory.backend.Metal.init(gpa, model, .{
        .capacity = capacity,
        .streams = served,
        .budget = budget,
        .r1_cascade = want_r1_cascade,
        .draft_lane_bytes = draft_lane_bytes,
    });
    errdefer h.metal.deinit();

    var facts = h.metal.facts();
    var be_iface = h.metal.backend();
    if (draft) |d| {
        d.attachTarget(h.metal);
        h.metal.drafter_snap = d.snapHook();
        h.wrap = try dory.dflash2_config.wrap(gpa, h.metal.backend(), d.drafter());
        try h.metal.warm();
        try d.retime();
        facts = h.wrap.?.facts(h.metal.facts());
        if (d.cascade_enabled) facts.shared_step_ms = d.step_ms;
        be_iface = h.wrap.?.backend();
    }
    errdefer if (h.wrap) |*w| w.deinit();

    h.cfg = try lanes.Config.init(gpa, facts, dory.state.window_rows, dory.state.window_rows - 1);
    errdefer h.cfg.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.cfg, be_iface, h.clock.clock());
    errdefer h.core.deinit();

    h.startup = try std.fmt.allocPrint(
        gpa,
        "Metal: dory ({s}), loops={d}{s}, per_loop caches={d}, streams={d}, context={d}",
        .{
            @tagName(model.config.quant),
            model.config.loops,
            if (draft != null) ", 2DSD-DFlash NVFP4" else "",
            model.sched.caches,
            served,
            window,
        },
    );
    errdefer gpa.free(h.startup);

    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .lanes = served,
        .context_window = @intCast(window),
        .prefill_step = @intCast(model.prompt_rows),
        .decode_share = o.decode_share,
        .structures = true,
        .logprobs = true,
        .startup = h.startup,
        .draft_sources = .{ .drafter = if (draft != null) .{ .kind = "2DSD-DFlash", .name = o.drafter_name orelse o.drafter.? } else null },
    });
    h.cache = null;
    {
        const reserved_streams = @as(u64, served) * per_stream;
        const spare = budget -| @min(budget, reserved_streams);
        const asked_cap: u64 = if (o.prompt_cache_gib) |g|
            @intFromFloat(g * (1 << 30))
        else
            cache_fit.defaultBudget(spare);
        h.cache_cap = @min(asked_cap, budget);
        if (h.cache_cap > 0) {
            const M = dory.backend.Metal;
            const grid_step: u32 = @intCast(model.prompt_rows);
            const rules = cacheRules(grid_step);
            h.cache = api.prompt_cache.Store.init(gpa, .{
                .ptr = h.metal,
                .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop },
            }, rules, h.cache_cap);
            h.host.cache = &h.cache.?;
            h.host.info_.prompt_cache = true;
            h.metal.room = .{ .ctx = h, .fit = fitCache };
        }
    }
    errdefer if (h.cache) |*store| store.deinit();
    {
        var list: std.ArrayList(mtl.Buffer) = .empty;
        defer list.deinit(gpa);
        for (model.checkpoint.shards.items) |sh| try list.append(gpa, sh.buffer);
        try list.appendSlice(gpa, model.weights.owned.items);
        try list.appendSlice(gpa, &model.inv);
        if (model.exl3_m3) |em| try list.append(gpa, em.lut);
        try list.append(gpa, h.metal.tokens);
        if (draft) |d| {
            for (d.checkpoint.shards.items) |sh| try list.append(gpa, sh.buffer);
        }
        h.resident = try mtl.resident.Resident.hold(gpa, io, model.device, model.queue, list.items, "dory");
        if (h.resident) |*r| {
            h.metal.setResident(r.follow());
            if (draft) |d| d.setResident(r.follow());
            h.warm = r.target();
        }
    }
    errdefer {
        h.metal.setResident(null);
        if (draft) |d| d.setResident(null);
        if (h.resident) |*r| r.deinit();
        h.resident = null;
    }
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    h.host.memory = .{ .ctx = h, .read = readMemory };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h, .halt = Host.halt };
}

test "dory Metal refusal checks --loops bounds before device access" {
    var bad: api.Open = .{ .dir = "x", .model_type = "dory", .loops = 5 };
    const why = (try refusal(std.testing.allocator, bad)).?;
    defer std.testing.allocator.free(why);
    try std.testing.expect(std.mem.indexOf(u8, why, "--loops 5") != null);

    bad.loops = 4;
    try std.testing.expect((try refusal(std.testing.allocator, bad)) == null);
}

test "dory Metal refusal frees the model once after its text, and leaves it to the caller when the text cannot be made" {
    const Fake = struct {
        loops: usize = 3,
        frees: usize = 0,
        fn deinit(f: *@This()) void {
            f.loops = 0; // a read after the free would print 0
            f.frees += 1;
        }
    };
    var model: Fake = .{};
    var problem: []const u8 = "";
    try refuse(&model, std.testing.allocator, &problem, "fits no stream at --loops {d}", .{model.loops});
    defer std.testing.allocator.free(problem);
    try std.testing.expectEqualStrings("fits no stream at --loops 3", problem);
    try std.testing.expectEqual(@as(usize, 1), model.frees);
    var live: Fake = .{};
    var none = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var unset: []const u8 = "";
    try std.testing.expectError(error.OutOfMemory, refuse(&live, none.allocator(), &unset, "--loops {d}", .{live.loops}));
    try std.testing.expectEqual(@as(usize, 0), live.frees);
    try std.testing.expectEqualStrings("", unset);
}

test "dory Metal prompt cache rules snap both chat history and raw tails to prompt_rows" {
    const Stub = struct {
        fn bytes(_: *anyopaque, _: u32) u64 {
            return 0;
        }
        fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
            return error.Unused;
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {}
        fn drop(_: *anyopaque, _: api.prompt_cache.Saved) void {}
    };
    var unused: u8 = 0;
    const vt: api.prompt_cache.Snapshots.VTable = .{
        .bytes = Stub.bytes,
        .save = Stub.save,
        .restore = Stub.restore,
        .drop = Stub.drop,
    };
    var store = api.prompt_cache.Store.init(std.testing.allocator, .{ .ptr = &unused, .vtable = &vt }, cacheRules(2048), 1 << 30);
    defer store.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const prompt = try arena.allocator().alloc(u32, 2570);
    for (prompt, 0..) |*t, i| t.* = @intCast(i);
    try std.testing.expectEqualSlices(u32, &.{2048}, try store.marks(arena.allocator(), prompt, 0, 2500, &.{}, &.{}, &.{}));
    try std.testing.expectEqualSlices(u32, &.{2048}, try store.marks(arena.allocator(), prompt, 0, 0, &.{}, &.{}, &.{}));
    try std.testing.expectEqualSlices(u32, &.{}, try store.marks(arena.allocator(), prompt[0..1024], 0, 0, &.{}, &.{}, &.{}));
}
