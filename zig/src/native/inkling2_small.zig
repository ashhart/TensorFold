//! Inkling 2 Small EXL3 on Metal: text and images, with exact prompt reuse, budgeted stream state and DSpark.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const lanes = @import("lanes");
const cache_room = api.cache_room;
const cfg = @import("../families/inkling2/config.zig");
const exl3_pack = @import("../families/inkling2/exl3_pack.zig");
const Model = @import("../families/inkling2/metal/small_model.zig").Model;
const st = @import("../families/inkling2/metal/small_state.zig");
const backend = @import("../families/inkling2/metal/small_backend.zig");
const dspark = @import("../families/inkling2/metal/small_dspark.zig");
const vision = @import("../families/inkling2/metal/vision.zig");

const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *Model,
    metal: *backend.Metal,
    drafter: ?*dspark.Drafter = null,
    vision: ?*vision.Tower = null,
    markers: [1]u32 = .{cfg.default_image_token},
    drafted: ?lanes.drafted.Drafted = null,
    warm: mtl.keepalive.Target,
    clock: lanes.backend.WallClock,
    config: lanes.Config = undefined,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null,
    cache_cap: u64 = 0,

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        h.config.deinit(h.gpa);
        if (h.drafted) |*d| d.deinit();
        if (h.drafter) |d| d.deinit();
        h.metal.deinit();
        if (h.vision) |v| v.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }

    fn encode(ctx: *anyopaque, image: lanes.stream.Image) !mtl.Buffer {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const tower = h.vision orelse return error.InklingVisionDisabled;
        return tower.encodeInput(image.pixels, image.gh, image.gw);
    }

    fn prepare(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, cap: u32) !api.PreparedImage {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const p = try vision.prepare(h.io, a, bytes, cap);
        return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
    }
};

pub fn refusal(o: api.Open) ?[]const u8 {
    if (exl3_pack.refusal(.{
        .vision = o.vision != null,
        .cfg = o.cfg_enabled or o.cfg_batched,
        .loops = o.loops,
        .precision = if (o.precision) |p| @tagName(p) else null,
    })) |why| return why;
    if (o.mtp_drafts != null or o.mtp_confidence != null) return "inkling2: use --drafter for the checkpoint's DSpark head; external draft controls remain unsupported";
    if (o.speed_up != null) return "inkling2: this Metal engine serves one Mac; --speed-up is unsupported";
    if (o.learn != null or o.learn_conversations) return "inkling2: learned disk states are not implemented; serve without --learn and --learn-conversations";
    if (o.record != null) return "inkling2: --record is unsupported for Small EXL3";
    if (o.glp != null) return "inkling2: --glp steering is unsupported for Small EXL3";
    if (o.prompt_cache_gib) |g| if (!std.math.isFinite(g) or g < 0 or g > 1024 * 1024) return "inkling2: --prompt-cache-gib must be a finite, nonnegative budget";
    return null;
}

fn drafterDirectory(o: api.Open) ?[]const u8 {
    return if (o.drafts) o.drafter else null;
}

fn contextProblem(window: i64, fits: usize) ?[]const u8 {
    if (window < 1) return "inkling2: --context must be at least one token, and the selected context must fit the Metal state budget";
    if (window > fits) return "inkling2: --context exceeds the largest window this Mac can afford beside the Small EXL3 checkpoint and DSpark state";
    return null;
}

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const model = Model.load(gpa, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the native Inkling 2 Small EXL3 engine cannot load this checkpoint ({s})", .{@errorName(err)});
        return null;
    };
    errdefer model.deinit();
    const drafter_dir = drafterDirectory(o);
    const drafter = if (drafter_dir) |dir| dspark.Drafter.init(gpa, io, model.device, model, dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "--drafter: Inkling 2 Small DSpark cannot load {s} ({s})", .{ dir, @errorName(err) });
        model.deinit();
        return null;
    } else null;
    errdefer if (drafter) |d| d.deinit();
    const tower = if (o.vision) |v| blk: {
        if (!model.config.has_vision) {
            if (drafter) |d| d.deinit();
            model.deinit();
            problem.* = "inkling2: --vision requires a checkpoint with vision_config";
            return null;
        }
        break :blk vision.Tower.load(gpa, io, o.dir, model.device, model.queue, &model.config, .{ .max_tokens = v.image_tokens }) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "Inkling 2 Small cannot load its image tower ({s})", .{@errorName(err)});
            if (drafter) |d| d.deinit();
            model.deinit();
            return null;
        };
    } else null;
    errdefer if (tower) |t| t.deinit();

    var ram: u64 = 0;
    if (@import("builtin").os.tag.isDarwin()) {
        var len: usize = @sizeOf(u64);
        if (@import("sys").sysctlByName("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    }
    const image_rows: u64 = if (o.vision) |v| @as(u64, v.image_tokens) * st.hidden * 2 else 0;
    const image_bytes: u64 = if (tower) |t| t.bytes() + image_rows else 0;
    const scratch: u64 = st.scratchBytes(st.batch_rows) + st.scratchBytes(st.prompt_rows);
    const resident = model.residentBytes() + scratch + image_bytes + if (drafter) |d| d.fixedBytes() + dspark.Drafter.scoreBytes(0) else 0;
    const budget = cacheBudget(ram, model.device.maxWorkingSet(), @import("sys").getenv("INKLING2_LOAD_LIMIT_GB"), resident) catch {
        if (tower) |t| t.deinit();
        if (drafter) |d| d.deinit();
        model.deinit();
        problem.* = "INKLING2_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 75% of RAM";
        return null;
    };
    const streams: u64 = @max(o.lanes, 1);
    const draft_token = if (drafter != null) dspark.Drafter.tokenBytes() else 0;
    const draft_fixed = if (drafter != null) dspark.Drafter.streamBytes(0) + dspark.Drafter.ring_slack * draft_token else 0;
    const draft_shared_token = if (drafter != null) dspark.Drafter.scoreBytes(1) - dspark.Drafter.scoreBytes(0) else 0;
    const fits = longest(budget, model.config.text.max_context, streams, draft_fixed, draft_token, draft_shared_token);
    const window: i64 = o.context orelse @intCast(fits);
    if (contextProblem(window, fits)) |why| {
        if (tower) |t| t.deinit();
        if (drafter) |d| d.deinit();
        model.deinit();
        problem.* = why;
        return null;
    }
    std.log.info(
        "inkling2: {d:.1} GiB for stream and prompt state, context up to {d} tokens; {d} streams ({d:.2} GiB weights and scratch, {d:.2} GiB per stream)",
        .{ inGib(budget), window, streams, inGib(resident), inGib(st.cacheBytes(@intCast(window))) },
    );

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.drafter = drafter;
    h.vision = tower;
    h.markers = .{model.config.image_token};
    const reserved = if (drafter != null) streams * dspark.Drafter.streamBytes(@intCast(window)) + dspark.Drafter.scoreBytes(@intCast(window)) - dspark.Drafter.scoreBytes(0) else 0;
    if (reserved > budget) return error.DSparkReservationExceeded;
    h.metal = try backend.Metal.init(gpa, model, .{ .capacity = @intCast(window), .streams = @max(o.lanes, 1), .budget = budget - reserved, .images = if (tower != null) .{ .ctx = h, .encode = Host.encode } else null });
    errdefer h.metal.deinit();
    try h.metal.warm();
    h.drafted = null;
    h.warm = .{ .queue = model.queue };
    if (drafter) |d| {
        try h.metal.measure();
        try d.setContext(@intCast(window));
        try d.warm(@intCast(streams));
        h.metal.drafter = d;
        h.drafted = try lanes.drafted.Drafted.init(gpa, h.metal.backend(), d.drafter());
        h.drafted.?.first_rows = true;
    }
    errdefer if (h.drafted) |*d| d.deinit();
    const facts = if (h.drafted) |*d| d.facts(h.metal.facts()) else h.metal.facts();
    h.config = try lanes.Config.init(gpa, facts, st.window_rows, st.window_rows - 1);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, if (h.drafted) |*d| d.backend() else h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .lanes = o.lanes,
        .context_window = @intCast(window),
        .prefill_step = st.prompt_rows,
        .decode_share = o.decode_share,
        .structures = true,
        .logprobs = true,
        .draft_sources = .{ .drafter = if (drafter_dir) |dir| .{ .kind = "DSpark", .name = o.drafter_name orelse dir } else null },
    });
    if (o.vision) |v| h.host.info_.vision = .{ .ctx = h, .prepare = Host.prepare, .image_token = model.config.image_token, .markers = &h.markers, .part_type = "image", .image_tokens = v.image_tokens, .max_images = v.max_images, .explain = vision.problem };
    h.cache = null;
    h.cache_cap = if (o.prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else budget;
    if (h.cache_cap > 0) {
        const M = backend.Metal;
        const rules: api.prompt_cache.Rules = .{ .lookahead = 0, .planned = true, .grid = st.prompt_rows, .min_prompt = 0, .tail = true };
        h.cache = api.prompt_cache.Store.init(gpa, .{
            .ptr = h.metal,
            .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop },
        }, rules, @min(h.cache_cap, budget - reserved));
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
        h.metal.room = .{ .ctx = h, .fit = cache_room.fit(Host) };
    }
    errdefer if (h.cache) |*store| store.deinit();
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

fn inGib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

pub const cacheBudget = @import("inkling2.zig").cacheBudget;

pub fn longest(bytes: u64, most: u32, streams: u64, draft_fixed: u64, draft_token: u64, draft_shared_token: u64) usize {
    const one: u64 = st.cacheBytes(1) + streams * (draft_fixed + draft_token) + draft_shared_token;
    if (one > bytes) return 0;
    var lo: usize = 1;
    var hi: usize = most;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        const need = st.cacheBytes(mid) + streams * (draft_fixed + draft_token * @as(u64, @intCast(mid))) + draft_shared_token * @as(u64, @intCast(mid));
        if (need <= bytes) lo = mid else hi = mid - 1;
    }
    return lo;
}

test "inkling2 small: native admission keeps DSpark opt-in and refuses unsupported flags before load" {
    var o: api.Open = .{ .dir = "checkpoint", .model_type = "inkling2" };
    try std.testing.expect(refusal(o) == null);
    try std.testing.expect(drafterDirectory(o) == null);
    o.drafter = "checkpoint";
    try std.testing.expect(refusal(o) == null);
    try std.testing.expectEqualStrings("checkpoint", drafterDirectory(o).?);
    o.drafts = false;
    try std.testing.expect(drafterDirectory(o) == null);
    o.drafts = true;
    o.drafter = null;
    o.vision = .{};
    try std.testing.expect(refusal(o) == null);
    o.vision = null;
    o.cfg_enabled = true;
    try std.testing.expect(refusal(o) != null);
    o.cfg_enabled = false;
    o.loops = 3;
    try std.testing.expect(refusal(o) != null);
    o.loops = null;
    o.precision = .full;
    try std.testing.expect(refusal(o) != null);
    o.precision = null;
    o.speed_up = "pair.json";
    try std.testing.expect(refusal(o) != null);
    o.speed_up = null;
    o.learn = "disk";
    try std.testing.expect(refusal(o) != null);
    o.learn = null;
    o.learn_conversations = true;
    try std.testing.expect(refusal(o) != null);
    o.learn_conversations = false;
    o.mtp_drafts = 4;
    try std.testing.expect(refusal(o) != null);
    o.mtp_drafts = null;
    o.mtp_confidence = 0.5;
    try std.testing.expect(refusal(o) != null);
    o.mtp_confidence = null;
    o.record = "rows";
    try std.testing.expect(refusal(o) != null);
    o.record = null;
    o.prompt_cache_gib = -1.0;
    try std.testing.expect(refusal(o) != null);
    o.prompt_cache_gib = std.math.nan(f64);
    try std.testing.expect(refusal(o) != null);
    o.prompt_cache_gib = std.math.inf(f64);
    try std.testing.expect(refusal(o) != null);
    o.prompt_cache_gib = 1024 * 1024 + 1;
    try std.testing.expect(refusal(o) != null);
    o.prompt_cache_gib = 0;
    try std.testing.expect(refusal(o) == null);
    o.prompt_cache_gib = null;
    try std.testing.expect(contextProblem(0, 10) != null);
    try std.testing.expect(contextProblem(-1, 10) != null);
    try std.testing.expect(contextProblem(11, 10) != null);
    try std.testing.expect(contextProblem(10, 10) == null);
    var why: []const u8 = "";
    o.slide = true;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    why = "";
    try std.testing.expect((try open(arena.allocator(), std.testing.allocator, std.testing.io, o, &why)) == null);
    try std.testing.expect(std.mem.indexOf(u8, why, "--slide") != null);
}

test "inkling2 small: cache budget and longest context account for target and DSpark state" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(220_000_000_000 - 192 * gib, try cacheBudget(256 * gib, 240 * gib, "220", 190 * gib));
    try std.testing.expectError(error.BadLoadLimit, cacheBudget(256 * gib, 240 * gib, "0", 190 * gib));
    try std.testing.expectEqual(@as(usize, 0), longest(st.cacheBytes(1) - 1, 1024, 1, 0, 0, 0));
    try std.testing.expectEqual(@as(usize, 64), longest(st.cacheBytes(64), 1024, 1, 0, 0, 0));
    const budget = st.cacheBytes(7) + 2 * (11 + 7 * 13) + 7 * 17;
    try std.testing.expectEqual(@as(usize, 7), longest(budget, 8, 2, 11, 13, 17));
    const dt = dspark.Drafter.tokenBytes();
    const df = dspark.Drafter.streamBytes(0) + dspark.Drafter.ring_slack * dt;
    try std.testing.expectEqual(@as(u64, 4096), dt);
    try std.testing.expect(longest(35 * gib, 1_048_576, 2, df, dt, 0) >= 262_144);
}
