//! Inkling 2 Mini EXL3 on Metal: text and images, with exact prompt reuse and budgeted stream state.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const lanes = @import("lanes");
const Model = @import("../families/inkling2/metal_exl3/model.zig").Model;
const cfg = @import("../families/inkling2/config.zig");
const st = @import("../families/inkling2/metal_exl3/state.zig");
const backend = @import("../families/inkling2/metal_exl3/backend.zig");
const vision = @import("../families/inkling2/metal_exl3/vision.zig");
const dspark = @import("../families/inkling2/metal_exl3/dspark.zig");
const dflash2 = @import("../families/inkling2/metal_exl3/dflash2.zig");
const sidecar = @import("../families/inkling2/drafter_sidecar.zig");

/// A loaded drafter of either kind behind one interface: the opener's accounting and the backend's snap hooks.
const Draft = union(enum) {
    dspark: *dspark.Drafter,
    dflash2: *dflash2.Drafter,

    fn deinit(d: Draft) void {
        switch (d) {
            inline else => |x| x.deinit(),
        }
    }
    fn fixedBytes(d: Draft) u64 {
        return switch (d) {
            inline else => |x| x.fixedBytes(),
        };
    }
    fn streamBytes(d: Draft, capacity: usize) u64 {
        return switch (d) {
            .dspark => dspark.Drafter.streamBytes(capacity),
            .dflash2 => |x| x.streamBytes(capacity),
        };
    }
    fn tokenBytes(d: Draft) u64 {
        return switch (d) {
            .dspark => dspark.Drafter.tokenBytes(),
            .dflash2 => dflash2.Drafter.tokenBytes(),
        };
    }
    fn ringSlack(d: Draft) u64 {
        return switch (d) {
            .dspark => dspark.Drafter.ring_slack,
            .dflash2 => dflash2.Drafter.ring_slack,
        };
    }
    fn scoreBytes(d: Draft, capacity: usize) u64 {
        return switch (d) {
            .dspark => dspark.Drafter.scoreBytes(capacity),
            .dflash2 => dflash2.Drafter.scoreBytes(capacity),
        };
    }
    fn setContext(d: Draft, window: u32) !void {
        return switch (d) {
            inline else => |x| x.setContext(window),
        };
    }
    fn measure(d: Draft) !void {
        return switch (d) {
            inline else => |x| x.measure(),
        };
    }
    fn drafter(d: Draft) lanes.drafter.Drafter {
        return switch (d) {
            inline else => |x| x.drafter(),
        };
    }
    fn metalDrafter(d: Draft) backend.Drafter {
        return switch (d) {
            .dspark => |x| .{ .dspark = x },
            .dflash2 => |x| .{ .dflash2 = x },
        };
    }
    fn kind(d: Draft) []const u8 {
        return switch (d) {
            .dspark => "DSpark",
            .dflash2 => "DFlash2",
        };
    }
};

pub const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *Model,
    metal: *backend.Metal,
    drafter: ?Draft = null,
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
    if (o.cfg_enabled or o.cfg_batched) return "inkling2_loop: classifier-free guidance is unsupported; images need --vision and audio is unsupported";
    if (o.loops != null) return "inkling2_loop: the model has exactly three core passes; --loops cannot override them";
    if (o.mtp_drafts != null or o.mtp_confidence != null) return "inkling2_loop: use --drafter for the checkpoint's DSpark head; external draft controls remain unsupported";
    if (o.precision != null) return "inkling2_loop: the checkpoint's NVFP4, MXFP8 and BF16 arithmetic is fixed; serve without --precision";
    if (o.speed_up != null) return "inkling2_loop: this Metal engine serves one Mac; --speed-up is unsupported";
    if (o.learn != null or o.learn_conversations) return "inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations";
    if (o.prompt_cache_gib) |g| if (!std.math.isFinite(g) or g < 0 or g > 1024 * 1024) return "inkling2_loop: --prompt-cache-gib must be a finite, nonnegative budget";
    return null;
}

pub fn loadProblem(a: std.mem.Allocator, err: anyerror) ![]const u8 {
    return try std.fmt.allocPrint(a, "the native Inkling 2 Mini engine cannot load this checkpoint ({s})", .{@errorName(err)});
}

pub fn drafterDirectory(o: api.Open) ?[]const u8 {
    return if (o.drafts) o.drafter else null;
}

/// Whether --drafter's directory is a DFlash2 checkpoint: its config parses as one.
fn drafterIsDFlash2(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const forced = @import("sys").environment.rawText("TF_INK_DRAFTER") orelse "";
    if (std.mem.eql(u8, forced, "dspark")) return false;
    if (std.mem.eql(u8, forced, "dflash2")) return true;
    return dflash2.Drafter.detect(gpa, io, dir);
}

pub fn contextProblem(window: i64, fits: usize) ?[]const u8 {
    if (window < 1) return "inkling2_loop: --context must be at least one token, and the selected context must fit the Metal state budget";
    if (window > fits) return "inkling2_loop: --context exceeds the largest window this Mac can afford beside the checkpoint and DSpark state";
    return null;
}

const profile = @import("inkling2_exl3_profile.zig");
pub const shouldHandle = profile.shouldHandle;

fn hostRamBytes() u64 {
    var ram: u64 = 0;
    if (comptime @import("builtin").os.tag.isDarwin()) {
        var len: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    }
    return ram;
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
    const resolved_draft = try sidecar.resolve(a, io, o.dir, o.drafter, o.drafter_name, o.drafts);
    var drafter_dir = resolved_draft.dir;
    const ram = hostRamBytes();
    const tensor_units = if (mtl.Device.init()) |dev| blk: {
        defer dev.deinit();
        break :blk dev.tensorUnits();
    } else |_| false;
    const prof = try profile.Profile.fromEnv(a, io, o.dir, drafter_dir, tensor_units, ram);
    const draft_gate: u32 = if (prof.draft_max_lanes == 0) 0 else std.math.add(u32, prof.draft_max_lanes, 1) catch {
        problem.* = "TF_INK_DRAFT_MAX_LANES is not a stream count: give a nonnegative integer, or unset it to draft every round";
        return null;
    };
    const drafter_is_df2 = if (drafter_dir) |dir| drafterIsDFlash2(gpa, io, dir) else false;
    const model = Model.loadWith(gpa, io, o.dir, .{ .profile = prof, .keep_bf16_unembed = drafter_dir != null and !drafter_is_df2, .defer_close_shards = drafter_is_df2 }) catch |err| {
        problem.* = try loadProblem(a, err);
        return null;
    };
    errdefer model.deinit();
    const visits: usize = model.weight_plan.n_visits;
    var drafter: ?Draft = if (drafter_dir) |dir| blk: {
        if (drafter_is_df2) {
            // DFlash2's target_layer_ids {5,23,41} name hidden states after those layers.
            model.tap_cache_slots = .{ 6, 24, 42 };
            if (o.drafter_bits != 0) std.log.info("inkling2_loop: --drafter-bits {d} is not wired for DFlash2 on Metal; loading bf16", .{o.drafter_bits});
            const d = dflash2.Drafter.initWith(gpa, io, model.device, model, dir, prof) catch |err| {
                if (resolved_draft.automatic) {
                    std.log.warn("inkling2_loop: bundled DFlash2 sidecar {s} did not load ({s}); serving plain", .{ dir, @errorName(err) });
                    drafter_dir = null;
                    break :blk null;
                }
                problem.* = try std.fmt.allocPrint(a, "--drafter: Inkling 2 Mini DFlash2 cannot load {s} ({s})", .{ dir, @errorName(err) });
                model.deinit();
                return null;
            };
            break :blk .{ .dflash2 = d };
        }
        const d = dspark.Drafter.init(gpa, io, model.device, model, dir) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "--drafter: Inkling 2 Mini DSpark cannot load {s} ({s})", .{ dir, @errorName(err) });
            model.deinit();
            return null;
        };
        break :blk .{ .dspark = d };
    } else null;
    errdefer if (drafter) |d| d.deinit();
    model.finishLoad();
    const tower = if (o.vision) |v| vision.Tower.load(gpa, io, o.dir, model.device, model.queue, &model.config, .{ .max_tokens = v.image_tokens }) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Inkling 2 Mini cannot load its image tower ({s})", .{@errorName(err)});
        if (drafter) |d| d.deinit();
        model.deinit();
        return null;
    } else null;
    errdefer if (tower) |t| t.deinit();
    const image_rows: u64 = if (o.vision) |v| @as(u64, v.image_tokens) * st.hidden * 2 else 0;
    const image_bytes: u64 = if (tower) |t| t.bytes() + image_rows else 0;
    const scratch: u64 = st.scratchBytesFor(st.batch_rows, st.max_attention_stride, visits) + st.scratchBytesWith(model.prompt_rows, st.max_attention_stride, visits, model.loop.canOtf(), model.attention.prompt_nax != null);
    var resident = model.residentBytes() + scratch + image_bytes + if (drafter) |d| d.fixedBytes() + d.scoreBytes(0) else 0;
    const limit_text = @import("sys").getenv("INKLING2_LOAD_LIMIT_GB");
    var budget = cacheBudget(ram, model.device.maxWorkingSet(), limit_text, resident) catch {
        if (tower) |t| t.deinit();
        if (drafter) |d| d.deinit();
        model.deinit();
        problem.* = "INKLING2_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 75% of RAM";
        return null;
    };
    const lanes_n: u32 = effectiveLanes(o.lanes, o.lanes_fixed, ram);
    if (lanes_n != @max(o.lanes, 1)) std.log.info("inkling2_loop: capping default parallel streams to {d} on {d:.0} GiB Mac (pass --parallel N to override)", .{ lanes_n, @as(f64, @floatFromInt(ram)) / (1 << 30) });
    const streams: u64 = lanes_n;
    const draft_token = if (drafter) |d| d.tokenBytes() else 0;
    const draft_fixed = if (drafter) |d| d.streamBytes(0) + d.ringSlack() * draft_token else 0;
    const draft_shared_token = if (drafter) |d| d.scoreBytes(1) - d.scoreBytes(0) else 0;
    var fits = longestForRing(visits, model.slidingRing(), budget, model.config.text.max_context, streams, draft_fixed, draft_token, draft_shared_token);
    if (ram > 0 and ram <= 18 * profile.gib and resolved_draft.automatic and drafter != null and fits < 4096) {
        std.log.warn("inkling2_loop: bundled DFlash2 leaves only {d} context tokens on this {d:.0} GiB Mac ({d} streams); serving plain", .{ fits, @as(f64, @floatFromInt(ram)) / (1 << 30), lanes_n });
        drafter.?.deinit();
        drafter = null;
        drafter_dir = null;
        model.tap_cache_slots = .{ 5, 23, 41 };
        resident = model.residentBytes() + scratch + image_bytes;
        budget = cacheBudget(ram, model.device.maxWorkingSet(), limit_text, resident) catch unreachable;
        fits = longestForRing(visits, model.slidingRing(), budget, model.config.text.max_context, streams, 0, 0, 0);
    }
    const window: i64 = o.context orelse @intCast(fits);
    if (contextProblem(window, fits)) |why| {
        if (tower) |t| t.deinit();
        if (drafter) |d| d.deinit();
        model.deinit();
        problem.* = why;
        return null;
    }
    std.log.info("inkling2_loop: {d:.1} GiB for stream and prompt state, context up to {d} tokens", .{ @as(f64, @floatFromInt(budget)) / (1 << 30), window });
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.drafter = drafter;
    h.vision = tower;
    h.markers = .{model.config.image_token};
    const reserved = if (drafter) |d| streams * d.streamBytes(@intCast(window)) + d.scoreBytes(@intCast(window)) - d.scoreBytes(0) else 0;
    if (reserved > budget) return error.DSparkReservationExceeded;
    const pool_budget = budget - reserved;
    const active_lanes = poolCappedLanes(lanes_n, pool_budget, visits, model.slidingRing(), @intCast(window));
    if (active_lanes < lanes_n) std.log.info("inkling2_loop: capping parallel lanes from {d} to {d} to fit {d:.2} GiB stream-state pool", .{ lanes_n, active_lanes, @as(f64, @floatFromInt(pool_budget)) / (1 << 30) });
    var metal_prof = prof;
    metal_prof.df2_vocab = null;
    h.metal = try backend.Metal.init(gpa, model, .{ .capacity = @intCast(window), .streams = active_lanes, .budget = pool_budget, .images = if (tower != null) .{ .ctx = h, .encode = Host.encode } else null, .profile = metal_prof });
    errdefer h.metal.deinit();
    try h.metal.warm();
    h.drafted = null;
    h.warm = .{ .queue = model.queue };
    if (drafter) |d| {
        try d.setContext(@intCast(window));
        h.metal.drafter = d.metalDrafter();
        try d.measure();
        h.drafted = try lanes.drafted.Drafted.init(gpa, h.metal.backend(), d.drafter());
        h.drafted.?.first_rows = true;
        if (d == .dflash2 and d.dflash2.fuse_cb) {
            h.drafted.?.held_on_target = true;
            h.metal.fuse_cb = true;
        }
    }
    errdefer if (h.drafted) |*d| d.deinit();
    var facts = if (h.drafted) |*d| d.facts(h.metal.facts()) else h.metal.facts();
    facts.plain_streams = draft_gate;
    h.config = try lanes.Config.init(gpa, facts, st.window_rows, st.window_rows - 1);
    if (draft_gate > 0) std.log.info("inkling2_loop: rounds of {d} or more drafted streams decode plain (TF_INK_DRAFT_MAX_LANES)", .{draft_gate});
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, if (h.drafted) |*d| d.backend() else h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    const named: ?api.DraftSources.Named = if (drafter_dir) |dir| .{ .kind = drafter.?.kind(), .name = o.drafter_name orelse dir } else null;
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = active_lanes, .context_window = @intCast(window), .prefill_step = @intCast(model.prompt_rows), .decode_share = o.decode_share, .structures = true, .logprobs = true, .draft_sources = .{ .drafter = named } });
    if (o.vision) |v| h.host.info_.vision = .{ .ctx = h, .prepare = Host.prepare, .image_token = model.config.image_token, .markers = &h.markers, .part_type = "image", .image_tokens = v.image_tokens, .max_images = v.max_images, .explain = vision.problem };
    h.cache = null;
    h.cache_cap = if (o.prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else budget;
    if (h.cache_cap > 0) {
        const M = backend.Metal;
        const rules: api.prompt_cache.Rules = .{ .lookahead = 0, .planned = true, .grid = @intCast(model.prompt_rows), .min_prompt = 0 };
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h.metal, .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop } }, rules, @min(h.cache_cap, budget - reserved));
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
        h.metal.room = .{ .ctx = h, .fit = fitCache };
    }
    errdefer if (h.cache) |*store| store.deinit();
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

/// Caps unfixed default lanes to 2 on <= 18 GiB Macs so bundled DFlash2 fits comfortably alongside KV state.
pub fn effectiveLanes(requested: u32, lanes_fixed: bool, ram_bytes: u64) u32 {
    const base = @max(requested, 1);
    if (!lanes_fixed and ram_bytes > 0 and ram_bytes <= 18 * profile.gib) return @min(base, 2);
    return base;
}

/// Per-lane short-request token budget used when sizing active lanes against the stream-state pool.
const lane_pool_sizing_tokens: usize = 1024;

/// Caps concurrent lanes to how many `min(window, lane_pool_sizing_tokens)`-token streams fit in `pool_budget`.
pub fn poolCappedLanes(lanes_n: u32, pool_budget: u64, visits: usize, ring_slots: usize, window: usize) u32 {
    const base = @max(lanes_n, 1);
    const per_stream: u64 = st.cacheBytesForRing(@min(@max(window, 1), lane_pool_sizing_tokens), visits, ring_slots);
    if (per_stream == 0) return base;
    const fit: u32 = @intCast(@min(@as(u64, base), pool_budget / per_stream));
    return @max(@as(u32, 1), fit);
}

pub fn draftGateWidth(text: []const u8) error{BadDraftGate}!u32 {
    const value = std.mem.trim(u8, text, " \t");
    if (value.len == 0) return 0;
    const n = std.fmt.parseInt(u32, value, 10) catch return error.BadDraftGate;
    if (n == 0) return 0;
    return std.math.add(u32, n, 1) catch return error.BadDraftGate;
}

pub fn cacheBudget(ram: u64, working_set: u64, text: ?[]const u8, resident: u64) error{BadLoadLimit}!u64 {
    const gib: u64 = 1 << 30;
    const value = std.mem.trim(u8, text orelse "", " \t");
    const auto_small = value.len == 0 and ram > 0 and ram <= 18 * gib;
    var limit: u64 = @intFromFloat(@as(f64, @floatFromInt(ram)) * 0.75);
    if (auto_small and working_set > 0) {
        limit = @min(limit, working_set);
    }
    if (value.len > 0) {
        const gb = std.fmt.parseFloat(f64, value) catch return error.BadLoadLimit;
        if (!std.math.isFinite(gb) or gb <= 0) return error.BadLoadLimit;
        const cap = @min(ram, working_set);
        const bytes = gb * 1e9;
        limit = if (bytes >= @as(f64, @floatFromInt(cap))) cap else @intFromFloat(bytes);
    }
    const margin: u64 = if (auto_small) 512 << 20 else 2 << 30;
    return if (limit > resident + margin) limit - resident - margin else 0;
}

pub fn longest(bytes: u64, most: u32, streams: u64, draft_fixed: u64, draft_token: u64, draft_shared_token: u64) usize {
    return longestFor(st.visit_slots, bytes, most, streams, draft_fixed, draft_token, draft_shared_token);
}

/// The longest context whose state fits `bytes` for a plan of `visits` visits.
pub fn longestFor(visits: usize, bytes: u64, most: u32, streams: u64, draft_fixed: u64, draft_token: u64, draft_shared_token: u64) usize {
    return longestForRing(visits, st.sliding_ring, bytes, most, streams, draft_fixed, draft_token, draft_shared_token);
}

pub fn longestForRing(visits: usize, ring_slots: usize, bytes: u64, most: u32, streams: u64, draft_fixed: u64, draft_token: u64, draft_shared_token: u64) usize {
    const one: u64 = st.cacheBytesForRing(1, visits, ring_slots) + streams * (draft_fixed + draft_token) + draft_shared_token;
    if (one > bytes) return 0;
    var lo: usize = 1;
    var hi: usize = most;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        const need = st.cacheBytesForRing(mid, visits, ring_slots) + streams * (draft_fixed + draft_token * @as(u64, @intCast(mid))) + draft_shared_token * @as(u64, @intCast(mid));
        if (need <= bytes) lo = mid else hi = mid - 1;
    }
    return lo;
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

test "inkling2 poolCappedLanes caps explicit --parallel 8 on 16 GiB stream-state pool" {
    const gib: u64 = 1 << 30;
    const ring16 = st.slidingRingFor(128);
    const pool_16g: u64 = (12 * gib) / 10; // 1.2 GiB stream-state pool on 16 GiB Mac
    try std.testing.expectEqual(@as(u32, 5), poolCappedLanes(8, pool_16g, st.visit_slots, ring16, 24_000));
    try std.testing.expectEqual(@as(u32, 4), poolCappedLanes(4, pool_16g, st.visit_slots, ring16, 24_000));
    try std.testing.expectEqual(@as(u32, 1), poolCappedLanes(8, 0, st.visit_slots, ring16, 24_000));
    const ring24 = st.slidingRingFor(512);
    try std.testing.expectEqual(@as(u32, 8), poolCappedLanes(8, 4 * gib, st.visit_slots, ring24, 100_000));
}

test {
    _ = profile;
    _ = @import("../families/inkling2/metal_exl3/model_weights.zig");
    _ = @import("inkling2_exl3_test.zig");
}
