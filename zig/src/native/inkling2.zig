//! Inkling 2 Mini on Metal: text and images, with exact prompt reuse and budgeted stream state.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const lanes = @import("lanes");
const cache_room = api.cache_room;
const lane_host = api.lane_host_setup;
const load_budget = @import("../core/load_budget.zig");
const vision_bridge = api.vision_bridge;
const Model = @import("../families/inkling2/metal/model.zig").Model;
const st = @import("../families/inkling2/metal/state.zig");
const backend = @import("../families/inkling2/metal/backend.zig");
const dspark = @import("../families/inkling2/metal/dspark.zig");
const dspark_host = @import("../families/inkling2/dspark_lanes.zig");
const admit = @import("../families/inkling2/metal/admit.zig");
const vision = @import("../families/inkling2/metal/vision.zig");
const dflash2 = @import("../families/inkling2/metal/dflash2.zig");
const semiar = @import("../families/inkling2/metal/semiar.zig");
const dflash2_state = @import("../families/inkling2/metal/dflash2_state.zig");
const drafter_meta = @import("../families/inkling2/drafter_metadata.zig");
const snapshot = @import("../families/inkling2/metal/snapshot.zig");
const inkling2_disk = @import("inkling2_disk.zig");

pub const AttachedDrafter = union(enum) {
    dspark: *dspark.Drafter,
    dflash2: *dflash2.Drafter,
    semiar: *semiar.Drafter,

    fn deinit(a: AttachedDrafter) void {
        switch (a) {
            inline else => |d| d.deinit(),
        }
    }
    fn kind(a: AttachedDrafter) []const u8 {
        return switch (a) {
            .dspark => "DSpark",
            .dflash2 => "DFlash2",
            .semiar => "Semi-AR",
        };
    }
    fn fixedBytes(a: AttachedDrafter) u64 {
        return switch (a) {
            .dspark => |d| d.fixedBytes() + dspark.Drafter.scoreBytes(0, d.units.held()),
            inline .dflash2, .semiar => |d| d.fixedBytes(),
        };
    }
    pub fn streamFixed(a: AttachedDrafter) u64 {
        return switch (a) {
            .dspark => dspark_host.fit().fixed,
            .dflash2 => dflash2.streamBytes(),
            .semiar => |d| d.streamBytes(),
        };
    }
    pub fn streamToken(a: AttachedDrafter) u64 {
        return if (a == .dspark) dspark_host.fit().lane else 0;
    }
    pub fn sharedToken(a: AttachedDrafter) u64 {
        if (a != .dspark) return 0;
        const units = a.dspark.units.held();
        return dspark.Drafter.scoreBytes(1, units) - dspark.Drafter.scoreBytes(0, units);
    }
    pub fn reservedBytes(a: AttachedDrafter, streams: u64, window: usize) u64 {
        return switch (a) {
            .dspark => |d| streams * dspark_host.laneBytes(window) + dspark.Drafter.scoreBytes(window, d.units.held()) - dspark.Drafter.scoreBytes(0, d.units.held()),
            .dflash2, .semiar => streams * a.streamFixed(),
        };
    }
    fn iface(a: AttachedDrafter) lanes.drafter.Drafter {
        return switch (a) {
            inline else => |d| d.drafter(),
        };
    }
};
const q4 = @import("../families/inkling2/metal/draft_head_q4.zig");

pub const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *Model,
    metal: *backend.Metal,
    drafter: ?AttachedDrafter = null,
    drafted: ?lanes.drafted.Drafted = null,
    vision: ?*vision.Tower = null,
    markers: [1]u32 = undefined,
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
        const disk = if (h.cache) |*store| store.disk else null;
        if (h.cache) |*store| store.deinit();
        if (disk) |r| r.deinit();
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
        return vision_bridge.preparedImage(try vision.prepare(h.io, a, bytes, cap));
    }
};

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.cfg_enabled or o.cfg_batched) return "inkling2_loop: classifier-free guidance is unsupported; images need --vision and audio is unsupported";
    if (o.loops != null) return "inkling2_loop: the model has exactly three core passes; --loops cannot override them";
    if (o.mtp_drafts != null or o.mtp_confidence != null) return "inkling2_loop: use --drafter for the checkpoint's DSpark head; external draft controls remain unsupported";
    if (o.precision != null) return "inkling2_loop: the checkpoint's NVFP4, MXFP8 and BF16 arithmetic is fixed; serve without --precision";
    if (o.speed_up != null) return "inkling2_loop: this Metal engine serves one Mac; --speed-up is unsupported";
    if ((o.learn != null) != o.learn_conversations) return "inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations";
    if (o.prompt_cache_gib) |g| if (!std.math.isFinite(g) or g < 0 or g > 1024 * 1024) return "inkling2_loop: --prompt-cache-gib must be a finite, nonnegative budget";
    if (drafterDirectory(o) != null and o.drafter_bits != 0 and o.drafter_bits != 4)
        return "inkling2_loop: --drafter-bits takes 0 (bf16) or 4 (q4 for DFlash2)";
    return null;
}

fn drafterDirectory(o: api.Open) ?[]const u8 {
    return if (o.drafts) o.drafter else null;
}

fn contextProblem(window: i64, fits: usize) ?[]const u8 {
    if (window < 1) return "inkling2_loop: --context must be at least one token, and the selected context must fit the Metal state budget";
    if (window > fits) return "inkling2_loop: --context exceeds the largest window this Mac can afford beside the checkpoint and DSpark state";
    return null;
}

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const inkling2_exl3 = @import("inkling2_exl3.zig");
    if (inkling2_exl3.shouldHandle(a, io, o.dir, o)) return inkling2_exl3.open(a, gpa, io, o, problem);
    if (refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    const gpu_tokens = try @import("sys").environment.read(bool, "TF_INK2_GPU_TOKENS", (backend.Options{ .capacity = 0, .budget = 0 }).gpu_tokens);
    _ = q4.enabled() catch {
        const sys = @import("sys");
        problem.* = try sys.environment.describe(a, q4.env_name, sys.environment.rawText(q4.env_name) orelse "");
        return null;
    };
    const drafter_dir = drafterDirectory(o);
    const drafter_kind: ?drafter_meta.Kind = if (drafter_dir) |dir| drafter_meta.classify(gpa, io, dir) else null;
    const semi_options = if (drafter_kind == .semiar) semiar.Options.read() catch |err| {
        problem.* = try std.fmt.allocPrint(a, "--drafter: invalid Semi-AR settings ({s})", .{@errorName(err)});
        return null;
    } else null;
    var admitted = @import("../families/inkling2/metal/admission.zig").admitDir(gpa, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the native Inkling 2 Mini engine cannot load this checkpoint ({s})", .{@errorName(err)});
        return null;
    };
    defer admitted.deinit(gpa);
    if (@import("../families/inkling2/base_eos.zig").visionAdmissionRefusal(&admitted.config, o.vision != null)) |text_only| {
        problem.* = text_only;
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const model = Model.load(gpa, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the native Inkling 2 Mini engine cannot load this checkpoint ({s})", .{@errorName(err)});
        return null;
    };
    const init_streams: u64 = @max(o.lanes, 1);
    errdefer model.deinit();
    if (drafter_dir != null and model.config.quant != .modelopt_nvfp4) {
        problem.* = "--drafter: Inkling 2 Mini requires an NVFP4 target checkpoint";
        model.deinit();
        return null;
    }
    const drafter: ?AttachedDrafter = if (drafter_dir) |dir| blk: {
        if (semi_options) |opts| {
            const sa = semiar.Drafter.init(gpa, io, model, o.dir, dir, opts, @intCast(@max(o.lanes, 1))) catch |err| {
                problem.* = try std.fmt.allocPrint(a, "--drafter: Inkling 2 Mini Semi-AR cannot load {s} ({s})", .{ dir, @errorName(err) });
                model.deinit();
                return null;
            };
            break :blk .{ .semiar = sa };
        }
        if (drafter_kind == .dflash2) {
            const batch_streams: usize = @intCast(@min(init_streams, dflash2.max_batch_streams));
            const df = dflash2.Drafter.initForTarget(gpa, io, model.device, model, o.dir, dir, o.drafter_bits, batch_streams) catch |err| {
                problem.* = try std.fmt.allocPrint(a, "--drafter: Inkling 2 Mini DFlash2 cannot load {s} ({s})", .{ dir, @errorName(err) });
                model.deinit();
                return null;
            };
            break :blk .{ .dflash2 = df };
        }
        const ds = dspark.Drafter.initForTarget(gpa, io, model.device, model, o.dir, dir) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "--drafter: Inkling 2 Mini DSpark cannot load {s} ({s})", .{ dir, @errorName(err) });
            model.deinit();
            return null;
        };
        break :blk .{ .dspark = ds };
    } else null;
    errdefer if (drafter) |d| d.deinit();
    const tower = if (o.vision) |v| vision.Tower.load(gpa, io, o.dir, model.device, model.queue, &model.config, .{ .max_tokens = v.image_tokens }) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Inkling 2 Mini cannot load its image tower ({s})", .{@errorName(err)});
        if (drafter) |d| d.deinit();
        model.deinit();
        return null;
    } else null;
    errdefer if (tower) |t| t.deinit();
    const image_rows: u64 = if (o.vision) |v| @as(u64, v.image_tokens) * st.hidden * 2 else 0;
    const ram = lane_host.hostRamBytes();
    const scratch: u64 = st.scratchBytes(st.batch_rows) + st.scratchBytes(st.prompt_rows);
    const load_limit_text = @import("sys").getenv("INKLING2_LOAD_LIMIT_GB");
    const requested_streams: u64 = @max(o.lanes, 1);
    const min_window: usize = if (o.context) |w| (if (w >= 1 and w <= model.config.text.max_context) @intCast(w) else 1) else 1;
    const draft_fixed = if (drafter) |d| d.streamFixed() else 0;
    const draft_token = if (drafter) |d| d.streamToken() else 0;
    const draft_shared_token = if (drafter) |d| d.sharedToken() else 0;
    const image_bytes: u64 = if (tower) |t| t.bytes() + image_rows else 0;
    const base_other_resident = model.residentBytes() + scratch + image_bytes;
    if (drafter) |d| {
        switch (d) {
            .dspark => |ds| {
                const base_resident = base_other_resident + ds.fixedBytes() + dspark.Drafter.scoreBytes(0, ds.units.held());
                const base_budget = cacheBudget(ram, model.device.maxWorkingSet(), load_limit_text, base_resident) catch {
                    if (tower) |t| t.deinit();
                    d.deinit();
                    model.deinit();
                    problem.* = "INKLING2_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 75% of RAM";
                    return null;
                };
                const min_need = contextStateBytes(min_window, requested_streams, draft_fixed, draft_token, draft_shared_token);
                try ds.weights.enableDraftHeadQ4(model, min_need, base_budget);
            },
            .dflash2 => |df| {
                const base_resident = base_other_resident + df.fixedBytes();
                const base_budget = cacheBudget(ram, model.device.maxWorkingSet(), load_limit_text, base_resident) catch {
                    if (tower) |t| t.deinit();
                    d.deinit();
                    model.deinit();
                    problem.* = "INKLING2_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 75% of RAM";
                    return null;
                };
                const min_need = contextStateBytes(min_window, requested_streams, draft_fixed, draft_token, draft_shared_token);
                try df.enableDraftHeadQ4(min_need, base_budget);
            },
            .semiar => {},
        }
    }
    const resident = model.residentBytes() + scratch + if (drafter) |d| d.fixedBytes() else 0;
    const budget = cacheBudget(ram, model.device.maxWorkingSet(), load_limit_text, resident + image_bytes) catch {
        if (tower) |t| t.deinit();
        if (drafter) |d| d.deinit();
        model.deinit();
        problem.* = "INKLING2_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 75% of RAM";
        return null;
    };
    const selected = admission.plan(budget, model.config.text.max_context, o, draft_fixed, draft_token, draft_shared_token);
    const streams = selected.streams;
    const fits = selected.fits;
    const window = selected.window;
    if (contextProblem(window, fits)) |why| {
        if (tower) |t| t.deinit();
        if (drafter) |d| d.deinit();
        model.deinit();
        problem.* = why;
        return null;
    }
    const is_dspark = drafter != null and drafter.? == .dspark;
    const units = is_dspark and drafter.?.dspark.units.held();
    var demand = admit.demandAt(resident, @intCast(window), is_dspark, units);
    if (drafter) |d| if (d != .dspark) {
        demand.stream += d.streamFixed();
    };
    std.log.info("inkling2_loop: {d:.1} GiB for stream and prompt state, context up to {d} tokens; {d} streams ask {d:.2} GiB ({d:.2} GiB weights, dense layers and scratch, {d} x {d:.2} GiB a stream, {d:.2} GiB shared)", .{ inGib(budget), window, streams, inGib(demand.of(streams)), inGib(demand.fixed), streams, inGib(demand.stream), inGib(demand.shared) });
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.drafter = drafter;
    h.vision = tower;
    h.markers = .{model.config.image_token};
    const reserved = if (drafter) |d| d.reservedBytes(streams, @intCast(window)) else 0;
    if (reserved > budget) return error.DSparkReservationExceeded;
    h.metal = try backend.Metal.init(gpa, model, .{ .capacity = @intCast(window), .streams = @intCast(streams), .copy_drafts = o.drafts, .budget = budget - reserved, .gpu_tokens = gpu_tokens, .images = if (tower != null) .{ .ctx = h, .encode = Host.encode } else null });
    errdefer h.metal.deinit();
    try h.metal.warm();
    h.drafted = null;
    h.warm = .{ .queue = model.queue };
    if (drafter) |d| {
        try h.metal.measure();
        switch (d) {
            .dspark => |ds| {
                try ds.setContext(@intCast(window));
                try ds.warm(@intCast(streams));
                h.metal.drafter = .{ .dspark = ds };
            },
            .dflash2 => |df| h.metal.drafter = .{ .dflash2 = df },
            .semiar => |sa| {
                try sa.warm(@intCast(streams));
                h.metal.drafter = .{ .semiar = sa };
            },
        }
        h.drafted = try lanes.drafted.Drafted.init(gpa, h.metal.backend(), d.iface());
        h.drafted.?.first_rows = true;
    }
    errdefer if (h.drafted) |*d| d.deinit();
    const facts = if (h.drafted) |*d| d.facts(h.metal.facts()) else h.metal.facts();
    h.config = try lanes.Config.init(gpa, facts, st.window_rows, st.window_rows - 1);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, if (h.drafted) |*d| d.backend() else h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = @intCast(streams), .context_window = @intCast(window), .prefill_step = h.metal.prefill_rows, .decode_share = o.decode_share, .structures = true, .logprobs = true, .draft_sources = .{ .drafter = if (drafter) |d| .{ .kind = d.kind(), .name = o.drafter_name orelse drafter_dir.? } else null } });
    if (o.vision) |v| h.host.info_.vision = .{ .ctx = h, .prepare = Host.prepare, .image_token = model.config.image_token, .markers = &h.markers, .part_type = "image", .image_tokens = v.image_tokens, .max_images = v.max_images, .explain = vision.problem };
    h.cache = null;
    errdefer {
        const disk = if (h.cache) |*store| store.disk else null;
        if (h.cache) |*store| store.deinit();
        if (disk) |r| r.deinit();
    }
    h.cache_cap = promptCacheCap(o.prompt_cache_gib, budget);
    if (h.cache_cap > 0) {
        const needs_snapshot = inkling2_disk.needsDrafterState(h.metal.drafter);
        const kv_splice = kv.on(try @import("sys").environment.read(bool, "TF_INK2_KV_SPLICE", false), needs_snapshot);
        const kv_splice_zero = if (kv_splice) try @import("sys").environment.read(bool, "TF_INK2_KV_SPLICE_ZERO", false) else false;
        const disk_wanted = o.learn != null and o.learn_conversations;
        const disk_on = inkling2_disk.on(disk_wanted, needs_snapshot);
        if (disk_wanted and !disk_on) std.log.warn("inkling2_loop: --prompt-cache-disk is off with the {s} drafter: disk states hold no drafter state; prompt cache stays in RAM", .{drafter.?.kind()});
        h.metal.shared_snapshots = disk_on;
        const rules = kv.rules(h.metal.prefill_rows, kv_splice, kv_splice_zero);
        lane_host.attachPromptCacheWithVtable(Host, h, gpa, budget - reserved, if (disk_on) inkling2_disk.vtable(kv_splice) else kv.vtable(kv_splice), rules);
        if (disk_on) {
            const id = try inkling2_disk.identity(a, io, o.dir, h.metal);
            _ = try api.prompt_cache.rows.attach(gpa, &h.cache.?, .{
                .root = o.learn.?,
                .identity = id,
                .cap = inkling2_disk.gibBytes(o.learn_gib),
                .floor = inkling2_disk.gibBytes(o.learn_min_free_gib),
                .daily = inkling2_disk.gibBytes(o.learn_daily_gib),
                .max_age_s = o.learn_max_age_s,
                .reclaim_others = o.learn_reclaim_others,
                .lookahead = rules.lookahead,
                .planned = rules.planned,
                .grid = rules.grid,
                .spill = o.spill,
                .slots = if (o.keep) |k| @as(usize, @intCast(@max(k, 0))) else null,
            });
            std.log.info("inkling2_loop: persistent NVMe prompt cache enabled at {s} (id=0x{x:0>16}, shared unified snapshots)", .{ o.learn.?, id });
        }
    }
    return try lane_host.start(h, Host.close);
}

pub const DFlash2Setup = struct {
    budget: u64,
    fits: usize,
    window: i64,
};

pub fn setupDFlash2DraftHeadAndContext(
    df: *dflash2.Drafter,
    ram: u64,
    working_set: u64,
    load_limit_text: ?[]const u8,
    base_other_resident: u64,
    streams: u64,
    asked_context: ?i64,
    max_context: u32,
    problem: *[]const u8,
) !?DFlash2Setup {
    const base_resident = base_other_resident + df.fixedBytes();
    const base_budget = cacheBudget(ram, working_set, load_limit_text, base_resident) catch {
        problem.* = "INKLING2_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 75% of RAM";
        return null;
    };
    const min_window: usize = if (asked_context) |w| (if (w >= 1 and w <= max_context) @intCast(w) else 1) else 1;
    const min_need = contextStateBytes(min_window, streams, dflash2.streamBytes(), 0, 0);
    try df.enableDraftHeadQ4(min_need, base_budget);
    const resident = base_other_resident + df.fixedBytes();
    const budget = cacheBudget(ram, working_set, load_limit_text, resident) catch {
        problem.* = "INKLING2_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 75% of RAM";
        return null;
    };
    const fits = longest(budget, max_context, streams, dflash2.streamBytes(), 0, 0);
    const window: i64 = asked_context orelse @intCast(fits);
    if (contextProblem(window, fits)) |why| {
        problem.* = why;
        return null;
    }
    return .{ .budget = budget, .fits = fits, .window = window };
}

fn inGib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

pub fn cacheBudget(ram: u64, working_set: u64, text: ?[]const u8, resident: u64) error{BadLoadLimit}!u64 {
    return load_budget.cachesFrom(try load_budget.limitCapped(ram, working_set, text), resident, load_budget.margin);
}

const admission = @import("inkling2_admission.zig");
const kv = @import("inkling2_kv_splice.zig");
pub const contextStateBytes = admission.contextStateBytes;
pub const longest = admission.longest;

pub fn promptCacheCap(prompt_cache_gib: ?f64, budget: u64) u64 {
    return if (prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else budget;
}

test "Inkling native admission keeps DSpark opt-in and refuses learned modes" {
    var o: api.Open = .{ .dir = "checkpoint", .model_type = "inkling2_loop" };
    try std.testing.expect(o.drafts);
    try std.testing.expect(refusal(o) == null);
    try std.testing.expect(drafterDirectory(o) == null);
    o.drafter = "checkpoint";
    try std.testing.expectEqualStrings("checkpoint", drafterDirectory(o).?);
    o.drafts = false;
    try std.testing.expect(drafterDirectory(o) == null);
    o.speed_up = "distributed";
    try std.testing.expect(refusal(o) != null);
    o.speed_up = null;
    o.learn = "learned";
    try std.testing.expect(refusal(o) != null);
    // --prompt-cache-disk DIR sets both learn and learn_conversations: admitted on Metal.
    o.learn_conversations = true;
    try std.testing.expect(refusal(o) == null);
    o.learn = null;
    try std.testing.expect(refusal(o) != null);
    o.learn_conversations = false;
    try std.testing.expect(contextProblem(0, 10) != null);
    try std.testing.expect(contextProblem(-1, 10) != null);
    try std.testing.expect(contextProblem(11, 10) != null);
    try std.testing.expect(contextProblem(10, 10) == null);
}

test "Inkling native admission serves images under --vision and still refuses guidance" {
    var o: api.Open = .{ .dir = "checkpoint", .model_type = "inkling2_loop", .vision = .{} };
    try std.testing.expect(refusal(o) == null);
    o.cfg_enabled = true;
    try std.testing.expect(refusal(o) != null);
}

test "Inkling native open publishes the exact admission refusal" {
    var problem: []const u8 = "not published";
    const o: api.Open = .{ .dir = "unused", .model_type = "inkling2_loop", .learn_conversations = true };
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations", problem);
}

test "Inkling native admission charges a fixed BF16 Semi-AR lane even when the target window grows" {
    var sa: semiar.Drafter = undefined;
    const d: AttachedDrafter = .{ .semiar = &sa };
    try std.testing.expectEqual(@as(u64, 42_458_432), d.streamFixed());
    try std.testing.expectEqual(3 * d.streamFixed(), d.reservedBytes(3, 32768));
    try std.testing.expectEqual(d.reservedBytes(3, 4096), d.reservedBytes(3, 32768));
}

test "Inkling native open refuses malformed TF_INKLING2_DRAFT_HEAD_Q4 before checkpoint access" {
    const sys = @import("sys");
    const saved = sys.environment.rawText("TF_INKLING2_DRAFT_HEAD_Q4");
    const saved_copy = if (saved) |val| try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}", .{val}, 0) else null;
    defer {
        if (saved_copy) |val| {
            _ = sys.env.setenv("TF_INKLING2_DRAFT_HEAD_Q4", val.ptr, 1);
            std.testing.allocator.free(val);
        } else {
            _ = sys.env.unsetenv("TF_INKLING2_DRAFT_HEAD_Q4");
        }
    }
    _ = sys.env.setenv("TF_INKLING2_DRAFT_HEAD_Q4", "bogus", 1);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var problem: []const u8 = "not published";
    const o: api.Open = .{ .dir = "unused", .model_type = "inkling2_loop" };
    try std.testing.expect((try open(arena.allocator(), std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expect(std.mem.indexOf(u8, problem, "TF_INKLING2_DRAFT_HEAD_Q4") != null);
}

test "Inkling native open releases DSpark when the later context admission refuses (TF_INKLING2_METAL_DIR, TF_INKLING2_DSPARK_DIR)" {
    const dir = @import("sys").getenv("TF_INKLING2_METAL_DIR") orelse return error.SkipZigTest;
    const drafter_dir = @import("sys").getenv("TF_INKLING2_DSPARK_DIR") orelse return error.SkipZigTest;
    var problem: []const u8 = "not published";
    var o: api.Open = .{ .dir = dir, .model_type = "inkling2_loop", .context = 0, .drafter = drafter_dir };
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: --context must be at least one token, and the selected context must fit the Metal state budget", problem);
    o.context = std.math.maxInt(i64);
    problem = "not published";
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: --context exceeds the largest window this Mac can afford beside the checkpoint and DSpark state", problem);
    // Null skips errdefer; omitting explicit deinit leaks allocations caught by std.testing.allocator.
}

test "Inkling native open unwinds DSpark when the later Host allocation fails (TF_INKLING2_METAL_DIR, TF_INKLING2_DSPARK_DIR)" {
    const Fault = struct {
        drafter_allocated: bool = false,
        host_failed: bool = false,

        fn allocator(f: *@This()) std.mem.Allocator {
            return .{ .ptr = f, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
        }
        fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            if (f.drafter_allocated and len == @sizeOf(Host)) {
                f.host_failed = true;
                return null;
            }
            const memory = std.testing.allocator.rawAlloc(len, alignment, ra) orelse return null;
            if (len == @sizeOf(dspark.Drafter)) f.drafter_allocated = true;
            return memory;
        }
        fn resize(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) bool {
            return std.testing.allocator.rawResize(memory, alignment, len, ra);
        }
        fn remap(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) ?[*]u8 {
            return std.testing.allocator.rawRemap(memory, alignment, len, ra);
        }
        fn free(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
            std.testing.allocator.rawFree(memory, alignment, ra);
        }
    };
    const dir = @import("sys").getenv("TF_INKLING2_METAL_DIR") orelse return error.SkipZigTest;
    const drafter_dir = @import("sys").getenv("TF_INKLING2_DSPARK_DIR") orelse return error.SkipZigTest;
    var fault: Fault = .{};
    var problem: []const u8 = "";
    const o: api.Open = .{ .dir = dir, .model_type = "inkling2_loop", .context = 1, .lanes = 1, .drafter = drafter_dir };
    try std.testing.expectError(error.OutOfMemory, open(std.testing.allocator, fault.allocator(), std.testing.io, o, &problem));
    try std.testing.expect(fault.drafter_allocated and fault.host_failed);
    // Removing errdefer leaks DSpark and its weights in std.testing.allocator.
}

test "Inkling native load limit clamps before integer conversion" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(8_000_000_000 - 5 * gib, try cacheBudget(16 * gib, 14 * gib, "8", 3 * gib));
    try std.testing.expectEqual(9 * gib, try cacheBudget(16 * gib, 14 * gib, "1e30", 3 * gib));
    try std.testing.expectEqual(0, try cacheBudget(4 * gib, 4 * gib, null, 3 * gib));
    for ([_][]const u8{ "0", "-1", "nan", "inf", "bad" }) |text| {
        try std.testing.expectError(error.BadLoadLimit, cacheBudget(16 * gib, 14 * gib, text, 3 * gib));
    }
}

test "Inkling native longest context accounts target, streams and shared draft scores" {
    const budget = 2 * st.cacheBytes(7) + 2 * (11 + 7 * 13) + 7 * 17;
    try std.testing.expectEqual(@as(usize, 7), longest(budget, 8, 2, 11, 13, 17));
    try std.testing.expectEqual(@as(usize, 0), longest(st.cacheBytes(1) - 1, 8, 1, 0, 0, 0));
    // A stream's bytes are within the ring's slack of its fixed bytes and a token's bytes a token, never under.
    const token = dspark.Drafter.tokenBytes();
    const fixed = dspark.Drafter.streamBytes(0) + dspark.Drafter.ring_slack * token;
    for ([_]usize{ 1, 127, 128, 129, 4096, 262144 }) |n| {
        const bound = fixed + n * token;
        try std.testing.expect(bound >= dspark.Drafter.streamBytes(n));
        try std.testing.expect(bound - dspark.Drafter.streamBytes(n) <= dspark.Drafter.ring_slack * token);
    }
    // 36 GiB hold the whole window for one target + eight drafted streams; eight full streams price every target cache.
    const shared = dspark.Drafter.scoreBytes(1, true) - dspark.Drafter.scoreBytes(0, true);
    try std.testing.expectEqual(@as(usize, 262144), longest(36 << 30, 262144, 1, 8 * fixed, 8 * token, shared));
    try std.testing.expectEqual(@as(usize, 262144), longest(contextStateBytes(262144, 8, fixed, token, shared), 262144, 8, fixed, token, shared));
    // Without the tensor units' store the drafter shares nothing, as on main, so a budget's longest context is main's.
    const bare = dspark.Drafter.scoreBytes(1, false) - dspark.Drafter.scoreBytes(0, false);
    try std.testing.expectEqual(@as(u64, 0), bare);
    try std.testing.expectEqual(longest(20 << 30, 262144, 8, fixed, token, 0), longest(20 << 30, 262144, 8, fixed, token, bare));
}

test "Inkling native automatic admission reduces DFlash2 streams to the complete fit" {
    const df: AttachedDrafter = .{ .dflash2 = undefined };
    const budget = contextStateBytes(1, 8, df.streamFixed(), df.streamToken(), df.sharedToken());
    try std.testing.expect(contextStateBytes(1, 64, df.streamFixed(), df.streamToken(), df.sharedToken()) > budget);
    const automatic = @import("automatic_lanes").fitting(budget, 0, 1, 64, false, st.cacheBytes(1) + df.streamFixed(), df.streamToken(), df.sharedToken());
    try std.testing.expectEqual(@as(u64, 8), automatic);
    try std.testing.expect(longest(budget, 256, automatic, df.streamFixed(), df.streamToken(), df.sharedToken()) >= 1);
    const explicit = @import("automatic_lanes").fitting(budget, 0, 1, 64, true, st.cacheBytes(1) + df.streamFixed(), df.streamToken(), df.sharedToken());
    try std.testing.expectEqual(@as(u64, 64), explicit);
    try std.testing.expectEqual(@as(usize, 0), longest(budget, 256, explicit, df.streamFixed(), df.streamToken(), df.sharedToken()));
}

test {
    _ = @import("inkling2_dflash2_test.zig");
}
