//! Gemma 4 (31B, 12B, E4B) on the lane host: windows of up to 16 rows, several streams a forward, external drafts.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const vision_bridge = api.vision_bridge;
const tf = @import("tensorfold");
const g = tf.gemma4;
const lanes = tf.lanes;
const cache_fit = @import("cache_fit.zig");
const metal_admit = @import("metal_admit.zig");
const Resident = @import("resident.zig").Resident;

/// The context a stream gets without --context: attention's per-call scratch grows with it (pass --context for more).
const default_context = 32768;

/// --drafter loads z-lab's DFlash drafter (31B) or Google's MTP assistant (12B) in front of the engine.
pub const takes_drafter = true;

const disk = @import("gemma4_disk.zig");

pub const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io, // the image decoder's, on the HTTP thread
    model: *g.Model,
    metal: *g.backend.Metal,
    draft: ?*g.dflash.Drafter = null,
    assist: ?*g.assistant.Drafter = null,
    wrap: ?lanes.drafted.Drafted = null,
    warm: mtl.keepalive.Target = undefined, // the residency set's queue, for the lane host's idle ticker
    resident: ?Resident = null, // weights, scratches, the drafter's and the tower's buffers, wired between requests
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    disk_owner: ?*api.prompt_cache.rows.Rows,
    cache: ?api.prompt_cache.Store = null, // kept prompt states (--prompt-cache-gib 0: none)
    /// The image wrapper's tokens (--vision): begin, image, end, and each image's rows between the first and last.
    markers: [3]u32 = .{ 255999, 258880, 258882 },

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.cache) |*store| disk.close(h, store);
        if (h.host.elastic) |pool| pool.destroy(h.gpa);
        h.core.deinit();
        if (h.wrap) |*w| w.deinit();
        g.residency.drop(h);
        if (h.draft) |d| d.deinit();
        if (h.assist) |d| d.deinit();
        h.config.deinit(h.gpa);
        h.metal.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }
};

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const h = start(a, gpa, io, o, problem) catch |err| switch (err) {
        error.Refused => return null,
        else => return err,
    };
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

/// The host, or error.Refused once `problem` says why; either error path releases what was made before it.
fn start(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !*Host {
    const model = g.Model.loadVariant(gpa, io, o.dir, o.variant) catch |err| {
        if (err == error.GemmaE4bNotQualifiedWithTensorUnits) {
            problem.* = "Gemma 4 E4B is not qualified on chips with tensor units (M5); it runs on M1 to M4";
            return error.Refused;
        }
        problem.* = try std.fmt.allocPrint(a, "the native Gemma 4 engine cannot load this checkpoint ({s}): it serves Gemma 4 31B and 12B as MLX affine 2-6 or 8 bits in groups of 64, uniform or per module, Gemma 4 E4B as MLX per-layer linears bf16, and Gemma 4 E4B EXLR8 bit217/bit245/bit309", .{@errorName(err)});
        return error.Refused;
    };
    errdefer model.deinit();
    const window: i64 = o.context orelse @min(default_context, @as(i64, @intCast(model.config.context)));
    if (window < 1 or window > model.config.context) {
        problem.* = "--context must fit the Gemma 4 checkpoint's positive context window";
        return error.Refused;
    }
    if (o.vision != null) model.loadVision(io, o.dir) catch |err| switch (err) {
        error.NoGemmaVision => {
            if (model.exlr8 != null) {
                problem.* = "--vision: the documented E4B EXLR8 vision tower has no served Gemma image graph";
                return error.Refused;
            }
            const names = if (model.config.geo.unified()) "vision_embedder. and embed_vision. (tools/zig/gemma4_12b_convert.py keeps them)" else "vision_tower. and embed_vision.";
            problem.* = try std.fmt.allocPrint(a, "--vision: this Gemma 4 {s} checkpoint has no image input ({s} tensors)", .{ model.config.geo.name, names });
            return error.Refused;
        },
        else => return err,
    };
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.markers = .{ 255999, 258880, 258882 };
    h.metal = try g.backend.Metal.init(gpa, io, model, .{ .capacity = @intCast(window), .streams = @max(o.lanes, 2) });
    errdefer h.metal.deinit();
    try h.metal.measure(); // the depth rule prices drafts against the window forward's cost by rows
    h.draft = null;
    h.assist = null;
    h.wrap = null;
    h.resident = null;
    const draft_dir = if (o.drafts) o.drafter else null;
    if (draft_dir != null and model.config.geo.layer_input != 0) {
        problem.* = "--drafter: the Gemma 4 E4B has no drafter on Metal (the MTP assistant drafts for the 12B and DFlash for the 31B)";
        return error.Refused;
    }
    const assistant = if (draft_dir) |dir| g.assistant_weights.isAssistant(a, io, dir) catch false else false;
    if (draft_dir) |dir| if (assistant) {
        h.assist = g.assistant.Drafter.init(gpa, io, h.metal, dir) catch |err| {
            problem.* = if (err == error.AssistantForAnotherTarget)
                try std.fmt.allocPrint(a, "the Gemma 4 MTP assistant at {s} was trained on another target: its backbone width and key heads do not fit Gemma 4 {s} (google/gemma-4-12B-it-assistant drafts for the 12B only)", .{ dir, model.config.geo.name })
            else
                try std.fmt.allocPrint(a, "the native Gemma 4 engine cannot load the MTP assistant at {s} ({s}): it takes google/gemma-4-12B-it-assistant as released (bf16, no ordered embeddings)", .{ dir, @errorName(err) });
            return error.Refused;
        };
    } else {
        h.draft = g.dflash.Drafter.init(gpa, io, model, dir, .{ .capacity = @intCast(window) }) catch |err| {
            problem.* = if (err == error.DraftForAnotherTarget)
                try std.fmt.allocPrint(a, "the native Gemma 4 drafter cannot load {s}: its width or taps do not fit Gemma 4 {s} (DFlash drafts take z-lab/gemma-4-31B-it-DFlash on the 31B only)", .{ dir, model.config.geo.name })
            else
                try std.fmt.allocPrint(a, "the native Gemma 4 drafter cannot load {s} ({s}): it takes z-lab/gemma-4-31B-it-DFlash", .{ dir, @errorName(err) });
            return error.Refused;
        };
    };
    errdefer if (h.draft) |d| d.deinit();
    errdefer if (h.assist) |d| d.deinit();
    const drafter: ?lanes.drafter.Drafter = if (h.draft) |d| d.drafter() else if (h.assist) |d| d.drafter() else null;
    if (drafter) |d| h.wrap = try lanes.drafted.Drafted.init(gpa, h.metal.backend(), d);
    errdefer if (h.wrap) |*w| w.deinit();
    const served = try metal_admit.streams(a, "gemma4", g.state.cacheBytes(model.config.geo, @intCast(window)), metal_admit.room(model.device), o, @intCast(window), problem) orelse return error.Refused;
    h.metal.options.streams = @max(served, 2);
    const facts = if (h.wrap) |*w| w.facts(h.metal.facts()) else h.metal.facts();
    h.config = try lanes.Config.init(gpa, facts, g.state.max_rows, g.state.max_rows - 1);
    errdefer h.config.deinit(gpa);
    h.config.shared_grammar = drafter == null and (@import("sys").environment.read(bool, "TF_GEMMA4_SHARED_GRAMMAR", false) catch false);
    h.config.grammar_history = h.config.shared_grammar and (@import("sys").environment.read(bool, "TF_GEMMA4_GRAMMAR_HISTORY", false) catch false);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, if (h.wrap) |*w| w.backend() else h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    const vis: ?api.Vision = if (o.vision) |v| .{ .ctx = h, .prepare = prepareImage, .image_token = h.markers[1], .markers = &h.markers, .wrap = .{ h.markers[0], h.markers[2] }, .part_type = "image", .image_tokens = v.image_tokens, .max_images = v.max_images, .image_share = v.image_share, .explain = g.image_steps.decoderProblem } else null;
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = served, .context_window = @intCast(window), .prefill_step = resumeRows(model), .decode_share = o.decode_share, .draft_sources = .{ .drafter = if (drafter != null) .{ .kind = drafter.?.kind, .name = o.drafter_name orelse draft_dir orelse "" } else null }, .structures = true, .vision = vis });
    h.cache = null;
    h.disk_owner = null;
    try enableCache(h, a, o, served, @intCast(window), problem);
    errdefer if (h.cache) |*store| disk.close(h, store);
    try disk.attach(h, o, a, problem);
    h.host.prefix.discover = drafter == null and o.vision == null and (@import("sys").environment.read(u32, "TF_GEMMA4_FORK_PREFILL", 0) catch 0) == 1;
    const pool_path = @import("sys").environment.path("TENSORFOLD_GEMMA_CACHE_POOL", @import("sys").environment.rawText("TENSORFOLD_GEMMA_CACHE_POOL")) catch {
        problem.* = "TENSORFOLD_GEMMA_CACHE_POOL: expected an absolute local pool directory, unset or blank";
        return error.Refused;
    };
    if (pool_path) |path| api.LaneHost.Elastic.attach(&h.host, path) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "TENSORFOLD_GEMMA_CACHE_POOL could not reserve its minimum ({s}). Use an initialized pool and a text-only conversation store without --spill-gib.", .{@errorName(err)});
        return error.Refused;
    };
    errdefer if (h.host.elastic) |pool| pool.destroy(h.gpa);
    h.warm = .{ .queue = model.queue };
    g.residency.hold(h) catch |err| std.log.warn("gemma4: no residency set ({s}); the first request after an idle second re-wires the weights", .{@errorName(err)});
    errdefer g.residency.drop(h);
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start(); // the host's lists are empty until its thread runs, so a failed start leaves nothing to free
    std.log.info("gemma4: Gemma 4 {s}, context {d} tokens, {d} streams{s}{s}", .{ model.config.geo.name, window, @max(served, 2), if (h.draft != null) ", DFlash drafts" else if (h.assist != null) ", MTP assistant drafts" else "", if (vis != null) ", images" else "" });
    return h;
}

/// The prompt cache's copies of a stream: the target's caches at a mark (backend.zig), and the drafter's context there.
const Snaps = struct {
    const M = g.backend.Metal;
    fn host(ptr: *anyopaque) *Host {
        return @ptrCast(@alignCast(ptr));
    }
    fn bytes(ptr: *anyopaque, at: u32) u64 {
        const h = host(ptr);
        return M.snapBytes(h.metal, at) + if (h.draft) |d| d.keptBytes(at) else 0;
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const h = host(ptr);
        const saved = try M.snapSave(h.metal, owner, at);
        if (h.draft) |d| d.keepLane(@ptrCast(@alignCast(owner.?)), @ptrCast(@alignCast(saved))) catch |err| {
            M.snapDrop(h.metal, saved);
            return err;
        };
        return saved;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores; // the prompt pass restores, before its first chunk
    }
    fn drop(ptr: *anyopaque, saved: *anyopaque) void {
        M.snapDrop(host(ptr).metal, saved);
    }
};

/// The prompt step and resume grid. MLX E4B windows are not a chunk's own arithmetic. EXLR8 stays on chunks.
fn resumeRows(model: *g.Model) u32 {
    const windows = model.exlr8 == null and model.config.geo.layer_input != 0;
    return if (windows) g.state.prompt_rows else g.state.chunk_rows;
}

/// Prompt reuse in what 70% of RAM leaves beside the streams' caches (16 GiB by default), at planned chunk starts.
fn enableCache(h: *Host, a: std.mem.Allocator, o: api.Open, served: u32, window: usize, problem: *[]const u8) !void {
    // the default stays the size it had while the linears' shard bytes were resident: no default cell gets slower
    const later = reserved(@as(u64, @max(served, 2)) * g.state.cacheBytes(h.model.config.geo, window), h.model.released(), o.prompt_cache_gib);
    const room = h.model.device.maxWorkingSet() -| h.model.device.allocated() -| (8 << 30) -| later;
    var why: []const u8 = "";
    const plan = cache_fit.budgetBeside(o.prompt_cache_gib, o.prompt_cache_over_cap, room, later, a, &why, "") catch |err| switch (err) {
        error.CacheOverCap => {
            problem.* = why;
            return error.Refused;
        },
        else => return err,
    };
    if (plan.budget_bytes == 0) return;
    // Keep and resume only where the request's steps start, on resumeRows' grid.
    const rules: api.prompt_cache.Rules = .{ .planned = true, .grid = resumeRows(h.model), .min_prompt = 0 };
    h.cache = api.prompt_cache.Store.init(h.gpa, .{ .ptr = h, .vtable = &.{
        .bytes = Snaps.bytes,
        .save = Snaps.save,
        .restore = Snaps.restore,
        .drop = Snaps.drop,
        .rows = &disk.image,
    } }, rules, plan.budget_bytes);
    _ = try h.cache.?.enableLosslessRam(.auto);
    h.host.cache = &h.cache.?;
    h.host.info_.prompt_cache = true;
    h.host.info_.prompt_cache_plan = plan;
}

/// Memory the budget counts beside the load: the streams' caches, and for the default the bytes this load released.
fn reserved(streams: u64, released: u64, gib: ?f64) u64 {
    return streams + if (gib == null) released else 0;
}

test "the default prompt-cache budget counts the released bytes as still held; an explicit budget is unchanged" {
    const GiB: u64 = 1 << 30;
    const cap: u64 = 36 * GiB / 100 * cache_fit.SHARE_PERCENT; // a 36 GB Mac
    const streams = 2 * GiB + GiB / 2;
    const released = 11 * GiB + GiB / 3; // the 12B 4-bit's shard span and row copies
    const now = 7 * GiB + GiB / 2; // the footprint once loaded, without them
    const before = try cache_fit.fitUnderDefault(cap, now + released + streams, null, false, null);
    const after = try cache_fit.fitUnderDefault(cap, now + reserved(streams, released, null), null, false, null);
    try std.testing.expectEqual(before.budget, after.budget);
    try std.testing.expect(after.budget < (try cache_fit.fitUnderDefault(cap, now + streams, null, false, null)).budget);
    try std.testing.expectEqual(streams, reserved(streams, released, 4));
    try std.testing.expectEqual(streams, reserved(streams, released, 0));
}

/// Info.vision's prepare (on the HTTP thread); the template writes <|image|> alone: the server adds boi and eoi.
fn prepareImage(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
    const h: *Host = @ptrCast(@alignCast(ctx));
    return vision_bridge.preparedImage(try g.image_steps.prepare(h.io, a, bytes, max_tokens, h.model.vision.?.layout()));
}
