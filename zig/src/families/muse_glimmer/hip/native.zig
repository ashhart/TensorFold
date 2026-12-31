//! Muse Glimmer 1.5 (ModelOpt NVFP4) for the native HIP server: one rank, text, lossless W4A16 + verbatim BF16 KV.
const std = @import("std");
const hip = @import("hip");
const api = @import("engine_api");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const eng = @import("engine.zig");
const Hip = @import("lanes.zig").Hip;
const max_images = @import("lanes.zig").max_images;
const vision = @import("muse_glimmer_hip_vision");
const mdraft = @import("draft.zig");

pub const model_type = "muse_glimmer";
pub const also_model_types: []const []const u8 = &.{"muse_glimmer_text"};
pub const formats: []const []const u8 = &.{"modelopt-nvfp4"};
pub const default_context: i64 = 32768;
/// The lane core asks for whole prompts; the family cuts them into chunks of its own (Hip.reach).
pub const prefill_step: u32 = 0;
pub const slide_refusal = "--slide: Muse Glimmer on HIP has no Sliding Weights learner";
pub const confidence_refusal = "--mtp-confidence: Muse Glimmer has no MTP head; its drafts come from a DFlash-2 drafter";
pub const tp_refusal = "--tp: Muse Glimmer on HIP runs on one GPU; serve with --tp 1";
/// --drafter takes the DFlash-2 assistant (Muse-Glimmer-1.5-30B-NVFP4-assistant, NVFP4 or BF16).
pub const takes_drafter = true;

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1) return tp_refusal;
    if (o.mtp_drafts) |n| if (n > 0) return "--mtp-drafts: Muse Glimmer has no MTP head";
    if (o.precision != null) return "--precision: Muse Glimmer's NVFP4 arithmetic on HIP is fixed (W4A16); serve without --precision";
    if (o.prompt_int8) return "--prompt-precision int8: Muse Glimmer's prompt products keep the checkpoint's arithmetic on HIP";
    return null;
}

const Owned = struct {
    gpa: std.mem.Allocator,
    e: *eng.Engine,
    h: *Hip,
    taps: ?*mdraft.Taps = null,
    draft: ?*serve.draft.Draft = null,
    costs: serve.costs.Costs = .{},
    startup: []const u8,
    tower: ?*vision.Tower = null,
    offer: vision.Offer = undefined,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32 = eng.round_rows,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    streams: usize,
    startup: []const u8,
    offer: serve.Offer,
    /// The DFlash-2 drafter --drafter loaded, its taps already filling the streams' rings (null: none).
    drafter: ?lanes.drafter.Drafter = null,
};

fn refuse(a: std.mem.Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) error{Refused} {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}

/// Tears down the vision tower only after proving the owning device context can be bound; otherwise retains it.
pub fn releaseTower(ctx: *const hip.Context, tower: ?*vision.Tower) void {
    const t = tower orelse return;
    ctx.makeCurrent() catch |err| {
        if (!@import("builtin").is_test) std.log.warn("muse_glimmer HIP release: context bind failed ({s}); retaining vision tower", .{@errorName(err)});
        return;
    };
    t.deinit();
}

fn release(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    own.e.ctx.makeCurrent() catch {};
    if (own.draft) |d| d.deinit();
    own.h.deinit();
    releaseTower(&own.e.ctx, own.tower);
    if (own.taps) |t| t.deinit();
    own.e.deinit();
    own.gpa.free(own.startup);
    own.gpa.destroy(own);
}

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: serve.Options, problem: *[]const u8) !Loaded {
    if (o.world != 1 or o.rank != 0 or dev.group != null) return refuse(a, problem, "{s}", .{tp_refusal});
    _ = eng.cacheAsked(o.cache_gib) catch return refuse(a, problem, "--prompt-cache-gib must be a finite number of GiB, 0 or more", .{});
    // Default 4096-row prompt chunks (narrows only to admit more streams); --policy prefill_step=N overrides.
    const want_chunk = if (dev.policy.prefill_step_set)
        @max(@as(usize, dev.policy.prefill_step), eng.round_rows)
    else
        @max(@as(usize, dev.policy.prefill_step), eng.default_chunk);
    // The drafter's config first: its weights and a stream's rings stay out of the caches' room.
    const dc: ?serve.draft_config.Config = if (o.drafter) |dd| serve.draft_config.Config.read(gpa, io, dd, mdraft.spec()) catch |err| return refuse(a, problem, "cannot load the drafter {s}: {s}", .{ dd, @errorName(err) }) else null;
    const spare: usize = if (o.drafter) |dd| mdraft.spareBytes(io, gpa, dd) catch |err| return refuse(a, problem, "cannot read the drafter {s}: {s}", .{ dd, @errorName(err) }) else 0;
    const stream_spare: usize = if (dc) |x| mdraft.streamBytes(x.n_taps, eng.round_rows) + x.ringBytes() else 0;
    const e = eng.Engine.open(gpa, io, dev, dir) catch |err| return refuse(a, problem, "cannot load Muse Glimmer on HIP: {s}", .{@import("sys").optional_libraries.explain(err) orelse @errorName(err)});
    errdefer e.deinit();
    // the image tower loads before the pages: they take what the device has left
    const tower: ?*vision.Tower = if (o.vision) |vo| blk: {
        if (vo.max_images == 0 or vo.max_images > max_images or vo.image_tokens == 0)
            return refuse(a, problem, "--vision: Muse Glimmer on HIP takes 1 to {d} images a request and a positive token budget", .{max_images});
        break :blk vision.Tower.open(gpa, io, &e.driver, e.stream, dir, .@"packed") catch |err| return refuse(a, problem, "--vision: cannot load Muse Glimmer's image tower on HIP: {s}", .{explainVision(err) orelse @errorName(err)});
    } else null;
    errdefer if (tower) |t| t.deinit();
    comptime std.debug.assert((vision.VisionConfig{}).text_hidden_size == @import("muse_glimmer_config").hidden);
    if (tower) |t| if (t.c.text_hidden_size != @import("muse_glimmer_config").hidden)
        return refuse(a, problem, "--vision: image tower projects to {d}, text hidden is {d}", .{ t.c.text_hidden_size, @import("muse_glimmer_config").hidden });
    // two prompts' image rows, tower scratch at max_tokens*4 patches, and rocBLAS workspace stay out of the pages
    const vision_spare: usize = if (tower) |t| visionSpare(&t.c, o.vision.?.image_tokens) else 0;
    e.size(.{ .window = o.window, .streams = o.streams, .chunk = want_chunk, .fixed = o.fixed, .narrow = !dev.policy.prefill_step_set, .cache_gib = o.cache_gib, .cache_slots = dev.policy.slots, .spare = spare + vision_spare, .stream_spare = stream_spare }) catch |err| return refuse(a, problem, "cannot fit Muse Glimmer's caches on HIP: {s}", .{@errorName(err)});
    const taps: ?*mdraft.Taps = if (dc) |x| mdraft.Taps.init(gpa, io, e, dir, x.tapLayers()) catch |err| return refuse(a, problem, "cannot make the drafter's tap rings: {s}", .{@errorName(err)}) else null;
    errdefer if (taps) |t| t.deinit();
    if (taps) |t| e.taps = t.sink();
    const h = try Hip.init(gpa, e);
    errdefer h.deinit();
    h.taps = taps;
    const d: ?*serve.draft.Draft = if (taps) |t| serve.draft.Draft.init(gpa, io, t.target(), o.drafter.?, @min(e.streams(), serve.draft.max_streams)) catch |err| return refuse(a, problem, "cannot load the drafter {s}: {s}", .{ o.drafter.?, @errorName(err) }) else null;
    errdefer if (d) |x| x.deinit();
    if (d) |x| try x.reserve(e.streams());
    if (d) |x| try x.timeHolds();
    _ = e.grow(vision_spare) catch |err| std.log.warn("muse_glimmer hip: the global pages stay as sized ({s})", .{@errorName(err)});
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .e = e, .h = h, .taps = taps, .draft = d, .startup = "" };
    if (tower) |t| {
        own.tower = t;
        own.offer = vision.Offer.init(t, io, .{ .image_tokens = o.vision.?.image_tokens, .max_images = o.vision.?.max_images });
        h.tower = t;
    }
    const plan = e.kv.plan;
    const startup = try std.fmt.allocPrint(gpa, "Muse Glimmer 1.5 NVFP4 (W4A16) on HIP {s}, device {d}; weights {d:.2} GiB; {d} streams at context {d}; KV pool {d} pages of 64 positions ({d} positions, {d:.2} GiB, bf16) shared by every stream, of {d:.2} GiB left after a {d:.2} GiB reserve, sliding rings {d:.2} GiB each; prompt chunks of {d} rows; prompt cache {d:.2} GiB of pinned host memory{s}{s}", .{
        hip.kernels.arch,
        dev.index,
        @as(f64, @floatFromInt(e.w.bytes)) / (1 << 30),
        e.streams(),
        e.window,
        plan.pages,
        @as(usize, plan.pages) * 64,
        @as(f64, @floatFromInt(plan.poolBytes())) / (1 << 30),
        @as(f64, @floatFromInt(e.budget.room)) / (1 << 30),
        @as(f64, @floatFromInt(e.budget.reserve)) / (1 << 30),
        @as(f64, @floatFromInt(plan.streamBytes())) / (1 << 30),
        e.chunk,
        @as(f64, @floatFromInt(e.cache_bytes)) / (1 << 30),
        if (own.tower != null) "; image tower (packed MXFP8/NVFP4)" else "",
        if (d != null) "; DFlash-2 drafter" else "",
    });
    errdefer gpa.free(startup);
    own.startup = startup;
    var facts = h.facts();
    if (d) |x| {
        mdraft.measure(e, dc.?.block, &own.costs) catch |err| return refuse(a, problem, "cannot time the verify windows: {s}", .{@errorName(err)});
        for (own.costs.window[0..own.costs.windows]) |w| x.setCost(w.width, w.ms);
        mdraft.applyCosts(&facts, &own.costs);
        for (own.costs.window[0..own.costs.windows]) |w| std.log.info("muse_glimmer HIP verify window {d} rows {d:.2} ms", .{ w.width, w.ms });
        for (own.costs.shared[0..own.costs.shareds]) |w| std.log.info("muse_glimmer HIP shared round {d} rows {d:.2} ms", .{ w.width, w.ms });
    }
    const offered: ?api.Vision = if (own.tower != null) visionOf(&own.offer, o.vision.?) else null;
    const drafter = if (d) |x| x.drafter() else null;
    return .{ .backend = h.backend(), .facts = facts, .ctx = own, .deinit = release, .streams = e.streams(), .startup = startup, .offer = .{
        .vision = offered,
        .cache = if (e.cache_bytes > 0) &h.store else null,
        .kept = if (e.cache_bytes > 0) h.kept() else null,
        .cache_capacity = .{ .budget_bytes = e.cache_bytes, .minimum_state_bytes = @import("snap.zig").bytes(1, h.tapRow()) },
        .admit = h.admit(),
    }, .drafter = drafter };
}

/// Device bytes held back from the KV pool for vision: two prompts' rows, lazy tower scratch, and rocBLAS workspace.
fn visionSpare(c: *const vision.Config, image_tokens: u32) usize {
    const max_tokens: u64 = @min(image_tokens, c.max_image_tokens);
    const image_rows: u64 = 2 * max_tokens * @import("muse_glimmer_config").hidden * 2;
    return @intCast(image_rows + vision.Scratch.of(c, max_tokens * 4).bytes + hip.blas.workspace_bytes);
}

/// The server's view of the tower: the image token run wrapped in <|image_start|> and <|image_end|>, as on CUDA.
fn visionOf(offer: *vision.Offer, vo: api.VisionOpen) api.Vision {
    const prepare = struct {
        fn f(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
            const x: *vision.Offer = @ptrCast(@alignCast(ctx));
            const p = try x.prepare(a, bytes, max_tokens);
            return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
        }
    }.f;
    return .{
        .ctx = offer,
        .prepare = prepare,
        .image_token = offer.marks.image,
        .markers = &offer.mark_ids,
        .wrap = .{ offer.marks.open, offer.marks.close },
        .part_type = vision.Offer.part_type,
        .image_tokens = offer.limits.image_tokens,
        .max_images = offer.limits.max_images,
        .image_share = vo.image_share,
        .explain = explainVision,
    };
}

pub fn explainVision(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.MuseGlimmerTextOnly => "this request contains images: serve Muse Glimmer 1.5 with --vision to load its image tower",
        error.TooManyImages => "Muse Glimmer 1.5 on HIP takes at most 8 images a request",
        error.VisionNotInCheckpoint => "this muse_glimmer checkpoint has no vision_config",
        error.MuseGlimmerHipNeedsGfx12 => "Muse Glimmer 1.5's HIP image tower requires a gfx12 (RDNA 4) GPU",
        error.VisionStagingOverflow => "Muse Glimmer 1.5's HIP image tower staging buffer cannot hold this checkpoint's projection",
        error.VisionStreamFaulted => "Muse Glimmer 1.5's HIP image tower stream failed to synchronize; restart the server",
        error.UnsupportedVisionWeight, error.UnsupportedVisionConfig => "this checkpoint's vision tower layout is not Muse Glimmer 1.5's (bf16, MXFP8 or W4A16 NVFP4 projections, head dim 96)",
        error.InvalidVisionGrid, error.InvalidVisionPixels => "an image's patch grid does not fit Muse Glimmer 1.5's 2x2 merge",
        else => vision.Offer.explain(err),
    };
}

pub fn follow(a: std.mem.Allocator, _: std.mem.Allocator, _: std.Io, _: hip.Device, _: []const u8, _: serve.Options, problem: *[]const u8) !void {
    return refuse(a, problem, "{s}", .{tp_refusal});
}

test "muse_glimmer hip native: refusals come before any load" {
    try std.testing.expectEqualStrings(tp_refusal, refusal(.{ .dir = "d", .model_type = model_type, .tp = 2 }).?);
    try std.testing.expect(refusal(.{ .dir = "d", .model_type = model_type, .mtp_drafts = 2 }) != null);
    try std.testing.expect(refusal(.{ .dir = "d", .model_type = model_type, .precision = .full }) != null);
    try std.testing.expect(refusal(.{ .dir = "d", .model_type = model_type, .prompt_int8 = true }) != null);
    try std.testing.expect(refusal(.{ .dir = "d", .model_type = model_type }) == null);
    try std.testing.expect(explainVision(error.MuseGlimmerTextOnly) != null);
    try std.testing.expect(explainVision(error.TooManyImages) != null);
    try std.testing.expect(explainVision(error.VisionNotInCheckpoint) != null);
    try std.testing.expect(explainVision(error.VisionStreamFaulted) != null);
    try std.testing.expect(explainVision(error.ImageTooSmall) != null);
    try std.testing.expect(explainVision(error.OutOfMemory) == null);
    const vc: vision.Config = .{};
    const full_spare = visionSpare(&vc, vc.max_image_tokens);
    try std.testing.expectEqual(full_spare, visionSpare(&vc, vc.max_image_tokens * 4));
    try std.testing.expect(full_spare > vision.Scratch.of(&vc, @as(u64, vc.max_image_tokens) * 4).bytes + hip.blas.workspace_bytes);
}
