//! Nemotron's CUDA engine, MTP head and lane backend behind the native family interface.
const std = @import("std");
const platform = @import("sys");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const state = @import("cuda_state.zig");
const Head = @import("cuda_mtp.zig").Head;
const Lanes = @import("cuda_lanes.zig").Cuda;
const lone = @import("cuda_lone.zig");
const reuse = @import("cuda_reuse.zig");
const pages_mod = @import("cuda_pages.zig");
const kv = @import("core").kv_pool;

pub const snap_bytes = reuse.bytes;
pub const snap_save = reuse.save;
pub const snap_restore = reuse.restore;
pub const snap_drop = reuse.drop;
pub const mongrel_kv = @import("cuda_mongrelkv.zig");

pub fn mongrelKvSupported(p: *anyopaque) bool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return own.head == null and own.e.n_draft_taps == 0;
}

pub fn mongrelKvStage(p: *anyopaque, page: *const core.mongrelkv.StagedPage) anyerror!mongrel_kv.Handle {
    const own: *Owned = @ptrCast(@alignCast(p));
    return mongrel_kv.stageAndBuild(own.gpa, &own.target, &own.mk_state, page);
}

pub fn mongrelKvDrop(p: *anyopaque, saved: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    mongrel_kv.dropSnap(&own.mk_state, &own.target, saved);
}

pub const mongrel_kv_arch: core.mongrelkv.EngineArch = .nemotron;
pub const snap_slots = reuse.slots; // the snapshot slots it makes come out of the cache's budget
pub const snap_place = reuse.place; // device or host states, as the native host finds the cache fits on the card
pub const kept_states = reuse; // their shape, a blank one and copies out and in, for the disk (--learn-conversations)
/// Cut-invariant prefill requests message starts by default (cuda_prompt_cuts.zig).
pub const snap_cut_invariant = true;
const core = @import("core");

/// Sliding Weights' learner (--slide): lessons change the weights this engine's lanes decode with.
pub const slide = @import("cuda_slide.zig");

pub const model_type = "nemotron_h";
pub const explains_open = true; // explain() words open refusals too (--vision on a checkpoint without a tower)
/// Nemotron 3.5 Bolt's config: the language model under llm_config, beside its vision tower's.
pub const also_model_types: []const []const u8 = &.{ "nemotron_h_omni", "nemo_speechlm" };
pub const formats: []const []const u8 = &.{ "mlx-q4g64", "modelopt-nvfp4", "modelopt-ggml" };
pub const default_context: i64 = engine.default_context;
pub const max_segments: u32 = @import("cuda_segments.zig").MAX;
pub const prompt_rows: u32 = state.pass_rows;
pub const window_rows: u32 = state.max_rows; // a request's last verify window: its pages hold that many rows past it
pub const max_drafts: u32 = @import("cuda_mtp.zig").max_chain; // Super's; open refuses more than a checkpoint's window holds

pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    slide_forget: bool = false,
    vision: ?vision.Limits = null,
    precision: ?@import("config.zig").Precision = null,
    mtp_drafts: ?u32 = null,
    mtp_confidence: ?f64 = null,
    drafter: ?[]const u8 = null,
    rank: u32 = 0, // the launch's, resolved from --tp/--rank and TF_NEMOTRON_* (native/cuda_launch.zig)
    tp: u32 = 1,
    master: ?[]const u8 = null,
    master_port: u16 = 29551,
    launch_from: []const u8 = "",
};

pub fn headEnabled(drafts: bool, bolt: bool, has_mtp: bool) bool {
    return drafts and !bolt and has_mtp;
}

pub fn usageEnabled(o: Options, bolt: bool, latent: usize) bool {
    return @import("lanes").pocket_usage.enabled(o.slide, o.slide_forget) and !bolt and latent == 0;
}
pub fn setUsageEnabled(p: *anyopaque, enabled: bool) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.lanes.usage_enabled = enabled;
}

/// Whether this family accepts a --drafter flag (cuda_drafted.zig).
pub const takes_drafter = true;

const drafter_open = @import("cuda_drafter_open.zig");
pub const Opened = drafter_open.Opened;
pub const openDrafter = drafter_open.openDrafter;
pub const finishDrafterOpen = drafter_open.finishDrafterOpen;

/// What --drafter adds to the weights before the load is admitted.
pub fn drafterWeightBytes(gpa: std.mem.Allocator, io: std.Io, o: anytype) !u64 {
    return if (o.drafts and o.rank == 0 and o.drafter != null) drafter_open.weightBytes(gpa, io, o.drafter.?) else 0;
}

/// The target's window ms by rows, timed once its pool is made: a DFlash2 round's prices (LiLiCorr brings its own).
pub fn priceWindows(p: *anyopaque, io: std.Io, _: *const cuda.Context, dir: []const u8, facts: lanes.Model) !lanes.Model {
    const own: *Owned = @ptrCast(@alignCast(p));
    if (!own.e.tap_rings) return facts;
    own.e.bind(&own.e.own);
    var m = facts;
    m.window_costs = try @import("cuda_costs.zig").windows(own.gpa, io, own.e, dir, &own.lanes.costs);
    own.lanes.cost_count = m.window_costs.len;
    for (m.window_costs) |c| std.log.info("nemotron: a verify window of {d} rows: {d:.2} ms", .{ c.width, c.ms });
    return m;
}

comptime {
    // force full analysis of the drafter surface: lazy analysis skips uncalled paths,

    // and a driver that never compiles would only die at first --drafter serve
    _ = &drafter_open.openDrafter;
    _ = &@import("cuda_lilicorr.zig").open;
}
pub const vision = @import("cuda_vision.zig");

/// Thinking budgets the lone driver takes (cuda_lone.zig): above it, the stream goes to the lane core before its cut.
pub const lone_min_budget = @import("cuda_lone.zig").min_budget;

/// Nanoseconds a reply's background pass waits for the next request first: its first chunk holds the GPU.
pub const warm_quiet: u64 = 150 * std.time.ns_per_ms;

/// A lone drafted stream's own driver: decodes it until it finishes (false) or `yield` hands it over (true).
pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;

/// What the native server drives: the lane backend, the facts its round loop reads, and how to free it.
pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    /// Device bytes each admitted stream allocates for its own sequence (caches, state, head caches).
    stream_bytes: usize,
    /// Streams that allocate nothing: the first takes the engine's own sequence, whose buffers the graphs hold.
    free_streams: u32 = 1,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    lone: ?LoneRun = null, // called with `ctx`; null: every stream in the lane core
    target: *reuse.Target, // the prompt cache copies this engine (cuda_reuse.zig)
    learns: ?*engine.Engine = null, // --slide: the engine its learner trains, whose sites it attached at load
    learn_bytes: usize = 0, // --slide: what its trainer allocates at the first lesson, kept out of the streams' room
    vision: ?*vision.Vision = null, // --vision: the tower the server's image requests reach
    audio: ?*@import("cuda_audio.zig").Audio = null, // a Transcribe checkpoint's encoder the server's audio requests reach
    taps: []const u32 = &.{}, // the rows a recorder may ask `backend` for (empty: none)
    pocket_usage: bool = false,
    host_snaps: bool = false, // a discrete card: prompt states go to pinned host memory when the cache does not fit
    /// The other streams' memory as one pool of KV pages (null: each allocates a window at its prefill).
    layout: ?kv.Layout = null,
    /// One kept snapshot's slot (its Mamba states).
    snap_bytes: usize,
    /// The drafter kind when an external drafter is used, null otherwise.
    draft_kind: ?[]const u8 = null,
};

pub fn benchmark(p: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
    const own: *Owned = @ptrCast(@alignCast(p));
    return .{ .ranks = if (own.e.tp) |g| @intCast(g.world) else 1, .group = own.e.benchmark_group };
}

/// The pool behind the engine's own sequence: `streams` paged sequences and `pages` KV pages, made now.
pub fn attach(p: *anyopaque, streams: u32, pages: usize) !void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.pages = try pages_mod.Pages.init(own.gpa, own.e, streams, pages);
    own.lanes.pages = own.pages;
    own.lanes.paged_only = paging() == .all and streams > 0; // --parallel 1 has no paged stream: its own serves
}

/// Whether a request's caches fit now (the lane host's admission, on its engine thread).
pub fn fits(p: *anyopaque, prompt: u32, max_tokens: u32) bool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return own.lanes.fits(prompt, max_tokens);
}

/// The pool the lane host's ledger admits this family's promises by (#1943).
pub fn ledgerPool(p: *anyopaque) ?*kv.Pool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return if (own.pages) |pg| &pg.pool else null;
}

/// The first shard, index or config.json in `dir` that a write in place would reach through a link, or null.
pub fn linked(arena: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    return core.shard_edit.linked(arena, io, dir);
}

/// A shared expert's projection config.json keeps unquantized, as an earlier release's lessons left it, or null.
pub fn plainShared(arena: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    return core.shard_edit.plainShared(arena, io, dir);
}

pub const Owned = struct { gpa: std.mem.Allocator, e: *engine.Engine, head: ?*Head, lanes: Lanes, target: reuse.Target, mk_state: mongrel_kv.State, carve: ?*cuda.Carveout, living: ?@import("cuda_sites.zig").Sites = null, taps: [1]u32 = undefined, pages: ?*pages_mod.Pages = null };

/// Own-sequence graphs support both draw modes; drafting also captures the head.
pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    try @import("sys").environment.checkScope(.nemotron, @import("sys").environment.Process{});
    try cuda.rendezvous.fromMaster(o, cuda.rendezvous.Process{}, cuda.rendezvous.Process{}); // before the liveness line
    if (o.tp > 1) std.log.info("[tensorfold] nemotron: rank {d} of {d} ({s})", .{ o.rank, o.tp, o.launch_from });
    if (o.rank != 0) { // expert ranks never serve
        @import("cuda_worker.zig").serve(gpa, io, ctx, dir, o.precision, .{ .rank = o.rank, .world = o.tp }) catch |err| {
            cuda.tp_watch.fail(@errorName(err)); // rank 0 stops with this rank's error
            std.log.err("expert rank stopped: {s}", .{@errorName(err)});
            std.c._exit(1); // a stream may still wait on rank 0: a normal exit would join it
        };
        std.process.exit(0);
    }
    const draft_kind = if (o.drafter) |x| drafter_open.kind(gpa, io, x) else null;
    try besideDrafter(draft_kind, o);
    const carve = try openCarveout(gpa, ctx);
    errdefer if (carve) |c| closeCarveout(gpa, c);
    const e = try engine.Engine.init(gpa, io, ctx, dir, kernels, .{ .context = o.context, .mtp = o.drafts, .graphs = true, .sampling = null, .segments = o.segments, .carveout = carve, .slide = o.slide, .vision = o.vision, .precision = o.precision, .place = .{ .rank = o.rank, .world = o.tp } });
    errdefer e.deinit();
    if (o.mtp_drafts) |n| if (n >= state.windowRows(e.c)) return error.DraftsPastWindow;
    // Bolt and non-MTP checkpoints (e.g. Cascade-3) have no MTP weights; copy drafts still use the lane core.
    const head_enabled = headEnabled(o.drafts, e.c.bolt, e.w.mtp != null);
    const head: ?*Head = if (head_enabled) try Head.init(e) else null;
    errdefer if (head) |h| h.deinit();
    if (head) |h| try h.capture();
    if (!head_enabled) try e.captureWindows(); // the one-row window: Engine.init captures windows only when drafting
    // the sampled mode's sets: a placeholder rule now, each stream's own uploaded at its prefill
    try e.setSampling(.{ .seed = 0, .temperature = 1.0 });
    try e.captureWindows();
    if (head) |h| try h.capture();
    try e.setSampling(null);
    e.snap_host = false; // states on the device until the native host places them (snap_place)
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .e = e, .head = head, .lanes = try Lanes.init(gpa, e, head), .target = .{ .e = e, .head = head }, .mk_state = mongrel_kv.State.init(gpa, mongrel_kv.default_hydrated_cache_bytes, mongrel_kv.default_hydrated_cache_entries), .carve = carve };
    errdefer own.lanes.deinit();
    own.lanes.copy_drafts = o.drafts and !e.c.salm and copiesBeside(draft_kind); // a copied <|audio|> has no audio row
    own.lanes.usage_enabled = usageEnabled(o, e.c.bolt, e.c.latent);
    own.lanes.mtp_drafts = o.mtp_drafts;
    own.lanes.mtp_confidence = o.mtp_confidence;
    own.living = try slide.loadLiving(gpa, io, e, dir); // before the lanes' costs are measured: they decode through it
    errdefer if (own.living) |*s| s.deinit();
    try own.lanes.measure(io, dir);
    own.taps = .{engine.finalTap(e.c)};
    var facts = own.lanes.facts();
    if (draft_kind != null) { // a copy and the drafter's block take different rounds
        facts.root_copies = false;
        facts.context_copies = false;
    }
    facts.draft_kv = if (head) |h| .{ .bytes = 2 * h.kvBytes(), .dtype = .bf16 } else null;
    return .{
        .backend = own.lanes.backend(),
        .pocket_usage = own.lanes.usage_enabled,
        .facts = facts,
        .rows = facts.exact_width,
        .stream_bytes = e.seqBytes(),
        .ctx = own,
        .deinit = release,
        .target = &own.target,
        .lone = if (head != null) loneRun else null,
        .learns = if (o.slide) e else null,
        .learn_bytes = if (o.slide) @import("cuda_train.zig").Trainer.memory(e.c) else 0,
        .vision = e.vision,
        .audio = e.audio,
        .taps = &own.taps,
        .host_snaps = e.k.discrete, // a card with its own memory may keep prompt states in the host's (GB10 shares one)
        .layout = if (o.slide or e.k.triton != null or paging() == .off) null else pages_mod.layout(e), // our glue pages; the learner reads windows
        .snap_bytes = reuse.mambaBytes(e.c),
        .draft_kind = draft_kind,
    };
}

/// What a DFlash2 drafter is refused beside, before anything loads: split prompt chunks and the MTP head's own flags.
pub fn besideDrafter(draft_kind: ?[]const u8, o: Options) !void {
    if (draft_kind == null or !std.mem.eql(u8, draft_kind.?, "DFlash2")) return;
    if (o.segments > 1) return error.TapsNeedOneSegment;
    if (o.mtp_drafts != null or o.mtp_confidence != null) return error.DFlash2MtpFlags;
}

/// Whether rounds verify the lanes' copies: without a drafter, and beside DFlash2, whose block a copy ahead saves.
pub fn copiesBeside(draft_kind: ?[]const u8) bool {
    return if (draft_kind) |k| std.mem.eql(u8, k, "DFlash2") else true;
}

/// What a learner over the loaded engine `p` learns into; `dir` must outlive it.
pub fn learnModel(p: *anyopaque, dir: []const u8) slide.Model {
    const own: *Owned = @ptrCast(@alignCast(p));
    return .{ .e = own.e, .dir = dir, .living = &own.living };
}

fn loneRun(p: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return lone.run(own.gpa, &own.lanes, s, .{ .ctx = hooks, .committed = committed, .yield = yield, .resumed = resumed });
}

/// A request this engine refuses, in words; null: none of its own.
pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    const narrow = cuda.qlinear.Affine4Kernels.max_rows; // the one window narrower than max_drafts + 1 rows
    return switch (err) {
        error.PromptTooLong => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.OutOfDeviceMemory => "the GPU had no memory left for this request's caches: retry once another request ends",
        error.VisionRefused => "--vision: this checkpoint has no image tower the CUDA engine reads (Nemotron Omni's RADIO); serve it without --vision",
        error.NoVision => "this server reads no images: start it with --vision",
        error.NemotronServedWithoutVision => "image inputs need the server started with --vision",
        error.PrecisionNotBuilt => "--precision checkpoint: NVIDIA's FP4 and FP8 math is built for Nemotron 3.5 Super VL's NVFP4 checkpoint so far; serve this one with --precision full",
        error.DraftsPastWindow => std.fmt.comptimePrint("--mtp-drafts: this checkpoint verifies windows of {d} rows, so a round drafts {d} at most; serve it with --mtp-drafts {d} or fewer", .{ narrow, narrow - 1, narrow - 1 }),
        error.DrafterBusy => "the external drafter drafts one request at a time and another request is live (drafted or not): retry once it ends, or serve this one with --no-drafts",
        error.DraftTopkGeometry => "the draft config's lilicorr_candidate_topk exceeds the correlator's fixed geometry: it scores at most 8 candidates per slot, and zero keeps none; serve this checkpoint with a candidate_topk of 1 to 8",
        error.CheckpointMathNeedsBlackwell => "--precision checkpoint: NVIDIA's FP4 math runs on Blackwell (compute capability 12.x); serve with --precision full",
        error.RendezvousDisagree => "NCCL_COMM_ID differs from --master:--master-port: give one of them, or equal values",
        error.MasterTooLong => "--master: too long for NCCL's root address (host:port in 320 bytes); give rank 0's address",
        else => @import("cuda_tfq6.zig").words(err) orelse @import("cuda_dflash2.zig").words(err),
    };
}

fn release(p: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.mk_state.deinit(&own.target);
    own.lanes.deinit();
    if (own.pages) |x| x.deinit();
    if (own.living) |*s| s.deinit();
    if (own.head) |h| h.deinit();
    own.e.deinit();
    if (own.carve) |c| closeCarveout(own.gpa, c);
    own.gpa.destroy(own);
}

/// TF_CUDA_CARVEOUT=1 from the card or a lending daemon: the display carveout holds the KV planes first; null off.
fn openCarveout(gpa: std.mem.Allocator, ctx: *const cuda.Context) !?*cuda.Carveout {
    const want = (try cuda.carveout.requested(.read(false, platform.environment.Process{}))) orelse return null;
    const c = try gpa.create(cuda.Carveout);
    errdefer gpa.destroy(c);
    c.* = try cuda.Carveout.from(ctx.d, want);
    std.log.info("display carveout: {d} MiB, {s}; KV planes go there first", .{ c.bytes() >> 20, c.how() });
    return c;
}

fn closeCarveout(gpa: std.mem.Allocator, c: *cuda.Carveout) void {
    c.close();
    gpa.destroy(c);
}

const Paging = enum { off, on, all };

/// TF_KV_PAGES: 0 gives every stream a window at its prefill, as before the pool; all puts every stream on pages.
fn paging() Paging {
    return pagingOf(core.profile.get(.TF_KV_PAGES));
}

fn pagingOf(raw: ?[]const u8) Paging {
    const v = raw orelse return .on;
    return if (std.mem.eql(u8, v, "0")) .off else if (std.mem.eql(u8, v, "all")) .all else .on;
}

test "Nemotron paging: raw values preserve the original default-on expression" {
    const values = [_]?[]const u8{ null, "", "0", "all", "on", "off", "auto", "1", "00", "+0", "false", "ALL", " all ", "0\n", "-1", "256" };
    for (values) |raw| {
        const expected: Paging = if (raw) |v|
            (if (std.mem.eql(u8, v, "0")) .off else if (std.mem.eql(u8, v, "all")) .all else .on)
        else
            .on;
        try std.testing.expectEqual(expected, pagingOf(raw));
    }
}

test "Nemotron paging: registered lookup preserves the native reader's live environment policy" {
    const raw = env("TF_KV_PAGES");
    const expected: @TypeOf(paging()) = if (raw) |v|
        (if (std.mem.eql(u8, v, "0")) .off else if (std.mem.eql(u8, v, "all")) .all else .on)
    else
        .on;
    try std.testing.expectEqual(expected, paging());
}

fn env(name: [:0]const u8) ?[]const u8 {
    return (@import("sys").environment.Process{}).get(name);
}

/// The tensors this family loads; the early check uses the same vision switch as open().
pub fn tensorWeightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, vision_on: bool) !u64 {
    return @import("cuda_tfq6.zig").weightBytes(a, io, dir, try core.checkpoint_weights.count(a, io, dir, vision_on));
}

test "pocket usage: final learner capability controls native capture" {
    var own: Owned = undefined;
    own.lanes.usage_enabled = true;
    setUsageEnabled(&own, false);
    try std.testing.expect(!own.lanes.usage_enabled);
    setUsageEnabled(&own, true);
    try std.testing.expect(own.lanes.usage_enabled);
}
