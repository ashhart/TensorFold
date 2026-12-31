//! Muse-Glimmer-1.5-30B native CUDA family registry adapter for `native/cuda.zig`.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kern = @import("cuda_kernels.zig");
const q4k = @import("cuda_q4_kernels.zig");
const linear = @import("cuda_linear.zig");
const wts = @import("cuda_weights.zig");
const kv_mod = @import("cuda_kv.zig");
const cvec_mod = @import("cuda_cvec.zig");
const df2_mod = @import("cuda_dflash2.zig");
const pair_mod = @import("cuda_df2_pair.zig");
const fwd = @import("cuda_forward.zig");
const be = @import("cuda_backend.zig");
const snap = @import("cuda_snapshot.zig");
const nv = @import("cuda_nvfp4.zig");
const nv_fwd = @import("cuda_nvfp4_forward.zig");
const vis_mod = @import("cuda_vision.zig");
const tp = @import("cuda_tp.zig");
const ranks = @import("cuda_tp_ranks.zig");

pub const model_type = cfg_mod.model_type;
pub const cuda_also_model_types: []const []const u8 = &.{cfg_mod.text_type};
pub const formats: []const []const u8 = &.{ "bf16", "fp16", "fractional-q4", "modelopt-nvfp4", "exl3" };
pub const default_context: i64 = 32768;
pub const default_image_tokens: u32 = 4096;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = @intCast(be.prompt_rows);
pub const window_rows: u32 = @intCast(be.max_window);
pub const explains_open = true;
pub const worlds = struct {
    pub const ids = tp.worlds;
    pub const refusal = "--tp: Muse-Glimmer-1.5-30B on CUDA serves --tp 1, or --tp 2 on a ModelOpt NVFP4 checkpoint";
};
pub const takes_drafter = true;
pub const snap_host = true;
pub const snap_cut_invariant = true;
pub const snap_lookahead: u32 = 0;
pub const warm_quiet: u64 = 150 * std.time.ns_per_ms;
pub const keep_reply = true;
pub const any_endpoint_qualified = true;

pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };

pub const Options = struct {
    context: usize,
    drafts: bool = false,
    drafter: ?[]const u8 = null,
    vision: ?vis_mod.Limits = null,
    segments: usize = 1,
    slide: bool = false,
    lanes: u32 = 1,
    lanes_fixed: bool = false,
    room: ?Room = null,
    rank: u32 = 0,
    tp: u32 = 1,
    master: ?[]const u8 = null,
    master_port: u16 = 29551,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32,
    draft_kind: ?[]const u8 = null,
    vision: ?*vis_mod.Vision = null,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    target: *be.MuseGlimmer,
};

const Owned = struct {
    gpa: std.mem.Allocator,
    ops: kern.Ops,
    q4_ops: ?q4k.Q4Ops = null,
    nv_ops: ?nv.Ops = null,
    stream: cuda.Stream,
    weights: wts.Weights,
    lin: linear.LinearRunner,
    cvec: cvec_mod.ControlVector,
    vision: ?*vis_mod.Vision = null,
    drafter: ?*df2_mod.Drafter = null,
    kv: kv_mod.KvCache,
    engine: fwd.Engine,
    served: be.MuseGlimmer,
    group: ?cuda.tp_group.Group = null,
    link: ?tp.Link = null,
};

pub fn textWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    return wts.textWeightBytes(gpa, io, dir);
}

/// This rank's text weight bytes, which admission checks before `open`; `open` itself refuses a world it cannot split.
pub fn weightShare(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64, _: bool, rank: u32, world: u32) !u64 {
    const full = try cfg_mod.Config.read(gpa, io, dir);
    const local = full.local(.{ .rank = rank, .world = world }) catch return total;
    return if (world == 1) total else layout.textWeightBytes(&local);
}

pub fn visionBytes(_: std.mem.Allocator, _: std.Io, _: []const u8, _: u32, _: u32) !u64 {
    return 0;
}

pub fn drafterWeightBytes(gpa: std.mem.Allocator, io: std.Io, o: anytype) !u64 {
    if (!o.drafts or o.rank != 0) return 0; // rank 0 alone drafts
    const ddir = o.drafter orelse return 0;
    const dc = try df2_mod.DConfig.loadFromDir(gpa, io, ddir);
    return dc.weightBytes();
}

pub fn open(
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    dir: []const u8,
    kernels_dir: ?[]const u8,
    o: Options,
) !Loaded {
    if (kernels_dir != null) return error.CapturedKernels;
    if (o.lanes_fixed and o.lanes > be.max_streams_cap) return error.ParallelPastRound;
    const place: cfg_mod.Tp = .{ .rank = o.rank, .world = o.tp };
    const full = try cfg_mod.Config.read(gpa, io, dir);
    _ = try full.local(place); // a world this checkpoint cannot split is refused before any rank meets another
    try tp.textOnly(place.world, o.vision != null);
    if (place.world > 1) {
        try cuda.rendezvous.fromMaster(o, cuda.rendezvous.Process{}, cuda.rendezvous.Process{});
        try cuda.tp_watch.start(io, place.rank, place.world);
    }
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;
    own.group = null;
    own.link = null;
    own.ops = try kern.Ops.load(ctx.d);
    errdefer own.ops.unload();
    own.q4_ops = q4k.Q4Ops.load(ctx.d, &own.ops) catch null;
    errdefer if (own.q4_ops) |*q| q.unload();
    own.nv_ops = null;
    if (try wantsNvfp4(gpa, io, dir, o)) own.nv_ops = try nv.Ops.load(ctx);
    errdefer if (own.nv_ops) |*n| n.unload();
    own.stream = try cuda.Stream.init(ctx.d, false);
    errdefer own.stream.deinit();
    const chunk_rows: usize = @min(be.prompt_rows, @min(o.context, full.max_position));
    errdefer if (own.link) |*l| l.deinit();
    errdefer if (own.group) |*g| g.close();
    if (place.world > 1) {
        own.group = try ranks.group(io, ctx.d, place);
        own.link = try tp.Link.init(gpa, io, ctx.d, &own.group.?, own.stream);
        try ranks.agree(io, ctx.d, &own.group.?, own.stream, try ranks.identity(gpa, io, ctx, dir, &full, place.world, o.context, chunk_rows));
    }
    const link: ?*tp.Link = if (own.link) |*l| l else null;
    const q4_ptr: ?*const q4k.Q4Ops = if (own.q4_ops) |*q| q else null;
    const nv_ptr: ?*const nv.Ops = if (own.nv_ops) |*n| n else null;
    own.weights = try wts.loadEx(gpa, io, ctx.d, own.stream, q4_ptr, nv_ptr, place, dir, false);
    errdefer own.weights.deinit();
    own.lin = try linear.LinearRunner.open(gpa, ctx.d, own.weights.config.dtype, layout.default_workspace_bytes);
    errdefer own.lin.deinit();

    own.cvec = try loadEnvControlVector(gpa, io, ctx.d, &own.weights.config);
    errdefer own.cvec.deinit();

    own.vision = if (o.vision) |vl| try vis_mod.Vision.open(gpa, io, ctx.d, dir, vl) else null;
    errdefer if (own.vision) |vt| vt.deinit();

    const context = @min(o.context, own.weights.config.max_position);
    if (context == 0) return error.ContextOverWindow;
    const drafts = o.drafts and o.drafter != null and place.rank == 0; // it holds the lm_head
    const room: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
    const asked: usize = @intCast(std.math.clamp(o.lanes, 1, be.max_streams_cap));
    const per_slot_logits: u64 = if (place.rank == 0) be.MuseGlimmer.openBytes(own.weights.config.vocab, 1) else 0;
    const df_wts: u64 = if (drafts) try drafterWeightBytes(gpa, io, o) else 0;
    const df_stream_ring: u64 = if (drafts) 44 * 1024 * 1024 else 0;
    const nv_scratch: u64 = if (nv_ptr) |n| nv_fwd.scratchBytes(n, &own.weights, chunk_rows) else 0;
    const scratch = try std.math.add(u64, try layout.scratchBytes(&own.weights.config, chunk_rows), df_wts + nv_scratch);
    const kv_plan = try layout.kvPlanForChunk(&own.weights.config, context, chunk_rows);
    const per_stream_total = try std.math.add(u64, try std.math.add(u64, kv_plan.stream_bytes, per_slot_logits), df_stream_ring);
    const avail_streams = room -| scratch;
    const max_fit: u64 = avail_streams / per_stream_total;
    var fewest: u64 = @min(asked, max_fit);
    if (own.group) |*g| { // every rank holds the fewest streams any rank holds (its room, or its --parallel)
        var each: [tp.worlds[tp.worlds.len - 1]]u64 = undefined;
        try g.gather(u64, ctx.d, own.stream, fewest, each[0..g.world]);
        fewest = std.mem.min(u64, each[0..g.world]);
    }
    const streams = try tp.served(asked, fewest, o.lanes_fixed);

    own.drafter = null;
    if (drafts) if (o.drafter) |ddir| {
        if (own.weights.q4 == null and own.weights.config.dtype != .bf16) return error.UnsupportedDtype;
        const q4p = q4_ptr orelse return error.BuiltWithoutKernels;
        own.drafter = try df2_mod.Drafter.open(
            gpa,
            io,
            ctx.d,
            own.stream,
            &own.ops,
            q4p,
            &own.lin,
            nv_ptr,
            &own.weights,
            ddir,
            @intCast(streams),
            @intCast(chunk_rows),
        );
    };
    errdefer if (own.drafter) |dr| dr.deinit();

    own.kv = try kv_mod.KvCache.init(gpa, ctx.d, own.stream, &own.weights.config, context, streams, chunk_rows);
    errdefer own.kv.deinit();
    own.engine = try fwd.Engine.init(gpa, ctx.d, own.stream, &own.ops, &own.weights, &own.kv, &own.lin, chunk_rows);
    errdefer own.engine.deinit();
    if (q4_ptr) |q4p| {
        try own.engine.attachTurbo(q4p, true);
    }
    if (own.weights.nvfp4 != null) try nv_fwd.attach(&own.engine, nv_ptr orelse return error.BuiltWithoutKernels, link);
    if (own.cvec.buf != null) own.engine.cvec = &own.cvec;
    if (own.vision) |vt| own.engine.vis_ops = &vt.ops;
    own.engine.drafter = own.drafter;
    if (link) |l| if (place.rank != 0) follow(own, l) else {
        own.kv.tp = l;
    };

    own.served = try be.MuseGlimmer.init(gpa, ctx.d, &own.engine);
    errdefer own.served.deinit();
    own.served.vision = own.vision;
    if (own.drafter) |dr| dr.pair = try openPair(ctx.d, dr.c, nv_ptr, own.weights.nvfp4 != null, streams, avail_streams - streams * per_stream_total, o.room);
    return .{
        .backend = own.served.backend(),
        .facts = own.served.facts(),
        .rows = @intCast(own.served.windowCap()),
        .stream_bytes = std.math.cast(usize, per_stream_total) orelse return error.OutOfMemory,
        .free_streams = @intCast(streams),
        .draft_kind = if (own.drafter != null) "DFlash2" else null,
        .vision = own.vision,
        .ctx = own,
        .deinit = release,
        .target = &own.served,
    };
}

/// The shared pass of two streams' drafts, if both the plan's spare bytes and the room left now hold it.
pub fn openPair(d: *const cuda.Driver, c: df2_mod.DConfig, ops: ?*const nv.Ops, nvfp4: bool, streams: usize, spare: u64, room: ?Room) !?pair_mod.Pair {
    const lane = &(ops orelse return null).lane;
    if (streams < pair_mod.width or !pair_mod.takes(lane.clusters, nvfp4, c) or spare < pair_mod.scratchBytes(c)) return null;
    if (room) |r| if ((r.read(r.ctx) orelse 0) < pair_mod.scratchBytes(c)) return null;
    return pair_mod.Pair.init(d, c) catch |err| if (err == error.OutOfDeviceMemory) null else err;
}

/// Whether the target or the drafter is ModelOpt NVFP4, so the lane, prompt GEMM and packer kernels load.
fn wantsNvfp4(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !bool {
    const cfg = try cfg_mod.Config.read(gpa, io, dir);
    if (cfg.quant == .modelopt_nvfp4) return true;
    const ddir = o.drafter orelse return false;
    if (!o.drafts) return false;
    return (try df2_mod.DConfig.loadFromDir(gpa, io, ddir)).quant == .modelopt_nvfp4;
}

fn loadEnvControlVector(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    cfg: *const cfg_mod.Config,
) !cvec_mod.ControlVector {
    const env = @import("sys").environment;
    const path = (try env.path("TF_MUSE_GLIMMER_CVEC", env.rawText("TF_MUSE_GLIMMER_CVEC"))) orelse return cvec_mod.ControlVector.empty(gpa);
    if (path.len == 0) return cvec_mod.ControlVector.empty(gpa);
    var spec: cvec_mod.Spec = .{
        .path = path,
        .scale = @floatCast(try env.read(f64, "TF_MUSE_GLIMMER_CVEC_SCALE", 1.0)),
        .layer_first = 1,
        .layer_last = if (cfg.layers > 1) cfg.layers - 1 else 0,
    };
    if (try env.path("TF_MUSE_GLIMMER_CVEC_LAYERS", env.rawText("TF_MUSE_GLIMMER_CVEC_LAYERS"))) |s| {
        if (s.len > 0) {
            const rng = try cvec_mod.parseLayerRange(s);
            spec.layer_first = rng.first;
            spec.layer_last = rng.last;
        }
    }
    return cvec_mod.ControlVector.load(gpa, io, d, cfg.hidden, cfg.layers, spec);
}

/// ModelOpt NVFP4 can produce different KV rows when the same tokens are decoded or read as a prompt.
pub fn snap_reply_compatible(target: *const be.MuseGlimmer) bool {
    return target.engine.w.config.quant != .modelopt_nvfp4;
}

pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    const m: *be.MuseGlimmer = @ptrCast(@alignCast(ptr));
    return snap.bound(&m.engine.w.config, m.engine.drafter, at);
}

pub fn snap_charged(_: *anyopaque, saved: *anyopaque) u64 {
    const k: *const snap.Snap = @ptrCast(@alignCast(saved));
    return k.charge();
}

pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    const m: *be.MuseGlimmer = @ptrCast(@alignCast(ptr));
    return @ptrCast(try m.saveState(owner, at));
}

pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    const m: *be.MuseGlimmer = @ptrCast(@alignCast(ptr));
    return m.restoreState(owner, @ptrCast(@alignCast(saved)));
}

pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    const m: *be.MuseGlimmer = @ptrCast(@alignCast(ptr));
    m.dropState(@ptrCast(@alignCast(saved)));
}

/// A rank past 0 never serves: it replays rank 0's steps, then frees what it holds and leaves the process.
fn follow(own: *Owned, l: *tp.Link) noreturn {
    ranks.follow(l, &own.engine) catch |err| {
        std.log.err("muse_glimmer rank {d}: following rank 0 stopped ({s})", .{ l.rank(), @errorName(err) });
        cuda.tp_watch.fail(@errorName(err)); // rank 0 and the others stop with it
        std.c._exit(1); // the stream may hold collectives waiting on a gone rank: a normal exit would join them
    };
    cuda.tp_watch.ended();
    std.log.info("muse_glimmer rank {d}: rank 0 ended; leaving", .{l.rank()});
    teardown(own);
    std.process.exit(0);
}

fn release(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    if (own.link) |*l| {
        cuda.tp_watch.ended(); // the other ranks leave on the stop step, so their lines close on purpose from here
        l.stop() catch {};
    }
    own.served.deinit();
    teardown(own);
}

fn teardown(own: *Owned) void {
    own.engine.deinit();
    own.kv.deinit();
    if (own.drafter) |dr| dr.deinit();
    if (own.vision) |vt| vt.deinit();
    own.cvec.deinit();
    own.lin.deinit();
    own.weights.deinit();
    own.stream.deinit();
    if (own.link) |*l| l.deinit();
    if (own.group) |*g| g.close();
    if (own.nv_ops) |*n| n.unload();
    if (own.q4_ops) |*q| q.unload();
    own.ops.unload();
    own.gpa.destroy(own);
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    if (vis_mod.Vision.explain(err)) |w| return w;
    if (cuda.tp_watch.explain(err)) |why| return why;
    return switch (err) {
        error.BuiltWithoutKernels => "Muse-Glimmer-1.5-30B on CUDA requires compiled Muse-Glimmer kernel fatbins (-Dnvcc or -Dfatbins)",
        error.CapturedKernels => "Muse-Glimmer-1.5-30B runs on its own CUDA kernels: unset TENSORFOLD_CUDA_KERNELS",
        error.VisionNotEnabled => "Muse-Glimmer-1.5-30B on CUDA: image input requires --vision",
        error.UnsupportedDtype => "Muse-Glimmer-1.5-30B on CUDA requires verbatim BF16, FP16, Meta packed fractional_q4, ModelOpt NVFP4, or EXL3 checkpoints",
        error.BadControlVector => "TF_MUSE_GLIMMER_CVEC: invalid GGUF v3 controlvector file, scale, or layer range",
        error.NotDFlash2, error.BadDrafterConfig, error.MissingMaskToken, error.MissingTapIds, error.BadTapIds, error.UnsupportedDrafterGeometry, error.UnsupportedDrafterBlock, error.DrafterTargetMismatch, error.DrafterTapOutOfRange => "--drafter: checkpoint does not match a supported Muse-Glimmer-1.5 DFlash-2 assistant",
        error.UnsupportedModelType, error.BadConfig, error.InvalidConfig, error.LayerPattern, error.UnsupportedRope, error.HeadDim, error.GroupSize, error.TooManyLayers, error.UnsupportedActivation, error.Unsupported => "checkpoint config.json does not match a supported Muse-Glimmer-1.5-30B geometry",
        error.MissingTensor, error.UnexpectedTensor, error.InvalidShape => "checkpoint safetensors manifest does not match Muse-Glimmer-1.5-30B text weights",
        error.ContextOverWindow, error.PastContext => "request exceeds the active Muse-Glimmer-1.5-30B context window: lower prompt/max_tokens or raise --context",
        error.NonFiniteLogits => "Muse-Glimmer-1.5-30B produced non-finite logits: stopping request cleanly",
        error.NoFreeSlot => "every Muse-Glimmer-1.5-30B stream slot is busy: retry once a request completes",
        error.NoDraftHead => "Muse-Glimmer-1.5-30B on CUDA has no built-in draft head; pass --drafter for DFlash-2",
        error.StructuresUnsupported => "structured output masks are not enabled for Muse-Glimmer-1.5-30B on CUDA yet",
        error.ParallelPastRound => "--parallel: Muse-Glimmer-1.5-30B on CUDA holds at most 64 concurrent streams",
        error.ParallelPastMemory => "--parallel: CUDA memory fits fewer Muse-Glimmer streams than asked (at --tp, any rank's memory or --parallel); lower --parallel or --context",
        error.NoStreamFits => "CUDA memory fits no Muse-Glimmer-1.5-30B stream after weights; lower --context or free device memory",
        error.UnsupportedTp, error.TpNeedsNvfp4 => worlds.refusal,
        error.TpNeedsTextOnly => "--tp serves text alone: drop --vision or serve images on one GPU (rank 0 alone would place the image rows)",
        error.NoCommId => "Muse-Glimmer-1.5-30B's ranks meet over NCCL: give --master (rank 0's address) or set NCCL_COMM_ID to rank 0's address:port on both hosts",
        error.RendezvousDisagree => "NCCL_COMM_ID differs from --master:--master-port: give one of them, or equal values",
        error.MasterTooLong => "--master: too long for NCCL's root address (host:port in 320 bytes); give rank 0's address",
        error.RankNeverSentId => "--tp: rank 0 did not send its NCCL communicator id before timeout",
        error.RankNeverReady => "--tp: not every rank reported ready before timeout",
        error.RanksDisagree => "--tp: the ranks' checkpoint, program, TF_* settings or serving shape differ (the log names the field): every rank stops",
        error.TooManyTfSettings => "--tp: more than 256 TF_* settings are set; the ranks compare at most 256: unset some",
        error.TpBadStep, error.TpStepTooLarge, error.TpUnknownSnapshot => "--tp: rank 0's step did not reach the other ranks whole: every rank stops",
        else => null,
    };
}
