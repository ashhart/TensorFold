//! Muse-Glimmer-1.5-30B native CUDA family registry adapter for `native/cuda.zig`.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg_mod = @import("cuda_config.zig");
const vis_cfg_mod = @import("vision_config.zig");
const media = @import("media.zig");
const layout = @import("cuda_layout.zig");
const kern = @import("cuda_kernels.zig");
const q4k = @import("cuda_q4_kernels.zig");
const vk_mod = @import("cuda_vision_kernels.zig");
const vision_mod = @import("cuda_vision.zig");
const linear = @import("cuda_linear.zig");
const wts = @import("cuda_weights.zig");
const kv_mod = @import("cuda_kv.zig");
const cvec_mod = @import("cuda_cvec.zig");
const df2_mod = @import("cuda_dflash2.zig");
const fwd = @import("cuda_forward.zig");
const be = @import("cuda_backend.zig");
const snap = @import("cuda_snapshot.zig");

pub const model_type = cfg_mod.model_type;
pub const cuda_also_model_types: []const []const u8 = &.{cfg_mod.text_type};
pub const formats: []const []const u8 = &.{ "bf16", "fp16", "fractional-q4" };
pub const default_context: i64 = 32768;
pub const default_image_tokens: u32 = 4096;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = @intCast(be.prompt_rows);
pub const window_rows: u32 = @intCast(be.max_window);
pub const explains_open = true;
pub const takes_drafter = true;
pub const snap_host = true;
pub const snap_cut_invariant = true;
pub const snap_lookahead: u32 = 0;
pub const warm_quiet: u64 = 150 * std.time.ns_per_ms;
pub const keep_reply = true;
pub const any_endpoint_qualified = true;

pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };

pub const VisionLimits = struct {
    image_tokens: u32 = default_image_tokens,
    max_images: u32 = 4,
    video_tokens: u32 = 16384,
    max_videos: u32 = 2,
    max_frames: u32 = 256,
};

pub const VisionOffer = struct {
    pub const part_type = "image_url";
    pub const video_time_first = true;
    pub const video = struct {
        pub const Sink = struct {
            inner: media.FrameSink,
            pub fn take(s: *Sink, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
                return s.inner.take(s.inner.ctx, k, rgb, w, h, stride);
            }
        };
        pub const Source = struct {
            frames: u64,
            rate_num: u64,
            rate_den: u64,
            width: u32,
            height: u32,
            ctx: *anyopaque,
            decode: *const fn (ctx: *anyopaque, indices: []const u32, sink: *Sink) anyerror!void,
        };
    };

    io: std.Io,
    cfg: vis_cfg_mod.VisionConfig,
    limits: VisionLimits,
    marks: struct { open: u32 = 200080, image: u32 = 200092, close: u32 = 200081 } = .{},
    mark_ids: [3]u32 = .{ 200080, 200092, 200081 },
    video_ids: ?[4]u32 = .{ 200082, 200091, 200087, 200083 },

    pub fn prepare(self: *const VisionOffer, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !media.PreparedImage {
        return media.prepareImage(self.io, a, &self.cfg, bytes, max_tokens);
    }

    const VideoBridge = struct {
        src: video.Source,
        fn decode(ctx: *anyopaque, indices: []const u32, sink: media.FrameSink) anyerror!void {
            const vb: *VideoBridge = @ptrCast(@alignCast(ctx));
            var s: video.Sink = .{ .inner = sink };
            return vb.src.decode(vb.src.ctx, indices, &s);
        }
    };

    pub fn prepareVideo(self: *const VisionOffer, a: std.mem.Allocator, src: video.Source, max_tokens: u32, max_frames: u32) !media.PreparedVideo {
        var bridge: VideoBridge = .{ .src = src };
        return media.prepareVideo(a, &self.cfg, .{
            .frames = src.frames,
            .rate_num = src.rate_num,
            .rate_den = src.rate_den,
            .width = src.width,
            .height = src.height,
            .ctx = &bridge,
            .decode = VideoBridge.decode,
        }, max_tokens, max_frames);
    }

    pub fn explain(_: anyerror) ?[]const u8 {
        return null;
    }
};

pub const Options = struct {
    context: usize,
    drafts: bool = false,
    drafter: ?[]const u8 = null,
    segments: usize = 1,
    slide: bool = false,
    lanes: u32 = 1,
    lanes_fixed: bool = false,
    room: ?Room = null,
    vision: ?VisionLimits = null,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32,
    draft_kind: ?[]const u8 = null,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    target: *be.MuseGlimmer,
    vision: ?*VisionOffer = null,
};

const Owned = struct {
    gpa: std.mem.Allocator,
    ops: kern.Ops,
    q4_ops: ?q4k.Q4Ops = null,
    stream: cuda.Stream,
    weights: wts.Weights,
    lin: linear.LinearRunner,
    cvec: cvec_mod.ControlVector,
    drafter: ?*df2_mod.Drafter = null,
    vis_ops: ?vk_mod.VisionOps = null,
    vision_tower: ?vision_mod.VisionTower = null,
    vision_offer: ?VisionOffer = null,
    kv: kv_mod.KvCache,
    engine: fwd.Engine,
    served: be.MuseGlimmer,
};

pub fn textWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    return wts.textWeightBytes(gpa, io, dir);
}

pub fn visionBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, _: u32, _: u32) !u64 {
    return wts.visionWeightBytes(gpa, io, dir);
}

pub fn drafterWeightBytes(gpa: std.mem.Allocator, io: std.Io, o: anytype) !u64 {
    if (!o.drafts) return 0;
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
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;
    own.ops = try kern.Ops.load(ctx.d);
    errdefer own.ops.unload();
    own.q4_ops = q4k.Q4Ops.load(ctx.d, &own.ops) catch null;
    errdefer if (own.q4_ops) |*q| q.unload();
    own.stream = try cuda.Stream.init(ctx.d, false);
    errdefer own.stream.deinit();
    const q4_ptr: ?*const q4k.Q4Ops = if (own.q4_ops) |*q| q else null;
    own.weights = try wts.loadEx(gpa, io, ctx.d, own.stream, q4_ptr, dir, o.vision != null);
    errdefer own.weights.deinit();
    own.lin = try linear.LinearRunner.open(gpa, ctx.d, own.weights.config.dtype, layout.default_workspace_bytes);
    errdefer own.lin.deinit();

    own.cvec = try loadEnvControlVector(gpa, io, ctx.d, &own.weights.config);
    errdefer own.cvec.deinit();
    if (o.vision) |vl| {
        own.vis_ops = try vk_mod.VisionOps.load(ctx.d);
        const vw = &(own.weights.vision orelse return error.VisionNotEnabled);
        own.vision_tower = vision_mod.VisionTower.init(ctx.d, own.stream, &own.vis_ops.?, &own.lin, vw);
        const vc = vw.config;
        own.vision_offer = .{
            .io = io,
            .cfg = vc,
            .limits = vl,
            .marks = .{ .open = 200080, .image = vc.image_token_id, .close = 200081 },
            .mark_ids = .{ 200080, vc.image_token_id, 200081 },
            .video_ids = .{ 200082, vc.video_token_id, 200087, 200083 },
        };
    }
    errdefer if (own.vision_tower) |*vt| vt.deinit();
    errdefer if (own.vis_ops) |*vo| vo.unload();

    const context = @min(o.context, own.weights.config.max_position);
    if (context == 0) return error.ContextOverWindow;
    const chunk_rows: usize = @min(be.prompt_rows, context);
    const room: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
    const asked: usize = @intCast(std.math.clamp(o.lanes, 1, be.max_streams_cap));
    const per_slot_logits: u64 = be.MuseGlimmer.openBytes(own.weights.config.vocab, 1);
    const df_wts: u64 = if (o.drafts and o.drafter != null) try drafterWeightBytes(gpa, io, o) else 0;
    const df_stream_ring: u64 = if (o.drafts and o.drafter != null) 44 * 1024 * 1024 else 0;
    const text_scratch = try layout.scratchBytes(&own.weights.config, chunk_rows);
    const vis_scratch: u64 = if (o.vision) |vl|
        try vision_mod.VisionTower.estimateScratchBytes(&own.weights.vision.?.config, vl.image_tokens, own.weights.config.dtype)
    else
        0;
    const scratch = try std.math.add(u64, try std.math.add(u64, text_scratch, df_wts), vis_scratch);
    const kv_plan = try layout.kvPlanForChunk(&own.weights.config, context, chunk_rows);
    const per_stream_total = try std.math.add(u64, try std.math.add(u64, kv_plan.stream_bytes, per_slot_logits), df_stream_ring);
    if (scratch >= room) return if (o.lanes_fixed) error.ParallelPastMemory else error.NoStreamFits;
    const avail_streams = room - scratch;
    const max_fit: usize = @intCast(avail_streams / per_stream_total);
    if (max_fit == 0) return if (o.lanes_fixed) error.ParallelPastMemory else error.NoStreamFits;
    if (o.lanes_fixed and max_fit < asked) return error.ParallelPastMemory;
    const streams = @min(asked, max_fit);

    own.drafter = null;
    own.vis_ops = null;
    own.vision_tower = null;
    own.vision_offer = null;
    if (o.drafts) if (o.drafter) |ddir| {
        const q4p = q4_ptr orelse return error.BuiltWithoutKernels;
        own.drafter = try df2_mod.Drafter.open(
            gpa,
            io,
            ctx.d,
            own.stream,
            &own.ops,
            q4p,
            &own.lin,
            &own.weights.config,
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
    if (own.cvec.buf != null) own.engine.cvec = &own.cvec;
    own.engine.drafter = own.drafter;

    own.served = try be.MuseGlimmer.init(gpa, ctx.d, &own.engine);
    own.served.vision = if (own.vision_tower) |*vt| vt else null;
    errdefer own.served.deinit();
    return .{
        .backend = own.served.backend(),
        .facts = own.served.facts(),
        .rows = @intCast(own.served.windowCap()),
        .stream_bytes = std.math.cast(usize, per_stream_total) orelse return error.OutOfMemory,
        .free_streams = @intCast(streams),
        .draft_kind = if (own.drafter != null) "DFlash2" else null,
        .ctx = own,
        .deinit = release,
        .target = &own.served,
        .vision = if (own.vision_offer) |*vo| vo else null,
    };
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

fn release(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    own.served.deinit();
    own.engine.deinit();
    own.kv.deinit();
    if (own.drafter) |dr| dr.deinit();
    own.cvec.deinit();
    if (own.vision_tower) |*vt| vt.deinit();
    if (own.vis_ops) |*vo| vo.unload();
    own.lin.deinit();
    own.weights.deinit();
    own.stream.deinit();
    if (own.q4_ops) |*q| q.unload();
    own.ops.unload();
    own.gpa.destroy(own);
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.BuiltWithoutKernels => "Muse-Glimmer-1.5-30B on CUDA requires compiled Muse-Glimmer kernel fatbins (-Dnvcc or -Dfatbins)",
        error.CapturedKernels => "Muse-Glimmer-1.5-30B runs on its own CUDA kernels: unset TENSORFOLD_CUDA_KERNELS",
        error.VisionNotEnabled => "Muse-Glimmer-1.5-30B vision requires --vision on a checkpoint with vision_config",
        error.InvalidVisionGrid => "Muse-Glimmer-1.5-30B vision received an image or video grid incompatible with 2x2 pixel shuffle",
        error.UnsupportedVisionHeadDim => "Muse-Glimmer-1.5-30B vision on CUDA requires head_dim=96",
        error.UnsupportedDtype => "Muse-Glimmer-1.5-30B on CUDA requires verbatim BF16, FP16, or Meta packed fractional_q4 checkpoints",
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
        error.ParallelPastMemory => "--parallel: CUDA memory fits fewer Muse-Glimmer streams than asked; lower --parallel or --context",
        error.NoStreamFits => "CUDA memory fits no Muse-Glimmer-1.5-30B stream after weights; lower --context or free device memory",
        else => null,
    };
}
