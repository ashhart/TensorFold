//! Qwen3-VL native CUDA family entrypoint: BF16 + fp8-block128, DeepStack vision, rolling-KV prefix cache.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const kv = @import("core").kv_pool;
const dense = @import("cuda_dense");
const vision = @import("qwen_vision");
const cfg = @import("config.zig");
const kern = @import("cuda_kernels.zig");
const mdl = @import("cuda_model.zig");
const wt = @import("cuda_weights.zig");
const backend = @import("cuda_backend.zig");
const media = @import("cuda_media.zig");
const snapshot = @import("cuda_snapshot.zig");

const Kernels = dense.kernels.Kernels;
const Snap = backend.Backend.Snapshots;

pub const model_type: []const u8 = "qwen3_vl";
pub const cuda_also_model_types: []const []const u8 = &.{"qwen3_vl_text"};
pub const formats: []const []const u8 = &.{ "bf16", "fp8-block128" };
pub const default_context: i64 = 32768;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = backend.prompt_rows;
pub const window_rows: u32 = backend.max_window;
pub const explains_open = true;
pub const takes_drafter = false;
pub const drafter_refusal = "--drafter: Qwen3-VL on CUDA loads no drafter; serve it without --drafter";
pub const reasoning = true;
pub const default_image_tokens: u32 = 4096;

/// Prompt-cache rules: chunk-invariant paged KV, mRoPE delta-aware snapshots, fork & rolling request starts.
pub const keeps_copied_prefixes = true;
pub const snap_grid: u32 = backend.prompt_rows;
pub const snap_cut_invariant = true;
pub const snap_fork = true;
pub const request_starts = true;
pub const request_starts_default_on = true;
pub const snap_bytes = Snap.bytes;
pub const snap_save = Snap.saveOpaque;
pub const snap_restore = Snap.restoreOpaque;
pub const snap_drop = Snap.dropOpaque;

pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    lanes: u32 = 8,
    lanes_fixed: bool = false,
    room: ?Room = null,
    vision: ?vision.Limits = null,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32 = 1,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    target: *backend.Backend,
    layout: ?kv.Layout,
    engine_paged: bool = true,
    vision: ?*vision.Vision = null,
};

const Owned = struct {
    gpa: std.mem.Allocator,
    s: cuda.Stream,
    w: wt.Weights,
    v: ?*vision.Vision,
    k: Kernels,
    own: kern.Kernels,
    m: mdl.Model,
    b: backend.Backend,
};

pub fn textWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !?u64 {
    return try wt.textWeightBytes(gpa, io, dir);
}

pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32, _: u32) !u64 {
    if (rank != 0) return 0;
    const settings = (vision.Settings.readDeepStack(a, io, dir) catch return 0) orelse return 0;
    return vision.Tower.weightBytes(settings.tower) + vision.Tower.scratchBytes(settings.tower, vision.max_patches);
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (kernels != null) return error.CapturedKernels;
    if (o.lanes_fixed and o.lanes > backend.round_rows) return error.ParallelPastRound;
    const c = try cfg.Config.read(gpa, io, dir);
    if (o.context > c.context) return error.ContextPastModelLimit;
    const g = mdl.geometryOf(c);
    _ = try dense.recipe.attentionShape(g);

    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;
    own.s = try cuda.Stream.init(ctx.d, false);
    errdefer own.s.deinit();
    own.w = try wt.load(gpa, io, ctx.d, own.s, dir);
    errdefer own.w.deinit();
    own.v = if (o.vision) |limits|
        try vision.Vision.openDeepStack(gpa, io, ctx.d, own.s, dir, g.hidden, limits)
    else
        null;
    errdefer if (own.v) |v| v.deinit();
    own.k = try Kernels.load(ctx, g);
    own.k.lane.pdl = (try ctx.capability()) >= 90;
    errdefer own.k.deinit();
    own.own = try kern.Kernels.load(ctx, c);
    errdefer own.own.deinit();
    own.m = try mdl.Model.init(gpa, ctx.d, own.s, c, o.context, &own.k.lane);
    errdefer own.m.deinit();
    own.b = try backend.Backend.init(gpa, ctx.d, &own.m, &own.k, &own.own, &own.w, own.s, own.v);

    const feat = backend.Backend.featureBytes(own.v, g.hidden);
    var layout = own.m.base.layout();
    layout.fixed_bytes += feat;
    return .{
        .backend = own.b.backend(),
        .facts = own.b.facts(),
        .rows = backend.max_window,
        .stream_bytes = own.m.base.streamBytes() + feat,
        .ctx = own,
        .deinit = close,
        .target = &own.b,
        .layout = layout,
        .vision = own.v,
    };
}

fn close(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    const gpa = own.gpa;
    own.b.deinit();
    own.m.deinit();
    own.own.deinit();
    own.k.deinit();
    if (own.v) |v| v.deinit();
    own.w.deinit();
    own.s.deinit();
    gpa.destroy(own);
}

pub fn attach(ptr: *anyopaque, streams: u32, n: usize) anyerror!void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    if (streams >= backend.round_rows or n == 0) return error.BadAttach;
    try own.b.attach(streams, n);
}

pub fn fits(ptr: *anyopaque, prompt_len: u32, max_new: u32) bool {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    return own.b.admits(prompt_len, max_new);
}

pub fn ledgerPool(ptr: *anyopaque) ?*kv.Pool {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    return if (own.b.pool) |*pool| pool else null;
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.InvalidQwen3VLConfig => "qwen3_vl: invalid config.json for Qwen3-VL",
        error.UnsupportedQwen3VLBias => "qwen3_vl: attention_bias must be false",
        error.UnsupportedQwen3VLActivation => "qwen3_vl: hidden_act must be silu",
        error.UnsupportedQwen3VLRope => "qwen3_vl: mrope_interleaved=true with mrope_section=[24, 20, 20] required",
        error.UnsupportedQwen3VLHeadDim => "qwen3_vl: head_dim=128 required",
        error.UnsupportedQwen3VLGroup => "qwen3_vl: unsupported GQA ratio",
        error.UnsupportedQwen3VLAlignment => "qwen3_vl: hidden/intermediate dims must be multiples of 128",
        error.UnsupportedQwen3VLDeepStack => "qwen3_vl: unsupported deepstack_visual_indexes",
        error.UnsupportedQwen3VLQuantization => "qwen3_vl: supports bf16 or fp8 block 128x128 (scale_fmt=float) only",
        error.Qwen3VLUnusedTensor => "qwen3_vl: checkpoint contains unexpected text tensors",
        error.DenseServedWithoutVision => "qwen3_vl: image input requires serving with --vision",
        error.SnapshotCutsImage => "qwen3_vl: prefix snapshot boundary cuts inside an image span",
        else => null,
    };
}
