//! Muse-Glimmer-1.5-30B native CUDA family registry adapter for `native/cuda.zig`.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kern = @import("cuda_kernels.zig");
const linear = @import("cuda_linear.zig");
const wts = @import("cuda_weights.zig");
const kv_mod = @import("cuda_kv.zig");
const fwd = @import("cuda_forward.zig");
const be = @import("cuda_backend.zig");

pub const model_type = cfg_mod.model_type;
pub const cuda_also_model_types: []const []const u8 = &.{cfg_mod.text_type};
pub const formats: []const []const u8 = &.{ "bf16", "fp16" };
pub const default_context: i64 = 32768;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = @intCast(be.prompt_rows);
pub const window_rows: u32 = @intCast(be.max_window);
pub const explains_open = true;
pub const drafter_refusal = "--drafter: Muse-Glimmer-1.5-30B on CUDA has no external drafter yet; serve without --drafter";

pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };

pub const Options = struct {
    context: usize,
    drafts: bool = false,
    segments: usize = 1,
    slide: bool = false,
    lanes: u32 = 1,
    lanes_fixed: bool = false,
    room: ?Room = null,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    target: *be.MuseGlimmer,
};

const Owned = struct {
    gpa: std.mem.Allocator,
    ops: kern.Ops,
    stream: cuda.Stream,
    weights: wts.Weights,
    lin: linear.LinearRunner,
    kv: kv_mod.KvCache,
    engine: fwd.Engine,
    served: be.MuseGlimmer,
};

pub fn textWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    return wts.textWeightBytes(gpa, io, dir);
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
    if (o.lanes_fixed and o.lanes > be.round_rows) return error.ParallelPastRound;
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;
    own.ops = try kern.Ops.load(ctx.d);
    errdefer own.ops.unload();
    own.stream = try cuda.Stream.init(ctx.d, false);
    errdefer own.stream.deinit();
    own.weights = try wts.load(gpa, io, ctx.d, dir, false);
    errdefer own.weights.deinit();
    own.lin = try linear.LinearRunner.open(gpa, ctx.d, own.weights.config.dtype, layout.default_workspace_bytes);
    errdefer own.lin.deinit();
    const context = @min(o.context, own.weights.config.max_position);
    if (context == 0) return error.ContextOverWindow;
    const chunk_rows: usize = @min(be.prompt_rows, context);
    const room: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
    const asked: usize = @intCast(std.math.clamp(o.lanes, 1, be.round_rows));
    const per_slot_logits: u64 = be.MuseGlimmer.openBytes(own.weights.config.vocab, 1);
    const scratch = try layout.scratchBytes(&own.weights.config, chunk_rows);
    const kv_plan = try layout.kvPlanForChunk(&own.weights.config, context, chunk_rows);
    const per_stream_total = try std.math.add(u64, kv_plan.stream_bytes, per_slot_logits);
    if (scratch >= room) return if (o.lanes_fixed) error.ParallelPastMemory else error.NoStreamFits;
    const avail_streams = room - scratch;
    const max_fit: usize = @intCast(avail_streams / per_stream_total);
    if (max_fit == 0) return if (o.lanes_fixed) error.ParallelPastMemory else error.NoStreamFits;
    if (o.lanes_fixed and max_fit < asked) return error.ParallelPastMemory;
    const streams = @min(asked, max_fit);
    own.kv = try kv_mod.KvCache.init(gpa, ctx.d, own.stream, &own.weights.config, context, streams, chunk_rows);
    errdefer own.kv.deinit();
    own.engine = try fwd.Engine.init(gpa, ctx.d, own.stream, &own.ops, &own.weights, &own.kv, &own.lin, chunk_rows);
    errdefer own.engine.deinit();
    own.served = try be.MuseGlimmer.init(gpa, ctx.d, &own.engine);
    errdefer own.served.deinit();
    return .{
        .backend = own.served.backend(),
        .facts = own.served.facts(),
        .rows = @intCast(be.max_window),
        .stream_bytes = std.math.cast(usize, per_stream_total) orelse return error.OutOfMemory,
        .free_streams = @intCast(streams),
        .ctx = own,
        .deinit = release,
        .target = &own.served,
    };
}

fn release(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    own.served.deinit();
    own.engine.deinit();
    own.kv.deinit();
    own.lin.deinit();
    own.weights.deinit();
    own.stream.deinit();
    own.ops.unload();
    own.gpa.destroy(own);
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.BuiltWithoutKernels => "Muse-Glimmer-1.5-30B on CUDA requires compiled Muse-Glimmer kernel fatbins (-Dnvcc or -Dfatbins)",
        error.CapturedKernels => "Muse-Glimmer-1.5-30B runs on its own CUDA kernels: unset TENSORFOLD_CUDA_KERNELS",
        error.VisionNotEnabled => "Muse-Glimmer-1.5-30B on CUDA is text-only: serve without --vision or image inputs",
        error.UnsupportedDtype => "Muse-Glimmer-1.5-30B on CUDA requires verbatim BF16 or FP16 checkpoints with no quantization",
        error.UnsupportedModelType, error.BadConfig, error.InvalidConfig, error.LayerPattern, error.UnsupportedRope, error.HeadDim, error.GroupSize, error.TooManyLayers, error.UnsupportedActivation, error.Unsupported => "checkpoint config.json does not match a supported Muse-Glimmer-1.5-30B geometry",
        error.MissingTensor, error.UnexpectedTensor, error.InvalidShape => "checkpoint safetensors manifest does not match Muse-Glimmer-1.5-30B verbatim BF16/FP16 text weights",
        error.ContextOverWindow, error.PastContext => "request exceeds the active Muse-Glimmer-1.5-30B context window: lower prompt/max_tokens or raise --context",
        error.NonFiniteLogits => "Muse-Glimmer-1.5-30B produced non-finite logits: stopping request cleanly",
        error.NoFreeSlot => "every Muse-Glimmer-1.5-30B stream slot is busy: retry once a request completes",
        error.NoDraftHead => "Muse-Glimmer-1.5-30B on CUDA has no built-in draft head",
        error.StructuresUnsupported => "structured output masks are not enabled for Muse-Glimmer-1.5-30B on CUDA yet",
        error.ParallelPastRound => "--parallel: Muse-Glimmer-1.5-30B on CUDA holds at most 64 concurrent streams",
        error.ParallelPastMemory => "--parallel: CUDA memory fits fewer verbatim BF16/FP16 Muse-Glimmer streams than asked; lower --parallel or --context",
        error.NoStreamFits => "CUDA memory fits no Muse-Glimmer-1.5-30B stream after weights; lower --context or free device memory",
        else => null,
    };
}
