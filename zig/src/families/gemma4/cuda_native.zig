//! Gemma 4 (affine-4/64 text), images and native assistant/DFlash paths behind the CUDA registry.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const lanes = @import("lanes");
const wts = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");
const fwd = @import("cuda_forward.zig");
const be = @import("cuda_backend.zig");
const snap = @import("cuda_snap.zig");
const asst = @import("cuda_assistant.zig");
const cv = @import("cuda_vision.zig");
const tw = @import("cuda_tower.zig");
const kv = @import("core").kv_pool;
const shared = @import("cuda_shared.zig");
const dfl = @import("cuda_dflash.zig");
const vonly = @import("cuda_vonly.zig");
const cfg = @import("config_base.zig").WithWidths(@import("cuda_widths.zig"));

/// The registry's entry for one model_type: gemma4_unified (12B) or gemma4 (31B).
pub fn Family(comptime name: []const u8) type {
    return struct {
        pub const model_type = name;
        pub const formats: []const []const u8 = if (std.mem.eql(u8, name, "gemma4")) &.{ "mlx-q2g64", "mlx-q3g64", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64", "exlr8" } else &.{ "mlx-q2g64", "mlx-q3g64", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64" };
        pub const default_context: i64 = 32768;
        pub const max_segments: u32 = 1;
        pub const prompt_rows: u32 = be.prompt_rows;
        pub const snap_lookahead: u32 = 0;
        pub const kept_view = @import("cuda_disk.zig"); // the disk store's image (native/cuda_kept.zig)
        pub const share_grid: u32 = be.prompt_rows;
        pub const window_rows: u32 = be.max_window;
        pub const attach = native.attach;
        pub const fits = native.fits;
        pub const share_pool = native.share_pool;
        pub const share_attach = native.share_attach;
        pub const kvPool = native.kvPool;
        pub const takes_drafter = true;
        pub const openDrafter = native.openDrafter;
        pub const explains_open = true;
        /// An image's most tokens (the processor's largest budget) unless --image-tokens says otherwise.
        pub const default_image_tokens: u32 = 280;
        pub const vision = cv;
        pub const Room = native.Room;
        pub const Options = native.Options;
        pub const Loaded = native.Loaded;
        pub const open = native.open;
        pub const hostEmbeddingWeightBytes = native.hostEmbeddingWeightBytes;
        pub const hostEmbeddingStageBytes = native.hostEmbeddingStageBytes;
        pub const hostEmbeddingPlan = native.hostEmbeddingPlan;
        pub const snap_bytes = native.snap_bytes;
        pub const snap_save = native.snap_save;
        pub const snap_restore = native.snap_restore;
        pub const snap_drop = native.snap_drop;
        pub const explain = native.explain;
    };
}

const native = @This();

/// The server's reading of the room left after the weights; null if unreadable.
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
pub const HostEmbeddingPlan = cuda.host_memory.HostEmbeddingPlan;
/// No `precision` field (refused by name). --vision: the 12B's embedder. kv_pages false, a drafter or env =0: linear.
pub const Options = struct { variant: ?[]const u8 = null, context: usize, drafts: bool, segments: usize = 1, slide: bool = false, lanes: u32 = 8, lanes_fixed: bool = false, room: ?Room = null, vision: ?cv.Limits = null, drafter: ?[]const u8 = null, kv_pages: bool = true, learn_conversations: bool = false, embedding_residency: api.EmbeddingResidency = .auto, embedding_residency_explicit: bool = false };

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    target: *be.Gemma,
    layout: ?kv.Layout = null,
    engine_paged: bool = true,
    /// --vision: what the server's image requests reach (native/cuda_vision_offer.zig).
    vision: ?*cv.Vision = null,
};

const Owned = struct { gpa: std.mem.Allocator, w: wts.Weights, k: kern.Kernels, s: cuda.Stream, m: fwd.Model, gb: be.Gemma, v: ?*cv.Vision = null, room: ?Room = null };

/// Streams to allocate in `room`: as asked, else (auto) the most that fit; a fixed count past them or a round refuses.
fn fit(room: u64, asked: u32, fixed: bool, plan: anytype) !usize {
    if (fixed and asked > be.round_rows) return error.ParallelPastRound;
    var n = std.math.clamp(@as(usize, asked), 1, be.round_rows);
    while (try plan.bytes(n) > room) : (n -= 1) {
        if (fixed) return error.ParallelPastMemory;
        if (n == 1) return error.NoStreamFits;
    }
    return n;
}

const Plan = struct {
    own: *const Owned,
    d: *const cuda.Driver,
    context: usize,
    /// What open allocates beside the streams: the vision workspace and the drafter's weights.
    beside: u64,
    paged: bool,
    v_only: bool = false,

    fn bytes(p: Plan, n: usize) !u64 {
        const o = p.own;
        return try fwd.Model.openPagedBytesVOnlyCap(o.gpa, p.d, o.s, &o.w, p.context, n, p.paged, o.k.cap, p.v_only) + be.Gemma.openBytes(if (p.paged) be.round_rows else n) + p.beside;
    }
};

/// Global caches in pool pages: asked, no drafter (its paged verify trails main), TENSORFOLD_GEMMA4_KV_PAGES not 0.
fn pagesOn(o: Options) bool {
    const off = if (@import("core").profile.get(.TENSORFOLD_GEMMA4_KV_PAGES)) |v| std.mem.eql(u8, v, "0") else false;
    return o.kv_pages and !(o.drafts and o.drafter != null) and !off;
}

/// The device bytes of the image path's workspace (the 31B's tower or the 12B's embedder), 0 without --vision.
fn visionBytes(vision: bool, tower: bool) u64 {
    if (!vision) return 0;
    return if (tower) tw.Tower.workspaceBytes() else cv.Embedder.workspaceBytes();
}

/// The drafter's weights on the device: the checkpoint's files, a DFlash drafter's bf16 linears made 4-bit (5/16).
fn drafterBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var total: u64 = 0;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (std.mem.endsWith(u8, e.name, ".safetensors")) total += (try d.statFile(io, e.name, .{})).size;
    }
    return if (try dfl.isDFlash(gpa, io, dir)) total / 16 * 5 else total;
}

/// Positions a stream's caches hold: whole 1,024s.
fn positions(context: usize) usize {
    return (context + 1023) / 1024 * 1024;
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    const priority_copies = try cuda.priority_copies.read("TF_GEMMA4_COPIES", o.drafts);
    if (kernels != null) return error.CapturedKernels;
    if (o.lanes_fixed and o.lanes > be.round_rows) return error.ParallelPastRound;
    var host_plan: HostEmbeddingPlan = .{};
    if (o.embedding_residency == .host) {
        try wts.requireHostEmbeddingDevice(ctx);
        const c = try cfg.Config.read(gpa, io, dir);
        if (!wts.supportsHostEmbedding(c)) return error.GemmaEmbeddingHostFormatUnsupported;
        host_plan = try plannedHostEmbedding(c);
    }
    // TF_KV_SHARE keeps prompts as the pool's pages, so it pages too; otherwise the default, unless turned off
    const paged = try @import("core").kv_prompts.sharing() > 0 or pagesOn(o);
    // TF_GEMMA4_V_ONLY's refusals from the config alone, before a kernel, weight or stream exists (cuda_vonly.zig)
    const kv_share = try @import("core").kv_prompts.sharing() > 0;
    const v_only = try vonly.gate(gpa, io, dir, paged, kv_share, o.drafts and o.drafter != null, o.learn_conversations);
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .w = undefined, .k = undefined, .s = undefined, .m = undefined, .gb = undefined };
    own.k = try kern.Kernels.load(ctx);
    errdefer own.k.deinit();
    if (paged) try own.k.win.loadPages(ctx.d);
    if (v_only) own.k.vo = try cuda.window_vonly.VOnly.load(ctx.d);
    own.s = try cuda.Stream.init(ctx.d, false);
    errdefer own.s.deinit();
    own.w = try wts.loadVariantWithHostEmbedding(gpa, io, ctx, own.s, &own.k, dir, null, o.vision != null, o.variant, o.embedding_residency == .host, host_plan);
    errdefer own.w.deinit();
    if (own.w.host_embed) |table| std.log.info("gemma4: moved {d:.2} GiB of packed affine token embeddings and tied-head weights from device memory to mapped pinned host RAM", .{gib(@intCast(table.bytes.len))});
    // pages alias a shared layer's owner (cuda_pages.alias); the TF_KV_SHARE store is not checked with them yet
    if (try @import("core").kv_prompts.sharing() > 0 and own.w.config.geo.shared_layers > 0) return error.SharedCacheOwnersNotServed;
    const context = @min(positions(o.context), own.w.config.context);
    const beside = visionBytes(o.vision != null, own.w.tower != null) + if (o.drafter) |dd| (if (o.drafts) try drafterBytes(gpa, io, dd) else 0) else 0;
    const plan: Plan = .{
        .own = own,
        .d = ctx.d,
        .context = context,
        .beside = beside,
        .paged = paged,
        .v_only = v_only,
    };
    own.room = o.room;
    const room: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
    const n = (if (paged) fitFirst(room, plan) else fit(room, o.lanes, o.lanes_fixed, plan)) catch |e| {
        if (e == error.ParallelPastMemory) {
            const most = fit(room, o.lanes, false, plan) catch 0;
            std.log.err("--parallel {d} needs {d:.2} GiB at a {d}-token window and the CUDA memory budget leaves {d:.2} GiB after the weights: {d} stream{s} fit", .{ o.lanes, gib(try plan.bytes(o.lanes)), context, gib(room), most, if (most == 1) "" else "s" });
        }
        return e;
    };
    own.m = try fwd.Model.initPagedVOnlyCap(gpa, ctx.d, own.s, &own.w, context, n, paged, own.k.cap, v_only);
    errdefer own.m.deinit();
    const most = own.m.prompt_most;
    const busy = fwd.prompt_rows;
    if (most != busy) std.log.info("gemma4: prompt passes of {d} rows, {d} beside a decode", .{ most, busy });
    own.m.graphed = !if (@import("core").profile.get(.TENSORFOLD_GEMMA4_GRAPHS)) |v| std.mem.eql(u8, v, "0") else false;
    own.gb = try be.Gemma.init(gpa, ctx.d, &own.m, &own.k, own.s);
    own.gb.priority_copies = priority_copies;
    errdefer own.gb.deinit();
    if (o.vision) |lim| {
        const v = try gpa.create(cv.Vision);
        errdefer gpa.destroy(v);
        v.* = .{ .gpa = gpa, .io = io, .limits = lim, .e = if (own.w.tower) |*t| .{ .tower = try tw.Tower.init(gpa, ctx.d, t, &own.k) } else .{ .embedder = try cv.Embedder.init(gpa, ctx.d, &own.w.vision.?, &own.k) } };
        own.v = v;
        own.gb.vision = v;
    }
    const keys = if (v_only) vonly.keyBytes(own.w.config.geo, own.w.layers.len, context) else 0;
    return .{
        .backend = own.gb.backend(),
        .facts = own.gb.facts(),
        .rows = be.max_window,
        .stream_bytes = fwd.Model.streamBytes(own.w.config.geo, own.w.layers.len, context, own.m.ringRows()) - keys,
        .free_streams = @intCast(n),
        .ctx = own,
        .deinit = release,
        .target = &own.gb,
        .layout = if (paged) fwd.pages.layout(&own.m) else null,
        .vision = own.v,
    };
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

fn gemma(ptr: *anyopaque) *be.Gemma {
    return @ptrCast(@alignCast(ptr));
}

fn fitFirst(room: u64, plan: Plan) !usize {
    if (try plan.bytes(1) > room) return error.NoStreamFits;
    return 1;
}

pub fn attach(p: *anyopaque, streams: u32, count: usize) !void {
    const own: *Owned = @ptrCast(@alignCast(p));
    try shared.attach(&own.gb, streams, count);
}

pub fn fits(p: *anyopaque, prompt: u32, max_new: u32) bool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return shared.admits(&own.gb, prompt, max_new);
}

pub fn share_pool(p: *anyopaque) ?*kv.Pool {
    const x = gemma(p);
    return if (x.pool) |*pool| pool else null;
}

pub fn share_attach(p: *anyopaque, prompts: ?@import("core").kv_prompts.Prompts) void {
    gemma(p).prompts = prompts;
}

pub fn kvPool(p: *anyopaque) ?kv.Source {
    const own: *Owned = @ptrCast(@alignCast(p));
    return if (own.gb.pool) |*pool| .{ .pool = pool, .page_tokens = fwd.pages.tokens } else null;
}

pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    const g = gemma(ptr);
    if (g.prompts != null) return snap.blobPages(g.m, at, at) * fwd.pages.pageBytes(g.m);
    return snap.bytes(g.m, at) + (if (g.keeper) |kp| kp.bytes(kp.ctx, at) else 0);
}

pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    return @ptrCast(try gemma(ptr).saveState(owner, at));
}

pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    return gemma(ptr).restoreState(owner, @ptrCast(@alignCast(saved)));
}

pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    gemma(ptr).dropState(@ptrCast(@alignCast(saved)));
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.SharedCacheOwnersNotServed => "TF_KV_SHARE: Gemma shared-layer cache owners are not served by this page adapter; unset TF_KV_SHARE",
        error.SharedDFlashNotServed => "TF_KV_SHARE: Gemma keeps the MTP assistant's state, but DFlash needs its own context snapshots; unset TF_KV_SHARE with a DFlash drafter",
        error.BadKvShare => "TF_KV_SHARE takes a nonnegative count of kept prompt states (0 or unset: copies)",
        error.PastContext => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.NoFreeSlot => "every stream's caches are in use: retry once another request ends",
        error.NoDraftHead => "Gemma 4 on CUDA drafts with an assistant loaded by --drafter, or from the prompt's own text",
        error.GemmaDrafterNotServed => "--drafter: Gemma 4 on CUDA loads the target's MTP assistant (gemma4_unified_assistant for the 12B, gemma4_assistant for the 31B) or a DFlash drafter (DFlashDraftModel)",
        error.DraftForAnotherTarget => "--drafter: this DFlash drafter was trained for another target (its width or tapped layers do not fit)",
        error.NotDFlashV1, error.UnsupportedDraftMask, error.UnsupportedDraftShape => "--drafter: this DFlash drafter's layout is not the stock one this engine serves",
        error.AssistantForAnotherTarget => "--drafter: this assistant was trained for another Gemma 4 target (its backbone width or key heads differ)",
        error.UnsupportedAssistantGeometry, error.UnsupportedAssistantType, error.UnsupportedAssistantRotary, error.UnsupportedAssistantQuantization, error.AssistantOrderedEmbeddingsNotServed => "--drafter: this Gemma 4 assistant's layout is not the stock one this engine serves",
        error.DrafterBitsUnsupported => "--drafter-bits: the Gemma 4 assistant runs at 4 bits on CUDA",
        error.NoGemmaVision => "--vision: this Gemma 4 checkpoint has no image embedder (vision_embedder. and embed_vision. tensors)",
        error.GemmaVisionDenseQuantized => "--vision: this checkpoint's patch_dense is quantized, and the embedder reads it as bf16 (as the reference does): use a conversion that keeps it bf16",
        error.GemmaEmbeddingHostUnavailableOnUnifiedMemory => "--embedding-residency host: mapped host offload needs separate system and device memory; this CUDA device uses unified memory",
        error.GemmaEmbeddingHostMappingUnsupported => "--embedding-residency host: this CUDA device cannot map pinned host memory into its device address space",
        error.GemmaEmbeddingHostFormatUnsupported => "--embedding-residency host: Gemma 4 on CUDA supports host offload for the packed 4-bit, group-64 token table only",
        error.GemmaEmbeddingHostAdmissionRefused => "--embedding-residency host: the mapped host placement and serving commitments do not fit the current host memory budget",
        error.GemmaEmbeddingHostAllocationFailed => "--embedding-residency host: could not allocate the packed token table or its staging in mapped pinned host RAM",
        error.GemmaEmbeddingHostMappingFailed => "--embedding-residency host: CUDA could not map pinned host memory into the device address space",
        error.GemmaEmbeddingHostShapeUnsupported => "--embedding-residency host: this packed token table's dimensions cannot be tiled safely for mapped host storage",
        error.PartMetadataPackerUnavailable => "--embedding-residency host: the loaded CUDA affine4 pack module does not include the chunked metadata packer required for this table",
        error.GemmaLayerInputBf16NotServed => "Gemma 4 E-series on CUDA requires packed affine per-layer input linears and table; this checkpoint has a BF16 per-layer input tensor",
        error.GemmaServedWithoutVision => "this request has images, and the server was started without --vision",
        error.StructuresUnsupported => "structured output is not built for Gemma 4 on CUDA yet",
        error.NonFiniteLogits => "the model's logits went non-finite at this row: the request is stopped rather than answered from them",
        error.CapturedKernels => "Gemma 4 runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS",
        error.ParallelPastRound => std.fmt.comptimePrint("--parallel: Gemma 4 on CUDA holds at most {d} streams (a round's rows): serve --parallel {d} or fewer, or auto", .{ be.round_rows, be.round_rows }),
        error.ParallelPastMemory => "--parallel: the CUDA memory budget fits fewer Gemma 4 streams than asked (each stream's caches are allocated at load): lower --parallel or --context, serve --parallel auto, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        error.DrafterPastMemory => "--drafter: the CUDA memory budget leaves less room than the drafter's weights need after the streams: lower --parallel or --context, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        error.BadChunkSolo => "TF_GEMMA4_CHUNK_SOLO: a solo prompt pass's rows, a multiple of 512 up to 4096",
        error.GemmaMoeExpertWidthNotServed => "Gemma 4 26B-A4B MoE on CUDA serves MLX 4-bit g64 experts (router.proj may be affine or bf16)",
        error.NoStreamFits => "the CUDA memory budget fits no Gemma 4 stream after the weights: lower --context, free device memory, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        else => vonly.explain(err),
    };
}

/// Device weight bytes removed from admission for the single tied Q4 table stored on the host.
pub fn hostEmbeddingWeightBytes(gpa: std.mem.Allocator, io: std.Io, o: api.Open) !u64 {
    if (o.embedding_residency == null or o.embedding_residency.? != .host) return 0;
    const c = try cfg.Config.read(gpa, io, o.dir);
    try wts.requireSupportedConfig(c);
    if (!wts.supportsHostEmbedding(c)) return error.GemmaEmbeddingHostFormatUnsupported;
    return wts.hostEmbeddingBytes(c) orelse 0;
}

/// Plan the mapped table, its packing peak, and the largest fixed pinned buffer used by serving.
pub fn hostEmbeddingPlan(gpa: std.mem.Allocator, io: std.Io, o: api.Open) !HostEmbeddingPlan {
    if (o.embedding_residency == null or o.embedding_residency.? != .host) return .{};
    const c = try cfg.Config.read(gpa, io, o.dir);
    try wts.requireSupportedConfig(c);
    return plannedHostEmbedding(c);
}

fn plannedHostEmbedding(c: cfg.Config) !HostEmbeddingPlan {
    const persistent = wts.hostEmbeddingBytes(c) orelse return error.GemmaEmbeddingHostFormatUnsupported;
    const staging = try wts.hostEmbeddingMappedStageBytes(c);
    const graph = if (@import("cuda_argmax_graph.zig").on())
        @as(u64, @intCast(@import("cuda_argmax_graph.zig").hostBytes(@import("cuda_solo.zig").limits.most)))
    else
        0;
    const serving = std.math.add(u64, persistent, graph) catch return error.GemmaEmbeddingHostShapeUnsupported;
    return .{ .persistent = persistent, .staging = staging, .host_serving = serving };
}

test "host embedding admission includes loading and serving pinned allocations" {
    const c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/config.json"));
    const plan = try plannedHostEmbedding(c);
    const persistent = wts.hostEmbeddingBytes(c).?;
    const staging = try wts.hostEmbeddingMappedStageBytes(c);
    const argmax = @import("cuda_argmax_graph.zig");
    const solo = @import("cuda_solo.zig");
    const graph: u64 = if (argmax.on()) @intCast(argmax.hostBytes(solo.limits.most)) else 0;
    try std.testing.expect(solo.limits.most >= solo.defaultRows(120));
    try std.testing.expectEqual(persistent, plan.persistent);
    try std.testing.expectEqual(staging, plan.staging);
    try std.testing.expectEqual(persistent + graph, plan.host_serving);
    try std.testing.expectEqual(@as(?u64, null), plan.host_startup_peak);
    try std.testing.expectEqual(@as(u64, 0), plan.host_future_commitment);
    try std.testing.expectEqual(@max(persistent + staging, persistent + graph), try plan.peak());
}

/// The non-head device staging peak remaining after a mapped-host embedding request.
pub fn hostEmbeddingStageBytes(gpa: std.mem.Allocator, io: std.Io, o: api.Open) !u64 {
    if (o.embedding_residency == null or o.embedding_residency.? != .host) return 0;
    const c = try cfg.Config.read(gpa, io, o.dir);
    if (!wts.supportsHostEmbedding(c)) return 0;
    return @intCast(try wts.hostEmbeddingStageBytes(c, o.vision != null));
}

/// --drafter: the target's MTP assistant over its caches, or z-lab's DFlash drafter on the 31B's taps.
pub fn openDrafter(gpa: std.mem.Allocator, io: std.Io, p: *anyopaque, dir: []const u8, bits: u8) !struct { drafter: lanes.drafter.Drafter, ctx: *anyopaque, close: *const fn (*anyopaque) void, reserve: *const fn (*anyopaque, u32) anyerror!void } {
    if (bits != 4) return error.DrafterBitsUnsupported;
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.gb.lanes.count() != 0) return error.TapsAfterStreams;
    if (own.room) |r| if (r.read(r.ctx)) |left| if (left < try drafterBytes(gpa, io, dir)) return error.DrafterPastMemory;
    if (try dfl.isDFlash(gpa, io, dir)) {
        if (own.m.paged) return error.SharedDFlashNotServed;
        const d = try dfl.Drafter.init(gpa, io, &own.gb, dir);
        errdefer d.deinit();
        own.gb.keeper = .{ .ctx = d, .bytes = keptBytes, .keep = keepLane };
        return .{ .drafter = d.drafter(), .ctx = d, .close = closeDFlash, .reserve = reserveNone };
    }
    if (!try asst.isAssistant(gpa, io, dir)) return error.GemmaDrafterNotServed;
    const d = try asst.Drafter.init(gpa, io, &own.gb, dir);
    own.gb.relocated = .{ .ctx = d, .call = asst.Drafter.relocate };
    return .{ .drafter = d.drafter(), .ctx = d, .close = closeDrafter, .reserve = reserveNone };
}

fn closeDrafter(p: *anyopaque) void {
    const d: *asst.Drafter = @ptrCast(@alignCast(p));
    d.gb.relocated = null;
    d.deinit();
}

fn closeDFlash(p: *anyopaque) void {
    const d: *dfl.Drafter = @ptrCast(@alignCast(p));
    d.gb.keeper = null;
    d.deinit();
}

fn keptBytes(p: *anyopaque, at: usize) u64 {
    const d: *dfl.Drafter = @ptrCast(@alignCast(p));
    return d.keptBytes(at);
}

fn keepLane(p: *anyopaque, s: *const lanes.Stream, k: *snap.Saved) anyerror!void {
    const d: *dfl.Drafter = @ptrCast(@alignCast(p));
    return d.keep(s, k);
}

fn reserveNone(_: *anyopaque, _: u32) anyerror!void {}

fn release(p: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.gb.deinit();
    if (own.v) |v| {
        v.deinit();
        own.gpa.destroy(v);
    }
    own.m.deinit();
    own.w.deinit();
    own.s.deinit();
    own.k.deinit();
    own.gpa.destroy(own);
}

test "every refusal of its own is worded, the rest left to the server" {
    for ([_]anyerror{ error.PastContext, error.NoFreeSlot, error.NoDraftHead, error.StructuresUnsupported, error.NonFiniteLogits, error.CapturedKernels, error.ParallelPastRound, error.ParallelPastMemory, error.NoStreamFits, error.DrafterPastMemory, error.GemmaDrafterNotServed, error.AssistantForAnotherTarget, error.DrafterBitsUnsupported, error.NoGemmaVision, error.GemmaVisionDenseQuantized, error.GemmaMoeExpertWidthNotServed }) |e| {
        try std.testing.expect(explain(null, e) != null);
    }
    try std.testing.expect(explain(null, error.OutOfMemory) == null);
    try std.testing.expectEqualStrings("gemma4_unified", Family("gemma4_unified").model_type);
}

const Fake = struct {
    stream: u64,
    fixed: u64,
    fn bytes(f: Fake, n: usize) !u64 {
        return f.fixed + n * f.stream;
    }
};

test "the streams allocated at open fit the room the weights leave: auto takes what fits, a fixed count refuses" {
    const g: u64 = 1 << 30;
    const one: Fake = .{ .stream = g, .fixed = 0 };
    try std.testing.expectEqual(@as(usize, 2), try fit(2 * g, 8, false, one));
    try std.testing.expectError(error.ParallelPastMemory, fit(2 * g, 8, true, one));
    try std.testing.expectError(error.NoStreamFits, fit(g - 1, 8, false, one));
    try std.testing.expectError(error.ParallelPastRound, fit(1024 * g, be.round_rows + 1, true, one));
}

test "admission counts the vision workspace: more bytes per open, fewer streams under a tight room" {
    const g: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u64, 0), visionBytes(false, true));
    try std.testing.expect(visionBytes(true, true) > 0 and visionBytes(true, false) > 0);
    const plain: Fake = .{ .stream = g, .fixed = visionBytes(false, true) };
    const with: Fake = .{ .stream = g, .fixed = visionBytes(true, true) };
    try std.testing.expect(try with.bytes(2) > try plain.bytes(2));
    const room = 4 * g + visionBytes(true, true) / 2;
    try std.testing.expectEqual(@as(usize, 4), try fit(room, 8, false, plain));
    try std.testing.expectEqual(@as(usize, 3), try fit(room, 8, false, with));
}
