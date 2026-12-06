//! ERNIE 5.5 (`ernie5_5_moe`) native CUDA family entry at one rank: the lane backend, DSA rows on the engine's pool.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const api = @import("engine_api");
const kv = core.kv_pool;
const weights = @import("weights.zig");
const model = @import("model.zig");
const backend = @import("backend.zig");
const snap = @import("snap.zig");
const Paging = @import("pages.zig").Paging;

pub const model_type = "ernie5_5_moe";
pub const formats: []const []const u8 = &.{ "fp8-block128", "mxfp4" };
pub const default_context: i64 = 32768;
pub const max_segments: u32 = 1;
/// A prompt chunk's rows (the model's `rows`), the store's grid for a call's HCA rings.
pub const prompt_rows: u32 = 256;
pub const window_rows: u32 = model.window_rows;
pub const takes_drafter = false;
pub const drafter_refusal = "--drafter: ERNIE 5.5 on CUDA loads no external drafter; serve without --drafter (copied drafts need none)";
pub const explains_open = true;

pub const Options = struct { context: usize, drafts: bool, segments: usize = 1, slide: bool = false };

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32 = 0,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    target: *backend.Ernie,
    layout: ?kv.Layout = null,
    engine_paged: bool = true, // every stream's DSA rows are pool pages, the engine's own too
};

const Owned = struct {
    gpa: std.mem.Allocator,
    w: weights.Weights,
    k: model.Kernels,
    s: cuda.Stream,
    m: model.Model,
    b: backend.Ernie,
};

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (kernels != null) return error.CapturedKernels;
    const sm = try ctx.capability();
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;
    own.w = try weights.load(gpa, io, ctx.d, dir, null);
    errdefer own.w.deinit();
    own.k = try model.Kernels.load(ctx.d, sm / 10);
    errdefer own.k.unload();
    own.s = try cuda.Stream.init(ctx.d, false);
    errdefer own.s.deinit();
    // a stream may hold its prompt and reply and a verify window past them
    own.m = try model.Model.init(gpa, ctx.d, own.s, &own.w, &own.k, prompt_rows, @intCast(o.context + window_rows), false);
    errdefer own.m.deinit();
    own.b = try backend.Ernie.init(gpa, &own.m, 1);
    errdefer own.b.deinit();
    const layout = own.m.layout();
    std.log.info("ernie5_5: world=1, layers={d}, context={d}, DSA rows on {d}-position pages ({d} B/tok, fixed {d:.1} MiB/stream)", .{ own.w.config.layers, o.context, Paging.rows, layout.token_bytes, @as(f64, @floatFromInt(layout.fixed_bytes)) / (1 << 20) });
    return .{
        .backend = own.b.backend(),
        .facts = own.b.facts(),
        .rows = window_rows,
        .stream_bytes = @intCast(layout.fixed_bytes),
        .ctx = own,
        .deinit = release,
        .target = &own.b,
        .layout = layout,
    };
}

fn of(ptr: *anyopaque) *Owned {
    return @ptrCast(@alignCast(ptr));
}

fn release(ptr: *anyopaque) void {
    const own = of(ptr);
    own.b.deinit();
    own.m.deinit();
    own.s.deinit();
    own.k.unload();
    own.w.deinit();
    own.gpa.destroy(own);
}

/// The planned streams and the pool's pages: the backend opens at most that many streams on them.
pub fn attach(ptr: *anyopaque, extra_streams: u32, pages: usize) !void {
    const own = of(ptr);
    own.b.max_streams = 1 + extra_streams;
    try own.m.page(pages);
}

/// Whether a request's stream opens now: a free stream and its positions' pages (one past the window refuses by name).
pub fn fits(ptr: *anyopaque, prompt: u32, max_new: u32) bool {
    const own = of(ptr);
    const cap = backend.Ernie.positions(prompt, max_new);
    if (cap > own.m.store.positions) return true;
    const free = own.b.lanes.count() < own.b.max_streams;
    if (own.m.paging) |*pg| return free and pg.pool.fits(Paging.pages(cap));
    return free;
}

pub fn kvPool(ptr: *anyopaque) ?kv.Source {
    if (of(ptr).m.paging) |*pg| return .{ .pool = &pg.pool, .page_tokens = Paging.rows };
    return null;
}

fn target(ptr: *anyopaque) *backend.Ernie {
    return @ptrCast(@alignCast(ptr));
}

pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    return snap.bytes(target(ptr).m, at);
}

/// The owner's (its stream's) first `at` positions on the host: the pass calls it at a mark, all it holds then.
pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
    return @ptrCast(try target(ptr).save(s, at));
}

/// A kept state goes in at its stream's open (`reuse.saved`), not through the store.
pub fn snap_restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {
    return error.RestoredAtOpen;
}

pub fn snap_drop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
    snap.drop(target(ptr).gpa, @ptrCast(@alignCast(saved)));
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.CapturedKernels => "TENSORFOLD_CUDA_KERNELS: ERNIE 5.5 runs its own CUDA kernels only; serve with native or unset",
        error.NotErnie55 => "not an ERNIE 5.5 checkpoint: architectures Ernie5_5_MoeForCausalLM, model_type ernie5_5_moe",
        error.Quant => "ERNIE 5.5 on CUDA reads FP8 E4M3 in 128x128 blocks with MXFP4 routed experts (the FP4 release)",
        error.PromptTooLong, error.StoreFull => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.LaneMemory, error.NoFreeSlot => "every stream's pages are in use: retry when a stream finishes",
        error.NoDraftHead => "ERNIE 5.5 on CUDA drafts by copying (no draft head is loaded)",
        error.NonFiniteLogits => "the model's logits were not finite for this request",
        else => null,
    };
}

test "explain names the refusals a request meets" {
    try std.testing.expect(explain(null, error.PromptTooLong) != null);
    try std.testing.expect(explain(null, error.LaneMemory) != null);
    try std.testing.expect(explain(null, error.OutOfMemory) == null);
    std.testing.refAllDecls(@This());
}
