//! Muse Glimmer 1.5 CUDA registry entrypoint: paged KV, snapshots, DFlash-2, refusals.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const kv = @import("core").kv_pool;
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const be = @import("backend.zig");
const snap = @import("snap.zig");
const dfl = @import("dflash2.zig");

pub const model_type = "muse_glimmer";
pub const cuda_also_model_types: []const []const u8 = &.{"muse_glimmer_text"};
pub const formats: []const []const u8 = &.{ "bf16", "modelopt-nvfp4" };
pub const default_context: i64 = 32768;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = be.prompt_rows;
pub const snap_lookahead: u32 = 0;
pub const window_rows: u32 = be.max_window;
pub const explains_open = true;
pub const takes_drafter = true;

pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };

pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    lanes: u32 = 8,
    lanes_fixed: bool = false,
    room: ?Room = null,
    drafter: ?[]const u8 = null,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    target: *be.Backend,
    layout: ?kv.Layout = null,
    engine_paged: bool = true,
};

const Owned = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    w: wts.Weights,
    k: kern.Kernels,
    s: cuda.Stream,
    m: mdl.Model,
    mb: be.Backend,
    draft: ?*dfl.Drafter = null,
};

pub const OpenedDrafter = struct {
    drafter: lanes.drafter.Drafter,
    ctx: *anyopaque,
    close: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
    prepare: struct {
        ctx: *anyopaque,
        run: *const fn (*anyopaque) anyerror!lanes.drafter.Facts,
        bytes: usize = 0,
    },
};

const Plan = struct {
    own: *const Owned,
    d: *const cuda.Driver,
    context: usize,
    paged: bool,

    fn bytes(p: Plan, n: usize) !u64 {
        const o = p.own;
        return try mdl.Model.openBytes(o.gpa, p.d, o.s, &o.w, &o.k, p.context, n, p.paged) +
            be.Backend.openBytes(if (p.paged) be.round_rows else n);
    }
};

fn fitFirst(room: u64, plan: Plan) !usize {
    if (try plan.bytes(1) > room) return error.NoStreamFits;
    return 1;
}

pub fn attach(p: *anyopaque, streams: u32, n: usize) !void {
    const own: *Owned = @ptrCast(@alignCast(p));
    try own.mb.attach(streams, n);
}

pub fn fits(p: *anyopaque, prompt: u32, max_tokens: u32) bool {
    const own: *const Owned = @ptrCast(@alignCast(p));
    return own.mb.admits(prompt, max_tokens);
}

pub fn ledgerPool(p: *anyopaque) ?*kv.Pool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return if (own.mb.pool) |*pool| pool else null;
}

pub fn snap_bytes(p: *anyopaque, at: u32) u64 {
    const t: *const be.Backend = @ptrCast(@alignCast(p));
    return snap.bytesFor(at, t.m.w.kv_width);
}

pub fn snap_save(p: *anyopaque, owner: ?*anyopaque, at: u32) !*anyopaque {
    const t: *be.Backend = @ptrCast(@alignCast(p));
    return @ptrCast(try t.saveState(owner, at));
}

pub fn snap_restore(p: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) !void {
    const t: *be.Backend = @ptrCast(@alignCast(p));
    return t.restoreState(owner, @ptrCast(@alignCast(saved)));
}

pub fn snap_drop(p: *anyopaque, saved: *anyopaque) void {
    const t: *be.Backend = @ptrCast(@alignCast(p));
    t.dropState(@ptrCast(@alignCast(saved)));
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (kernels != null) return error.CapturedKernels;
    if (o.lanes_fixed and o.lanes > be.round_rows) return error.ParallelPastRound;

    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .d = ctx.d, .w = undefined, .k = undefined, .s = undefined, .m = undefined, .mb = undefined };

    own.k = try kern.Kernels.load(ctx);
    errdefer own.k.deinit();
    own.s = try cuda.Stream.init(ctx.d, true);
    errdefer own.s.deinit();
    own.w = try wts.load(gpa, io, ctx.d, own.s, &own.k, dir, null);
    errdefer own.w.deinit();
    const paged = true;
    const plan: Plan = .{ .own = own, .d = ctx.d, .context = o.context, .paged = paged };
    const streams = if (o.room) |r| if (r.read(r.ctx)) |room| try fitFirst(room, plan) else 1 else 1;
    own.m = try mdl.Model.init(gpa, ctx.d, own.s, &own.w, &own.k, o.context, streams, paged);
    errdefer own.m.deinit();
    own.mb = try be.Backend.init(gpa, ctx.d, &own.m, &own.k, own.s);
    errdefer own.mb.deinit();
    var facts = own.mb.facts();
    facts.copy_drafts = o.drafts;
    return .{
        .backend = own.mb.backend(),
        .facts = facts,
        .rows = be.round_rows,
        .stream_bytes = mdl.Model.streamBytesFor(own.m.context, own.w.kv_width),
        .free_streams = @intCast(streams),
        .ctx = own,
        .deinit = deinit,
        .target = &own.mb,
        .layout = own.m.layout(),
        .engine_paged = true,
    };
}

pub fn openDrafter(gpa: std.mem.Allocator, io: std.Io, p: *anyopaque, dir: []const u8, bits: u8) !OpenedDrafter {
    _ = bits;
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.draft != null or own.mb.lanes.count() != 0) return error.TapsAfterStreams;
    own.draft = try dfl.Drafter.open(gpa, io, own.d, &own.m, &own.k, own.s, dir);
    return .{
        .drafter = own.draft.?.drafter(),
        .ctx = own,
        .close = closeDrafter,
        .reserve = reserveDrafter,
        .prepare = .{ .ctx = own, .run = calibrateDrafter, .bytes = 0 },
    };
}

fn closeDrafter(p: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.draft) |d| d.deinit();
    own.draft = null;
}

fn reserveDrafter(p: *anyopaque, streams: u32) anyerror!void {
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.draft) |d| try d.reserve(streams);
}

fn calibrateDrafter(p: *anyopaque) anyerror!lanes.drafter.Facts {
    const own: *Owned = @ptrCast(@alignCast(p));
    return own.draft.?.calibrate();
}

fn deinit(p: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.draft) |d| d.deinit();
    own.mb.deinit();
    own.m.deinit();
    own.w.deinit();
    own.s.deinit();
    own.k.deinit();
    own.gpa.destroy(own);
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.PastContext => "the prompt and its reply exceed this server context window: shorten it or lower max_tokens",
        error.NoFreeSlot => "every Muse Glimmer stream cache is in use: retry once another request ends",
        error.NoDraftHead => "Muse Glimmer 1.5 on CUDA has no draft head loaded yet: it drafts from the prompt text",
        error.MuseGlimmerTextOnly => "Muse Glimmer 1.5 vision encoder is not built on CUDA yet: this request contains images",
        error.StructuresUnsupported => "structured output is not built for Muse Glimmer 1.5 on CUDA yet",
        error.NonFiniteLogits => "the model logits went non-finite at this row: the request is stopped",
        error.CapturedKernels => "Muse Glimmer 1.5 runs on the engine own kernels: unset TENSORFOLD_CUDA_KERNELS",
        error.UnsupportedMuseGlimmerQuantization => "Muse Glimmer 1.5 on CUDA serves BF16 and ModelOpt NVFP4 (W4A16) checkpoints only",
        error.BadMuseGlimmerConfig, error.BadMuseGlimmerContext, error.BadMuseGlimmerEos, error.UnsupportedMuseGlimmerGeometry, error.UnsupportedMuseGlimmerSchedule, error.UnsupportedMuseGlimmerRotary => "this muse_glimmer checkpoint config does not match Muse Glimmer 1.5 30B geometry",
        error.InvalidMuseGlimmerToken => "the prompt contains a token id outside the Muse Glimmer 1.5 vocabulary (202048)",
        error.ParallelPastRound => std.fmt.comptimePrint("--parallel: Muse Glimmer 1.5 on CUDA holds at most {d} streams: serve --parallel {d} or fewer, or auto", .{ be.round_rows, be.round_rows }),
        error.ParallelPastMemory => "--parallel: the CUDA memory budget fits fewer Muse Glimmer streams than asked: lower --parallel or --context",
        error.NoStreamFits => "the CUDA memory budget fits no Muse Glimmer stream after the weights: lower --context or free device memory",
        else => null,
    };
}

test "every muse_glimmer refusal is worded and unknown errors fall through" {
    for ([_]anyerror{
        error.PastContext,
        error.NoFreeSlot,
        error.NoDraftHead,
        error.MuseGlimmerTextOnly,
        error.StructuresUnsupported,
        error.NonFiniteLogits,
        error.CapturedKernels,
        error.UnsupportedMuseGlimmerQuantization,
        error.UnsupportedMuseGlimmerGeometry,
        error.InvalidMuseGlimmerToken,
        error.ParallelPastRound,
        error.ParallelPastMemory,
        error.NoStreamFits,
    }) |e| {
        try std.testing.expect(explain(null, e) != null);
    }
    try std.testing.expect(explain(null, error.OutOfMemory) == null);
}
