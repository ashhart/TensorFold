//! Kolibri-1 behind the native CUDA registry (native/cuda.zig): open, the prompt cache's states, refusals in words.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const weights = @import("weights.zig");
const kern = @import("kernels.zig");
const fwd = @import("forward.zig");
const be = @import("backend.zig");
const snap = @import("snap.zig");
const limits = @import("context.zig");
const kv = @import("core").kv_pool;
const cfg = @import("config.zig");
const eagle = @import("drafter.zig");

pub const model_type = "kolibri1";
/// Kolibri 1.1 (config_v11.zig): the same family, its dense layers, shared caches and window read from config.json.
pub const cuda_also_model_types: []const []const u8 = &.{"kolibri1_1"};
pub const formats: []const []const u8 = &.{"fp8-block"};
pub const default_context: i64 = 65536;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = be.prompt_rows;
/// A kept state is the caches through its position and nothing past it (a drafter reads the target's taps).
pub const snap_lookahead: u32 = 0;
/// --drafter: a published EAGLE-3 release (drafter.zig), off unless named.
pub const takes_drafter = true;

/// `explain` words this family's open refusals too.
pub const explains_open = true;
/// A request's verify reserve: its pages hold that many rows past its prompt and reply.
pub const window_rows: u32 = be.max_window;

fn configText(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![]u8 {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
}

/// The longest window: Kolibri 1.1 to its gated two-stage range (262,144), else max_position_embeddings.
pub fn contextCeiling(a: std.mem.Allocator, io: std.Io, dir: []const u8, _: ?f64) !i64 {
    const text = try configText(a, io, dir);
    defer a.free(text);
    var why: cfg.Why = .{};
    return ceilingOf(a, text, &why) catch |e| { // the first read of config.json: its refusal by name, before any load
        if (why.len > 0) std.log.err("{s}/config.json: {s}", .{ dir, why.text() });
        return e;
    };
}

/// The window without --context: Kolibri 1.1's (32,768, config_v11.default_context), else the family's.
pub fn defaultContext(a: std.mem.Allocator, io: std.Io, dir: []const u8) !i64 {
    const text = try configText(a, io, dir);
    defer a.free(text);
    return defaultOf(a, text);
}

fn defaultOf(a: std.mem.Allocator, text: []const u8) !i64 {
    var why: cfg.Why = .{};
    return if ((try cfg.parse(a, text, &why)).v11) cfg.kolibri11.default_context else default_context;
}

fn ceilingOf(a: std.mem.Allocator, text: []const u8, why: *cfg.Why) !i64 {
    const c = try cfg.parse(a, text, why);
    var doc = try std.json.parseFromSlice(std.json.Value, a, text, .{});
    defer doc.deinit();
    const v = doc.value.object.get("max_position_embeddings");
    const declared: i64 = if (v != null and v.? == .integer and v.?.integer > 0) v.?.integer else 0;
    if (c.max_context == 0) return declared;
    const gated: i64 = @intCast(c.max_context); // 1.1: never past the checkpoint's own max_position_embeddings
    return if (declared > 0) @min(gated, declared) else gated;
}

test "the window's read of config.json keeps its refusal's words, the field and value named (logged before any load)" {
    const a = std.testing.allocator;
    const text = try std.mem.replaceOwned(u8, a, cfg.kolibri11.pinned, "\"index_compression\": 16", "\"index_compression\": 24");
    defer a.free(text);
    var why: cfg.Why = .{};
    try std.testing.expectError(error.UnsupportedLayer, ceilingOf(a, text, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "index_compression 24 does not divide index_pool_size 16384") != null);
}

test "the window: Kolibri 1.1 up to its gated two stages (262,144), default 32,768; Kolibri-1 its own, default 65,536" {
    var why: cfg.Why = .{};
    try std.testing.expectEqual(@as(i64, 262144), try ceilingOf(std.testing.allocator, cfg.kolibri11.pinned, &why));
    try std.testing.expectEqual(@as(i64, 0), try ceilingOf(std.testing.allocator, cfg.pinned, &why));
    const short = try std.mem.replaceOwned(u8, std.testing.allocator, cfg.kolibri11.pinned, "\"rope_theta\"", "\"max_position_embeddings\": 131072, \"rope_theta\"");
    defer std.testing.allocator.free(short);
    try std.testing.expectEqual(@as(i64, 131072), try ceilingOf(std.testing.allocator, short, &why));
    try std.testing.expectEqual(@as(i64, 32768), try defaultOf(std.testing.allocator, cfg.kolibri11.pinned));
    try std.testing.expectEqual(@as(i64, 65536), try defaultOf(std.testing.allocator, cfg.pinned));
}

/// The server's reading of the room left after the weights; null if unreadable.
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
/// No `vision` or `precision` field (refused by name). kv_pages false, or TENSORFOLD_KOLIBRI_KV_PAGES=0: linear caches.
pub const Options = struct { context: usize, drafts: bool, segments: usize = 1, slide: bool = false, lanes: u32 = 8, lanes_fixed: bool = false, room: ?Room = null, kv_pages: bool = true };

pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;

/// What the native server drives; every stream's caches are allocated at open (`free_streams` of them).
pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    lone: ?LoneRun = null,
    learn_bytes: usize = 0,
    target: *be.Kolibri, // the prompt cache keeps this backend's states (snap_*)
    /// The full layers' caches as pages of the core pool (null: every stream's linear, made at open).
    layout: ?kv.Layout = null,
    /// With a layout: the first stream's full rows are pages too, a window of them set aside by the plan.
    engine_paged: bool = true,
};

const Owned = struct { gpa: std.mem.Allocator, w: weights.Weights, k: kern.Kernels, s: cuda.Stream, m: fwd.Model, kb: be.Kolibri, room: ?Room = null, window: usize = 0, lanes: ?u32 = null };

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

/// The device bytes `n` streams take: their caches, the forward's scratch and the backend's buffers (paged: no pages).
const Plan = struct {
    own: *const Owned,
    d: *const cuda.Driver,
    context: usize,
    paged: bool,

    fn bytes(p: Plan, n: usize) !u64 {
        const o = p.own;
        return try fwd.Model.openBytes(o.gpa, p.d, o.s, &o.w, &o.k, p.context, n, fwd.rowsFor(p.context), p.paged) + be.Kolibri.openBytes(o.w.config.vocab, if (p.paged) be.round_rows else n);
    }
};

/// Whether the full layers' caches lease the pool's pages: asked, and not turned off by TENSORFOLD_KOLIBRI_KV_PAGES=0.
fn pagesOn(o: Options) bool {
    const v = @import("profile").lookup("TENSORFOLD_KOLIBRI_KV_PAGES") orelse return o.kv_pages;
    return o.kv_pages and !std.mem.eql(u8, v, "0");
}

/// Paged: the first stream's rings and the scratch must fit; the host plans the pool after.
fn fitFirst(room: u64, plan: anytype) !usize {
    if (try plan.bytes(1) > room) return error.NoStreamFits;
    return 1;
}

/// The pool: `streams` more slots beside the first and an arena of `n` pages.
pub fn attach(p: *anyopaque, streams: u32, n: usize) !void {
    const own: *Owned = @ptrCast(@alignCast(p));
    try own.kb.attach(streams, n);
}

/// Whether a request's caches could start now (the lane host's admission, on its engine thread).
pub fn fits(p: *anyopaque, prompt: u32, max_tokens: u32) bool {
    const own: *const Owned = @ptrCast(@alignCast(p));
    return own.kb.admits(prompt, max_tokens);
}

/// The pool the lane host's ledger admits this family's promises by (#1943).
pub fn ledgerPool(p: *anyopaque) ?*kv.Pool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return if (own.kb.pool) |*pool| pool else null;
}

/// Physical positions include the verification reserve, in whole 1,024s; the served window is unchanged.
fn positions(context: usize) !usize {
    return limits.capacity(context);
}

/// The checkpoint, the shared kernels and every stream's caches.
pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    const priority_copies = try cuda.priority_copies.read("TF_KOLIBRI_COPIES", o.drafts);
    if (kernels != null) return error.CapturedKernels;
    if (o.lanes_fixed and o.lanes > be.round_rows) return error.ParallelPastRound; // before the weights load
    const context = try positions(o.context);
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;
    own.room = o.room;
    own.window = o.context;
    own.lanes = if (o.lanes_fixed) o.lanes else null;
    own.w = try weights.load(gpa, io, ctx.d, dir, null);
    errdefer own.w.deinit();
    own.k = try kern.Kernels.load(ctx);
    errdefer own.k.deinit();
    own.s = try cuda.Stream.init(ctx.d, false);
    errdefer own.s.deinit();
    // every stream's caches are allocated here and none later: plan them inside the room the weights leave
    const paged = pagesOn(o);
    const plan: Plan = .{ .own = own, .d = ctx.d, .context = context, .paged = paged };
    const room: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
    const n = if (paged) try fitFirst(room, plan) else fit(room, o.lanes, o.lanes_fixed, plan) catch |e| {
        if (e == error.ParallelPastMemory) {
            const most = fit(room, o.lanes, false, plan) catch 0;
            std.log.err("--parallel {d} needs {d:.2} GiB at a {d}-token window and the CUDA memory budget leaves {d:.2} GiB after the weights: {d} stream{s} fit", .{ o.lanes, gib(try plan.bytes(o.lanes)), context, gib(room), most, if (most == 1) "" else "s" });
        }
        return e;
    };
    // a chunk is at most the context: scratch and sliding rings for those rows, not the 8,192-row grid
    own.m = try fwd.Model.init(gpa, ctx.d, own.s, &own.w, &own.k, context, n, fwd.rowsFor(context), paged);
    errdefer own.m.deinit();
    own.kb = try be.Kolibri.init(gpa, ctx.d, &own.m, &own.k, own.s);
    own.kb.priority_copies = priority_copies;
    return .{
        .backend = own.kb.backend(),
        .facts = own.kb.facts(),
        .rows = be.max_window,
        .stream_bytes = fwd.Model.streamBytes(own.w.config, context),
        .free_streams = @intCast(n),
        .ctx = own,
        .deinit = release,
        .target = &own.kb,
        .layout = if (paged) own.m.layout() else null,
    };
}

/// --drafter's release over the loaded model, before any stream: refused by name, nothing served on a refusal.
pub fn openDrafter(gpa: std.mem.Allocator, io: std.Io, p: *anyopaque, dir: []const u8, bits: u8) !struct { drafter: lanes.drafter.Drafter, ctx: *anyopaque, close: *const fn (*anyopaque) void, reserve: *const fn (*anyopaque, u32) anyerror!void } {
    if (bits != 4 and bits != 0) return error.DrafterBitsUnsupported; // the releases are bf16: default or 0 only
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.kb.lanes.count() != 0) return error.TapsAfterStreams;
    const left = if (own.room) |r| r.read(r.ctx) else null; // the release's own bytes refuse before any is allocated
    const d = try eagle.Drafter.open(gpa, io, &own.kb, &own.k, dir, drafterLoad(own, left));
    errdefer d.deinit();
    return .{ .drafter = d.drafter(), .ctx = d, .close = closeDrafter, .reserve = reserveDrafter };
}

/// What the drafter's load holds that the server's stream plan does not count (linear: every stream's slot).
fn drafterLoad(own: *const Owned, left: ?u64) eagle.Drafter.Load {
    const tap_rows = @import("taps.zig").heldRows(own.m.max_rows, own.m.slotCap()); // prepare_features allocates them
    if (!own.m.paged) return .{ .slots = own.m.slots, .now = own.m.slots + 1, .left = left, .tap_rows = tap_rows };
    const l = own.m.layout(); // pages: the plan pays each later stream's slot; the first's, timing slot, window here
    const first = l.pages(own.window + window_rows) * l.pageBytes();
    return .{ .slots = own.lanes orelse 1, .first = first, .now = 2, .left = left, .tap_rows = tap_rows };
}

fn closeDrafter(p: *anyopaque) void {
    const d: *eagle.Drafter = @ptrCast(@alignCast(p));
    d.deinit();
}

fn reserveDrafter(p: *anyopaque, streams: u32) anyerror!void {
    const d: *eagle.Drafter = @ptrCast(@alignCast(p));
    try d.reserve(streams);
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

fn kolibri(ptr: *anyopaque) *be.Kolibri {
    return @ptrCast(@alignCast(ptr));
}

/// Bytes a state at `at` prompt tokens takes (TF_KV_SHARE: the pool pages its rings take, past the store's pages).
pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    const x = kolibri(ptr);
    if (x.prompts == null) return snap.bytes(x.m, at, 0);
    return snap.blobPages(x.m, at, snap.edge(at)) * x.m.pageBytes();
}

/// Maximum pages for the sliding rings and a partial full-layer page. 1.1's variable index blocks stay out.
pub fn share_tail_pages(ptr: *anyopaque) ?usize {
    const m = kolibri(ptr).m;
    if (m.c.v11) return null;
    return snap.blobPages(m, m.context, m.context -| (fwd.page_tokens - 1));
}

/// A pending root tail can be abandoned safely because it has no adopted pages.
pub fn snap_reclaimable(ptr: *anyopaque, saved: *anyopaque) bool {
    const k: *const snap.Saved = @ptrCast(@alignCast(saved));
    return k.blob.len != 0 and (kolibri(ptr).pending != k or k.from == 0);
}

/// TF_KV_SHARE: the pool pages a state holds of its own, so kv_fork counts them (none for a linear-cache state).
pub fn snap_pool_pages(_: *anyopaque, saved: *anyopaque) []const u32 {
    const k: *const snap.Saved = @ptrCast(@alignCast(saved));
    return k.blob;
}

/// TF_KV_SHARE: the pool the store keeps prompts in (null: linear caches, no pool).
pub fn share_pool(ptr: *anyopaque) ?*kv.Pool {
    const x = kolibri(ptr);
    return if (x.pool) |*p| p else null;
}

/// TF_KV_SHARE: the store the prompt passes keep and resume through (null: none, as before).
pub fn share_attach(ptr: *anyopaque, prompts: ?@import("core").kv_prompts.Prompts) void {
    kolibri(ptr).prompts = prompts;
}

/// The prompt pass stands at `at` (a chunk start): copy the stream's caches there.
pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    return @ptrCast(try kolibri(ptr).saveState(owner, at));
}

pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    return kolibri(ptr).restoreState(owner, @ptrCast(@alignCast(saved)));
}

pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    kolibri(ptr).dropState(@ptrCast(@alignCast(saved)));
}

/// A request or load this engine refuses, in words; null: none of its own.
pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.PastContext => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.NoFreeSlot => "every stream's caches are in use: retry once another request ends",
        error.NoDraftHead => "Bienenelfe-1 on CUDA drafts from the prompt's own text, or from a drafter named by --drafter",
        error.BadDrafterRelease, error.AdapterMismatch => "--drafter: the folder is not a drafter release for Bienenelfe-1 (the log line names what is wrong)",
        error.DrafterArchitectureNotServed => "--drafter: Bienenelfe-1 on CUDA serves the EAGLE-3 release (josch15366/Kolibri-1-EAGLE3-drafter) only",
        error.DrafterBitsUnsupported => "--drafter-bits: Bienenelfe-1's drafter releases are bf16; serve without --drafter-bits",
        error.DrafterPastMemory => "--drafter: the CUDA memory budget leaves too little for the drafter's weights, scratch and caches (the log line names the bytes): lower --parallel or --context",
        error.StructuresUnsupported => "structured output is not built for Bienenelfe-1 on CUDA yet",
        error.CapturedKernels => "Bienenelfe-1 runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS",
        error.ParallelPastRound => std.fmt.comptimePrint("--parallel: Bienenelfe-1 on CUDA holds at most {d} streams (a round's rows): serve --parallel {d} or fewer, or auto", .{ be.round_rows, be.round_rows }),
        error.ParallelPastMemory => "--parallel: the CUDA memory budget fits fewer Bienenelfe-1 streams than asked (each stream's caches are allocated at load): lower --parallel or --context, serve --parallel auto, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        error.NoStreamFits => "the CUDA memory budget fits no Bienenelfe-1 stream after the weights: lower --context, free device memory, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
        else => null,
    };
}

fn release(p: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.kb.deinit();
    own.m.deinit();
    own.s.deinit();
    own.k.deinit();
    own.w.deinit();
    own.gpa.destroy(own);
}

test "the prompt cache's hooks compile against the store's vtable" {
    const pc: struct { bytes: *const fn (*anyopaque, u32) u64, save: *const fn (*anyopaque, ?*anyopaque, u32) anyerror!*anyopaque, restore: *const fn (*anyopaque, ?*anyopaque, *anyopaque) anyerror!void, drop: *const fn (*anyopaque, *anyopaque) void } = .{ .bytes = snap_bytes, .save = snap_save, .restore = snap_restore, .drop = snap_drop };
    try std.testing.expect(@intFromPtr(pc.save) != 0);
}

test "every refusal of its own is worded, the rest left to the server" {
    for ([_]anyerror{ error.PastContext, error.NoFreeSlot, error.NoDraftHead, error.StructuresUnsupported, error.CapturedKernels, error.ParallelPastRound, error.ParallelPastMemory, error.NoStreamFits, error.BadDrafterRelease, error.AdapterMismatch, error.DrafterArchitectureNotServed, error.DrafterBitsUnsupported, error.DrafterPastMemory }) |e| {
        try std.testing.expect(explain(null, e) != null);
    }
    try std.testing.expect(explain(null, error.OutOfMemory) == null);
    try std.testing.expectEqual(@as(usize, 65536), try positions(65000));
}

/// A synthetic plan: `stream` bytes a stream plus `fixed` bytes of scratch.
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
    // 70 GiB of weights under a 72 GiB cap leave 2 GiB: eight 1 GiB streams would hold 78 GiB
    try std.testing.expectEqual(@as(usize, 2), try fit(72 * g - 70 * g, 8, false, one));
    try std.testing.expectError(error.ParallelPastMemory, fit(72 * g - 70 * g, 8, true, one));
    // the reserve instead of a cap: 10 GiB free less an 8 GiB reserve
    try std.testing.expectEqual(@as(usize, 2), try fit(10 * g - 8 * g, 8, false, one));
    // scratch counts: 2.5 GiB of room, 1 GiB of it scratch, holds one stream
    try std.testing.expectEqual(@as(usize, 1), try fit(5 * g / 2, 8, false, Fake{ .stream = g, .fixed = g }));
    try std.testing.expectError(error.NoStreamFits, fit(g - 1, 8, false, one));
    try std.testing.expectEqual(@as(usize, 8), try fit(8 * g, 8, true, one));
    try std.testing.expectEqual(@as(usize, 8), try fit(std.math.maxInt(u64), 8, false, one)); // no room hook: as asked
}

test "a fixed --parallel past a round's rows refuses, whatever the room" {
    const g: u64 = 1 << 30;
    const one: Fake = .{ .stream = g, .fixed = 0 };
    try std.testing.expectError(error.ParallelPastRound, fit(1024 * g, be.round_rows + 1, true, one));
    try std.testing.expectEqual(@as(usize, be.round_rows), try fit(1024 * g, be.round_rows, true, one));
}

test "Kolibri context: native capacity producer covers the logical limit and rejects overflow" {
    const physical = try positions(262144);
    try std.testing.expectEqual(@as(usize, 263168), physical);
    try std.testing.expect(limits.fits(physical, 262080, 64));
    try std.testing.expectError(error.Overflow, positions(std.math.maxInt(usize)));
}
