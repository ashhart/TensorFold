//! ERNIE 5.5 (`ernie5_5_moe`) native CUDA family entry at one rank or two: the lane backend, DSA rows on the pool.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const api = @import("engine_api");
const kv = core.kv_pool;
const weights = @import("weights.zig");
const model = @import("model.zig");
const forward = @import("forward.zig");
const backend = @import("backend.zig");
const snap = @import("snap.zig");
const drafter = @import("drafter.zig");
const tp = @import("tp.zig");
const follower = @import("follower.zig");
const draft_halves = @import("draft_halves.zig");
const folder = @import("load.zig");
const plan = @import("plan.zig");
const Paging = @import("pages.zig").Paging;

pub const model_type = "ernie5_5_moe";
pub const formats: []const []const u8 = &.{ "fp8-block128", "mxfp4" };
pub const default_context: i64 = 32768;
pub const max_segments: u32 = 1;
/// A prompt chunk's rows (the model's `rows`), the store's grid for a call's HCA rings.
pub const prompt_rows: u32 = model.prompt_rows;
pub const window_rows: u32 = model.window_rows;
/// --drafter names the checkpoint's folder: its bundled DSpark draft (model.mtp.*), as Inkling 2's (#5346).
pub const takes_drafter = true;
pub const explains_open = true;
/// The chat template never drops an older turn's reasoning: a prompt's history stays the next one's exact prefix.
pub const snap_history_prefix = true;

pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };

pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    tp: usize = 1,
    rank: usize = 0,
    master: ?[]const u8 = null,
    master_port: u16 = 29550,
    room: ?Room = null,
};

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
    peer_room: ?tp.PeerRoom = null,
    follow: ?*const fn (*anyopaque) anyerror!void = null,
};

const Owned = struct {
    gpa: std.mem.Allocator,
    link: ?*tp.Session = null,
    chain: ?draft_halves.Chain = null, // rank 1: its half of a DSpark block's head and picks (openDrafter)
    w: weights.Weights,
    k: model.Kernels,
    s: cuda.Stream,
    m: model.Model,
    b: backend.Ernie,
    opening_costs: [window_rows]lanes.config.Cost = undefined,
    shared: @import("batch_serve.zig").Prices = .{},
};

/// One rank, or two (the split the model runs, #3476's): rank 0 serves, rank 1 replays its ops (follower.zig).
pub fn admit(world: usize, rank: usize) !void {
    if (world != 1 and world != 2) return error.Ernie55World;
    if (rank >= world) return error.BadRank;
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (kernels != null) return error.CapturedKernels;
    try admit(o.tp, o.rank);
    const batch_ffn = try @import("sys").environment.read(bool, "TF_ERNIE55_BATCH_FFN", true);
    const sm = try ctx.capability();
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .w = undefined, .k = undefined, .s = undefined, .m = undefined, .b = undefined };
    if (o.tp == 2) {
        var mine = try tp.identity(gpa, io, dir, o.context, prompt_rows, o.tp);
        mine.batch_ffn = @intFromBool(batch_ffn);
        own.shared.enabled = batch_ffn;
        own.link = try tp.Session.open(gpa, io, ctx.d, .{ .rank = o.rank, .master = o.master, .master_port = o.master_port, .device = @intCast(ctx.device) }, mine);
    }
    errdefer if (own.link) |l| l.close();
    // two ranks: each its half of every MoE layer's routed experts (the release's 133.9 GiB of them fit no one GB10)
    own.w = if (o.tp == 2) try weights.loadHalf(gpa, io, ctx.d, dir, null, @intCast(o.rank)) else try weights.load(gpa, io, ctx.d, dir, null);
    errdefer own.w.deinit();
    own.k = try model.Kernels.load(ctx.d, sm / 10);
    errdefer own.k.unload();
    // a folder with moe_L{NN}.tffp6: those layers' experts launch from TFQ v6's module on each shard's route
    if (own.w.tfq6Layers() > 0) try own.k.withTfq6(ctx.d, prompt_rows * own.w.config.moe.topk);
    // Only batch_a8 needs separate room to quantize X ahead of the batched kernels.
    if (!forward.routed_act_fp32 and own.w.tfq6A8() > 0) {
        const m = own.w.config.moe;
        try own.k.tfq.?.reserveMoeXq(prompt_rows * m.topk, @max(m.latent, m.inter));
        if (sm == 121 and o.tp == 2) {
            const k = &own.k.tfq.?;
            k.moe_prompt32 = try cuda.tfq6.moe_rt.tile.Functions.load(k);
        }
    }
    // decode qmmf launches dependent (sm_90 on): each loads its weights while the kernel before ends, then waits for it
    own.k.lane.pdl = sm >= 90 and try @import("sys").environment.read(bool, "TF_ERNIE55_PDL", true);
    own.s = try cuda.Stream.init(ctx.d, false);
    errdefer own.s.deinit();
    // a stream may hold its prompt and reply and a verify window past them
    own.m = try model.Model.init(gpa, ctx.d, own.s, &own.w, &own.k, prompt_rows, @intCast(o.context + window_rows), o.tp == 2);
    errdefer own.m.deinit();
    if (own.link) |l| own.m.peer = l.peer();
    if (o.tp == 2) own.m.bf16_prompt = @import("qmmf_bf16.zig").serving(&own.k.lane, ctx.d);
    if (o.tp == 2) own.m.bulk = @import("qmmf_bulk.zig").Bulk.serving(&own.k.lane, ctx);
    if (own.m.peer) |p| if (try @import("sys").environment.read(bool, "TF_ERNIE55_L2PF", @import("l2pf_plan.zig").byDefault(sm))) {
        own.m.l2 = try @import("l2pf.zig").L2pf.init(gpa, ctx.d, &own.w, .{ .world = o.tp, .index = p.rank });
    };
    own.b = try backend.Ernie.init(gpa, &own.m, 1);
    errdefer own.b.deinit();
    var peer_room: ?tp.PeerRoom = null;
    if (own.link) |l| {
        if (o.rank == 0) own.b.link = l;
        own.b.halves = try l.agree(own.s, own.b.halves);
        if (own.b.halves) try @import("halves.zig").prepare(&own.m);
        peer_room = (try l.agreeRoom(ctx.d, if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64))).peer;
    }
    const layout = own.m.layout();
    std.log.info("ernie5_5: world={d}, rank={d}, layers={d}, context={d}, weights {d:.2} GiB, DSA rows on {d}-position pages ({d} B/tok, fixed {d:.1} MiB/stream), qmmf pdl={}", .{ o.tp, o.rank, own.w.config.layers, o.context, @as(f64, @floatFromInt(own.w.uploaded())) / (1 << 30), Paging.rows, layout.token_bytes, @as(f64, @floatFromInt(layout.fixed_bytes)) / (1 << 20), own.k.lane.pdl });
    if (own.w.tfq6Layers() > 0) std.log.info("ernie5_5: TFQ v6 routed experts in {d} layers, {d} of them on the A8 route", .{ own.w.tfq6Layers(), own.w.tfq6A8() });
    return .{
        .backend = own.b.backend(),
        .facts = own.b.facts(),
        .rows = window_rows,
        .stream_bytes = @intCast(layout.fixed_bytes),
        .ctx = own,
        .deinit = release,
        .target = &own.b,
        .layout = layout,
        .peer_room = peer_room,
        .follow = if (o.rank > 0) followRank else null,
    };
}

fn followRank(ptr: *anyopaque) anyerror!void {
    const own = of(ptr);
    return follower.loop(own.gpa, &own.m, own.link.?, if (own.chain) |*c| c else null);
}

/// The verify windows timed on the loaded model for the depth rule (rank 0; the other rank replays them).
pub fn priceWindows(ptr: *anyopaque, io: std.Io, _: *const cuda.Context, _: []const u8, facts: lanes.Model) !lanes.Model {
    const own = of(ptr);
    if (own.m.peer) |p| if (p.rank != 0) return facts;
    try own.b.measure(io);
    const c = own.b.costs[0..own.b.timed];
    std.log.info("ernie5_5: a verify window of 1 row {d:.2} ms, of {d} rows {d:.2} ms", .{ c[0].ms, c.len, c[c.len - 1].ms });
    if (own.b.halves) std.log.info("ernie5_5: a greedy window of 1 row on the head's halves {d:.2} ms", .{own.b.greedy_ms});
    var out = facts;
    out.window_costs = c;
    if (own.m.peer != null and own.w.draft != null) out.opening_costs = openingCosts(c, &own.opening_costs);
    try own.shared.configure(&own.b, io, &out);
    return out;
}

/// Keep the plain price and fit a line through the drafted widths for the opening choice.
fn openingCosts(raw: []const lanes.config.Cost, out: []lanes.config.Cost) []const lanes.config.Cost {
    if (raw.len < 4 or raw.len > out.len) return &.{};
    const n: f64 = @floatFromInt(raw.len - 1);
    const center = (2 + @as(f64, @floatFromInt(raw.len))) / 2;
    var total: f64 = 0;
    var cross: f64 = 0;
    var spread: f64 = 0;
    for (raw, 1..) |c, w| {
        if (c.width != w or !(c.ms > 0) or !std.math.isFinite(c.ms)) return &.{};
        if (w == 1) continue;
        const x = @as(f64, @floatFromInt(w)) - center;
        total += c.ms;
        cross += x * (c.ms - raw[1].ms);
        spread += x * x;
    }
    const slope = cross / spread;
    if (!(slope > 0) or !std.math.isFinite(slope)) return &.{};
    out[0] = raw[0];
    for (raw[1..], out[1..raw.len]) |c, *price| {
        const ms = total / n + slope * (@as(f64, @floatFromInt(c.width)) - center);
        if (!(ms > 0) or !std.math.isFinite(ms)) return &.{};
        price.* = .{ .width = c.width, .ms = ms };
    }
    return out[0..raw.len];
}

pub fn benchmark(ptr: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
    return .{ .ranks = if (of(ptr).link != null) 2 else 1, .group = null };
}

/// The bytes of one MoE layer's routed experts as stored (MXFP4 codes and their scales).
fn expertBytes(c: *const folder.config.Config) u64 {
    const mx = cuda.experts.Mxfp4Experts;
    const e = c.moe;
    return mx.codeBytes(2 * e.experts, e.inter, e.latent) + mx.scaleBytes(2 * e.experts, e.inter, e.latent) + mx.codeBytes(e.experts, e.latent, e.inter) + mx.scaleBytes(e.experts, e.latent, e.inter);
}

/// A rank of two's part of `total`: less the other half of the target's experts, on rank 1 the draft's (rank 0's).
pub fn share(c: *const folder.config.Config, total: u64, rank: u32) u64 {
    const p = plan.build(c);
    var moe: u64 = 0;
    for (p.layers[0..c.layers]) |l| moe += @intFromBool(l.ffn == .moe);
    const draft: u64 = if (rank == 0) 0 else p.draft_layers;
    return total -| (moe * expertBytes(c) / 2 + draft * expertBytes(c));
}

pub fn weightShare(a: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64, _: bool, rank: u32, world: u32) !u64 {
    if (world == 1) return total;
    const c = try folder.readConfig(a, io, dir);
    return share(&c, total, rank);
}

fn of(ptr: *anyopaque) *Owned {
    return @ptrCast(@alignCast(ptr));
}

fn release(ptr: *anyopaque) void {
    const own = of(ptr);
    if (own.chain) |*c| c.deinit();
    own.b.deinit();
    own.m.deinit();
    own.s.deinit();
    own.k.unload();
    own.w.deinit();
    if (own.link) |l| l.close(); // rank 0: after the lanes' close ops, the stop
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

pub const OpenedDrafter = struct {
    drafter: lanes.drafter.Drafter,
    ctx: *anyopaque,
    close: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
};

/// The bundled draft from `dir` (the checkpoint's folder) on the loaded model; the lane core then asks for its taps.
pub fn openDrafter(gpa: std.mem.Allocator, io: std.Io, ptr: *anyopaque, dir: []const u8, _: u8) !OpenedDrafter {
    const own = of(ptr);
    // draft runs on rank 0; the other rank taps its own prompt rows and holds the Markov head for its half
    const halves = own.m.peer != null and try @import("sys").environment.read(bool, "TF_ERNIE55_DRAFT_HALVES", true);
    if (own.m.peer) |p| if (p.rank != 0) {
        if (halves and own.m.halves != null and own.chain == null) {
            const mk = try own.w.loadMarkov(io, own.m.d, dir);
            own.chain = try draft_halves.Chain.init(own.gpa, &own.m, mk.w1, mk.w2, own.w.config.dspark.block);
        }
        return error.MtpDepthZero;
    };
    if (own.w.draft != null) return error.DSparkAlreadyAttached;
    // the confidence head prices greedy verify rows by default (0 disables; never without the head)
    const chances = try @import("sys").environment.read(bool, "TF_ERNIE55_CONFIDENCE", true);
    try own.w.loadDraft(io, own.m.d, dir);
    const d = try drafter.Drafter.init(gpa, &own.m, chances);
    errdefer d.deinit();
    if (halves and own.m.halves != null) {
        d.x.chain = try draft_halves.Chain.init(own.gpa, &own.m, own.w.draft.?.w1, own.w.draft.?.w2, d.x.rows);
        d.x.link = own.link;
    }
    d.x.score = d.chances; // the hold is timed with the scoring on
    // the timed hold's first block agrees on the halves with the other rank
    const hold = try d.time(io);
    d.step_ms = hold / @as(f64, @floatFromInt(d.x.rows));
    std.log.info("ernie5_5: the bundled DSpark draft: {d} layers, a {d}-row block, taps {any}, a hold {d:.2} ms, draft halves {}, chances {}", .{ d.x.w.layers.len, d.x.rows, own.w.config.dspark.taps[0..own.w.config.dspark.taps_n], hold, d.x.halved orelse false, d.chances });
    return .{ .drafter = d.drafter(), .ctx = d, .close = closeDrafter, .reserve = reserveDrafter };
}

fn closeDrafter(ptr: *anyopaque) void {
    const d: *drafter.Drafter = @ptrCast(@alignCast(ptr));
    d.deinit();
}

/// The backend's own stream count holds the drafter's contexts, opened a stream at a time.
fn reserveDrafter(_: *anyopaque, _: u32) anyerror!void {}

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
    target(ptr).dropKept(@ptrCast(@alignCast(saved)));
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.CapturedKernels => "TENSORFOLD_CUDA_KERNELS: ERNIE 5.5 runs its own CUDA kernels only; serve with native or unset",
        error.NotErnie55 => "not an ERNIE 5.5 checkpoint: architectures Ernie5_5_MoeForCausalLM, model_type ernie5_5_moe",
        error.Quant => "ERNIE 5.5 on CUDA reads FP8 E4M3 in 128x128 blocks with MXFP4 routed experts (the FP4 release)",
        error.PromptTooLong, error.StoreFull => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.LaneMemory, error.NoFreeSlot => "every stream's pages are in use: retry when a stream finishes",
        error.NoDraftHead => "ERNIE 5.5 on CUDA drafts by copying unless --drafter names the checkpoint's folder (its bundled DSpark)",
        error.DSparkAlreadyAttached => "ERNIE 5.5's bundled DSpark draft is attached once",
        error.DraftShape => "the bundled DSpark draft needs a block of at most 7 rows and the target's MoE",
        error.NonFiniteLogits => "the model's logits were not finite for this request",
        error.NonFiniteConfidence => "the DSpark draft's confidence head met a non-finite value for this request",
        error.Ernie55World => "--tp: ERNIE 5.5 on CUDA serves at 1 or 2 tensor-parallel ranks (--tp 2: rank 0 serves, rank 1 follows)",
        error.BadRank => "--rank: ERNIE 5.5 at --tp 2 takes rank 0 or 1",
        error.BadCheckpointDigest => "TENSORFOLD_CHECKPOINT_SHA256 must be a 64-character hex SHA-256 digest",
        error.RankIdentityMismatch => "ERNIE 5.5's two ranks disagree on the checkpoint, its config or index, the binary, the context, the chunk, shared FFN setting or expert format",
        error.PeerNotKept => "the other rank could not keep this prompt state",
        else => null,
    };
}

test "explain names the refusals a request meets" {
    try std.testing.expect(explain(null, error.PromptTooLong) != null);
    try std.testing.expect(explain(null, error.LaneMemory) != null);
    try std.testing.expect(explain(null, error.OutOfMemory) == null);
    std.testing.refAllDecls(@This());
}

test "one rank or two, and a rank below the world" {
    try admit(1, 0);
    try admit(2, 0);
    try admit(2, 1);
    try std.testing.expectError(error.Ernie55World, admit(3, 0));
    try std.testing.expectError(error.Ernie55World, admit(4, 0));
    try std.testing.expectError(error.BadRank, admit(2, 2));
    try std.testing.expectError(error.BadRank, admit(1, 1));
}

test "a rank of two's share leaves the other half of the experts, and rank 1 the draft's" {
    var p: folder.config.Problem = .{};
    const c = try folder.config.parse(std.testing.allocator, @import("config_edit.zig").release_json, &p);
    // the release's tensor bytes from its safetensors headers, by kind: the target's and the draft's experts exactly
    const total: u64 = 165_882_599_176;
    try std.testing.expectEqual(@as(u64, 3_422_552_064), expertBytes(&c));
    try std.testing.expectEqual(total - 143_747_186_688 / 2, share(&c, total, 0));
    try std.testing.expectEqual(total - 143_747_186_688 / 2 - 10_267_656_192, share(&c, total, 1));
}

test "opening costs: greedy and sampled streams open at the same depth across neighboring curves" {
    const t = std.testing;
    const a = t.allocator;
    for ([_]f64{ 86.845, 85.9 }, [_]i64{ 5, 6 }) |seventh, raw_depth| {
        const ms = [_]f64{ 60.152, 65.103, 70.026, 76.504, 79.421, 83.587, seventh, 88.797 };
        var raw: [ms.len]lanes.config.Cost = undefined;
        for (&raw, ms, 1..) |*c, v, w| c.* = .{ .width = @intCast(w), .ms = v };
        var fitted: [ms.len]lanes.config.Cost = undefined;
        const first = openingCosts(&raw, &fitted);
        try t.expectEqual(raw.len, first.len);
        try t.expectEqual(raw[0], first[0]);
        var cfg = try lanes.Config.init(a, .{
            .exact_width = 8,
            .drafts = 7,
            .mtp = true,
            .speculate = true,
            .speculate_early = false,
            .fixed_draft_block = true,
            .plain_guard = true,
            .mtp_step_ms = 18.5 / 7.0,
            .window_costs = &raw,
            .opening_costs = first,
        }, 8, 7);
        defer cfg.deinit(a);
        var fake: lanes.fake.Fake = .{ .gpa = a };
        defer fake.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(a, &cfg, fake.backend(), clock.clock());
        defer e.deinit();
        var s = try lanes.Stream.init(a, .{ .id = "first", .prompt = &.{1}, .max_new = 64 });
        defer s.deinit(a);
        var control = try lanes.Stream.init(a, .{ .id = "raw", .prompt = &.{1}, .max_new = 64 });
        defer control.deinit(a);
        try t.expectEqual(raw_depth, try e.rule.depth(lanes.windows.who(&control)));
        try e.addStream(&s);
        defer e.discard(&s);
        var sampled = try lanes.Stream.init(a, .{ .id = "sampled", .prompt = &.{1}, .max_new = 64, .sampling = .{ .temperature = 1, .seed = 42 } });
        defer sampled.deinit(a);
        try e.addStream(&sampled);
        defer e.discard(&sampled);
        var third = try lanes.Stream.init(a, .{ .id = "third", .prompt = &.{1}, .max_new = 64 });
        defer third.deinit(a);
        try e.addStream(&third);
        defer e.discard(&third);
        var fourth = try lanes.Stream.init(a, .{ .id = "fourth", .prompt = &.{1}, .max_new = 64 });
        defer fourth.deinit(a);
        try e.addStream(&fourth);
        defer e.discard(&fourth);
        try t.expectEqual(@as(usize, 4), e.live.items.len);
        for (e.live.items) |stream| {
            try t.expectEqual(@as(u32, 5), stream.next.?.count);
            try t.expectEqual(@as(?f64, seventh + 18.5), try e.rule.roundCost(6, lanes.windows.who(stream)));
        }
        try t.expectEqual(@as(?f64, seventh), cfg.shared_costs.get(7));
    }
}

test "opening costs: fit only the drafted widths and reject invalid inputs and predictions" {
    const t = std.testing;
    var out: [4]lanes.config.Cost = undefined;
    var raw = [_]lanes.config.Cost{
        .{ .width = 1, .ms = 1 }, .{ .width = 2, .ms = 4 }, .{ .width = 3, .ms = 9 }, .{ .width = 4, .ms = 8 },
    };
    const line = openingCosts(&raw, &out);
    try t.expectEqual(@as(usize, 4), line.len);
    for (line, [_]f64{ 1, 5, 7, 9 }, 1..) |c, ms, w| {
        try t.expectEqual(w, c.width);
        try t.expectEqual(ms, c.ms);
    }
    for (0..4) |n| try t.expectEqual(@as(usize, 0), openingCosts(raw[0..n], &out).len);
    for ([_]f64{ 0, -1, 4, 3, 100, std.math.nan(f64), std.math.inf(f64) }) |v| {
        raw[3].ms = v;
        try t.expectEqual(@as(usize, 0), openingCosts(&raw, &out).len);
    }
    raw[3].ms = 8;
    raw[0].ms = 0;
    try t.expectEqual(@as(usize, 0), openingCosts(&raw, &out).len);
}
