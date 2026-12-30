//! DeepSeek-V4.1 on Metal as the lanes serve it (serve_lanes.Model): the target, DSpark's pass, costs and hooks.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const dspark = @import("dspark.zig");
const prompt = @import("prompt.zig");
const target_ = @import("target.zig");
const pass_ = @import("pass.zig");
const early_ = @import("early.zig");
const pipelines = @import("pipelines.zig");
const vision_prepare = @import("vision_prepare.zig");
const video_prepare = @import("video_prepare.zig");
const pool = @import("pool.zig");
const pool_bufs = @import("pool_bufs.zig");
const calib = @import("calib.zig");
const round_prof = @import("round_prof.zig");
const environment = @import("sys").environment;

const serve_lanes = host.serve_lanes;
const iface = host.iface;
const api = host.api;
const Allocator = std.mem.Allocator;

/// The parts a served model borrows; `owner` (boot.zig's model, or a test's rig) is closed after them.
pub const Parts = struct {
    env: target_.Env,
    top: *const weights.Top,
    /// the drafter's weights (null: serial windows, no drafts)
    dspark: ?*const dspark.Weights,
    owner: ?Owner = null,
    /// the weights' residency owner the target's buffers join (null: none join)
    resident: ?*mtl.resident.Resident = null,
    /// what a request's images may hold (null: the server is told of no image input)
    images: ?Images = null,
    /// optional MCDMA RoCE front-stage client for disaggregated EXL3 tail serving (ownership transfers to Target)
    front: ?*host.front_rpc.Client = null,
};

/// Image input as served: the decoder's io and a request's limits.
pub const Images = struct { io: std.Io, tokens: u32 = 4096, count: u32 = 4, video: ?api.VisionOpen = null };

pub const Owner = struct { ctx: *anyopaque, close: *const fn (ctx: *anyopaque) void };

/// Slot precedence: a stage link is one seat; a fixed --parallel wins; else TF_DSV41_SLOTS may override.
pub fn resolveSlots(stage_link_set: bool, lanes_fixed: bool, lanes: u32, env_slots: ?u32) u32 {
    if (stage_link_set) return 1;
    const asked = if (!lanes_fixed) env_slots orelse lanes else lanes;
    return @max(1, @min(asked, iface.max_slots));
}

/// Peak after one reading: a reset restarts at the live value, else the high-water mark climbs.
pub fn updatePeak(peak: *u64, used: u64, reset_peak: bool) u64 {
    if (reset_peak) {
        peak.* = used;
        return used;
    }
    peak.* = @max(peak.*, used);
    return peak.*;
}

pub const Options = struct {
    slots: u32 = 4,
    limit: u32,
    /// DSpark's pass when the checkpoint has one (false: serial windows through the same lanes)
    drafts: bool = true,
    cache_bytes: u64 = 0,
    /// host RAM the Engram reader holds (caches, scales, a pinned table); null: estimated from the cache setting
    engram_ram_bytes: ?u64 = null,
    prompt: prompt.Opts = .{},
    /// prompts a chunk at a time between the other streams' rounds (serve_lanes.stepsFromEnv); false: whole prompts
    steps: bool = false,
    /// --decode-share (serve_lanes.Model.decode_share)
    decode_share: ?f64 = null,
    /// greedy windows' next passes queued behind them (the lanes' speculative pass, on unless TF_DSV41_SPEC_DRAFT=0)
    early: bool = true,
    /// drafts on the GPU over the whole vocabulary (TF_DSV41_MARKOV_GPU, on by default at boot)
    gpu_chain: bool = false,
    /// top-K GPU Markov chain width for filtered sampling (TF_DSV41_MARKOV_TOPK; 0: full-vocab; 1..256: top-K)
    markov_topk: u32 = 64,
    /// draft trees are on (TF_DSV41_TREE, as serve_lanes reads it): one-ask chains select candidates on the GPU
    trees: bool = false,
    /// the drafts of a pass after a window that verified fewer (0: every pass makes the config's block)
    narrow: u32 = 0,
    /// TF_DSV41_POOL_TOKENS: the slots share one pool of positions (null: `limit` positions a slot)
    pool: ?pool.Setting = null,
    /// the device and weights a stored cost table is specific to (0: none named)
    identity: u64 = 0,
    /// time each decode round and the drafter's passes (TF_DSV41_ROUND_PROF)
    round_prof: bool = false,
    /// log 3-node disaggregated front RDMA + tail GPU timings (TF_DSV41_3NODE_TIMING)
    front_timing: bool = false,
};

/// A position's draft candidates the pass keeps (the shape the lanes size their buffers by).
const candidates = 64;

/// EXL3 verifies at most eight rows: the fast-decode contract's `rows <= 8` and a block drafter's block + 1.
pub const exl3_forward_rows: u32 = 8;

/// The widest decode window a pack may verify: eight for EXL3, the release's sixteen otherwise.
pub fn forwardRows(c: *const host.config.Config) u32 {
    return if (c.format == .exl3) @min(pipelines.max_rows, exl3_forward_rows) else pipelines.max_rows;
}

/// Whether `serve` advertises kept states: an EXL3 pack keeps them but runs no speculative warm pass, nor its cut.
pub fn keptStates(c: *const host.config.Config, on: bool) bool {
    return on and c.format != .exl3;
}

pub const Metal = struct {
    a: Allocator,
    parts: Parts,
    opt: Options,
    t: *target_.Target,
    dp: ?*dspark.Pass = null,
    /// the idle ticker's target: the weights' residency set (the target's buffers joined it), on a queue of its own
    warm: ?mtl.keepalive.Target = null,
    ad: pass_.Pass = undefined,
    early: ?*early_.Early = null,
    rp: ?*round_prof.RoundProf = null,
    prep: Prep = undefined,
    /// the highest device allocation seen by the memory hook
    peak: u64 = 0,

    const Prep = struct { io: std.Io, cfg: @import("vision.zig").Config };

    pub fn open(a: Allocator, parts: Parts, opt: Options) !*Metal {
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        m.* = .{ .a = a, .parts = parts, .opt = opt, .t = undefined };
        m.t = try target_.Target.init(a, parts.env, .{ .slots = opt.slots, .limit = opt.limit, .prompt = opt.prompt, .cache_bytes = opt.cache_bytes, .resident = parts.resident, .pool = opt.pool, .front = parts.front, .front_timing = opt.front_timing });
        errdefer m.t.deinit();
        if (opt.round_prof) {
            // a diagnostic: without memory for it the server runs unprofiled
            m.rp = round_prof.RoundProf.init(a) catch null;
            m.t.prof = m.rp;
        }
        errdefer if (m.rp) |p| p.deinit();
        const e = parts.env;
        if (opt.drafts) if (parts.dspark) |w| {
            m.dp = try dspark.Pass.init(a, e.device, e.queue, e.c, e.p, e.s, e.tables, parts.top, w, .{ .slots = opt.slots, .candidates = @min(candidates, e.c.vocab), .gpu_chain = opt.gpu_chain, .markov_topk = opt.markov_topk, .trees = opt.trees, .narrow = opt.narrow });
            errdefer m.dp.?.deinit();
            m.ad = .{ .x = m.dp.?, .t = m.t };
            if (opt.early) m.early = try early_.Early.init(a, m.dp.?);
            m.ad.early = m.early;
            m.t.behind = m.ad.behind();
            m.dp.?.prof = m.rp;
        };
        try m.holdWarm();
        m.logBudget() catch |err| std.log.warn("dsv41 budget: {t}", .{err});
        return m;
    }

    /// The idle ticker's target: macOS unwires an idle model in 1-2 s and a request then re-wires all of it first.
    fn holdWarm(m: *Metal) !void {
        const r = m.parts.resident orelse return;
        var t = r.target();
        // a plain queue of its own: the ticker's thread never commits on the family's queue mid-round
        t.queue = try m.parts.env.device.queue();
        m.warm = t;
    }

    /// The server's ticker target (null without a residency owner): idle ticks, and probes while a long prompt runs.
    pub fn keepalive(m: *Metal) ?api.keepalive.Target {
        return if (m.warm != null) .{ .ctx = &m.warm.?, .tick = mtl.keepalive.Target.tick, .probe = mtl.keepalive.Target.busy } else null;
    }

    /// The lanes' view: one slot a stream, rows of 16 a forward, the release's DSpark shape on one device.
    pub fn model(m: *Metal) serve_lanes.Model {
        const dshape = m.dsparkShape();
        return .{
            .ptr = m,
            .vision = m.vision(),
            .name = "dsv41-metal",
            .slots = m.opt.slots,
            .limit = m.opt.limit,
            .world = 1,
            .prefill_step = m.opt.prompt.chunk,
            .solo_prefill_step = m.opt.prompt.solo_chunk,
            .forward_rows = forwardRows(m.parts.env.c),
            .shape = dshape,
            .target = targetFn,
            .pass = passFn,
            .draft_kv = if (m.dp) |d| .{ .bytes = d.rings.len * d.rings[0].length(), .dtype = .bf16, .scope = .rank } else null,
            .calibrate = calibrate,
            .spec_default = m.early != null,
            .spec_nucleus_default = m.early != null,
            .hybrid_default = m.dp != null and m.parts.env.c.format != .exl3 and m.parts.front == null,
            .memory = .{ .ctx = m, .read = memory },
            .health = .{ .ctx = m, .read = healthy },
            .keepalive = m.keepalive(),
            .close = close,
            // a cost table measured on this machine (TF_DSV41_CALIB or TF_DSV41_CALIB_FILE), else the defaults
            .calib_id = m.opt.identity,
            .calib = knobs(),
            .default_costs = if (m.parts.env.c.format == .exl3) host.costs.exl3MetalDefaults else null,
            .steps = m.opt.steps,
            .decode_share = m.opt.decode_share,
            .prompt_cache = keptStates(m.parts.env.c, m.t.cache.on()),
            .rewind_cuts = if (keptStates(m.parts.env.c, m.t.cache.on())) .enabled else .disabled,
        };
    }

    /// The server's image input: PNG, JPEG or WebP bytes to the tower's patches (null: no tower, or no limits given).
    fn vision(m: *Metal) ?api.Vision {
        const v = m.parts.env.vision orelse return null;
        const lim = m.parts.images orelse return null;
        m.prep = .{ .io = lim.io, .cfg = v.w.cfg };
        return .{
            .ctx = &m.prep,
            .prepare = prepare,
            .image_token = v.w.cfg.image_token_id,
            .image_tokens = lim.tokens,
            .max_images = lim.count,
            .explain = explain,
            .video = if (lim.video) |vo| .{
                .prepare = prepareVideo,
                .as_images = true,
                .video_token = v.w.cfg.image_token_id,
                .group_open = 0,
                .group_close = 0,
                .video_tokens = @min(vo.video_tokens, video_prepare.max_request_tokens),
                .max_videos = @min(vo.max_videos, 2),
                .max_frames = @min(vo.max_frames, video_prepare.max_samples),
            } else null,
        };
    }

    /// The server's words for this family's prepare errors it cannot word.
    fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.TooFewTokens => "the visual-token budget is too small",
            else => null,
        };
    }

    fn prepare(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const p: *const Prep = @ptrCast(@alignCast(ctx));
        return vision_prepare.prepare(p.io, a, bytes, max_tokens, p.cfg);
    }

    fn prepareVideo(ctx: *anyopaque, a: Allocator, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
        const p: *const Prep = @ptrCast(@alignCast(ctx));
        return video_prepare.prepare(a, src, max_tokens, max_frames, p.cfg);
    }

    fn dsparkShape(m: *const Metal) host.dspark.Shape {
        const c = m.parts.env.c;
        return .{ .block = c.dspark_block, .noise = c.dspark_noise_token, .window = c.window, .rank = c.dspark_markov_rank, .hidden = c.hidden, .candidates = @min(candidates, c.vocab) };
    }

    /// TF_DSV41_CALIB and its neighbours; unset or blank keeps TF_DSV41_CALIB_FILE when set, else defaults.
    fn knobs() host.calib_env.Knobs {
        var k = host.calib_env.Knobs.fromEnv();
        const no_mode = std.mem.trim(u8, k.mode orelse "", " \t\r\n").len == 0;
        const no_file = std.mem.trim(u8, k.file orelse "", " \t\r\n").len == 0;
        if (no_mode and no_file) k.mode = "default";
        return k;
    }

    fn self(ctx: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ctx));
    }

    fn targetFn(ctx: *anyopaque) iface.Target {
        return self(ctx).t.target();
    }

    fn passFn(ctx: *anyopaque) ?iface.Pass {
        const m = self(ctx);
        return if (m.dp != null) m.ad.pass() else null;
    }

    fn calibrate(ctx: *anyopaque, a: Allocator, io: std.Io, dir: []const u8, k: host.calib_env.Knobs, want: host.calib_env.Shape) anyerror!host.calib_lanes.Boot {
        return self(ctx).calibrateReport(a, io, dir, k, want, null);
    }

    /// `calibrate`, with what the measurement did written to `report` (the tests bound it).
    pub fn calibrateReport(m: *Metal, a: Allocator, io: std.Io, dir: []const u8, k: host.calib_env.Knobs, want: host.calib_env.Shape, report: ?*calib.Report) !host.calib_lanes.Boot {
        return calib.run(a, io, dir, k, want, .{ .t = m.t, .ad = if (m.dp != null) &m.ad else null, .slots = m.opt.slots, .limit = m.opt.limit, .vocab = m.parts.env.c.vocab, .shape = m.dsparkShape(), .exl3 = m.parts.env.c.format == .exl3, .report = report });
    }

    /// The device's allocated bytes now, the wired weights and the 230 GiB budget beside them.
    fn memory(ctx: ?*anyopaque, reset_peak: bool) ?api.Memory {
        const m = self(ctx.?);
        const used = m.parts.env.device.allocated();
        const peak = updatePeak(&m.peak, used, reset_peak);
        const wired = if (m.parts.resident) |r| r.held.bytes else 0;
        const limit = if (m.parts.resident) |r| r.held.limit else null;
        return .{ .active = used, .cache = m.t.cache.held, .peak = peak, .pinned = wired, .limit = limit };
    }

    fn gib(x: u64) f64 {
        return @as(f64, @floatFromInt(x)) / (1 << 30);
    }

    /// Weights, KV (2,730 B a position), Engram, cache, prompt scratch, slots and the 2 GiB margin against 230 GiB.
    fn logBudget(m: *Metal) !void {
        const c = m.parts.env.c;
        const pool_bytes: u64 = if (m.opt.pool) |p| @as(u64, p.blocks) * pool_bufs.bytesPerBlock(c) else 0;
        const default_engram: u32 = if ((mtl.ResidencySet.totalRam() orelse 0) >= 384 << 30) 16_777_216 else 4_194_304;
        const engram_cap = @min(try environment.read(u32, "TF_DSV41_ENGRAM_CACHE", default_engram), 16_777_216);
        const engram_bytes = m.opt.engram_ram_bytes orelse @as(u64, engram_cap) * 280 * @as(u64, c.engram_layers.len);
        const wired = if (m.parts.resident) |r| r.held.bytes else 0;
        const scratch: u64 = if (m.t.pr) |p| @as(u64, p.s.buf.length()) + @as(u64, p.b.buf.length()) else 0;
        const rope: u64 = @as(u64, m.parts.env.tables.window.length()) + @as(u64, m.parts.env.tables.compressed.length());
        const decode: u64 = @as(u64, m.parts.env.s.buf.length());
        var slots: u64 = 0;
        for (m.t.slots) |*s| {
            for (s.kv.regions) |r| {
                slots += @as(u64, r.window.length());
                if (r.owned) {
                    if (r.pool) |b| slots += @as(u64, b.length());
                    if (r.keys) |b| slots += @as(u64, b.length());
                }
                if (r.carry) |b| slots += @as(u64, b.length());
                if (r.inputs) |b| slots += @as(u64, b.length());
            }
            if (s.kv.taps) |b| slots += @as(u64, b.length());
        }
        const target_bytes = pool_bytes +| scratch +| rope +| decode +| slots;
        const counted = if (wired > 0) wired else target_bytes;
        const total = counted +| engram_bytes +| m.opt.cache_bytes +| (2 << 30);
        const ceiling: u64 = if (m.parts.resident) |r| (r.held.limit orelse 230 << 30) else 230 << 30;
        std.log.info("dsv41 budget: weights+target {d:.1} GiB wired (KV {d:.2} GiB, {d} B/pos inside), Engram {d:.2} GiB, cache cap {d:.2} GiB, margin 2.0 GiB: {d:.1} GiB of {d:.1} GiB", .{ gib(counted), gib(pool_bytes), pool_bufs.bytesPerBlock(c) / pool.block, gib(engram_bytes), gib(m.opt.cache_bytes), gib(total), gib(ceiling) });
        if (m.parts.resident == null) std.log.warn("dsv41 budget: weights are unwired; the total omits them and cannot be trusted", .{});
        if (total > ceiling) std.log.warn("dsv41 budget: {d:.1} GiB exceeds the {d:.1} GiB ceiling; lower the prompt cache or pool", .{ gib(total), gib(ceiling) });
    }

    fn healthy(ctx: *anyopaque) bool {
        return !self(ctx).t.failed;
    }

    fn close(ctx: *anyopaque) void {
        const m = self(ctx);
        if (m.early) |e| {
            var buf: [160]u8 = undefined;
            std.log.info("dsv41 metal: {s}", .{e.describe(&buf)});
            e.deinit();
        }
        m.t.behind = null;
        if (m.warm) |w| w.queue.deinit();
        if (m.dp) |p| p.deinit();
        if (m.rp) |p| p.log();
        m.t.deinit();
        if (m.rp) |p| p.deinit();
        if (m.parts.owner) |o| o.close(o.ctx);
        m.a.destroy(m);
    }
};

test "serve slots: a fixed --parallel beats TF_DSV41_SLOTS and a stage link is one seat" {
    try std.testing.expectEqual(@as(u32, 4), resolveSlots(false, true, 4, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(false, false, 64, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(false, false, 4, 1));
    try std.testing.expectEqual(@as(u32, 8), resolveSlots(false, false, 8, null));
    try std.testing.expectEqual(@as(u32, 64), resolveSlots(false, false, 64, null));
    try std.testing.expectEqual(@as(u32, 64), resolveSlots(false, false, 65, null));
    try std.testing.expectEqual(@as(u32, 48), resolveSlots(false, true, 48, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(true, true, 4, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(true, false, 8, null));
}

test "memory peak: high-water mark climbs, a reset restarts at the live value" {
    var peak: u64 = 0;
    try std.testing.expectEqual(@as(u64, 100), updatePeak(&peak, 100, false));
    try std.testing.expectEqual(@as(u64, 250), updatePeak(&peak, 250, false));
    try std.testing.expectEqual(@as(u64, 250), updatePeak(&peak, 120, false));
    try std.testing.expectEqual(@as(u64, 120), updatePeak(&peak, 120, true));
    try std.testing.expectEqual(@as(u64, 120), peak);
    try std.testing.expectEqual(@as(u64, 120), updatePeak(&peak, 90, false));
    try std.testing.expectEqual(@as(u64, 300), updatePeak(&peak, 300, false));
}

test "dsv41 metal serve: an EXL3 pack keeps its store but advertises no speculative warm pass" {
    var c: host.config.Config = .{};
    c.format = .exl3;
    // the store keeps a state for a resume; the warm pass and the cut it marks are not advertised
    try std.testing.expect(!keptStates(&c, true));
    try std.testing.expect(!keptStates(&c, false));
    c.format = .release_fp8;
    try std.testing.expect(keptStates(&c, true));
    try std.testing.expect(!keptStates(&c, false));
    // the gate is the advertisement alone: the decode window the pack verifies is not it
    try std.testing.expectEqual(@as(u32, 16), forwardRows(&c));
    c.format = .exl3;
    try std.testing.expectEqual(@as(u32, 8), forwardRows(&c));
}
