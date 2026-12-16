//! Qwen3.8 Flash Next (`qwen4_exp`) on the XPU server: TP={1,2,4} over Level Zero P2P + Host RAM PLE + MTP drafting.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const lane = @import("xpu_lane.zig");
const admit = @import("xpu_admit.zig");
const fn_xpu = @import("flashnext_xpu");
const Allocator = std.mem.Allocator;

const default_context: i64 = 16384;
const max_context: i64 = 262144;

const Spec = struct {
    pub const logprobs = true;
    pub const model_type = "qwen4_exp";
    pub const name = "flashnext-xpu";
    pub const Engine = fn_xpu.Engine;
    pub const chunk_invariant = true;
    pub const cache_rules: api.prompt_cache.Rules = .{ .lookahead = 1, .planned = false, .chunk = 1, .chunk_starts = false };
    pub const plain_cache_rules: api.prompt_cache.Rules = .{ .chunk = 1, .chunk_starts = false, .min_prompt = 256, .tail = true };

    pub fn plainSequences(e: *const Engine) bool {
        return e.r.shp.model.qwen4() and e.r.df == null;
    }

    pub fn promptRows(e: *const Engine) u32 {
        return e.busy_rows;
    }

    pub fn soloRows(e: *const Engine) u32 {
        return e.solo_rows;
    }
};

pub fn parseChunkOpts(chunk_raw: ?[]const u8, solo_raw: ?[]const u8) !struct { busy: u32, solo: u32 } {
    const max_c = fn_xpu.ld.max_chunk_rows;
    const busy: usize = if (chunk_raw) |s| blk: {
        const n = std.fmt.parseInt(usize, s, 10) catch return error.BadChunk;
        if (n == 0 or n > max_c) return error.BadChunk;
        break :blk n;
    } else fn_xpu.ld.chunk_rows;
    const solo: usize = if (solo_raw) |s|
        lanes.solo_chunk.parse(s, .{ .busy = busy, .most = max_c }) catch return error.BadChunkSolo
    else
        @max(busy, fn_xpu.ld.default_solo_rows);
    return .{ .busy = @intCast(busy), .solo = @intCast(solo) };
}

var stopping = std.atomic.Value(bool).init(false);
var prev_int: std.posix.Sigaction = undefined;
var prev_term: std.posix.Sigaction = undefined;

fn onStopSignal(sig: std.posix.SIG) callconv(.c) void {
    stopping.store(true, .release);
    const prev = if (sig == .INT) prev_int else prev_term;
    const f = prev.handler.handler orelse return;
    if (f != std.posix.SIG.DFL and f != std.posix.SIG.IGN) f(sig);
}

fn chainStopHandlers() void {
    const act: std.posix.Sigaction = .{ .handler = .{ .handler = onStopSignal }, .mask = std.posix.sigemptyset(), .flags = 0 };
    std.posix.sigaction(.INT, &act, &prev_int);
    std.posix.sigaction(.TERM, &act, &prev_term);
}

const Hosted = struct {
    gpa: Allocator,
    engine: *fn_xpu.Engine,
    backend: lane.Xpu(Spec),
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    startup: []u8 = &.{},
    cache: ?api.prompt_cache.Store = null,
    peak_bytes: u64 = 0,

    fn readMem(ptr: ?*anyopaque, reset_peak: bool) ?api.Memory {
        const h: *Hosted = @ptrCast(@alignCast(ptr orelse return null));
        const active: u64 = @as(u64, h.engine.allocatedBytesPerRank()) * @as(u64, h.engine.r.tp);
        if (active > h.peak_bytes) h.peak_bytes = active;
        const m: api.Memory = .{ .active = active, .cache = 0, .peak = h.peak_bytes };
        if (reset_peak) h.peak_bytes = active;
        return m;
    }

    fn close(p: *anyopaque) void {
        const h: *Hosted = @ptrCast(@alignCast(p));
        h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        h.cfg.deinit(h.gpa);
        h.backend.deinit();
        h.engine.deinit();
        h.gpa.free(h.startup);
        h.gpa.destroy(h);
    }
};

pub fn resolveTp(o: api.Open) !usize {
    if (try @import("sys").environment.read(?u32, "XPU_TP", null)) |tp| return tp;
    return o.tp;
}

/// The XPU backend's flag refusal for Flash Next, run before it reads the checkpoint or opens a device.
pub fn refusal(o: anytype) ?[]const u8 {
    if (@hasField(@TypeOf(o), "kv8") and o.kv8) return "--kv-cache fp8: Flash Next on XPU keeps bf16 caches; serve without it";
    if (fn_xpu.mtp_weights.refusal("XPU", fn_xpu.mtp_weights.format())) |why| return why;
    return @import("sys").flashnext_kv_fp8.refusal("XPU");
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const settings = @import("sys").environment;
    if (try settings.refusal(a, settings.Process{}, .{ .xpu = true })) |why| {
        problem.* = why;
        return null;
    }
    // the drafter's weights: refused before Engine.init reads the checkpoint or opens a device
    if (refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    if (o.drafts and (o.drafter != null or o.drafter_name != null)) {
        problem.* = "--drafter: XPU Flash Next has no causal DFlash2 execution path; external drafts cannot use the target's MTP head";
        return null;
    }
    const tp = try resolveTp(o);
    if (tp != 1 and tp != 2 and tp != 4) {
        problem.* = try std.fmt.allocPrint(a, "the XPU engine supports --tp 1, 2 or 4 for Qwen3.8 Flash Next, not {d}", .{tp});
        return null;
    }
    const window: i64 = o.context orelse default_context;
    if (window <= 0 or window > max_context) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside Qwen3.8 Flash Next's {d}-token window", .{ window, max_context });
        return null;
    }
    const mtp_env = try settings.read(?bool, "XPU_MTP", null);
    const drafter: ?[]const u8 = if (o.drafts) o.drafter else null;
    const want_mtp = if (mtp_env == false or drafter != null) false else o.drafts;
    const tap_mixed = (try settings.read(u32, "XPU_DFLASH2_TAP_MODE", 1)) == 1;
    const chunk_busy: u32 = try settings.read(u32, "XPU_CHUNK", @intCast(fn_xpu.ld.chunk_rows));
    const solo_default: u32 = @max(chunk_busy, @as(u32, @intCast(fn_xpu.ld.default_solo_rows)));
    const chunk_solo: u32 = try settings.read(u32, "XPU_CHUNK_SOLO", solo_default);
    if (chunk_solo < chunk_busy or chunk_solo > fn_xpu.ld.max_chunk_rows) {
        problem.* = try std.fmt.allocPrint(
            a,
            "invalid XPU_CHUNK_SOLO: expected a whole row count from {d} to {d}",
            .{ chunk_busy, fn_xpu.ld.max_chunk_rows },
        );
        return null;
    }
    const chunks = .{ .busy = chunk_busy, .solo = chunk_solo };
    const mtp_depth: u32 = try settings.read(u32, "XPU_MTP_DEPTH", 6);
    const mtp_conf: f64 = try settings.read(f64, "XPU_MTP_CONF", -0.4);
    const host_cache: bool = try settings.read(bool, "XPU_HOST_CACHE", false);
    const host_cache_fast: bool = try settings.read(bool, "XPU_HOST_CACHE_FAST", false);
    const df2_shortlist: bool = try settings.read(bool, "XPU_DF2_SHORTLIST", false);
    const df2_tp_topk: bool = try settings.read(bool, "XPU_DF2_TP_TOPK", false);
    const df2_async: bool = try settings.read(bool, "XPU_DF2_ASYNC", false);
    const ctrl_fast: bool = try settings.read(bool, "XPU_CTRL_FAST", false);
    const tp_spin: bool = try settings.read(bool, "XPU_TP_SPIN", false);
    const tp_hc_fuse: bool = try settings.read(bool, "XPU_TP_HC_FUSE", false);
    const gdn_chunk: bool = try settings.read(bool, "XPU_GDN_CHUNK", false);
    const tp_sp_hc: bool = try settings.read(bool, "XPU_TP_SP_HC", false);
    const ple_async: bool = try settings.read(bool, "XPU_PLE_ASYNC", false);

    const engine = fn_xpu.Engine.init(gpa, io, o.dir, .{
        .context = @intCast(window),
        .tp = tp,
        .mtp = want_mtp,
        .busy_rows = chunks.busy,
        .solo_rows = chunks.solo,
        .mtp_drafts = mtp_depth,
        .mtp_conf = mtp_conf,
        .host_cache = host_cache,
        .host_cache_fast = host_cache_fast,
        .drafter = drafter,
        .dflash2_tap_mixed = tap_mixed,
        .df2_shortlist = df2_shortlist,
        .df2_tp_topk = df2_tp_topk,
        .df2_async = df2_async,
        .ctrl_fast = ctrl_fast,
        .tp_spin = tp_spin,
        .tp_hc_fuse = tp_hc_fuse,
        .gdn_chunk = gdn_chunk,
        .tp_sp_hc = tp_sp_hc,
        .ple_async = ple_async,
    }) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the XPU engine could not load the Flash Next checkpoint from {s} at tp={d}: {s}", .{ o.dir, tp, @errorName(err) });
        return null;
    };
    errdefer engine.deinit();

    // Compute free VRAM on Rank 0 to size prompt cache & admit concurrent streams
    const mem_opt = engine.r.devs[0].g.memory() catch null;
    const mem_free: u64 = if (mem_opt) |m| m.free else 0;
    const mem_size: u64 = if (mem_opt) |m| m.size else 0;
    const want_cache: u64 = std.math.lossyCast(u64, (o.prompt_cache_gib orelse 2.0) * (1 << 30));
    const margin: u64 = 2 << 30;
    const per_seq = engine.r.seqBytesPerRank(@intCast(window));
    // First sequence (`own`) is already allocated inside `engine.r.devs[0].allocated`!
    const ask_extra: u32 = if (o.lanes > 1) @min(o.lanes - 1, 31) else 0;
    const want_vram_reserve: u64 = if (host_cache) 0 else want_cache;
    const extra = admit.streamsThatFit(
        .{ .free = mem_free, .size = mem_size, .allocated = engine.r.devs[0].allocated },
        margin,
        want_vram_reserve,
        per_seq,
        ask_extra,
        31,
    );
    const streams_n: u32 = 1 + extra;

    const h = try gpa.create(Hosted);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.engine = engine;
    h.cache = null;
    h.startup = &.{};
    h.peak_bytes = @as(u64, engine.allocatedBytesPerRank()) * @as(u64, tp);

    h.backend = try lane.Xpu(Spec).init(gpa, engine);
    errdefer h.backend.deinit();
    h.backend.halt = &stopping;
    h.backend.started = chainStopHandlers;
    try h.backend.measure();
    if (Spec.plainSequences(engine) or h.backend.facts().exact_width > 1) h.backend.streams = streams_n;

    const facts = h.backend.facts();
    h.cfg = try lanes.Config.init(gpa, facts, facts.exact_width, facts.exact_width - 1);
    errdefer h.cfg.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.cfg, h.backend.backend(), h.clock.clock());
    errdefer h.core.deinit();

    const drafted = facts.exact_width > 1;
    const snapshots = drafted or Spec.plainSequences(engine);
    h.startup = try std.fmt.allocPrint(
        gpa,
        "Intel GPU engine: {s} (tp={d}, {d:.2} GiB/GPU, {d:.1} GiB PLE in host RAM, context {d}{s}; {d} stream(s), cache={s})",
        .{
            engine.r.shp.model.name(),
            tp,
            @as(f64, @floatFromInt(engine.allocatedBytesPerRank())) / (1 << 30),
            @as(f64, @floatFromInt(engine.r.ngram.total_bytes)) / (1 << 30),
            window,
            if (!drafted) ", plain decode" else if (engine.r.df != null) ", DFlash2 drafts on" else ", MTP drafts on",
            h.backend.streams,
            engine.cacheName(),
        },
    );

    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .name = Spec.name,
        .lanes = h.backend.streams,
        .context_window = @intCast(window),
        .context_fitted = true,
        .startup = h.startup,
        .logprobs = engine.r.shp.model.layers == 40,
        .draft_sources = .{ .drafter = if (engine.r.df != null) .{ .kind = "DFlash2", .name = o.drafter_name orelse o.drafter orelse "" } else null },
    });

    const left_after_streams = mem_free -| (@as(u64, extra) * per_seq);
    const cache_budget: u64 = fn_xpu.host_cache.resolveCacheBudget(host_cache, snapshots, want_cache, left_after_streams, margin, tp);
    if (cache_budget > 0) {
        const rules = if (Spec.plainSequences(engine)) Spec.plain_cache_rules else Spec.cache_rules;
        h.cache = api.prompt_cache.Store.init(gpa, h.backend.snapshots(), rules, cache_budget);
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
    }
    h.host.memory = .{ .ctx = h, .read = Hosted.readMem };
    h.host.explain = .{ .text = lane.explain };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Hosted.close, .ctx = h };
}

test "Flash Next XPU keeps explicit --tp 1 and refuses invalid --tp before device access" {
    try std.testing.expectEqual(@as(usize, 1), try resolveTp(.{ .tp = 1 }));
    try std.testing.expectEqual(@as(usize, 4), try resolveTp(.{ .tp = 4 }));
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    try std.testing.expect(try open(arena.allocator(), std.testing.allocator, std.testing.io, .{ .dir = "does-not-exist", .model_type = "qwen4_exp", .tp = 3 }, &problem) == null);
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 1, 2 or 4") != null);
}

test "flashnext drafter refusal: the XPU open refuses an external DFlash2 request before checkpoint or device access" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "qwen4_exp", "qwen4_moe" }) |family| {
        var problem: []const u8 = "";
        const result = try open(arena.allocator(), std.testing.allocator, std.testing.io, .{
            .dir = "missing-target",
            .model_type = family,
            .drafter = "missing-causal-drafter",
            .drafts = true,
            .tp = 2,
        }, &problem);
        try std.testing.expect(result == null);
        try std.testing.expect(std.mem.indexOf(u8, problem, "causal DFlash2 execution") != null);
    }
}
