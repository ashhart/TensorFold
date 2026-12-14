//! XPU engines (Intel Xe2 over Level Zero): Qwen3.8-27B behind the lane host; a lone stream uses the backend's driver.
const std = @import("std");
const api = @import("engine_api");
/// The Qwen3.8-27B runner needs DPAS and nGEN: a build without DPAS (-Dxpu-dpas=false, Gen12LP) leaves it out.
const has_qwen27 = @import("xpu_engine_options").qwen27;
const xq = if (has_qwen27) @import("xpu_qwen27") else struct {};
const Drafter = xq.drafter.Drafter;
const lanes = @import("lanes");
const sampling = lanes.sampling;
const XpuLanes = @import("xpu_lanes.zig").Lanes;
const dflash2 = @import("xpu_dflash2.zig");
const DFlash2 = dflash2.Adapter(xq.drafter, XpuLanes);
const nem = @import("xpu_nem.zig");
const admit = @import("xpu_admit.zig");
const Allocator = std.mem.Allocator;

pub const backends: []const []const u8 = &.{"xpu"};
pub const serves: []const []const u8 = &.{"--tp"};
const flashnext_formats: []const []const u8 = &[_][]const u8{"mlx-q4g32"} ++
    (if (has_qwen27 and @import("flashnext_xpu").fwd.has_qwen4_fp8) &[_][]const u8{"fp8-block128"} else &[_][]const u8{}) ++
    (if (has_qwen27 and @import("flashnext_xpu").fwd.has_qwen4_tfq) &[_][]const u8{ "tfq-ultra-4.50", "tfq-pro-4.00", "tfq-micro-2.00", "tfq-compact-2.50", "tfq-balanced-3.00" } else &[_][]const u8{});
const qwen27_family: []const api.Family = if (has_qwen27) &.{ .{ .model_type = "qwen3_5", .formats = &.{ "mlx-q4g64", "gptq-int4-g128" } }, .{ .model_type = "qwen4_exp", .formats = flashnext_formats } } else &.{};
const gemma4_family: []const api.Family = if (nem.has_gemma4) &.{.{ .model_type = "gemma4", .formats = &.{"mlx-q4g64"} }} else &.{};
pub const families: []const api.Family = qwen27_family ++ &[_]api.Family{ .{ .model_type = "nemotron_h", .formats = &.{"mlx-q4g64"} }, .{ .model_type = "lfm3", .formats = &.{"mlx-q4g64"} }, .{ .model_type = "nanbeige", .formats = &.{"compressed-tensors-int4-g32"} } } ++ gemma4_family;

pub fn chip(_: Allocator) ?[]const u8 {
    return "Intel Xe2 (Level Zero)";
}

/// A sampled draw of `row`'s logits at `position`: over the top_k candidates only (top_k <= 256), else all of them.
fn pickCtx(ctx: *anyopaque, row: []const f32, position: u64, s: api.Sampling) !u32 {
    const gpa: *const Allocator = @ptrCast(@alignCast(ctx));
    return pickRow(gpa.*, row, position, s);
}

/// The same draw from the card's top_k candidates (1 <= top_k <= 64), widened to f64 as pickRow's scan holds them.
fn pickCandCtx(ctx: *anyopaque, vals: []const f32, ids: []const u32, bad: bool, position: u64, s: api.Sampling) !u32 {
    const gpa: *const Allocator = @ptrCast(@alignCast(ctx));
    return pickCand(gpa.*, vals, ids, bad, position, s);
}

pub fn pickCand(gpa: Allocator, vals: []const f32, ids: []const u32, bad: bool, position: u64, s: api.Sampling) !u32 {
    if (bad) return error.NonfiniteLogits; // a value anywhere in the row, as pickRow's scan finds it
    const k: usize = s.top_k;
    if (s.temperature <= 0 or k == 0 or k > 64 or vals.len != k or ids.len != k) return error.BadCandidates;
    var v64: [64]f64 = undefined;
    var id64: [64]u64 = undefined;
    for (vals, ids, v64[0..k], id64[0..k]) |v, id, *o, *oi| {
        o.* = v;
        oi.* = id;
    }
    return @intCast(try sampling.choose(gpa, v64[0..k], id64[0..k], position, s));
}

pub fn pickRow(gpa: Allocator, row: []const f32, position: u64, s: api.Sampling) !u32 {
    if (s.temperature <= 0 or s.top_k == 0 or s.top_k > 256) return pickAll(gpa, row, position, s);
    const k: usize = s.top_k;
    var vals: [256]f64 = undefined;
    var ids: [256]u64 = undefined;
    var n: usize = 0;
    for (row, 0..) |v32, i| {
        const v: f64 = v32;
        if (!std.math.isFinite(v)) return error.NonfiniteLogits;
        if (n == k and !(v > vals[k - 1])) continue; // equal values keep the lower id, already held
        var j = if (n < k) n else k - 1;
        if (n < k) n += 1;
        while (j > 0 and v > vals[j - 1]) : (j -= 1) {
            vals[j] = vals[j - 1];
            ids[j] = ids[j - 1];
        }
        vals[j] = v;
        ids[j] = i;
    }
    return @intCast(try sampling.choose(gpa, vals[0..n], ids[0..n], position, s));
}

fn pickAll(gpa: Allocator, row: []const f32, position: u64, s: api.Sampling) !u32 {
    const values = try gpa.alloc(f64, row.len);
    defer gpa.free(values);
    const ids = try gpa.alloc(u64, row.len);
    defer gpa.free(ids);
    for (values, ids, row, 0..) |*v, *id, x, i| {
        v.* = x;
        if (!std.math.isFinite(v.*)) return error.NonfiniteLogits;
        id.* = i;
    }
    return @intCast(try sampling.choose(gpa, values, ids, position, s));
}

/// What the lane host serves: structured output and logprobs (the backend's rows), not prompt logprobs.
pub fn laneInfo(slots: u32, context: u32, drafter: ?api.DraftSources.Named) api.Info {
    return .{ .name = "qwen27-xpu", .draft_sources = .{ .drafter = drafter }, .lanes = slots, .context_window = context, .prefill_step = 0, .structures = true, .logprobs = true };
}

/// Drafted in front of the lane backend, with the backend's logprob rows reaching the lane core through it.
pub fn wrapDrafter(gpa: Allocator, back: lanes.backend.Backend, drafter: lanes.drafter.Drafter) !lanes.drafted.Drafted {
    var w = try lanes.drafted.Drafted.init(gpa, back, drafter);
    w.first_rows = true;
    return w;
}

/// The lone drafted stream's driver: sampled, resumed between rounds, and with the logprob rows of its path.
pub fn loneDriver(back: *XpuLanes) api.Lone {
    return .{ .ctx = back, .run = XpuLanes.lone, .resumes = true, .sampled = true, .logprobs = true };
}

/// The lane host over N runner slots (`--parallel N`, at least one).
const LaneServed = struct {
    gpa: Allocator,
    back: XpuLanes,
    dflash: DFlash2, // the drafter behind the core Drafter VTable (with a drafter attached)
    wrap: ?lanes.drafted.Drafted, // Drafted in front of `back`: lane rounds draft through it
    cfg: lanes.Config,
    wall: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null, // kept prompt states (engine thread only); null: no budget

    fn close(ptr: *anyopaque) void {
        const h: *LaneServed = @ptrCast(@alignCast(ptr));
        h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        if (h.wrap) |*w| w.deinit();
        h.cfg.deinit(h.gpa);
        for (h.back.first_logits) |l| if (l) |x| h.gpa.free(x);
        if (h.back.mask_bits) |x| h.gpa.free(x);
        if (h.back.masked_vals) |x| h.gpa.free(x);
        if (h.back.masked_ids) |x| h.gpa.free(x);
        h.gpa.destroy(@as(*Allocator, @ptrCast(@alignCast(h.back.pick_ctx))));
        if (h.back.drafter) |d| d.deinit();
        h.back.runner.deinit(); // the card's memory and context, after the engine has stopped
        h.gpa.destroy(h);
    }
};

/// The prompt cache's states: a slot's copy at a mark of its prompt pass, restored by the pass itself.
const Snaps = struct {
    fn of(ptr: *anyopaque) *LaneServed {
        return @ptrCast(@alignCast(ptr));
    }
    fn bytes(ptr: *anyopaque, at: u32) u64 {
        return of(ptr).back.keepBytes(at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
        const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
        return @ptrCast(try of(ptr).back.keepSave(s, at));
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {
        return error.RestoredInPrefill; // the backend restores a stream's kept state in its prompt pass
    }
    fn drop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        of(ptr).back.keepDrop(@ptrCast(@alignCast(saved)));
    }
};

/// Kernels work in 64-row blocks from a call start: states keep and resume on that grid; a raw prompt keeps its tail.
pub const cache_rules: api.prompt_cache.Rules = .{ .planned = true, .grid = 64, .tail = true };

/// The prompt cache's budget: --prompt-cache-gib, else 2 GiB (0: no cache); set aside before the streams.
fn cacheBudget(o: api.Open) u64 {
    const gib = o.prompt_cache_gib orelse 2.0;
    return if (gib > 0) std.math.lossyCast(u64, gib * (1 << 30)) else 0;
}

/// Streams the loaded card holds: each one past the first a GDN state and `context` tokens of K/V; 0 when none fits.
fn slotsThatFit(runner: *xq.Runner, want: u32, reserve: u64) !u32 {
    const margin: u64 = 2 << 30; // activations of later chunks, the drafter's growth
    const mem = try runner.d.g.memory();
    const m: admit.Memory = .{ .free = mem.free, .size = mem.size, .allocated = runner.d.allocated };
    return admit.streamsThatFit(m, margin, reserve, runner.slotBytes(), want, xq.MAX_SLOTS);
}

fn openLanes(gpa: Allocator, io: std.Io, runner: *xq.Runner, drafter: ?*Drafter, o: api.Open, context: u32) !api.Opened {
    const budget = cacheBudget(o);
    const slots = try slotsThatFit(runner, @min(@max(o.lanes, 1), xq.MAX_SLOTS), budget);
    if (slots == 0) return error.StreamDoesNotFit;
    const h = try gpa.create(LaneServed);
    errdefer gpa.destroy(h);
    const gpa_box = try gpa.create(Allocator);
    errdefer gpa.destroy(gpa_box);
    gpa_box.* = gpa;
    h.gpa = gpa;
    h.cache = null; // gpa.create leaves the defaults unset
    h.back = .{ .gpa = gpa, .runner = runner, .drafter = drafter, .pick = pickCtx, .pick_cand = pickCandCtx, .pick_ctx = gpa_box, .slots = slots };
    if (std.c.getenv("XPU_BLOCK")) |v| h.back.block = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 8;
    if (std.c.getenv("XPU_TREE")) |v| h.back.nodes = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 15;
    if (drafter != null) {
        try h.back.measure();
        std.log.info("qwen27-xpu: window ms by rows: 1 {d:.1}, 8 {d:.1}, 16 {d:.1}", .{ h.back.costs[0].ms, h.back.costs[7].ms, h.back.costs[15].ms });
    }
    h.wrap = null;
    if (drafter) |d| {
        h.dflash = .{ .d = d, .host = &h.back };
        h.wrap = try wrapDrafter(gpa, h.back.backend(), h.dflash.drafter());
        h.back.wrap = &h.wrap.?;
    }
    errdefer if (h.wrap) |*w| w.deinit();
    h.cfg = try lanes.Config.init(gpa, if (h.wrap) |*w| dflash2.facts(w, h.back.facts()) else h.back.facts(), 16, 15);
    errdefer h.cfg.deinit(gpa);
    h.wall = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.cfg, if (h.wrap) |*w| w.backend() else h.back.backend(), h.wall.clock());
    h.back.core = &h.core;
    errdefer h.core.deinit();
    // the engine cuts its prompts on its own grid from position 0 (prefill_step 0): the same ids give the same bits
    h.host = api.LaneHost.init(gpa, io, &h.core, laneInfo(slots, context, if (drafter != null) .{ .kind = "DFlash2", .name = o.drafter_name orelse o.drafter orelse "" } else null));
    if (drafter != null) {
        h.back.initDrafts();
        h.host.lone = loneDriver(&h.back);
    }
    if (budget > 0) {
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, cache_rules, budget);
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
        std.log.info("qwen27-xpu: prompt cache of {d:.1} GiB", .{@as(f64, @floatFromInt(budget)) / (1 << 30)});
    }
    errdefer if (h.cache) |*store| store.deinit();
    try h.host.start();
    std.log.info("qwen27-xpu: tp={d}, {d} streams of {d} tokens{s}", .{ runner.tp, slots, context, if (drafter != null) ", DFlash2 trees for a lone stream" else "" });
    return .{ .engine = h.host.engine(), .close = LaneServed.close, .ctx = h };
}

fn biasCorrEnvEnabled() bool {
    const v = std.c.getenv("XPU_BIASCORR_FILE") orelse return false;
    return std.mem.span(v).len != 0;
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const settings = @import("sys").environment;
    if (try settings.refusal(a, settings.Process{}, .{ .xpu = true })) |why| {
        problem.* = why;
        return null;
    }
    if (@import("sys").gemma4_ple_gather.refuse(problem)) return null;
    if (try o.slideRefusal(a, "XPU")) |why| {
        problem.* = why;
        return null;
    }
    if (o.fsrRefusal("xpu")) |why| {
        problem.* = why;
        return null;
    }
    if (o.rope_yarn != null) { // every XPU family, Nemotron's included: none ropes with YaRN
        problem.* = "--rope-yarn: the native Intel GPU engine has no YaRN rope; serve without --rope-yarn, or on CUDA";
        return null;
    }
    if (o.vision != null) {
        problem.* = "--vision: the native Intel GPU engine reads text only";
        return null;
    }
    if (biasCorrEnvEnabled() and !std.mem.eql(u8, o.model_type, "qwen3_5")) {
        problem.* = try std.fmt.allocPrint(a, "UnsupportedBiasCorrFamily: XPU_BIASCORR_FILE is set, but {s} does not consume fused BiasCorr", .{o.model_type});
        return null;
    }
    if (nem.serves(o.model_type)) {
        if (o.tp != 1) {
            problem.* = try std.fmt.allocPrint(a, "the XPU engine does not support --tp {d} for {s}", .{ o.tp, o.model_type });
            return null;
        }
        return nem.open(a, gpa, io, o, problem);
    }
    if (comptime has_qwen27) {
        if (std.mem.eql(u8, o.model_type, "qwen3_5")) return openQwen27(a, gpa, io, o, problem);
        if (std.mem.eql(u8, o.model_type, "qwen4_exp")) return @import("xpu_flashnext.zig").open(a, gpa, io, o, problem);
        const gemma = if (nem.has_gemma4) ", Gemma 4 E4B (gemma4, MLX 4/64)" else "";
        problem.* = try std.fmt.allocPrint(a, "the XPU engine serves Qwen3.8-27B (qwen3_5, MLX affine 4/64 or symmetric GPTQ 4/128), Qwen3.8 Flash Next (qwen4_exp, MLX 4/32), Nemotron-H (nemotron_h, MLX 4/64){s}, LFM3 (lfm3, MLX 4/64) and Nanbeige4.3-3B (nanbeige, its INT4 release), not {s}", .{ gemma, o.model_type });
    } else problem.* = try std.fmt.allocPrint(a, "this XPU build (no DPAS) serves Nemotron-H (nemotron_h, MLX 4/64), LFM3 (lfm3, MLX 4/64) and Nanbeige4.3-3B (nanbeige, its INT4 release), not {s}: Qwen3.8-27B, Qwen3.8 Flash Next and Gemma 4 E4B need DPAS (-Dxpu-dpas=true)", .{o.model_type});
    return null;
}

fn openQwen27(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (o.tp != 1 and o.tp != 2 and o.tp != 4) {
        problem.* = try std.fmt.allocPrint(a, "the XPU engine supports --tp 1, 2 or 4 for Qwen3.8-27B, not {d}", .{o.tp});
        return null;
    }
    const context = xq.limits.context(o.context orelse 32768) catch {
        problem.* = try std.fmt.allocPrint(a, "the XPU engine holds 1 to {d} tokens a stream, not {d}", .{ xq.limits.MAX_CONTEXT, o.context.? });
        return null;
    };
    const runner = xq.Runner.initTp(o.dir, context, o.tp) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the XPU engine could not load {s}: {s}", .{ o.dir, @errorName(err) });
        return null;
    };
    var dr: ?*Drafter = null;
    if (o.drafts) if (o.drafter) |dir| {
        dr = Drafter.init(runner, dir) catch |err| {
            runner.deinit();
            problem.* = try std.fmt.allocPrint(a, "the XPU engine could not load the drafter {s}: {s}", .{ dir, @errorName(err) });
            return null;
        };
    };
    return openLanes(gpa, io, runner, dr, o, context) catch |err| {
        if (dr) |x| x.deinit();
        runner.deinit();
        problem.* = if (err == error.StreamDoesNotFit)
            try std.fmt.allocPrint(
                a,
                "the XPU engine cannot hold a stream of {d} tokens and a {d:.1} GiB prompt cache " ++
                    "beside {s} on this card",
                .{ context, @as(f64, @floatFromInt(cacheBudget(o))) / (1 << 30), o.dir },
            )
        else
            try std.fmt.allocPrint(a, "the XPU engine could not serve {s}: {s}", .{ o.dir, @errorName(err) });
        return null;
    };
}

test "slide admission: xpu refuses before checkpoint or device access" {
    try @import("slide_open_test.zig").check(open, "XPU", &.{ "qwen3_5", "nemotron_h", "gemma4" });
}

test "fused PLE gather: direct XPU opener refuses enabled and malformed values before device access" {
    try @import("gemma4_ple_gather_open_test.zig").checkOpen(open, "qwen3_5");
}
