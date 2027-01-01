//! Nemotron, LFM3 and Nanbeige4.3-3B on the XPU server: their lane host (lane core, one stream, host sampling).
const std = @import("std");
const xpu = @import("xpu");
const admit = @import("xpu_admit.zig");
const api = @import("engine_api");
const lanes = @import("lanes");
const lane = @import("xpu_lane.zig");
const Allocator = std.mem.Allocator;

/// Gemma 4 E4B's GEMMs are nGEN DPAS kernels: a build without DPAS (-Dxpu-dpas=false, Gen12LP) leaves it out.
pub const has_gemma4 = @import("xpu_engine_options").gemma4;

/// The families this host serves, each a file with its table row, loader and prompt window.
const specs = if (has_gemma4) .{ @import("xpu_nemotron.zig"), @import("xpu_gemma4.zig"), @import("xpu_lfm3.zig"), @import("xpu_inkling2.zig"), @import("xpu_nanbeige43.zig") } else .{ @import("xpu_nemotron.zig"), @import("xpu_lfm3.zig"), @import("xpu_inkling2.zig"), @import("xpu_nanbeige43.zig") };

/// Prompt plus reply tokens when --context names none (and the model's window is larger).
const default_context: i64 = 32768;

fn getenv(name: [:0]const u8) ?[]const u8 {
    return std.mem.span(std.c.getenv(name) orelse return null);
}

/// The model's window (config.json's max_position_embeddings, text_config's first), 0 when it names none.
fn modelContext(a: Allocator, io: std.Io, dir: []const u8) i64 {
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return 0;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return 0;
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return 0;
    if (doc != .object) return 0;
    const text = if (doc.object.get("text_config")) |t| (if (t == .object) t else doc) else doc;
    const limit = text.object.get("max_position_embeddings") orelse doc.object.get("max_position_embeddings") orelse return 0;
    return if (limit == .integer and limit.integer > 0) limit.integer else 0;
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

/// Called on the first prompt, after the server's handlers exist: ours flags the backend, then calls the server's.
fn chainStopHandlers() void {
    const act: std.posix.Sigaction = .{ .handler = .{ .handler = onStopSignal }, .mask = std.posix.sigemptyset(), .flags = 0 };
    std.posix.sigaction(.INT, &act, &prev_int);
    std.posix.sigaction(.TERM, &act, &prev_term);
}

fn readMemory(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
    const m: api.Memory = .{ .active = xpu.rt.alloc_now, .cache = 0, .peak = xpu.rt.alloc_peak };
    if (reset_peak) xpu.rt.alloc_peak = xpu.rt.alloc_now;
    return m;
}

/// Device memory left: Sysman's free bytes (ze.Gpu.memory), at most the card's size less what this engine allocated.
fn freeMemory(ctx: *xpu.Context) u64 {
    const mem = ctx.gpu.memory() catch return 0;
    return @min(mem.free, mem.size -| xpu.rt.alloc_now);
}

/// Streams whose complete sequences fit after the activation margin and intended prompt cache.
fn admittedStreams(o: api.Open, memory: admit.Memory, sequence_bytes: u64, cache_reserve: u64) !u32 {
    const want = @max(1, o.lanes);
    const free = @min(memory.free, memory.size -| memory.allocated);
    const reserve = if (o.prompt_cache_gib == null) @min(cache_reserve, free -| (2 << 30)) else cache_reserve;
    const fitting = if (o.prompt_cache_gib == null and free < 2 << 30) @as(u32, 1) else admit.streamsThatFit(memory, 2 << 30, reserve, sequence_bytes, want, want);
    if (o.lanes_fixed and fitting != want) return error.ParallelPastMemory;
    if (fitting == 0) return error.StreamDoesNotFit;
    return fitting;
}

/// One loaded model behind the lane host: the device, the engine, the lane backend and the round loop.
fn Host(comptime S: type) type {
    return struct {
        const Self = @This();
        gpa: Allocator,
        driver: xpu.Driver,
        ctx: xpu.Context,
        engine: *S.Engine,
        backend: lane.Xpu(S),
        cfg: lanes.Config,
        clock: lanes.backend.WallClock,
        core: lanes.Engine,
        host: api.LaneHost,
        startup: []u8 = &.{},
        cache: ?api.prompt_cache.Store = null,

        fn close(p: *anyopaque) void {
            const h: *Self = @ptrCast(@alignCast(p));
            h.host.stop();
            if (h.cache) |*store| store.deinit();
            h.core.deinit();
            h.cfg.deinit(h.gpa);
            h.backend.deinit();
            h.engine.deinit();
            h.ctx.deinit();
            h.driver.close();
            h.gpa.free(h.startup);
            h.gpa.destroy(h);
        }
    };
}

/// The model types this host reads.
const served = blk: {
    var s: []const u8 = "";
    for (specs, 0..) |S, i| s = s ++ (if (i > 0) ", " else "") ++ S.model_type;
    break :blk s;
};

/// The engine for `o.dir`, or null with `problem` set when no Intel GPU engine reads the checkpoint.
pub fn serves(model_type: []const u8) bool {
    inline for (specs) |S| if (std.mem.eql(u8, model_type, S.model_type)) return true;
    return false;
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "XPU")) |why| {
        problem.* = why;
        return null;
    }
    inline for (specs) |S| if (std.mem.eql(u8, o.model_type, S.model_type)) return openFamily(S, a, gpa, io, o, problem);
    problem.* = try std.fmt.allocPrint(a, "the native Intel GPU engine has no backend for {s} checkpoints yet (it reads {s})", .{ o.model_type, served });
    return null;
}

fn openFamily(comptime S: type, a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (comptime S == @import("xpu_lfm3.zig") or S == @import("xpu_nemotron.zig")) {
        if (o.learn != null or o.spill != .off) {
            problem.* = S.model_type ++ " on the Intel GPU keeps no prompt states on disk. " ++
                "Serve without --prompt-cache-disk, --learn and --spill-gib.";
            return null;
        }
    }
    if (comptime @hasDecl(S, "refuse")) if (S.refuse(a, io, o)) |why| {
        problem.* = why;
        return null;
    };
    if (o.kv8) {
        problem.* = S.model_type ++ ": --kv-cache fp8 is not supported on the Intel GPU; the attention caches are exact 16-bit";
        return null;
    }
    if (o.prompt_int8) {
        problem.* = S.model_type ++ ": --prompt-precision int8 is not supported on the Intel GPU; prompts keep exact activations";
        return null;
    }
    // a row that declares it has no engine: its refusal is the whole answer
    if (comptime @hasDecl(S, "refuse_only") and S.refuse_only) {
        problem.* = try std.fmt.allocPrint(a, "{s}: the native Intel GPU engine has no backend for this checkpoint yet", .{S.model_type});
        return null;
    }
    const native = modelContext(a, io, o.dir);
    const fallback: i64 = if (@hasDecl(S, "default_context")) S.default_context else default_context;
    const window: i64 = o.context orelse (if (native > 0) @min(native, fallback) else fallback);
    if (window <= 0 or (native > 0 and window > native)) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside this model's {d}-token window", .{ window, native });
        return null;
    }
    // a row with its own backend, not lane.Xpu
    if (comptime @hasDecl(S, "openOwn")) return S.openOwn(a, gpa, io, o, window, problem);
    const h = try gpa.create(Host(S));
    h.gpa = gpa;
    h.driver = xpu.Driver.open() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot open the Level Zero driver ({s})", .{@errorName(e)});
        gpa.destroy(h);
        return null;
    };
    h.ctx = xpu.Context.init(&h.driver, o.device) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "no Intel GPU device ({s})", .{@errorName(e)});
        h.driver.close();
        gpa.destroy(h);
        return null;
    };
    h.engine = (try S.init(a, io, &h.ctx, o, @intCast(window), problem)) orelse {
        h.ctx.deinit();
        h.driver.close();
        gpa.destroy(h);
        return null;
    };
    h.backend = try lane.Xpu(S).init(gpa, h.engine);
    h.backend.halt = &stopping;
    h.backend.started = chainStopHandlers;
    try h.backend.measure();
    // Reserve the cache before sizing sequences, as the other admitted XPU engines do.
    const want: u64 = @intFromFloat((o.prompt_cache_gib orelse 4) * (1 << 30));
    if (@hasDecl(S.Engine, "copy_only")) {
        if (@hasDecl(S, "copy_match")) h.backend.copy_match = S.copy_match;
        if (getenv("XPU_COPY_MATCH")) |v| h.backend.copy_match = std.fmt.parseInt(i64, v, 10) catch 4;
        const most: u32 = if (@hasDecl(S, "max_streams")) S.max_streams else 8; // the engine holds up to 8
        h.backend.streams = @min(@max(1, o.lanes), most); // one sequence each
    } else if (h.backend.facts().exact_width > 1) {
        const mem = try h.ctx.gpu.memory();
        const memory: admit.Memory = .{ .free = mem.free, .size = mem.size, .allocated = xpu.rt.alloc_now };
        h.backend.streams = try admittedStreams(o, memory, h.engine.sequenceBytes(), want);
    }
    const facts = h.backend.facts();
    h.cfg = try lanes.Config.init(gpa, facts, facts.exact_width, facts.exact_width - 1);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.cfg, h.backend.backend(), h.clock.clock());
    const note = try S.note(a, h.engine);
    h.startup = try std.fmt.allocPrint(gpa, "Intel GPU engine: {s}, {d:.2} GB on the device, context {d}{s}; {d} stream(s) a round on the lane core, sampling on the host", .{ h.ctx.name(), @as(f64, @floatFromInt(xpu.rt.alloc_now)) / 1e9, window, note, h.backend.streams });
    const drafted = facts.exact_width > 1;
    // a family's lane admission keeps a slot past prompt + reply: the server's preflight leaves it too
    const reserve: i64 = if (@hasDecl(S, "window_reserve")) S.window_reserve else 0;
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .name = S.name, .lanes = h.backend.streams, .context_window = @intCast(window - reserve), .context_fitted = true, .startup = h.startup, .prefill_step = if (drafted and !@hasDecl(S.Engine, "copy_only")) S.promptRows(h.engine) else 0 });
    // --prompt-cache-gib defaults to 4 GiB past 2 GiB; Sysman with a cache only: zesInit faults under WSL2
    const free = if (drafted) freeMemory(&h.ctx) else 0;
    const budget: u64 = if (free > 2 << 30) @min(want, free - (2 << 30)) else 0;
    h.cache = null;
    std.log.info("xpu: prompt cache budget {d} MiB (free {d} MiB, asked {d} MiB)", .{ budget >> 20, free >> 20, want >> 20 });
    if (drafted and budget > 0) {
        const rules: api.prompt_cache.Rules = if (@hasDecl(S, "cache_rules")) S.cache_rules else .{ .lookahead = 1, .planned = true };
        h.cache = api.prompt_cache.Store.init(gpa, h.backend.snapshots(), rules, budget);
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
    }
    h.host.memory = .{ .read = readMemory };
    h.host.explain = .{ .text = lane.explain };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host(S).close, .ctx = h };
}

const gib: u64 = 1 << 30;

test "draft sources: XPU MTP admission automatic 64 degrades to the complete sequences that fit" {
    const memory: admit.Memory = .{ .free = 20 * gib, .size = 32 * gib, .allocated = 12 * gib };
    const o: api.Open = .{ .dir = "", .model_type = "nemotron_h", .lanes = 64 };
    try std.testing.expectEqual(@as(u32, 5), try admittedStreams(o, memory, 3 * gib, 4 * gib));
}

test "draft sources: XPU MTP admission fixed requests stay exact and refuse over-capacity" {
    const memory: admit.Memory = .{ .free = 20 * gib, .size = 32 * gib, .allocated = 12 * gib };
    const exact: api.Open = .{ .dir = "", .model_type = "nemotron_h", .lanes = 5, .lanes_fixed = true };
    try std.testing.expectEqual(@as(u32, 5), try admittedStreams(exact, memory, 3 * gib, 4 * gib));
    const excess: api.Open = .{ .dir = "", .model_type = "nemotron_h", .lanes = 6, .lanes_fixed = true };
    try std.testing.expectError(error.ParallelPastMemory, admittedStreams(excess, memory, 3 * gib, 4 * gib));
}

test "draft sources: XPU default cache yields to the prepaid first sequence" {
    const memory: admit.Memory = .{ .free = 5 * gib, .size = 32 * gib, .allocated = 27 * gib };
    const automatic: api.Open = .{ .dir = "", .model_type = "nemotron_h", .lanes = 64 };
    try std.testing.expectEqual(@as(u32, 1), try admittedStreams(automatic, memory, 3 * gib, 4 * gib));
    var zero = automatic;
    zero.prompt_cache_gib = 0;
    try std.testing.expectEqual(@as(u32, 2), try admittedStreams(zero, memory, 3 * gib, 0));
    var explicit = automatic;
    explicit.lanes = 2;
    explicit.lanes_fixed = true;
    try std.testing.expectError(error.ParallelPastMemory, admittedStreams(explicit, memory, 3 * gib, 4 * gib));
    explicit.lanes = 1;
    explicit.prompt_cache_gib = 4;
    try std.testing.expectError(error.ParallelPastMemory, admittedStreams(explicit, memory, 3 * gib, 4 * gib));
}

test "lossy kv8 and prompt-precision int8 flags are refused across XPU lane families before driver open" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const models: []const []const u8 = if (has_gemma4) &.{ "nemotron_h", "gemma4", "lfm3" } else &.{ "nemotron_h", "lfm3" };
    for (models) |mt| {
        var problem: []const u8 = "";
        try std.testing.expect((try open(a, std.testing.allocator, std.testing.io, .{ .dir = "", .model_type = mt, .kv8 = true }, &problem)) == null);
        try std.testing.expect(std.mem.indexOf(u8, problem, "--kv-cache fp8") != null);
        problem = "";
        try std.testing.expect((try open(a, std.testing.allocator, std.testing.io, .{ .dir = "", .model_type = mt, .prompt_int8 = true }, &problem)) == null);
        try std.testing.expect(std.mem.indexOf(u8, problem, "--prompt-precision int8") != null);
    }
}
