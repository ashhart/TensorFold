//! Inkling 2 Mini behind the lane host on the Intel GPU: forward setup, lane backend and prompt cache states.
const std = @import("std");
const xpu = @import("xpu");
const api = @import("engine_api");
const lanes = @import("lanes");
const run = @import("inkling2_xpu").run;
const lane = @import("xpu_lane.zig");
const Allocator = std.mem.Allocator;

const Opened = run.open.Opened;
const B = run.open.Backend;
const DLane = run.dspark_lane.Lane(B, run.open.Dsr);

/// Rows of one prompt chunk (X3's DPAS prompt path runs from 17 rows up).
const prompt_rows: u32 = 64;
comptime { // a wider chunk is not tapped for the drafter, and the prompt absorb fails with DraftFeaturesLost
    std.debug.assert(prompt_rows <= run.dspark.win_rows);
}

/// One loaded model: the forward's setup, the lane backend over it, and the host that serves it.
pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    opened: *Opened,
    marker: [1]u32 = undefined,
    b: B,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    dlane: DLane = undefined,
    drafted: ?lanes.drafted.Drafted = null,
    dvtable: lanes.backend.Backend.VTable = undefined,
    costs: run.costs.Costs = .{},
    core: lanes.Engine,
    host: api.LaneHost,
    startup: []u8 = &.{},
    cache: ?api.prompt_cache.Store = null,

    fn close(p: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(p));
        h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        if (h.drafted) |*x| x.deinit();
        h.cfg.deinit(h.gpa);
        h.b.deinit();
        h.opened.deinit();
        h.gpa.free(h.startup);
        h.gpa.destroy(h);
    }
};

/// Decisions run on the target alone: the wrapper carries no scorer, a scored prompt owns no stream.
fn draftedScore(ptr: *anyopaque, prompt: []const u32, labels: []const u32, logits: []f64, mass: bool) anyerror!f64 {
    const t = @as(*lanes.drafted.Drafted, @ptrCast(@alignCast(ptr))).target;
    return t.vtable.score.?(t.ptr, prompt, labels, logits, mass);
}

fn draftedDecide(ptr: *anyopaque, trunk: []const u32, branches: []const []const u32, counts: []const usize, labels: []const u32, logits: []f64, problem: *[]const u8) anyerror!void {
    const t = @as(*lanes.drafted.Drafted, @ptrCast(@alignCast(ptr))).target;
    return t.vtable.decide.?(t.ptr, trunk, branches, counts, labels, logits, problem);
}

/// The image tower for the backend: a stream's picture as rows on the card.
fn encode(ctx: *anyopaque, image: lanes.stream.Image) anyerror!run.backend.Picture {
    const h: *Host = @ptrCast(@alignCast(ctx));
    const rows = try h.opened.tower.?.encode(image.pixels, image.gh, image.gw);
    return .{ .ptr = rows.buf.ptr, .handle = rows.buf.len };
}

fn freePicture(ctx: *anyopaque, p: run.backend.Picture) void {
    const h: *Host = @ptrCast(@alignCast(ctx));
    var buf: xpu.DeviceBuffer = .{ .ctx = &h.opened.ctx, .ptr = p.ptr, .len = p.handle };
    buf.free();
}

/// The image bytes to tower input, on the HTTP thread.
fn prepare(ctx: *anyopaque, a: Allocator, bytes: []const u8, cap: u32) anyerror!api.PreparedImage {
    const h: *Host = @ptrCast(@alignCast(ctx));
    const p = try run.vision_host.vision_image.prepare(h.io, a, bytes, cap);
    return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
}

fn of(ptr: *anyopaque) *B {
    return @ptrCast(@alignCast(ptr));
}

fn snapBytes(ptr: *anyopaque, at: u32) u64 {
    return of(ptr).snapBytes(at);
}

fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    return try of(ptr).saveState(owner, at);
}

fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    try of(ptr).restoreState(owner, @ptrCast(@alignCast(saved)));
}

fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
    of(ptr).dropState(@ptrCast(@alignCast(saved)));
}

const snapshots: api.prompt_cache.Snapshots.VTable = .{ .bytes = snapBytes, .save = snapSave, .restore = snapRestore, .drop = snapDrop };

fn readMemory(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
    const m: api.Memory = .{ .active = xpu.rt.alloc_now, .cache = 0, .peak = xpu.rt.alloc_peak };
    if (reset_peak) xpu.rt.alloc_peak = xpu.rt.alloc_now;
    return m;
}

/// What the open's failure says, by name, for the errors a checkpoint or a card can cause.
fn failure(a: Allocator, dir: []const u8, drafter: ?[]const u8, window: u32, e: anyerror) ![]const u8 {
    const name = "inkling2_loop: ";
    return switch (e) {
        error.NoRoomForASlot => std.fmt.allocPrint(a, name ++ "the card has no room for one state slot of {d} tokens; serve with a smaller --context", .{window}),
        error.Inkling2Geometry, error.Inkling2PartialRoom => std.fmt.allocPrint(a, name ++ "{s} has a geometry the Intel GPU kernels do not cover ({s})", .{ dir, @errorName(e) }),
        error.Inkling2Drafter => std.fmt.allocPrint(a, name ++ "--drafter needs a checkpoint with an mtp_config of Mini's width ({s} has none the DSpark kernels cover)", .{dir}),
        error.DSparkMissingTensor, error.DSparkTensorShape => std.fmt.allocPrint(a, name ++ "the DSpark head lacks a tensor or has one of another shape (the drafter's {s}/mtp.safetensors, or the unembedding of {s})", .{ drafter orelse "?", dir }),
        else => std.fmt.allocPrint(a, name ++ "the Intel GPU engine cannot load {s} ({s})", .{ dir, @errorName(e) }),
    };
}

/// What one block pass costs, in ms: the best of a few runs on an empty slot.
fn timeBlock(io: std.Io, d: *run.open.Dsr) f64 {
    var out: run.dspark_run.Drafts = .{};
    var best: f64 = 0;
    for (0..4) |i| {
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        d.draft(0, 0, 0, 7, &out) catch return 5.0;
        const ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;
        if (i == 1 or (i > 1 and ms < best)) best = ms; // the first run warms the card
    }
    return best;
}

/// The target's verify windows timed on empty slots, for the depth rule (one clock read a run).
fn timeVerify(io: std.Io, b: *B, slots: u32) !run.costs.Costs {
    const T = struct {
        io: std.Io,
        b: *B,
        pub fn now(t: *@This()) f64 {
            return @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds())) / 1e6;
        }
        pub fn run(t: *@This(), rows: u32, streams: u32) !void {
            try t.b.probe(rows, streams);
        }
    };
    var t: T = .{ .io = io, .b = b };
    return run.costs.Costs.measure(&t, slots);
}

/// Opens `o.dir` on the card; null with `problem` set when it cannot.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, window: i64, problem: *[]const u8) !?api.Opened {
    const context: u32 = @intCast(std.mem.alignForward(i64, window, 256));
    const streams = @max(1, @min(o.lanes, 16));
    const want: u64 = @intFromFloat((o.prompt_cache_gib orelse 4) * (1 << 30));
    const opened = Opened.open(gpa, io, o.dir, o.device, context, streams, prompt_rows, want, o.vision != null, o.drafter) catch |e| {
        problem.* = try failure(a, o.dir, o.drafter, context, e);
        return null;
    };
    errdefer opened.deinit();
    if (o.lanes_fixed and opened.streams < streams) {
        problem.* = try std.fmt.allocPrint(a, "inkling2_loop: the card holds {d} stream(s) at context {d}, --parallel asked {d}", .{ opened.streams, context, streams });
        opened.deinit();
        return null;
    }
    return try assemble(gpa, io, o, opened, context, window);
}

/// The lane host over an open model: on failure everything made here is released and the model stays the caller's.
fn assemble(gpa: Allocator, io: std.Io, o: api.Open, opened: *Opened, context: u32, window: i64) !api.Opened {
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.* = .{ .gpa = gpa, .io = io, .opened = opened, .b = undefined, .cfg = undefined, .clock = undefined, .core = undefined, .host = undefined };
    const g = try run.glue.Geometry.fromText(opened.c.text);
    h.b = B.init(gpa, .{ .stream = opened.stream, .k = &opened.kern, .loaded = &opened.loaded, .x = &opened.x, .ex = opened.experts(), .pool = &opened.pool, .state = &opened.view.state, .context = context, .vocab = g.vocab, .unpadded = g.unpadded_vocab, .streams = opened.streams, .drafter = opened.dspark, .encoder = if (opened.tower != null) .{ .ctx = h, .encode = encode, .free = freePicture } else null });
    errdefer h.b.deinit();
    var facts = h.b.facts();
    var served = h.b.backend();
    errdefer if (h.drafted) |*x| x.deinit();
    if (opened.dspark) |d| {
        h.dlane = DLane.init(&h.b, d);
        h.dlane.step_ms = timeBlock(io, d);
        h.drafted = try lanes.drafted.Drafted.init(gpa, served, h.dlane.drafter());
        h.drafted.?.first_rows = true;
        h.costs = try timeVerify(io, &h.b, opened.slots);
        facts.window_costs = &h.costs.window;
        facts.shared_costs = h.costs.sharedCosts();
        served = h.drafted.?.backend();
        h.dvtable = served.vtable.*;
        h.dvtable.score = draftedScore;
        h.dvtable.decide = draftedDecide;
        served.vtable = &h.dvtable;
        facts = h.drafted.?.facts(facts);
        std.log.info("xpu: DSpark drafter, a block pass takes {d:.2} ms", .{h.dlane.step_ms});
    }
    h.cfg = try lanes.Config.init(gpa, facts, facts.exact_width, facts.exact_width - 1);
    errdefer h.cfg.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.cfg, served, h.clock.clock());
    errdefer h.core.deinit();
    const kept = opened.spare;
    h.startup = try std.fmt.allocPrint(gpa, "Intel GPU engine: {s}, {d:.2} GB on the device, context {d}; {d} stream(s) a round on the lane core, {d} kept prompt state(s), sampling on the host", .{ opened.ctx.name(), @as(f64, @floatFromInt(opened.loaded.arena)) / 1e9, window, opened.streams, kept });
    errdefer gpa.free(h.startup);
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .name = "xpu-inkling2", .lanes = opened.streams, .context_window = @intCast(window), .context_fitted = true, .startup = h.startup, .prefill_step = prompt_rows, .logprobs = served.vtable.first_row != null, .structures = served.vtable.first_masked != null });
    if (o.vision) |v| {
        h.marker = .{opened.c.image_token};
        h.host.info_.vision = .{ .ctx = h, .prepare = prepare, .image_token = opened.c.image_token, .markers = &h.marker, .part_type = "image", .image_tokens = v.image_tokens, .max_images = v.max_images, .explain = run.vision_host.vision_image.problem };
    }
    h.cache = null;
    if (kept > 0) {
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = &h.b, .vtable = &snapshots }, .{ .lookahead = 0, .min_prompt = 512, .chunk = 1, .repeat_min = 256 }, @as(u64, kept) * h.b.snapBytes(0));
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
    }
    errdefer if (h.cache) |*store| store.deinit();
    std.log.info("xpu: inkling2 {d} stream slot(s), {d} kept prompt state(s) of {d} MiB", .{ opened.streams, kept, opened.pool.shape.slotBytes() >> 20 });
    h.host.memory = .{ .read = readMemory };
    h.host.explain = .{ .text = lane.explain };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

/// An open model with no card behind it: what `assemble` reads, and nothing for `Opened.deinit` to release.
fn stubModel(gpa: Allocator, c: run.config.Config, spare: u32) !*Opened {
    const o = try gpa.create(Opened);
    o.gpa = gpa;
    o.made = 0;
    o.stream_ok = false;
    o.tower = null;
    o.dspark_weights = null;
    o.dspark = null;
    o.c = c;
    o.ctx.gpu.props = .{};
    o.loaded.arena = 1 << 20;
    o.streams = 1;
    o.spare = spare;
    o.slots = 1 + spare + 1;
    var prec: [run.config.max_layers]run.plan.Precision = @splat(.nvfp4);
    const plan = try run.plan.build(&o.c.text, prec[0..o.c.text.layers]);
    o.pool.shape = try run.state.Shape.init(&o.c.text, &plan, 4096);
    return o;
}

fn assembleStub(gpa: Allocator, c: run.config.Config, spare: u32) !void {
    const model = try stubModel(std.testing.allocator, c, spare);
    errdefer std.testing.allocator.destroy(model); // a failed assemble leaves the model to its caller
    const made = try assemble(gpa, std.testing.io, .{ .dir = "", .model_type = "inkling2" }, model, 4096, 4096);
    made.close(made.ctx);
}

fn tinyConfig(arena: Allocator) !run.config.Config {
    var why: run.config.Why = .{};
    return try run.config.parse(arena, @import("inkling2_xpu").fixtures.tiny_mini, &why);
}

test "inkling2 host: every failed allocation of the lane host's construction releases what was made before it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try tinyConfig(arena.allocator());
    for ([_]u32{ 0, 1 }) |spare| try std.testing.checkAllAllocationFailures(std.testing.allocator, assembleStub, .{ c, spare });
}

/// The cache an open with `spare` kept slots gets: none at zero, else a budget of exactly the kept slots.
fn expectBudget(c: run.config.Config, spare: u32) !void {
    const model = try stubModel(std.testing.allocator, c, spare);
    errdefer std.testing.allocator.destroy(model);
    const made = try assemble(std.testing.allocator, std.testing.io, .{ .dir = "", .model_type = "inkling2" }, model, 4096, 4096);
    defer made.close(made.ctx);
    const h: *Host = @ptrCast(@alignCast(made.ctx));
    try std.testing.expectEqual(spare > 0, h.host.info_.prompt_cache);
    if (spare == 0) return try std.testing.expect(h.cache == null);
    // the scoring slot is not a kept state: the store holds up to `spare` states and evicts before asking more
    try std.testing.expectEqual(@as(u64, spare) * model.pool.shape.slotBytes(), h.cache.?.budget);
}

test "inkling2 host: the prompt cache budget is the spare slots, not the slots a stream does not take" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try tinyConfig(arena.allocator());
    try expectBudget(c, 0); // one stream and the scoring slot: nothing to keep, so no caching advertised
    try expectBudget(c, 1);
    try expectBudget(c, 3);
}
