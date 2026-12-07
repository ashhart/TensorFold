//! Flash Next for the native server on HIP: the checkpoint and its rank's bytes admitted before anything loads.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const config = @import("../config.zig");
const index = @import("../index.zig");
const plan = @import("plan.zig");
const Spec = @import("../spec.zig").Spec;
const Engine = @import("engine.zig").Engine;
const cache = @import("cache.zig");
const costs_mod = @import("costs.zig");
const facts_mod = @import("facts.zig");
const lanes_mod = @import("lanes.zig");
const lanes_taps = @import("lanes_taps.zig");
const worker = @import("worker.zig");
const tfq6_pack = @import("tfq6_pack.zig");

const Draft = serve.draft.Draft;

pub const model_type = "qwen4_exp";
/// Single-rank Flash Next accepts a DFlash2 drafter via --drafter.
pub const takes_drafter = true;
/// Most MTP drafts `--mtp-drafts` may ask of the head.
pub const mtp_max_drafts = @import("facts.zig").mtp_max_drafts;
/// The checkpoints the plan admits: MLX affine (2- to 8-bit, g32/g64), split TFQ6, and ModelOpt NVFP4.
pub const formats: []const []const u8 = &.{ "mlx-q3g32", "mlx-q4g32", "mlx-q4g64", "mlx-q6g32", "mlx-q8g64", "tfq6", "modelopt-mixed" };
/// Positions a stream holds when neither --context nor the checkpoint's config names a window.
pub const default_context: i64 = 32768;
/// The engine cuts prompts itself.
pub const prefill_step: u32 = 0;
/// Flash Next's MTP floor on one RDNA 3.5 GPU serving alone, unless `--mtp-confidence` says otherwise.
pub const mtp_confidence_rdna3_5: f64 = 0.8;
/// Device bytes a rank keeps for the forward's scratch until the engine counts its own.
pub const scratch_bytes: u64 = 2 << 30;

/// What the native server drives, as the other HIP families hand it over.
pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    streams: usize,
    startup: []const u8,
    offer: serve.Offer = .{},
    /// The DFlash2 drafter --drafter loaded, its taps already filling the streams' rings (null: none).
    drafter: ?lanes.drafter.Drafter = null,
};

pub const Refused = error{Refused};

fn refuse(a: std.mem.Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) Refused {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}

fn gibs(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

/// The checkpoint's verdict: its format and tensors, and whether a rank's share and one stream fit `room`.
pub const Verdict = struct {
    spec: Spec,
    weights: u64,
    host: u64,
    /// The longest window one stream may hold beside the weights and scratch.
    most: u64,
    fits: bool,
    has_mtp: bool = false,
};

/// Whether quantized matrices (and when `check_ple_table`, PLE table rows) divide cleanly by `group`.
fn groupFits(c: *const config.Config, group: usize, check_ple_table: bool) bool {
    for ([_]usize{ c.hidden, c.hc_lowrank, c.expert_width, c.shared_width }) |width| {
        if (width % group != 0) return false;
    }
    if (c.ple_count > 0) {
        const heads = c.ngramHeadCount() catch return false;
        if (c.ple_dim % group != 0 or c.ple_dim % heads != 0) return false;
        if (check_ple_table and (c.ple_dim / heads) % group != 0) return false;
    }
    return true;
}

/// Admits `c` with the index text `index_json` on rank `rank` of `world` at `window` positions in `room` bytes.
pub fn admit(a: std.mem.Allocator, gpa: std.mem.Allocator, c: *const config.Config, index_json: []const u8, world: u32, rank: u32, window: u64, room: u64, problem: *[]const u8) Refused!Verdict {
    return admitWithTfq6(a, gpa, c, index_json, world, rank, window, room, 0, true, problem);
}

/// `admit`, accepting split `.tffp6` MoE sidecars when `tfq6_bytes > 0` (single-rank, BF16 activations).
pub fn admitWithTfq6(a: std.mem.Allocator, gpa: std.mem.Allocator, c: *const config.Config, index_json: []const u8, world: u32, rank: u32, window: u64, room: u64, tfq6_bytes: u64, bf16_act: bool, problem: *[]const u8) Refused!Verdict {
    const spec = c.global_affine;
    const is_tfq6 = tfq6_bytes > 0;
    if (is_tfq6 and (world != 1 or c.quant_format != .mlx)) return refuse(a, problem, "Flash Next TFQ6 on HIP supports single-rank MLX checkpoints (--tp 1); requested --tp {d}", .{world});
    if ((is_tfq6 or c.quant_format == .modelopt_nvfp4) and !bf16_act) return refuse(a, problem, "Flash Next TFQ6/NVFP4 on HIP requires BF16 activations; this GPU uses FP16", .{});
    if (c.ple_count != 1) return refuse(a, problem, "Flash Next on HIP expects 1 PLE layer; this checkpoint declares {d}", .{c.ple_count});
    const max_experts: usize = if (is_tfq6 or c.quant_format == .modelopt_nvfp4) 1023 else 1024;
    if (c.experts == 0 or c.experts > max_experts or c.topk == 0 or c.topk > 31)
        return refuse(a, problem, "Flash Next on HIP supports 1..{d} experts and top-k 1..31; got {d}/{d}", .{ max_experts, c.experts, c.topk });
    if (c.quant_format == .mlx) {
        if (spec.group != 32 and spec.group != 64) return refuse(a, problem, "Flash Next on HIP reads group-32 or group-64 MLX affine checkpoints; this one has groups of {d}", .{spec.group});
    } else if (!plan.nvfp4Fits(c, world)) return refuse(a, problem, "Flash Next NVFP4 matrix widths or --tp {d} do not satisfy HIP dense/NVFP4 alignment", .{world});
    const inv = (if (is_tfq6) index.admitHipTfq6(gpa, index_json, c) else index.admitHip(gpa, index_json, c)) catch |err| return refuse(a, problem, "the checkpoint's index lacks a Flash Next tensor ({s})", .{@errorName(err)});
    if (c.quant_format == .mlx and !groupFits(c, spec.group, !(inv.bf16_ple or inv.fp8_ple)))
        return refuse(a, problem, "Flash Next's matrix or PLE row widths are not divisible by group size {d}", .{spec.group});
    if (!is_tfq6 and (c.quant_format == .modelopt_nvfp4) != (inv.expert_layout == .per_expert_nvfp4))
        return refuse(a, problem, "checkpoint quantization config and routed expert tensor layout disagree", .{});
    if (inv.has_mtp and (c.mtp.layers != 1 or c.mtp.kinds[0] != .sparse_attention))
        return refuse(a, problem, "Flash Next on HIP supports a single sparse-attention MTP layer", .{});
    const w = plan.weightsWith(c, spec, world, plan.Layout.fromInventory(inv, tfq6_bytes, c.quant_format)) catch |err| return refuse(a, problem, "--tp {d} does not split Flash Next's heads, experts and vocabulary evenly ({s})", .{ world, @errorName(err) });
    if (c.quant_format == .mlx and (world == 0 or c.heads % world != 0 or c.value_heads % world != 0 or
        ((c.heads / world) * c.head_dim) % spec.group != 0 or ((c.value_heads / world) * c.value_dim) % spec.group != 0))
        return refuse(a, problem, "--tp {d} splits Flash Next's output projection widths below group size {d}", .{ world, spec.group });
    const token = plan.tokenBytesForRank(c, world, rank, 2, inv.has_mtp) catch return refuse(a, problem, "Flash Next's layer types are unreadable", .{});
    if (token == 0) return refuse(a, problem, "Flash Next on HIP requires at least one sparse attention layer", .{});
    const stream = plan.streamBytes(c, world) catch return refuse(a, problem, "Flash Next's DeltaNet heads do not split over --tp {d}", .{world});
    const most = plan.Fit.window(room, w.device(rank), scratch_bytes, token, stream);
    return .{ .spec = spec, .weights = w.device(rank), .host = w.host, .most = most, .fits = most >= window, .has_mtp = inv.has_mtp };
}

fn readIndex(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![]u8 {
    const path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26));
}

/// The bytes and activation support this rank's card grants a plan.
fn cardCaps(gpa: std.mem.Allocator, io: std.Io, dev: hip.Device) !struct { room: u64, bf16: bool } {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, dev.index);
    defer ctx.deinit();
    const caps = try hip.Device.kernelCaps(&r, dev.index);
    const pool = try hip.admission.budget(gpa, io, ctx);
    return .{ .room = pool.room(hip.usage(false).device), .bf16 = caps.act != .f16 };
}

/// Admission before anything loads: the format, the tensors and whether the rank's share and one stream fit.
fn check(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    problem: *[]const u8,
) Refused!void {
    var c = config.Config.readHip(gpa, io, dir) catch |err| return refuse(a, problem, "{s} is not a Flash Next checkpoint the HIP engine reads ({s})", .{ dir, @errorName(err) });
    defer c.deinit();
    const text = readIndex(a, io, dir) catch |err| return refuse(a, problem, "cannot read {s}/model.safetensors.index.json ({s})", .{ dir, @errorName(err) });
    const has_tfq6 = tfq6_pack.marked(io, dir) catch |err| return refuse(a, problem, "cannot inspect {s} for TFQ6 sidecars ({s})", .{ dir, @errorName(err) });
    const tfq6_bytes: u64 = if (has_tfq6) tfq6_pack.shardBytes(a, io, dir, &c) catch |err| return refuse(a, problem, "invalid Flash Next TFQ6 sidecar in {s} ({s})", .{ dir, @errorName(err) }) else 0;
    const card = cardCaps(gpa, io, dev) catch |err| return refuse(a, problem, "the native HIP engine cannot read the GPU's memory ({s})", .{@errorName(err)});
    const bytes = card.room;
    const v = admitWithTfq6(a, gpa, &c, text, o.world, o.rank, o.window, bytes, tfq6_bytes, card.bf16, problem) catch |err| return err;
    if (!v.fits) return refuse(
        a,
        problem,
        "Flash Next {d}-bit on {d} rank(s) holds {d:.2} GiB of weights a rank " ++
            "({d:.1} GiB of n-gram tables in host memory) and {d:.1} GiB of scratch, " ++
            "of the {d:.2} GiB this card grants: a {d}-token window does not fit (at most {d}); " ++
            "lower --context, add ranks (--tp), or use a lower-bit checkpoint",
        .{ v.spec.bits, o.world, gibs(v.weights), gibs(v.host), gibs(scratch_bytes), gibs(bytes), o.window, v.most },
    );
}

/// The positions a stream holds: the window and a verify's rows past it, on 64.
fn capacity(window: usize) usize {
    return std.mem.alignForward(usize, window + cache.max_window + 1, 64);
}

fn engineOf(
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    steps: *hip.Startup,
) !*Engine {
    return Engine.load(gpa, io, dir, .{
        .device = dev.index,
        .rank = o.rank,
        .world = o.world,
        .group = dev.group,
        .startup = steps,
        .policy = dev.policy,
        .capacity = capacity(o.window),
        .chunk = @max(dev.policy.prefill_step, dev.policy.fill_rows),
        .fallback = if (dev.fallback_step) |s| @max(s, dev.policy.fill_rows) else null,
        .want = @max(o.streams, 1),
    });
}

/// The DFlash2 drafter in `dir` on `e`, its taps set before stream sizing, frames of up to `streams`.
fn openDraft(gpa: std.mem.Allocator, io: std.Io, e: *Engine, dir: []const u8, streams: usize) !*Draft {
    const c = try serve.draft_config.Config.read(gpa, io, dir, serve.draft_config.Target.of(e.weights.model.dims));
    try lanes_taps.setTaps(e, c.tapLayers());
    errdefer lanes_taps.setTaps(e, &.{}) catch {};
    return Draft.init(gpa, io, lanes_taps.draftTarget(e), dir, @min(@max(streams, 1), serve.draft.max_streams));
}

/// One rank's engine at the window every rank took, and the streams every rank's memory holds.
const Prepared = struct { e: *Engine, window: usize, fit: usize, per: usize, room: u64, shared: bool = false, draft: ?*Draft = null };

/// Every rank, in steps over the link: rank 0's window, this rank's admission and engine, then the streams that fit.
fn prepare(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    steps: *hip.Startup,
    problem: *[]const u8,
) (Refused || std.mem.Allocator.Error)!Prepared {
    // every rank sizes its caches for rank 0's window: the windows rank 0 sends fit them
    var mine = o;
    mine.window = @intCast((try steps.together(a, .{ o.window, 0 }, .first, problem))[0]);
    check(a, gpa, io, dev, dir, mine, problem) catch |err| {
        steps.refuse(problem.*);
        return err;
    };
    _ = try steps.together(a, .{ 0, 0 }, .first, problem);
    const e = engineOf(gpa, io, dev, dir, mine, steps) catch |err| return switch (err) {
        error.PeerRefused, error.LinkFailed => steps.stoppedBy(a, problem),
        else => steps.refuseAll(
            a,
            problem,
            "the native HIP engine cannot load Flash Next from {s} ({s})",
            .{ dir, @errorName(err) },
        ),
    };
    errdefer e.deinit();
    const d: ?*Draft = if (o.drafter) |dir_d| openDraft(gpa, io, e, dir_d, o.streams) catch |err| return steps.refuseAll(
        a,
        problem,
        "the native HIP engine cannot load the drafter {s} ({s})",
        .{ dir_d, @errorName(err) },
    ) else null;
    errdefer if (d) |x| x.deinit();
    // the streams the memory left after the weights, drafter and scratch holds at the window
    const pool = hip.admission.budget(gpa, io, e.ctx) catch |err| return steps.refuseAll(
        a,
        problem,
        "the native HIP engine cannot read the GPU's memory ({s})",
        .{@errorName(err)},
    );
    const room = pool.room(hip.usage(false).device);
    const per = e.streamBytes(capacity(mine.window)) + if (d) |x| x.streamBytes() else 0;
    // the least over the ranks: a follower takes a stream's caches when rank 0 begins it
    const fit: usize = @intCast((try steps.together(a, .{ room / per, 0 }, .least, problem))[0]);
    // every rank holds the same least, so every rank refuses here alike
    if (fit == 0) return refuse(
        a,
        problem,
        "one stream at a {d}-token window takes {d:.2} GiB and {d:.2} GiB is left after the weights; " ++
            "lower --context or add ranks (--tp)",
        .{ mine.window, gibs(per), gibs(room) },
    );
    const shared = hip.admission.sharesHost(gpa, io, e.ctx);
    return .{ .e = e, .window = mine.window, .fit = fit, .per = per, .room = room, .shared = shared, .draft = d };
}

const Owned = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    fx: *lanes_mod.Fx,
    startup: []const u8,
    draft: ?*Draft = null,
    costs: costs_mod.Costs = .{},

    fn release(p: *anyopaque) void {
        const own: *Owned = @ptrCast(@alignCast(p));
        const e = own.e;
        own.free();
        e.deinit();
    }

    /// Everything but the engine.
    fn free(own: *Owned) void {
        own.fx.deinit();
        if (own.draft) |d| d.deinit();
        own.gpa.free(own.startup);
        own.gpa.destroy(own);
    }
};

/// The prompt cache's bytes: the flag's, else 16 GiB; on shared pages no more than the room the streams leave.
fn promptCacheBytes(flag: ?f64, shared: bool, room: u64, streams: u64) u64 {
    if (flag) |g| return @intFromFloat(g * (1 << 30));
    const most: u64 = 16 << 30;
    return if (shared) @min(most, room -| streams) else most;
}

test promptCacheBytes {
    const g: u64 = 1 << 30;
    // a card: host RAM is apart
    try std.testing.expectEqual(@as(u64, 16 * g), promptCacheBytes(null, false, 20 * g, 16 * g));
    // shared: what the streams leave
    try std.testing.expectEqual(@as(u64, 4 * g), promptCacheBytes(null, true, 20 * g, 16 * g));
    // shared, roomy: the default
    try std.testing.expectEqual(@as(u64, 16 * g), promptCacheBytes(null, true, 40 * g, 8 * g));
    // nothing left: no cache
    try std.testing.expectEqual(@as(u64, 0), promptCacheBytes(null, true, 16 * g, 16 * g));
    // the flag wins
    try std.testing.expectEqual(@as(u64, 12 * g), promptCacheBytes(12.0, true, 16 * g, 16 * g));
}

/// Rank 0's lanes over `p.e` for `streams` streams, with the server's startup line.
fn lanesOf(gpa: std.mem.Allocator, dev: hip.Device, o: anytype, p: Prepared, streams: usize) !*Owned {
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    const fx = try lanes_mod.Fx.init(gpa, p.e, streams);
    errdefer fx.deinit();
    // the first stream's caches at load: a first prompt otherwise waits on allocating and clearing them
    try p.e.makeFirstSlot();
    if (p.draft) |d| try d.reserve(streams);
    // kept prompt states live in host memory: --prompt-cache-gib, else 16 GiB (on shared pages, what the streams leave)
    fx.keepPrompts(promptCacheBytes(o.cache_gib, p.shared, p.room, p.per * streams));
    var why: [96]u8 = undefined;
    const narrowed = if (p.e.narrowed) |n|
        std.fmt.bufPrint(&why, " ({d}-row chunks would admit fewer of the streams asked for)", .{n}) catch ""
    else
        "";
    const startup = try std.fmt.allocPrint(
        gpa,
        "HIP {s} device {d}, rank {d} of {d}: Flash Next, {d:.2} GiB on the device{s}, " ++
            "{d} stream{s} of {d} positions, {d:.2} GiB each; prompts in {d}-row chunks{s}",
        .{
            hip.kernels.arch,
            dev.index,
            o.rank,
            o.world,
            gibs(hip.usage(false).device),
            if (p.draft != null) " with its DFlash2 drafter" else "",
            streams,
            if (streams == 1) "" else "s",
            capacity(p.window),
            gibs(p.per),
            p.e.o.chunk,
            narrowed,
        },
    );
    own.* = .{ .gpa = gpa, .e = p.e, .fx = fx, .startup = startup, .draft = p.draft };
    return own;
}

/// The engine for `dir` on `dev`; under tensor parallelism this is rank 0, which serves.
pub fn open(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    problem: *[]const u8,
) anyerror!Loaded {
    var steps: hip.Startup = .{ .link = if (dev.group) |g| g.link() else null };
    const p = try prepare(a, gpa, io, dev, dir, o, &steps, problem);
    errdefer p.e.deinit();
    var draft_owned = true;
    errdefer if (draft_owned) if (p.draft) |d| d.deinit();
    if (p.fit < o.streams and o.fixed) return steps.refuseAll(
        a,
        problem,
        "--parallel {d} needs {d:.2} GiB at a {d}-token window and {d:.2} GiB is left: " ++
            "serve --parallel {d}, or lower --context",
        .{ o.streams, gibs(p.per * o.streams), p.window, gibs(p.room), p.fit },
    );
    const streams = @min(p.fit, @max(o.streams, 1));
    const own = lanesOf(gpa, dev, o, p, streams) catch |err| return steps.refuseAll(
        a,
        problem,
        "the native HIP engine cannot start Flash Next's lanes ({s})",
        .{@errorName(err)},
    );
    draft_owned = false;
    errdefer own.free();
    // rank 0 serves only once every follower is ready behind it
    _ = try steps.together(a, .{ 0, 0 }, .first, problem);
    if (dev.group) |g| own.fx.withLink(g.link()) else if (own.draft) |d| {
        costs_mod.measure(gpa, own.e, streams, &own.costs) catch |err| {
            std.log.warn("lane costs not timed: {s}", .{@errorName(err)});
            own.costs = .{};
        };
        for (own.costs.window[0..own.costs.windows]) |c| d.setCost(c.width, c.ms);
    }
    var facts = own.fx.facts();
    facts_mod.applyCosts(&facts, &own.costs);
    return .{
        .backend = own.fx.backend(),
        .facts = facts,
        .rows = cache.max_window,
        .ctx = own,
        .deinit = Owned.release,
        .streams = streams,
        .startup = own.startup,
        .offer = .{ .cache = own.fx.promptCache() },
        .drafter = if (own.draft) |d| d.drafter() else null,
    };
}

/// A rank above 0: holds its share of the model and runs rank 0's steps until rank 0 stops.
pub fn follow(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: anytype,
    problem: *[]const u8,
) anyerror!void {
    var steps: hip.Startup = .{ .link = dev.group.?.link() };
    const p = try prepare(a, gpa, io, dev, dir, o, &steps, problem);
    defer p.e.deinit();
    _ = try steps.together(a, .{ 0, 0 }, .first, problem);
    try worker.follow(gpa, p.e, dev.group.?.link());
}

const gib: u64 = 1 << 30;

fn fixture(bits: u8) !config.Config {
    var buf: [16]u8 = undefined;
    const text = try std.mem.replaceOwned(u8, std.testing.allocator, @embedFile("../fixtures/config.json"), "\"bits\": 6", try std.fmt.bufPrint(&buf, "\"bits\": {d}", .{bits}));
    defer std.testing.allocator.free(text);
    return config.parse(std.testing.allocator, text);
}

test "admission: the 4-bit checkpoint on four V620s takes the model's window, on one it is refused with a reason" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture(4);
    defer c.deinit();
    const idx = @embedFile("../fixtures/index.json");
    var problem: []const u8 = "";
    const four = try admit(a, std.testing.allocator, &c, idx, 4, 0, 262144, 28 * gib, &problem);
    try std.testing.expect(four.fits and four.most >= 262144);
    const one = try admit(a, std.testing.allocator, &c, idx, 1, 0, 4096, 28 * gib, &problem);
    try std.testing.expect(!one.fits and one.most == 0);
    try std.testing.expectError(error.Refused, admit(a, std.testing.allocator, &c, idx, 3, 0, 4096, 28 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 3") != null);
    try std.testing.expectError(error.Refused, admit(a, std.testing.allocator, &c, "{\"weight_map\": {\"x\": \"a.safetensors\"}}", 4, 0, 4096, 28 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "lacks") != null);
}

test "admission: on two W7800s the 3-bit checkpoint takes the model's window and the 4-bit one a shorter window" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const idx = @embedFile("../fixtures/index.json");
    var problem: []const u8 = "";
    var q3 = try fixture(3);
    defer q3.deinit();
    var q4 = try fixture(4);
    defer q4.deinit();
    const three = try admit(a, std.testing.allocator, &q3, idx, 2, 0, 262144, 43 * gib, &problem);
    const four = try admit(a, std.testing.allocator, &q4, idx, 2, 0, 262144, 43 * gib, &problem);
    try std.testing.expect(three.fits);
    try std.testing.expect(!four.fits and four.most >= 65536);
    try std.testing.expect(four.weights > three.weights and four.host > three.host);
}

const cfg_35b_nested =
    \\{
    \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
    \\  "eos_token_id": [248046, 248044],
    \\  "model_type": "qwen4_moe",
    \\  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    \\  "text_config": {
    \\    "eos_token_id": 248044,
    \\    "hc_count": 4,
    \\    "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8, "hidden_size": 2048,
    \\    "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
    \\    "indexer_kv_heads": 1, "indexer_n_heads": 4,
    \\    "layer_types": [
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention",
    \\      "linear_attention","linear_attention","linear_attention","full_attention"
    \\    ],
    \\    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    \\    "linear_num_value_heads": 32, "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
    \\    "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
    \\    "mtp": {"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null,
    \\      "num_hidden_layers": 1, "rope_theta": 10000000},
    \\    "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false, "ngram_size": 3,
    \\    "ngram_vocab_size_base": 10000000, "num_attention_heads": 16, "num_experts": 256,
    \\    "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2,
    \\    "output_gate_type": "sigmoid", "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4,
    \\    "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
    \\    "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
    \\      "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
    \\    "shared_expert_intermediate_size": 512, "split_ngram_parts": 128, "vocab_size": 248320
    \\  }
    \\}
;

/// Builds a 40-layer Qwen4-35B-A3B MLX 4-bit weight_map matching the published checkpoint layout.
fn build35bIndex(a: std.mem.Allocator, ngram_count: usize, extra_key: ?[]const u8, all_linear: bool) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    const sh = "model-00001-of-00007.safetensors";
    const put = struct {
        fn part(b: *std.ArrayList(u8), al: std.mem.Allocator, k: []const u8) !void {
            const sep: []const u8 = if (b.items[b.items.len - 1] == '{') "" else ",";
            try b.print(al, "{s}\"{s}\":\"{s}\"", .{ sep, k, sh });
        }
        fn mat(b: *std.ArrayList(u8), al: std.mem.Allocator, stem: []const u8) !void {
            for ([_][]const u8{ "weight", "scales", "biases" }) |s| {
                const sep: []const u8 = if (b.items[b.items.len - 1] == '{') "" else ",";
                try b.print(al, "{s}\"{s}.{s}\":\"{s}\"", .{ sep, stem, s, sh });
            }
        }
    };
    try out.appendSlice(a, "{\"metadata\":{\"total_size\":1},\"weight_map\":{");
    try put.mat(&out, a, "model.embed_tokens");
    try put.mat(&out, a, "lm_head");
    try put.part(&out, a, "model.hyper_connection_mixer.hc_norm.weight");
    try put.mat(&out, a, "model.hyper_connection_mixer.input_mix_weight_down");
    try put.mat(&out, a, "model.hyper_connection_mixer.input_mix_weight_up");
    try put.part(&out, a, "vision_tower.pos_embed.weight");
    var buf: [192]u8 = undefined;
    for (0..40) |i| {
        for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }) |hc| {
            try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}.hc_norm.weight", .{ i, hc }));
            try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}.input_mix_weight_down", .{ i, hc }));
            try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}.input_mix_weight_up", .{ i, hc }));
        }
        try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.gate.weight", .{i}));
        for ([_][]const u8{
            "mlp.shared_expert_gate",      "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj", "mlp.switch_mlp.gate_proj",    "mlp.switch_mlp.up_proj",
            "mlp.switch_mlp.down_proj",
        }) |s| try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}", .{ i, s }));
        if (all_linear or i % 4 != 3) {
            for ([_][]const u8{ "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj" }) |s|
                try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.{s}", .{ i, s }));
            for ([_][]const u8{ "A_log", "dt_bias", "conv1d.weight", "norm.weight" }) |s|
                try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.{s}", .{ i, s }));
        } else {
            for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj" }) |s|
                try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}", .{ i, s }));
            for ([_][]const u8{ "q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight" }) |s|
                try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}", .{ i, s }));
        }
        if (i == 1) {
            for ([_][]const u8{ "conv1d.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight" }) |s|
                try put.part(&out, a, try std.fmt.bufPrint(&buf, "model.layers.1.ple.{s}", .{s}));
            for ([_][]const u8{ "key_proj", "value_proj" }) |s|
                try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.1.ple.{s}", .{s}));
            for (0..ngram_count) |h|
                try put.mat(&out, a, try std.fmt.bufPrint(&buf, "model.layers.1.ple.ple_embedding.ngram_embedding.{d}", .{h}));
        }
    }
    if (extra_key) |k| try put.part(&out, a, k);
    try out.appendSlice(a, "}}");
    return out.toOwnedSlice(a);
}

test "admission: nested 35B mlx-q4g64 fixture is admitted on one GPU; bad layouts refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gpa = std.testing.allocator;
    var c35 = try config.parse(gpa, cfg_35b_nested);
    defer c35.deinit();
    try std.testing.expectEqual(@as(usize, 1), c35.mtp.layers);
    const idx35 = try build35bIndex(a, 16, null, false);
    var problem: []const u8 = "";
    const ok = try admit(a, gpa, &c35, idx35, 1, 0, 32768, 48 * gib, &problem);
    try std.testing.expectEqual(@as(u8, 4), ok.spec.bits);
    try std.testing.expectEqual(@as(usize, 64), ok.spec.group);
    try std.testing.expect(!ok.has_mtp);
    try std.testing.expectEqual(@as(u64, 160_003_086 * 72), ok.host);
    try std.testing.expect(ok.fits and ok.most >= 32768);
    // partial MTP (only mtp.fc_embedding.weight), missing embed_tokens, and bad n-gram counts are refused
    const partial_mtp = try build35bIndex(a, 16, "mtp.fc_embedding.weight", false);
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35, partial_mtp, 1, 0, 32768, 48 * gib, &problem));
    const missing_embed = try std.mem.replaceOwned(u8, a, idx35, "\"model.embed_tokens.weight\"", "\"other.weight\"");
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35, missing_embed, 1, 0, 32768, 48 * gib, &problem));
    try std.testing.expectError(error.MissingFlashTensor, index.admit(gpa, idx35, &c35));
    try std.testing.expectError(error.MissingFlashTensor, index.admitHip(gpa, try build35bIndex(a, 15, null, false), &c35));
    try std.testing.expectError(error.MissingFlashTensor, index.admitHip(gpa, try build35bIndex(a, 17, null, false), &c35));
    const mixed_ngram = try build35bIndex(a, 16, "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", false);
    try std.testing.expectError(error.MissingFlashTensor, index.admitHip(gpa, mixed_ngram, &c35));
    // multiple PLE layers and all-linear schedules without sparse attention are refused cleanly
    var c35_two_ple = try config.parse(gpa, try std.mem.replaceOwned(u8, a, cfg_35b_nested, "\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [2, 3]"));
    defer c35_two_ple.deinit();
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35_two_ple, idx35, 1, 0, 4096, 48 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "PLE") != null);
    var c35_linear = try config.parse(gpa, try std.mem.replaceOwned(u8, a, cfg_35b_nested, "full_attention", "linear_attention"));
    defer c35_linear.deinit();
    const idx35_lin = try build35bIndex(a, 16, null, true);
    try std.testing.expectEqual(@as(u64, 0), plan.Fit.window(48 * gib, 1 * gib, 0, 0, 0));
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35_linear, idx35_lin, 1, 0, 4096, 48 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "sparse") != null);
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35, idx35, 12, 0, 4096, 48 * gib, &problem));
    // 125B with group=64 fails because ple_dim / 16 = 160 is not divisible by 64
    const g64_125 = try std.mem.replaceOwned(u8, gpa, @embedFile("../fixtures/config.json"), "\"group_size\": 32", "\"group_size\": 64");
    defer gpa.free(g64_125);
    var c125_64 = try config.parse(gpa, g64_125);
    defer c125_64.deinit();
    try std.testing.expectError(error.Refused, admit(a, gpa, &c125_64, @embedFile("../fixtures/index.json"), 4, 0, 4096, 48 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "divisible") != null);
    // group=128 is refused outright
    const g128_35 = try std.mem.replaceOwned(u8, gpa, cfg_35b_nested, "\"group_size\": 64", "\"group_size\": 128");
    defer gpa.free(g128_35);
    var c35_128 = try config.parse(gpa, g128_35);
    defer c35_128.deinit();
    try std.testing.expectError(error.Refused, admit(a, gpa, &c35_128, idx35, 1, 0, 4096, 48 * gib, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "128") != null);
    // TFQ6 refuses multi-rank (--tp > 1) and FP16-activation GPUs, and admits raw BF16 PLE on non-group-aligned widths
    try std.testing.expectError(error.Refused, admitWithTfq6(a, gpa, &c35, idx35, 2, 0, 4096, 48 * gib, 16 * gib, true, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 1") != null);
    try std.testing.expectError(error.Refused, admitWithTfq6(a, gpa, &c35, idx35, 1, 0, 4096, 48 * gib, 16 * gib, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "BF16") != null);
    // Strip MLX scales/biases from 125B fixture PLE shards to test raw BF16 PLE with group=64 (160 cols/head)
    var raw_125: []const u8 = @embedFile("../fixtures/index.json");
    for (0..c125_64.ngram_shards) |s| {
        var ps: [48]u8 = undefined;
        var rs: [32]u8 = undefined;
        var pb: [48]u8 = undefined;
        var rb: [32]u8 = undefined;
        const t1 = try std.mem.replaceOwned(u8, a, raw_125, try std.fmt.bufPrint(&ps, "ngram_embedding.shard_{d}.scales", .{s}), try std.fmt.bufPrint(&rs, "ngram_other.s_{d}", .{s}));
        raw_125 = try std.mem.replaceOwned(u8, a, t1, try std.fmt.bufPrint(&pb, "ngram_embedding.shard_{d}.biases", .{s}), try std.fmt.bufPrint(&rb, "ngram_other.b_{d}", .{s}));
    }
    const v125 = try admitWithTfq6(a, gpa, &c125_64, raw_125, 1, 0, 4096, 96 * gib, 40 * gib, true, &problem);
    try std.testing.expect(v125.fits and !v125.has_mtp);
    // Raw BF16 PLE still requires ple_dim % group == 0 for quantized key_proj/value_proj
    c125_64.ple_dim = 2064;
    try std.testing.expectError(error.Refused, admitWithTfq6(a, gpa, &c125_64, raw_125, 1, 0, 4096, 96 * gib, 40 * gib, true, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "divisible") != null);
}
