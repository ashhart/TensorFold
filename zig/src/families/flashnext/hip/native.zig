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
/// Flash Next accepts a DFlash2 drafter via --drafter (single-rank, or rank 0 under tensor parallelism).
pub const takes_drafter = true;
/// Single-rank Flash Next accepts `kv=host` mapped host sparse KV after kernel probe admission.
pub const supports_kv_host = true;
/// Most MTP drafts `--mtp-drafts` may ask of the head.
pub const mtp_max_drafts = @import("facts.zig").mtp_max_drafts;
/// The checkpoints the plan admits: MLX affine (2- to 8-bit, g32/g64), split TFQ6, and ModelOpt NVFP4.
pub const formats: []const []const u8 = &.{ "mlx-q3g32", "mlx-q4g32", "mlx-q4g64", "mlx-q6g32", "mlx-q8g64", "tfq6", "modelopt-mixed", "exl3" };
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
    return admitWithKv(a, gpa, c, index_json, world, rank, window, room, tfq6_bytes, bf16_act, false, problem);
}

/// `admitWithTfq6` with explicit `host_kv`: sparse KV counts against host RAM when true.
pub fn admitWithKv(a: std.mem.Allocator, gpa: std.mem.Allocator, c: *const config.Config, index_json: []const u8, world: u32, rank: u32, window: u64, room: u64, tfq6_bytes: u64, bf16_act: bool, host_kv: bool, problem: *[]const u8) Refused!Verdict {
    return admitWithDraft(a, gpa, c, index_json, world, rank, window, room, tfq6_bytes, bf16_act, host_kv, false, problem);
}

/// `admitWithKv` with `full_draft_head`: charges rank 0's extra unsharded `lm_head` for TP `--drafter`.
pub fn admitWithDraft(a: std.mem.Allocator, gpa: std.mem.Allocator, c: *const config.Config, index_json: []const u8, world: u32, rank: u32, window: u64, room: u64, tfq6_bytes: u64, bf16_act: bool, host_kv: bool, full_draft_head: bool, problem: *[]const u8) Refused!Verdict {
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
    var layout = plan.Layout.fromInventory(inv, tfq6_bytes, c.quant_format);
    layout.full_draft_head = full_draft_head;
    const w = plan.weightsWith(c, spec, world, layout) catch |err| return refuse(a, problem, "--tp {d} does not split Flash Next's heads, experts and vocabulary evenly ({s})", .{ world, @errorName(err) });
    if (c.quant_format == .mlx and (world == 0 or c.heads % world != 0 or c.value_heads % world != 0 or
        ((c.heads / world) * c.head_dim) % spec.group != 0 or ((c.value_heads / world) * c.value_dim) % spec.group != 0))
        return refuse(a, problem, "--tp {d} splits Flash Next's output projection widths below group size {d}", .{ world, spec.group });
    const token = plan.tokenBytesForRank(c, world, rank, 2, inv.has_mtp) catch return refuse(a, problem, "Flash Next's layer types are unreadable", .{});
    if (token == 0) return refuse(a, problem, "Flash Next on HIP requires at least one sparse attention layer", .{});
    const stream = plan.streamBytes(c, world) catch return refuse(a, problem, "Flash Next's DeltaNet heads do not split over --tp {d}", .{world});
    if (host_kv) {
        const fits = @import("kv_host.zig").fitsVram(room, w.device(rank), scratch_bytes, stream);
        return .{ .spec = spec, .weights = w.device(rank), .host = w.host +| window *| token, .most = if (fits) window else 0, .fits = fits, .has_mtp = inv.has_mtp };
    }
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
    const card = cardCaps(gpa, io, dev) catch |err| return refuse(a, problem, "the native HIP engine cannot read the GPU's memory ({s})", .{@errorName(err)});
    const bytes = card.room;
    const host_kv = dev.policy.kv == .host;
    const full_draft_head = o.rank == 0 and o.world > 1 and o.drafter != null;
    if (c.quant_format == .exl3) return checkExl3(a, &c, text, o, bytes, host_kv, full_draft_head, problem);
    const has_tfq6 = tfq6_pack.marked(io, dir) catch |err| return refuse(a, problem, "cannot inspect {s} for TFQ6 sidecars ({s})", .{ dir, @errorName(err) });
    const tfq6_bytes: u64 = if (has_tfq6) tfq6_pack.shardBytes(a, io, dir, &c) catch |err| return refuse(a, problem, "invalid Flash Next TFQ6 sidecar in {s} ({s})", .{ dir, @errorName(err) }) else 0;
    const v = admitWithDraft(a, gpa, &c, text, o.world, o.rank, o.window, bytes, tfq6_bytes, card.bf16, host_kv, full_draft_head, problem) catch |err| return err;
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

/// An EXL3 checkpoint's admission (exl3_admit.zig): ranks, names, per-rank bytes and one stream in `room`.
fn checkExl3(a: std.mem.Allocator, c: *const config.Config, text: []const u8, o: anytype, room: u64, host_kv: bool, full_draft_head: bool, problem: *[]const u8) Refused!void {
    const enabled = @import("sys").environment.read(bool, "TF_FLASHNEXT_HIP_EXL3", false) catch
        return refuse(a, problem, "TF_FLASHNEXT_HIP_EXL3 must be 0 or 1", .{});
    if (!enabled) return refuse(a, problem, "Flash Next EXL3 on HIP is unqualified; explicit TF_FLASHNEXT_HIP_EXL3=1 is required for checkpoint validation of FP16 expert activation arithmetic", .{});
    var missing: []const u8 = "";
    const v = @import("exl3_admit.zig").admitRankWith(a, c, text, o.world, o.rank, o.window, room, scratch_bytes, host_kv, full_draft_head, &missing) catch |err| return switch (err) {
        error.UnevenSplit => refuse(a, problem, "--tp {d} does not split Flash Next EXL3's heads, experts, vocabulary and 128-wide blocks evenly", .{o.world}),
        error.MissingExl3Tensor => refuse(a, problem, "the EXL3 checkpoint's index lacks {s}", .{missing}),
        error.UnsupportedExl3Mtp => refuse(a, problem, "Flash Next EXL3 on HIP supports a single sparse-attention MTP layer", .{}),
        else => refuse(a, problem, "the EXL3 checkpoint's index is unreadable ({s})", .{@errorName(err)}),
    };
    if (!v.fits) return refuse(
        a,
        problem,
        "Flash Next EXL3 on {d} rank(s) holds {d:.2} GiB of weights a rank ({d:.1} GiB of n-gram tables in host memory) " ++
            "and {d:.1} GiB of scratch, of the {d:.2} GiB this card grants: a {d}-token window does not fit (at most {d}); lower --context",
        .{ o.world, gibs(v.weights), gibs(v.host), gibs(scratch_bytes), gibs(room), o.window, v.most },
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
        .full_draft_head = o.rank == 0 and o.world > 1 and o.drafter != null,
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
        error.MappedHostProbeFailed => steps.refuseAll(a, problem, "{s}", .{hip.mapped_host.kv_host_refusal}),
        else => steps.refuseAll(
            a,
            problem,
            "the native HIP engine cannot load Flash Next from {s} ({s})",
            .{ dir, @errorName(err) },
        ),
    };
    errdefer e.deinit();
    const d: ?*Draft = if (o.rank == 0) if (o.drafter) |dir_d| openDraft(gpa, io, e, dir_d, o.streams) catch |err| return steps.refuseAll(
        a,
        problem,
        "the native HIP engine cannot load the drafter {s} ({s})",
        .{ dir_d, @errorName(err) },
    ) else null else null;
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
    const narrowed = if (p.e.narrowed) |n| std.fmt.bufPrint(&why, " ({d}-row chunks would admit fewer of the streams asked for)", .{n}) catch "" else "";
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

/// The HIP backend's flag refusal for Flash Next, run on every rank before it reads the checkpoint or opens a device.
pub fn refusal(o: anytype) ?[]const u8 {
    _ = o;
    if (@import("../head_mxfp8.zig").refusal(@import("../head_mxfp8.zig").enabled())) |why| return why;
    return @import("../mtp_weights.zig").refusal("HIP", @import("../mtp_weights.zig").format());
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
    const credited: u64 = if (p.draft) |x| x.pool.items.len * x.streamBytes() else 0;
    @import("kv_pages.zig").open(p.e, streams, p.per, credited) catch |err| return steps.refuseAll(
        a,
        problem,
        "the native HIP engine cannot make the KV page pool ({s})",
        .{@errorName(err)},
    );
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
    if (dev.group) |g| own.fx.withLink(g.link());
    if (own.draft) |d| {
        costs_mod.measureWith(gpa, own.e, streams, if (dev.group) |g| g.link() else null, &own.costs) catch |err| {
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
