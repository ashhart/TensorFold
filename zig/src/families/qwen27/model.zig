//! A native text model keeps immutable checkpoint bytes and prepared affine layouts under one owner.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const core = @import("core");
const cfg = @import("config.zig");
const affine = @import("affine.zig");
const widths = @import("widths.zig");
const tfq3_mod = @import("tfq3.zig");
const tfq3_dispatch = @import("tfq3_dispatch.zig");
const wts = @import("gpu_weights.zig");
const quant = @import("quant_gpu.zig");
const glue = @import("glue_gpu.zig");
const moe_gpu = @import("moe_gpu.zig");
const steer = @import("steer.zig");
const Frame = @import("gpu_frame.zig").Frame;
const ane_mlp = @import("ane_mlp.zig");
const idle_release = @import("idle_release.zig");
pub const IdleRelease = idle_release.Owner(mtl);

const ane_policy = @import("ane_policy.zig");

pub const Model = struct {
    allocator: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    /// Verify passes' own Metal 4 queue, where this Mac has one and TF_Q27_METAL4 allows it (see metal4Wanted).
    metal4: ?mtl.Queue = null,
    /// This rank's share of the family's weights; `local` shapes are what this graph builds, `global` the file's.
    shard: cfg.Shard,
    /// The local config, so downstream shapes are the rank's own.
    config: cfg.Config,
    checkpoint: core.checkpoint_metal.Checkpoint,
    weights: wts.Weights,
    kernels: quant.Kernels,
    glue: glue.Kernels,
    /// The routed block's kernels, with experts.
    moe: ?moe_gpu.Kernels = null,
    /// Two-stream mHC pipelines for looped checkpoints.
    mhc: ?core.sensenova_loop.mhc_metal.Pipelines = null,
    frame: Frame,
    /// The Neural Engine's share of prompt-chunk MLPs, when it loaded.
    ane: ?*ane_mlp.Share = null,
    /// A deferred share still needs the checkpoint mappings, until loadShare decides and closes them.
    share_pending: bool = false,
    /// The control vector in force, when one was loaded at open; null: the model runs unsteered.
    steer: ?*steer.Plan = null,
    /// widths.Widths.tag: 0 for a uniform 4-bit g64 checkpoint.
    widths_tag: u64 = 0,
    /// An EXLR8 folder storing several widths: the chosen manifest's fingerprint, bound into disk state keys.
    exlr8_variant_tag: u64 = 0,
    /// Opt-in prepared extents; checkpoint aliases and task/KV/MTP/ANE storage are intentionally excluded.
    idle_release: ?*IdleRelease = null,

    /// Immediate share loading for tools; `share_fits` null keeps their existing unrestricted behavior.
    pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: u32, share_fits: ?*const fn (u64) bool) !*Model {
        return loadWith(a, io, dir, rows, share_fits, false, .{}, null);
    }

    /// Serving decides the share after the drafter, residency and slots are accounted for.
    pub fn loadDeferred(a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: u32) !*Model {
        return loadWith(a, io, dir, rows, null, true, .{}, null);
    }

    pub fn loadDeferredOpts(a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: u32, opts: cfg.ParseOptions) !*Model {
        return loadWith(a, io, dir, rows, null, true, opts, null);
    }

    pub fn loadDeferredBound(a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: u32, opts: cfg.ParseOptions, bound: ?*const core.checkpoint_identity.Bound) !*Model {
        return loadWith(a, io, dir, rows, null, true, opts, bound);
    }

    /// One rank of a `ranks`-way tensor-parallel run: the same checkpoint, sliced in the engine.
    pub fn loadShard(a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: u32, rank: u32, ranks: u32, mode: cfg.Mode, share_fits: ?*const fn (u64) bool) !*Model {
        return loadShared(a, io, dir, rows, rank, ranks, mode, share_fits, false, .{}, null, null);
    }

    /// One rank of a pair, its share decided after everything else is accounted for (the serving order).
    pub fn loadShardDeferred(a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: u32, rank: u32, ranks: u32, mode: cfg.Mode) !*Model {
        return loadShared(a, io, dir, rows, rank, ranks, mode, null, true, .{}, null, null);
    }

    /// A pipeline stage's model (RFC #2005): only layers [first, end) leave the files; the share is never decided.
    pub fn loadStage(a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: u32, first: usize, end: usize) !*Model {
        return loadShared(a, io, dir, rows, 0, 1, .full, null, true, .{}, .{ first, end }, null);
    }

    fn loadWith(
        a: std.mem.Allocator,
        io: std.Io,
        dir: []const u8,
        rows: u32,
        share_fits: ?*const fn (u64) bool,
        later: bool,
        opts: cfg.ParseOptions,
        bound: ?*const core.checkpoint_identity.Bound,
    ) !*Model {
        return loadShared(a, io, dir, rows, 0, 1, .full, share_fits, later, opts, null, bound);
    }

    fn loadShared(
        a: std.mem.Allocator,
        io: std.Io,
        dir: []const u8,
        rows: u32,
        rank: u32,
        ranks: u32,
        mode: cfg.Mode,
        share_fits: ?*const fn (u64) bool,
        later: bool,
        opts: cfg.ParseOptions,
        owned_layers: ?[2]usize,
        bound: ?*const core.checkpoint_identity.Bound,
    ) !*Model {
        if ((platform.environment.Process{}).get("TF_PROMPT_ROWS")) |raw| {
            const n = std.fmt.parseInt(u32, raw, 10) catch 0;
            if (n < 16 or n > 2048 or n % 16 != 0) {
                try platform.environment.check("TF_PROMPT_ROWS", raw);
            }
        }
        const timing = core.startup_receipt;
        timing.target();
        const validation = timing.span(.model_config);
        if (bound) |b| try b.referenced();
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const text = if (bound) |b| try b.readConfig(a) else try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20));
        defer a.free(text);
        const gen_path = try std.fs.path.join(a, &.{ dir, "generation_config.json" });
        defer a.free(gen_path);
        // generation_config.json beside config.json: a missing file is none, any other read failure is the loader's
        const generation = std.Io.Dir.cwd().readFileAlloc(io, gen_path, a, .limited(1 << 20)) catch |e| switch (e) {
            error.FileNotFound => null,
            else => return e,
        };
        defer if (generation) |g| a.free(g);
        var problem: cfg.Problem = .{};
        var served = opts; // main's opt-in tied head, as parseServed reads it
        served.allow_tied = try platform.environment.read(bool, @import("tied_head.zig").flag, false);
        var c = cfg.parseWithOptionsWhy(a, text, generation, served, &problem) catch |e| {
            if (problem.len != 0) std.log.err("{s}: {s}", .{ path, problem.text() });
            return e;
        };
        var ex_why: @import("qwen_exlr8").plan.Problem = .{};
        const ex = @import("exlr8_weights.zig").Reader.open(a, io, dir, opts.exlr8_variant, &ex_why) catch |err| {
            std.log.err("{s}", .{ex_why.text()});
            return err;
        };
        defer if (ex) |r| r.deinit(io);
        if (ex) |r| try @import("exlr8_weights.zig").admitRelease(c, ranks, r.plan.dims);
        if (c.tied_head and ranks != 1) return error.TiedHeadNeedsOneRank;
        if (ex != null) c.shift_norms = true;
        var local = c;
        const shard = if (ranks == 1) cfg.Shard{ .rank = 0, .ranks = 1, .global = c, .local = local } else try cfg.split(&local, rank, ranks, mode);
        try supported(shard.global);
        const m = try idle_release.createModel(Model, a);
        errdefer a.destroy(m);
        m.allocator = a;
        m.shard = shard;
        m.config = shard.local;
        m.device = try mtl.Device.init();
        errdefer m.device.deinit();
        if (!qualifiedGeneration(m.device.generation())) return error.QwenMetalQualificationRequired;
        var tfq3_store = if (ex == null) try tfq3_mod.Store.open(a, io, m.device, dir) else null;
        errdefer if (tfq3_store) |*s| s.deinit();
        if (tfq3_store != null and (ranks != 1 or shard.local.looped)) return error.UnsupportedQuantization;
        var ws = if (ex != null)
            try @import("exlr8_weights.zig").scaffold(a, shard.local)
        else if (tfq3_store) |*store| blk: {
            var formats = try affine.Formats.init(a, text);
            defer formats.deinit();
            const lookup: widths.Tfq3Lookup = .{ .ctx = store, .bitsFn = storeLookupBits };
            break :blk try widths.Widths.resolveWithTfq3(a, &formats, shard.local, lookup);
        } else try widths.Widths.resolveModel(a, text, shard.local);
        defer ws.deinit();
        m.widths_tag = if (ex) |r| r.fingerprint else ws.tag();
        if (ex) |r| if (r.plan.unselected != 0) {
            m.exlr8_variant_tag = r.fingerprint;
        };
        var why: widths.Why = .{};
        if (ex == null) (if (tfq3_store != null)
            widths.admitTfq3(&ws, shard.local, .{ .tensor_units = m.device.tensorUnits() }, &why)
        else
            widths.admit(&ws, shard.local, .{ .tensor_units = m.device.tensorUnits() }, &why)) catch |err| {
            std.log.err("qwen27: {s} (layer {?d}) is {d}-bit group {d}; this chip's projection kernels do not run it ({s})", .{ why.module, why.layer, why.width.bits, why.width.group, @errorName(why.reason) });
            return err;
        };
        validation.end();
        m.queue = try @import("submission.zig").open(m.device, later and ranks == 1);
        errdefer m.queue.deinit();
        m.metal4 = null;
        if (@import("submission.zig").separateVerifyQueue(m.queue, try metal4Wanted(m.device))) m.metal4 = m.device.queue4() catch |err| blk: {
            std.log.info("qwen27: verify passes stay on Metal 3: {s}", .{@errorName(err)});
            break :blk null;
        };
        errdefer if (m.metal4) |q| q.deinit();
        m.checkpoint = core.checkpoint_metal.Checkpoint.init(a);
        errdefer m.checkpoint.deinit();
        const headers = timing.span(.checkpoint_headers);
        const sn_prefixes = [_][]const u8{ "model.language_model.", "language_model.", "model.layers.", "model.embed_tokens.", "model.norm.", "lm_head." };
        const repacked: *const fn ([]const u8, usize) bool = if (!shard.local.looped) wts.repacked else if (ws.head.kind == .affine) @import("loop_affine.zig").repackedAffine else @import("loop.zig").repackedSenseNova;
        const prefixes: []const []const u8 = if (shard.local.looped) &sn_prefixes else &.{"language_model."};
        // projections stay in the files until load repacks them: the weights live once, in their lane layouts
        if (bound) |b| {
            for (0..b.shardCount()) |i| try m.checkpoint.addBoundSplitPrefixes(m.device, b, i, "", prefixes, repacked);
        } else {
            const files = try @import("exlr8_weights.zig").shardFiles(a, io, dir, ex != null);
            defer core.checkpoint_host.freeShardFiles(a, files);
            for (files) |file| {
                if (shard.local.looped) {
                    try m.checkpoint.addFileSplitPrefixes(m.device, file, "", &sn_prefixes, repacked);
                } else if (shard.local.exl3) {
                    if (comptime @hasDecl(core, "exl3_projection")) {
                        const exl3 = @import("exl3.zig");
                        try m.checkpoint.addFileSplitPrefixes(m.device, file, "", &exl3.prefixes, exl3.deferred);
                    } else return error.UnqualifiedQwenFormat;
                } else {
                    try m.checkpoint.addFileSplit(m.device, file, "", "language_model.", wts.repacked);
                    if (tfq3_store != null) {
                        try m.checkpoint.addFileSplit(m.device, file, "", "model.", wts.repacked);
                        try m.checkpoint.addFileSplit(m.device, file, "", "lm_head.", wts.repacked);
                    }
                }
            }
        }
        headers.end();
        const packing = timing.span(.read_pack);
        m.weights = if (ex) |reader| try @import("exlr8_weights.zig").load(a, m.device, reader) else try wts.loadWithTfq3(a, m.device, &m.checkpoint, &m.shard, &ws, owned_layers, if (tfq3_store) |*s| s else null);
        tfq3_store = null;
        if (bound) |b| try b.referenced();
        errdefer m.weights.deinit();
        const quiet = try platform.environment.read(u32, "TF_Q27_IDLE_RELEASE", 0);
        if (quiet != 0) {
            const root = try idleSnapshotRoot(a);
            defer a.free(root);
            m.idle_release = try IdleRelease.init(a, io, root, m.weights.owned.items, @as(i64, quiet) * std.time.ns_per_s);
        }
        errdefer if (m.idle_release) |owner| owner.deinit();
        packing.end();
        const pipelines = timing.span(.weight_pipelines);
        m.kernels = .{ .allocator = a, .device = m.device, .raw_tiles = !m.device.tensorUnits(), .stack_rows = try platform.environment.read(bool, "TF_Q27_STACK_ROWS", false), .long_prompt = quant.longPrompt(std.mem.span(m.device.name()), m.device.tensorUnits()), .sn = if (shard.local.looped) core.sensenova_loop.linear_gpu.LinearGpu.init(a, m.device) else null, .sn_xs128_mode = shard.local.looped and ws.head.kind == .awq, .exl3 = if (comptime @hasDecl(core, "exl3_projection")) (if (shard.local.exl3) try @import("exl3.zig").Gpu.init(m.device) else null) else null };
        errdefer m.kernels.deinit();
        if (comptime @hasDecl(core, "exl3_projection")) if (m.kernels.exl3) |*ex3| try ex3.repackWeights(a, m.device, &m.weights);
        if (ex) |r| {
            m.kernels.exlr8 = try @import("exlr8_gpu.zig").Runtime.init(a, m.device);
            if (r.plan.dims.text_only) m.kernels.exlr8.?.rows = try @import("exlr8_rows.zig").Runtime.init(m.device);
        }
        if (m.kernels.sn) |*sn| try sn.reserve(@import("gpu_frame.zig").max_rows, ws.head.kind == .awq);
        if (m.weights.tfq3 != null) m.kernels.tfq3 = try tfq3_dispatch.Pipes.init(a, m.device);
        m.glue = try glue.Kernels.init(m.device);
        errdefer m.glue.deinit();
        m.moe = if (c.moe()) try moe_gpu.Kernels.init(a, m.device) else null;
        errdefer if (m.moe) |*k| k.deinit();
        m.mhc = if (shard.local.looped and shard.local.mhc_iterations != 0) try core.sensenova_loop.mhc_metal.Pipelines.load(m.device) else null;
        errdefer if (m.mhc) |*p| p.deinit();
        pipelines.end();
        const allocation = timing.span(.initial_allocation);
        // Serving defers automatic widening until its context and streams are known; explicit widths stay exact.
        const geometry = try @import("attention_plan.zig").Geometry.fromConfig(shard.local, try @import("simd_attention.zig").sharedPrefix(m.device.tensorUnits()));
        m.frame = try Frame.init(m.device, shard.local, @max(rows, promptRows(shard.local, if (later) 0 else m.device.generation(), geometry)));
        errdefer m.frame.deinit();
        allocation.end();
        m.ane = null;
        m.steer = null;
        m.share_pending = true;
        if (!later) try m.finishShare(null, share_fits);
        return m;
    }

    /// The MTP draft head from `dir`'s `mtp-4bit.safetensors`, while a deferred model's files are still open.
    pub fn loadMtp(m: *Model, io: std.Io, dir: []const u8) !void {
        if (!m.share_pending) return error.MtpAfterFilesClosed;
        if (m.weights.mtp != null) return;
        if (m.weights.exlr8) return error.MissingMtpFile;
        const path = try std.fs.path.joinZ(m.allocator, &.{ dir, wts.mtp_file });
        defer m.allocator.free(path);
        std.Io.Dir.cwd().access(io, path, .{}) catch return error.MissingMtpFile;
        try m.checkpoint.addFileSplit(m.device, path, "", "language_model.", wts.repacked);
        try wts.loadMtp(&m.weights, m.device, &m.checkpoint, &m.shard);
    }

    /// A deferred share takes at most `room` bytes; zero refuses it, and decided models stay as they are.
    pub fn loadShare(m: *Model, room: u64) !void {
        try m.finishShare(room, null);
    }

    fn finishShare(m: *Model, room: ?u64, share_fits: ?*const fn (u64) bool) !void {
        if (!m.share_pending) return;
        m.share_pending = false;
        defer m.checkpoint.closeFiles();
        const c = m.config;
        const columns = try ane_policy.columns((platform.environment.Process{}).get("TF_ANE_COLUMNS"));
        // The share is every layer's whole MLP: tensor parallel ranks and stages hold less and run prompts on the GPU.
        const share = m.shard.ranks == 1 and m.weights.stage == null and ane_policy.requestedOnChip(columns, m.device.tensorUnits()) and !c.moe() and mtl.ane.available() and m.weights.uniformMlp();
        if (m.shard.ranks != 1) std.log.info("qwen27: tensor parallel rank {d}/{d} runs prompts on the GPU alone", .{ m.shard.rank, m.shard.ranks });
        // the share and its overhead bound are qualified on the dense 27B's MLP alone: routed prompts stay on the GPU
        if (columns > 0 and c.moe()) std.log.info("qwen27: the Neural Engine share is not qualified for routed checkpoints; prompts run on the GPU alone", .{});
        const bytes = ane_mlp.Share.bytes(c, columns);
        const slices = (m.frame.capacity + ane_mlp.width - 1) / ane_mlp.width;
        const required: ?u64 = if (share) ane_mlp.Share.totalBytes(c, columns, slices, ane_policy.build_runtime_overhead) catch |err| switch (err) {
            error.MissingAneOverhead => null,
            else => return err,
        } else 0;
        const fits = !share or if (required) |total| (if (room) |free| total <= free else if (share_fits) |f| f(total) else true) else false;
        if (required == null) {
            std.log.info("qwen27: the Neural Engine share has no qualified build/runtime overhead bound; prompts run on the GPU alone", .{});
        } else if (!fits) {
            if (room) |free| {
                std.log.info("qwen27: the Neural Engine's prompt share ({d} MiB of fp16 weights) would take this Mac " ++
                    "past its load limit ({d} MiB left after its drafter, streams and images); prompts run on the GPU alone", .{ bytes >> 20, free >> 20 });
            } else {
                std.log.info("qwen27: the Neural Engine's prompt share ({d} MiB of fp16 weights) would take this Mac past its load limit; prompts run on the GPU alone", .{bytes >> 20});
            }
        }
        if (share and fits) m.ane = ane_mlp.Share.init(m.allocator, m.device, m.queue, &m.checkpoint, c, columns, slices) catch |err| blk: {
            std.log.warn("qwen27: the Neural Engine's prompt share did not load ({s}); prompts run on the GPU alone", .{@errorName(err)});
            break :blk null;
        };
        const loaded_columns = if (m.ane) |loaded| loaded.columns else 0;
        std.log.info("qwen27: Neural Engine prompt share requested_columns={d} loaded_columns={d} program_weight_bytes={d} loaded={any} exact_output_qualified={any}", .{ columns, loaded_columns, ane_mlp.Share.bytes(c, loaded_columns), m.ane != null, ane_policy.exact_output_qualified });
    }

    /// The loaded share's price still absent from the process footprint; no loaded share reserves nothing.
    pub fn shareCacheBytes(m: *const Model) !u64 {
        return if (m.ane) |share| share.cacheBytes(m.config) else 0;
    }

    pub fn deinit(m: *Model) void {
        if (m.steer) |plan| plan.deinit();
        if (m.metal4) |q| q.deinit();
        if (m.ane) |share| share.deinit();
        m.frame.deinit();
        if (m.mhc) |*p| p.deinit();
        if (m.moe) |*k| k.deinit();
        m.glue.deinit();
        m.kernels.deinit();
        if (m.idle_release) |owner| owner.deinit();
        m.weights.deinit();
        m.checkpoint.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.allocator.destroy(m);
    }
};

fn idleSnapshotRoot(a: std.mem.Allocator) ![]u8 {
    const home_ptr = std.c.getenv("HOME") orelse return error.IdleReleaseHomeMissing;
    const home = std.mem.span(home_ptr);
    if (home.len == 0 or !std.fs.path.isAbsolute(home)) return error.IdleReleaseHomeInvalid;
    return std.fs.path.join(a, &.{ home, ".cache", "tensorfold", "qwen27" });
}

/// Metal 4 on chips with tensor units, where it was measured; TF_Q27_METAL4=0 turns it off and 1 on elsewhere.
fn metal4Wanted(device: mtl.Device) !bool {
    return @import("sys").environment.read(bool, "TF_Q27_METAL4", device.tensorUnits());
}

fn storeLookupBits(ctx: *const anyopaque, module: []const u8, n: usize, k: usize) anyerror!?u8 {
    const store: *const tfq3_mod.Store = @ptrCast(@alignCast(ctx));
    return store.lookupBits(module, n, k);
}

/// Default frame rows follow attention geometry; a validated environment override keeps its width.
pub fn promptRows(c: cfg.Config, generation: u32, geometry: @import("attention_plan.zig").Geometry) u32 {
    const value = (platform.environment.Process{}).get("TF_PROMPT_ROWS");
    if (c.looped) return @import("prompt_rows.zig").requestedModel(generation, c.moe(), c.looped, value);
    return @import("prompt_rows.zig").frameRequested(generation, c.moe(), value, geometry);
}

/// The qualified sizes: the 27B's, the 9B's, and the tied 4B (the same heads of 256 and 128).
const Size = struct { hidden: usize, intermediate: usize, layers: usize, heads: usize, v_heads: usize, kv_heads: usize };
const sizes = [_]Size{
    .{ .hidden = 5120, .intermediate = 17408, .layers = 64, .heads = 24, .v_heads = 48, .kv_heads = 4 },
    .{ .hidden = 4096, .intermediate = 12288, .layers = 32, .heads = 16, .v_heads = 32, .kv_heads = 4 },
    .{ .hidden = 2560, .intermediate = 9216, .layers = 32, .heads = 16, .v_heads = 32, .kv_heads = 4 },
};

/// The served config: a dense tied head is admitted only under TF_QWEN27_TIED_HEAD=1.
pub fn parseServed(a: std.mem.Allocator, text: []const u8, generation: ?[]const u8, problem: *cfg.Problem) !cfg.Config {
    return cfg.parseTied(a, text, generation, problem, try platform.environment.read(bool, @import("tied_head.zig").flag, false));
}

fn qualifiedSize(c: cfg.Config) bool {
    const layers = c.physicalLayers();
    for (sizes) |z| if (c.hidden == z.hidden and c.intermediate == z.intermediate and layers == z.layers and c.heads == z.heads and c.v_heads == z.v_heads and c.kv_heads == z.kv_heads) return true;
    return false;
}

/// A qualified shape and layer schedule; per-module widths are admitted by widths.admit once the chip is known.
pub fn supported(c: cfg.Config) !void {
    const dense = qualifiedSize(c) and c.k_heads == 16 and !c.moe();
    // Ornith-1.5-122B: 256 experts of 1,024 and a shared expert of 1,024 over 3,072, 32 heads over 2 of 256
    const routed = c.hidden == 3072 and c.intermediate == 1024 and c.layers == 48 and c.heads == 32 and c.kv_heads == 2 and c.k_heads == 16 and c.v_heads == 64 and c.experts == 256 and c.top_k == 8 and c.moe_intermediate == 1024;
    if (!(dense or routed or a3b(c)) or c.vocab != 248320) return error.UnqualifiedQwenShape;
    try @import("geometry.zig").supported(c);
}

/// Qwen3.6-35B-A3B: 256 experts of 512 and a shared expert of 512 over 2,048, 16 heads over 2 of 256 (text only).
pub fn a3b(c: cfg.Config) bool {
    return c.hidden == 2048 and c.intermediate == 512 and c.layers == 40 and c.heads == 16 and c.kv_heads == 2 and c.k_heads == 16 and c.v_heads == 32 and c.experts == 256 and c.top_k == 8 and c.moe_intermediate == 512;
}

fn qualifiedGeneration(generation: u32) bool {
    return generation >= 13 and generation <= 18;
}

test "the qualified shapes: the dense 27B, Ornith-1.5-122B and Qwen3.6-35B-A3B; a 35B of other widths is refused" {
    var c = try cfg.parse(std.testing.allocator, @import("config_test.zig").a3b_json, null);
    try supported(c);
    try std.testing.expect(a3b(c)); // --vision refuses it by this
    c.moe_intermediate = 1024;
    try std.testing.expect(!a3b(c));
    try std.testing.expectError(error.UnqualifiedQwenShape, supported(c));
    c.moe_intermediate = 512;
    c.top_k = 10;
    try std.testing.expectError(error.UnqualifiedQwenShape, supported(c));
}

test "unknown and older GPU generations refuse before any weight load" {
    try std.testing.expect(qualifiedGeneration(13));
    try std.testing.expect(qualifiedGeneration(15));
    try std.testing.expect(qualifiedGeneration(17));
    try std.testing.expect(!qualifiedGeneration(0));
    try std.testing.expect(!qualifiedGeneration(12));
    try std.testing.expect(qualifiedGeneration(18));
    try std.testing.expect(!qualifiedGeneration(19));
}

test "the 27B's Neural Engine share of 3,072 columns holds 5,760 MiB of fp16 weights" {
    var c: cfg.Config = undefined;
    c.hidden = 5120;
    c.layers = 64;
    try std.testing.expectEqual(@as(u64, 5760 << 20), ane_mlp.Share.bytes(c, 3072));
}

fn testShapeTied(hidden: u32, intermediate: u32, layers: u32, heads: u32, v_heads: u32) !void {
    // the tied-aware parser with admission enabled: the same shape the serve path takes under the gate
    var problem: cfg.Problem = .{};
    const a = std.testing.allocator;
    const text = try std.fmt.allocPrint(a,
        \\{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":{d},"intermediate_size":{d},
        \\ "num_hidden_layers":{d},"num_attention_heads":{d},"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,
        \\ "tie_word_embeddings":true,"linear_num_key_heads":16,"linear_num_value_heads":{d},"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\ "linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}}}
    , .{ hidden, intermediate, layers, heads, v_heads });
    defer a.free(text);
    return supported(try cfg.parseTied(a, text, null, &problem, true));
}

fn testShapeKv(hidden: u32, intermediate: u32, layers: u32, heads: u32, kv_heads: u32, v_heads: u32) !void {
    const a = std.testing.allocator;
    const text = try std.fmt.allocPrint(a,
        \\{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":{d},"intermediate_size":{d},
        \\ "num_hidden_layers":{d},"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":256,"vocab_size":248320,
        \\ "linear_num_key_heads":16,"linear_num_value_heads":{d},"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\ "linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}}}
    , .{ hidden, intermediate, layers, heads, kv_heads, v_heads });
    defer a.free(text);
    return supported(try cfg.parse(a, text, null));
}

fn testShape(hidden: u32, intermediate: u32, layers: u32, heads: u32, v_heads: u32) !void {
    const a = std.testing.allocator;
    const text = try std.fmt.allocPrint(a,
        \\{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":{d},"intermediate_size":{d},
        \\"num_hidden_layers":{d},"num_attention_heads":{d},"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,
        \\"linear_num_key_heads":16,"linear_num_value_heads":{d},"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}}}
    , .{ hidden, intermediate, layers, heads, v_heads });
    defer a.free(text);
    return supported(try cfg.parse(a, text, null));
}

test "a qwen3_5 dense checkpoint opens at the 27B and 9B shapes and refuses its neighbours" {
    try testShape(5120, 17408, 64, 24, 48);
    try testShape(4096, 12288, 32, 16, 32);
    try testShapeTied(2560, 9216, 32, 16, 32); // the tied 4B: qualified by #3702's size rows
    // Wrong KV counts must refuse even with a consistent GDN width set.
    try std.testing.expectError(error.UnqualifiedQwenShape, testShapeKv(2560, 9216, 32, 16, 2, 32));
    // the 0.8B row, KV 4 (the 4B's KV count)
    try std.testing.expectError(error.UnqualifiedQwenShape, testShapeKv(1024, 3584, 24, 8, 4, 16));
    try std.testing.expectError(error.UnqualifiedQwenShape, testShape(4096, 12288, 64, 16, 32)); // 9B widths, 27B depth
    try std.testing.expectError(error.UnqualifiedQwenShape, testShape(5120, 17408, 64, 24, 32)); // 27B, 9B GDN heads
}
