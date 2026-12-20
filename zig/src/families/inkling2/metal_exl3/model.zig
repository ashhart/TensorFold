//! Inkling 2 Mini's resident text model: validated checkpoint weights and every Metal pipeline.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const cfg = @import("../config.zig");
const layer_plan = @import("../plan.zig");
const ck = @import("../../../core/checkpoint_metal.zig");
const shards = @import("core").checkpoint_host;
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const experts_exl3 = @import("experts_exl3.zig");
const state = @import("state.zig");
const loop = @import("loop.zig");
const dense_fuse = @import("dense_fuse.zig");
const dense_units = @import("dense_units.zig");
const fp8d = @import("../fp8_dense.zig");
const fp8_matmul = @import("fp8_matmul.zig");
const small_fuse = @import("small_fuse.zig");
const prefill_conv_fast = @import("prefill_conv_fast.zig");
const prefill_one_tg = @import("prefill_one_tg.zig");
const router_prefill = @import("router_prefill.zig");
const prefill_conv_res_fuse = @import("prefill_conv_res_fuse.zig");
const decode_loop_w8_mod = @import("decode_loop_w8.zig");
const decode_aux_w9_mod = @import("decode_aux_w9.zig");
const decode_tree_conv_w10_mod = @import("decode_tree_conv_w10.zig");
const decode_gnr_w10_mod = @import("decode_gnr_w10.zig");
const decode_prep_w10_mod = @import("decode_prep_w10.zig");
const tree_ops = @import("tree_ops.zig");
const mv = @import("../../../core/metal_mv.zig");
const mv_mma = @import("../../../core/metal_mv_mma.zig");
pub const Profile = @import("profile.zig").Profile;

const mw = @import("model_weights.zig");
pub const Tensor = mw.Tensor;
pub const DynamicConv = mw.DynamicConv;
pub const Conv = mw.Conv;
pub const Controller = mw.Controller;
pub const AttentionWeights = mw.AttentionWeights;
pub const ExpertMatrix = mw.ExpertMatrix;
pub const LayerWeights = mw.LayerWeights;
pub const Weights = mw.Weights;
pub const runtime_source = mw.runtime_source;
pub const RuntimeOp = mw.RuntimeOp;
pub const runtime_names = mw.runtime_names;
pub const admitConfig = mw.admitConfig;
const loadWeights = mw.loadWeights;

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    config: cfg.Config,
    checkpoint: ck.Checkpoint,
    weights: Weights,
    weight_plan: layer_plan.Plan,
    attention: attention.Kernels,
    glue: glue.Pipelines,
    tree_ops: tree_ops.Pipelines,
    experts: experts.Pipelines,
    /// Present exactly when every layer's routed experts are EXL3 trellis groups.
    exl3: ?experts_exl3.Store = null,
    loop: loop.Pipelines,
    dense: mv.Pipelines,
    dense_fuse: dense_fuse.Pipelines,
    dense_mma: mv_mma.Pipelines,
    dense_units: ?dense_units.Pipelines,
    norm: mtl.Pipeline,
    runtime: [runtime_names.len]mtl.Pipeline,
    /// TF_INK_STAGE_MS: 1 splits small-pass command buffers by stage and logs per-stage GPU ms.
    stage_ms: bool = false,
    stage_ms_prefill: bool = false,
    router_wide: bool = false,
    fuse_flags: small_fuse.Flags = .{},
    small_fuse: ?small_fuse.Pipelines = null,
    prefill_conv_fast_on: bool = false,
    prefill_conv_fast: ?prefill_conv_fast.Pipelines = null,
    prefill_one_tg: bool = false,
    one_tg: ?prefill_one_tg.Pipelines = null,
    router_prefill: ?router_prefill.Pipelines = null,
    prefill_conv_res_fuse_on: bool = false,
    conv_res_fuse: ?prefill_conv_res_fuse.Pipelines = null,
    decode_loop_w8: ?decode_loop_w8_mod.Pipelines = null,
    decode_aux_w9: ?decode_aux_w9_mod.Pipelines = null,
    tree_conv_fuse_w10: ?decode_tree_conv_w10_mod.Pipelines = null,
    decode_gnr_w10: ?decode_gnr_w10_mod.Pipelines = null,
    decode_prep_w10: ?decode_prep_w10_mod.Pipelines = null,
    decode_cb_batch: bool = false,
    /// TF_INK_TAIL_HASH (debug): 1 logs a hash of the conv states and logits after each prompt chunk.
    tail_hash: bool = false,
    split_cb: u32 = 0,
    prompt_rows: usize = state.prompt_rows,
    fuse_rel_prep: bool = false,
    fuse_kv_conv_prep: bool = false,
    fuse_ungated_norm: bool = false,
    /// Native exact 128x128 / 1x128 OCP E4M3FN Block-FP8 dense & unembed pipelines (M1-M4 Metal 3 / M5+ NAX).
    fp8: ?fp8_matmul.Pipelines = null,
    /// Cache slots whose visit-entry rows fill feature taps 0..2 (the fourth tap is the normed hidden).
    tap_cache_slots: [3]u8 = .{ 5, 23, 41 },

    pub const LoadOptions = struct {
        /// Execution profile controlling chip-aware and RAM-aware fast paths.
        profile: Profile = Profile.bare(),
        /// Keep unembed resident for a drafter that reads it at runtime.
        keep_bf16_unembed: bool = false,
        /// Keep deferred shard descriptors open until `finishLoad` (for a drafter shortlist read).
        defer_close_shards: bool = false,
    };

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Model {
        return loadWith(gpa, io, dir, .{});
    }

    pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, options: LoadOptions) !*Model {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.gpa = gpa;
        m.tap_cache_slots = .{ 5, 23, 41 };
        const config_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(config_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(64 << 20));
        defer gpa.free(text);
        var why: cfg.Why = .{};
        m.config = cfg.parse(gpa, text, &why) catch |err| {
            std.log.err("inkling2_loop: {s}", .{why.text()});
            return err;
        };
        try admitConfig(&m.config);
        m.device = try mtl.Device.init();
        errdefer m.device.deinit();
        std.log.info("inkling2_loop: Metal device {s} (gen={d}, tensorUnits={})", .{ std.mem.span(m.device.name()), m.device.generation(), m.device.tensorUnits() });
        m.queue = try m.device.queue();
        errdefer m.queue.deinit();

        const prof = options.profile;
        const env_mod = @import("sys").environment;
        m.stage_ms = env_mod.read(bool, "TF_INK_STAGE_MS", false) catch false;
        m.stage_ms_prefill = try env_mod.read(bool, "TF_INK_STAGE_MS_PREFILL", false);
        m.tail_hash = env_mod.read(bool, "TF_INK_TAIL_HASH", false) catch false;
        m.router_wide = prof.router_wide;
        m.split_cb = prof.split_cb;
        m.prompt_rows = prof.prompt_rows;
        m.fuse_flags = .{ .mlp_post = prof.fuse_mlp_post };
        m.small_fuse = null;
        m.fuse_rel_prep = prof.fuse_rel_prep;
        m.fuse_kv_conv_prep = prof.fuse_kv_conv_prep;
        m.prefill_conv_fast_on = prof.prefill_conv_fast;
        m.prefill_conv_fast = null;
        m.fuse_ungated_norm = prof.fuse_ungated_norm;
        m.prefill_one_tg = prof.prefill_one_tg;
        m.one_tg = null;
        m.prefill_conv_res_fuse_on = m.prefill_one_tg and m.prefill_conv_fast_on;
        m.conv_res_fuse = null;
        m.decode_cb_batch = prof.decode_cb_batch;
        if (prof.fast) {
            std.log.info("inkling2_loop: fast profile active (tensor_units={}, prompt_rows={d}, sliding_ring={d})", .{ m.device.tensorUnits(), m.prompt_rows, state.slidingRingFor(m.prompt_rows) });
        }

        m.exl3 = null;
        m.fp8 = null;
        m.checkpoint = ck.Checkpoint.init(gpa);
        errdefer m.checkpoint.deinit();
        const files = try shards.shardFiles(gpa, io, dir);
        defer shards.freeShardFiles(gpa, files);
        const fmt = try fp8d.detectTargetFormat(gpa, files);
        for (files) |path| try m.checkpoint.addFileSplit(m.device, path, "", "model.llm.", null);

        var precisions: [24]layer_plan.Precision = undefined;
        var exl3_model = false;
        for (&precisions, 0..) |*p, i| {
            var namebuf: [128]u8 = undefined;
            const trellis = try std.fmt.bufPrint(&namebuf, "model.llm.layers.{d}.mlp.experts.0.gate_proj.trellis", .{i});
            p.* = if (m.checkpoint.has(trellis)) .exl3 else if (i < 20) .nvfp4 else .mxfp8;
            exl3_model = exl3_model or p.* == .exl3;
        }
        if (exl3_model) for (precisions) |p| if (p != .exl3) return error.MixedExpertFormat;
        m.weight_plan = try layer_plan.build(&m.config.text, &precisions);
        if (m.weight_plan.n_visits != m.config.text.visitCount() or m.weight_plan.n_visits > state.max_visit_slots) return error.UnsupportedInkling2Loop;
        m.weights = try loadWeights(&m.checkpoint, &m.config, &m.weight_plan, fmt);
        if (exl3_model) {
            m.exl3 = try experts_exl3.Store.loadWith(gpa, m.device, &m.checkpoint, &m.config, @intCast(m.prompt_rows), .{ .profile = prof });
        }
        errdefer if (m.exl3) |*xs| xs.deinit();
        if (fmt.fp8_attn or fmt.fp8_unembed) {
            m.fp8 = try fp8_matmul.Pipelines.loadWith(m.device, prof.fast);
            std.log.info(
                "inkling2_loop: native exact Block-FP8 enabled ({s}, attn={}, unembed={}, embed={s})",
                .{ if (m.fp8.?.use_nax) "Metal 4 NAX" else "Metal 3 simdgroup_matrix", fmt.fp8_attn, fmt.fp8_unembed, @tagName(fmt.embed_format) },
            );
        }
        errdefer if (m.fp8) |*f| f.deinit();

        m.attention = try attention.Kernels.initWith(gpa, m.device, prof);
        errdefer m.attention.deinit();
        m.glue = try glue.Pipelines.loadWith(m.device, .{ .fuse_ungated_norm = m.fuse_ungated_norm, .kv_conv_pair = m.decode_cb_batch });
        errdefer m.glue.deinit();
        m.tree_ops = try tree_ops.Pipelines.load(m.device);
        errdefer m.tree_ops.deinit();
        m.small_fuse = if (m.fuse_flags.any()) try small_fuse.Pipelines.load(m.device, m.fuse_flags) else null;
        errdefer if (m.small_fuse) |*sf| sf.deinit();
        m.prefill_conv_fast = if (m.prefill_conv_fast_on) try prefill_conv_fast.Pipelines.load(m.device) else null;
        errdefer if (m.prefill_conv_fast) |*p| p.deinit();
        m.one_tg = if (m.prefill_one_tg) try prefill_one_tg.Pipelines.load(m.device) else null;
        errdefer if (m.one_tg) |*p| p.deinit();
        m.router_prefill = if (m.prefill_one_tg) try router_prefill.Pipelines.load(m.device) else null;
        errdefer if (m.router_prefill) |*p| p.deinit();
        m.conv_res_fuse = if (m.prefill_conv_res_fuse_on) try prefill_conv_res_fuse.Pipelines.load(m.device) else null;
        errdefer if (m.conv_res_fuse) |*p| p.deinit();
        m.decode_loop_w8 = try decode_loop_w8_mod.Pipelines.loadIf(m.device, prof.loop_decode_w8);
        errdefer if (m.decode_loop_w8) |*p| p.deinit();
        m.decode_aux_w9 = try decode_aux_w9_mod.Pipelines.loadIf(m.device, prof.exl3_aux_w9);
        errdefer if (m.decode_aux_w9) |*p| p.deinit();
        m.tree_conv_fuse_w10 = try decode_tree_conv_w10_mod.Pipelines.loadIf(m.device, prof.tree_conv_fuse_w10);
        errdefer if (m.tree_conv_fuse_w10) |*p| p.deinit();
        m.decode_gnr_w10 = try decode_gnr_w10_mod.Pipelines.loadIf(m.device, prof.gnr_gated_w10);
        errdefer if (m.decode_gnr_w10) |*p| p.deinit();
        m.decode_prep_w10 = try decode_prep_w10_mod.Pipelines.loadIf(m.device, prof.prep_w10);
        errdefer if (m.decode_prep_w10) |*p| p.deinit();
        m.experts = try experts.Pipelines.load(m.device);
        errdefer m.experts.deinit();
        m.loop = try loop.Pipelines.loadWith(m.device, @intCast(m.prompt_rows), prof);
        errdefer m.loop.deinit();
        {
            const lib = try mtl.Library.fromSource(m.device, sources.spark25_glue, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
            defer lib.deinit();
            m.norm = try mtl.Pipeline.init(m.device, lib, "sp_norm", false);
        }
        errdefer m.norm.deinit();
        m.dense = try mv.Pipelines.load(m.device);
        errdefer m.dense.deinit();
        m.dense_fuse = try dense_fuse.Pipelines.load(m.device);
        errdefer m.dense_fuse.deinit();
        m.dense_mma = try mv_mma.Pipelines.load(m.device);
        errdefer m.dense_mma.deinit();
        m.dense_units = if (m.device.tensorUnits()) try dense_units.Pipelines.load(m.device) else null;
        errdefer if (m.dense_units) |*du| du.deinit();
        {
            const lib = try mtl.Library.fromSource(m.device, runtime_source, mtl.CompileOptions.mlx());
            defer lib.deinit();
            var made: usize = 0;
            errdefer for (m.runtime[0..made]) |p| p.deinit();
            for (runtime_names, 0..) |name, i| {
                m.runtime[i] = try mtl.Pipeline.init(m.device, lib, name, false);
                made += 1;
            }
        }
        errdefer for (m.runtime) |p| p.deinit();
        return m;
    }

    /// Closes deferred shard descriptors once load-time consumers (such as a drafter shortlist) finish reading.
    pub fn finishLoad(m: *Model) void {
        m.checkpoint.closeFiles();
    }

    /// Command buffer for decode, verify or drafter passes.
    pub fn commandBuffer(m: *const Model) mtl.CommandBuffer {
        return m.queue.commandBuffer();
    }

    /// Sliding-window KV ring slot count sized for this model's prompt chunk width.
    pub fn slidingRing(m: *const Model) usize {
        return state.slidingRingFor(m.prompt_rows);
    }

    /// Resident Metal weight and owned scratch bytes: checkpoint shards plus owned EXL3 and native FP8 buffers.
    pub fn residentBytes(m: *const Model) usize {
        var total = m.checkpoint.residentBytes();
        if (m.exl3) |*xs| total += @intCast(xs.ownedBytes());
        if (m.fp8) |*f| total += @intCast(f.ownedBytes());
        return total;
    }

    /// Block-FP8 scale descriptor for resident FP8 embed (128x128 or 1x128), or null when embed is not Block-FP8.
    pub fn embedScale(m: *const Model) ?glue.Fp8Scale {
        const sc = m.weights.embed_scale orelse return null;
        const meta = fp8d.validateScaleMeta(sc.dtype, sc.shape[0..sc.rank], sc.bytes, m.weights.embed.shape[0], m.weights.embed.shape[1]) catch unreachable;
        return .{ .ref = .{ .buf = sc.buffer, .off = sc.offset }, .stride = @intCast(meta.kb), .dtype = fp8d.scaleDtypeId(sc.dtype) catch unreachable, .row_div = @intCast(meta.row_block) };
    }

    /// Quantized embed descriptor for resident ModelOpt NVFP4 or row-local EXL3 embed, or null for BF16/FP8.
    pub fn embedQuant(m: *const Model) ?glue.EmbedQuant {
        const q = m.weights.embed_quant orelse return null;
        return .{
            .aux0 = .{ .buf = q.aux0.buffer, .off = q.aux0.offset },
            .aux1 = .{ .buf = q.aux1.buffer, .off = q.aux1.offset },
            .mode = @backingInt(q.kind),
            .halves = q.halves,
            .codebook = q.codebook,
            .global = q.global,
        };
    }

    /// Copies BF16 unembed rows for sorted `ids` into `dst`, decoding resident Block-FP8 when needed.
    pub fn copyUnembedRows(m: *const Model, gpa: std.mem.Allocator, ids: []const u32, dst: []u16) !void {
        _ = gpa;
        const h: usize = m.config.text.hidden;
        if (m.weights.unembed_scale) |sc| {
            const total_rows = m.weights.unembed.shape[0];
            const meta = fp8d.validateScaleMeta(sc.dtype, sc.shape[0..sc.rank], sc.bytes, total_rows, h) catch return error.UnexpectedInkling2Tensor;
            fp8d.decodeRowsBf16(m.weights.unembed.host(u8), ids, 0, h, sc.dtype, sc.host(u8), meta, dst);
            return;
        }
        const src = m.weights.unembed.host(u16);
        for (ids, 0..) |id, i| @memcpy(dst[i * h ..][0..h], src[@as(usize, id) * h ..][0..h]);
    }

    pub fn deinit(m: *Model) void {
        if (m.exl3) |*xs| xs.deinit();
        if (m.fp8) |*f| f.deinit();
        for (m.runtime) |p| p.deinit();
        if (m.dense_units) |*du| du.deinit();
        m.dense_mma.deinit();
        m.dense_fuse.deinit();
        m.norm.deinit();
        m.dense.deinit();
        m.loop.deinit();
        m.experts.deinit();
        if (m.decode_prep_w10) |*p| p.deinit();
        if (m.decode_gnr_w10) |*p| p.deinit();
        if (m.tree_conv_fuse_w10) |*p| p.deinit();
        if (m.decode_aux_w9) |*p| p.deinit();
        if (m.decode_loop_w8) |*p| p.deinit();
        if (m.conv_res_fuse) |*p| p.deinit();
        if (m.router_prefill) |*p| p.deinit();
        if (m.one_tg) |*p| p.deinit();
        if (m.prefill_conv_fast) |*p| p.deinit();
        if (m.small_fuse) |*sf| sf.deinit();
        m.tree_ops.deinit();
        m.glue.deinit();
        m.attention.deinit();
        m.checkpoint.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }
};
