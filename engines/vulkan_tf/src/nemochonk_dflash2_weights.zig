//! Streaming exact BF16 safetensors loader for NemoChonk DFlash2DraftModel (81 tensors, ~1.84 GiB).
//! Reuses `SlabArena`, `ShardMeta`, and `StreamPlanner` (ZERO lossy quantization!).
const std = @import("std");
const gpu = @import("gpu.zig");
const nc_cfg = @import("nemochonk_config.zig");
const wio = @import("nemochonk_weights_io.zig");
const df_cfg = @import("nemochonk_dflash2_config.zig");

const BufferRef = gpu.BufferRef;
const DenseWeight = wio.DenseWeight;
const SlabArena = wio.SlabArena;
const ShardMeta = wio.ShardMeta;
const StreamPlanner = wio.StreamPlanner;

pub const ConvWeights = struct {
    base: BufferRef, // [2, conv, hidden] bf16
    proj: DenseWeight, // [dyn, hidden] bf16
};

pub const LayerWeights = struct {
    in_norm: BufferRef, // [hidden] bf16
    post_norm: BufferRef, // [hidden] bf16
    q_norm: BufferRef, // [128] bf16
    k_norm: BufferRef, // [128] bf16
    qkv_fused: DenseWeight, // [q_w + 2*kv_w, hidden] bf16
    kv_fused: DenseWeight, // [2*kv_w, hidden] bf16 (sub-view of qkv_fused!)
    o_proj: DenseWeight, // [hidden, q_w] bf16
    gate_up_fused: DenseWeight, // [2*ffn, hidden] bf16
    down_proj: DenseWeight, // [hidden, ffn] bf16
    attn_conv: ConvWeights,
    mlp_conv: ConvWeights,
};

pub const Weights = struct {
    fc: DenseWeight, // [hidden, taps * hidden] bf16
    hidden_norm: BufferRef, // [hidden] bf16
    norm: BufferRef, // [hidden] bf16
    hproj: DenseWeight, // [rank, hidden] bf16
    pred_cb: BufferRef, // [vocab, rank] bf16
    succ_cb: BufferRef, // [vocab, rank] bf16
    layers: [df_cfg.max_layers]LayerWeights = undefined,
};

pub const Loaded = struct {
    config: df_cfg.Config,
    arena: SlabArena,
    weights: Weights,
    total_vram_bytes: u64 = 0,

    fn resolveName(meta: *const ShardMeta, buf: []u8, name: []const u8) ![]const u8 {
        if (meta.locs.contains(name)) return name;
        const alt = std.fmt.bufPrint(buf, "model.{s}", .{name}) catch return error.MissingTensor;
        if (meta.locs.contains(alt)) return alt;
        std.debug.print("nemochonk dflash2: missing tensor {s}\n", .{name});
        return error.MissingTensor;
    }

    pub fn load(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        dir: []const u8,
        target_cfg: *const nc_cfg.Config,
    ) !Loaded {
        const c = try df_cfg.loadFromDir(a, dir, target_cfg);
        var meta = try ShardMeta.open(a, dir);
        defer meta.deinit();

        var arena = SlabArena.init(a, ctx);
        errdefer arena.deinit();

        var pl = StreamPlanner{ .a = a, .ctx = ctx, .arena = &arena, .meta = &meta };
        defer pl.deinit();

        const h: usize = c.hidden;
        const qw = c.qWidth();
        const kvw = c.kvWidth();
        var nb: [192]u8 = undefined;
        var b0: [192]u8 = undefined;
        var b1: [192]u8 = undefined;
        var b2: [192]u8 = undefined;
        var m0: [192]u8 = undefined;
        var m1: [192]u8 = undefined;
        var m2: [192]u8 = undefined;

        var w = Weights{
            .fc = try pl.scheduleDense(try resolveName(&meta, &nb, "fc.weight"), c.hidden, c.tapWidth()),
            .hidden_norm = try pl.scheduleRaw(try resolveName(&meta, &nb, "hidden_norm.weight"), h * 2),
            .norm = try pl.scheduleRaw(try resolveName(&meta, &nb, "norm.weight"), h * 2),
            .hproj = try pl.scheduleDense(try resolveName(&meta, &nb, "candidate_selector.hidden_projection.weight"), c.rank, c.hidden),
            .pred_cb = try pl.scheduleRaw(try resolveName(&meta, &nb, "candidate_selector.predecessor_codebook"), @as(usize, c.vocab) * c.rank * 2),
            .succ_cb = try pl.scheduleRaw(try resolveName(&meta, &nb, "candidate_selector.successor_codebook"), @as(usize, c.vocab) * c.rank * 2),
        };

        for (0..c.layers) |i| {
            const qn = try resolveName(&meta, &m0, std.fmt.bufPrint(&b0, "layers.{d}.self_attn.q_proj.weight", .{i}) catch unreachable);
            const kn = try resolveName(&meta, &m1, std.fmt.bufPrint(&b1, "layers.{d}.self_attn.k_proj.weight", .{i}) catch unreachable);
            const vn = try resolveName(&meta, &m2, std.fmt.bufPrint(&b2, "layers.{d}.self_attn.v_proj.weight", .{i}) catch unreachable);
            const qkv = try pl.scheduleFused(&.{
                .{ .name = qn, .rows = qw },
                .{ .name = kn, .rows = kvw },
                .{ .name = vn, .rows = kvw },
            }, c.hidden);
            const kv_view = DenseWeight{
                .ref = qkv.ref.at(StreamPlanner.denseBytes(qw, c.hidden)),
                .N = 2 * kvw,
                .K = c.hidden,
            };

            const gn = try resolveName(&meta, &m0, std.fmt.bufPrint(&b0, "layers.{d}.mlp.gate_proj.weight", .{i}) catch unreachable);
            const un = try resolveName(&meta, &m1, std.fmt.bufPrint(&b1, "layers.{d}.mlp.up_proj.weight", .{i}) catch unreachable);
            const gu = try pl.scheduleFused(&.{
                .{ .name = gn, .rows = c.ffn },
                .{ .name = un, .rows = c.ffn },
            }, c.hidden);

            const lget = struct {
                fn raw(mt: *const ShardMeta, plp: *StreamPlanner, li: usize, suf: []const u8, bytes: usize) !BufferRef {
                    var t0: [192]u8 = undefined;
                    var t1: [192]u8 = undefined;
                    const s = std.fmt.bufPrint(&t0, "layers.{d}.{s}", .{ li, suf }) catch unreachable;
                    return plp.scheduleRaw(try resolveName(mt, &t1, s), bytes);
                }
                fn dense(mt: *const ShardMeta, plp: *StreamPlanner, li: usize, suf: []const u8, n_r: u32, k_r: u32) !DenseWeight {
                    var t0: [192]u8 = undefined;
                    var t1: [192]u8 = undefined;
                    const s = std.fmt.bufPrint(&t0, "layers.{d}.{s}", .{ li, suf }) catch unreachable;
                    return plp.scheduleDense(try resolveName(mt, &t1, s), n_r, k_r);
                }
            };

            w.layers[i] = .{
                .in_norm = try lget.raw(&meta, &pl, i, "input_layernorm.weight", h * 2),
                .post_norm = try lget.raw(&meta, &pl, i, "post_attention_layernorm.weight", h * 2),
                .q_norm = try lget.raw(&meta, &pl, i, "self_attn.q_norm.weight", @as(usize, df_cfg.head_dim) * 2),
                .k_norm = try lget.raw(&meta, &pl, i, "self_attn.k_norm.weight", @as(usize, df_cfg.head_dim) * 2),
                .qkv_fused = qkv,
                .kv_fused = kv_view,
                .o_proj = try lget.dense(&meta, &pl, i, "self_attn.o_proj.weight", c.hidden, qw),
                .gate_up_fused = gu,
                .down_proj = try lget.dense(&meta, &pl, i, "mlp.down_proj.weight", c.hidden, c.ffn),
                .attn_conv = .{
                    .base = try lget.raw(&meta, &pl, i, "attention_conv.base_kernel", @as(usize, 2 * c.conv) * h * 2),
                    .proj = try lget.dense(&meta, &pl, i, "attention_conv.kernel_projection.weight", c.dyn(), c.hidden),
                },
                .mlp_conv = .{
                    .base = try lget.raw(&meta, &pl, i, "mlp_conv.base_kernel", @as(usize, 2 * c.conv) * h * 2),
                    .proj = try lget.dense(&meta, &pl, i, "mlp_conv.kernel_projection.weight", c.dyn(), c.hidden),
                },
            };
        }

        try pl.executeStreaming();
        return .{
            .config = c,
            .arena = arena,
            .weights = w,
            .total_vram_bytes = arena.total_bytes,
        };
    }

    pub fn deinit(self: *Loaded) void {
        self.arena.deinit();
    }
};
