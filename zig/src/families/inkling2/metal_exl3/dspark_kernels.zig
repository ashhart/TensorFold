//! Mini DSpark's fixed-shape arithmetic: Metal entry points and exact launch ABIs.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");
const shared = @import("../metal/dspark_kernels.zig");

pub const hidden = shared.hidden;
pub const query_width = shared.query_width;
pub const kv_width = shared.kv_width;
pub const block_rows = shared.block_rows;
pub const rank = shared.rank;
pub const rnn_width = shared.rnn_width;
pub const intermediate = shared.intermediate;
pub const vocab = shared.vocab;
pub const phi_stride: u32 = 201024;
pub const Ref = shared.Ref;
pub const PositionArgs = extern struct { base: u32 };
pub const ContextArgs = shared.ContextArgs;
pub const AttentionArgs = extern struct { committed: u32, ring: u32, local: u32, from: u32 };
pub const UnitsArgs = shared.UnitsArgs;
/// The keys a threadgroup of the tensor-unit attention takes: a multiple of 64.
pub const units_chunk = shared.units_chunk;
pub const TokenArgs = extern struct { token: u32 };
pub const CountArgs = shared.CountArgs;
pub const BaseArgs = shared.BaseArgs;
pub const LogitsArgs = extern struct { count: u32, phi_stride: u32 };
pub const ResidualArgs = shared.ResidualArgs;

pub const roundBf16 = shared.roundBf16;
pub const ropeRotateHalf = shared.ropeRotateHalf;
pub const recurrentBlend = shared.recurrentBlend;
pub const foldedLogit = shared.foldedLogit;

pub const Kind = enum {
    init_rows,
    fuse_taps,
    block_qkv,
    context_kv,
    attention,
    residual_norm,
    swiglu,
    kappa,
    recurrent,
    base,
    logits,

    pub fn symbol(k: Kind) []const u8 {
        return switch (k) {
            .init_rows => "tf_ink2_dspark_init_rows",
            .fuse_taps => "tf_ink2_dspark_fuse_taps",
            .block_qkv => "tf_ink2_dspark_block_qkv",
            .context_kv => "tf_ink2_dspark_context_kv",
            .attention => "tf_ink2_dspark_attention",
            .residual_norm => "tf_ink2_dspark_residual_norm",
            .swiglu => "tf_ink2_dspark_swiglu",
            .kappa => "tf_ink2_dspark_kappa",
            .recurrent => "tf_ink2_dspark_recurrent",
            .base => "tf_ink2_dspark_base",
            .logits => "tf_ink2_dspark_logits",
        };
    }
    pub fn label(k: Kind) []const u8 {
        return switch (k) {
            inline else => |v| std.fmt.comptimePrint("metal inkling2 dspark {s} {s}", .{ @tagName(v), comptime v.symbol() }),
        };
    }
};

pub const Pipelines = struct {
    init_rows: mtl.Pipeline,
    fuse_taps: mtl.Pipeline,
    block_qkv: mtl.Pipeline,
    context_kv: mtl.Pipeline,
    attention: mtl.Pipeline,
    residual_norm: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    kappa: mtl.Pipeline,
    recurrent: mtl.Pipeline,
    base: mtl.Pipeline,
    logits: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.inkling2_dspark);
    }
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var out: Pipelines = undefined;
        var loaded: usize = 0;
        errdefer inline for (@typeInfo(Pipelines).@"struct".field_names, 0..) |name, i| {
            if (loaded > i) @field(out, name).deinit();
        };
        inline for (@typeInfo(Pipelines).@"struct".field_names, 0..) |name, i| {
            @field(out, name) = try mtl.Pipeline.init(device, lib, @as(Kind, @fromBackingInt(@intCast(i))).symbol(), false);
            loaded += 1;
        }
        return out;
    }
    pub fn deinit(p: *Pipelines) void {
        inline for (@typeInfo(Pipelines).@"struct".field_names) |name| @field(p, name).deinit();
        p.* = undefined;
    }
};

/// The greedy chain's two kernels, outside `Pipelines`: its entries are the block's `Kind`s one for one.
pub const Chain = struct {
    step: mtl.Pipeline,
    pick: mtl.Pipeline,
    pick_conf: ?mtl.Pipeline = null, // TF_INK_DRAFT_CONF: the pick with its chance and lead

    pub fn load(device: mtl.Device, text: []const u8) !Chain {
        return loadWith(device, text, false);
    }
    pub fn loadWith(device: mtl.Device, text: []const u8, conf: bool) !Chain {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const step = try mtl.Pipeline.init(device, lib, "tf_ink2_dspark_chain_step", false);
        errdefer step.deinit();
        const pick = try mtl.Pipeline.init(device, lib, "tf_ink2_dspark_chain_pick", false);
        errdefer pick.deinit();
        return .{ .step = step, .pick = pick, .pick_conf = if (conf) try mtl.Pipeline.init(device, lib, "tf_ink2_dspark_chain_pick_conf", false) else null };
    }
    pub fn deinit(c: *Chain) void {
        if (c.pick_conf) |*p| p.deinit();
        c.pick.deinit();
        c.step.deinit();
        c.* = undefined;
    }
};

pub const Units = shared.Units;
pub const unitsSpan = shared.unitsSpan;
pub const unitsBytes = shared.unitsBytes;

const bind = shared.bind;
const groups = shared.groups;
const threads = shared.threads;

/// Row zero copies the target's normalized anchor; the other seven rows copy the raw mask embedding.
pub fn initializeRows(p: *const Pipelines, e: mtl.ComputeEncoder, anchor: Ref, mask_embed: Ref, out: Ref) void {
    e.setPipeline(p.init_rows);
    bind(e, &.{ anchor, mask_embed, out });
    groups(e, block_rows, 256);
}

/// Input taps are [row][tap][H], output c is [fusion][row][H], and newest_f is one [H] row.
pub fn fuseTaps(p: *const Pipelines, e: mtl.ComputeEncoder, taps: Ref, fuse_weight: Ref, norm_weight: Ref, c: Ref, newest_f: Ref, rows: u32) void {
    std.debug.assert(rows > 0);
    e.setPipeline(p.fuse_taps);
    bind(e, &.{ taps, fuse_weight, norm_weight, c, newest_f });
    e.setValue(CountArgs{ .count = rows }, 5);
    groups(e, 4 * @as(usize, rows), 256);
}

/// Raw projections become per-head RMS-normalized rotate-half Q/K and an unchanged BF16 V.
pub fn blockQkv(p: *const Pipelines, e: mtl.ComputeEncoder, q_raw: Ref, k_raw: Ref, v_raw: Ref, q_norm: Ref, k_norm: Ref, q: Ref, k: Ref, v: Ref, base_position: u32) void {
    e.setPipeline(p.block_qkv);
    bind(e, &.{ q_raw, k_raw, v_raw, q_norm, k_norm, q, k, v });
    e.setValue(PositionArgs{ .base = base_position }, 8);
    groups(e, 8 * 40, 128);
}

/// Context K/V is written at absolute-position modulo ring_capacity for committed rows only.
pub fn commitContext(p: *const Pipelines, e: mtl.ComputeEncoder, k_raw: Ref, v_raw: Ref, k_norm_ctx: Ref, keys: Ref, values: Ref, base_position: u32, rows: u32, ring_capacity: u32) void {
    std.debug.assert(rows > 0 and ring_capacity > 0);
    e.setPipeline(p.context_kv);
    bind(e, &.{ k_raw, v_raw, k_norm_ctx, keys, values });
    e.setValue(ContextArgs{ .base = base_position, .rows = rows, .ring = ring_capacity }, 5);
    groups(e, @as(usize, rows) * 8, 128);
}

/// Scores is FP32 scratch sized 8*24*(retained_context+8); global layers retain all context.
pub fn attend(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, block_k: Ref, block_v: Ref, context_k: Ref, context_v: Ref, scores: Ref, out: Ref, committed: u32, ring_capacity: u32, local: bool, from: u32) void {
    std.debug.assert(ring_capacity > 0 and from <= committed);
    e.setPipeline(p.attention);
    bind(e, &.{ q, block_k, block_v, context_k, context_v, scores, out });
    e.setValue(AttentionArgs{ .committed = committed, .ring = ring_capacity, .local = @intFromBool(local), .from = from }, 7);
    groups(e, 8 * 24, 128);
}

pub const attendUnits = shared.attendUnits;
pub const mergeUnits = shared.mergeUnits;

/// Normalization consumes the FP32 residual sum, independently of the rounded BF16 residual store.
pub fn residualNorm(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, residual: Ref, weight: Ref, new_residual: Ref, normalized: Ref, rows: u32, init: bool) void {
    std.debug.assert(rows > 0);
    e.setPipeline(p.residual_norm);
    bind(e, &.{ x, residual, weight, new_residual, normalized });
    e.setValue(ResidualArgs{ .init = @intFromBool(init) }, 5);
    groups(e, rows, 256);
}

/// Gate and up projections are BF16 rows with 9216 entries; only this SwiGLU product is stored here.
pub fn swiglu(p: *const Pipelines, e: mtl.ComputeEncoder, gate: Ref, up: Ref, out: Ref, count: u32) void {
    std.debug.assert(count == 8 * intermediate);
    e.setPipeline(p.swiglu);
    bind(e, &.{ gate, up, out });
    e.setValue(CountArgs{ .count = count }, 3);
    threads(e, count, 256);
}

/// Kappa is FP32 [rows][768], using RNN columns 512..2815 for y and 2816..5119 for newest_f.
pub fn kappa(p: *const Pipelines, e: mtl.ComputeEncoder, y: Ref, newest_f: Ref, rnn_weight: Ref, rnn_bias: Ref, out: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and rows <= 7);
    e.setPipeline(p.kappa);
    bind(e, &.{ y, newest_f, rnn_weight, rnn_bias, out });
    e.setValue(CountArgs{ .count = rows }, 5);
    threads(e, @as(usize, rows) * rnn_width, 256);
}

/// One recurrent step writes rounded Z, the next BF16 state and BF16 lambda for rows 1..7 in turn.
pub fn recurrentStep(p: *const Pipelines, e: mtl.ComputeEncoder, state: Ref, kappa_row: Ref, rnn_weight: Ref, markov_w1: Ref, z: Ref, next_state: Ref, lambda: Ref, previous_token: u32) void {
    e.setPipeline(p.recurrent);
    bind(e, &.{ state, kappa_row, rnn_weight, markov_w1, z, next_state, lambda });
    e.setValue(TokenArgs{ .token = previous_token }, 7);
    threads(e, rank, 256);
}

/// recurrentStep on the token `held[step]` holds: the chain's previous draft, read on the GPU.
pub fn chainStep(c: *const Chain, e: mtl.ComputeEncoder, state: Ref, kappa_row: Ref, rnn_weight: Ref, markov_w1: Ref, z: Ref, next_state: Ref, lambda: Ref, held: Ref, step: u32) void {
    e.setPipeline(c.step);
    bind(e, &.{ state, kappa_row, rnn_weight, markov_w1, z, next_state, lambda });
    e.setValue(TokenArgs{ .token = step }, 7);
    e.setBuffer(held.buf, held.off, 8);
    threads(e, rank, 256);
}

/// held[step + 1] = the first greatest of a row of final logits: one threadgroup of 1,024.
pub fn chainPick(c: *const Chain, e: mtl.ComputeEncoder, logits: Ref, held: Ref, step: u32) void {
    e.setPipeline(c.pick);
    bind(e, &.{ logits, held });
    e.setValue(TokenArgs{ .token = step }, 2);
    groups(e, 1, 1024);
}

/// chainPick, also writing conf[2 * step] = the pick's chance and conf[2 * step + 1] = its lead (TF_INK_DRAFT_CONF).
pub fn chainPickConf(c: *const Chain, e: mtl.ComputeEncoder, logits: Ref, held: Ref, conf: Ref, step: u32) void {
    e.setPipeline(c.pick_conf.?);
    bind(e, &.{ logits, held });
    e.setValue(TokenArgs{ .token = step }, 2);
    e.setBuffer(conf.buf, conf.off, 3);
    groups(e, 1, 1024);
}

/// Raw U*y rows round once to BF16, with no target unembedding softcap.
pub fn base(p: *const Pipelines, e: mtl.ComputeEncoder, unembed: Ref, y: Ref, out: Ref, rows: u32, vocabulary_count: u32) void {
    std.debug.assert(rows > 0 and vocabulary_count > 0 and vocabulary_count <= vocab);
    e.setPipeline(p.base);
    bind(e, &.{ unembed, y, out });
    e.setValue(BaseArgs{ .rows = rows, .vocab = vocabulary_count }, 3);
    std.debug.assert(rows <= 7);
    groups(e, (@as(usize, vocabulary_count) + 7) / 8, 256);
}
/// Folded Phi/beta correction and target-style 30 tanh softcap, restricted to Mini's 200058 logits.
pub fn finalLogits(p: *const Pipelines, e: mtl.ComputeEncoder, base_values: Ref, phi: Ref, beta: Ref, lambda: Ref, out: Ref) void {
    e.setPipeline(p.logits);
    bind(e, &.{ base_values, phi, beta, lambda, out });
    e.setValue(LogitsArgs{ .count = vocab, .phi_stride = phi_stride }, 5);
    threads(e, vocab, 256);
}
