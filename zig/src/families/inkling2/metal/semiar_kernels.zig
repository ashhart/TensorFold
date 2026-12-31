//! Semi-AR drafter on Metal: the BF16 path's pipelines, the arguments its kernels bind and its launch bindings.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_metal");
const abi = @import("semiar_abi.zig");
const c = @import("../semiar_config.zig");
const mask = @import("semiar_mask.zig");
const head = @import("semiar_head.zig");
const storage = @import("semiar_storage.zig");

pub const Ref = @import("inkling2_metal_ref").Ref;

/// Chunks the top-16 merge holds in one threadgroup, at most.
pub const top16_max_chunks: usize = 128;

pub const NormArgs = extern struct { width: u32, eps: f32 };
pub const GemmArgs = extern struct { rows: u32, cols: u32, depth: u32 };
pub const ActArgs = extern struct { cols: u32 };
pub const RopeArgs = extern struct { eps: f32, log_theta: f32 };
pub const CtxArgs = extern struct { eps: f32, log_theta: f32, first: u32, layer: u32 };
pub const TopArgs = extern struct { cols: u32 };
pub const MergeArgs = extern struct { chunks: u32, hot: u32 };

/// One stream's attention over its context: where the pass's rows sit, and which committed rows it reads or saves.
pub const AttnArgs = extern struct {
    /// The position of the pass's first row.
    anchor: u32,
    /// The position of the stream's oldest committed row.
    from: u32,
    layer: u32,
    /// Rows the pass fills for the stream, as `semiar_mask.passRows` counts them.
    rows: u32,
    /// Rows of an earlier block the pass keeps as committed keys.
    committed: u32 = 0,
    /// Whether the pass saves its first block's keys and values into the carry.
    save: u32 = 0,
    scale: f32 = 1.0 / @sqrt(@as(f32, c.head_dim)),
    pad: u32 = 0,

    /// The attention of `pass` at `anchor`: its rows and committed block, saving when a third pass follows.
    pub fn forPass(pass: u32, anchor: u32, from: u32, layer: u32, saves: bool) AttnArgs {
        return .{
            .anchor = anchor,
            .from = from,
            .layer = layer,
            .rows = @intCast(mask.passRows(pass)),
            .committed = @intCast(mask.committedRows(pass)),
            .save = @intFromBool(saves),
        };
    }
};

comptime {
    std.debug.assert(@sizeOf(NormArgs) == 8 and @sizeOf(GemmArgs) == 12 and @sizeOf(ActArgs) == 4);
    std.debug.assert(@sizeOf(RopeArgs) == 8 and @sizeOf(CtxArgs) == 16 and @sizeOf(TopArgs) == 4);
    std.debug.assert(@sizeOf(MergeArgs) == 8 and @sizeOf(AttnArgs) == 32 and @alignOf(AttnArgs) == 4);
}

/// log2 of the RoPE theta, as the shaders rotate by it.
pub fn log_theta() f32 {
    return @floatCast(@log2(c.theta));
}

/// The BF16 path's kernels, as `semiar_walk.metal`, `semiar_dense.metal` and `semiar_attention.metal` define them.
pub const Op = enum {
    tok_inject,
    conv_carry,
    norm_slice,
    select,
    land,
    embed,
    norm,
    conv,
    gemm,
    gemm_f32,
    gemm_m16,
    swiglu,
    block_qkv,
    ctx_kv,
    attn_part,
    attn_block,
    attn_merge,
    top16_part,
    top16_merge,

    /// The library file a kernel is defined in, which its launch record names.
    pub const Group = enum { walk, dense, attention };

    pub fn group(op: Op) Group {
        return switch (op) {
            .tok_inject, .conv_carry, .norm_slice, .select, .land => .walk,
            .embed, .norm, .conv, .gemm, .gemm_f32, .gemm_m16, .swiglu => .dense,
            else => .attention,
        };
    }

    pub fn symbol(op: Op) [:0]const u8 {
        return switch (op) {
            inline else => |tag| "tf_ink2_semiar_" ++ @tagName(tag),
        };
    }

    /// The kernel's name in the launch registry: its family, its library file and its symbol.
    pub fn label(op: Op) []const u8 {
        return switch (op) {
            inline else => |tag| "metal inkling2 semiar " ++ @tagName(comptime tag.group()) ++ " " ++ @tagName(tag) ++ " " ++ comptime tag.symbol(),
        };
    }

    /// Threads a threadgroup is dispatched with, which the kernel's declaration reserves.
    pub fn threads(op: Op) u32 {
        return switch (op) {
            .land => 32,
            .block_qkv, .ctx_kv => 64,
            .attn_merge => 128,
            .attn_block => 512,
            else => 256,
        };
    }

    /// Bytes of threadgroup storage the compiled kernel takes, as its declaration sizes them.
    pub fn threadgroup_bytes(op: Op) u32 {
        return switch (op) {
            .norm_slice, .embed, .norm => 32,
            .select => 1296,
            .block_qkv, .ctx_kv => 16,
            .attn_part, .attn_block => 8704,
            .top16_part => 16480,
            .top16_merge => 16608,
            else => 0,
        };
    }
};

/// The compile options of the libraries that round their own sums: MLX's language, with precise fp32 functions.
pub fn precise() mtl.CompileOptions {
    return .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise };
}

pub const Pipelines = struct {
    array: [std.enums.values(Op).len]mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.inkling2_semiar);
    }

    /// Every kernel of `text`, compiled as the production library is; a source control alters the text.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, precise());
        defer lib.deinit();
        var out: Pipelines = undefined;
        var made: usize = 0;
        errdefer for (out.array[0..made]) |pipeline| pipeline.deinit();
        inline for (std.enums.values(Op)) |op| {
            out.array[@backingInt(op)] = try mtl.Pipeline.init(device, lib, op.symbol(), false);
            made += 1;
        }
        return out;
    }

    pub fn get(p: *const Pipelines, op: Op) mtl.Pipeline {
        return p.array[@backingInt(op)];
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.array) |pipeline| pipeline.deinit();
        p.* = undefined;
    }
};

fn bind(e: anytype, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

fn launch(e: anytype, count: usize, op: Op) void {
    e.dispatchGroups(mtl.Size.of(count, 1, 1), mtl.Size.of(op.threads(), 1, 1));
}

/// Each of `streams` streams' sixteen rows: the token injector's blend over its eight drafted rows, then eight masks.
pub fn tokInject(
    comptime E: type,
    p: *const Pipelines,
    e: E,
    streams: u32,
    mask_embedding: Ref,
    token_embedding: Ref,
    token_projection: Ref,
    token_gate: Ref,
    mask_gate: Ref,
    out: Ref,
    skip_slot0: bool,
) void {
    const a: abi.Args = .{ .skip_slot0 = @intFromBool(skip_slot0) };
    e.setPipeline(p.get(.tok_inject));
    bind(e, &.{ mask_embedding, token_embedding, token_projection, token_gate, mask_gate, out });
    e.setValue(a, 6);
    launch(e, streams * 2 * c.block_size, .tok_inject);
}

/// The two-tap conv across a block boundary for each of `streams` streams' sixteen rows, with the carry `args` names.
pub fn convCarry(comptime E: type, p: *const Pipelines, e: E, streams: u32, z: Ref, dyn: Ref, base: Ref, out: Ref, carry: Ref, args: abi.Args) void {
    e.setPipeline(p.get(.conv_carry));
    bind(e, &.{ z, dyn, base, out, carry });
    e.setValue(args, 5);
    launch(e, streams * 2 * c.block_size, .conv_carry);
}

/// The RMS norm of `dst_rows` rows of each stream, taken `src_off` rows into every `src_stride` rows of `x`.
pub fn normSlice(comptime E: type, p: *const Pipelines, e: E, streams: u32, x: Ref, w: Ref, out: Ref, src_stride: u32, src_off: u32, dst_rows: u32) void {
    const a: abi.Args = .{ .src_stride = src_stride, .src_off = src_off, .dst_rows = dst_rows };
    e.setPipeline(p.get(.norm_slice));
    bind(e, &.{ x, w, out });
    e.setValue(a, 3);
    launch(e, streams * dst_rows, .norm_slice);
}

/// One threadgroup a stream: the walk over the pass's drafted rows, greedy or keyed by `args.add`.
pub fn select(comptime E: type, p: *const Pipelines, e: E, streams: u32, ids: Ref, cand: Ref, g: Ref, pred: Ref, succ: Ref, walks: Ref, keys: Ref, args: abi.Args) void {
    e.setPipeline(p.get(.select));
    bind(e, &.{ ids, cand, g, pred, succ, walks, keys });
    e.setValue(args, 7);
    launch(e, streams, .select);
}

/// The landing step after each stream's walk; `calibrated` gates the continuation on the calibrated reach.
pub fn land(comptime E: type, p: *const Pipelines, e: E, streams: u32, walks: Ref, headers: Ref, chances: Ref, calibrated: bool) void {
    const a: abi.Args = .{ .add = @intFromBool(calibrated) };
    e.setPipeline(p.get(.land));
    bind(e, &.{ walks, headers, chances });
    e.setValue(a, 3);
    launch(e, streams, .land);
}

/// `rows` token embeddings under the target's norm of `eps`, which may be the drafter's own.
pub fn embed(comptime E: type, p: *const Pipelines, e: E, rows: u32, table: Ref, weight: Ref, ids: Ref, out: Ref, eps: f32) void {
    const a: NormArgs = .{ .width = c.hidden, .eps = eps };
    e.setPipeline(p.get(.embed));
    bind(e, &.{ table, weight, ids, out });
    e.setValue(a, 4);
    launch(e, rows, .embed);
}

/// The drafter's RMS norm of `rows` rows.
pub fn norm(comptime E: type, p: *const Pipelines, e: E, rows: u32, x: Ref, w: Ref, out: Ref) void {
    const a: NormArgs = .{ .width = c.hidden, .eps = @floatCast(c.eps) };
    e.setPipeline(p.get(.norm));
    bind(e, &.{ x, w, out });
    e.setValue(a, 3);
    launch(e, rows, .norm);
}

/// The first pass's conv over eight-row blocks: the kernel pair `which`, adding into `out` when `add` is set.
pub fn conv(comptime E: type, p: *const Pipelines, e: E, rows: u32, z: Ref, dyn: Ref, base: Ref, out: Ref, which: u32, add: bool) void {
    // A row's dynamic kernels hold two pairs, one a conv side; a third pair would read the next row's.
    std.debug.assert(which < 2);
    const a: abi.Args = .{ .which = which, .add = @intFromBool(add) };
    e.setPipeline(p.get(.conv));
    bind(e, &.{ z, dyn, base, out });
    e.setValue(a, 4);
    launch(e, rows, .conv);
}

fn gemmLaunch(e: anytype, op: Op, a: GemmArgs) void {
    e.setValue(a, 3);
    const columns = (@as(usize, a.cols) + 7) / 8;
    if (op == .gemm_m16) {
        e.dispatchGroups(mtl.Size.of(columns, 1, 1), mtl.Size.of(op.threads(), 1, 1));
    } else {
        e.dispatchGroups(mtl.Size.of(columns, (@as(usize, a.rows) + 7) / 8, 1), mtl.Size.of(op.threads(), 1, 1));
    }
}

/// Y[rows, cols] = X[rows, depth] * W[cols, depth]^T in BF16; sixteen rows take the kernel that reads each weight once.
pub fn gemm(comptime E: type, p: *const Pipelines, e: E, rows: u32, cols: u32, depth: u32, x: Ref, w: Ref, y: Ref) void {
    const a: GemmArgs = .{ .rows = rows, .cols = cols, .depth = depth };
    const op: Op = if (rows == 16) .gemm_m16 else .gemm;
    e.setPipeline(p.get(op));
    bind(e, &.{ x, w, y });
    gemmLaunch(e, op, a);
}

/// The same projection with its sums left as f32.
pub fn gemmF32(comptime E: type, p: *const Pipelines, e: E, rows: u32, cols: u32, depth: u32, x: Ref, w: Ref, y: Ref) void {
    const a: GemmArgs = .{ .rows = rows, .cols = cols, .depth = depth };
    e.setPipeline(p.get(.gemm_f32));
    bind(e, &.{ x, w, y });
    gemmLaunch(e, .gemm_f32, a);
}

/// The SwiGLU of `rows` rows' gate and up projections, `cols` wide.
pub fn swiglu(comptime E: type, p: *const Pipelines, e: E, rows: u32, cols: u32, gate: Ref, up: Ref, out: Ref) void {
    const a: ActArgs = .{ .cols = cols };
    e.setPipeline(p.get(.swiglu));
    bind(e, &.{ gate, up, out });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(rows, (@as(usize, cols) + 1023) / 1024, 1), mtl.Size.of(Op.swiglu.threads(), 1, 1));
}

/// Each of `rows` pass rows' queries, keys and values: the key and query norms, and the rotation at the row's position.
pub fn blockQkv(comptime E: type, p: *const Pipelines, e: E, rows: u32, q_raw: Ref, k_raw: Ref, v_raw: Ref, q_norm: Ref, k_norm: Ref, pos: Ref, q: Ref, kb: Ref, vb: Ref) void {
    const a: RopeArgs = .{ .eps = @floatCast(c.eps), .log_theta = log_theta() };
    e.setPipeline(p.get(.block_qkv));
    bind(e, &.{ q_raw, k_raw, v_raw, q_norm, k_norm, pos, q, kb, vb });
    e.setValue(a, 9);
    e.dispatchGroups(mtl.Size.of(rows, c.q_heads + c.kv_heads, 1), mtl.Size.of(Op.block_qkv.threads(), 1, 1));
}

/// An ingest chunk's `rows` keys and values of one layer, rotated from position `first` into the stream's window.
pub fn ctxKv(comptime E: type, p: *const Pipelines, e: E, rows: u32, first: u32, layer: u32, k_raw: Ref, v_raw: Ref, k_norm: Ref, window: Ref) void {
    const a: CtxArgs = .{ .eps = @floatCast(c.eps), .log_theta = log_theta(), .first = first, .layer = layer };
    e.setPipeline(p.get(.ctx_kv));
    bind(e, &.{ k_raw, v_raw, k_norm, window });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(rows, c.kv_heads, 1), mtl.Size.of(Op.ctx_kv.threads(), 1, 1));
}

fn attention(e: anytype, q: Ref, kb: Ref, vb: Ref, window: Ref, carry: ?Ref, pm: Ref, pl: Ref, pacc: Ref, args: AttnArgs, op: Op) void {
    if (carry) |saved| {
        bind(e, &.{ q, kb, vb, window, saved, pm, pl, pacc });
        e.setValue(args, 8);
    } else {
        bind(e, &.{ q, kb, vb, window, pm, pl, pacc });
        e.setValue(args, 7);
    }
    e.dispatchGroups(mtl.Size.of(1, c.kv_heads, storage.attn_chunks), mtl.Size.of(op.threads(), 1, 1));
}

/// The first pass's attention of one stream over its window and its block: sixteen context splits a query.
pub fn attnPart(comptime E: type, p: *const Pipelines, e: E, q: Ref, kb: Ref, vb: Ref, window: Ref, pm: Ref, pl: Ref, pacc: Ref, args: AttnArgs) void {
    e.setPipeline(p.get(.attn_part));
    attention(e, q, kb, vb, window, null, pm, pl, pacc, args, .attn_part);
}

/// A later pass's block-causal attention of one stream, over its window, the carry's committed block and its rows.
pub fn attnBlock(comptime E: type, p: *const Pipelines, e: E, q: Ref, kb: Ref, vb: Ref, window: Ref, carry: Ref, pm: Ref, pl: Ref, pacc: Ref, args: AttnArgs) void {
    e.setPipeline(p.get(.attn_block));
    attention(e, q, kb, vb, window, carry, pm, pl, pacc, args, .attn_block);
}

/// The sixteen context splits of each of `rows` rows' queries merged into BF16 attention rows.
pub fn attnMerge(comptime E: type, p: *const Pipelines, e: E, rows: u32, pm: Ref, pl: Ref, pacc: Ref, out: Ref) void {
    e.setPipeline(p.get(.attn_merge));
    bind(e, &.{ pm, pl, pacc, out });
    e.dispatchGroups(mtl.Size.of(rows, c.q_heads, 1), mtl.Size.of(Op.attn_merge.threads(), 1, 1));
}

/// A drafted row's top-16 over `cols` head scores; `hot_ids` maps a column to its token when `mapped`.
pub fn top16(comptime E: type, p: *const Pipelines, e: E, rows: u32, cols: u32, logits: Ref, pv: Ref, pi: Ref, hot_ids: Ref, mapped: bool, cand: Ref) void {
    const chunks = (@as(usize, cols) + head.chunk - 1) / head.chunk;
    std.debug.assert(chunks > 0 and chunks <= top16_max_chunks);
    const part: TopArgs = .{ .cols = cols };
    e.setPipeline(p.get(.top16_part));
    bind(e, &.{ logits, pv, pi });
    e.setValue(part, 3);
    e.dispatchGroups(mtl.Size.of(rows, chunks, 1), mtl.Size.of(Op.top16_part.threads(), 1, 1));
    e.barrier();
    const merge: MergeArgs = .{ .chunks = @intCast(chunks), .hot = @intFromBool(mapped) };
    e.setPipeline(p.get(.top16_merge));
    // Unmapped, `hot_ids` is the scratch's stand-in: the kernel takes its column as the token.
    bind(e, &.{ pv, pi, hot_ids, cand });
    e.setValue(merge, 4);
    launch(e, rows, .top16_merge);
}
