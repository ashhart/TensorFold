//! Official Hy4-flash-FP8 (W8A16) checkpoint tensor map; each projection's format comes from its stored tensors.
const std = @import("std");
const core = @import("core");
const config = @import("config.zig");
const engram = @import("engram.zig");
const ep = @import("engram_fp8.zig");

const Text = config.Text;
const Tensor = core.checkpoint.Tensor;
const Checkpoint = core.checkpoint.Checkpoint;
const fp8 = core.quant.fp8;
const bfr = core.bf16_round;

/// A ModelOpt NVFP4 build's MLP tensors; everything else maps as the FP8 release's does.
pub const nvfp4 = @import("fp8_weights_nvfp4.zig");
pub const Stored = nvfp4.Stored;

/// A projection [n, k] as stored: bf16, block-FP8 e4m3, or MLX affine (4/6/8-bit g64).
pub const Proj = union(enum) {
    bf16: Tensor,
    fp8: fp8.Host,
    affine: core.quant.mlx.Host,

    pub fn rows(p: Proj) usize {
        return switch (p) {
            .bf16 => |t| t.dim(0),
            .fp8 => |f| f.weight.dim(0),
            .affine => |a| a.words.dim(0),
        };
    }

    pub fn cols(p: Proj) usize {
        return switch (p) {
            .bf16 => |t| t.dim(1),
            .fp8 => |f| f.weight.dim(1),
            .affine => |a| a.scales.dim(1) * a.group,
        };
    }
};

/// Top-level `lm_head` projection: bf16/f32 tensor, or MLX affine g64.
pub const HeadProj = union(enum) {
    tensor: Tensor,
    affine: core.quant.mlx.Host,
};

/// Unpacks one MLX affine group (`group` values starting at column `col0`) of a packed U32 row into fp32.
pub fn unpackAffineGroup(words_row: []const u8, bits: u8, col0: usize, group: usize, scale_bf16: u16, bias_bf16: u16, out: []f32) void {
    const s = bfr.value(scale_bf16);
    const b = bfr.value(bias_bf16);
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    for (0..group) |i| {
        const bit = (col0 + i) * bits;
        const wi = bit / 32;
        const sh: u5 = @intCast(bit % 32);
        var w = std.mem.readInt(u32, words_row[wi * 4 ..][0..4], .little) >> sh;
        if (@as(usize, sh) + bits > 32) {
            w |= std.mem.readInt(u32, words_row[(wi + 1) * 4 ..][0..4], .little) << @intCast(32 - @as(usize, sh));
        }
        const q: f32 = @floatFromInt(w & mask);
        out[i] = q * s + b;
    }
}

/// Encodes one 64-element dequantized group as E4M3FN codes + per-group fp32 `scale_inv` (`code * scale ≈ val`).
pub fn affineGroupToFp8(vals: *const [64]f32, codes_out: *[64]u8, scale_out: *f32) void {
    var amax: f32 = 0.0;
    for (vals) |v| amax = @max(amax, @abs(v));
    const scale: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
    const inv: f32 = if (amax > 0.0) 1.0 / scale else 0.0;
    for (0..64) |j| {
        codes_out[j] = ep.e4m3Rne(std.math.clamp(vals[j] * inv, -448.0, 448.0));
    }
    scale_out.* = scale;
}

/// Dequantizes row `r` columns `[col_lo .. col_lo + col_len)` of an MLX affine g64 matrix into BF16 words.
pub fn dequantAffineRow(aff: core.quant.mlx.Host, r: usize, col_lo: usize, col_len: usize, out_bf16: []u16) void {
    std.debug.assert(aff.group == 64 and col_lo % 64 == 0 and col_len % 64 == 0 and out_bf16.len == col_len);
    const ng_all = aff.scales.dim(1);
    const row_w_bytes = aff.words.dim(1) * 4;
    const w_row = aff.words.bytes[r * row_w_bytes ..][0..row_w_bytes];
    const g0 = col_lo / 64;
    const ng = col_len / 64;
    var vals: [64]f32 = undefined;
    for (0..ng) |gi| {
        const sg = r * ng_all + g0 + gi;
        const s16 = std.mem.readInt(u16, aff.scales.bytes[sg * 2 ..][0..2], .little);
        const b16 = std.mem.readInt(u16, aff.biases.bytes[sg * 2 ..][0..2], .little);
        unpackAffineGroup(w_row, aff.bits, (g0 + gi) * 64, 64, s16, b16, &vals);
        for (0..64) |j| out_bf16[gi * 64 + j] = bfr.bits(vals[j]);
    }
}

/// Reads an MLX affine triple (`prefix.{weight,scales,biases}`) with logical shape `[n, k]` and `group`.
pub fn readAffine(ck: *Checkpoint, prefix: []const u8, n: usize, k: usize, group: u16) !core.quant.mlx.Host {
    if (k == 0 or k % group != 0) return error.UnsupportedQuantization;
    var buf: [224]u8 = undefined;
    const wname = try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix});
    const w = try ck.get(wname);
    if (w.dtype != .u32 or w.rank != 2 or w.dim(0) != n) return error.UnexpectedTensor;
    const bits_u = (w.dim(1) * 32) / k;
    if ((bits_u != 4 and bits_u != 6 and bits_u != 8) or w.dim(1) != k * bits_u / 32) return error.UnsupportedQuantization;
    const sname = try std.fmt.bufPrint(&buf, "{s}.scales", .{prefix});
    const scales = try ck.expect(sname, .bf16, &.{ n, k / group });
    const bname = try std.fmt.bufPrint(&buf, "{s}.biases", .{prefix});
    const biases = try ck.expect(bname, .bf16, &.{ n, k / group });
    return .{ .words = w, .scales = scales, .biases = biases, .bits = @intCast(bits_u), .group = group };
}

/// Reads projection `prefix` `[n, k]` as stored: bf16, block-FP8 e4m3, or MLX affine g64.
pub fn readProj(ck: *Checkpoint, prefix: []const u8, n: usize, k: usize) !Proj {
    var buf: [224]u8 = undefined;
    const wname = try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix});
    const w = try ck.get(wname);
    return switch (w.dtype) {
        .bf16 => blk: {
            const sname = try std.fmt.bufPrint(&buf, "{s}.weight_scale_inv", .{prefix});
            if (ck.has(sname)) return error.UnexpectedTensor;
            const wname2 = try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix});
            break :blk .{ .bf16 = try ck.expect(wname2, .bf16, &.{ n, k }) };
        },
        .f8_e4m3 => .{ .fp8 = try fp8.read(ck, prefix, n, k, .bf16, null) },
        .u32 => .{ .affine = try readAffine(ck, prefix, n, k, 64) },
        else => error.UnsupportedQuantization,
    };
}

/// One iHC site: fn [2*hc, hc*hidden] fp32, base [2*hc] fp32, scale [2] fp32 (pre, post).
pub const Hc = struct { fn_: Tensor, base: Tensor, scale: Tensor };

pub const Indexer = struct {
    query: Proj,
    head_weights: Proj,
    token_key: Proj,
    token_key_norm: Tensor,
    values: Tensor,
    gates: Tensor,
    key_norm: Tensor,
    ape: Tensor,
};

pub const Attn = struct {
    q_a: Proj,
    q_a_norm: Tensor,
    q_b: Proj,
    kv_a: Proj,
    kv_a_norm: Tensor,
    kv_b: Proj,
    gate: Proj,
    o: Proj,
    post_norm: Tensor,
    sinks: Tensor,
    indexer: ?Indexer,
};

pub const Dense = struct { gate: Proj, up: Proj, down: Proj, post_norm: Tensor };

pub const Moe = struct {
    router: Tensor,
    bias: Tensor,
    latent_down: Proj,
    latent_up: Proj,
    gate_up: Tensor,
    gate_up_s: Tensor,
    down: Tensor,
    down_s: Tensor,
    shared: Dense,
};

pub const Bf16Moe = struct {
    router: Tensor,
    bias: Tensor,
    latent_down: Proj,
    latent_up: Proj,
    gate_up: Tensor,
    down: Tensor,
    shared: Dense,
};

pub const QuantMoe = struct {
    router: Tensor,
    bias: Tensor,
    latent_down: Proj,
    latent_up: Proj,
    shared: Dense,
    ck: *Checkpoint,
    layer: usize,
    experts: usize,
    width: usize,
    latent: usize,
};

pub const Engram = struct {
    table: Tensor, // bf16 [rows, 96], NVFP4 e4m3 [rows, 96], or MLX affine u32 [rows, 96*bits/32]
    table_scale: ?Tensor = null, // NVFP4 bf16 [rows] or MLX affine bf16 [rows, 3]
    table_bias: ?Tensor = null, // MLX affine bf16 [rows, 3]
    map: Tensor,
    head_norms: [engram.columns]Tensor,
    value: Proj,
    value_bias: Tensor,
    keys: [4]Proj,
    key_biases: [4]Tensor,
    norm_keys: [4]Tensor,
    norm_queries: [4]Tensor,
    pre_gamma: Tensor,
    stream_scales: [4]Tensor,
};

pub const Layer = struct {
    input_norm: Tensor,
    post_attn_norm: Tensor,
    hc_attn: Hc,
    hc_mlp: Hc,
    attn: Attn,
    mlp: union(enum) { dense: Dense, moe: Moe, moe_bf16: Bf16Moe, moe_exl3: QuantMoe, moe_fitq2: QuantMoe, dense4: nvfp4.Ffn, moe4: nvfp4.Moe },
    engram: ?Engram,
};

/// The tensors outside the decoder layers; `embed`/`head` bf16, NVFP4 fp32 head, or MLX affine g64.
pub const Top = struct { embed: Proj, norm: Tensor, head: HeadProj, hc_head: Hc };

pub const Map = struct {
    gpa: std.mem.Allocator,
    top: Top,
    layers: []Layer,

    pub fn deinit(m: *Map) void {
        m.gpa.free(m.layers);
        m.* = undefined;
    }
};

const Names = struct {
    ck: *Checkpoint,
    i: usize,
    buf: [192]u8 = undefined,

    fn name(self: *Names, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.bufPrint(&self.buf, "model.layers.{d}." ++ fmt, .{self.i} ++ args);
    }

    fn t(self: *Names, dtype: core.checkpoint.DType, shape: []const usize, comptime fmt: []const u8, args: anytype) !Tensor {
        return self.ck.expect(try self.name(fmt, args), dtype, shape);
    }

    fn bf(self: *Names, shape: []const usize, comptime fmt: []const u8, args: anytype) !Tensor {
        return self.t(.bf16, shape, fmt, args);
    }

    fn f32s(self: *Names, shape: []const usize, comptime fmt: []const u8, args: anytype) !Tensor {
        return self.t(.f32, shape, fmt, args);
    }

    /// An fp32 vector the NVFP4 build may store as bf16 (ModelOpt's export narrows some); loaders widen it exactly.
    fn f32OrBf(self: *Names, shape: []const usize, comptime fmt: []const u8, args: anytype) !Tensor {
        const stored = try self.ck.get(try self.name(fmt, args));
        return self.t(if (stored.dtype == .bf16) .bf16 else .f32, shape, fmt, args);
    }

    /// Read `module` [n, k] in whichever format its tensors store: bf16, block-FP8 e4m3, or MLX affine g64.
    fn proj(self: *Names, n: usize, k: usize, comptime module: []const u8) !Proj {
        return self.projFmt(n, k, module, .{});
    }

    fn projFmt(self: *Names, n: usize, k: usize, comptime fmt: []const u8, args: anytype) !Proj {
        const prefix = try self.name(fmt, args);
        var own: [192]u8 = undefined;
        @memcpy(own[0..prefix.len], prefix);
        return readProj(self.ck, own[0..prefix.len], n, k);
    }

    fn hc(self: *Names, text: Text, comptime site: []const u8) !Hc {
        const m: usize = text.hc_mult;
        const d: usize = text.hidden_size;
        return .{
            .fn_ = try self.f32s(&.{ 2 * m, m * d }, site ++ ".hc_pre.hc_fn", .{}),
            .base = try self.f32s(&.{2 * m}, site ++ ".hc_pre.hc_base", .{}),
            .scale = try self.f32s(&.{2}, site ++ ".hc_pre.hc_scale", .{}),
        };
    }
};

fn attn(nm: *Names, text: Text) !Attn {
    const h = text.headShape(@intCast(nm.i));
    const d: usize = text.hidden_size;
    const p = "self_attn.";
    return .{
        .q_a = try nm.proj(text.q_lora_rank, d, p ++ "q_a_proj"),
        .q_a_norm = try nm.bf(&.{text.q_lora_rank}, p ++ "q_a_layernorm.weight", .{}),
        .q_b = try nm.proj(h.queryRows(), text.q_lora_rank, p ++ "q_b_proj"),
        .kv_a = try nm.proj(@as(usize, text.kv_lora_rank) + h.rotary, d, p ++ "kv_a_proj_with_mqa"),
        .kv_a_norm = try nm.bf(&.{text.kv_lora_rank}, p ++ "kv_a_layernorm.weight", .{}),
        .kv_b = try nm.proj(h.kvRows(), text.kv_lora_rank, p ++ "kv_b_proj"),
        .gate = try nm.proj(@as(usize, h.heads) * h.value, d, p ++ "linear_gate"),
        .o = try nm.proj(d, @as(usize, h.heads) * h.value, p ++ "o_proj"),
        .post_norm = try nm.bf(&.{d}, p ++ "post_proj_norm.weight", .{}),
        .sinks = try nm.f32s(&.{h.heads}, p ++ "learnable_sink_param", .{}),
        .indexer = if (text.layer_types[nm.i] == .deepseek_sparse_attention) try indexer(nm, text) else null,
    };
}

fn indexer(nm: *Names, text: Text) !Indexer {
    const p = "self_attn.compressed_indexer.";
    const n: usize = text.compressed_indexer_head_dim;
    const d: usize = text.hidden_size;
    return .{
        .query = try nm.proj(@as(usize, text.compressed_indexer_num_attention_heads) * n, text.q_lora_rank, p ++ "query_projection"),
        .head_weights = try nm.proj(text.compressed_indexer_num_attention_heads, d, p ++ "head_weight_projection"),
        .token_key = try nm.proj(n, d, p ++ "token_key_projection"),
        .token_key_norm = try nm.bf(&.{n}, p ++ "token_key_norm.weight", .{}),
        .values = try nm.f32s(&.{ n, n }, p ++ "key_value_projection.weight", .{}),
        .gates = try nm.f32s(&.{ n, n }, p ++ "key_gate_projection.weight", .{}),
        .key_norm = try nm.f32OrBf(&.{n}, p ++ "key_norm.weight", .{}),
        .ape = try nm.f32s(&.{ text.compressed_indexer_compress_ratio, n }, p ++ "intra_group_ape", .{}),
    };
}

fn moe(nm: *Names, text: Text) !Moe {
    const e: usize = text.n_routed_experts;
    const w: usize = text.moe_intermediate_size;
    const l: usize = text.routed_expert_hidden_size;
    const d: usize = text.hidden_size;
    const shared_w: usize = @as(usize, text.moe_intermediate_size) * text.n_shared_experts;
    return .{
        .router = try nm.bf(&.{ e, d }, "mlp.gate.weight", .{}),
        .bias = try nm.f32s(&.{e}, "mlp.gate.e_score_correction_bias", .{}),
        .latent_down = try nm.proj(l, d, "mlp.routed_expert_down_proj"),
        .latent_up = try nm.proj(d, l, "mlp.routed_expert_up_proj"),
        .gate_up = try nm.t(.f8_e4m3, &.{ e, 2 * w, l }, "mlp.experts.gate_up_proj", .{}),
        .gate_up_s = try nm.bf(&.{ e, fp8.blocks(2 * w), fp8.blocks(l) }, "mlp.experts.gate_up_proj_scale_inv", .{}),
        .down = try nm.t(.f8_e4m3, &.{ e, l, w }, "mlp.experts.down_proj", .{}),
        .down_s = try nm.bf(&.{ e, fp8.blocks(l), fp8.blocks(w) }, "mlp.experts.down_proj_scale_inv", .{}),
        .shared = .{
            .gate = try nm.proj(shared_w, d, "mlp.shared_experts.gate_proj"),
            .up = try nm.proj(shared_w, d, "mlp.shared_experts.up_proj"),
            .down = try nm.proj(d, shared_w, "mlp.shared_experts.down_proj"),
            .post_norm = try nm.bf(&.{d}, "mlp.combine_output_norm.weight", .{}),
        },
    };
}

fn moeBf16(nm: *Names, text: Text) !Bf16Moe {
    const e: usize = text.n_routed_experts;
    const w: usize = text.moe_intermediate_size;
    const l: usize = text.routed_expert_hidden_size;
    const d: usize = text.hidden_size;
    const shared_w: usize = @as(usize, text.moe_intermediate_size) * text.n_shared_experts;
    return .{
        .router = try nm.bf(&.{ e, d }, "mlp.gate.weight", .{}),
        .bias = try nm.f32s(&.{e}, "mlp.gate.e_score_correction_bias", .{}),
        .latent_down = try nm.proj(l, d, "mlp.routed_expert_down_proj"),
        .latent_up = try nm.proj(d, l, "mlp.routed_expert_up_proj"),
        .gate_up = try nm.bf(&.{ e, 2 * w, l }, "mlp.experts.gate_up_proj", .{}),
        .down = try nm.bf(&.{ e, l, w }, "mlp.experts.down_proj", .{}),
        .shared = .{
            .gate = try nm.proj(shared_w, d, "mlp.shared_experts.gate_proj"),
            .up = try nm.proj(shared_w, d, "mlp.shared_experts.up_proj"),
            .down = try nm.proj(d, shared_w, "mlp.shared_experts.down_proj"),
            .post_norm = try nm.bf(&.{d}, "mlp.combine_output_norm.weight", .{}),
        },
    };
}

fn moeQuant(nm: *Names, text: Text) !QuantMoe {
    const e: usize = text.n_routed_experts;
    const w: usize = text.moe_intermediate_size;
    const l: usize = text.routed_expert_hidden_size;
    const d: usize = text.hidden_size;
    const shared_w: usize = @as(usize, text.moe_intermediate_size) * text.n_shared_experts;
    return .{
        .router = try nm.bf(&.{ e, d }, "mlp.gate.weight", .{}),
        .bias = try nm.f32s(&.{e}, "mlp.gate.e_score_correction_bias", .{}),
        .latent_down = try nm.proj(l, d, "mlp.routed_expert_down_proj"),
        .latent_up = try nm.proj(d, l, "mlp.routed_expert_up_proj"),
        .shared = .{
            .gate = try nm.proj(shared_w, d, "mlp.shared_experts.gate_proj"),
            .up = try nm.proj(shared_w, d, "mlp.shared_experts.up_proj"),
            .down = try nm.proj(d, shared_w, "mlp.shared_experts.down_proj"),
            .post_norm = try nm.bf(&.{d}, "mlp.combine_output_norm.weight", .{}),
        },
        .ck = nm.ck,
        .layer = nm.i,
        .experts = e,
        .width = w,
        .latent = l,
    };
}

fn engramTensors(nm: *Names, text: Text, number: u32, stored: Stored) !Engram {
    if (text.hc_mult != 4) return error.BadArchitecture;
    const p = "engram_layer.";
    const d: usize = text.hidden_size;
    const head_dim: usize = text.engram_n_embed_per_ngram / text.engram_n_head_per_ngram;
    const k: usize = engram.columns * head_dim;
    const rows = try text.engramRows(number);
    var g: Engram = undefined;
    g.table_scale = null;
    g.table_bias = null;
    switch (stored) {
        .fp8, .radix41, .bf16, .exl3, .fitq2 => {
            const tw = try nm.ck.get(try nm.name(p ++ "multi_head_embedding.embedding.weight", .{}));
            if (tw.dtype == .u32) {
                const prefix = try nm.name(p ++ "multi_head_embedding.embedding", .{});
                var own: [192]u8 = undefined;
                @memcpy(own[0..prefix.len], prefix);
                const aff = try readAffine(nm.ck, own[0..prefix.len], rows, head_dim, 32);
                g.table = aff.words;
                g.table_scale = aff.scales;
                g.table_bias = aff.biases;
            } else {
                g.table = try nm.bf(&.{ rows, head_dim }, p ++ "multi_head_embedding.embedding.weight", .{});
            }
        },
        .nvfp4 => {
            g.table = try nm.t(.f8_e4m3, &.{ rows, head_dim }, p ++ "multi_head_embedding.embedding.weight", .{});
            g.table_scale = try nm.bf(&.{rows}, p ++ "multi_head_embedding.embedding.weight_scale_inv", .{});
        },
    }
    g.map = try nm.t(.i32, &.{text.engram_lookup_table_size}, p ++ "lookup_table", .{});
    for (&g.head_norms, 0..) |*n, h| n.* = try nm.bf(&.{head_dim}, p ++ "lookup_per_head_norms.{d}.weight", .{h});
    g.value = try nm.proj(d, k, p ++ "value_proj");
    g.value_bias = try nm.bf(&.{d}, p ++ "value_proj.bias", .{});
    for (0..4) |s| {
        g.keys[s] = try nm.projFmt(d, k, p ++ "key_projs.{d}", .{s});
        g.key_biases[s] = try nm.bf(&.{d}, p ++ "key_projs.{d}.bias", .{s});
        g.norm_keys[s] = try nm.bf(&.{d}, p ++ "norm_key.{d}.weight", .{s});
        g.norm_queries[s] = try nm.bf(&.{d}, p ++ "norm_query.{d}.weight", .{s});
        g.stream_scales[s] = try nm.bf(&.{d}, p ++ "unified_per_hc_scales.{d}", .{s});
    }
    g.pre_gamma = try nm.bf(&.{d}, p ++ "unified_pre_gamma", .{});
    return g;
}

/// Read zero-based layer `i`'s W8A16 checkpoint tensors.
pub fn layer(ck: *Checkpoint, text: Text, i: usize) !Layer {
    return layerAs(ck, text, i, .fp8);
}

/// Read zero-based layer `i`'s tensors as `stored` keeps them: NVFP4 MLPs and Engram rows, the rest as the release.
pub fn layerAs(ck: *Checkpoint, text: Text, i: usize, stored: Stored) !Layer {
    var nm: Names = .{ .ck = ck, .i = i };
    const d: usize = text.hidden_size;
    const one_based: u32 = @intCast(i + 1);
    const has_engram = std.mem.indexOfScalar(u32, text.engram_layer_ids, one_based) != null;
    return .{
        .input_norm = try nm.bf(&.{d}, "input_layernorm.weight", .{}),
        .post_attn_norm = try nm.bf(&.{d}, "post_attention_layernorm.weight", .{}),
        .hc_attn = try nm.hc(text, "hc_attn_layer"),
        .hc_mlp = try nm.hc(text, "hc_mlp_layer"),
        .attn = try attn(&nm, text),
        .mlp = if (stored == .radix41 and text.mlp_layer_types[i] != .dense)
            .{ .moe4 = try nvfp4.moeAs(ck, text, i, true) }
        else if (stored == .nvfp4) (if (text.mlp_layer_types[i] == .dense)
            .{ .dense4 = try nvfp4.dense(ck, text, i) }
        else
            .{ .moe4 = try nvfp4.moe(ck, text, i) }) else if (text.mlp_layer_types[i] == .dense) .{ .dense = .{
            .gate = try nm.proj(text.intermediate_size, d, "mlp.gate_proj"),
            .up = try nm.proj(text.intermediate_size, d, "mlp.up_proj"),
            .down = try nm.proj(d, text.intermediate_size, "mlp.down_proj"),
            .post_norm = try nm.bf(&.{d}, "mlp.post_fc2_norm.weight", .{}),
        } } else if (stored == .bf16) .{ .moe_bf16 = try moeBf16(&nm, text) } else if (stored == .exl3) .{ .moe_exl3 = try moeQuant(&nm, text) } else if (stored == .fitq2) .{ .moe_fitq2 = try moeQuant(&nm, text) } else .{ .moe = try moe(&nm, text) },
        .engram = if (has_engram) try engramTensors(&nm, text, one_based, stored) else null,
    };
}

/// Read the top-level embeddings, final norm, lm_head, and hc_head tensors.
pub fn top(ck: *Checkpoint, text: Text) !Top {
    return topAs(ck, text, .fp8);
}

/// `top` for a `stored` build: an NVFP4 build keeps lm_head as fp32 (head.zig narrows it, refusing a lossy value).
pub fn topAs(ck: *Checkpoint, text: Text, stored: Stored) !Top {
    const m: usize = text.hc_mult;
    const d: usize = text.hidden_size;
    const embed = try readProj(ck, "model.embed_tokens", text.vocab_size, d);
    if (embed == .fp8) return error.UnsupportedQuantization;
    const head_w = try ck.get("lm_head.weight");
    const head: HeadProj = if (head_w.dtype == .u32)
        .{ .affine = try readAffine(ck, "lm_head", text.vocab_size, d, 64) }
    else
        .{ .tensor = try ck.expect("lm_head.weight", if (stored == .nvfp4) .f32 else .bf16, &.{ text.vocab_size, d }) };
    return .{
        .embed = embed,
        .norm = try ck.expect("model.norm.weight", .bf16, &.{d}),
        .head = head,
        .hc_head = .{
            .fn_ = try ck.expect("model.hc_head.hc_head_fn", .f32, &.{ m, m * d }),
            .base = try ck.expect("model.hc_head.hc_head_base", .f32, &.{m}),
            .scale = try ck.expect("model.hc_head.hc_head_scale", .f32, &.{1}),
        },
    };
}

/// The first MoE layer's routed experts name the build's storage: fused bf16, fused e4m3, or ModelOpt per expert.
pub fn checkStored(ck: *Checkpoint, text: Text, stored: Stored) !void {
    const first = std.mem.indexOfScalar(@TypeOf(text.mlp_layer_types[0]), text.mlp_layer_types, .sparse) orelse return;
    var buf: [96]u8 = undefined;
    var sbuf: [96]u8 = undefined;
    switch (stored) {
        .fp8 => {
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.experts.gate_up_proj", .{first});
            const scale = try std.fmt.bufPrint(&sbuf, "model.layers.{d}.mlp.experts.gate_up_proj_scale_inv", .{first});
            if (!ck.has(name) or !ck.has(scale)) return error.UnsupportedQuantization;
        },
        .bf16 => {
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.experts.gate_up_proj", .{first});
            const scale = try std.fmt.bufPrint(&sbuf, "model.layers.{d}.mlp.experts.gate_up_proj_scale_inv", .{first});
            if (!ck.has(name) or ck.has(scale)) return error.UnsupportedQuantization;
        },
        .nvfp4, .radix41 => {
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.experts.0.gate_proj.weight", .{first});
            if (!ck.has(name)) return error.UnsupportedQuantization;
        },
        .exl3 => {
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.experts.0.gate_proj.trellis", .{first});
            if (!ck.has(name)) return error.UnsupportedQuantization;
        },
        .fitq2 => {
            const idx = ck.fitq orelse return error.UnsupportedQuantization;
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.experts.0.gate_proj.weight", .{first});
            if (idx.find(name) == null) return error.UnsupportedQuantization;
        },
    }
}

pub const LoadedFormats = struct {
    fp4: bool = false,
    bf16: bool = false,
    exl3: bool = false,
    fitq2: bool = false,
};

/// The build's MLP storage, verified against loaded kernels (`fp4_loaded`, `bf16_loaded`) and tensors.
pub fn storedFor(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, ck: *Checkpoint, text: Text, fp4_loaded: bool, bf16_loaded: bool) !Stored {
    return storedForEx(gpa, io, dir, ck, text, .{ .fp4 = fp4_loaded, .bf16 = bf16_loaded });
}

/// Extended `storedFor` covering EXL3 and FITQ 2.0 routed expert formats.
pub fn storedForEx(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, ck: *Checkpoint, text: Text, loaded: LoadedFormats) !Stored {
    const stored = try Stored.read(gpa, io, dir);
    if ((stored == .nvfp4 or stored == .radix41) and !loaded.fp4) return error.FormatNotLoaded;
    if (stored == .bf16 and !loaded.bf16) return error.FormatNotLoaded;
    if (stored == .exl3 and !loaded.exl3) return error.FormatNotLoaded;
    if (stored == .fitq2 and !loaded.fitq2) return error.FormatNotLoaded;
    try checkStored(ck, text, stored);
    return stored;
}

/// Map every backbone tensor and mark DFly2 and vision prefixes as skipped on purpose.
pub fn mapped(gpa: std.mem.Allocator, ck: *Checkpoint, text: Text) !Map {
    return mappedAs(gpa, ck, text, .fp8);
}

/// `mapped` for a `stored` build.
pub fn mappedAs(gpa: std.mem.Allocator, ck: *Checkpoint, text: Text, stored: Stored) !Map {
    try checkStored(ck, text, stored);
    const m: Map = .{ .gpa = gpa, .top = try topAs(ck, text, stored), .layers = try gpa.alloc(Layer, text.num_hidden_layers) };
    errdefer gpa.free(m.layers);
    for (m.layers, 0..) |*l, i| l.* = try layerAs(ck, text, i, stored);
    try ck.skip("model.dfly_layers.");
    try ck.skip("vit.");
    return m;
}

/// Map the W8A16 backbone and refuse any unmapped checkpoint tensor, naming it in `why` when given.
pub fn map(gpa: std.mem.Allocator, ck: *Checkpoint, text: Text, why: ?*core.modelopt.Why) !Map {
    return mapAs(gpa, ck, text, .fp8, why);
}

/// `map` for a `stored` build.
pub fn mapAs(gpa: std.mem.Allocator, ck: *Checkpoint, text: Text, stored: Stored, why: ?*core.modelopt.Why) !Map {
    var m = try mappedAs(gpa, ck, text, stored);
    errdefer m.deinit();
    if (why) |w| for (ck.files.items) |*file| for (file.names.keys()) |key| if (!ck.used.contains(key)) {
        w.set("unused checkpoint tensor {s}", .{key});
        return error.UnusedTensors;
    };
    if (ck.unused() != 0) return error.UnusedTensors;
    return m;
}
