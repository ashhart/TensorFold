//! ERNIE 5.5's weights in the device layouts, packed on the host from the model folder, as the layer gates upload them.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const load = @import("load.zig");

const Checkpoint = core.checkpoint.Checkpoint;
const Config = load.config.Config;
const fp8 = cuda.fp8;

/// A block-FP8 projection in the lane's layout (cuda/fp8.zig): codes [padded(n)][k] in fragment order, fp32 tiles.
pub const Fp8 = struct { codes: []u8, tiles: []f32, n: usize, k: usize };

/// Rows [row0, row0 + n) and inputs [k0, k0 + k) of the e4m3 `name` and its `name`_scale_inv, packed for the lane.
pub fn slice(a: std.mem.Allocator, ck: *Checkpoint, name: []const u8, row0: usize, n: usize, k0: usize, k: usize) !Fp8 {
    const w = try ck.get(name);
    if (w.dtype != .f8_e4m3 or w.rank != 2 or row0 + n > w.shape[0] or k0 + k > w.shape[1]) return error.UnexpectedTensor;
    if (k == 0 or k % fp8.group != 0 or k0 % fp8.group != 0) return error.LaneShape;
    const rows = w.shape[0];
    const cols = w.shape[1];
    var buf: [320]u8 = undefined;
    const s = try ck.get(try std.fmt.bufPrint(&buf, "{s}_scale_inv", .{name}));
    const blocks = ((rows + fp8.block - 1) / fp8.block) * ((cols + fp8.block - 1) / fp8.block);
    if (s.dtype != .f32 or s.bytes.len != blocks * 4) return error.UnexpectedTensor;
    const inv = try a.alloc(f32, blocks);
    defer a.free(inv);
    @memcpy(std.mem.sliceAsBytes(inv), s.bytes); // a mapped tensor need not sit on 4 bytes
    const sub = try a.alloc(u8, n * k);
    defer a.free(sub);
    for (0..n) |i| @memcpy(sub[i * k ..][0..k], w.bytes[(row0 + i) * cols + k0 ..][0..k]);
    const out: Fp8 = .{ .codes = try a.alloc(u8, fp8.padded(n) * k), .tiles = try a.alloc(f32, fp8.padded(n) * (k / fp8.group)), .n = n, .k = k };
    fp8.packCodes(out.codes, sub, n, k);
    fp8.packScalesAt(out.tiles, inv, rows, cols, row0, k0, n, k);
    return out;
}

/// Each of two ranks' rows of `name`: rows [i n, (i + 1) n) and every input.
fn ranks(a: std.mem.Allocator, ck: *Checkpoint, name: []const u8, n: usize) ![2]Fp8 {
    const w = try ck.get(name);
    if (w.rank != 2 or w.shape[0] != 2 * n) return error.UnexpectedTensor;
    return .{ try slice(a, ck, name, 0, n, 0, w.shape[1]), try slice(a, ck, name, n, n, 0, w.shape[1]) };
}

/// The whole of `name`.
fn whole(a: std.mem.Allocator, ck: *Checkpoint, name: []const u8) !Fp8 {
    const w = try ck.get(name);
    if (w.rank != 2) return error.UnexpectedTensor;
    return slice(a, ck, name, 0, w.shape[0], 0, w.shape[1]);
}

/// `name`'s bytes as stored, held to its dtype and element count.
fn stored(ck: *Checkpoint, name: []const u8, dtype: core.safetensors.DType, count: usize) ![]const u8 {
    const w = try ck.get(name);
    if (w.dtype != dtype or w.bytes.len != count * dtype.size()) return error.UnexpectedTensor;
    return w.bytes;
}

/// A bf16 [rows, any] matrix as stored (the VHA mixers, whose rank the checkpoint sets).
fn rowsOf(ck: *Checkpoint, name: []const u8, rows: usize) ![]const u8 {
    const w = try ck.get(name);
    if (w.dtype != .bf16 or w.rank != 2 or w.shape[0] != rows) return error.UnexpectedTensor;
    return w.bytes;
}

fn named(buf: []u8, pre: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ pre, tail });
}

/// Layer `layer`'s name for `tail`: the target's `model.layers.{i}.`, then the draft's after them (vLLM's numbering).
pub fn at(buf: []u8, c: *const Config, layer: usize, tail: []const u8) ![]const u8 {
    if (layer < c.layers) return std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ layer, tail });
    return std.fmt.bufPrint(buf, "model.mtp.{d}.{s}", .{ layer - c.layers, tail });
}

/// A bf16 vector of `count` widened to fp32, exactly.
fn widen(a: std.mem.Allocator, ck: *Checkpoint, name: []const u8, count: usize) ![]f32 {
    const bytes = try stored(ck, name, .bf16, count);
    const out = try a.alloc(f32, count);
    for (out, 0..) |*o, i| o.* = @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16);
    return out;
}

/// An HCA layer's attention on one GPU as `ernie5_5-layer-hca` uploads it; the slices live in `a`.
pub const Hca = struct {
    q_down: Fp8,
    kv: Fp8,
    q_up: Fp8,
    wa: []Fp8, // linear_o_group_proj, a group's rows each
    gate: Fp8,
    wb: [2]Fp8, // o_proj's inputs of the first half of the groups, then the second: the two ranks' fp32 halves
    q_up_ranks: [2]Fp8, // at world 2, each rank's heads' rows of q_up and its groups' rows of the gate
    gate_ranks: [2]Fp8,
    ckv: []u16, // the compressor's linear_wkv then linear_wgate rows, bf16 in the lane's layout; a draft layer's: none
    q_norm: []f32,
    kv_norm: []f32,
    c_norm: []const u8, // bf16 as stored, as the ones below; none in a draft layer, as ape
    ape: []const u8, // fp32 [ratio, head_dim]
    sinks: []const u8, // fp32 [heads]
    u: []const u8,
    v: []const u8,
};

/// Layer `layer`'s HCA attention from the folder; a draft layer's (layer >= c.layers) has no compressor.
pub fn hca(a: std.mem.Allocator, ck: *Checkpoint, c: *const Config, layer: usize) !Hca {
    const h = c.hca;
    const hidden: usize = c.hidden;
    const hd: usize = h.head_dim;
    const grouped: usize = @as(usize, h.o_groups) * h.o_lora;
    var buf: [320]u8 = undefined;
    const pre = try at(&buf, c, layer, "self_attn.");
    var nb: [320]u8 = undefined;
    const wa = try a.alloc(Fp8, h.o_groups);
    for (wa, 0..) |*g, i| g.* = try slice(a, ck, try named(&nb, pre, "linear_o_group_proj"), i * h.o_lora, h.o_lora, 0, h.heads / h.o_groups * hd);
    var wb: [2]Fp8 = undefined;
    for (&wb, 0..) |*x, i| x.* = try slice(a, ck, try named(&nb, pre, "o_proj.weight"), 0, hidden, i * grouped / 2, grouped / 2);
    if (hidden % fp8.group != 0) return error.LaneShape;
    var ckv: []u16 = &.{};
    var c_norm: []const u8 = &.{};
    var ape: []const u8 = &.{};
    if (layer < c.layers) {
        const both = try a.alloc(u16, 2 * hd * hidden);
        defer a.free(both);
        inline for (.{ "linear_wkv", "linear_wgate" }, 0..) |w, i|
            @memcpy(std.mem.sliceAsBytes(both[i * hd * hidden ..][0 .. hd * hidden]), try stored(ck, try named(&nb, pre, "core_attention.compressor." ++ w ++ ".weight"), .bf16, hd * hidden));
        ckv = try a.alloc(u16, fp8.padded(2 * hd) * hidden);
        cuda.qmmf.packBf16(ckv, both, 2 * hd, hidden);
        const t = try ck.get(try named(&nb, pre, "core_attention.compressor.ape"));
        if (t.rank != 2) return error.UnexpectedTensor;
        ape = try stored(ck, try named(&nb, pre, "core_attention.compressor.ape"), .f32, t.shape[0] * hd);
        c_norm = try stored(ck, try named(&nb, pre, "core_attention.compressor.norm.weight"), .bf16, hd);
    }
    return .{
        .q_down = try whole(a, ck, try named(&nb, pre, "linear_q_down_proj.weight")),
        .kv = try whole(a, ck, try named(&nb, pre, "linear_kv_proj.weight")),
        .q_up = try whole(a, ck, try named(&nb, pre, "linear_q_up_proj.weight")),
        .wa = wa,
        .gate = try whole(a, ck, try named(&nb, pre, "gate_proj.weight")),
        .wb = wb,
        .q_up_ranks = try ranks(a, ck, try named(&nb, pre, "linear_q_up_proj.weight"), h.heads / 2 * hd),
        .gate_ranks = try ranks(a, ck, try named(&nb, pre, "gate_proj.weight"), grouped / 2),
        .ckv = ckv,
        .q_norm = try widen(a, ck, try named(&nb, pre, "q_layernorm.weight"), h.q_lora),
        .kv_norm = try widen(a, ck, try named(&nb, pre, "kv_layernorm.weight"), hd),
        .c_norm = c_norm,
        .ape = ape,
        .sinks = try stored(ck, try named(&nb, pre, "core_attention.attn_sink"), .f32, h.heads),
        .u = try rowsOf(ck, try named(&nb, pre, "vha_postmix_U"), h.heads),
        .v = try rowsOf(ck, try named(&nb, pre, "vha_postmix_V"), h.heads),
    };
}

/// A bf16 [n, k] matrix in the lane's bf16 layout, rows padded as the lane reads them.
fn bf16Lane(a: std.mem.Allocator, ck: *Checkpoint, name: []const u8, n: usize, k: usize) ![]u16 {
    if (k % fp8.group != 0) return error.LaneShape;
    const bytes = try stored(ck, name, .bf16, n * k);
    const w = try a.alloc(u16, n * k);
    defer a.free(w);
    @memcpy(std.mem.sliceAsBytes(w), bytes);
    const out = try a.alloc(u16, fp8.padded(n) * k);
    cuda.qmmf.packBf16(out, w, n, k);
    return out;
}

/// A DSA layer's attention on one GPU as `ernie5_5-layer-dsa` uploads it; the slices live in `a`.
pub const Dsa = struct {
    q_a: Fp8,
    kv_a: Fp8,
    q_b: Fp8,
    gate: Fp8,
    ix_q: Fp8, // the indexer's wq_b
    wo: [2]Fp8, // o_proj's inputs of the first half of the heads, then the second
    q_b_ranks: [2]Fp8, // at world 2, each rank's heads' rows of q_b and of the gate
    gate_ranks: [2]Fp8,
    ix_k: []u16, // the indexer's wk and weights_proj, bf16 in the lane's layout
    ix_w: []u16,
    q_norm: []f32,
    kv_norm: []f32,
    sinks: []f32, // softmax_offset, widened
    k_w: []const u8, // the indexer's k_norm weight and bias, bf16 as stored, as u and v
    k_b: []const u8,
    u: []const u8,
    v: []const u8,
    wk: []u16, // kv_b dequantized and rounded to bf16, split by head: [heads][nope][kv_lora]
    wv: []u16, // and [heads][value][kv_lora]
};

/// Layer `layer`'s DSA attention from the folder.
pub fn dsa(a: std.mem.Allocator, ck: *Checkpoint, c: *const Config, layer: usize) !Dsa {
    const m = c.mla;
    const ix = c.index;
    const hidden: usize = c.hidden;
    const wide: usize = @as(usize, m.heads) * m.value;
    var buf: [320]u8 = undefined;
    const pre = try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.", .{layer});
    var nb: [320]u8 = undefined;
    var wo: [2]Fp8 = undefined;
    for (&wo, 0..) |*x, i| x.* = try slice(a, ck, try named(&nb, pre, "o_proj.weight"), 0, hidden, i * wide / 2, wide / 2);
    const kv_b = try named(&nb, pre, "kv_b_proj.weight");
    const rows: usize = @as(usize, m.heads) * (m.nope + m.value);
    const kl: usize = m.kv_lora;
    const w = try ck.get(kv_b);
    if (w.dtype != .f8_e4m3 or w.bytes.len != rows * kl) return error.UnexpectedTensor;
    var sb: [320]u8 = undefined;
    const bc = (kl + fp8.block - 1) / fp8.block;
    const s = try stored(ck, try std.fmt.bufPrint(&sb, "{s}_scale_inv", .{kv_b}), .f32, ((rows + fp8.block - 1) / fp8.block) * bc);
    const wk = try a.alloc(u16, @as(usize, m.heads) * m.nope * kl);
    const wv = try a.alloc(u16, wide * kl);
    for (0..m.heads) |h| for (0..m.nope + m.value) |n| for (0..kl) |k| {
        const r = h * (m.nope + m.value) + n;
        const bi = (r / fp8.block) * bc + k / fp8.block;
        const inv: f32 = @bitCast(std.mem.readInt(u32, s[4 * bi ..][0..4], .little));
        const x = core.bf16_round.bits(@floatCast(core.quant.fp8.e4m3(w.bytes[r * kl + k]) * inv));
        if (n < m.nope) wk[(h * m.nope + n) * kl + k] = x else wv[(h * m.value + n - m.nope) * kl + k] = x;
    };
    const ixp = "core_attention.indexer.";
    return .{
        .q_a = try whole(a, ck, try named(&nb, pre, "q_a_proj.weight")),
        .kv_a = try whole(a, ck, try named(&nb, pre, "kv_a_proj_with_mqa.weight")),
        .q_b = try whole(a, ck, try named(&nb, pre, "q_b_proj.weight")),
        .gate = try whole(a, ck, try named(&nb, pre, "gate_proj.weight")),
        .q_b_ranks = try ranks(a, ck, try named(&nb, pre, "q_b_proj.weight"), @as(usize, m.heads) / 2 * (@as(usize, m.nope) + m.rope)),
        .gate_ranks = try ranks(a, ck, try named(&nb, pre, "gate_proj.weight"), wide / 2),
        .ix_q = try whole(a, ck, try named(&nb, pre, ixp ++ "wq_b.weight")),
        .wo = wo,
        .ix_k = try bf16Lane(a, ck, try named(&nb, pre, ixp ++ "wk.weight"), ix.dim, hidden),
        .ix_w = try bf16Lane(a, ck, try named(&nb, pre, ixp ++ "weights_proj.weight"), ix.heads, hidden),
        .q_norm = try widen(a, ck, try named(&nb, pre, "q_a_layernorm.weight"), m.q_lora),
        .kv_norm = try widen(a, ck, try named(&nb, pre, "kv_a_layernorm.weight"), kl),
        .sinks = try widen(a, ck, try named(&nb, pre, "core_attention.softmax_offset"), m.heads),
        .k_w = try stored(ck, try named(&nb, pre, ixp ++ "k_norm.weight"), .bf16, ix.dim),
        .k_b = try stored(ck, try named(&nb, pre, ixp ++ "k_norm.bias"), .bf16, ix.dim),
        .u = try rowsOf(ck, try named(&nb, pre, "vha_postmix_U"), m.heads),
        .v = try rowsOf(ck, try named(&nb, pre, "vha_postmix_V"), m.heads),
        .wk = wk,
        .wv = wv,
    };
}

/// A dense layer's SiTU-GLU feed-forward on one GPU, split as o_proj is: down's inputs in the two ranks' halves.
pub const Dense = struct {
    gate: Fp8,
    up: Fp8,
    down: [2]Fp8, // the inputs of the first half of the columns, then the second: the two ranks' fp32 halves
    gate_ranks: [2]Fp8, // at world 2, each rank's half of the columns: its rows of gate and of up
    up_ranks: [2]Fp8,
};

/// Layer `layer`'s dense feed-forward from the folder.
pub fn dense(a: std.mem.Allocator, ck: *Checkpoint, c: *const Config, layer: usize) !Dense {
    const inter: usize = c.moe.dense_inter;
    var buf: [320]u8 = undefined;
    const pre = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.", .{layer});
    var nb: [320]u8 = undefined;
    var down: [2]Fp8 = undefined;
    for (&down, 0..) |*x, i| x.* = try slice(a, ck, try named(&nb, pre, "down_proj.weight"), 0, c.hidden, i * inter / 2, inter / 2);
    return .{
        .gate = try whole(a, ck, try named(&nb, pre, "gate_proj.weight")),
        .up = try whole(a, ck, try named(&nb, pre, "up_proj.weight")),
        .down = down,
        .gate_ranks = try ranks(a, ck, try named(&nb, pre, "gate_proj.weight"), inter / 2),
        .up_ranks = try ranks(a, ck, try named(&nb, pre, "up_proj.weight"), inter / 2),
    };
}

/// A latent MoE layer's feed-forward on one GPU but its routed experts, which go up as stored (`expert`).
pub const Moe = struct {
    router: []u16, // gate.weight then gate.weight_1: [2 x experts, hidden] bf16 in the lane's layout
    bias: []const u8, // e_score_correction_bias, fp32 [experts]
    rscale: []const u8, // gate.routed_scaling_factor_param, fp32 [experts]
    fc1: Fp8,
    fc2: Fp8,
    latent_norm: []f32,
    s_gate: Fp8, // the shared expert, split as the dense feed-forward
    s_up: Fp8,
    s_down: [2]Fp8,
    s_gate_ranks: [2]Fp8,
    s_up_ranks: [2]Fp8,
};

/// Layer `layer`'s latent MoE feed-forward from the folder, the routed experts left in it.
pub fn moe(a: std.mem.Allocator, ck: *Checkpoint, c: *const Config, layer: usize) !Moe {
    const m = c.moe;
    var buf: [320]u8 = undefined;
    const pre = try at(&buf, c, layer, "block_sparse_moe.");
    var nb: [320]u8 = undefined;
    const rows: usize = 2 * @as(usize, m.experts);
    const both = try a.alloc(u16, rows * c.hidden);
    defer a.free(both);
    for ([_][]const u8{ "gate.weight", "gate.weight_1" }, 0..) |tail, i| {
        const g = try stored(ck, try named(&nb, pre, tail), .bf16, m.experts * c.hidden);
        @memcpy(std.mem.sliceAsBytes(both[i * m.experts * c.hidden ..][0 .. m.experts * c.hidden]), g);
    }
    const router = try a.alloc(u16, fp8.padded(rows) * c.hidden);
    cuda.qmmf.packBf16(router, both, rows, c.hidden);
    const inter: usize = m.inter;
    var s_down: [2]Fp8 = undefined;
    for (&s_down, 0..) |*x, i| x.* = try slice(a, ck, try named(&nb, pre, "shared_experts.w2.weight"), 0, c.hidden, i * inter / 2, inter / 2);
    return .{
        .router = router,
        .bias = try stored(ck, try named(&nb, pre, "e_score_correction_bias"), .f32, m.experts),
        .rscale = try stored(ck, try named(&nb, pre, "gate.routed_scaling_factor_param"), .f32, m.experts),
        .fc1 = try whole(a, ck, try named(&nb, pre, "fc1_latent_proj.weight")),
        .fc2 = try whole(a, ck, try named(&nb, pre, "fc2_latent_proj.weight")),
        .latent_norm = try widen(a, ck, try named(&nb, pre, "latent_norm.weight"), m.latent),
        .s_gate = try whole(a, ck, try named(&nb, pre, "shared_experts.w1.weight")),
        .s_up = try whole(a, ck, try named(&nb, pre, "shared_experts.w3.weight")),
        .s_down = s_down,
        .s_gate_ranks = try ranks(a, ck, try named(&nb, pre, "shared_experts.w1.weight"), inter / 2),
        .s_up_ranks = try ranks(a, ck, try named(&nb, pre, "shared_experts.w3.weight"), inter / 2),
    };
}

/// A routed expert's matrix: gate (w1) and up (w3) [inter][latent], down (w2) [latent][inter].
pub const Mat = enum { w1, w3, w2 };

/// Expert `e`'s matrix `mat` in layer `layer` as stored: E2M1 codes two a byte and an E8M0 scale a 32-input group.
pub fn expert(ck: *Checkpoint, c: *const Config, layer: usize, e: usize, mat: Mat) !struct { codes: []const u8, scales: []const u8 } {
    const n: usize = if (mat == .w2) c.moe.latent else c.moe.inter;
    const k: usize = if (mat == .w2) c.moe.inter else c.moe.latent;
    var buf: [320]u8 = undefined;
    var tb: [96]u8 = undefined;
    const name = try at(&buf, c, layer, try std.fmt.bufPrint(&tb, "block_sparse_moe.experts.{d}.{s}.weight", .{ e, @tagName(mat) }));
    var sb: [336]u8 = undefined;
    return .{ .codes = try stored(ck, name, .i8, n * k / 2), .scales = try stored(ck, try named(&sb, name, "_scale_inv"), .f8_e8m0, n * k / 32) };
}

/// fp32 [rows, cols] as stored, read as its transpose [cols][rows]: the mHC kernels' mapping and fold weights.
fn turned(a: std.mem.Allocator, ck: *Checkpoint, name: []const u8, rows: usize, cols: usize) ![]f32 {
    const bytes = try stored(ck, name, .f32, rows * cols);
    const out = try a.alloc(f32, rows * cols);
    for (0..rows) |i| for (0..cols) |j| {
        out[j * rows + i] = @bitCast(std.mem.readInt(u32, bytes[4 * (i * cols + j) ..][0..4], .little));
    };
    return out;
}

fn scalar(ck: *Checkpoint, name: []const u8) !f32 {
    return @bitCast(std.mem.readInt(u32, (try stored(ck, name, .f32, 1))[0..4], .little));
}

pub const Side = enum { attention, mlp };

/// One side's hyper connection: mapping_proj as [mixes][streams x hidden], alpha_pre, _post, _res, the bias, the norm.
pub const Hyper = struct {
    fnw: []f32,
    fnb: []f32, // layer 0's attention side: fnw's 4 stream blocks added (the broadcast entry's), else empty
    scale: [3]f32,
    base: []const u8, // fp32 [mixes] as stored
    norm: []const u8, // the side's RMSNorm weight, bf16 as stored
};

/// Layer `layer`'s hyper connection on `side` from the folder.
pub fn hyper(a: std.mem.Allocator, ck: *Checkpoint, c: *const Config, layer: usize, side: Side) !Hyper {
    const s: usize = c.hc.streams;
    const wide = s * c.hidden;
    const mixes = 2 * s + s * s;
    var buf: [320]u8 = undefined;
    const pre = try at(&buf, c, layer, switch (side) {
        .attention => "self_attention_hyper_connection.",
        .mlp => "mlp_hyper_connection.",
    });
    var nb: [320]u8 = undefined;
    var scale: [3]f32 = undefined;
    inline for (.{ "alpha_pre", "alpha_post", "alpha_res" }, 0..) |m, i| scale[i] = try scalar(ck, try named(&nb, pre, m));
    var mb: [320]u8 = undefined;
    const norm = try at(&mb, c, layer, switch (side) {
        .attention => "input_layernorm.weight",
        .mlp => "post_attention_layernorm.weight",
    });
    const fnw = try turned(a, ck, try named(&nb, pre, "mapping_proj.weight"), wide, mixes);
    // layer 0's broadcast reads fnb [mixes][hidden]: the stream blocks added in fp32, s = 0 .. (vLLM-ERNIE's torch sum)
    var fnb: []f32 = &.{};
    if ((layer == 0 or layer == c.layers) and side == .attention) { // and the draft's first: embedded rows on 4 streams
        fnb = try a.alloc(f32, mixes * c.hidden);
        for (0..mixes) |m| for (0..c.hidden) |d| {
            var acc: f32 = 0;
            for (0..s) |j| acc += fnw[m * wide + j * c.hidden + d];
            fnb[m * c.hidden + d] = acc;
        };
    }
    return .{
        .fnw = fnw,
        .fnb = fnb,
        .scale = scale,
        .base = try stored(ck, try named(&nb, pre, "bias"), .f32, mixes),
        .norm = try stored(ck, norm, .bf16, c.hidden),
    };
}

/// The model's ends: the embedding, the streams' fold into one row, the final norm, the head and MultiMax.
pub const Ends = struct {
    embed: []const u8, // bf16 [vocab, hidden] as stored, as the head
    head: []const u8,
    norm: []f32,
    ranges: [4]u16, // MultiMax's pieces, bf16 as stored: multimax.Coeffs.fromBf16 takes them
    ts: [4]u16,
    fold_fnw: []f32, // hc_head_fn as [streams][streams x hidden]
    fold_base: []const u8, // fp32 [streams] as stored
    fold_scale: f32,
};

fn four(ck: *Checkpoint, name: []const u8) ![4]u16 {
    const bytes = try stored(ck, name, .bf16, 4);
    var out: [4]u16 = undefined;
    for (&out, 0..) |*o, i| o.* = std.mem.readInt(u16, bytes[2 * i ..][0..2], .little);
    return out;
}

pub fn ends(a: std.mem.Allocator, ck: *Checkpoint, c: *const Config) !Ends {
    const s: usize = c.hc.streams;
    const table: usize = @as(usize, c.vocab) * c.hidden;
    return .{
        .embed = try stored(ck, "model.embed_tokens.weight", .bf16, table),
        .head = try stored(ck, "lm_head.weight", .bf16, table),
        .norm = try widen(a, ck, "model.norm.weight", c.hidden),
        .ranges = try four(ck, "model.lm_head.multimax_ranges"),
        .ts = try four(ck, "model.lm_head.multimax_ts"),
        .fold_fnw = try turned(a, ck, "model.mhc_contract.hc_head_fn", s * c.hidden, s),
        .fold_base = try stored(ck, "model.mhc_contract.hc_head_base", .f32, s),
        .fold_scale = try scalar(ck, "model.mhc_contract.hc_head_scale"),
    };
}

/// The DSpark draft's own ends: the taps' projection and norm, its streams' fold and norm, the Markov head.
pub const DraftEnds = struct {
    proj: Fp8, // feature_projection [hidden][taps x hidden]
    proj_norm: []f32, // feature_norm, as norm
    norm: []f32,
    fold_fnw: []f32, // the draft's hc_head_fn as [streams][streams x hidden], as Ends'
    fold_base: []const u8,
    fold_scale: f32,
    w1: []u16, // markov_w1 [rank][vocab] turned [vocab][rank]: a token's row is its column
    w2: []u16, // markov_w2 [vocab][rank] in the lane's bf16 layout
    confidence: []const u8, // confidence_head [1][hidden + rank] bf16 as stored; empty when the folder has none
};

pub fn draftEnds(a: std.mem.Allocator, ck: *Checkpoint, c: *const Config) !DraftEnds {
    const s: usize = c.hc.streams;
    const v: usize = c.vocab;
    const r: usize = c.dspark.rank;
    const w1 = try stored(ck, "model.mtp.markov_head.markov_w1.weight", .bf16, r * v);
    const turned_w1 = try a.alloc(u16, v * r);
    for (0..r) |i| for (0..v) |j| {
        turned_w1[j * r + i] = std.mem.readInt(u16, w1[2 * (i * v + j) ..][0..2], .little);
    };
    const conf = "model.mtp.confidence_head.projection.weight";
    return .{
        .proj = try whole(a, ck, "model.mtp.feature_projection.weight"),
        .proj_norm = try widen(a, ck, "model.mtp.feature_norm.weight", c.hidden),
        .norm = try widen(a, ck, "model.mtp.norm.weight", c.hidden),
        .fold_fnw = try turned(a, ck, "model.mtp.mhc_contract.hc_head_fn", s * c.hidden, s),
        .fold_base = try stored(ck, "model.mtp.mhc_contract.hc_head_base", .f32, s),
        .fold_scale = try scalar(ck, "model.mtp.mhc_contract.hc_head_scale"),
        .w1 = turned_w1,
        .w2 = try bf16Lane(a, ck, "model.mtp.markov_head.markov_w2.weight", v, r),
        .confidence = if (ck.has(conf)) try stored(ck, conf, .bf16, c.hidden + r) else &.{},
    };
}
