//! Llama's checkpoint on Metal: the projections as stored (bf16 [n, k], an int4 or an MLX triple), nothing copied.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../core/checkpoint_metal.zig");
const tfq5_metal = @import("../../core/tfq5_metal.zig");
const tfq5_store = @import("../../core/tfq5_metal_store.zig");
const rows = @import("../../core/row_projection.zig");
const mlx_affine = @import("../../core/quant/mlx_affine.zig");
const cfg = @import("config.zig");
const quant = @import("quant.zig");

pub const Tensor = ck.Tensor;

/// A bf16 [n, k] matrix as stored, an int4 or MLX affine triple, or a TFQ5 weight.
pub const Dense = struct {
    buf: mtl.Buffer,
    off: usize,
    n: usize,
    k: usize,
    int4: ?Int4 = null,
    affine: ?rows.Weights = null,
    tfq5: ?tfq5_metal.Weight = null,
};

/// compressed-tensors' int4 [n, k]: codes at Dense.buf (i32 [n, k / 8], element 8c + e in bits 4e of word c, + 8).
pub const Int4 = struct {
    /// weight_scale bf16 [n, k / 32]: W[j, i] = bf16((q - z) * scale), as the decompressor makes it.
    scales: Tensor,
    /// weight_zero_point i32 [n / 8, k / 32]: row 8r + e's zero point in bits 4e of word r, stored + 8.
    zeros: Tensor,
};

pub const Attention = struct {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    q_norm: ?Tensor = null,
    k_norm: ?Tensor = null,
    q_bias: ?Tensor = null,
    k_bias: ?Tensor = null,
    v_bias: ?Tensor = null,
};
pub const Mlp = struct { gate: Dense, up: Dense, down: Dense };
pub const Layer = struct { input_norm: Tensor, post_norm: Tensor, attn: Attention, mlp: Mlp };

pub const Weights = struct {
    embed: Dense,
    head: Dense,
    norm: Tensor,
    layers: []Layer,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        gpa.free(w.layers);
    }
};

fn name(buf: []u8, a: []const u8, b: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ a, b });
}

/// `t` is bf16 with exactly `dims`, its bytes those dims' extent.
fn require(t: Tensor, dims: []const usize) error{UnexpectedLlamaTensor}!void {
    if (t.dtype != .bf16 or t.rank != dims.len or t.rank > t.shape.len) return error.UnexpectedLlamaTensor;
    if (!std.mem.eql(usize, t.shape[0..t.rank], dims)) return error.UnexpectedLlamaTensor;
    var bytes: usize = 2;
    for (dims) |n| bytes = std.math.mul(usize, bytes, n) catch return error.UnexpectedLlamaTensor;
    if (t.bytes != bytes) return error.UnexpectedLlamaTensor;
}

/// `t` is `dtype` with exactly `dims`, its bytes those dims' extent, 4-byte aligned.
fn requireAs(t: Tensor, dtype: ck.DType, dims: []const usize) error{UnexpectedLlamaTensor}!void {
    if (t.dtype != dtype or t.rank != dims.len or t.rank > t.shape.len or t.offset % 4 != 0) return error.UnexpectedLlamaTensor;
    if (!std.mem.eql(usize, t.shape[0..t.rank], dims)) return error.UnexpectedLlamaTensor;
    var bytes: usize = dtype.size();
    for (dims) |n| bytes = std.math.mul(usize, bytes, n) catch return error.UnexpectedLlamaTensor;
    if (t.bytes != bytes) return error.UnexpectedLlamaTensor;
}

/// The pack-quantized triple of `prefix ++ suffix` ("q_proj" ...) in place, its weight_shape [n, k].
fn int4(c: anytype, prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
    var buf: [256]u8 = undefined;
    const g = cfg.int4_group;
    if (n % 8 != 0 or k % 256 != 0) return error.UnexpectedLlamaTensor;
    const parts = [_]struct { []const u8, ck.DType, [2]usize }{
        .{ ".weight_packed", .i32, .{ n, k / 8 } },
        .{ ".weight_scale", .bf16, .{ n, k / g } },
        .{ ".weight_zero_point", .i32, .{ n / 8, k / g } },
        .{ ".weight_shape", .i32, .{ 2, 0 } },
    };
    var got: [parts.len]Tensor = undefined;
    for (parts, &got) |p, *t| {
        const full = try std.fmt.bufPrint(&buf, "{s}{s}{s}", .{ prefix, suffix, p[0] });
        t.* = try c.get(full);
        const dims: []const usize = if (p[2][1] == 0) p[2][0..1] else &p[2];
        requireAs(t.*, p[1], dims) catch |err| {
            std.log.err("llama: {s} is not {s}{any}", .{ full, @tagName(p[1]), dims });
            return err;
        };
    }
    const shape = got[3].host(i32);
    if (shape[0] != n or shape[1] != k) {
        std.log.err("llama: {s}{s}.weight_shape is {any}, not [{d}, {d}]", .{ prefix, suffix, shape, n, k });
        return error.UnexpectedLlamaTensor;
    }
    return .{ .buf = got[0].buffer, .off = got[0].offset, .n = n, .k = k, .int4 = .{ .scales = got[1], .zeros = got[2] } };
}

pub fn norm(c: anytype, hidden: usize, prefix: []const u8, suffix: []const u8) !Tensor {
    var buf: [256]u8 = undefined;
    const n = try name(&buf, prefix, suffix);
    const t = try c.get(n);
    require(t, &.{hidden}) catch |err| {
        std.log.err("llama: {s} is not bf16[{d}]", .{ n, hidden });
        return err;
    };
    return t;
}

/// The release's bf16 [n, k] matrix in place: k whole 256s for the GEMM's steps, 8-byte aligned for the row kernel.
pub fn dense(c: anytype, prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
    var buf: [256]u8 = undefined;
    const full = try name(&buf, prefix, suffix);
    const w = try c.get(full);
    require(w, &.{ n, k }) catch |err| {
        std.log.err("llama: {s} is not bf16[{d}, {d}]", .{ full, n, k });
        return err;
    };
    if (k % 256 != 0 or w.offset % 8 != 0) return error.UnexpectedLlamaTensor;
    return .{ .buf = w.buffer, .off = w.offset, .n = n, .k = k };
}

/// MLX's affine triple of `prefix ++ suffix` in place (core/quant/mlx_affine.zig), as the shared row kernels take it.
fn affine(c: anytype, prefix: []const u8, suffix: []const u8, n: usize, k: usize, width: quant.Width) !Dense {
    var buf: [256]u8 = undefined;
    const base = try name(&buf, prefix, suffix);
    // a float16 conversion's tables would change narrowed to the kernels' bf16: refused by name, not read
    for ([_][]const u8{ ".scales", ".biases" }) |part| {
        var tb: [272]u8 = undefined;
        if ((try c.get(try name(&tb, base, part))).dtype != .bf16) return error.UnsupportedLlamaTables;
    }
    const triple = try mlx_affine.read(c, base, .{ .n = n, .k = k, .bits = width.bits, .group = width.group });
    const r = try rows.affine(triple);
    return .{ .buf = r.w, .off = r.w_off, .n = n, .k = k, .affine = r };
}

fn tfq5OrDense(c: *const ck.Checkpoint, store: *const tfq5_store.Tfp5MetalStore, prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
    var buf: [256]u8 = undefined;
    const key = try name(&buf, prefix, suffix);
    if (store.get(key)) |w5| {
        if (w5.n != n or w5.k != k) return error.UnexpectedLlamaTensor;
        return .{ .buf = w5.words.buf, .off = w5.words.off, .n = n, .k = k, .tfq5 = w5 };
    }
    var wbuf: [128]u8 = undefined;
    return dense(c, prefix, try name(&wbuf, suffix, ".weight"), n, k);
}

fn optBias(c: *const ck.Checkpoint, width: usize, prefix: []const u8, suffix: []const u8, required: bool) !?Tensor {
    var buf: [256]u8 = undefined;
    const full = try name(&buf, prefix, suffix);
    const t = c.get(full) catch |err| {
        if (!required) return null;
        return err;
    };
    try require(t, &.{width});
    return t;
}

/// Loads a TFQ5 dense Llama/Qwen2 checkpoint: `.tffp5` projections (uniform or mixed-rowblk) + BF16 residuals.
pub fn loadTfq5(gpa: std.mem.Allocator, c: *const ck.Checkpoint, store: *const tfq5_store.Tfp5MetalStore, f: *const cfg.Config) !Weights {
    const h = f.hidden;
    const embed = try dense(c, "model.", "embed_tokens.weight", f.vocab, h);
    const head: Dense = blk: {
        if (store.get("lm_head")) |w5| {
            if (w5.n == f.vocab and w5.k == h) {
                break :blk .{ .buf = w5.words.buf, .off = w5.words.off, .n = f.vocab, .k = h, .tfq5 = w5 };
            }
        }
        if (f.tied) {
            break :blk if (c.tensors.contains("lm_head.weight")) try dense(c, "", "lm_head.weight", f.vocab, h) else embed;
        }
        break :blk try dense(c, "", "lm_head.weight", f.vocab, h);
    };
    var w = Weights{
        .embed = embed,
        .head = head,
        .norm = try norm(c, h, "model.", "norm.weight"),
        .layers = try gpa.alloc(Layer, f.layers),
    };
    errdefer w.deinit(gpa);
    for (w.layers, 0..) |*l, i| {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{i});
        var ab: [96]u8 = undefined;
        const a = try name(&ab, p, "self_attn.");
        var mb: [96]u8 = undefined;
        const m = try name(&mb, p, "mlp.");
        const qb = try optBias(c, f.queryWidth(), a, "q_proj.bias", f.attention_bias);
        const kb = try optBias(c, f.kvWidth(), a, "k_proj.bias", qb != null);
        const vb = try optBias(c, f.kvWidth(), a, "v_proj.bias", qb != null);
        l.* = .{
            .input_norm = try norm(c, h, p, "input_layernorm.weight"),
            .post_norm = try norm(c, h, p, "post_attention_layernorm.weight"),
            .attn = .{
                .q = try tfq5OrDense(c, store, a, "q_proj", f.queryWidth(), h),
                .k = try tfq5OrDense(c, store, a, "k_proj", f.kvWidth(), h),
                .v = try tfq5OrDense(c, store, a, "v_proj", f.kvWidth(), h),
                .o = try tfq5OrDense(c, store, a, "o_proj", h, f.queryWidth()),
                .q_bias = qb,
                .k_bias = kb,
                .v_bias = vb,
            },
            .mlp = .{
                .gate = try tfq5OrDense(c, store, m, "gate_proj", f.intermediate, h),
                .up = try tfq5OrDense(c, store, m, "up_proj", f.intermediate, h),
                .down = try tfq5OrDense(c, store, m, "down_proj", h, f.intermediate),
            },
        };
    }
    return w;
}

/// The embedding or head table `base` [vocab, hidden] as stored: MLX's triple, else the bf16 rows (int4 keeps both).
fn table(c: anytype, weights: cfg.Weights, base: []const u8, n: usize, k: usize) !Dense {
    if (weights.mlx()) |width| return affine(c, base, "", n, k, width);
    var buf: [64]u8 = undefined;
    return dense(c, "", try name(&buf, base, ".weight"), n, k);
}

/// A tied head reads the embedding table; a stored lm_head beside it would be a second head the config does not name.
fn tiedHead(c: anytype, embed: Dense) !Dense {
    return if (c.has("lm_head.weight")) error.LlamaHeadNotTied else embed;
}

/// A layer's projection "<prefix><suffix>" as the config's weights store it, from checkpoint `C`.
fn Proj(comptime C: type) type {
    return struct {
        c: C,
        weights: cfg.Weights,

        fn get(p: @This(), prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
            var buf: [128]u8 = undefined;
            if (p.weights.mlx()) |width| return affine(p.c, prefix, suffix, n, k, width);
            return switch (p.weights) {
                .bf16, .tfq5 => dense(p.c, prefix, try name(&buf, suffix, ".weight"), n, k),
                .int4_g32 => int4(p.c, prefix, suffix, n, k),
                else => unreachable, // the MLX widths returned above
            };
        }
    };
}

/// The model's tensors from checkpoint `c` (anything with get(name) and has(name), as the Metal checkpoint has).
pub fn load(gpa: std.mem.Allocator, c: anytype, f: *const cfg.Config) !Weights {
    const h = f.hidden;
    const embed = try table(c, f.weights, "model.embed_tokens", f.vocab, h);
    var w = Weights{
        .embed = embed,
        .head = if (f.tied) try tiedHead(c, embed) else try table(c, f.weights, "lm_head", f.vocab, h),
        .norm = try norm(c, h, "model.", "norm.weight"),
        .layers = try gpa.alloc(Layer, f.layers),
    };
    errdefer w.deinit(gpa);
    for (w.layers, 0..) |*l, i| {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{i});
        var ab: [96]u8 = undefined;
        const a = try name(&ab, p, "self_attn.");
        var mb: [96]u8 = undefined;
        const m = try name(&mb, p, "mlp.");
        const proj = Proj(@TypeOf(c)){ .c = c, .weights = f.weights };
        l.* = .{
            .input_norm = try norm(c, h, p, "input_layernorm.weight"),
            .post_norm = try norm(c, h, p, "post_attention_layernorm.weight"),
            .attn = .{
                .q = try proj.get(a, "q_proj", f.queryWidth(), h),
                .k = try proj.get(a, "k_proj", f.kvWidth(), h),
                .v = try proj.get(a, "v_proj", f.kvWidth(), h),
                .o = try proj.get(a, "o_proj", h, f.queryWidth()),
            },
            .mlp = .{
                .gate = try proj.get(m, "gate_proj", f.intermediate, h),
                .up = try proj.get(m, "up_proj", f.intermediate, h),
                .down = try proj.get(m, "down_proj", h, f.intermediate),
            },
        };
    }
    return w;
}
