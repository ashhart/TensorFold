//! Universal GGUF weight loader: maps GGUF tensor names to TensorFold canonical names and repacks quants.
const std = @import("std");
const builtin = @import("builtin");
const g = @import("gguf.zig");
const admit = @import("gguf_admit.zig");
const dequant = @import("gguf_dequant.zig");
const Allocator = std.mem.Allocator;

/// Borrowed dense bytes (zero-copy over the GGUF buffer/mmap) or owned exact affine repack storage.
pub const Storage = union(enum) {
    dense: []const u8,
    affine: g.affine.Affine,

    pub fn deinit(s: *Storage) void {
        switch (s.*) {
            .dense => {},
            .affine => |*a| a.deinit(),
        }
    }
};

/// One admitted weight with both its original GGUF name and its canonical TensorFold name.
pub const Weight = struct {
    gguf_name: []const u8,
    native_name: []const u8,
    kind: g.TensorKind,
    rank: u8,
    /// GGUF contiguous-first shape: for 2D matrices, shape[0] = cols (in), shape[1] = rows (out).
    shape: [4]u64,
    storage: Storage,

    /// Computes out[rows] = W[rows, cols] * x[cols] using exact dense or affine host projection.
    pub fn project(w: *const Weight, x: []const f32, out: []f32) !void {
        if (w.rank != 2) return error.InvalidProjectionShape;
        const cols: usize = std.math.cast(usize, w.shape[0]) orelse return error.InvalidProjectionShape;
        const rows: usize = std.math.cast(usize, w.shape[1]) orelse return error.InvalidProjectionShape;
        switch (w.storage) {
            .dense => |bytes| if (w.kind == .f16 and cols % 4 == 0 and rows >= 4)
                try projectF16(bytes, rows, cols, x, out)
            else
                try dequant.projectDense(w.kind, bytes, rows, cols, x, out),
            .affine => |*aff| try dequant.projectAffine(aff, rows, cols, x, out),
        }
    }

    /// Reads a 1D dense tensor (RMSNorm weights or biases) into f32 `out`.
    pub fn readVector(w: *const Weight, out: []f32) !void {
        if (w.rank != 1 or out.len != w.shape[0]) return error.InvalidProjectionShape;
        switch (w.storage) {
            .dense => |bytes| try dequant.dequantizeSlice(w.kind, bytes, out),
            .affine => return error.InvalidProjectionShape,
        }
    }

    /// Reads one row of a 2D embedding/weight matrix into f32 `out` without materializing the full table.
    pub fn readRow(w: *const Weight, row: usize, out: []f32) !void {
        if (w.rank != 2 or row >= w.shape[1] or out.len != w.shape[0]) return error.InvalidProjectionShape;
        const cols: usize = @intCast(w.shape[0]);
        switch (w.storage) {
            .dense => |bytes| {
                const elem_bytes = w.kind.block().bytes;
                const stride = cols * elem_bytes;
                try dequant.dequantizeSlice(w.kind, bytes[row * stride ..][0..stride], out);
            },
            .affine => |*aff| try dequant.dequantizeAffineRow(aff, row, cols, out),
        }
    }
};

const F64x4 = @Vector(4, f64);

inline fn f16Weights(bytes: *const [8]u8) F64x4 {
    const encoded: @Vector(4, u16) = @bitCast(bytes.*);
    const bits = if (builtin.cpu.arch.endian() == .little) encoded else @byteSwap(encoded);
    const values: @Vector(4, f16) = @bitCast(bits);
    const widened: @Vector(4, f32) = @floatCast(values);
    return @floatCast(widened);
}

/// One FP64 accumulator per row: every row still adds its products in column order.
fn projectF16(weights: []const u8, rows: usize, cols: usize, x: []const f32, out: []f32) !void {
    if (out.len != rows or x.len != cols or cols == 0) return error.InvalidProjectionShape;
    const stride = std.math.mul(usize, cols, 2) catch return error.InvalidProjectionShape;
    const size = std.math.mul(usize, rows, stride) catch return error.InvalidProjectionShape;
    if (weights.len != size) return error.InvalidProjectionShape;

    var r: usize = 0;
    while (r + 4 <= rows) : (r += 4) {
        const row_data = weights[r * stride ..][0 .. 4 * stride];
        var sum: F64x4 = @splat(0);
        var c: usize = 0;
        while (c < cols) : (c += 4) {
            const inputs: F64x4 = @floatCast(@as(@Vector(4, f32), x[c..][0..4].*));
            var products: [4]F64x4 = undefined;
            inline for (0..4) |i| products[i] = f16Weights(row_data[i * stride + c * 2 ..][0..8]) * inputs;
            inline for (0..4) |j| sum += F64x4{ products[0][j], products[1][j], products[2][j], products[3][j] };
        }
        const narrow: @Vector(4, f32) = @floatCast(sum);
        out[r..][0..4].* = narrow;
    }
    if (r < rows) try dequant.projectDense(.f16, weights[r * stride ..], rows - r, cols, x, out[r..]);
}

test "dense FP16 row tiles preserve scalar accumulation and handle a row tail" {
    const rows = 9;
    const cols = 20;
    var raw: [2 * rows * cols + 1]u8 = undefined;
    const bytes = raw[1..];
    var x: [cols]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(97);
    const rng = prng.random();
    for (&x) |*value| value.* = rng.floatNorm(f32);
    x[0..4].* = .{ 0x1p70, 1, -0x1p70, 1 };
    for (0..rows * cols) |i| {
        const value: f16 = if (i < 4) 1 else if (i < cols) 0 else @floatCast(rng.floatNorm(f32) * 0.1);
        std.mem.writeInt(u16, bytes[2 * i ..][0..2], @bitCast(value), .little);
    }
    var expected: [rows]f32 = undefined;
    var actual: [rows]f32 = undefined;
    var weight: Weight = .{
        .gguf_name = "test.weight",
        .native_name = "test.weight",
        .kind = .f16,
        .rank = 2,
        .shape = .{ cols, rows, 0, 0 },
        .storage = .{ .dense = bytes },
    };
    try dequant.projectDense(.f16, bytes, rows, cols, &x, &expected);
    try weight.project(&x, &actual);
    try std.testing.expectEqual(@as(f32, 1), actual[0]);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&actual));
    weight.storage.dense = bytes[1..];
    try std.testing.expectError(error.InvalidProjectionShape, weight.project(&x, &actual));
}

/// Maps a GGUF tensor name into TensorFold's canonical HuggingFace-style tensor name.
pub fn canonicalName(a: Allocator, gguf_name: []const u8) Allocator.Error![]const u8 {
    if (std.mem.eql(u8, gguf_name, "token_embd.weight")) return a.dupe(u8, "model.embed_tokens.weight");
    if (std.mem.eql(u8, gguf_name, "output_norm.weight")) return a.dupe(u8, "model.norm.weight");
    if (std.mem.eql(u8, gguf_name, "output.weight")) return a.dupe(u8, "lm_head.weight");
    if (!std.mem.startsWith(u8, gguf_name, "blk.")) return a.dupe(u8, gguf_name);

    const rest = gguf_name[4..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return a.dupe(u8, gguf_name);
    const layer = rest[0..dot];
    const suffix = rest[dot + 1 ..];

    const mapped = mapLayerSuffix(suffix);
    if (mapped) |native| return std.fmt.allocPrint(a, "model.layers.{s}.{s}", .{ layer, native });

    inline for (.{
        .{ "ffn_gate.", "gate_proj" },
        .{ "ffn_up.", "up_proj" },
        .{ "ffn_down.", "down_proj" },
    }) |pair| {
        if (std.mem.startsWith(u8, suffix, pair[0]) and std.mem.endsWith(u8, suffix, ".weight")) {
            const mid = suffix[pair[0].len .. suffix.len - 7];
            return std.fmt.allocPrint(a, "model.layers.{s}.mlp.experts.{s}.{s}.weight", .{ layer, mid, pair[1] });
        }
    }
    return a.dupe(u8, gguf_name);
}

fn mapLayerSuffix(suffix: []const u8) ?[]const u8 {
    const map = [_]struct { []const u8, []const u8 }{
        .{ "attn_norm.weight", "input_layernorm.weight" },
        .{ "ffn_norm.weight", "post_attention_layernorm.weight" },
        .{ "post_attention_norm.weight", "post_attention_layernorm.weight" },
        .{ "attn_q.weight", "self_attn.q_proj.weight" },
        .{ "attn_q.bias", "self_attn.q_proj.bias" },
        .{ "attn_k.weight", "self_attn.k_proj.weight" },
        .{ "attn_k.bias", "self_attn.k_proj.bias" },
        .{ "attn_v.weight", "self_attn.v_proj.weight" },
        .{ "attn_v.bias", "self_attn.v_proj.bias" },
        .{ "attn_output.weight", "self_attn.o_proj.weight" },
        .{ "attn_output.bias", "self_attn.o_proj.bias" },
        .{ "attn_q_norm.weight", "self_attn.q_norm.weight" },
        .{ "attn_k_norm.weight", "self_attn.k_norm.weight" },
        .{ "ffn_gate.weight", "mlp.gate_proj.weight" },
        .{ "ffn_up.weight", "mlp.up_proj.weight" },
        .{ "ffn_down.weight", "mlp.down_proj.weight" },
        .{ "ffn_gate_inp.weight", "mlp.gate.weight" },
        .{ "ffn_gate_exps.weight", "mlp.experts.gate_proj.weight" },
        .{ "ffn_up_exps.weight", "mlp.experts.up_proj.weight" },
        .{ "ffn_down_exps.weight", "mlp.experts.down_proj.weight" },
        .{ "attn_qkv.weight", "linear_attn.in_proj_qkv.weight" },
        .{ "attn_gate.weight", "linear_attn.in_proj_z.weight" },
        .{ "ssm_alpha.weight", "linear_attn.in_proj_a.weight" },
        .{ "ssm_beta.weight", "linear_attn.in_proj_b.weight" },
        .{ "ssm_out.weight", "linear_attn.out_proj.weight" },
        .{ "ssm_conv1d.weight", "linear_attn.conv1d.weight" },
        .{ "ssm_a", "linear_attn.A_log" },
        .{ "ssm_dt.bias", "linear_attn.dt_bias" },
        .{ "ssm_norm.weight", "linear_attn.norm.weight" },
    };
    for (map) |entry| {
        if (std.mem.eql(u8, suffix, entry[0])) return entry[1];
    }
    return null;
}

/// Loaded and validated GGUF weights indexed by both canonical TensorFold name and GGUF name.
pub const Loaded = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    admitted: admit.Admitted,
    weights: []Weight,
    by_native: std.StringHashMapUnmanaged(usize) = .empty,
    by_gguf: std.StringHashMapUnmanaged(usize) = .empty,

    /// Validates `doc`, maps all tensor identities, borrows dense weights and repacks plain quants.
    pub fn loadFromDocument(gpa: Allocator, doc: *const g.Document, pa: Allocator, problem: *[]const u8) !Loaded {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const info = admit.inspectDocument(a, doc, problem) catch |err| {
            if (err == error.Refused and problem.*.len > 0) problem.* = try pa.dupe(u8, problem.*);
            return err;
        };
        const weights = try gpa.alloc(Weight, doc.tensors.len);
        var built: usize = 0;
        errdefer {
            for (weights[0..built]) |*w| w.storage.deinit();
            gpa.free(weights);
        }
        var by_native: std.StringHashMapUnmanaged(usize) = .empty;
        errdefer by_native.deinit(gpa);
        var by_gguf: std.StringHashMapUnmanaged(usize) = .empty;
        errdefer by_gguf.deinit(gpa);

        try by_native.ensureTotalCapacity(gpa, @intCast(doc.tensors.len));
        try by_gguf.ensureTotalCapacity(gpa, @intCast(doc.tensors.len));

        for (doc.tensors, 0..) |t, i| {
            const gguf_copy = try a.dupe(u8, t.name);
            const native_copy = try canonicalName(a, t.name);
            const storage: Storage = if (admit.isDenseKind(t.kind))
                .{ .dense = t.bytes }
            else
                .{ .affine = g.affine.repack(gpa, t.kind, t.bytes) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    problem.* = try std.fmt.allocPrint(pa, "GGUF: tensor '{s}' failed exact repack ({s})", .{ t.name, @errorName(err) });
                    return error.Refused;
                } };
            weights[i] = .{
                .gguf_name = gguf_copy,
                .native_name = native_copy,
                .kind = t.kind,
                .rank = t.rank,
                .shape = t.shape,
                .storage = storage,
            };
            built = i + 1;
            by_gguf.putAssumeCapacity(gguf_copy, i);
            by_native.putAssumeCapacity(native_copy, i);
        }

        return .{
            .gpa = gpa,
            .arena = arena,
            .admitted = info,
            .weights = weights,
            .by_native = by_native,
            .by_gguf = by_gguf,
        };
    }

    pub fn deinit(l: *Loaded) void {
        l.by_gguf.deinit(l.gpa);
        l.by_native.deinit(l.gpa);
        for (l.weights) |*w| w.storage.deinit();
        l.gpa.free(l.weights);
        l.arena.deinit();
        l.* = undefined;
    }

    /// Looks up a weight by canonical TensorFold name (e.g. "model.layers.0.self_attn.q_proj.weight").
    pub fn get(l: *const Loaded, native_name: []const u8) ?*const Weight {
        const idx = l.by_native.get(native_name) orelse return null;
        return &l.weights[idx];
    }

    /// Looks up a weight by original GGUF tensor name (e.g. "blk.0.attn_q.weight").
    pub fn getGguf(l: *const Loaded, gguf_name: []const u8) ?*const Weight {
        const idx = l.by_gguf.get(gguf_name) orelse return null;
        return &l.weights[idx];
    }

    /// Returns lm_head.weight, or token_embd.weight when embeddings are tied.
    pub fn lmHead(l: *const Loaded) ?*const Weight {
        return l.get("lm_head.weight") orelse if (l.admitted.tied_embeddings) l.get("model.embed_tokens.weight") else null;
    }

    /// Extracts one embedding row into `out` (length == hidden).
    pub fn embeddingRow(l: *const Loaded, token_id: u32, out: []f32) !void {
        const embd = l.get("model.embed_tokens.weight") orelse return error.MissingEmbedding;
        try embd.readRow(token_id, out);
    }
};
