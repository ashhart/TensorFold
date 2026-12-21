//! GLM DSA pack-quantized INT4 g32 storage admission and exact host oracle; no device execution is enabled.
const std = @import("std");
const core = @import("core");
const pq = core.quant.pack_quantized;
const cfg = @import("config.zig");
pub const geometry = @import("config_dsa.zig");
pub const Why = pq.Why;
const Tensor = core.checkpoint.Tensor;
const bf = core.bf16_round;

pub const Admission = struct {
    shape: cfg.Config,
    quant: pq.Config,

    pub fn deinit(c: *Admission) void {
        c.quant.deinit();
    }
};

fn refuse(why: *Why, comptime fmt: []const u8, args: anytype) error{UnsupportedQuantization} {
    why.set(fmt, args);
    return error.UnsupportedQuantization;
}

/// Other quantization methods return null. GLM's existing geometry parser remains the shape authority.
pub fn admit(a: std.mem.Allocator, json: []const u8, why: *Why) !?Admission {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuse(why, "config: expected an object", .{});
    const block = cfg.quantBlock(parsed.value.object) orelse return null;
    var q = try pq.quantization(a, block, why) orelse return null;
    errdefer q.deinit();
    for (q.groups) |g| if (g.scheme.bits != 4 or g.scheme.group != 32)
        return refuse(why, "GLM weights: int{d} g{d}, expected int4 g32", .{ g.scheme.bits, g.scheme.group });
    const c = geometry.parse(a, json) catch |err| {
        why.set("GLM geometry: {t}", .{err});
        return err;
    };
    if (c.layers == 0 or c.hidden == 0 or c.vocab == 0 or c.topk == 0 or c.mla_heads == 0 or c.dense_inter == 0)
        return refuse(why, "GLM geometry: empty layer, width, vocabulary, heads or top-k", .{});
    return .{ .shape = c, .quant = q };
}

/// Stored payload bytes. Shape records are counted separately; no allocator or device padding is assumed.
pub const Bytes = struct {
    dense: usize = 0,
    experts: usize = 0,
    bf16: usize = 0,
    metadata: usize = 0,
    auxiliary: usize = 0,

    pub fn total(b: Bytes) usize {
        return b.dense + b.experts + b.bf16 + b.metadata + b.auxiliary;
    }

    fn add(b: *Bytes, other: Bytes) !void {
        inline for (.{ "dense", "experts", "bf16", "metadata", "auxiliary" }) |f|
            @field(b, f) = try std.math.add(usize, @field(b, f), @field(other, f));
        var sum: usize = 0;
        inline for (.{ "dense", "experts", "bf16", "metadata", "auxiliary" }) |f|
            sum = try std.math.add(usize, sum, @field(b, f));
    }
};

pub const Verified = struct {
    layers: [cfg.max_layers]Bytes = @splat(.{}),
    global: Bytes = .{},
    checkpoint: Bytes = .{},
};

pub const Weight = union(enum) {
    bf16: Tensor,
    quantized: pq.Host,

    pub fn expand(w: Weight, out: []u16) !void {
        switch (w) {
            .quantized => |h| try pq.expand(h, out),
            .bf16 => |t| {
                if (out.len != t.numel()) return error.BadLength;
                for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little);
            },
        }
    }

    pub fn bytes(w: Weight) usize {
        return switch (w) {
            .bf16 => |t| t.bytes.len,
            .quantized => |h| h.codes.len + h.scales.len + h.zeros.len,
        };
    }
};

fn absent(ck: anytype, module: []const u8, comptime suffix: []const u8, why: *Why) !void {
    var buf: [320]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}." ++ suffix, .{module});
    if (ck.has(name)) {
        why.set("{s}: conflicts with the admitted storage", .{name});
        return error.UnexpectedTensor;
    }
}

fn tensor(ck: anytype, name: []const u8, dtype: core.checkpoint.DType, shape: []const usize, why: *Why) !Tensor {
    if (!ck.has(name)) {
        why.set("{s}: absent", .{name});
        return error.MissingTensor;
    }
    const t = try ck.get(name);
    var size = dtype.size();
    for (shape) |d| size = try std.math.mul(usize, size, d);
    if (!t.is(dtype, shape) or t.bytes.len != size) {
        why.set("{s}: {t} {any}, expected {t} {any}", .{ name, t.dtype, t.shape[0..t.rank], dtype, shape });
        return error.UnexpectedTensor;
    }
    return t;
}

fn plain(ck: anytype, module: []const u8, shape: []const usize, why: *Why) !Tensor {
    inline for (.{ "weight_packed", "weight_scale", "weight_zero_point", "weight_shape", "weight_g_idx" }) |suffix|
        try absent(ck, module, suffix, why);
    var buf: [320]u8 = undefined;
    return tensor(ck, try std.fmt.bufPrint(&buf, "{s}.weight", .{module}), .bf16, shape, why);
}

/// A Linear's actual stored tensors, including ignored BF16 modules. Nothing is converted at admission.
pub fn read(c: *const Admission, ck: anytype, module: []const u8, n: usize, k: usize, why: *Why) !Weight {
    if (n == 0 or k == 0) return refuse(why, "{s}: empty matrix [{d}, {d}]", .{ module, n, k });
    _ = std.math.mul(usize, n, k) catch return refuse(why, "{s}: matrix shape overflows", .{module});
    if (c.quant.ignored(module)) return .{ .bf16 = try plain(ck, module, &.{ n, k }, why) };
    const scheme = c.quant.schemeOf(module) orelse
        return refuse(why, "{s}: no quantization group targets it", .{module});
    if (scheme.bits != 4 or scheme.group != 32)
        return refuse(why, "{s}: expected int4 g32", .{module});
    try absent(ck, module, "weight", why);
    return .{ .quantized = try pq.read(ck, module, scheme, n, k, why) };
}

/// Compare against independently obtained BF16 reference bits; valid but altered payloads need this oracle.
pub fn reference(w: Weight, module: []const u8, expected: []const u16, why: *Why) !void {
    const len = switch (w) {
        .bf16 => |t| t.numel(),
        .quantized => |h| h.n * h.k,
    };
    if (len != expected.len) return error.BadLength;
    for (expected, 0..) |want, i| {
        const got = switch (w) {
            .bf16 => |t| std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little),
            .quantized => |h| bf.bits(pq.value(h, i / h.k, i % h.k)),
        };
        if (got != want) {
            why.set("{s}: BF16 reference differs at element {d}: {x} != {x}", .{ module, i, got, want });
            return error.ReferenceMismatch;
        }
    }
}

fn linear(c: *const Admission, ck: anytype, name: []const u8, n: usize, k: usize, expert: bool, why: *Why) !Bytes {
    const w = try read(c, ck, name, n, k, why);
    var b: Bytes = .{};
    if (w == .bf16) {
        b.bf16 = w.bytes();
    } else {
        if (expert) b.experts = w.bytes() else b.dense = w.bytes();
        var buf: [320]u8 = undefined;
        const shape = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_shape", .{name}));
        b.metadata = shape.bytes.len;
    }
    return b;
}

fn vector(ck: anytype, module: []const u8, n: usize, why: *Why) !Bytes {
    const t = try plain(ck, module, &.{n}, why);
    return .{ .bf16 = t.bytes.len };
}

/// Verify every expected backbone/MTP projection and BF16 tensor before reporting its stored resident budget.
pub fn verify(c: *const Admission, ck: anytype, why: *Why) !Verified {
    var v: Verified = .{};
    const s = c.shape;
    var buf: [320]u8 = undefined;
    v.global.bf16 = (try plain(ck, "model.embed_tokens", &.{ s.vocab, s.hidden }, why)).bytes.len;
    try v.global.add(try vector(ck, "model.norm", s.hidden, why));
    try v.global.add(try linear(c, ck, "lm_head", s.vocab, s.hidden, false, why));
    try v.checkpoint.add(v.global);
    for (0..s.layers + s.mtp) |i| {
        v.layers[i] = try layer(c, ck, i, why);
        if (i == s.layers) {
            inline for (.{ "enorm", "hnorm", "shared_head.norm" }) |part| {
                const name = try std.fmt.bufPrint(&buf, "model.layers.{d}." ++ part, .{i});
                try v.layers[i].add(try vector(ck, name, s.hidden, why));
            }
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.eh_proj", .{i});
            try v.layers[i].add(try linear(c, ck, name, s.hidden, 2 * @as(usize, s.hidden), false, why));
        }
        try v.checkpoint.add(v.layers[i]);
    }
    return v;
}

/// Whole stored checkpoints must have exactly the verified inventory, independent of any caller's used set.
pub fn verifyCheckpoint(c: *const Admission, ck: *core.Checkpoint, why: *Why) !Verified {
    if (ck.scope.len != 0 or ck.coded != null or ck.fitq != null)
        return refuse(why, "GLM pack-quantized: expected a whole stored safetensors checkpoint", .{});
    for (ck.files.items) |file| if (file.filtered)
        return refuse(why, "GLM pack-quantized: prefix-filtered checkpoint inventory", .{});
    var view = ck.*;
    view.used = .{};
    defer view.used.deinit(view.gpa);
    const v = try verify(c, &view, why);
    var seen: std.StringHashMapUnmanaged(void) = .{};
    defer seen.deinit(ck.gpa);
    for (ck.files.items) |file| for (file.names.keys()) |name| {
        if (!view.used.contains(name) or seen.contains(name)) {
            why.set("{s}: unexpected or duplicate checkpoint tensor", .{name});
            return error.UnexpectedTensor;
        }
        try seen.put(ck.gpa, name, {});
    };
    return v;
}

fn layer(c: *const Admission, ck: anytype, i: usize, why: *Why) !Bytes {
    const s = c.shape;
    const h: usize = s.hidden;
    const heads: usize = s.mla_heads;
    var b: Bytes = .{};
    var buf: [320]u8 = undefined;
    const Proj = struct { part: []const u8, n: usize, k: usize };
    const attention = [_]Proj{
        .{ .part = "q_a_proj", .n = s.q_lora, .k = h },
        .{ .part = "q_b_proj", .n = heads * (s.nope + s.rope), .k = s.q_lora },
        .{ .part = "kv_a_proj_with_mqa", .n = s.kv_lora + s.rope, .k = h },
        .{ .part = "kv_b_proj", .n = heads * (s.nope + s.v_dim), .k = s.kv_lora },
        .{ .part = "o_proj", .n = h, .k = heads * s.v_dim },
    };
    for (attention) |p| {
        const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.{s}", .{ i, p.part });
        try b.add(try linear(c, ck, name, p.n, p.k, false, why));
    }
    const norms = [_]struct { []const u8, usize }{
        .{ "input_layernorm", h },                .{ "post_attention_layernorm", h },
        .{ "self_attn.q_a_layernorm", s.q_lora }, .{ "self_attn.kv_a_layernorm", s.kv_lora },
    };
    for (norms) |p| {
        const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.{s}", .{ i, p[0] });
        try b.add(try vector(ck, name, p[1], why));
    }
    if (!s.shared.isSet(i)) {
        const index = [_]Proj{
            .{ .part = "wq_b", .n = @as(usize, s.i_heads) * s.i_dim, .k = s.q_lora },
            .{ .part = "wk", .n = s.i_dim, .k = h },
            .{ .part = "weights_proj", .n = s.i_heads, .k = h },
        };
        for (index) |p| {
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.indexer.{s}", .{ i, p.part });
            try b.add(try linear(c, ck, name, p.n, p.k, false, why));
        }
        const norm = try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.indexer.k_norm", .{i});
        try b.add(try vector(ck, norm, s.i_dim, why));
        const bias = try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.indexer.k_norm.bias", .{i});
        b.bf16 = try std.math.add(usize, b.bf16, (try tensor(ck, bias, .bf16, &.{s.i_dim}, why)).bytes.len);
    }
    const moe = i >= s.dense_layers;
    const inter = if (moe) s.shared_inter else s.dense_inter;
    inline for (.{ "gate_proj", "up_proj", "down_proj" }, 0..) |part, p| {
        const n: usize = if (p == 2) h else inter;
        const k: usize = if (p == 2) inter else h;
        const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.{s}" ++ part, .{
            i, if (moe) @as([]const u8, "shared_experts.") else "",
        });
        try b.add(try linear(c, ck, name, n, k, false, why));
        if (moe) for (0..s.experts) |e| {
            const en = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.experts.{d}." ++ part, .{ i, e });
            try b.add(try linear(c, ck, en, if (p == 2) h else s.moe_inter, if (p == 2) s.moe_inter else h, true, why));
        };
    }
    if (moe) {
        const gate = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.gate", .{i});
        try b.add(try linear(c, ck, gate, s.experts, h, false, why));
        const bias = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.gate.e_score_correction_bias", .{i});
        b.auxiliary = (try tensor(ck, bias, .f32, &.{s.experts}, why)).bytes.len;
    }
    return b;
}

test {
    _ = @import("pack_quantized_test.zig");
}
