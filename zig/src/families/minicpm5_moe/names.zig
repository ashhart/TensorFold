//! Every stored MiniCPM5 MoE tensor with its shape and dtype, for the BF16 layout and the TFQ-4.50 non-expert file.
const std = @import("std");
const cfg = @import("config.zig");

pub const Dtype = enum {
    bf16,
    f32,

    pub fn bytes(d: Dtype) u64 {
        return switch (d) {
            .bf16 => 2,
            .f32 => 4,
        };
    }
    pub fn name(d: Dtype) []const u8 {
        return switch (d) {
            .bf16 => "BF16",
            .f32 => "F32",
        };
    }
};

/// BF16 stores every expert in safetensors; TFQ-4.50 keeps experts in per-layer moe_LNN.tffp6 sidecars.
pub const Layout = enum { bf16, tfq };

/// One tensor: a matrix [rows, cols], or a vector when cols is 0.
pub const Tensor = struct {
    name: []const u8,
    rows: u64,
    cols: u64,
    dtype: Dtype,

    pub fn bytes(t: Tensor) u64 {
        return t.rows * @max(t.cols, 1) * t.dtype.bytes();
    }
    pub fn rank(t: Tensor) usize {
        return if (t.cols == 0) 1 else 2;
    }
};

/// The stored tensors of `layout`, in a fixed order: embedding, layers in order, final norm, head.
pub fn list(a: std.mem.Allocator, c: cfg.Config, layout: Layout) ![]Tensor {
    var out: std.ArrayList(Tensor) = .empty;
    errdefer out.deinit(a);
    const h: u64 = c.hidden;
    try out.append(a, .{ .name = "model.embed_tokens.weight", .rows = c.vocab, .cols = h, .dtype = .bf16 });
    for (0..c.layers) |l| {
        try add(a, &out, l, "input_layernorm.weight", h, 0, .bf16);
        try add(a, &out, l, "post_attention_layernorm.weight", h, 0, .bf16);
        try add(a, &out, l, "self_attn.q_proj.weight", c.qRows(), h, .bf16);
        try add(a, &out, l, "self_attn.k_proj.weight", c.kvRows(), h, .bf16);
        try add(a, &out, l, "self_attn.v_proj.weight", c.kvRows(), h, .bf16);
        try add(a, &out, l, "self_attn.o_proj.weight", h, c.attnWidth(), .bf16);
        if (!c.isMoe(l)) {
            try mlp(a, &out, l, "mlp", c.intermediate, h);
            continue;
        }
        try add(a, &out, l, "mlp.gate.weight", c.experts, h, .bf16);
        try add(a, &out, l, "mlp.gate.e_score_correction_bias", c.experts, 0, .f32);
        if (layout == .tfq) continue;
        for (0..c.experts) |e| {
            var buf: [32]u8 = undefined;
            try mlp(a, &out, l, try std.fmt.bufPrint(&buf, "mlp.experts.{d}", .{e}), c.moe_inter, h);
        }
        if (c.shared > 0) try mlp(a, &out, l, "mlp.shared_experts", c.sharedInter(), h);
    }
    try out.append(a, .{ .name = "model.norm.weight", .rows = h, .cols = 0, .dtype = .bf16 });
    if (!c.tie) try out.append(a, .{ .name = "lm_head.weight", .rows = c.vocab, .cols = h, .dtype = .bf16 });
    return out.toOwnedSlice(a);
}

fn add(a: std.mem.Allocator, out: *std.ArrayList(Tensor), layer: usize, suffix: []const u8, rows: u64, cols: u64, dtype: Dtype) !void {
    const name = try std.fmt.allocPrint(a, "model.layers.{d}.{s}", .{ layer, suffix });
    try out.append(a, .{ .name = name, .rows = rows, .cols = cols, .dtype = dtype });
}

fn mlp(a: std.mem.Allocator, out: *std.ArrayList(Tensor), layer: usize, prefix: []const u8, inter: u64, hidden: u64) !void {
    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
        var buf: [64]u8 = undefined;
        const suffix = try std.fmt.bufPrint(&buf, "{s}.{s}.weight", .{ prefix, proj });
        const down = std.mem.eql(u8, proj, "down_proj");
        try add(a, out, layer, suffix, if (down) hidden else inter, if (down) inter else hidden, .bf16);
    }
}

/// The bytes `list` stores: what a matching index's metadata.total_size must say.
pub fn totalBytes(tensors: []const Tensor) u64 {
    var n: u64 = 0;
    for (tensors) |t| n += t.bytes();
    return n;
}

/// The routed expert parameters a layer keeps outside the non-expert file (gate, up and down of each expert).
pub fn expertParams(c: cfg.Config) u64 {
    return 3 * @as(u64, c.hidden) * (@as(u64, c.experts) * c.moe_inter + c.sharedInter());
}

/// The sidecar names the TFQ-4.50 release stores for one MoE layer: eNNN.{gate,up,down}, then shared.*.
pub fn sidecarTensors(c: cfg.Config) u32 {
    return 3 * (c.experts + @intFromBool(c.shared > 0));
}

/// The per-layer expert sidecar's file name, two digits at least, as the release names it.
pub fn sidecarName(buf: []u8, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "moe_L{d:0>2}.tffp6", .{layer});
}
