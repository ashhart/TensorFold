//! Fixed dense Qwen EXLR8 release shapes, including each release's native BF16 MTP and image tower.
const std = @import("std");
/// One release's text geometry, manifest names and stored trellis widths.
pub const Dims = struct { hidden: usize, intermediate: usize, layers: usize, linear_heads: usize, qkv: usize, z: usize, q: usize, attn_out: usize, matrices: usize, profiles: []const []const u8, widths: []const u8, text_only: bool = false };
/// Qwen3.8-27B bit235: 64 layers, K2 or K3 per matrix.
pub const qwen27: Dims = .{ .hidden = 5120, .intermediate = 17408, .layers = 64, .linear_heads = 48, .qkv = 10240, .z = 6144, .q = 12288, .attn_out = 6144, .matrices = 400, .profiles = &.{"bit235"}, .widths = &.{ 2, 3 } };
/// Ornith-1.5-9B: 32 layers, every matrix stored at K2, K3 and K4, one manifest per width.
pub const ornith9b: Dims = .{ .hidden = 4096, .intermediate = 12288, .layers = 32, .linear_heads = 32, .qkv = 8192, .z = 4096, .q = 8192, .attn_out = 4096, .matrices = 200, .profiles = &.{ "k2", "k3", "k4" }, .widths = &.{ 2, 3, 4 } };
/// Tessa retains only bit215's K2/K3 choices, a packed head and BF16 text tensors.
pub const tessa: Dims = blk: {
    var d = ornith9b;
    d.profiles = &.{"bit215"};
    d.widths = &.{ 2, 3 };
    d.text_only = true;
    break :blk d;
};
/// Publisher identity for Tessa's vocabulary file at revision e3d1ebe79b.
pub const tessa_vocab = struct {
    pub const file = "dense/exlr8-vocab.safetensors";
    pub const sha256 = "fc7a358521939463dd35ebd8385afcd00a64f975ef9b9b301c74969955f0f65d";
    pub const bytes: usize = 2606375888;
};
pub const all = [_]Dims{ qwen27, ornith9b, tessa };
pub const hidden = qwen27.hidden;
pub const intermediate = qwen27.intermediate;
pub const vocab = 248320;
pub const layers = qwen27.layers;
/// The release whose manifests carry this name, if any.
pub fn byProfile(profile: []const u8) ?usize {
    inline for (all, 0..) |d, i| for (d.profiles) |p| if (std.mem.eql(u8, p, profile)) return i;
    return null;
}
pub fn width(comptime d: Dims, k: i64) bool {
    for (d.widths) |w| if (k == w) return true;
    return false;
}
pub fn linear(layer: usize) bool {
    return (layer + 1) % 4 != 0;
}
pub fn projection(comptime d: Dims, name: []const u8, layer: usize) ?[2]usize {
    const table = .{
        .{ "mlp.gate_proj", d.intermediate, d.hidden },  .{ "mlp.up_proj", d.intermediate, d.hidden }, .{ "mlp.down_proj", d.hidden, d.intermediate },
        .{ "linear_attn.in_proj_qkv", d.qkv, d.hidden }, .{ "linear_attn.in_proj_z", d.z, d.hidden },  .{ "linear_attn.out_proj", d.hidden, d.z },
        .{ "self_attn.q_proj", d.q, d.hidden },          .{ "self_attn.k_proj", 1024, d.hidden },      .{ "self_attn.v_proj", 1024, d.hidden },
        .{ "self_attn.o_proj", d.hidden, d.attn_out },
    };
    inline for (table) |item| if (std.mem.eql(u8, name, item[0])) {
        if (std.mem.startsWith(u8, name, "linear_attn.") and !linear(layer)) return null;
        if (std.mem.startsWith(u8, name, "self_attn.") and linear(layer)) return null;
        return .{ item[1], item[2] };
    };
    return null;
}
pub fn plainShape(comptime d: Dims, name: []const u8, layer: usize) ?[]const usize {
    if (std.mem.eql(u8, name, "input_layernorm.weight") or std.mem.eql(u8, name, "post_attention_layernorm.weight")) return &.{d.hidden};
    if (linear(layer)) {
        if (std.mem.eql(u8, name, "linear_attn.A_log") or std.mem.eql(u8, name, "linear_attn.dt_bias")) return &.{d.linear_heads};
        if (std.mem.eql(u8, name, "linear_attn.norm.weight")) return &.{128};
        if (std.mem.eql(u8, name, "linear_attn.conv1d.weight")) return &.{ d.qkv, 1, 4 };
        if (std.mem.eql(u8, name, "linear_attn.in_proj_a.weight") or std.mem.eql(u8, name, "linear_attn.in_proj_b.weight")) return &.{ d.linear_heads, d.hidden };
    } else if (std.mem.eql(u8, name, "self_attn.q_norm.weight") or std.mem.eql(u8, name, "self_attn.k_norm.weight")) return &.{256};
    return null;
}
pub fn mtpShape(comptime d: Dims, name: []const u8) ?[]const usize {
    if (std.mem.eql(u8, name, "mtp.fc.weight")) return &.{ d.hidden, 2 * d.hidden };
    inline for (.{ "mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight" }) |n| if (std.mem.eql(u8, name, n)) return &.{d.hidden};
    if (!std.mem.startsWith(u8, name, "mtp.layers.0.")) return null;
    const suffix = name[13..];
    if (std.mem.eql(u8, suffix, "self_attn.q_norm.weight") or std.mem.eql(u8, suffix, "self_attn.k_norm.weight")) return &.{256};
    if (!std.mem.endsWith(u8, suffix, ".weight")) return null;
    const dims = projection(d, suffix[0 .. suffix.len - 7], 3) orelse return null;
    inline for (.{ "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj" }) |key| {
        if (std.mem.eql(u8, suffix[0 .. suffix.len - 7], key)) {
            const frozen = comptime projection(d, key, 3).?;
            _ = dims;
            return &frozen;
        }
    }
    return null;
}
pub fn visionShape(comptime d: Dims, name: []const u8) ?[]const usize {
    const prefix = "model.visual.blocks.";
    if (std.mem.startsWith(u8, name, prefix)) {
        const rest = name[prefix.len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const id = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        if (id >= 27) return null;
        const suffix = rest[dot + 1 ..];
        inline for (.{ .{ "attn.proj", 1152, 1152 }, .{ "attn.qkv", 3456, 1152 }, .{ "mlp.linear_fc1", 4304, 1152 }, .{ "mlp.linear_fc2", 1152, 4304 } }) |row| {
            if (std.mem.eql(u8, suffix, row[0] ++ ".weight")) return &.{ row[1], row[2] };
            if (std.mem.eql(u8, suffix, row[0] ++ ".bias")) return &.{row[1]};
        }
        inline for (.{ "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias" }) |n| if (std.mem.eql(u8, suffix, n)) return &.{1152};
        return null;
    }
    inline for (.{
        .{ "model.visual.patch_embed.proj.weight", &.{ 1152, 3, 2, 16, 16 } }, .{ "model.visual.patch_embed.proj.bias", &.{1152} },
        .{ "model.visual.pos_embed.weight", &.{ 2304, 1152 } },                .{ "model.visual.merger.norm.weight", &.{1152} },
        .{ "model.visual.merger.norm.bias", &.{1152} },                        .{ "model.visual.merger.linear_fc1.weight", &.{ 4608, 4608 } },
        .{ "model.visual.merger.linear_fc1.bias", &.{4608} },                  .{ "model.visual.merger.linear_fc2.weight", &.{ d.hidden, 4608 } },
        .{ "model.visual.merger.linear_fc2.bias", &.{d.hidden} },
    }) |row| if (std.mem.eql(u8, name, row[0])) return row[1];
    return null;
}

pub fn extraNames(a: std.mem.Allocator, mtp: bool) ![][]const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    if (mtp) {
        try names.appendSlice(a, &.{ "mtp.fc.weight", "mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight", "mtp.layers.0.mlp.gate_proj.weight", "mtp.layers.0.mlp.up_proj.weight", "mtp.layers.0.mlp.down_proj.weight", "mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.self_attn.k_proj.weight", "mtp.layers.0.self_attn.v_proj.weight", "mtp.layers.0.self_attn.o_proj.weight", "mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.k_norm.weight" });
    } else {
        for (0..27) |id| for ([_][]const u8{ "attn.proj.weight", "attn.proj.bias", "attn.qkv.weight", "attn.qkv.bias", "mlp.linear_fc1.weight", "mlp.linear_fc1.bias", "mlp.linear_fc2.weight", "mlp.linear_fc2.bias", "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias" }) |suffix| {
            try names.append(a, try std.fmt.allocPrint(a, "model.visual.blocks.{d}.{s}", .{ id, suffix }));
        };
        try names.appendSlice(a, &.{ "model.visual.patch_embed.proj.weight", "model.visual.patch_embed.proj.bias", "model.visual.pos_embed.weight", "model.visual.merger.norm.weight", "model.visual.merger.norm.bias", "model.visual.merger.linear_fc1.weight", "model.visual.merger.linear_fc1.bias", "model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.bias" });
    }
    return names.toOwnedSlice(a);
}
