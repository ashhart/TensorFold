//! Fixed dense Qwen27 tensor shapes, including its native BF16 MTP and image tower.
const std = @import("std");
pub const hidden = 5120;
pub const intermediate = 17408;
pub const vocab = 248320;
pub const layers = 64;
pub fn linear(layer: usize) bool {
    return (layer + 1) % 4 != 0;
}
pub fn projection(name: []const u8, layer: usize) ?[2]usize {
    const table = .{
        .{ "mlp.gate_proj", intermediate, hidden },    .{ "mlp.up_proj", intermediate, hidden },   .{ "mlp.down_proj", hidden, intermediate },
        .{ "linear_attn.in_proj_qkv", 10240, hidden }, .{ "linear_attn.in_proj_z", 6144, hidden }, .{ "linear_attn.out_proj", hidden, 6144 },
        .{ "self_attn.q_proj", 12288, hidden },        .{ "self_attn.k_proj", 1024, hidden },      .{ "self_attn.v_proj", 1024, hidden },
        .{ "self_attn.o_proj", hidden, 6144 },
    };
    inline for (table) |item| if (std.mem.eql(u8, name, item[0])) {
        if (std.mem.startsWith(u8, name, "linear_attn.") and !linear(layer)) return null;
        if (std.mem.startsWith(u8, name, "self_attn.") and linear(layer)) return null;
        return .{ item[1], item[2] };
    };
    return null;
}
pub fn plainShape(name: []const u8, layer: usize) ?[]const usize {
    if (std.mem.eql(u8, name, "input_layernorm.weight") or std.mem.eql(u8, name, "post_attention_layernorm.weight")) return &.{hidden};
    if (linear(layer)) {
        if (std.mem.eql(u8, name, "linear_attn.A_log") or std.mem.eql(u8, name, "linear_attn.dt_bias")) return &.{48};
        if (std.mem.eql(u8, name, "linear_attn.norm.weight")) return &.{128};
        if (std.mem.eql(u8, name, "linear_attn.conv1d.weight")) return &.{ 10240, 1, 4 };
        if (std.mem.eql(u8, name, "linear_attn.in_proj_a.weight") or std.mem.eql(u8, name, "linear_attn.in_proj_b.weight")) return &.{ 48, hidden };
    } else if (std.mem.eql(u8, name, "self_attn.q_norm.weight") or std.mem.eql(u8, name, "self_attn.k_norm.weight")) return &.{256};
    return null;
}
pub fn mtpShape(name: []const u8) ?[]const usize {
    if (std.mem.eql(u8, name, "mtp.fc.weight")) return &.{ hidden, 2 * hidden };
    inline for (.{ "mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight" }) |n| if (std.mem.eql(u8, name, n)) return &.{hidden};
    if (!std.mem.startsWith(u8, name, "mtp.layers.0.")) return null;
    const suffix = name[13..];
    if (std.mem.eql(u8, suffix, "self_attn.q_norm.weight") or std.mem.eql(u8, suffix, "self_attn.k_norm.weight")) return &.{256};
    if (!std.mem.endsWith(u8, suffix, ".weight")) return null;
    const dims = projection(suffix[0 .. suffix.len - 7], 3) orelse return null;
    inline for (.{ "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj" }) |key| {
        if (std.mem.eql(u8, suffix[0 .. suffix.len - 7], key)) {
            const frozen = comptime projection(key, 3).?;
            _ = dims;
            return &frozen;
        }
    }
    return null;
}
pub fn visionShape(name: []const u8) ?[]const usize {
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
        .{ "model.visual.merger.linear_fc1.bias", &.{4608} },                  .{ "model.visual.merger.linear_fc2.weight", &.{ hidden, 4608 } },
        .{ "model.visual.merger.linear_fc2.bias", &.{hidden} },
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
