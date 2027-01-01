//! Largest device staging allocation while Gemma 4 packs weights beside a mapped host embedding.
const std = @import("std");
const cfg = @import("config_base.zig").WithWidths(@import("cuda_widths.zig"));

const SizeError = error{GemmaEmbeddingHostShapeUnsupported};

fn checkedMul(a: usize, b: usize) SizeError!usize {
    return std.math.mul(usize, a, b) catch error.GemmaEmbeddingHostShapeUnsupported;
}

fn checkedAdd(a: usize, b: usize) SizeError!usize {
    return std.math.add(usize, a, b) catch error.GemmaEmbeddingHostShapeUnsupported;
}

fn projectionBytes(n: usize, k: usize, bits: u8) SizeError!usize {
    const packed_bytes = (try checkedMul(k, @as(usize, bits))) / 8;
    const row_tables = try checkedMul(k / cfg.group, 2 * @sizeOf(u16));
    return checkedMul(n, try checkedAdd(packed_bytes, row_tables));
}

fn include(largest: *usize, n: usize, k: usize, bits: u8) SizeError!void {
    largest.* = @max(largest.*, try projectionBytes(n, k, bits));
}

pub fn bytes(c: cfg.Config, images: bool, vision_width: usize, tower_width: usize) !usize {
    const geo = c.geo;
    var largest: usize = 0;

    if (geo.layer_input != 0) try include(&largest, try checkedMul(geo.layers, geo.layer_input), geo.hidden, c.widths.model_project.?.bits);
    for (0..geo.layers) |i| {
        const dh = cfg.headDim(i);
        const q_out = try checkedMul(geo.query_heads, dh);
        const kv_out = try checkedMul(geo.kvHeads(i), dh);
        const owns = i < geo.cacheLayers();
        const has_v = owns and (!cfg.global(i) or !geo.keys_are_values);
        try include(&largest, q_out, geo.hidden, c.widths.of(i, .q).bits);
        if (owns) try include(&largest, kv_out, geo.hidden, c.widths.of(i, .k).bits);
        if (has_v) try include(&largest, kv_out, geo.hidden, c.widths.of(i, .v).bits);
        try include(&largest, geo.hidden, q_out, c.widths.of(i, .o).bits);
        try include(&largest, geo.intermediate, geo.hidden, c.widths.of(i, .gate).bits);
        try include(&largest, geo.intermediate, geo.hidden, c.widths.of(i, .up).bits);
        try include(&largest, geo.hidden, geo.intermediate, c.widths.of(i, .down).bits);
        if (geo.layer_input != 0) {
            try include(&largest, geo.layer_input, geo.hidden, c.widths.layer_gate[i].?.bits);
            try include(&largest, geo.hidden, geo.layer_input, c.widths.layer_project[i].?.bits);
        }
    }
    if (images) try include(&largest, geo.hidden, if (geo.unified()) vision_width else tower_width, c.widths.vision.bits);
    if (geo.isMoe()) {
        const up_row = try checkedAdd(geo.hidden / 2, geo.hidden / 16);
        const down_row = try checkedAdd(geo.moe_intermediate / 2, geo.moe_intermediate / 16);
        const up = try checkedMul(try checkedMul(geo.num_experts, geo.moe_intermediate), up_row);
        const down = try checkedMul(try checkedMul(geo.num_experts, geo.hidden), down_row);
        largest = @max(largest, @max(up, down));
    }
    return @max(largest, 256);
}

test "Gemma 4 host staging refuses overflowing projection and geometry sizes" {
    const max = std.math.maxInt(usize);
    try std.testing.expectError(error.GemmaEmbeddingHostShapeUnsupported, checkedAdd(max, 1));
    const projection: cfg.Config = .{
        .geo = .{ .name = "oversized", .hidden = max, .layers = 1, .intermediate = 64, .query_heads = 1, .sliding_kv_heads = 1, .global_kv_heads = 1 },
        .context = 1,
    };
    try std.testing.expectError(error.GemmaEmbeddingHostShapeUnsupported, bytes(projection, false, 0, 0));

    const layer_input: cfg.Config = .{
        .geo = .{ .name = "oversized", .hidden = 64, .layers = 2, .intermediate = 64, .query_heads = 1, .sliding_kv_heads = 1, .global_kv_heads = 1, .layer_input = max },
        .context = 1,
    };
    try std.testing.expectError(error.GemmaEmbeddingHostShapeUnsupported, bytes(layer_input, false, 0, 0));

    const moe: cfg.Config = .{
        .geo = .{ .name = "oversized", .hidden = 64, .layers = 0, .intermediate = 0, .query_heads = 0, .sliding_kv_heads = 0, .global_kv_heads = 0, .moe_intermediate = max, .num_experts = 2 },
        .context = 1,
    };
    try std.testing.expectError(error.GemmaEmbeddingHostShapeUnsupported, bytes(moe, false, 0, 0));
}
