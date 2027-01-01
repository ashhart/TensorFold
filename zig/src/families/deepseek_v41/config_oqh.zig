//! Validate the v2 trellis manifest independently of the packed tensor headers.
const std = @import("std");
const config = @import("config.zig");
const Map = std.json.ObjectMap;

fn object(map: Map, key: []const u8) !Map {
    const v = map.get(key) orelse return error.MissingField;
    if (v != .object) return error.BadConfig;
    return v.object;
}

fn number(map: Map, key: []const u8, want: u32) !void {
    const v = map.get(key) orelse return error.MissingField;
    if (try config.unsigned(u32, v) != want) return error.UnsupportedCheckpoint;
}

fn string(map: Map, key: []const u8) ![]const u8 {
    const v = map.get(key) orelse return error.MissingField;
    if (v != .string) return error.BadConfig;
    return v.string;
}

const Layer = struct {
    tensors: Map,
    modules: Map,
    id: u32,

    fn entry(l: Layer, map: Map, suffix: []const u8) !Map {
        var buf: [128]u8 = undefined;
        return object(map, try std.fmt.bufPrint(&buf, "language_model.layers.{d}.{s}", .{ l.id, suffix }));
    }

    fn words(l: Layer, suffix: []const u8) !u8 {
        const code = try string(try l.entry(l.tensors, suffix), "code");
        if (std.mem.eql(u8, code, "t6")) return 48;
        if (std.mem.eql(u8, code, "t3")) return 24;
        if (std.mem.eql(u8, code, "t2p5")) return 20;
        if (std.mem.eql(u8, code, "t2")) return 16;
        return error.UnsupportedCheckpoint;
    }

    fn dense(l: Layer, suffix: []const u8) !void {
        if (try l.words(suffix) != 48) return error.UnsupportedCheckpoint;
    }

    fn quant(l: Layer, suffix: []const u8, affine: bool) !void {
        const entry_map = try l.entry(l.modules, suffix);
        try number(entry_map, "bits", 8);
        if (!std.mem.eql(u8, try string(entry_map, "mode"), if (affine) "affine" else "mxfp8")) return error.UnsupportedCheckpoint;
        if (affine) {
            try number(entry_map, "group_size", 64);
            const x = entry_map.get("quantize_input") orelse return error.MissingField;
            if (x != .bool or x.bool) return error.UnsupportedCheckpoint;
        }
    }
};

pub fn require(c: *config.Config, top: Map) !void {
    if (top.contains("quantization_config")) return error.UnsupportedCheckpoint;
    const oqh = try object(top, "omlx_oqh");
    try number(oqh, "version", 2);
    const other = try object(top, "omlx_deepseek_v41");
    try number(other, "version", 1);
    const tensors = try object(oqh, "tensors");
    const modules = try object(other, "quantized_modules");
    for (0..c.layers) |i| {
        const id: u32 = @intCast(i);
        const l: Layer = .{ .tensors = tensors, .modules = modules, .id = id };
        for ([_][]const u8{ "attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_b", "ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3" }) |key| try l.dense(key);
        if (c.isIndexSource(id)) {
            try l.dense("attn.indexer.wq_b");
            try l.quant("attn.indexer.weights_proj", true);
        }
        if (c.isKvSource(id)) {
            try l.dense("attn.indexer.wk");
            try l.quant("attn.compressor.wkv", true);
            if (c.compressRatio(id) > 1) try l.quant("attn.compressor.wgate", true);
        }
        if (c.isEngram(id)) try l.quant("engram.wkv", false);
        const w = try l.words("ffn.experts.gate_up_proj");
        if (w == 48 or w != try l.words("ffn.experts.down_proj")) return error.UnsupportedCheckpoint;
        c.oqh_words[i] = w;
    }
}

test "oqh admission requires v2, known codes and equal gate and down packing" {
    const t = std.testing;
    const source =
        \\{"omlx_oqh":{"version":2,"tensors":{
        \\"language_model.layers.0.attn.wq_a":{"code":"t6"},
        \\"language_model.layers.0.attn.wq_b":{"code":"t6"},
        \\"language_model.layers.0.attn.wkv":{"code":"t6"},
        \\"language_model.layers.0.attn.wo_b":{"code":"t6"},
        \\"language_model.layers.0.ffn.shared_experts.w1":{"code":"t6"},
        \\"language_model.layers.0.ffn.shared_experts.w2":{"code":"t6"},
        \\"language_model.layers.0.ffn.shared_experts.w3":{"code":"t6"},
        \\"language_model.layers.0.ffn.experts.gate_up_proj":{"code":"t2p5"},
        \\"language_model.layers.0.ffn.experts.down_proj":{"code":"t2p5"}}},
        \\"omlx_deepseek_v41":{"version":1,"quantized_modules":{}}}
    ;
    var c: config.Config = .{ .layers = 1 };
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, source, .{ .parse_numbers = false });
    defer parsed.deinit();
    try require(&c, parsed.value.object);
    try t.expectEqual(20, c.oqh_words[0]);
    const oqh = try object(parsed.value.object, "omlx_oqh");
    const tensors = try object(oqh, "tensors");
    const down = try object(tensors, "language_model.layers.0.ffn.experts.down_proj");
    for ([_][]const u8{ "t2", "t3", "t4" }) |bad| {
        down.getPtr("code").?.* = .{ .string = bad };
        try t.expectError(error.UnsupportedCheckpoint, require(&c, parsed.value.object));
    }
    down.getPtr("code").?.* = .{ .string = "t2p5" };
    oqh.getPtr("version").?.* = .{ .number_string = "1" };
    try t.expectError(error.UnsupportedCheckpoint, require(&c, parsed.value.object));
}
