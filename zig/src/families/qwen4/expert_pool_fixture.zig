//! A two-layer Qwen4 checkpoint with 256 ModelOpt NVFP4 experts a layer, at the least hidden size the engine takes.
const std = @import("std");
const cfg = @import("config.zig");
const catalog = @import("expert_catalog.zig");
const reader_fixture = @import("reader_fixture.zig");
const Item = reader_fixture.Item;

pub const layers = 2;
pub const experts = 256;
pub const hidden = 256;
pub const inter = 512;
/// An expert's codes and scales, three projections of each.
pub const expert_bytes = 3 * (hidden * inter / 2 + hidden * inter / 16);

pub const config =
    \\{"model_type":"qwen4_moe","hidden_size":256,"vocab_size":32,"num_hidden_layers":2,"num_experts":256,"num_experts_per_tok":8,
    \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"norm_topk_prob":true,"max_position_embeddings":128,
    \\"rms_norm_eps":1e-06,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":256,"linear_num_key_heads":1,
    \\"linear_num_value_heads":1,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"hc_count":2,
    \\"hc_lowrank":32,"indexer_n_heads":1,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":8,"indexer_compress_ratio":2,
    \\"rope_parameters":{"rope_type":"default","rope_theta":10000,"partial_rotary_factor":0.25},
    \\"layer_types":["linear_attention","indexed_attention"],"eos_token_id":2,"hidden_act":"silu","attention_bias":false,
    \\"output_gate_type":"sigmoid","quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{
    \\"model.layers.0.mlp.experts":{"quant_algo":"NVFP4","group_size":16},"model.layers.1.mlp.experts":{"quant_algo":"NVFP4","group_size":16}}}}
;

/// `config.json`, `extra` members first, and `model.safetensors`; `.hole` leaves the experts' bytes unwritten.
pub fn write(dir: std.Io.Dir, io: std.Io, a: std.mem.Allocator, extra: []const u8, data: enum { hole, random }) !void {
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{{s}{s}", .{ extra, config[1..] }) });
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, config, &p);
    defer c.deinit();
    var items: std.ArrayList(Item) = .empty;
    try items.appendSlice(a, try reader_fixture.collect(a, &c, .causal, .bf16));
    const hole = try a.alloc(u8, hidden * inter / 2);
    @memset(hole, 0);
    var prng = std.Random.DefaultPrng.init(6714);
    const rng = prng.random();
    // An expert's codes lie end to end, then its scales, as ModelOpt stores them.
    for (0..layers * experts) |key| for ([_][]const u8{ "weight", "weight_scale", "weight_scale_2" }, [_][]const u8{ "U8", "F8_E4M3", "F32" }, 0..) |suffix, dtype, part| for (catalog.projections, 0..) |projection, which| {
        const n: usize = if (which == 2) hidden else inter;
        var shape: @FieldType(Item, "shape") = .{ .rank = if (part == 2) 0 else 2 };
        if (part < 2) shape.dims[0..2].* = .{ n, hidden * inter / n / (if (part == 0) @as(usize, 2) else 16) };
        const length = if (part == 2) 4 else shape.dims[0] * shape.dims[1];
        const bytes = if (data == .hole) hole[0..length] else try a.alloc(u8, length);
        if (data == .random) switch (part) {
            0 => rng.bytes(bytes),
            1 => for (bytes) |*v| {
                v.* = (@as(u8, rng.int(u1)) << 7) | ((2 + rng.uintLessThan(u8, 8)) << 3) | rng.int(u3);
            },
            else => std.mem.writeInt(u32, bytes[0..4], @bitCast(0.25 + 0.75 * rng.float(f32)), .little),
        };
        try items.append(a, .{ .name = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.experts.{d}.{s}.{s}", .{ key / experts, key % experts, projection, suffix }), .shape = shape, .dtype = dtype, .bytes = bytes });
    };
    const image = try reader_fixture.image(a, items.items, null);
    const file = try dir.createFile(io, "model.safetensors", .{});
    defer file.close(io);
    try file.writePositionalAll(io, if (data == .hole) image[0 .. image.len - layers * experts * (expert_bytes + 12)] else image, 0);
    try file.setLength(io, image.len);
}
