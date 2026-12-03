//! Synthetic NVFP4 2DSD-DFlash drafter checkpoint fixture for Dory Metal tests.
const std = @import("std");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const bfr = tf.bf16_round;
const Config = dory.Config;
const hp = @import("helpers.zig");
const RawEntry = hp.RawEntry;
const writeRawSafetensors = hp.writeRawSafetensors;

pub fn addFp4Entries(
    a: std.mem.Allocator,
    entries: *std.ArrayList(RawEntry),
    rng: std.Random,
    base: []const u8,
    n: usize,
    k: usize,
) !void {
    const w_raw = try a.alloc(u8, n * (k / 2));
    rng.bytes(w_raw);
    const sc_raw = try a.alloc(u8, n * (k / 16));
    const valid_e4m3 = [_]u8{ 0x28, 0x30, 0x34, 0x38, 0x3c, 0x40 };
    for (sc_raw) |*b| b.* = valid_e4m3[rng.uintLessThan(usize, valid_e4m3.len)];
    const g_raw = try a.alloc(u8, 4);
    const global: f32 = 0.015 + rng.float(f32) * 0.01;
    std.mem.writeInt(u32, g_raw[0..4], @bitCast(global), .little);

    try entries.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.weight", .{base}),
        .dtype = "U8",
        .shape = try a.dupe(usize, &.{ n, k / 2 }),
        .raw = w_raw,
    });
    try entries.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.weight_scale", .{base}),
        .dtype = "F8_E4M3",
        .shape = try a.dupe(usize, &.{ n, k / 16 }),
        .raw = sc_raw,
    });
    try entries.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.weight_scale_2", .{base}),
        .dtype = "F32",
        .shape = &.{},
        .raw = g_raw,
    });
}

pub fn randBf16Raw(a: std.mem.Allocator, rng: std.Random, len: usize, lo: f32, hi: f32) ![]u8 {
    const out = try a.alloc(u8, len * 2);
    for (0..len) |i| {
        const v: f32 = lo + rng.float(f32) * (hi - lo);
        std.mem.writeInt(u16, out[2 * i ..][0..2], bfr.bits(v), .little);
    }
    return out;
}

pub fn writeDFlash2Nvfp4Checkpoint(
    a: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    target: Config,
    layers: usize,
    block: usize,
    feature_layers: []const usize,
    seed: u64,
) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const h = target.hidden;
    const ffn = target.intermediate;
    const qd = target.heads * target.head_dim;
    const kvd = target.kv_heads * target.head_dim;

    var entries: std.ArrayList(RawEntry) = .empty;
    try entries.append(a, .{
        .name = "mask_embedding",
        .dtype = "BF16",
        .shape = try a.dupe(usize, &.{h}),
        .raw = try randBf16Raw(a, rng, h, -0.05, 0.05),
    });
    try addFp4Entries(a, &entries, rng, "fc", h, feature_layers.len * h);
    try entries.append(a, .{
        .name = "hidden_norm.weight",
        .dtype = "BF16",
        .shape = try a.dupe(usize, &.{h}),
        .raw = try randBf16Raw(a, rng, h, 0.8, 1.2),
    });
    try entries.append(a, .{
        .name = "norm.weight",
        .dtype = "BF16",
        .shape = try a.dupe(usize, &.{h}),
        .raw = try randBf16Raw(a, rng, h, 0.8, 1.2),
    });
    for (0..layers) |i| {
        try entries.append(a, .{
            .name = try std.fmt.allocPrint(a, "layers.{d}.input_layernorm.weight", .{i}),
            .dtype = "BF16",
            .shape = try a.dupe(usize, &.{h}),
            .raw = try randBf16Raw(a, rng, h, 0.8, 1.2),
        });
        try entries.append(a, .{
            .name = try std.fmt.allocPrint(a, "layers.{d}.post_attention_layernorm.weight", .{i}),
            .dtype = "BF16",
            .shape = try a.dupe(usize, &.{h}),
            .raw = try randBf16Raw(a, rng, h, 0.8, 1.2),
        });
        try entries.append(a, .{
            .name = try std.fmt.allocPrint(a, "layers.{d}.self_attn.q_norm.weight", .{i}),
            .dtype = "BF16",
            .shape = try a.dupe(usize, &.{target.head_dim}),
            .raw = try randBf16Raw(a, rng, target.head_dim, 0.8, 1.2),
        });
        try entries.append(a, .{
            .name = try std.fmt.allocPrint(a, "layers.{d}.self_attn.k_norm.weight", .{i}),
            .dtype = "BF16",
            .shape = try a.dupe(usize, &.{target.head_dim}),
            .raw = try randBf16Raw(a, rng, target.head_dim, 0.8, 1.2),
        });
        try addFp4Entries(a, &entries, rng, try std.fmt.allocPrint(a, "layers.{d}.self_attn.q_proj", .{i}), qd, h);
        try addFp4Entries(a, &entries, rng, try std.fmt.allocPrint(a, "layers.{d}.self_attn.k_proj", .{i}), kvd, h);
        try addFp4Entries(a, &entries, rng, try std.fmt.allocPrint(a, "layers.{d}.self_attn.v_proj", .{i}), kvd, h);
        try addFp4Entries(a, &entries, rng, try std.fmt.allocPrint(a, "layers.{d}.self_attn.o_proj", .{i}), h, qd);
        try addFp4Entries(a, &entries, rng, try std.fmt.allocPrint(a, "layers.{d}.mlp.gate_proj", .{i}), ffn, h);
        try addFp4Entries(a, &entries, rng, try std.fmt.allocPrint(a, "layers.{d}.mlp.up_proj", .{i}), ffn, h);
        try addFp4Entries(a, &entries, rng, try std.fmt.allocPrint(a, "layers.{d}.mlp.down_proj", .{i}), h, ffn);
    }
    try writeRawSafetensors(a, io, dir, "model.safetensors", entries.items);

    var cfg_w: std.Io.Writer.Allocating = .init(a);
    try cfg_w.writer.print(
        \\{{"architectures":["DFlashDraftModel"],"model_type":"qwen3","block_size":{d},
        \\"hidden_size":{d},"intermediate_size":{d},"head_dim":{d},
        \\"num_attention_heads":{d},"num_key_value_heads":{d},"num_hidden_layers":{d},
        \\"rms_norm_eps":1e-6,"rope_theta":10000000,"vocab_size":{d},
        \\"dflash_config":{{"mask_token_id":1,"target_layer_ids":[
    , .{ block, h, ffn, target.head_dim, target.heads, target.kv_heads, layers, target.vocab });
    for (feature_layers, 0..) |fl, i| {
        const mapped = try dory.dflash2_config.mapPhysicalTap(&target, fl);
        try cfg_w.writer.print("{s}{d}", .{ if (i == 0) "" else ",", mapped });
    }
    try cfg_w.writer.writeAll("]},\"loopedtf_drafter\":{\"feature_layers_per_loop\":[");
    for (feature_layers, 0..) |fl, i| {
        try cfg_w.writer.print("{s}{d}", .{ if (i == 0) "" else ",", fl });
    }
    try cfg_w.writer.print(
        \\],"target_loops":{d}}},
        \\"quantization_config":{{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16}}}}
    , .{target.loops});
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_w.written() });
}
