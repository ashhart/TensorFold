//! The published Qwen4-35B-A3B-FP8 config through the qwen4_moe admission; one-field mutations refused by name.
const std = @import("std");
const flashnext_geom = @import("cuda_shape.zig");
const h = @import("cuda_config_helpers.zig");
const config = @import("cuda_config.zig").NS(flashnext_geom.qwen4_moe);
const widths = @import("cuda_widths.zig").NS(flashnext_geom.qwen4_moe);

test {
    _ = @import("cuda_heads.zig").NS(flashnext_geom.qwen4_moe);
}

/// Qwen/Qwen4-35B-A3B-FP8@4d35041fcd017a5608bd83bb65388757919d029c's config.json, unedited (Apache-2.0).
const published = @embedFile("qwen4_fp8_config");
const published_sha256 = "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f";
/// RadixArk/Qwen4-35B-A3B-NVFP4, pinned by the SHA-256 below.
const modelopt = @embedFile("qwen4_nvfp4_config");
const modelopt_sha256 = "a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7";

fn configDir(tmp: std.testing.TmpDir, bytes: []const u8) ![:0]u8 {
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = bytes });
    return tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
}

test "qwen4 fp8 config: the fixture is the published file, byte for byte" {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(published, &digest, .{});
    try std.testing.expectEqualStrings(published_sha256, &std.fmt.bytesToHex(digest, .lower));
    try std.testing.expectEqual(@as(usize, 62190), published.len);
}

test "qwen4 fp8 config: the published config selects qwen4_moe and reads as FP8, top-8 routing, 512-wide shared expert" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, published, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const text = h.object(root, "text_config").?;
    const quant = h.object(root, "quantization_config").?;
    const shape = flashnext_geom.select(h.int(text, "hidden_size"), h.int(text, "num_hidden_layers"), h.int(text, "num_experts"));
    try std.testing.expectEqual(@as(?flashnext_geom.Shape, flashnext_geom.qwen4_moe), shape);
    try std.testing.expect(config.fp8Admitted() and config.isFp8(quant));
    try std.testing.expectEqual(@as(?[]const u8, null), config.fp8Mismatch(text, quant));
    // the load entry: config.json in a folder, read as the CUDA path reads it
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = published });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const checked = try config.read(gpa, io, dir);
    try std.testing.expectEqual(config.qsaCacheForShape(), checked.qsa_cache);
    try std.testing.expectEqual(config.Mode.fp8, checked.mode);
    try std.testing.expectEqual(widths.default, checked.widths);
    try std.testing.expectEqual(widths.Widths{ .top_k = 8, .shared = 512 }, checked.widths);
    try std.testing.expectEqual(config.Mode.fp8, try config.mode(gpa, io, dir));
}

test "qwen4 modelopt config: production reader admits NVFP4 weights with the selected QSA descriptor" {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(modelopt, &digest, .{});
    try std.testing.expectEqualStrings(modelopt_sha256, &std.fmt.bytesToHex(digest, .lower));
    try std.testing.expectEqual(@as(usize, 26083), modelopt.len);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try configDir(tmp, modelopt);
    defer std.testing.allocator.free(dir);

    const checked = try config.read(std.testing.allocator, std.testing.io, dir);
    try std.testing.expectEqual(config.Mode.modelopt, checked.mode);
    const expected = @import("cuda_qsa_cache.zig").NS(flashnext_geom.qwen4_moe).descriptor;
    try std.testing.expectEqual(expected, checked.qsa_cache);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const root = (try std.json.parseFromSliceLeaky(std.json.Value, a, modelopt, .{})).object;
    var text = h.object(root, "text_config").?;
    try text.put(a, "model_type", .{ .string = "qwen4_exp_text" });
    try std.testing.expectEqualStrings("model_type", config.modeloptMismatch(text, h.object(root, "quantization_config").?).?);
}

/// Where a mutated field sits: quantization_config, text_config, its rope_parameters, or its mtp block.
const Where = enum { quant, text, rope, mtp };

/// One field set to `json` (null removes it) and the name the admission refuses it by.
const Case = struct { at: Where, field: []const u8, json: ?[]const u8, refused: []const u8 };

const cases = [_]Case{
    .{ .at = .quant, .field = "weight_block_size", .json = "[128, 64]", .refused = "quantization_config.weight_block_size" },
    .{ .at = .quant, .field = "weight_block_size", .json = "[128]", .refused = "quantization_config.weight_block_size" },
    .{ .at = .quant, .field = "weight_block_size", .json = null, .refused = "quantization_config.weight_block_size" },
    .{ .at = .quant, .field = "quant_method", .json = "\"int8\"", .refused = "quantization_config.quant_method" },
    .{ .at = .quant, .field = "kv_cache_quant_algo", .json = "\"FP8\"", .refused = "quantization_config.kv_cache_quant_algo" },
    .{ .at = .text, .field = "model_type", .json = "\"qwen4_exp_text\"", .refused = "model_type" },
    .{ .at = .text, .field = "hidden_size", .json = "2560", .refused = "hidden_size" },
    .{ .at = .text, .field = "num_hidden_layers", .json = "48", .refused = "num_hidden_layers" },
    .{ .at = .text, .field = "num_experts", .json = "512", .refused = "num_experts" },
    .{ .at = .text, .field = "moe_intermediate_size", .json = "640", .refused = "moe_intermediate_size" },
    .{ .at = .text, .field = "num_attention_heads", .json = "24", .refused = "num_attention_heads" },
    .{ .at = .text, .field = "linear_num_value_heads", .json = "48", .refused = "linear_num_value_heads" },
    .{ .at = .text, .field = "hc_lowrank", .json = "320", .refused = "hc_lowrank" },
    .{ .at = .text, .field = "num_experts_per_tok", .json = "10", .refused = "num_experts_per_tok" },
    .{ .at = .text, .field = "shared_expert_intermediate_size", .json = "640", .refused = "shared_expert_intermediate_size" },
    .{ .at = .text, .field = "rope_scaling", .json = "{\"type\": \"yarn\", \"factor\": 4}", .refused = "rope_scaling" },
    .{ .at = .rope, .field = "rope_theta", .json = "1000000", .refused = "rope_theta" },
    .{ .at = .rope, .field = "partial_rotary_factor", .json = "0.5", .refused = "partial_rotary_factor" },
    .{ .at = .rope, .field = "rope_type", .json = "\"yarn\"", .refused = "rope_parameters.rope_type" },
    .{ .at = .rope, .field = "factor", .json = "4.0", .refused = "rope_parameters.factor" },
    .{ .at = .mtp, .field = "rope_theta", .json = "5000000", .refused = "mtp.rope_theta" },
};

fn set(a: std.mem.Allocator, o: *std.json.ObjectMap, field: []const u8, json: ?[]const u8) !void {
    const text = json orelse {
        if (!o.swapRemove(field)) return error.MissingField;
        return;
    };
    try o.put(a, field, try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}));
}

test "qwen4 modelopt config: reader refuses the supported 125B geometry" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var root = (try std.json.parseFromSliceLeaky(std.json.Value, a, modelopt, .{})).object;
    var text = h.object(root, "text_config").?;
    try set(a, &text, "hidden_size", "2560");
    try set(a, &text, "num_hidden_layers", "48");
    try set(a, &text, "num_experts", "512");
    try root.put(a, "text_config", .{ .object = text });

    try std.testing.expectEqual(flashnext_geom.flashnext, flashnext_geom.select(2560, 48, 512).?);
    const json = try std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root }, .{});
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try configDir(tmp, json);
    defer std.testing.allocator.free(dir);
    try std.testing.expectError(error.UnsupportedCheckpoint, config.read(a, std.testing.io, dir));
}

test "qwen4 fp8 config: each one-field mutation of the published config is refused by its name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (cases) |c| {
        const root = (try std.json.parseFromSliceLeaky(std.json.Value, a, published, .{})).object;
        var text = h.object(root, "text_config").?;
        var quant = h.object(root, "quantization_config").?;
        try std.testing.expectEqual(@as(?[]const u8, null), config.fp8Mismatch(text, quant));
        switch (c.at) {
            .quant => try set(a, &quant, c.field, c.json),
            .text => try set(a, &text, c.field, c.json),
            .rope, .mtp => {
                const key = if (c.at == .rope) "rope_parameters" else "mtp";
                var inner = h.object(text, key).?;
                try set(a, &inner, c.field, c.json);
                try text.put(a, key, .{ .object = inner });
            },
        }
        std.testing.expectEqualStrings(c.refused, config.fp8Mismatch(text, quant) orelse "accepted") catch |err| {
            std.debug.print("mutation {s}.{s}\n", .{ @tagName(c.at), c.field });
            return err;
        };
        // a changed quant_method also leaves the FP8 mode, so read() would not select fp8 for it
        try std.testing.expectEqual(!std.mem.eql(u8, c.field, "quant_method"), config.isFp8(quant));
    }
}
