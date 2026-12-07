//! DFlash2 drafter loading on a counting Metal stand-in: failed steps free what they took, bad geometry is refused.
const std = @import("std");
const mtl = @import("metal");
const df2 = @import("src/families/glm_dsa/dflash2.zig");
const cfg = @import("src/families/glm_dsa/config.zig");
const t = std.testing;

/// A one-layer drafter of width 32 over an 8-token vocabulary; `mask` is the config's mask token id.
fn configJson(a: std.mem.Allocator, mask: u32) ![]u8 {
    return std.fmt.allocPrint(a,
        \\{{"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":128,"hidden_size":32,
        \\"intermediate_size":32,"vocab_size":8,"sliding_window":128,"rms_norm_eps":1e-5,"dflash_config":{{"block_size":8,
        \\"mask_token_id":{d},"conv_group_size":16,"selector_rank":256,"selector_top_k":16,"target_layer_ids":[0]}}}}
    , .{mask});
}

const Entry = struct { name: []const u8, elements: usize };
/// Every tensor the loader reads, with the element count the config above gives it; the first 12 are not projections.
const tensors = [_]Entry{
    .{ .name = "hidden_norm.weight", .elements = 32 },
    .{ .name = "norm.weight", .elements = 32 },
    .{ .name = "candidate_selector.predecessor_codebook", .elements = 8 * 256 },
    .{ .name = "candidate_selector.successor_codebook", .elements = 8 * 256 },
    .{ .name = "layers.0.input_layernorm.weight", .elements = 32 },
    .{ .name = "layers.0.post_attention_layernorm.weight", .elements = 32 },
    .{ .name = "layers.0.self_attn.q_norm.weight", .elements = 128 },
    .{ .name = "layers.0.self_attn.k_norm.weight", .elements = 128 },
    .{ .name = "layers.0.attention_conv.base_kernel", .elements = 4 * 32 },
    .{ .name = "layers.0.mlp_conv.base_kernel", .elements = 4 * 32 },
    .{ .name = "fc.weight", .elements = 32 * 32 },
    .{ .name = "candidate_selector.hidden_projection.weight", .elements = 256 * 32 },
    .{ .name = "layers.0.attention_conv.kernel_projection.weight", .elements = 8 * 32 },
    .{ .name = "layers.0.mlp_conv.kernel_projection.weight", .elements = 8 * 32 },
    .{ .name = "layers.0.self_attn.q_proj.weight", .elements = 128 * 32 },
    .{ .name = "layers.0.self_attn.k_proj.weight", .elements = 128 * 32 },
    .{ .name = "layers.0.self_attn.v_proj.weight", .elements = 128 * 32 },
    .{ .name = "layers.0.self_attn.o_proj.weight", .elements = 32 * 128 },
    .{ .name = "layers.0.mlp.gate_proj.weight", .elements = 32 * 32 },
    .{ .name = "layers.0.mlp.up_proj.weight", .elements = 32 * 32 },
    .{ .name = "layers.0.mlp.down_proj.weight", .elements = 32 * 32 },
};
const nonlinear = 10;

/// What one written folder changes from the well-formed drafter.
const Fault = struct { tensor: ?usize = null, elements: usize = 0, f32_dtype: bool = false, mask: u32 = 7 };

/// Writes `config.json` and `model.safetensors` (zero BF16 data) into `dir`, with one optional fault.
fn write(dir: std.Io.Dir, fault: Fault) !void {
    const a = t.allocator;
    const json = try configJson(a, fault.mask);
    defer a.free(json);
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = json });
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var data: usize = 0;
    try header.append(a, '{');
    for (tensors, 0..) |entry, i| {
        const faulty = fault.tensor != null and fault.tensor.? == i;
        const elements = if (faulty and !fault.f32_dtype) fault.elements else entry.elements;
        const width: usize = if (faulty and fault.f32_dtype) 4 else 2;
        try header.print(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ if (i == 0) "" else ",", entry.name, if (width == 4) "F32" else "BF16", elements, data, data + elements * width });
        data += elements * width;
    }
    try header.append(a, '}');
    while (header.items.len % 8 != 0) try header.append(a, ' ');
    const bytes = try a.alloc(u8, 8 + header.items.len + data);
    defer a.free(bytes);
    @memset(bytes, 0);
    std.mem.writeInt(u64, bytes[0..8], header.items.len, .little);
    @memcpy(bytes[8..][0..header.items.len], header.items);
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = bytes });
}

/// One load with creation `fail_at` failing (null: none); a loaded drafter is torn down again.
fn attempt(path: []const u8, fail_at: ?usize, bf16: bool) !void {
    mtl.state = .{ .fail_at = fail_at };
    const target: cfg.Config = .{ .hidden = 32, .vocab = 8, .layers = 1 };
    const d = try df2.Drafter.load(t.allocator, t.io, .{}, .{}, path, &target, 2, bf16);
    d.deinit();
}

fn expectNothingHeld() !void {
    try t.expectEqual(@as(usize, 0), mtl.state.buffers);
    try t.expectEqual(@as(usize, 0), mtl.state.pipelines);
    try t.expectEqual(@as(usize, 0), mtl.state.libraries);
}

test "GLM DSA DFlash2: a failure at any creation frees every library, pipeline, weight, slot and scratch buffer before it" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try write(tmp.dir, .{});
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    for ([_]bool{ false, true }) |bf16| {
        try attempt(path, null, bf16);
        try expectNothingHeld();
        const creations = mtl.state.created;
        try t.expect(creations > 60); // 2 libraries, 16 pipelines, the weights, 2 slots of 3 and 23 scratch buffers
        for (0..creations) |fail_at| {
            try t.expectError(error.PlantedMetalFailure, attempt(path, fail_at, bf16));
            try expectNothingHeld();
        }
    }
}

test "GLM DSA DFlash2: a mask id outside the vocabulary and a mis-sized or mistyped non-projection tensor are refused" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    for ([_]u32{ 8, 9, 154856 }) |mask| {
        try write(tmp.dir, .{ .mask = mask });
        try t.expectError(error.BadDFlash2Mask, attempt(path, null, false));
        try expectNothingHeld();
    }
    for (tensors[0..nonlinear], 0..) |entry, i| {
        for ([_]usize{ entry.elements - 1, entry.elements + 1, 2 * entry.elements, 1 }) |elements| {
            try write(tmp.dir, .{ .tensor = i, .elements = elements });
            try t.expectError(error.BadDFlash2Shape, attempt(path, null, false));
            try expectNothingHeld();
        }
        try write(tmp.dir, .{ .tensor = i, .f32_dtype = true });
        try t.expectError(error.BadDFlash2Dtype, attempt(path, null, true));
        try expectNothingHeld();
    }
    // the well-formed folder still loads after the refusals
    try write(tmp.dir, .{});
    try attempt(path, null, false);
    try expectNothingHeld();
}
