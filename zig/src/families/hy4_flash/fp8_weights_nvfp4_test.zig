//! Host tests for the served path's NVFP4 map: the build's storage, NVFP4 MLPs, e4m3 Engram rows, the fp32 head.
const std = @import("std");
const core = @import("core");
const fp8_weights = @import("fp8_weights.zig");
const tiny = @import("fp8_weights_test.zig");

const testing = std.testing;
const io = testing.io;

test "an NVFP4 build maps its MLPs, Engram rows and head, and leaves no tensor unused" {
    const parsed = try tiny.release();
    defer parsed.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try tiny.tinyText(a, parsed.value.text_config);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tiny.writeTinyAs(a, tmp, t, .none, .nvfp4);
    var ck = try core.checkpoint.Checkpoint.openModel(testing.allocator, io, try tiny.tmpPath(a, tmp));
    defer ck.close();
    var why: core.modelopt.Why = .{};
    var m = try fp8_weights.mapAs(testing.allocator, &ck, t, .nvfp4, &why);
    defer m.deinit();
    try testing.expectEqual(core.checkpoint.DType.f32, m.top.head.tensor.dtype);
    try testing.expect(m.layers[0].mlp == .dense4 and m.layers[1].mlp == .moe4);
    try testing.expect(m.layers[0].attn.q_b == .bf16 and m.layers[3].attn.o == .bf16);
    const moe = m.layers[2].mlp.moe4;
    try testing.expectEqual(@as(usize, 2), moe.experts);
    const down = try moe.expert(1, "down_proj");
    try testing.expectEqual(@as(usize, 128), (try core.nvfp4_slice.shapes(down)).k);
    const g = m.layers[2].engram.?;
    try testing.expectEqual(core.checkpoint.DType.f8_e4m3, g.table.dtype);
    try testing.expectEqual(@as(usize, 32), g.table_scale.?.dim(0));
}

test "the FP8 map refuses an NVFP4 build, and the NVFP4 map the FP8 release" {
    const parsed = try tiny.release();
    defer parsed.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try tiny.tinyText(a, parsed.value.text_config);
    for ([2][2]fp8_weights.Stored{ .{ .nvfp4, .fp8 }, .{ .fp8, .nvfp4 } }) |pair| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tiny.writeTinyAs(a, tmp, t, .none, pair[0]);
        var ck = try core.checkpoint.Checkpoint.openModel(testing.allocator, io, try tiny.tmpPath(a, tmp));
        defer ck.close();
        try testing.expectError(error.UnsupportedQuantization, fp8_weights.mapAs(testing.allocator, &ck, t, pair[1], null));
    }
}

test "the build's storage comes from hf_quant_config.json: absent is the FP8 release, NVFP4 g16 is NVFP4" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tiny.tmpPath(arena.allocator(), tmp);
    try testing.expectEqual(fp8_weights.Stored.fp8, try fp8_weights.Stored.read(testing.allocator, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_quant_config.json", .data = "{\"quantization\":{\"quant_algo\":\"NVFP4\",\"group_size\":16,\"kv_cache_quant_algo\":null}}" });
    try testing.expectEqual(fp8_weights.Stored.nvfp4, try fp8_weights.Stored.read(testing.allocator, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_quant_config.json", .data = "{\"quantization\":{\"quant_algo\":\"FP8\",\"group_size\":16}}" });
    try testing.expectError(error.UnsupportedHy4Quant, fp8_weights.Stored.read(testing.allocator, io, dir));
}

test "a lossless BF16 checkpoint maps its stacked BF16 routed experts and refuses FP8 map" {
    const parsed = try tiny.release();
    defer parsed.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try tiny.tinyText(a, parsed.value.text_config);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tiny.writeTinyAs(a, tmp, t, .none, .bf16);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"hy_v4_flash\",\"text_config\":{}}" });
    const dir = try tiny.tmpPath(a, tmp);
    try testing.expectEqual(fp8_weights.Stored.bf16, try fp8_weights.Stored.read(testing.allocator, io, dir));
    var ck = try core.checkpoint.Checkpoint.openModel(testing.allocator, io, dir);
    defer ck.close();
    try testing.expectError(error.UnsupportedQuantization, fp8_weights.mapAs(testing.allocator, &ck, t, .fp8, null));
    var why: core.modelopt.Why = .{};
    var m = try fp8_weights.mapAs(testing.allocator, &ck, t, .bf16, &why);
    defer m.deinit();
    try testing.expect(m.layers[0].mlp == .dense and m.layers[1].mlp == .moe_bf16);
    try testing.expectEqual(core.checkpoint.DType.bf16, m.layers[1].mlp.moe_bf16.gate_up.dtype);
    try testing.expectEqual(core.checkpoint.DType.bf16, m.layers[2].engram.?.table.dtype);
}
