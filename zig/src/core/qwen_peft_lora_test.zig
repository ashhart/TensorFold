//! Host unit tests for `qwen_peft_lora` config validation, tensor mapping, packing, and scalar reference math.
const std = @import("std");
const bf16 = @import("bf16_round");
const peft = @import("qwen_peft_lora.zig");
const Io = std.Io;

fn writeTestAdapter(dir: std.Io.Dir, io: Io, cfg_json: []const u8, entries: []const struct { name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8 }) !void {
    const a = std.testing.allocator;
    try dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = cfg_json });
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    var off: usize = 0;
    for (entries, 0..) |e, idx| {
        if (idx != 0) try header.append(a, ',');
        const end = off + e.data.len;
        const s = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ e.name, e.dtype, e.shape[0], e.shape[1], off, end });
        defer a.free(s);
        try header.appendSlice(a, s);
        off = end;
    }
    try header.append(a, '}');
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(a);
    var prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &prefix, header.items.len, .little);
    try bytes.appendSlice(a, &prefix);
    try bytes.appendSlice(a, header.items);
    for (entries) |e| try bytes.appendSlice(a, e.data);
    try dir.writeFile(io, .{ .sub_path = "adapter_model.safetensors", .data = bytes.items });
}

test "Ajax-9B target_modules regex parses and matches all 12 dense Qwen3.5 slots while refusing vision/head" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const cfg_json =
        \\{"peft_type":"LORA","r":32,"lora_alpha":64,"bias":"none","use_dora":false,"use_rslora":false,
        \\"fan_in_fan_out":false,"rank_pattern":{},"alpha_pattern":{},"modules_to_save":null,
        \\"target_modules":".*language_model\\.layers\\.\\d+\\..*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)$"}
    ;
    const cfg = try peft.parseConfig(arena.allocator(), cfg_json);
    try std.testing.expectEqual(@as(usize, 32), cfg.rank);
    try std.testing.expectEqual(@as(f64, 2.0), cfg.scale);
    try std.testing.expect(cfg.matcher.matches("model.language_model.layers.0.linear_attn.in_proj_qkv"));
    try std.testing.expect(cfg.matcher.matches("model.language_model.layers.31.self_attn.q_proj"));
    try std.testing.expect(cfg.matcher.matches("model.language_model.layers.15.mlp.down_proj"));
    try std.testing.expect(!cfg.matcher.matches("model.visual.blocks.0.attn.q_proj"));
    try std.testing.expect(!cfg.matcher.matches("lm_head"));
    try std.testing.expect(!cfg.matcher.matches("model.language_model.embed_tokens"));
    const ls = peft.parseLayerSlot("model.language_model.layers.19.self_attn.o_proj").?;
    try std.testing.expectEqual(@as(usize, 19), ls.layer);
    try std.testing.expectEqual(peft.Slot.o, ls.slot);
}

test "load, deviceBytes, and applyRef agree exactly and refuse malformed/non-finite/untargeted adapters" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const linear = [_]bool{ true, false };
    const shape: peft.Shape = .{ .layers = 2, .hidden = 4, .intermediate = 6, .q_heads = 2, .kv_heads = 1, .head_dim = 2, .k_heads = 1, .v_heads = 2, .dk = 2, .dv = 2, .linear = &linear };
    const cfg_json =
        \\{"peft_type":"LORA","r":2,"lora_alpha":4,"bias":"none","target_modules":["in_proj_qkv","q_proj"]}
    ;
    var a0: [2 * 4]f32 = .{ 1, -0.5, 0.25, 2, -1, 0.5, 1.5, -0.25 };
    var b0: [8 * 2]f32 = .{ 0.5, -0.25, 1, 0, -0.5, 0.5, 0.25, 0.25, 1, 1, -1, 0.5, 0, -0.5, 0.5, 0.25 };
    try writeTestAdapter(tmp.dir, io, cfg_json, &.{
        .{ .name = "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", .dtype = "F32", .shape = &.{ 2, 4 }, .data = std.mem.sliceAsBytes(&a0) },
        .{ .name = "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", .dtype = "F32", .shape = &.{ 8, 2 }, .data = std.mem.sliceAsBytes(&b0) },
    });
    const plan = try peft.deviceBytes(a, io, dir, shape, 256);
    try std.testing.expectEqual(@as(usize, 2), plan.rank);
    try std.testing.expectEqual(@as(usize, 1), plan.pairs);
    try std.testing.expectEqual(@as(usize, 512), plan.bytes);
    var loaded = try peft.load(a, io, dir, shape);
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 1), loaded.pairs.len);
    const p = loaded.find(0, .qkv).?;
    const x = [_]u16{ bf16.bits(1.0), bf16.bits(-2.0), bf16.bits(0.5), bf16.bits(1.5) };
    var out = [_]u16{ bf16.bits(3.0), bf16.bits(-1.0), bf16.bits(0.0), bf16.bits(2.0), bf16.bits(1.0), bf16.bits(-0.5), bf16.bits(0.25), bf16.bits(4.0) };
    var work: [2]u16 = undefined;
    try peft.applyRef(&x, 4, p.a_t, p.b_t, &out, 8, 0, 1, 4, 8, 2, &work);
    // Row 0: t=[5.125,-1.625]; every delta and output sum is exact in BF16.
    const want = [_]u16{
        bf16.bits(8.9375),
        bf16.bits(9.25),
        bf16.bits(-6.75),
        bf16.bits(3.75),
        bf16.bits(8.0),
        bf16.bits(-12.375),
        bf16.bits(1.875),
        bf16.bits(8.3125),
    };
    for (want, out) |expected, got| try std.testing.expectEqual(expected, got);

    // Wrong layer kind: q_proj on linear layer 0 must be refused.
    try writeTestAdapter(tmp.dir, io, cfg_json, &.{
        .{ .name = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight", .dtype = "F32", .shape = &.{ 2, 4 }, .data = std.mem.sliceAsBytes(&a0) },
        .{ .name = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight", .dtype = "F32", .shape = &.{ 8, 2 }, .data = std.mem.sliceAsBytes(&b0) },
    });
    try std.testing.expectError(error.LoraUntargetedModule, peft.load(a, io, dir, shape));
    try std.testing.expectError(error.LoraUntargetedModule, peft.deviceBytes(a, io, dir, shape, 256));

    // Non-finite weights must be refused.
    a0[0] = std.math.nan(f32);
    try writeTestAdapter(tmp.dir, io, cfg_json, &.{
        .{ .name = "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", .dtype = "F32", .shape = &.{ 2, 4 }, .data = std.mem.sliceAsBytes(&a0) },
        .{ .name = "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", .dtype = "F32", .shape = &.{ 8, 2 }, .data = std.mem.sliceAsBytes(&b0) },
    });
    try std.testing.expectError(error.LoraNonFinite, peft.load(a, io, dir, shape));

    // Unsupported PEFT variants must be refused.
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    try std.testing.expectError(error.LoraUnsupportedVariant, peft.parseConfig(arena.allocator(), "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"use_dora\":true}"));
    try std.testing.expectError(error.LoraUnsupportedVariant, peft.parseConfig(arena.allocator(), "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"use_rslora\":true}"));
    try std.testing.expectError(error.LoraUnsupportedVariant, peft.parseConfig(arena.allocator(), "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"bias\":\"all\"}"));
    try std.testing.expect(peft.explain(error.LoraUnsupportedVariant) != null);
}
