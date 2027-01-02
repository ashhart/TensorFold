//! Host tests for Vulkan Qwen4-35B-A3B MLX affine 4-bit admission, validation, mapped/lazy parity, and oracle.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const checkpoint = core.checkpoint;
const cfg = @import("config.zig");
const sf = @import("safetensors_moe.zig");
const mlx4 = @import("vulkan_mlx4.zig");
const t = std.testing;

const TensorSpec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []const u8,
};

fn entry(dtype: st.DType, dims: []const usize) st.Entry {
    var e: st.Entry = .{ .dtype = dtype, .rank = @intCast(dims.len), .shape = @splat(1), .begin = 0, .end = dtype.size() };
    for (dims, 0..) |d, i| {
        e.shape[i] = d;
        e.end *= d;
    }
    return e;
}

fn putTriplet(a: std.mem.Allocator, map: *st.Header, stem: []const u8, stack: usize, n: usize, k: usize) !void {
    const words = k / mlx4.codes_per_word;
    const groups = k / mlx4.group_size;
    if (stack == 1) {
        try map.put(a, try std.fmt.allocPrint(a, "{s}.weight", .{stem}), entry(.u32, &.{ n, words }));
        try map.put(a, try std.fmt.allocPrint(a, "{s}.scales", .{stem}), entry(.bf16, &.{ n, groups }));
        try map.put(a, try std.fmt.allocPrint(a, "{s}.biases", .{stem}), entry(.bf16, &.{ n, groups }));
    } else {
        try map.put(a, try std.fmt.allocPrint(a, "{s}.weight", .{stem}), entry(.u32, &.{ stack, n, words }));
        try map.put(a, try std.fmt.allocPrint(a, "{s}.scales", .{stem}), entry(.bf16, &.{ stack, n, groups }));
        try map.put(a, try std.fmt.allocPrint(a, "{s}.biases", .{stem}), entry(.bf16, &.{ stack, n, groups }));
    }
}

fn buildSafetensors(a: std.mem.Allocator, items: []const TensorSpec) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var offset: usize = 0;
    for (items, 0..) |it, i| {
        if (i != 0) try hdr.append(a, ',');
        const head = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ it.name, it.dtype });
        defer a.free(head);
        try hdr.appendSlice(a, head);
        for (it.shape, 0..) |dim, d| {
            if (d != 0) try hdr.append(a, ',');
            const ds = try std.fmt.allocPrint(a, "{d}", .{dim});
            defer a.free(ds);
            try hdr.appendSlice(a, ds);
        }
        const tail = try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + it.bytes.len });
        defer a.free(tail);
        try hdr.appendSlice(a, tail);
        offset += it.bytes.len;
    }
    try hdr.append(a, '}');
    const out = try a.alloc(u8, 8 + hdr.items.len + offset);
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8..][0..hdr.items.len], hdr.items);
    var pos: usize = 8 + hdr.items.len;
    for (items) |it| {
        @memcpy(out[pos..][0..it.bytes.len], it.bytes);
        pos += it.bytes.len;
    }
    return out;
}

fn mlx4ConfigJson(a: std.mem.Allocator, bits: u8, group: usize, override_json: []const u8) ![]u8 {
    const ultra = @embedFile("fixtures/ultra-pinned.json");
    const needle = "\"model_type\": \"qwen4_moe\",";
    const quant_block = try std.fmt.allocPrint(
        a,
        "{s}\n  \"quantization\": {{\"group_size\": {d}, \"bits\": {d}, \"mode\": \"affine\"{s}}},",
        .{ needle, group, bits, override_json },
    );
    defer a.free(quant_block);
    return std.mem.replaceOwned(u8, a, ultra, needle, quant_block);
}

fn makePatternTriplet(a: std.mem.Allocator, stack: usize, n: usize, k: usize, seed: u64) !struct { weight: []u8, scales: []u8, biases: []u8 } {
    const rows = stack * n;
    const words_per_row = k / mlx4.codes_per_word;
    const groups_per_row = k / mlx4.group_size;
    const weight = try a.alloc(u8, rows * words_per_row * 4);
    const scales = try a.alloc(u8, rows * groups_per_row * 2);
    const biases = try a.alloc(u8, rows * groups_per_row * 2);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const row_codes = try a.alloc(u4, k);
    defer a.free(row_codes);
    for (0..rows) |r| {
        for (0..k) |col| {
            row_codes[col] = if (r == 0 and col < 16) @intCast(col) else rng.int(u4);
        }
        try mlx4.packWords4(row_codes, weight[r * words_per_row * 4 ..][0 .. words_per_row * 4]);
        for (0..groups_per_row) |g| {
            const s_val: f32 = if (r == 0 and g == 0) 0.0625 else if (r == 0 and g == 1) -0.03125 else (@as(f32, @floatFromInt(rng.intRangeAtMost(i8, -6, 6))) * 0.015625);
            const b_val: f32 = if (r == 0 and g == 0) -0.5 else if (r == 0 and g == 1) 0.25 else (@as(f32, @floatFromInt(rng.intRangeAtMost(i8, -8, 8))) * 0.03125);
            const idx = (r * groups_per_row + g) * 2;
            std.mem.writeInt(u16, scales[idx..][0..2], mlx4.f32ToBf16(s_val), .little);
            std.mem.writeInt(u16, biases[idx..][0..2], mlx4.f32ToBf16(b_val), .little);
        }
    }
    return .{ .weight = weight, .scales = scales, .biases = biases };
}

test "Qwen4 Vulkan MLX4: config admission and directory classification keep Ultra untouched and reject unsupported quant" {
    const a = t.allocator;
    const io = t.io;

    const ok_json = try mlx4ConfigJson(a, 4, 64, ", \"model.layers.0.mlp.gate\": false");
    defer a.free(ok_json);
    var p: cfg.Problem = .{};
    var c_ok = try cfg.parse(a, ok_json, &p);
    defer c_ok.deinit();
    const g = try mlx4.admitConfig(&c_ok, &p);
    try t.expectEqual(@as(usize, 16), g.heads);
    try t.expectEqual(@as(usize, 512), g.top);

    const bad_8bit = try mlx4ConfigJson(a, 8, 64, "");
    defer a.free(bad_8bit);
    var c8 = try cfg.parse(a, bad_8bit, &p);
    defer c8.deinit();
    try t.expectError(error.UnsupportedQwen4, mlx4.admitConfig(&c8, &p));

    const bad_g32 = try mlx4ConfigJson(a, 4, 32, "");
    defer a.free(bad_g32);
    var c32 = try cfg.parse(a, bad_g32, &p);
    defer c32.deinit();
    try t.expectError(error.UnsupportedQwen4, mlx4.admitConfig(&c32, &p));

    const bad_g128 = try mlx4ConfigJson(a, 4, 128, "");
    defer a.free(bad_g128);
    var c128 = try cfg.parse(a, bad_g128, &p);
    defer c128.deinit();
    try t.expectError(error.UnsupportedQwen4, mlx4.admitConfig(&c128, &p));

    const bad_override = try mlx4ConfigJson(a, 4, 64, ", \"model.layers.0.mlp.shared_expert.gate_proj\": {\"bits\": 8, \"group_size\": 64}");
    defer a.free(bad_override);
    var c_ov = try cfg.parse(a, bad_override, &p);
    defer c_ov.deinit();
    try t.expectError(error.UnsupportedQwen4, mlx4.admitConfig(&c_ov, &p));

    var c_ultra = try cfg.parse(a, @embedFile("fixtures/ultra-pinned.json"), &p);
    defer c_ultra.deinit();
    try t.expectError(error.UnsupportedQwen4, mlx4.admitConfig(&c_ultra, &p));

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = ok_json });
    try t.expectEqual(mlx4.CheckpointKind.mlx4_safetensors, mlx4.classifyDir(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = "ultra" });
    try t.expectEqual(mlx4.CheckpointKind.ultra_bf16_tfp6, mlx4.classifyDir(a, io, dir));
}

test "Qwen4 Vulkan MLX4: pre-upload validation refuses malformed triplets, bad bits/groups, bad dtypes, overflow and limits" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var map: st.Header = .empty;
    try putTriplet(a, &map, "model.layers.0.self_attn.q_proj", 1, 64, 128);
    const dense_off = try mlx4.validateHeaderTriplet(map, "model.layers.0.self_attn.q_proj", .{ .n = 64, .k = 128 });
    try t.expectEqual(@as(u64, 0), dense_off.weight_offset);
    try t.expectEqual(@as(u64, 64 * 16 * 4), dense_off.weight_bytes);
    try t.expectEqual(@as(u64, 64 * 2 * 2), dense_off.scale_bytes);
    try t.expectEqual(@as(u64, dense_off.weight_bytes), dense_off.scale_offset);
    try t.expectEqual(@as(u64, dense_off.scale_offset + dense_off.scale_bytes), dense_off.bias_offset);

    try putTriplet(a, &map, "model.layers.0.mlp.switch_mlp.gate_proj", 4, 64, 128);
    try putTriplet(a, &map, "model.layers.0.mlp.switch_mlp.up_proj", 4, 64, 128);
    try putTriplet(a, &map, "model.layers.0.mlp.switch_mlp.down_proj", 4, 128, 64);
    const layer = try mlx4.validateStackedExpertsLayer(map, "model.layers.0.mlp", 4, 128, 64);
    try t.expectEqual(layer.gate.total_bytes + layer.up.total_bytes + layer.down.total_bytes, layer.total_bytes);

    try mlx4.checkVulkanLimits(layer.total_bytes, .{ .max_storage_buffer_range = layer.total_bytes, .max_buffer_size = layer.total_bytes, .budget = layer.total_bytes });
    try t.expectError(error.ExceedsVulkanLimits, mlx4.checkVulkanLimits(layer.total_bytes, .{ .max_storage_buffer_range = layer.total_bytes - 1, .max_buffer_size = layer.total_bytes, .budget = layer.total_bytes }));
    try t.expectError(error.ExceedsVulkanLimits, mlx4.checkVulkanLimits(layer.total_bytes, .{ .max_storage_buffer_range = layer.total_bytes, .max_buffer_size = layer.total_bytes, .budget = layer.total_bytes - 1 }));

    var missing: st.Header = .empty;
    try putTriplet(a, &missing, "p", 1, 8, 64);
    _ = missing.swapRemove("p.biases");
    try t.expectError(error.MissingTripletTensor, mlx4.validateHeaderTriplet(missing, "p", .{ .n = 8, .k = 64 }));

    var bad_w_dtype: st.Header = .empty;
    try putTriplet(a, &bad_w_dtype, "p", 1, 8, 64);
    bad_w_dtype.getPtr("p.weight").?.* = entry(.u8, &.{ 8, 8 });
    try t.expectError(error.InvalidTripletDType, mlx4.validateHeaderTriplet(bad_w_dtype, "p", .{ .n = 8, .k = 64 }));

    var bad_s_dtype: st.Header = .empty;
    try putTriplet(a, &bad_s_dtype, "p", 1, 8, 64);
    bad_s_dtype.getPtr("p.scales").?.* = entry(.f16, &.{ 8, 1 });
    try t.expectError(error.InvalidTripletDType, mlx4.validateHeaderTriplet(bad_s_dtype, "p", .{ .n = 8, .k = 64 }));

    var bad_b_dtype: st.Header = .empty;
    try putTriplet(a, &bad_b_dtype, "p", 1, 8, 64);
    bad_b_dtype.getPtr("p.biases").?.* = entry(.f32, &.{ 8, 1 });
    try t.expectError(error.InvalidTripletDType, mlx4.validateHeaderTriplet(bad_b_dtype, "p", .{ .n = 8, .k = 64 }));

    var bad_bits: st.Header = .empty;
    try putTriplet(a, &bad_bits, "p", 1, 8, 128);
    bad_bits.getPtr("p.weight").?.* = entry(.u32, &.{ 8, 32 });
    try t.expectError(error.UnsupportedBits, mlx4.validateHeaderTriplet(bad_bits, "p", .{ .n = 8, .k = 128 }));

    var bad_group: st.Header = .empty;
    try putTriplet(a, &bad_group, "p", 1, 8, 128);
    bad_group.getPtr("p.scales").?.* = entry(.bf16, &.{ 8, 4 });
    bad_group.getPtr("p.biases").?.* = entry(.bf16, &.{ 8, 4 });
    try t.expectError(error.UnsupportedGroupSize, mlx4.validateHeaderTriplet(bad_group, "p", .{ .n = 8, .k = 128 }));

    try t.expectError(error.UnsupportedGroupSize, mlx4.checkedTripletBytes(.{ .n = 8, .k = 96 }));
    try t.expectError(error.InvalidTripletShape, mlx4.checkedTripletBytes(.{ .n = 0, .k = 64 }));
    try t.expectError(error.InvalidTripletShape, mlx4.validateHeaderTriplet(map, "model.layers.0.self_attn.q_proj", .{ .stack = 2, .n = 64, .k = 128 }));

    var trunc: st.Header = .empty;
    try putTriplet(a, &trunc, "p", 1, 8, 64);
    trunc.getPtr("p.weight").?.end -= 4;
    try t.expectError(error.TripletByteMismatch, mlx4.validateHeaderTriplet(trunc, "p", .{ .n = 8, .k = 64 }));
    try t.expectError(error.InvalidTripletShape, mlx4.checkedTripletBytes(.{ .stack = 1, .n = std.math.maxInt(usize), .k = 64 }));
}

test "Qwen4 Vulkan MLX4: mapped and lazy safetensors reads produce identical bytes, bit-exact BF16 rows, and float64 projection/routed parity" {
    const a = t.allocator;
    const io = t.io;
    const experts: usize = 10;
    const top: usize = 8;
    const hidden: usize = 128;
    const inter: usize = 64;

    const dense = try makePatternTriplet(a, 1, inter, hidden, 0x12397a);
    defer a.free(dense.weight);
    defer a.free(dense.scales);
    defer a.free(dense.biases);

    const gate = try makePatternTriplet(a, experts, inter, hidden, 0x12397b);
    defer a.free(gate.weight);
    defer a.free(gate.scales);
    defer a.free(gate.biases);

    const up = try makePatternTriplet(a, experts, inter, hidden, 0x12397c);
    defer a.free(up.weight);
    defer a.free(up.scales);
    defer a.free(up.biases);

    const down = try makePatternTriplet(a, experts, hidden, inter, 0x12397d);
    defer a.free(down.weight);
    defer a.free(down.scales);
    defer a.free(down.biases);

    const items = [_]TensorSpec{
        .{ .name = "model.layers.0.self_attn.q_proj.weight", .dtype = "U32", .shape = &.{ inter, hidden / 8 }, .bytes = dense.weight },
        .{ .name = "model.layers.0.self_attn.q_proj.scales", .dtype = "BF16", .shape = &.{ inter, hidden / 64 }, .bytes = dense.scales },
        .{ .name = "model.layers.0.self_attn.q_proj.biases", .dtype = "BF16", .shape = &.{ inter, hidden / 64 }, .bytes = dense.biases },
        .{ .name = "model.layers.0.mlp.switch_mlp.gate_proj.weight", .dtype = "U32", .shape = &.{ experts, inter, hidden / 8 }, .bytes = gate.weight },
        .{ .name = "model.layers.0.mlp.switch_mlp.gate_proj.scales", .dtype = "BF16", .shape = &.{ experts, inter, hidden / 64 }, .bytes = gate.scales },
        .{ .name = "model.layers.0.mlp.switch_mlp.gate_proj.biases", .dtype = "BF16", .shape = &.{ experts, inter, hidden / 64 }, .bytes = gate.biases },
        .{ .name = "model.layers.0.mlp.switch_mlp.up_proj.weight", .dtype = "U32", .shape = &.{ experts, inter, hidden / 8 }, .bytes = up.weight },
        .{ .name = "model.layers.0.mlp.switch_mlp.up_proj.scales", .dtype = "BF16", .shape = &.{ experts, inter, hidden / 64 }, .bytes = up.scales },
        .{ .name = "model.layers.0.mlp.switch_mlp.up_proj.biases", .dtype = "BF16", .shape = &.{ experts, inter, hidden / 64 }, .bytes = up.biases },
        .{ .name = "model.layers.0.mlp.switch_mlp.down_proj.weight", .dtype = "U32", .shape = &.{ experts, hidden, inter / 8 }, .bytes = down.weight },
        .{ .name = "model.layers.0.mlp.switch_mlp.down_proj.scales", .dtype = "BF16", .shape = &.{ experts, hidden, inter / 64 }, .bytes = down.scales },
        .{ .name = "model.layers.0.mlp.switch_mlp.down_proj.biases", .dtype = "BF16", .shape = &.{ experts, hidden, inter / 64 }, .bytes = down.biases },
    };
    const sf_bytes = try buildSafetensors(a, &items);
    defer a.free(sf_bytes);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = sf_bytes });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var mapped = try checkpoint.Checkpoint.openModel(a, io, dir);
    defer mapped.close();
    var lazy = try checkpoint.Checkpoint.openModelLazy(a, io, dir);
    defer lazy.close();

    const m_dense = try mlx4.readTriplet(&mapped, "model.layers.0.self_attn.q_proj", .{ .n = inter, .k = hidden });
    const l_dense = try mlx4.readTriplet(&lazy, "model.layers.0.self_attn.q_proj", .{ .n = inter, .k = hidden });
    try t.expectEqualSlices(u8, m_dense.weight, l_dense.weight);
    try t.expectEqualSlices(u8, m_dense.scales, l_dense.scales);
    try t.expectEqualSlices(u8, m_dense.biases, l_dense.biases);

    const m_gate = try mlx4.readTriplet(&mapped, "model.layers.0.mlp.switch_mlp.gate_proj", .{ .stack = experts, .n = inter, .k = hidden });
    const l_gate = try mlx4.readTriplet(&lazy, "model.layers.0.mlp.switch_mlp.gate_proj", .{ .stack = experts, .n = inter, .k = hidden });
    const m_up = try mlx4.readTriplet(&mapped, "model.layers.0.mlp.switch_mlp.up_proj", .{ .stack = experts, .n = inter, .k = hidden });
    const m_down = try mlx4.readTriplet(&mapped, "model.layers.0.mlp.switch_mlp.down_proj", .{ .stack = experts, .n = hidden, .k = inter });
    try t.expectEqualSlices(u8, m_gate.weight, l_gate.weight);
    try t.expectEqualSlices(u8, m_gate.scales, l_gate.scales);
    try t.expectEqualSlices(u8, m_gate.biases, l_gate.biases);

    var row_m: [hidden]u16 = undefined;
    var row_l: [hidden]u16 = undefined;
    try mlx4.dequantRowBf16(m_dense, 0, 0, &row_m);
    try mlx4.dequantRowBf16(l_dense, 0, 0, &row_l);
    try t.expectEqualSlices(u16, &row_m, &row_l);
    for (0..16) |code| {
        const expected = mlx4.f32ToBf16(@mulAdd(f32, @floatFromInt(code), 0.0625, -0.5));
        try t.expectEqual(expected, row_m[code]);
    }
    var exp_row_m: [hidden]u16 = undefined;
    var exp_row_l: [hidden]u16 = undefined;
    try mlx4.dequantRowBf16(m_gate, 7, 13, &exp_row_m);
    try mlx4.dequantRowBf16(l_gate, 7, 13, &exp_row_l);
    try t.expectEqualSlices(u16, &exp_row_m, &exp_row_l);

    var x: [2 * hidden]u16 = undefined;
    for (&x, 0..) |*slot, i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.125;
        slot.* = mlx4.f32ToBf16(v);
    }
    var vk_y: [2 * inter]u16 = undefined;
    var ref_y: [2 * inter]f64 = undefined;
    try mlx4.projectVulkanOrderBf16(m_dense, 0, &x, 2, &vk_y);
    try mlx4.projectRefF64(m_dense, 0, &x, 2, &ref_y);
    for (vk_y, ref_y) |got_bits, want| {
        const got: f64 = mlx4.bf16ToF32(got_bits);
        const tol = @max(1e-2, @abs(want) * 2e-2);
        try t.expect(@abs(got - want) <= tol);
    }

    var logits: [experts]u16 = undefined;
    for (&logits, 0..) |*slot, i| slot.* = mlx4.f32ToBf16(@as(f32, @floatFromInt(i)) * 0.25 - 1.0);
    var shared_out: [hidden]u16 = undefined;
    for (&shared_out, 0..) |*slot, i| slot.* = mlx4.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.0625);
    var out_routed: [hidden]f64 = undefined;
    var sg: [inter]f64 = undefined;
    var su: [inter]f64 = undefined;
    var sact: [inter]u16 = undefined;
    var sdn: [hidden]f64 = undefined;
    var ids: [top]u32 = undefined;
    var wts: [top]u16 = undefined;
    try mlx4.routedExpertRefF64(m_gate, m_up, m_down, x[0..hidden], &logits, &shared_out, mlx4.f32ToBf16(0.5), top, &out_routed, &sg, &su, &sact, &sdn, &ids, &wts);
    try t.expectEqual(@as(u32, 9), ids[0]);
    try t.expectEqual(@as(u32, 2), ids[7]);
    var finite_nonzero: usize = 0;
    for (out_routed) |v| {
        try t.expect(std.math.isFinite(v));
        if (v != 0.0) finite_nonzero += 1;
    }
    try t.expect(finite_nonzero > 0);
}

test "Qwen4 Vulkan MLX4: safetensors_moe detects and admits stacked MLX4 switch_mlp triplets and refuses malformed headers" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const json_bytes = try mlx4ConfigJson(a, 4, 64, "");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, json_bytes, &p);
    defer c.deinit();
    c.layers = 1;
    c.experts = 4;
    c.hidden = 128;
    c.intermediate = 64;
    c.quant.mode = .mlx;
    c.quant.default = .{ .format = .mlx4, .group = 64 };

    var map: st.Header = .empty;
    try putTriplet(a, &map, "model.layers.0.mlp.switch_mlp.gate_proj", 4, 64, 128);
    try putTriplet(a, &map, "model.layers.0.mlp.switch_mlp.up_proj", 4, 64, 128);
    try putTriplet(a, &map, "model.layers.0.mlp.switch_mlp.down_proj", 4, 128, 64);
    try t.expectEqual(sf.Format.mlx4_stacked, try sf.detect(&c, "model.", map, &p));

    const Sink = struct {
        marked: usize = 0,
        stats: struct { matrices: usize = 0 } = .{},
        pub fn mark(s: *@This(), _: []const u8) !void {
            s.marked += 1;
        }
        pub fn recordProjection(_: *@This(), _: []const u8) !void {}
    };
    var sink: Sink = .{};
    try sf.admit(&c, "model.", .mlx4_stacked, map, &sink, &p);
    try t.expectEqual(@as(usize, 9), sink.marked);
    try t.expectEqual(@as(usize, 3), sink.stats.matrices);

    _ = map.swapRemove("model.layers.0.mlp.switch_mlp.down_proj.biases");
    try t.expectError(error.UnsupportedQwen4, sf.admit(&c, "model.", .mlx4_stacked, map, &sink, &p));
}

test "Qwen4 Vulkan MLX4: switch_mlp admission records projection stems and verifies explicit per-projection recipes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var map: st.Header = .empty;
    try putTriplet(a, &map, "model.language_model.layers.0.mlp.switch_mlp.gate_proj", 4, 64, 128);
    try putTriplet(a, &map, "model.language_model.layers.0.mlp.switch_mlp.up_proj", 4, 64, 128);
    try putTriplet(a, &map, "model.language_model.layers.0.mlp.switch_mlp.down_proj", 4, 128, 64);

    const Sink = struct {
        a: std.mem.Allocator,
        marked: usize = 0,
        projections: std.StringHashMapUnmanaged(void) = .empty,
        stats: struct { matrices: usize = 0 } = .{},
        pub fn mark(s: *@This(), _: []const u8) !void {
            s.marked += 1;
        }
        pub fn recordProjection(s: *@This(), stem: []const u8) !void {
            try s.projections.put(s.a, stem, {});
        }
    };

    const cases = [_]struct { override_json: []const u8, ok: bool }{
        .{ .override_json = "", .ok = true },
        .{ .override_json = ", \"model.language_model.layers.0.mlp.switch_mlp.gate_proj\": {\"bits\": 4, \"group_size\": 64}", .ok = true },
        .{ .override_json = ", \"model.language_model.layers.0.mlp.switch_mlp.gate_proj\": {\"bits\": 8, \"group_size\": 64}", .ok = false },
        .{ .override_json = ", \"model.language_model.layers.0.mlp.switch_mlp.gate_proj\": {\"bits\": 4, \"group_size\": 32}", .ok = false },
        .{ .override_json = ", \"model.language_model.layers.0.mlp.switch_mlp.gate_proj\": false", .ok = false },
    };
    for (cases) |cs| {
        const json_bytes = try mlx4ConfigJson(a, 4, 64, cs.override_json);
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, json_bytes, &p);
        defer c.deinit();
        c.layers = 1;
        c.experts = 4;
        c.hidden = 128;
        c.intermediate = 64;
        var sink: Sink = .{ .a = a };
        if (cs.ok) {
            try sf.admit(&c, "model.language_model.", .mlx4_stacked, map, &sink, &p);
            try t.expectEqual(@as(usize, 9), sink.marked);
            try t.expectEqual(@as(usize, 3), sink.stats.matrices);
            try t.expect(sink.projections.contains("model.language_model.layers.0.mlp.switch_mlp.gate_proj"));
            try t.expect(sink.projections.contains("model.language_model.layers.0.mlp.switch_mlp.up_proj"));
            try t.expect(sink.projections.contains("model.language_model.layers.0.mlp.switch_mlp.down_proj"));
            try c.quant.validateUsed(sink.projections, &p);
        } else {
            try t.expectError(error.UnsupportedQwen4, sf.admit(&c, "model.language_model.", .mlx4_stacked, map, &sink, &p));
        }
    }
}

test "Qwen4 Vulkan MLX4: projection rejects overflowing row counts with InvalidShape" {
    const k: usize = 64;
    const n: usize = 4;
    var w: [n * (k / 8) * 4]u8 = @splat(0);
    var sc: [n * (k / 64) * 2]u8 = @splat(0);
    var bi: [n * (k / 64) * 2]u8 = @splat(0);
    const views: mlx4.TripletViews = .{
        .weight = &w,
        .scales = &sc,
        .biases = &bi,
        .spec = .{ .stack = 1, .n = n, .k = k },
    };
    var x: [k]u16 = @splat(0);
    var out_bf16: [n]u16 = @splat(0);
    var out_f64: [n]f64 = @splat(0);
    const bad_rows = [_]usize{
        std.math.maxInt(usize) / k + 1,
        std.math.maxInt(usize) / n + 1,
        std.math.maxInt(usize),
    };
    for (bad_rows) |rows| {
        try t.expectError(error.InvalidShape, mlx4.projectVulkanOrderBf16(views, 0, &x, rows, &out_bf16));
        try t.expectError(error.InvalidShape, mlx4.projectRefF64(views, 0, &x, rows, &out_f64));
    }
}
