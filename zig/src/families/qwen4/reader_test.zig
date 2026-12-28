//! The payload constants must match the config; header shape checks alone cannot prove their hashes.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const fixture = @import("reader_fixture.zig");
test "Qwen4 reader: real mapped checkpoint owns its storage and checks PLE hash payloads" {
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try fixture.write(tmp, arena.allocator(), &c, false);
    var reader = try Reader.open(a, std.testing.io, dir, &c, &p);
    try std.testing.expect(reader.stats.matrices > 20);
    const t = try reader.get("model.layers.0.mlp.gate_proj.weight");
    try std.testing.expect(t.is(.bf16, &.{ 32, 16 }));
    reader.close();
    try fixture.write(tmp, arena.allocator(), &c, true);
    try std.testing.expectError(error.UnsupportedQwen4, Reader.open(a, std.testing.io, dir, &c, &p));
    try std.testing.expectEqualStrings("model.layers.0.ple.ple_embedding.layer_multipliers", p.name());
}
test "Qwen4 reader: an MLX namespace needs an explicit normalization convention, never a value-based guess" {
    const a = std.testing.allocator;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    const check = @import("reader.zig").normPolicy;
    try check(.causal, &c, &p);
    try std.testing.expectError(error.UnsupportedQwen4, check(.mlx, &c, &p));
    try std.testing.expectEqualStrings("norm_weight_mode", p.name());
    c.norm_explicit = true;
    c.norm_weights = .scale;
    try check(.mlx, &c, &p);
    c.norm_weights = .hf_gamma;
    try check(.mlx, &c, &p);
}
test "Qwen4 MTP scales: an mtp. scale no loader walks is read only when it holds one f32, mapped or lazy" {
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    c.mtp_layers = 1; // only the drafter's loader walks `mtp.`: open admits those names and reads none but the scales
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const one = std.mem.toBytes(@as(f32, 1));
    const inf = std.mem.toBytes(std.math.inf(f32));
    const Case = struct { tail: []const u8, dtype: []const u8, shape: @import("weights.zig").Shape, bytes: []const u8, ok: bool };
    const cases = [_]Case{
        .{ .tail = "input_scale", .dtype = "F32", .shape = .{ .rank = 0 }, .bytes = &one, .ok = true },
        .{ .tail = "weight_scale_2", .dtype = "F32", .shape = .{ .rank = 1 }, .bytes = &one, .ok = true },
        .{ .tail = "weight_scale", .dtype = "BF16", .shape = .{ .rank = 1 }, .bytes = one[0..2], .ok = true },
        .{ .tail = "input_scale", .dtype = "BF16", .shape = .{ .rank = 1 }, .bytes = one[0..2], .ok = false },
        .{ .tail = "input_scale_2", .dtype = "F16", .shape = .{ .rank = 0 }, .bytes = one[0..2], .ok = false },
        .{ .tail = "weight_scale_2", .dtype = "F32", .shape = .{ .rank = 1, .dims = .{ 2, 1, 1 } }, .bytes = &(one ++ one), .ok = false },
        .{ .tail = "weight_scale", .dtype = "F32", .shape = .{ .rank = 1, .dims = .{ 3, 1, 1 } }, .bytes = &(one ++ one ++ one), .ok = false },
        .{ .tail = "input_scale", .dtype = "I32", .shape = .{ .rank = 0 }, .bytes = &one, .ok = false },
        .{ .tail = "input_scale", .dtype = "F32", .shape = .{ .rank = 0 }, .bytes = &inf, .ok = false },
    };
    for (cases) |case| for ([_]bool{ false, true }) |lazy| {
        const name = try std.fmt.allocPrint(mem, "mtp.layers.0.self_attn.q_proj.{s}", .{case.tail});
        // last in the file: a 4-byte read of a shorter tensor runs past the file's last byte
        try fixture.writeExtra(tmp, mem, &c, &.{.{ .name = name, .shape = case.shape, .bytes = case.bytes, .dtype = case.dtype }});
        if (lazy and !@import("core").safetensors.File.Lazy.supported) {
            try std.testing.expectError(error.LazyMapsUnsupported, Reader.openMaps(a, std.testing.io, dir, &c, .safetensors, true, &p));
            continue;
        }
        if (Reader.openMaps(a, std.testing.io, dir, &c, .safetensors, lazy, &p)) |opened| {
            var reader = opened;
            reader.close();
            try std.testing.expect(case.ok);
        } else |err| {
            try std.testing.expectEqual(error.UnsupportedQwen4, err);
            try std.testing.expect(!case.ok);
            try std.testing.expectEqualStrings(name, p.name());
        }
    };
}
