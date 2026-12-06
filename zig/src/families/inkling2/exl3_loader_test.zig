//! EXL3 storage keeps shared model geometry and refuses manifest drift before any device allocation.
const std = @import("std");
const cfg = @import("exl3_config.zig");
const wt = @import("exl3_weights.zig");
const release = @embedFile("fixtures/config.json");
const published = @embedFile("fixtures/exl3_kortexa_config.json");

fn manifest(a: std.mem.Allocator, text: std.json.Value) ![]u8 {
    const body = try std.json.Stringify.valueAlloc(a, text, .{});
    defer a.free(body);
    return std.fmt.allocPrint(a, "{{\"format\":\"kortexa-inkling2-exl3-v1\",\"status\":\"complete\",\"text_config\":{s}}}", .{body});
}

test "pack geometry uses the existing family config and EXL3 layer plan" {
    const a = std.testing.allocator;
    const raw = try std.json.parseFromSlice(std.json.Value, a, release, .{});
    defer raw.deinit();
    const bytes = try manifest(a, raw.value.object.get("text_config").?);
    defer a.free(bytes);
    const c = try cfg.admitSource(a, bytes, release);
    const p = try cfg.layerPlan(&c);
    try std.testing.expectEqual(@as(u32, 48), p.n);
    try std.testing.expectEqual(@as(u32, 8), p.count(.global));
    try std.testing.expectEqual(@as(u32, 40), p.count(.local));
    for (p.layers[0..p.n]) |l| try std.testing.expectEqual(.exl3, l.precision);
    try std.testing.expectEqual(@as(u32, 4608), c.text.hidden);
}

test "the published EXL3 pack keeps its original scaling floor" {
    const a = std.testing.allocator;
    const raw = try std.json.parseFromSlice(std.json.Value, a, published, .{});
    defer raw.deinit();
    const text = raw.value.object.getPtr("text_config").?;
    const bytes = try manifest(a, text.*);
    defer a.free(bytes);
    const c = try cfg.admitSource(a, bytes, published);
    try std.testing.expectEqual(@as(u32, 128000), c.text.log_floor);

    try text.object.put(raw.arena.allocator(), "log_scaling_n_floor", .{ .integer = 128001 });
    const drifted_manifest = try manifest(a, text.*);
    defer a.free(drifted_manifest);
    const drifted_source = try std.json.Stringify.valueAlloc(a, raw.value, .{});
    defer a.free(drifted_source);
    try std.testing.expectError(error.InklingGeometry, cfg.admitSource(a, drifted_manifest, drifted_source));
}

test "an arithmetic setting changed only in the manifest is refused" {
    const a = std.testing.allocator;
    const raw = try std.json.parseFromSlice(std.json.Value, a, release, .{});
    defer raw.deinit();
    const text = raw.value.object.getPtr("text_config").?;
    try text.object.put(raw.arena.allocator(), "rms_norm_eps", .{ .float = 0.1 });
    const bytes = try manifest(a, text.*);
    defer a.free(bytes);
    try std.testing.expectError(error.InklingSourceMismatch, cfg.admitSource(a, bytes, release));
}

test "EXL3 rank partition owns every whole expert once and rejects extra ranks" {
    const left = try cfg.Share.init(0, 2);
    const right = try cfg.Share.init(1, 2);
    try std.testing.expectEqual(left.expertStart() + left.expertCount(), right.expertStart());
    try std.testing.expectEqual(@as(usize, cfg.experts), right.expertStart() + right.expertCount());
    try std.testing.expectError(error.InklingRanks, cfg.Share.init(0, 3));
}

fn expertManifest(comptime batches: []const u8) []const u8 {
    return "{\"format\":\"kortexa-inkling2-exl3-v1\",\"status\":\"complete\",\"layers\":{\"0\":{\"batches\":[" ++ batches ++ "]}}}";
}

test "CUDA loader requires aligned eight-expert batches with the published shard names" {
    const a = std.testing.allocator;
    var text = (try cfg.source(a, release)).text;
    text.layers = 1;
    text.experts = 16;
    const first = "{\"start\":0,\"end\":8,\"file\":\"layers/00/experts-000-007.safetensors\",\"bytes\":4}";
    const second = "{\"start\":8,\"end\":16,\"file\":\"layers/00/experts-008-015.safetensors\",\"bytes\":4}";
    try wt.validateExpertShards(a, expertManifest(second ++ "," ++ first), &text);

    const renamed = "{\"start\":0,\"end\":8,\"file\":\"wrong.safetensors\",\"bytes\":4}";
    try std.testing.expectError(error.InklingExpertShardLayout, wt.validateExpertShards(a, expertManifest(renamed ++ "," ++ second), &text));
    const combined = "{\"start\":0,\"end\":16,\"file\":\"layers/00/experts-000-015.safetensors\",\"bytes\":4}";
    try std.testing.expectError(error.InklingExpertShardLayout, wt.validateExpertShards(a, expertManifest(combined), &text));
}

test "the shared tensor map keeps dense weights when experts use EXL3 storage" {
    const Sink = struct {
        dense: usize = 0,
        experts: usize = 0,
        pub fn put(self: *@This(), name: []const u8, _: @import("core").safetensors.DType, _: []const u64) !void {
            self.dense += 1;
            if (std.mem.indexOf(u8, name, ".mlp.experts.") != null) self.experts += 1;
        }
    };
    const c = try cfg.source(std.testing.allocator, release);
    const formats: [48]@import("plan.zig").Precision = @splat(.exl3);
    var sink: Sink = .{};
    try @import("names.zig").all(&c, &formats, .model, &sink);
    try std.testing.expect(sink.dense > 100);
    try std.testing.expectEqual(@as(usize, 0), sink.experts);
}
