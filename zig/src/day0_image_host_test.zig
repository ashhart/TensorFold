//! Day-0 image contracts stay dormant: the serving registry, the served Qwen-Image family and all routes are unchanged.
const std = @import("std");
const t = std.testing;
const day0 = @import("families/day0_image/day0_image.zig");
const registry = @import("core/pipeline_registry.zig");
const served_qwen = @import("families/qwen_image/config.zig");
const samples = @import("families/day0_image/config_test.zig");
const indexes = @import("families/day0_image/detect_test.zig");

test {
    _ = day0;
}

test "Day-0 image dormant: FLUX.3 stays unregistered while Qwen-Image-2.1 serves on CUDA" {
    for (day0.detect.entries) |e| {
        if (e.family == .qwen_image_2_1) {
            const p = registry.find(e.pipeline_class) orelse return error.TestUnexpectedResult;
            try t.expect(p.backend_ready and p.kind == .image);
        } else {
            try t.expect(registry.find(e.pipeline_class) == null);
        }
        try t.expect(registry.find(e.transformer_class) == null);
    }
    try t.expectEqual(@as(usize, 8), registry.pipelines.len);
    try t.expect(!day0.detect.served);
}

test "Day-0 image dormant: FLUX.3 stays unregistered while Qwen-Image-2.1 resolves as known" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    for ([_][]const u8{ indexes.flux_index, indexes.qwen_index }, day0.detect.entries) |index, e| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "model_index.json", .data = index });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        switch (registry.detect(a, io, dir)) {
            .unknown => |name| {
                try t.expectEqual(day0.detect.Family.flux3_klein, e.family);
                try t.expectEqualStrings(e.pipeline_class, name);
            },
            .known => |p| {
                try t.expectEqual(day0.detect.Family.qwen_image_2_1, e.family);
                try t.expectEqualStrings(e.pipeline_class, p.class_name);
                try t.expect(p.backend_ready);
            },
            else => return error.TestUnexpectedResult,
        }
        try t.expectEqual(@as(?day0.detect.Family, e.family), try day0.detect.index(a, index));
    }
}

test "Day-0 image dormant: the released Qwen-Image-2.1 geometry is the served family's, which stays fixed" {
    const r = day0.qwen_image_2_1.released;
    try t.expectEqual(@as(u32, served_qwen.layers), r.layers);
    try t.expectEqual(@as(u32, served_qwen.heads), r.heads);
    try t.expectEqual(@as(u32, served_qwen.head_dim), r.head_dim);
    try t.expectEqual(@as(u32, served_qwen.hidden), r.hidden);
    try t.expectEqual(@as(u32, served_qwen.mlp_width), r.mlp_width);
    try t.expectEqual(@as(u32, served_qwen.channels), r.in_channels);
    try t.expectEqual(@as(u32, served_qwen.context), r.context);
    try t.expectEqual(served_qwen.eps, @as(f32, @floatCast(r.eps)));
    for (served_qwen.axes, r.axes) |want, got| try t.expectEqual(want, @as(usize, got));
    try t.expectEqualStrings(day0.qwen_image_2_1.transformer_class, "QwenImage21Transformer2DModel");
    try served_qwen.check(t.allocator, samples.qwen_sample);
    const g = try day0.qwen_image_2_1.parse(t.allocator, samples.qwen_sample);
    try t.expect(day0.qwen_image_2_1.isReleased(&g));
    const served_grid = try served_qwen.grid(1344, 768);
    const day0_grid = try g.grid(1344, 768);
    try t.expectEqual(served_grid.rows, day0_grid.rows);
    try t.expectEqual(served_grid.columns, day0_grid.columns);
    // a geometry the Day-0 parser admits is still refused by the served family's check
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    const deeper = try std.mem.replaceOwned(u8, t.allocator, samples.qwen_sample, "\"num_layers\": 32", "\"num_layers\": 40");
    defer t.allocator.free(deeper);
    _ = try day0.qwen_image_2_1.parse(t.allocator, deeper);
    try t.expectError(error.UnsupportedGeometry, served_qwen.check(t.allocator, deeper));
}

test "Day-0 image dormant: no serving, registry or loader source refers to the contract" {
    const routes = .{
        @embedFile("core/pipeline_registry.zig"),
        @embedFile("core/checkpoint_config.zig"),
        @embedFile("native/cuda_pipeline.zig"),
        @embedFile("native/cuda.zig"),
        @embedFile("native/metal.zig"),
        @embedFile("server/images.zig"),
        @embedFile("server/images_generations.zig"),
        @embedFile("families/qwen_image/qwen_image.zig"),
        @embedFile("families/qwen_image/host.zig"),
        @embedFile("families/moss_image/moss_image.zig"),
    };
    inline for (routes) |text| {
        try t.expect(std.mem.indexOf(u8, text, "day0_image") == null);
        try t.expect(std.mem.indexOf(u8, text, "Flux3") == null);
    }
}

test "Day-0 image dormant: the contract's sources import only std and each other" {
    const files = .{ "day0_image.zig", "fields.zig", "dtype.zig", "geometry.zig", "flux3_klein.zig", "qwen_image_2_1.zig", "scheduler.zig", "detect.zig" };
    inline for (files) |name| {
        const text = @embedFile("families/day0_image/" ++ name);
        var rest: []const u8 = text;
        while (std.mem.indexOf(u8, rest, "@import(\"")) |at| {
            const from = at + "@import(\"".len;
            const end = std.mem.indexOfScalarPos(u8, rest, from, '"') orelse return error.TestUnexpectedResult;
            const target = rest[from..end];
            if (!std.mem.eql(u8, target, "std") and (std.mem.indexOfScalar(u8, target, '/') != null or !std.mem.endsWith(u8, target, ".zig"))) {
                std.debug.print("{s} imports {s}\n", .{ name, target });
                return error.TestUnexpectedResult;
            }
            rest = rest[end..];
        }
    }
}
