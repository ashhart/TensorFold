//! Full-pack namespaces share the selected geometry and leave main's loader selected by default.
const std = @import("std");
const geom = @import("cuda_shape.zig");
const env = @import("sys").env;

test "exl3: namespace ownership types follow the Flash Next Shape" {
    {
        const s = geom.flashnext;
        const full = @import("exl3/model/cuda_exl3.zig").NS(s);
        const wt = @import("cuda_prompt_wt.zig").NS(s);
        const projection = @import("cuda_projection.zig").NS(s);
        try std.testing.expectEqual(s.dims, full.prompt_wt.dims);
        try std.testing.expectEqual(s.slots, full.prompt_wt.slots);
        try std.testing.expectEqual(s.layers, full.prompt_wt.layers_n);
        try std.testing.expect(full.batch.Scratch == @import("cuda_batch_state.zig").NS(s).Scratch);
        const head = @typeInfo(@TypeOf(full.load.head)).@"fn";
        try std.testing.expect(head.param_types[2].? == *wt.Store);
        const load = @typeInfo(@TypeOf(full.load.load)).@"fn";
        try std.testing.expect(@typeInfo(load.return_type.?).error_union.payload == projection.Projection);
        try std.testing.expect(@typeInfo(@TypeOf(full.kv.setup)).@"fn".is_generic);
    }
}

test "exl3: full-pack selection defaults off and never selects Qwen4 geometry" {
    const name = "TF_FLASHNEXT_EXL3_FULL_PACK";
    const saved = if (std.c.getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved) |v| {
        _ = env.setenv(name, v, 1);
        std.testing.allocator.free(v);
    } else {
        _ = env.unsetenv(name);
    };
    const full = @import("exl3/pack/cuda_exl3_config.zig").NS(geom.flashnext);
    const qwen = @import("exl3/pack/cuda_exl3_config.zig").NS(geom.qwen4_moe);
    try std.testing.expectEqual(@as(c_int, 0), env.unsetenv(name));
    try std.testing.expect(!full.fullPack());
    try std.testing.expectEqual(@as(c_int, 0), env.setenv(name, "0", 1));
    try std.testing.expect(!full.fullPack());
    try std.testing.expectEqual(@as(c_int, 0), env.setenv(name, "1", 1));
    try std.testing.expect(full.fullPack());
    try std.testing.expect(!qwen.fullPack());
    const config = @import("cuda_config.zig").NS(geom.flashnext);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = @embedFile("exl3/pack/fixtures/exl3_config.json") });
    const path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(path);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{}}" });
    const Store = @import("cuda_prompt_wt.zig").NS(geom.flashnext).Store;
    var opted = try Store.open(std.testing.allocator, std.testing.io, path);
    defer opted.deinit();
    try std.testing.expect(opted.full_pack);
    try std.testing.expectEqual(config.Mode.exl3_full, try config.mode(std.testing.allocator, std.testing.io, path));
    try std.testing.expectEqual(@as(c_int, 0), env.unsetenv(name));
    try std.testing.expectEqual(config.Mode.exl3, try config.mode(std.testing.allocator, std.testing.io, path));
    var plain = try Store.open(std.testing.allocator, std.testing.io, path);
    defer plain.deinit();
    try std.testing.expect(!plain.full_pack);
    const sizes = @import("cuda_batch_state.zig").NS(geom.flashnext);
    const defaults: sizes.Sizes = .{};
    try std.testing.expectEqual(sizes.ScratchFormat.classic, defaults.format);
}

test "exl3: full-pack admission keeps the published expert width while main retains its wider variant" {
    const config = @import("cuda_config.zig").NS(geom.flashnext);
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, @embedFile("exl3/pack/fixtures/exl3_config.json"), .{});
    defer parsed.deinit();
    var text = parsed.value.object.get("text_config").?.object;
    try text.put(std.testing.allocator, "num_experts_per_tok", .{ .integer = 5 });
    try text.put(std.testing.allocator, "shared_expert_intermediate_size", .{ .integer = 1280 });
    try std.testing.expectEqual(@as(?[]const u8, null), config.geometry(text));
    try std.testing.expectEqualStrings("num_experts_per_tok", config.fullPackGeometry(text).?);
}

test "exl3: telemetry frame extension is active only for the selected full-pack session" {
    const ranks = @import("cuda_rank_engine.zig").NS(geom.flashnext);
    const Header = @import("cuda_rank_wire.zig").Header;
    const header: Header = .{ .kind = .forward, .object = 1, .bytes = 4, .arg = 1 };
    try std.testing.expectError(error.BadRankFrame, ranks.shape(header));
    try ranks.shapeWithTelemetry(header, true);
    var bad = header;
    bad.arg = 4;
    try std.testing.expectError(error.BadRankFrame, ranks.shapeWithTelemetry(bad, true));
}

test "exl3: opt-in identity binding preserves main's default wire layout" {
    const ranks = @import("cuda_rank_engine.zig").NS(geom.flashnext);
    try std.testing.expectEqual(@as(usize, 192), @sizeOf(ranks.Identity));
    const program: [32]u8 = @splat(7);
    const selected = ranks.fullPackProgram(program);
    try std.testing.expect(!std.mem.eql(u8, &program, &selected));
    try std.testing.expectEqualSlices(u8, &selected, &ranks.fullPackProgram(program));
}
