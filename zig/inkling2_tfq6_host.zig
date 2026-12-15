const std = @import("std");
const ct = @import("core").contract;
pub const spec = ct.spec;
pub const gates = ct.gates;
pub const limits = ct.limits;
pub const register = ct.register;
pub const rows = ct.rows;
const controls = @import("tests/contract/metal_inkling2_tfq6_controls.zig");
/// The `tensorfold` names the TFQ6 route contract and oracle read, owned here as the engine module owns them.
pub const inkling2_metal_host = struct {
    pub const prefill_rows = @import("src/families/inkling2/metal/prefill_rows.zig");
    pub const tfq6_shards = @import("src/families/inkling2/tfp6_shards.zig");
};
test {
    _ = @import("src/families/inkling2/tfp6_shards_test.zig");
    _ = @import("tests/contract/metal_inkling2_tfq6_routes.zig");
}
test "TFQ6 shipped source and every planted control have distinct bytes" {
    const a = std.testing.allocator;
    const source = @import("kernel_sources").inkling2_tfq6;
    for (std.enums.values(controls.Control)) |control| {
        const text = try controls.text(a, control);
        defer a.free(text);
        try std.testing.expectEqual(control == .production, std.mem.eql(u8, source, text));
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, "kernel void tf_ink2_tfq6_gu_softcap_a8("));
        try std.testing.expect(std.mem.indexOf(u8, text, "max_total_threads_per_threadgroup(256)") != null);
    }
    const main = @embedFile("tests/contract/metal_inkling2_main.zig");
    for ([_][]const u8{ "metal_inkling2_tfq6.zig", "try s.tfq6.collect(only);", "s.tfq6.deinit();" }) |needle| try std.testing.expect(std.mem.indexOf(u8, main, needle) != null);
    const cuda = @embedFile("src/families/inkling2/cuda_forced_path_device.zig");
    try std.testing.expect(std.mem.indexOf(u8, cuda, "cuda_tfq6_forced_path.zig\").run(") != null);
}

test "A8 calibration oracle uses checked descriptors and bounds FP32 block sums" {
    const a = std.testing.allocator;
    const shards = @import("src/families/inkling2/tfp6_shards.zig");
    const fixture = @import("src/families/inkling2/tfp6_fixture.zig");
    const oracle = @import("tests/contract/metal_inkling2_tfq6_ref.zig");
    const bytes = try fixture.build(a, .{ .experts = 10, .all_rates = true });
    defer a.free(bytes);
    const views = try shards.open(a, bytes, .{ .experts = 10, .hidden = 256, .inter = 128, .topk = 2 });
    defer views.deinit(a);
    var x: [256]f32 = @splat(0);
    x[7] = 0.75;
    x[192] = -0.25;
    var expected: [128]f64 = undefined;
    var got: [128]f64 = undefined;
    var mag: [128]f64 = undefined;
    for (views.routed) |expert| for ([_]@TypeOf(expert.gate){ expert.gate, expert.up }) |meta| {
        try shards.matvec(views.shard, meta, &x, &expected);
        try oracle.projection(views.shard, meta, &x, &got, &mag);
        for (expected, got, mag) |want, value, magnitude| {
            try std.testing.expect(std.math.isFinite(value));
            try std.testing.expect(@abs(want - value) <= @import("core").contract.spec.gamma(18, 0x1p-24) * magnitude);
        }
        const baseline = got;
        var sim: [128]f64 = undefined;
        for (std.enums.values(@import("core").contract.rows.Order)) |order| {
            try oracle.projectionIn(views.shard, meta, &x, &sim, &mag, .f32, order);
            for (baseline, sim, mag) |want, value, magnitude| try std.testing.expect(@abs(want - value) <= @import("core").contract.spec.gamma(18, 0x1p-24) * magnitude);
        }
    };
    try std.testing.expectEqual(@as(f64, 0), oracle.activation(-89, 3));
    try std.testing.expectEqual(@as(f32, 0), shards.act(-89, 3, 4, 25));
    try std.testing.expect(oracle.allowance(2, -3, 4, 5, 18) >= 0x1p-8 * @abs(oracle.activation(2, -3)));
}

test "CUDA TFQ6 checkpoint admission requires complete Mini shards before execution" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const admit = @import("src/families/inkling2/cuda_tfq6_forced_path.zig").admit;
    const fixture = @import("src/families/inkling2/tfp6_fixture.zig");
    const header = [_]u8{ 2, 0, 0, 0, 0, 0, 0, 0, '{', '}' };
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &header });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("src/families/inkling2/fixtures/mini_config.json") });
    try std.testing.expectError(error.Tfq6CheckpointRequired, admit(a, io, dir));
    try fixture.writeLayers(a, io, tmp.dir, 23, .{});
    try std.testing.expectError(error.MissingTfq6Shard, admit(a, io, dir));
    try fixture.writeLayers(a, io, tmp.dir, 24, .{});
    const text = try admit(a, io, dir);
    try std.testing.expectEqual(@as(u32, 128), text.experts);
    try std.testing.expectEqual(@as(u32, 2304), text.hidden);
}

test "TFQ6 limits resolve the production language and a Metal 3.1 pre-M5 library" {
    const resolver = @import("tests/contract/metal_inkling2_tfq6_limits.zig");
    const declaration = @import("core").contract.registry.all_metal;
    const source = @import("kernel_sources").inkling2_tfq6;
    var found: usize = 0;
    for (declaration) |record| {
        if (!std.mem.eql(u8, record.name, "metal inkling2 tfq6 tf_ink2_tfq6_gu_softcap_a8")) continue;
        found += 1;
        for ([_]bool{ false, true }) |tensor| {
            const launch = resolver.resolve(record, "tf_ink2_tfq6_gu_softcap_a8", tensor, true).?;
            try std.testing.expectEqualStrings(source, launch.here);
            try std.testing.expectEqualStrings(source, launch.pre_m5);
            try std.testing.expectEqual(@as(?[2]u32, .{ 3, 1 }), launch.pre_language);
            try std.testing.expectEqual(if (tensor) @as(?[2]u32, null) else @as(?[2]u32, .{ 3, 1 }), launch.language);
        }
    }
    try std.testing.expectEqual(@as(usize, 1), found);
    const owner = @embedFile("tests/contract/metal_family_limits.zig");
    try std.testing.expect(std.mem.indexOf(u8, owner, "metal_inkling2_tfq6_limits.zig").? < std.mem.indexOf(u8, owner, "metal inkling2 vision ").?);
}
