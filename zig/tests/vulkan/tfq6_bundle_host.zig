//! Driver-free use of the actual TFP6 bundle constructor; source guards keep the served bundle, build and probe wired.
const std = @import("std");
const t = std.testing;
const images = @import("tfq6_images");
const prepare_sg = @import("tfq6_prepare_sg");

const Fake = struct {
    pub const tfq6_prepare_bf16 align(4) = [_]u8{ 1, 0, 0, 0 };
    pub const tfq6_prepare_bf16_sg align(4) = [_]u8{ 2, 0, 0, 0 };
    pub const tfq6_prepare_f32 align(4) = [_]u8{ 3, 0, 0, 0 };
    pub const tfq6_prepare_f32_sg align(4) = [_]u8{ 4, 0, 0, 0 };
    pub const tfq6_project_bf16 align(4) = [_]u8{ 5, 0, 0, 0 };
    pub const tfq6_project_f32 align(4) = [_]u8{ 6, 0, 0, 0 };
};

fn source(path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(t.io, path, t.allocator, .limited(1 << 20));
}

fn at(image: []align(4) const u8, want: *align(4) const [4]u8) bool {
    return @intFromPtr(image.ptr) == @intFromPtr(want) and image.len == want.len;
}

test "tfq6 bundle: the embedded bundle supplies both subgroup prepares and the opt-in selects them" {
    const sh = images.embedded(Fake);
    const both = sh.prepare_bf16_sg != null and sh.prepare_f32_sg != null;
    try t.expect(both);
    const full: prepare_sg.Caps = .{ .compute = true, .basic = true, .arithmetic = true };
    const path = prepare_sg.choose(true, full, both);
    try t.expectEqual(prepare_sg.Path.subgroup, path);
    try t.expect(at(prepare_sg.select(sh.prepare_bf16, sh.prepare_bf16_sg, path), &Fake.tfq6_prepare_bf16_sg));
    try t.expect(at(prepare_sg.select(sh.prepare_f32, sh.prepare_f32_sg, path), &Fake.tfq6_prepare_f32_sg));
    try t.expect(at(sh.project_bf16, &Fake.tfq6_project_bf16) and at(sh.project_f32, &Fake.tfq6_project_f32));
}

test "tfq6 bundle: off, a missing capability or a missing image keeps the default prepares" {
    const sh = images.embedded(Fake);
    const full: prepare_sg.Caps = .{ .compute = true, .basic = true, .arithmetic = true };
    const cases = [_]struct { on: bool, caps: prepare_sg.Caps, both: bool }{
        .{ .on = false, .caps = full, .both = true },
        .{ .on = true, .caps = .{ .compute = false, .basic = true, .arithmetic = true }, .both = true },
        .{ .on = true, .caps = .{ .compute = true, .basic = false, .arithmetic = true }, .both = true },
        .{ .on = true, .caps = .{ .compute = true, .basic = true, .arithmetic = false }, .both = true },
        .{ .on = true, .caps = full, .both = false },
    };
    for (cases) |c| {
        const path = prepare_sg.choose(c.on, c.caps, c.both);
        try t.expectEqual(prepare_sg.Path.shared, path);
        try t.expect(at(prepare_sg.select(sh.prepare_bf16, sh.prepare_bf16_sg, path), &Fake.tfq6_prepare_bf16));
        try t.expect(at(prepare_sg.select(sh.prepare_f32, sh.prepare_f32_sg, path), &Fake.tfq6_prepare_f32));
    }
}

test "tfq6 bundle: the prepare table compiles each variant from the shader's own defines" {
    const comp = try source("zig/kernels/vulkan/tfq6_a8_prepare.comp");
    defer t.allocator.free(comp);
    try t.expectEqual(@as(usize, 4), images.prepares.len);
    for (images.prepares, 0..) |p, i| {
        var sg = false;
        var act = false;
        for (p.defines) |d| {
            sg = sg or std.mem.eql(u8, d, "-DSUBGROUP_FOLD");
            act = act or std.mem.eql(u8, d, "-DACT_F32");
            var buf: [64]u8 = undefined;
            try t.expect(std.mem.indexOf(u8, comp, try std.fmt.bufPrint(&buf, "#ifdef {s}\n", .{d[2..]})) != null);
        }
        try t.expectEqual(i % 2 == 1, sg);
        try t.expectEqual(i >= 2, act);
        try t.expectEqual(sg, std.mem.endsWith(u8, p.name, "_sg") and std.mem.endsWith(u8, p.file, "-sg.spv"));
        try t.expectEqual(act, std.mem.indexOf(u8, p.name, "_f32") != null and std.mem.indexOf(u8, p.file, "-f32") != null);
    }
}

test "tfq6 bundle: the served standalone, both build lists, the compile step and the probe carry the subgroup pair" {
    const standalone = try source("zig/vulkan_qwen4_standalone.zig");
    defer t.allocator.free(standalone);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, standalone, ".tfq6 = vk.tfq6_images.embedded(image),"));
    try t.expect(std.mem.indexOf(u8, standalone, "&image.tfq6_") == null);
    const op = try source("zig/src/vulkan/tfq6_a8.zig");
    defer t.allocator.free(op);
    try t.expect(std.mem.indexOf(u8, op, "pub const Shaders = @import(\"tfq6_images.zig\").Shaders;") != null);
    for ([_][]const u8{ "zig/build/vulkan.zig", "zig/build/standalone_vulkan.zig" }) |path| {
        const build = try source(path);
        defer t.allocator.free(build);
        for (images.prepares) |p| {
            var buf: [64]u8 = undefined;
            try t.expectEqual(@as(usize, 1), std.mem.count(u8, build, try std.fmt.bufPrint(&buf, "\"{s}\"", .{p.name})));
        }
    }
    const build = try source("zig/build/vulkan.zig");
    defer t.allocator.free(build);
    try t.expect(std.mem.indexOf(u8, build, "for (@import(\"../src/vulkan/tfq6_images.zig\").prepares) |p| {") != null);
    try t.expect(std.mem.indexOf(u8, build, "b.step(\"vulkan-tfq6-prepare-images\"") != null);
    const probe = try source("zig/tests/vulkan/tfq6_a8_probe.zig");
    defer t.allocator.free(probe);
    for (images.prepares) |p| {
        var buf: [64]u8 = undefined;
        try t.expect(std.mem.indexOf(u8, probe, try std.fmt.bufPrint(&buf, "\"{s}\"", .{p.file})) != null);
    }
    try t.expect(std.mem.indexOf(u8, probe, "if (subgroup and kernels.prep_path != .subgroup) return error.SubgroupPrepareNotSelected;") != null);
    try t.expect(std.mem.indexOf(u8, probe, "control_su.prepare_bf16_sg = null;") != null);
    try t.expect(std.mem.indexOf(u8, probe, "control_su.prepare_f32_sg = null;") != null);
}
