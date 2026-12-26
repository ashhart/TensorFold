const std = @import("std");
const only = @import("prepared_only.zig");
const fixture = @import("prepared_only_test.zig");
const prepared = @import("prepared.zig");
const cuda_format = @import("cuda_format.zig");
const admission = @import("block_admission.zig");
const a = std.testing.allocator;
const io = std.testing.io;
const t = std.testing;

fn refuse(gpa: std.mem.Allocator, root: []const u8, which: u32, world: u32) !void {
    var boot = try only.open(gpa, io, root, 0, world, null);
    defer boot.deinit();
    var cache = boot.takeCache();
    defer cache.deinit();
    var kernels: @import("dsv41_kernels").Kernels = undefined;
    var ctx: @import("cuda").Context = undefined;
    switch (which) {
        0 => try t.expectError(error.UnsupportedCheckpoint, cuda_format.admit(&kernels, &ctx, io, &boot.cfg, 0, world)),
        1 => try t.expectError(error.BadWorld, admission.serving(&boot.cfg, world)),
        2 => try t.expectError(error.UnsupportedPrefillHeads, admission.nativePrefill(&boot.cfg, world)),
        else => unreachable,
    }
    try t.expect(boot.owns_pack and !boot.owns_cache);
}

test "prepared admission: each real pre-transfer refusal releases the arena, including allocation failures" {
    const env = struct {
        extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
        extern "c" fn unsetenv([*:0]const u8) c_int;
    };
    defer _ = env.unsetenv("TF_DSV41_RELEASE_PREVIEW");
    _ = env.setenv("TF_DSV41_RELEASE_PREVIEW", "0", 1);
    for ([_]u32{ 4, 5, 8 }, 0..) |world, which| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(root);
        const config = if (which == 0) @embedFile("fixtures/flash1017-config.json") else @embedFile("fixtures/config.json");
        const cfg = try @import("config.zig").Config.parse(a, config);
        const key = try prepared.keyFor(&cfg, 0, world, &.{0}, false);
        var cache = try fixture.publishConfig(&tmp, root, key, config);
        defer cache.deinit();
        const descriptors = try fixture.descriptorCount();
        try refuse(a, root, @intCast(which), world);
        try t.checkAllAllocationFailures(a, refuse, .{ root, @as(u32, @intCast(which)), world });
        try t.expectEqual(descriptors, try fixture.descriptorCount());
    }
}
