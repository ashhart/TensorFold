//! CUDA lifecycle stream cap checks over the family adapters, wired under native.
const std = @import("std");
const options_mod = @import("cuda_options.zig");

test "CUDA lifecycle: adapters cap automatic requests and name explicit overflow before loading" {
    inline for (.{ @import("dory").native, @import("hy4_flash_fp8").native, @import("inkling2").native }, .{ 8, 32, 16 }) |F, limit| {
        var options: F.Options = .{ .context = 4096, .drafts = false };
        var why: []const u8 = "";
        try std.testing.expect(options_mod.set(F, .{ .dir = "", .model_type = F.model_type, .lanes = 64 }, &options, &why));
        try std.testing.expectEqual(@as(u32, limit), try F.requestedLanes(64, false));
        try std.testing.expect(options_mod.set(F, .{ .dir = "", .model_type = F.model_type, .lanes = limit, .lanes_fixed = true }, &options, &why));
        try std.testing.expect(!options_mod.set(F, .{ .dir = "", .model_type = F.model_type, .lanes = limit + 1, .lanes_fixed = true }, &options, &why));
        try std.testing.expect(std.mem.indexOf(u8, why, "--parallel") != null);
        try std.testing.expect(std.mem.indexOf(u8, why, std.fmt.comptimePrint("{d}", .{limit})) != null);
    }
}

test "CUDA lifecycle: weight sizing leaves no checkpoint scratch in the caller's arena" {
    const Family = struct {
        pub fn tensorWeightBytes(a: std.mem.Allocator, _: std.Io, _: []const u8, _: bool) !u64 {
            const header = try a.alloc(u8, 4096);
            defer a.free(header);
            return header.len;
        }
    };
    var process = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer process.deinit();
    var problem: []const u8 = "";
    const open: @import("engine_api").Open = .{ .dir = "d", .model_type = "test" };
    const before = process.queryCapacity();
    const bytes = try @import("cuda_family_memory.zig").weights(Family, process.allocator(), std.testing.io, open, &problem, .{});
    try std.testing.expectEqual(@as(?u64, 4096), bytes);
    try std.testing.expectEqual(before, process.queryCapacity());
}
