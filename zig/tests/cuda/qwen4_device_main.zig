//! Standalone entry point for the same Qwen4 gate exercised by tf-cuda-test qwen4.
const std = @import("std");
const cuda = @import("cuda");

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 1 and args.len != 3 and args.len != 4) return error.Qwen4DeviceArguments;
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const gpu: @import("check.zig").Gpu = .{ .d = &driver, .ctx = &ctx, .gpa = init.gpa, .io = init.io };
    if (args.len == 3 and std.mem.eql(u8, args[1], "limits")) {
        try @import("contract_limits.zig").fatbins(gpu, args[2], "120,121", "qwen4_gdn");
        return 0;
    }
    if (args.len >= 3) {
        const split = if (std.mem.eql(u8, args[2], "split")) true else if (std.mem.eql(u8, args[2], "resident")) false else return error.Qwen4DeviceArguments;
        try @import("qwen4_released_rotation.zig").run(gpu, args[1], split, if (args.len == 4) args[3] else null);
        return 0;
    }
    @import("qwen4_tests.zig").run(gpu) catch |err| {
        std.debug.print("FAIL qwen4: {t}\n", .{err});
        return 1;
    };
    return 0;
}
