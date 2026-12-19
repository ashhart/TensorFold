//! Small CUDA entry point for Qwen4's paged qualification gate.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

pub fn main(init: std.process.Init) !u8 {
    var driver = try cuda.Driver.open();
    defer driver.close();
    var context = try cuda.Context.init(&driver, 0);
    defer context.deinit();
    const gpu: check.Gpu = .{ .d = &driver, .ctx = &context, .gpa = init.gpa, .io = init.io };
    check.info(gpu) catch |err| {
        std.debug.print("FAIL qwen4-paged device info: {t}\n", .{err});
        return 1;
    };
    @import("qwen4").family.device_fixture.say = .failures;
    @import("qwen4_tests.zig").runPaged(gpu) catch |err| {
        std.debug.print("FAIL qwen4-paged: {t}\n", .{err});
        return 1;
    };
    std.debug.print("PASS qwen4-paged CUDA qualification\n", .{});
    return 0;
}
