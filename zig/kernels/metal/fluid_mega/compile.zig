//! Forces analysis of the pipeline bank over the real Metal runtime; the build compiles this and never runs it.
const std = @import("std");
const metal = @import("metal");
const plan = @import("variant.zig");
const Bank = @import("pipeline.zig").Bank(metal);

export fn tf_fluid_mega_bank_body(raw: *anyopaque) c_int {
    var bank = Bank.init(std.heap.page_allocator, .{ .id = @ptrCast(raw) }) catch return 1;
    defer bank.deinit();
    const enc: metal.ComputeEncoder = .{ .id = @ptrCast(raw) };
    const shape: plan.Shape = .{ .k = 64, .n = 4, .rows = 1 };
    bank.encode(enc, .{ .quant = .affine4, .group = 64 }, shape, .initFill(null)) catch return 2;
    return 0;
}
