//! Focused Looped adapter gates 1-4; the full tf-cuda-test kernel-contract remains the release gate.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fixture = @import("contract_looped.zig");
const g = core.contract.gates;

pub fn main(init: std.process.Init) !u8 {
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&driver, false);
    defer stream.deinit();
    var kernels = try cuda.flashnext_looped.Kernels.load(&driver);
    defer kernels.unload();
    const gpu: @import("check.zig").Gpu = .{ .d = &driver, .ctx = &ctx, .gpa = init.gpa, .io = init.io };
    var cases: [fixture.entries.len]fixture.Case = undefined;
    for (&cases, fixture.entries) |*item, entry| item.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .kernels = &kernels, .entry = entry };
    defer for (&cases) |*item| item.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(init.gpa);
    for (&cases) |*item| try list.append(init.gpa, item.kernel());
    var tally: g.Tally = .{};
    try g.runAll(init.gpa, list.items, 0x6c6f6f706564, &tally);
    std.debug.print("Looped focused contract: {d} kernels, {d} passed, {d} failed; {d} controls, {d} caught, {d} missed\n", .{ tally.kernels, tally.passed, tally.failed, tally.controls, tally.caught, tally.missed });
    return if (tally.problems() == 0) 0 else 1;
}
