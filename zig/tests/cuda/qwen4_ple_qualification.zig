//! Focused runner over the existing Qwen4 device and PLE contract suites.
const std = @import("std");
const cuda = @import("cuda");
const gates = @import("core").contract.gates;
const check = @import("check.zig");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedQwen4QualificationCommand;
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const gpu: check.Gpu = .{ .d = &driver, .ctx = &ctx, .gpa = init.gpa, .io = init.io };
    try check.info(gpu);
    if (std.mem.eql(u8, args[1], "kernel-contract")) return contract(gpu);
    if (std.mem.eql(u8, args[1], "qwen4")) return @import("qwen4_tests.zig").run(gpu);
    return error.ExpectedQwen4QualificationCommand;
}

fn contract(gpu: check.Gpu) !void {
    if (!cuda.kernels.available) return error.BuiltWithoutKernels;
    var image = try cuda.Module.load(gpu.d, cuda.kernels.qwen4_ple);
    defer image.unload();
    for ([_][:0]const u8{ "qwen4_ple_gate", "qwen4_ple_conv", "qwen4_ple_conv_fused" }) |symbol| {
        const f = try image.function(symbol);
        std.debug.print("PLE_RESOURCES sm={d} symbol={s} registers={d} static_shared_bytes={d} local_bytes={d} constant_bytes={d} max_threads={d}\n", .{
            try gpu.ctx.capability(),           symbol,                             try f.attribute(.num_regs),              try f.attribute(.shared_size_bytes),
            try f.attribute(.local_size_bytes), try f.attribute(.const_size_bytes), try f.attribute(.max_threads_per_block),
        });
    }
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    const suite = try @import("contract_qwen4_ple.zig").Suite.create(gpu.gpa, gpu, stream, &kernels);
    defer suite.destroy(gpu.gpa);
    var tally: gates.Tally = .{};
    try gates.runAll(gpu.gpa, kernels.items, 0x6b63, &tally);
    std.debug.print("PLE_CONTRACT kernels={d} passed={d} failed={d} controls={d} caught={d} missed={d} known={d}\n", .{
        tally.kernels, tally.passed, tally.failed, tally.controls, tally.caught, tally.missed, tally.known,
    });
    try check.expect(tally.kernels == 8 and tally.controls == 28 and tally.passed == 8 and tally.caught == 28 and tally.known == 0 and tally.problems() == 0, "Qwen4 PLE: all original/fused outputs and planted controls must qualify", .{});
}
