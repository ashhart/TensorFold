//! Focused packed-TP gates using the same registration as tf-cuda-test kernel-contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const gates = core.contract.gates;

pub fn main(init: std.process.Init) !u8 {
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const gpu: check.Gpu = .{ .d = &driver, .ctx = &ctx, .gpa = init.gpa, .io = init.io };
    var stream = try cuda.Stream.init(&driver, false);
    defer stream.deinit();
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(init.gpa);
    const group = try @import("contract_tfq3_tp.zig").Group.create(init.gpa, gpu, stream, &kernels);
    defer group.destroy();
    var tally: gates.Tally = .{};
    try gates.runAll(init.gpa, kernels.items, 0x74667133, &tally);
    const problems = try live(gpu, group.module);
    std.debug.print("SUMMARY TFQ3 TP: {d} kernels, {d} pass, {d} fail; {d} controls, {d} red, {d} missed; {d} limit problems\n", .{ tally.kernels, tally.passed, tally.failed, tally.controls, tally.caught, tally.missed, problems });
    return @intFromBool(tally.problems() + problems != 0);
}

fn live(gpu: check.Gpu, module: cuda.Module) !usize {
    const contract = core.contract;
    const sm: u32 = @intCast(try gpu.ctx.capability());
    const target = contract.limits.target(sm) orelse return error.UnrecordedTfq3TpDevice;
    const index = for (contract.limits.sms, 0..) |chip, i| {
        if (chip.sm == sm) break i;
    } else return error.UnrecordedTfq3TpDevice;
    const release = try contract.cubin.releaseFor(gpu.gpa, cuda.kernels.tfq3_moe, sm);
    var problems: usize = 0;
    var checked: usize = 0;
    for (contract.registry.all_cuda) |record| {
        if (!std.mem.startsWith(u8, record.launch.name, "tfq3 tf_tfq3_moe_")) continue;
        const usage = contract.registry.usageFor(record, release)[index];
        if (usage.regs == 0) return error.UnmeasuredTfq3TpCompiler;
        const name = try gpu.gpa.dupeSentinel(u8, record.launch.symbol, 0);
        defer gpu.gpa.free(name);
        const function = try module.function(name);
        const regs: u32 = @intCast(try function.attribute(.num_regs));
        const shared: u32 = @intCast(try function.attribute(.shared_size_bytes));
        const threads: u32 = @intCast(try function.attribute(.max_threads_per_block));
        const matches = regs == usage.regs and shared == usage.static and record.launch.threads <= threads;
        if (!matches) problems += 1;
        var detail: std.ArrayList(u8) = .empty;
        defer detail.deinit(gpu.gpa);
        problems += try contract.limits.cuda(record.launch, usage, target, &detail, gpu.gpa);
        std.debug.print("{s} limits {s}: registers {d}/{d}, shared {d}/{d}, threads {d}/{d}\n", .{ if (matches) "PASS" else "FAIL", name, regs, usage.regs, shared, usage.static, record.launch.threads, threads });
        checked += 1;
    }
    try check.expect(checked == 3, "TFQ3 TP launch coverage: {d}, expected 3", .{checked});
    return problems;
}
