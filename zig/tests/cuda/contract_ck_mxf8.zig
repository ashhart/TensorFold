//! The opt-in Blackwell kernels' registrations: the predicated W4A8 prefill anywhere, the ck_experts six on sm_12x.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const g = core.contract.gates;

pub fn run(gpu: check.Gpu) !void {
    const a = gpu.gpa;
    const cap = try gpu.ctx.capability();
    const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    const pred = try @import("contract_w4a8_pred.zig").Group.create(a, gpu, s, &kernels);
    defer pred.destroy(a);
    var ck: ?cuda.ck.Ck = null;
    defer if (ck) |*q| q.unload();
    var mxk: cuda.w4a8.ck_mxf8.Kernels = .{};
    var dense: ?*@import("contract_ck_mxf8_dense.zig").Group = null;
    defer if (dense) |x| x.destroy(a);
    var grouped: ?*@import("contract_ck_mxf8_grouped.zig").Group = null;
    defer if (grouped) |x| x.destroy(a);
    var swiglu: ?*@import("contract_ck4_swiglu.zig").Group = null;
    defer if (swiglu) |x| x.destroy(a);
    if (cap / 10 == 12) {
        ck = try cuda.ck.Ck.load(gpu.d, cap / 10, sms);
        mxk = cuda.w4a8.ck_mxf8.Kernels.resolve(ck.?.experts_mod, cap / 10, sms);
        dense = try @import("contract_ck_mxf8_dense.zig").Group.create(a, gpu, s, &mxk, &kernels);
        grouped = try @import("contract_ck_mxf8_grouped.zig").Group.create(a, gpu, s, &mxk, &kernels);
        swiglu = try @import("contract_ck4_swiglu.zig").Group.create(a, gpu, s, &ck.?, &mxk, &kernels);
    } else std.debug.print("N/A  ck_experts MXFP8 and NVFP4 SwiGLU prompt kernels: built for sm_120a and sm_121a, this GPU is sm_{d}\n", .{cap});
    var tally: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6d7838, &tally);
    std.debug.print("SUMMARY opt-in MXFP8 and zero-sync W4A8: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{ tally.passed, tally.failed, tally.caught, tally.missed });
    try check.expect(tally.problems() == 0, "opt-in MXFP8 and zero-sync W4A8 contract: {d} problems", .{tally.problems()});
}
