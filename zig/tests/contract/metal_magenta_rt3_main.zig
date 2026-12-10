//! Standalone Metal kernel contract runner for Magenta RealTime 3 (gates 1-4 + live Gate 5 launch limits).
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mrt3_k = @import("metal_magenta_rt3.zig");

const g = contract.gates;

pub fn main() !u8 {
    const a = std.heap.page_allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    std.debug.print("magenta-rt3-contract on {s} (applegpu_g{d})\n", .{ device.name(), device.generation() });

    var norm = try mrt3_k.Norm.init(a, device, queue);
    defer norm.deinit();
    var gemv = try mrt3_k.Gemv.init(a, device, queue, false);
    defer gemv.deinit();
    var gemv_ctrl = try mrt3_k.Gemv.init(a, device, queue, true);
    defer gemv_ctrl.deinit();

    const kernels = [_]g.Kernel{ norm.kernel(), gemv.kernel(), gemv_ctrl.kernel() };
    var tally = g.Tally{};
    try g.runAll(a, &kernels, 0x6b63, &tally);

    // Live Gate 5 check: compile every registered magenta_rt3 launch and verify threadgroup budget on device.
    var limits_ok: usize = 0;
    var limits_bad: usize = 0;
    for (contract.registry.metal) |launch| {
        if (!std.mem.startsWith(u8, launch.name, "magenta_rt3 ")) continue;
        const src = try mrt3_k.source(a, launch.name);
        defer a.free(src);
        var it = std.mem.tokenizeScalar(u8, launch.name, ' ');
        _ = it.next();
        _ = it.next();
        const fn_name = it.next() orelse return error.BadLaunchName;
        var opts = mtl.CompileOptions.mlx();
        opts.math_functions = .precise;
        const lib = try mtl.Library.fromSource(device, src, opts);
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, fn_name, false);
        defer pipe.deinit();
        const max_tg = pipe.maxThreads();
        if (launch.threads > max_tg) {
            std.debug.print("FAIL limit {s}: requests {d} threads, device allows {d}\n", .{ launch.name, launch.threads, max_tg });
            limits_bad += 1;
        } else {
            limits_ok += 1;
        }
    }

    std.debug.print(
        "SUMMARY magenta_rt3: {d} kernels ({d} passed, {d} failed, {d} known), {d} controls ({d} caught, {d} missed), {d} live limits ({d} ok, {d} bad)\n",
        .{
            tally.kernels,
            tally.passed,
            tally.failed,
            tally.known,
            tally.controls,
            tally.caught,
            tally.missed,
            limits_ok + limits_bad,
            limits_ok,
            limits_bad,
        },
    );
    return if (tally.failed == 0 and tally.missed == 0 and limits_bad == 0) 0 else 1;
}
