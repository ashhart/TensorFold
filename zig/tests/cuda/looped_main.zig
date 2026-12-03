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
    if (std.c.getenv("TF_LOOPED_ADAPTER_DIR")) |path| {
        var runtime = try @import("looped_runtime").Runtime.load(init.gpa, init.io, &driver, std.mem.span(path), 0);
        defer runtime.deinit();
        if (runtime.validated.loops != 2 or runtime.loop_id == 0 or runtime.admissionBytes() != runtime.validated.metadata.file_size - runtime.validated.metadata.data) return error.TestFailed;
        const first = try runtime.tensor("workspace_entry.norm_s.weight");
        const mixer = try runtime.tensor("core_steps.0.mixer.norm.weight");
        if (first < runtime.raw.ptr or mixer < runtime.raw.ptr or first + 4 * 10240 > runtime.raw.ptr + runtime.raw.len or mixer + 4 * 10240 > runtime.raw.ptr + runtime.raw.len) return error.TestFailed;
        if (runtime.tensor("not_an_adapter_tensor")) |_| {
            return error.TestFailed;
        } else |err| {
            if (err != error.MissingAdapterTensor) return err;
        }
        std.debug.print("PASS real Looped residency: {d} bytes, {d} tensors, T={d}, loop_id={x}, stable bounded tensor pointers\n", .{ runtime.admissionBytes(), runtime.validated.metadata.names.count(), runtime.validated.loops, runtime.loop_id });
    }
    return if (tally.problems() == 0) 0 else 1;
}
