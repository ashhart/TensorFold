//! Compile the actual CUDA contract and v4 qualification calls; execute neither CUDA nor its shaders.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("cuda/check.zig");
const suite = @import("cuda/contract_exlr8_v4.zig");
const Args = struct { gpu: check.Gpu, stream: cuda.Stream };
export fn tf_exlr8_cuda_contract_compile(raw: *anyopaque) void {
    const args: *Args = @ptrCast(@alignCast(raw));
    var kernels: std.ArrayList(@import("core").contract.gates.Kernel) = .empty;
    defer kernels.deinit(args.gpu.gpa);
    const probes = suite.Suite.create(args.gpu.gpa, args.gpu, args.stream, &kernels) catch return;
    defer probes.destroy();
    @import("cuda/exlr8_tests.zig").run(args.gpu) catch return;
    var tally: @import("core").contract.gates.Tally = .{};
    @import("core").contract.gates.runAll(args.gpu.gpa, kernels.items, 1, &tally) catch return;
}
