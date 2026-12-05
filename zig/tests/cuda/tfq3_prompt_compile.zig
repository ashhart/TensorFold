//! Compile every TFQ3 device-contract hook and its real launchers without executing a GPU call.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Group = @import("contract_tfq3_prompt.zig").Group;

export fn tfq3PromptContractCompile(gpu: *const check.Gpu, stream: *const cuda.Stream) i32 {
    const a = std.heap.page_allocator;
    var kernels: std.ArrayList(core.contract.gates.Kernel) = .empty;
    defer kernels.deinit(a);
    const group = Group.create(a, gpu.*, stream.*, &kernels) catch return 1;
    defer group.destroy();
    var tally: core.contract.gates.Tally = .{};
    core.contract.gates.runAll(a, kernels.items, 0x6b63, &tally) catch return 1;
    return if (tally.problems() == 0) 0 else 1;
}
