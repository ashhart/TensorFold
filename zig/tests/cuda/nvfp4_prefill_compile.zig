//! Emit the real optional contract's hooks and registration bodies with a caller-supplied prompt module.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const v2 = @import("contract_nvfp4_prefill.zig");
export fn tf_compile_nvfp4_prefill(gpu: *const check.Gpu, stream: *const cuda.Stream, prompt: *const cuda.nvfp4.Prompt) c_int {
    var regs = v2.Registrations.init(gpu.*, stream.*, prompt) catch return 1;
    defer regs.deinit();
    var list: std.ArrayList(core.contract.gates.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    regs.append(gpu.gpa, &list) catch return 1;
    var tally: core.contract.gates.Tally = .{};
    core.contract.gates.runAll(gpu.gpa, list.items, 0x514e5632, &tally) catch return 1;
    return if (tally.problems() == 0) 0 else 1;
}
