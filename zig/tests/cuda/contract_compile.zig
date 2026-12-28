//! Compile both real resource consumers. The synthetic-image build never executes this entry point.
const std = @import("std");
const check = @import("check.zig");
const limits = @import("contract_limits.zig");
export fn tf_compile_contract_consumers(gpu: *const check.Gpu, dir: [*:0]const u8) c_int {
    limits.fatbins(gpu.*, std.mem.span(dir), null, null) catch return 1;
    var coverage: @import("contract_shard.zig").Coverage = .{};
    const problems = limits.live(gpu.*, &.{}, .{}, &coverage) catch return 1;
    return if (problems == 0) 0 else 1;
}

/// Type-check the same owned Gemma MoE fixtures the live runner appends, without executing a CUDA call.
export fn tf_compile_gemma_moe_contracts(gpu: *const check.Gpu, stream: *const @import("cuda").Stream, affine: *const @import("cuda").qlinear.Affine4Kernels, act: *const @import("cuda").act_rows.ActRows, round: *const @import("cuda").tree_round.Kernels) c_int {
    var list: std.ArrayList(@import("core").contract.gates.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const group = @import("contract_gemma_moe.zig").Group.create(gpu.gpa, gpu.*, stream.*, affine, act, round) catch return 1;
    defer group.destroy();
    group.append(gpu.gpa, &list) catch return 1;
    return if (list.items.len == 31) 0 else 1;
}
