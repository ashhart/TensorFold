//! Owns the Qwen4 prompt-projection contract suites collected by contract_tests.zig.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const q4wide = @import("contract_q4wide.zig");
const dense = @import("contract_q4wide_dense.zig");
const weight_only = @import("contract_weight_only_suite.zig");
const limits = @import("contract_limits.zig");

pub const Registered = struct {
    q4wide: *q4wide.Suite,
    dense: *dense.Suite,

    pub fn init(gpu: check.Gpu, stream: cuda.Stream, router_mod: cuda.Module, baselines: *const weight_only.Suite, kernels: *std.ArrayList(core.contract.gates.Kernel)) !Registered {
        const prompt = try q4wide.Suite.create(gpu, stream, router_mod, try limits.image("q4wide_fp8"), kernels);
        errdefer prompt.destroy();
        const tiled = try dense.Suite.create(gpu, stream, try limits.image("q4wide_dense"), &baselines.kernels, kernels);
        return .{ .q4wide = prompt, .dense = tiled };
    }

    pub fn deinit(self: *Registered) void {
        self.dense.destroy();
        self.q4wide.destroy();
    }
};
