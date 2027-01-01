//! Host test steps for small CUDA families (Spark 2.5, Liquid, dots.mocr, Nemotron Decision) and dense engine.
const std = @import("std");

pub fn steps(b: *std.Build, host: std.Build.ResolvedTarget, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, api: *std.Build.Module, all: *std.Build.Step) void {
    @import("spark25.zig").host(b, @import("spark25.zig").module(b, host, .debug, cuda, core, lanes), all);
    @import("lfm2_moe_cuda.zig").host(b, @import("lfm2_moe_cuda.zig").module(b, host, .debug, cuda, core, lanes, api), all);
    @import("lfm3_cuda.zig").host(b, @import("lfm3_cuda.zig").module(b, host, .debug, cuda, core, lanes), all);
    @import("liquid_cuda.zig").host(b, @import("liquid_cuda.zig").module(b, host, .debug, cuda, core, lanes), all);
    const dense = @import("cuda_dense.zig").module(b, host, .debug, cuda, core, lanes, @import("cuda_dense.zig").dflashShared(b, host, .debug, core));
    @import("cuda_dense.zig").host(b, dense, all);
    @import("nanbeige43_cuda.zig").host(b, @import("nanbeige43_cuda.zig").module(b, host, .debug, cuda, core, lanes, dense), all);
    @import("dots_mocr_cuda.zig").host(b, @import("dots_mocr_cuda.zig").module(b, host, .debug, cuda, core, lanes, dense), all);
    const nd = @import("cuda_engines.zig").nemotronDecisionModule(b, host, .debug, cuda, core);
    const nd_run = b.addRunArtifact(b.addTest(.{ .root_module = nd }));
    b.step("test-nemotron-decision-host", "Nemotron Decision on CUDA: config refusals, rotary frequencies, segments (no GPU)").dependOn(&nd_run.step);
    all.dependOn(&nd_run.step);
}
