const std = @import("std");

pub fn targets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    strip: bool,
    runner_exe: *std.Build.Step.Compile,
) void {
    @import("glm_shared_starts.zig").targets(b, runner_exe);
    @import("lfm2_host_offload.zig").steps(b, target, optimize, cuda, core, strip);
}
