//! Attaches N parallel --tf-shard runs of one test binary to a step; shared_filtered_tests wires the runner.
const std = @import("std");

pub fn attach(b: *std.Build, step: *std.Build.Step, test_exe: *std.Build.Step.Compile, comptime shards: usize) [shards]*std.Build.Step.Run {
    var runs: [shards]*std.Build.Step.Run = undefined;
    inline for (0..shards) |i| {
        const run = b.addRunArtifact(test_exe);
        run.addArg(std.fmt.comptimePrint("--tf-shard={d}/{d}", .{ i, shards }));
        step.dependOn(&run.step);
        runs[i] = run;
    }
    return runs;
}
