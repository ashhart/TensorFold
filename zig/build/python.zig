//! The Python a host step runs: `python3`, then `python`, as found when the step runs.
const std = @import("std");
const builtin = @import("builtin");

/// Windows skips PATH's WindowsApps Store aliases, which exit 9009 (49) with no Store Python; other hosts: lazy lookup.
pub fn find(b: *std.Build) std.Build.LazyPath {
    const names: []const []const u8 = &.{ "python3", "python" };
    if (builtin.os.tag != .windows) return b.findProgramLazy(.{ .names = names });
    b.graph.poisonCache(); // the answer depends on PATH and the files in it
    const path = b.graph.environ_map.get("PATH") orelse "";
    for ([_][]const u8{ "python.exe", "python3.exe" }) |name| {
        var dirs = std.mem.tokenizeScalar(u8, path, std.fs.path.delimiter);
        while (dirs.next()) |dir| {
            if (std.ascii.findIgnoreCase(dir, "WindowsApps") != null or !std.fs.path.isAbsolute(dir)) continue;
            const candidate = b.pathJoin(&.{ dir, name });
            std.Io.Dir.cwd().access(b.graph.io, candidate, .{}) catch continue; // findProgram would rejoin it onto PATH
            return .{ .cwd_relative = candidate };
        }
    }
    return b.findProgramLazy(.{ .names = names }); // none outside WindowsApps: the step names the missing program
}
