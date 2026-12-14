const std = @import("std");
const policy = @import("../platform/drafter_math.zig");
pub fn source(a: std.mem.Allocator, io: std.Io, name: []const u8, depth: usize) anyerror!bool {
    if (depth > 16) return error.IncludeDepth;
    const text = try std.Io.Dir.cwd().readFileAlloc(io, name, a, .limited(4 << 20));
    defer a.free(text);
    if (policy.relevant(std.fs.path.basename(name), text)) return true;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t");
        if (!std.mem.startsWith(u8, trimmed, "#include")) continue;
        const begin = (std.mem.indexOfScalar(u8, trimmed, '"') orelse continue) + 1;
        const end = std.mem.indexOfScalarPos(u8, trimmed, begin, '"') orelse continue;
        const child = try std.fs.path.join(a, &.{ std.fs.path.dirname(name).?, trimmed[begin..end] });
        defer a.free(child);
        const found = source(a, io, child, depth + 1) catch |err| switch (err) {
            error.FileNotFound => blk: {
                if (depth == 16 or std.fs.path.isAbsolute(trimmed[begin..end])) break :blk false;
                const root = try std.fs.path.join(a, &.{ "zig/kernels/cuda", trimmed[begin..end] });
                defer a.free(root);
                break :blk source(a, io, root, depth + 1) catch |next| switch (next) {
                    error.FileNotFound => false,
                    else => return next,
                };
            },
            else => return err,
        };
        if (found) return true;
    }
    return false;
}
