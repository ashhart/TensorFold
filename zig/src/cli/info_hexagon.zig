//! Host-side inspection of the Gemma 4 E4B checkpoint admitted for Hexagon.
const std = @import("std");
const Checkpoint = @import("gemma_gguf").Checkpoint;

pub fn run(a: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, path: []const u8) !u8 {
    const opened = Checkpoint.open(a, io, path, err) catch |problem| {
        try err.print("Hexagon inspection refused ({s}): could not read a valid GGUF\n", .{@errorName(problem)});
        return 2;
    };
    var model = opened orelse return 2;
    defer model.close(io);
    try out.writeAll(
        "Hexagon inspection: accepted Gemma 4 E4B IT Q4_0 text layout (GGUF)\n" ++
            "Device execution: unverified\n",
    );
    return 0;
}

test "Hexagon info reports a missing checkpoint directory member" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var out = std.Io.Writer.fixed(&.{});
    var err_buf: [256]u8 = undefined;
    var err = std.Io.Writer.fixed(&err_buf);
    try std.testing.expectEqual(@as(u8, 2), try run(a, io, &out, &err, dir));
    try std.testing.expectEqualStrings("Hexagon inspection refused (FileNotFound): could not read a valid GGUF\n", err.buffered());
}
