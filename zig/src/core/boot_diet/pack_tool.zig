//! pack-image PLAIN OUT: the build's packer; an empty file (a build without Metal's compiler) stays empty.
const std = @import("std");
const image = @import("image.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedPlainAndOut;
    const cwd = std.Io.Dir.cwd();
    const plain = try cwd.readFileAlloc(init.io, args[1], a, .unlimited);
    const bytes = if (plain.len == 0) plain else try image.pack(a, plain);
    try cwd.writeFile(init.io, .{ .sub_path = args[2], .data = bytes });
}
