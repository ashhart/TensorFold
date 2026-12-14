//! Emit exactly the source gate's libraries without acquiring a Metal device.
const std = @import("std");
const inventory = @import("inventory").metal_runtime_sources;
pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const options = try inventory.emit_args.parse(args[1..]);
    const a = init.arena.allocator();
    const set = if (options.os_major) |major|
        try inventory.generateForOs(a, options.units, options.generation, major)
    else
        try inventory.generate(a, options.units, options.generation);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(init.io, options.directory);
    if (options.os_major) |major| try cwd.writeFile(init.io, .{ .sub_path = try std.fs.path.join(a, &.{ options.directory, "metal-version.txt" }), .data = if (major >= 27) "410" else "400" });
    var manifest: std.Io.Writer.Allocating = .init(a);
    for (set.entries.items, 0..) |e, i| {
        const name = try std.fmt.allocPrint(a, "{d}.metal", .{i});
        try cwd.writeFile(init.io, .{ .sub_path = try std.fs.path.join(a, &.{ options.directory, name }), .data = e.text });
        try manifest.writer.print("{s}\t{s}\t{s}\t{t}\t{t}\t{d}\n", .{ name, e.family, e.name, e.options.math_mode, e.options.math_functions, e.options.language });
    }
    try cwd.writeFile(init.io, .{ .sub_path = try std.fs.path.join(a, &.{ options.directory, "manifest.tsv" }), .data = manifest.written() });
}
