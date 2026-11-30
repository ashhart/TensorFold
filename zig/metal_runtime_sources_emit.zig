//! Emit exactly the source gate's libraries without acquiring a Metal device.
const std = @import("std");
const inventory = @import("inventory").metal_runtime_sources;
pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3 and args.len != 4) return error.ExpectedOutputDirectoryAndTensorUnitsZeroOrOne;
    const units = if (std.mem.eql(u8, args[2], "0")) false else if (std.mem.eql(u8, args[2], "1")) true else return error.InvalidTensorUnits;
    const a = init.arena.allocator();
    const gen: u32 = if (units) 17 else 15;
    const set = if (args.len == 4)
        try inventory.generateForOs(a, units, gen, try std.fmt.parseInt(u32, args[3], 10))
    else
        try inventory.generate(a, units, gen);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(init.io, args[1]);
    if (args.len == 4) try cwd.writeFile(init.io, .{ .sub_path = try std.fs.path.join(a, &.{ args[1], "metal-version.txt" }), .data = if (try std.fmt.parseInt(u32, args[3], 10) >= 27) "410" else "400" });
    var manifest: std.Io.Writer.Allocating = .init(a);
    for (set.entries.items, 0..) |e, i| {
        const name = try std.fmt.allocPrint(a, "{d}.metal", .{i});
        try cwd.writeFile(init.io, .{ .sub_path = try std.fs.path.join(a, &.{ args[1], name }), .data = e.text });
        try manifest.writer.print("{s}\t{s}\t{s}\t{t}\t{t}\n", .{ name, e.family, e.name, e.options.math_mode, e.options.math_functions });
    }
    try cwd.writeFile(init.io, .{ .sub_path = try std.fs.path.join(a, &.{ args[1], "manifest.tsv" }), .data = manifest.written() });
}
