//! Write complete runtime libraries, the six-column options manifest and an additive SHA256 sidecar.
const std = @import("std");
const Set = @import("set.zig").Set;

pub fn write(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, set: Set) !void {
    var manifest: std.Io.Writer.Allocating = .init(a);
    defer manifest.deinit();
    var digests: std.Io.Writer.Allocating = .init(a);
    defer digests.deinit();
    for (set.entries.items, 0..) |e, i| {
        const name = try std.fmt.allocPrint(a, "{d}.metal", .{i});
        defer a.free(name);
        try dir.writeFile(io, .{ .sub_path = name, .data = e.text });
        try manifest.writer.print("{s}\t{s}\t{s}\t{t}\t{t}\t{d}\n", .{ name, e.family, e.name, e.options.math_mode, e.options.math_functions, e.options.language });
        var hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(e.text, &hash, .{});
        try digests.writer.print("{s}\t{s}\t{s}\t{s}\n", .{ name, e.family, e.name, std.fmt.bytesToHex(hash, .lower) });
    }
    try dir.writeFile(io, .{ .sub_path = "manifest.tsv", .data = manifest.written() });
    try dir.writeFile(io, .{ .sub_path = "manifest-sha256.tsv", .data = digests.written() });
}
