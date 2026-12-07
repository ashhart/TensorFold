//! A family's image header checked before its state payload is loaded or a target state allocated.
const std = @import("std");
const file = @import("rows_file.zig");
const chain = @import("rows_chain.zig");
const Header = @import("rows_store.zig").Image.Header;

pub fn check(dir_fd: c_int, name: chain.Name, at: u32, h: Header) !void {
    var path: [64]u8 = undefined;
    const p = try std.fmt.bufPrintSentinel(&path, "{s}.st", .{chain.hex(name)}, 0);
    var opened = try file.openAt(dir_fd, p.ptr, .state, name);
    defer opened.close();
    if (opened.trailer.at != at) return error.RowsRead;
    var bytes: [file.alignment]u8 align(file.alignment) = undefined;
    try h.check(try file.prefix(&opened, h.bytes, &bytes));
}
