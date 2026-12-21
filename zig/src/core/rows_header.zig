//! A family's image header checked before its state payload is loaded or a target state allocated.
const std = @import("std");
const file = @import("rows_file.zig");
const chain = @import("rows_chain.zig");
const compress_io = @import("rows_compress_io.zig");
const Header = @import("rows_store.zig").Image.Header;

pub fn check(dir: []const u8, name: chain.Name, at: u32, h: Header) !void {
    var path: [1200]u8 = undefined;
    const p = try file.path(&path, dir, &chain.hex(name), ".st", false);
    var opened = try file.open(p, .state, name);
    defer opened.close();
    if (opened.trailer.at != at) return error.RowsRead;
    var bytes: [file.alignment]u8 align(file.alignment) = undefined;
    if ((opened.trailer.flags & file.flag_compressed) != 0) {
        if (h.bytes == 0 or h.bytes > bytes.len) return error.RowsRead;
        try compress_io.readPrefix(&opened, bytes[0..h.bytes]);
        try h.check(bytes[0..h.bytes]);
        return;
    }
    try h.check(try file.prefix(&opened, h.bytes, &bytes));
}
