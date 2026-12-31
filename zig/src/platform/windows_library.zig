//! Windows DLL names and fully resolved paths use separate loader entry points.
const std = @import("std");
pub const Error = error{ FileNotFound, NameTooLong, InvalidWtf8 };
pub fn open(comptime Api: type, path: []const u8) Error!Api.Handle {
    Api.withoutWorkingDirectory();
    var buf: [1024:0]u16 = undefined;
    const need = std.unicode.calcWtf16LeLen(path) catch return error.InvalidWtf8;
    if (need >= buf.len) return error.NameTooLong;
    const n = std.unicode.wtf8ToWtf16Le(buf[0 .. buf.len - 1], path) catch return error.InvalidWtf8;
    buf[n] = 0;
    const has_drive = path.len >= 2 and std.ascii.isAlphabetic(path[0]) and path[1] == ':';
    if (has_drive or std.mem.indexOfAny(u8, path, "/\\") != null) {
        for (buf[0..n]) |*ch| if (ch.* == '/') {
            ch.* = '\\';
        };
        var full: [1024:0]u16 = undefined;
        const count = Api.fullPath(buf[0..n :0], &full);
        if (count == 0) return error.FileNotFound;
        if (count >= full.len) return error.NameTooLong;
        full[count] = 0;
        return Api.loadAbsolute(full[0..count :0]) orelse error.FileNotFound;
    }
    return Api.load(buf[0..n :0]) orelse error.FileNotFound;
}
