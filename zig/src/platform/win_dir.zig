//! Native Windows directory handles used directly as the root of relative filesystem operations.
const std = @import("std");
const c = @import("win_c.zig");

pub const HANDLE = *anyopaque;
const FILETIME = extern struct { low: u32, high: u32 };
const FileInfo = extern struct {
    attributes: u32,
    created: FILETIME,
    accessed: FILETIME,
    written: FILETIME,
    volume: u32,
    size_high: u32,
    size_low: u32,
    links: u32,
    index_high: u32,
    index_low: u32,
};
const UnicodeString = extern struct { len: u16, capacity: u16, text: [*]const u16 };
const ObjectAttributes = extern struct {
    len: u32,
    root: ?HANDLE,
    name: *UnicodeString,
    attributes: u32,
    security: ?*anyopaque,
    qos: ?*anyopaque,
};
const IoStatus = extern struct { status: i32, info: usize };
const NetworkInfo = extern struct {
    created: i64,
    accessed: i64,
    written: i64,
    changed: i64,
    allocation: i64,
    size: i64,
    attributes: u32,
    padding: u32,
};
const RenameInfo = extern struct {
    flags: u32,
    root: ?HANDLE,
    name_len: u32,
    name: [4096]u16,
};
const Disposition = extern struct { flags: u32 };
const Entry = extern struct {
    next: u32,
    index: u32,
    created: i64,
    accessed: i64,
    written: i64,
    changed: i64,
    size: i64,
    allocation: i64,
    attributes: u32,
    name_len: u32,
    name: [1]u16,
};

extern "kernel32" fn CreateFileW(name: [*:0]const u16, access: u32, share: u32, security: ?*anyopaque, disposition: u32, flags: u32, template: ?HANDLE) callconv(.winapi) isize;
extern "kernel32" fn GetFileInformationByHandle(h: HANDLE, info: *FileInfo) callconv(.winapi) c_int;
extern "kernel32" fn CloseHandle(h: HANDLE) callconv(.winapi) c_int;
extern "ntdll" fn NtCreateFile(handle: *?HANDLE, access: u32, attributes: *ObjectAttributes, status: *IoStatus, allocation: ?*const i64, file_attributes: u32, share: u32, disposition: u32, options: u32, ea: ?*anyopaque, ea_len: u32) callconv(.winapi) i32;
extern "ntdll" fn NtQueryFullAttributesFile(attributes: *ObjectAttributes, info: *NetworkInfo) callconv(.winapi) i32;
extern "ntdll" fn NtSetInformationFile(handle: HANDLE, status: *IoStatus, info: *const anyopaque, len: u32, class: u32) callconv(.winapi) i32;
extern "ntdll" fn NtQueryDirectoryFile(handle: HANDLE, event: ?HANDLE, apc: ?*anyopaque, context: ?*anyopaque, status: *IoStatus, info: *anyopaque, len: u32, class: u32, single: u8, name: ?*UnicodeString, restart: u8) callconv(.winapi) i32;
extern "ntdll" fn RtlNtStatusToDosError(status: i32) callconv(.winapi) u32;

pub fn systemError(code: u32) c.E {
    return switch (code) {
        2, 3, 15, 123, 161 => .NOENT,
        5, 32, 33 => .ACCES,
        80, 183 => .EXIST,
        112 => .NOSPC,
        6 => .BADF,
        145 => .NOTEMPTY,
        267 => .NOTDIR,
        87 => .INVAL,
        else => .IO,
    };
}

fn failed(status: i32) c_int {
    return c.fail(systemError(RtlNtStatusToDosError(status)));
}

fn attributes(root: ?HANDLE, units: []const u16, object: *ObjectAttributes, name: *UnicodeString) void {
    name.* = .{ .len = @intCast(units.len * 2), .capacity = @intCast(units.len * 2), .text = units.ptr };
    object.* = .{ .len = @sizeOf(ObjectAttributes), .root = root, .name = name, .attributes = 0x40, .security = null, .qos = null };
}

fn wideName(buf: *[4096:0]u16, path: [*:0]const u8) ?[]const u16 {
    const bytes = std.mem.span(path);
    if (bytes.len == 0) {
        _ = c.fail(.NOENT);
        return null;
    }
    const n = std.unicode.wtf8ToWtf16Le(buf[0 .. buf.len - 1], bytes) catch {
        _ = c.fail(.NAMETOOLONG);
        return null;
    };
    const normalized = std.os.windows.normalizePath(u16, buf[0..n]) catch {
        _ = c.fail(.INVAL);
        return null;
    };
    buf[normalized] = 0;
    return buf[0..normalized];
}

fn closeFailed(handle: HANDLE, cause: c.E) void {
    _ = CloseHandle(handle);
    _ = c.fail(cause);
}

/// Open the directory itself, with delete sharing so relative handles survive a move.
pub fn open(path: [*:0]const u16, nofollow: bool) ?HANDLE {
    const reparse: u32 = if (nofollow) 0x0020_0000 else 0;
    const raw = CreateFileW(path, 0x8000_0000, 0x7, null, 3, 0x0200_0000 | reparse, null);
    if (raw == -1) {
        _ = c.fail(c.lastError());
        return null;
    }
    const handle: HANDLE = @ptrFromInt(@as(usize, @bitCast(raw)));
    if (!inspect(handle, nofollow, true)) return null;
    return handle;
}

fn inspect(handle: HANDLE, nofollow: bool, directory: bool) bool {
    var info: FileInfo = undefined;
    if (GetFileInformationByHandle(handle, &info) == 0) {
        const cause = c.lastError();
        _ = CloseHandle(handle);
        _ = c.fail(cause);
        return false;
    }
    if (nofollow and info.attributes & 0x400 != 0) {
        closeFailed(handle, .LOOP);
        return false;
    }
    if (directory and info.attributes & 0x10 == 0) {
        closeFailed(handle, .NOTDIR);
        return false;
    }
    return true;
}

/// Open `path` beneath `root`; no pathname is rescued from a former directory location.
pub fn openAt(root: HANDLE, path: [*:0]const u8, flags: c.O, is_dir: *bool, file_attributes: u32) isize {
    var buf: [4096:0]u16 = undefined;
    const units = wideName(&buf, path) orelse return -1;
    return openObject(root, units, flags, is_dir, file_attributes);
}

/// Open an absolute NT path after the caller's normal Win32 and virtual-path translation.
pub fn openPath(path: [:0]const u16, flags: c.O, is_dir: *bool, file_attributes: u32) isize {
    return openObject(null, path, flags, is_dir, file_attributes);
}

fn openObject(root: ?HANDLE, units: []const u16, flags: c.O, is_dir: *bool, file_attributes: u32) isize {
    var name: UnicodeString = undefined;
    var object: ObjectAttributes = undefined;
    // Windows reopens the root itself through an empty relative name, not the POSIX spelling ".".
    const self = root != null and units.len == 0;
    const relative = units;
    attributes(root, relative, &object, &name);
    if (flags.NOFOLLOW) {
        var network: NetworkInfo = undefined;
        if (NtQueryFullAttributesFile(&object, &network) == 0 and network.attributes & 0x400 != 0)
            return c.fail(if (flags.CREAT and flags.EXCL) .EXIST else .LOOP);
    }
    const rights: u32 = (switch (flags.ACCMODE) {
        .RDONLY => @as(u32, 0x8000_0000),
        .WRONLY => @as(u32, 0x4000_0000),
        .RDWR => @as(u32, 0xC000_0000),
    }) | 0x0010_0080; // SYNCHRONIZE | FILE_READ_ATTRIBUTES for the post-open metadata check
    const exclusive = flags.CREAT and flags.EXCL;
    const disposition: u32 = if (exclusive) 2 else if (flags.CREAT and flags.TRUNC) 5 else if (flags.CREAT) 3 else if (flags.TRUNC) 4 else 1;
    var options: u32 = 0x20;
    options |= if (flags.DIRECTORY) 1 else if (flags.CREAT) 0x40 else 0;
    // FILE_CREATE already refuses every existing name; reparse inspection is valid only on an open.
    if (flags.NOFOLLOW and !exclusive) options |= 0x0020_0000;
    if (flags.DIRECT) options |= 0x8;
    if (self) options |= 0x4000;
    var handle: ?HANDLE = null;
    var status: IoStatus = undefined;
    const rc = NtCreateFile(&handle, rights, &object, &status, null, file_attributes, 0x7, disposition, options, null, 0);
    if (rc < 0) return failed(rc);
    const h = handle.?;
    var info: FileInfo = undefined;
    if (GetFileInformationByHandle(h, &info) == 0) {
        const cause = c.lastError();
        _ = CloseHandle(h);
        _ = c.fail(cause);
        return -1;
    }
    if (flags.NOFOLLOW and info.attributes & 0x400 != 0) {
        closeFailed(h, if (flags.CREAT and flags.EXCL) .EXIST else .LOOP);
        return -1;
    }
    is_dir.* = info.attributes & 0x10 != 0;
    if (flags.DIRECTORY and !is_dir.*) {
        closeFailed(h, .NOTDIR);
        return -1;
    }
    if (is_dir.* and !flags.DIRECTORY and flags.ACCMODE != .RDONLY) {
        closeFailed(h, .ACCES);
        return -1;
    }
    return @bitCast(@intFromPtr(h));
}

pub fn mkdirAt(root: HANDLE, path: [*:0]const u8) c_int {
    var buf: [4096:0]u16 = undefined;
    const units = wideName(&buf, path) orelse return -1;
    var name: UnicodeString = undefined;
    var object: ObjectAttributes = undefined;
    attributes(root, units, &object, &name);
    var handle: ?HANDLE = null;
    var status: IoStatus = undefined;
    const rc = NtCreateFile(&handle, 0x4010_0000, &object, &status, null, 0x80, 0x7, 2, 0x21, null, 0);
    if (rc < 0) return failed(rc);
    _ = CloseHandle(handle.?);
    return 0;
}

fn removable(root: HANDLE, path: [*:0]const u8, handle: *HANDLE, name_buf: *[4096:0]u16, access: u32) c_int {
    const units = wideName(name_buf, path) orelse return -1;
    var name: UnicodeString = undefined;
    var object: ObjectAttributes = undefined;
    attributes(root, units, &object, &name);
    var opened: ?HANDLE = null;
    var status: IoStatus = undefined;
    const rc = NtCreateFile(&opened, access, &object, &status, null, 0x80, 0x7, 1, 0x0020_0020, null, 0);
    if (rc < 0) return failed(rc);
    handle.* = opened.?;
    return 0;
}

const NativeMutation = struct {
    fn open(root: HANDLE, path: [*:0]const u8, handle: *HANDLE, name_buf: *[4096:0]u16, access: u32) c_int {
        return removable(root, path, handle, name_buf, access);
    }

    fn name(buf: *[4096:0]u16, path: [*:0]const u8) ?[]const u16 {
        return wideName(buf, path);
    }

    fn attributes(handle: HANDLE, out: *u32) c_int {
        var info: FileInfo = undefined;
        if (GetFileInformationByHandle(handle, &info) == 0) {
            const cause = c.lastError();
            _ = CloseHandle(handle);
            _ = c.fail(cause);
            return -1;
        }
        out.* = info.attributes;
        return 0;
    }

    fn set(handle: HANDLE, status: *IoStatus, info: *const anyopaque, len: u32, class: u32) i32 {
        return NtSetInformationFile(handle, status, info, len, class);
    }

    fn close(handle: HANDLE) void {
        _ = CloseHandle(handle);
    }

    fn typeError(handle: HANDLE, cause: c.E) void {
        closeFailed(handle, cause);
    }

    fn failedStatus(status: i32) c_int {
        return failed(status);
    }
};

fn classUnsupported(status: i32) bool {
    return switch (status) {
        @as(i32, @bitCast(@as(u32, 0xc000_0003))), // STATUS_INVALID_INFO_CLASS
        @as(i32, @bitCast(@as(u32, 0xc000_000d))), // STATUS_INVALID_PARAMETER
        @as(i32, @bitCast(@as(u32, 0xc000_00bb))), // STATUS_NOT_SUPPORTED
        => true,
        else => false,
    };
}

pub fn unlinkAt(root: HANDLE, path: [*:0]const u8, removedir: bool) c_int {
    return unlinkAtWith(NativeMutation, root, path, removedir);
}

fn unlinkAtWith(comptime Api: type, root: HANDLE, path: [*:0]const u8, removedir: bool) c_int {
    var buf: [4096:0]u16 = undefined;
    var handle: HANDLE = undefined;
    // DELETE | SYNCHRONIZE | FILE_READ_ATTRIBUTES
    if (Api.open(root, path, &handle, &buf, 0x0011_0080) != 0) return -1;
    var attributes_: u32 = undefined;
    if (Api.attributes(handle, &attributes_) != 0) return -1;
    const reparse = attributes_ & 0x400 != 0;
    const is_dir = attributes_ & 0x10 != 0;
    if (reparse and removedir) {
        Api.typeError(handle, .NOTDIR);
        return -1;
    }
    if (!reparse and removedir != is_dir) {
        Api.typeError(handle, if (removedir) .NOTDIR else .ISDIR);
        return -1;
    }
    var status: IoStatus = undefined;
    const disposition: Disposition = .{ .flags = 0x3 }; // DELETE | POSIX_SEMANTICS
    // Class 64 is FileDispositionInformationEx, which applies DELETE with POSIX semantics.
    var rc = Api.set(handle, &status, &disposition, @sizeOf(Disposition), 64);
    if (classUnsupported(rc)) {
        const legacy: u8 = 1; // FILE_DISPOSITION_INFORMATION.DeleteFile (BOOLEAN)
        rc = Api.set(handle, &status, &legacy, @sizeOf(@TypeOf(legacy)), 13);
    }
    Api.close(handle);
    return if (rc < 0) Api.failedStatus(rc) else 0;
}

pub fn renameAt(old_root: HANDLE, old: [*:0]const u8, new_root: HANDLE, new: [*:0]const u8) c_int {
    return renameAtWith(NativeMutation, old_root, old, new_root, new);
}

fn renameAtWith(comptime Api: type, old_root: HANDLE, old: [*:0]const u8, new_root: HANDLE, new: [*:0]const u8) c_int {
    var old_buf: [4096:0]u16 = undefined;
    var handle: HANDLE = undefined;
    // GENERIC_WRITE | DELETE | SYNCHRONIZE
    if (Api.open(old_root, old, &handle, &old_buf, 0x4011_0000) != 0) return -1;
    defer Api.close(handle);
    var buf: [4096:0]u16 = undefined;
    const units = Api.name(&buf, new) orelse return -1;
    var info: RenameInfo = undefined;
    info.flags = 0x3; // REPLACE_IF_EXISTS | POSIX_SEMANTICS
    info.root = new_root;
    info.name_len = @intCast(units.len * 2);
    @memcpy(info.name[0..units.len], units);
    var status: IoStatus = undefined;
    const len: u32 = @intCast(@max(@offsetOf(RenameInfo, "name") + units.len * 2, 24));
    var rc = Api.set(handle, &status, &info, len, 65); // FileRenameInformationEx
    if (classUnsupported(rc)) {
        // FILE_RENAME_INFORMATION has the same following fields, but starts with BOOLEAN ReplaceIfExists.
        info.flags = 1;
        rc = Api.set(handle, &status, &info, len, 10);
    }
    return if (rc < 0) Api.failedStatus(rc) else 0;
}

pub const Stream = struct {
    root: ?HANDLE = null,
    offset: usize = 0,
    length: usize = 0,
    restart: bool = true,
    buffer: [16384]u8 align(8) = undefined,
};

/// One native directory entry, or zero at the end of the stream.
pub fn next(stream: *Stream, name: []u8, kind: *u8) c_int {
    while (true) {
        if (stream.offset < stream.length) {
            const entry: *align(1) const Entry = @ptrCast(stream.buffer[stream.offset..].ptr);
            if (stream.offset + @offsetOf(Entry, "name") > stream.length or entry.next % 8 != 0) return c.fail(.IO);
            const bytes: usize = entry.name_len;
            const start = stream.offset + @offsetOf(Entry, "name");
            if (bytes % 2 != 0 or start + bytes > stream.length) return c.fail(.IO);
            const units: [*]const u16 = @ptrCast(@alignCast(&entry.name));
            const n = std.unicode.wtf16LeToWtf8(name, units[0 .. bytes / 2]);
            kind.* = if (entry.attributes & 0x400 != 0) c.DT.LNK else if (entry.attributes & 0x10 != 0) c.DT.DIR else c.DT.REG;
            stream.offset = if (entry.next == 0) stream.length else stream.offset + entry.next;
            return @intCast(n);
        }
        if (!stream.restart and stream.length == 0) return 0;
        var status: IoStatus = undefined;
        const rc = NtQueryDirectoryFile(stream.root.?, null, null, null, &status, &stream.buffer, stream.buffer.len, 1, 0, null, @intFromBool(stream.restart));
        stream.restart = false;
        stream.offset = 0;
        stream.length = 0;
        if (rc == @as(i32, @bitCast(@as(u32, 0x8000_0006)))) return 0; // STATUS_NO_MORE_FILES
        if (rc < 0) return failed(rc);
        stream.length = status.info;
        if (stream.length == 0) return 0;
    }
}

const FakeMutation = struct {
    var attributes_: u32 = 0;
    var primary: i32 = 0;
    var fallback: i32 = 0;
    var present = true;
    var destination = false;
    var peer_present = true;
    var deleted = false;
    var renamed = false;
    var closed: usize = 0;
    var calls: usize = 0;
    var classes: [2]u32 = @splat(0);
    var lengths: [2]u32 = @splat(0);
    var access: u32 = 0;
    var leaf: []const u8 = "";
    var cause: ?c.E = null;
    var failed_status: ?i32 = null;

    fn reset() void {
        attributes_ = 0;
        primary = 0;
        fallback = 0;
        present = true;
        destination = false;
        peer_present = true;
        deleted = false;
        renamed = false;
        closed = 0;
        calls = 0;
        classes = @splat(0);
        lengths = @splat(0);
        access = 0;
        leaf = "";
        cause = null;
        failed_status = null;
    }

    fn open(root: HANDLE, path: [*:0]const u8, handle: *HANDLE, name_buf: *[4096:0]u16, access_: u32) c_int {
        _ = root;
        _ = name_buf;
        access = access_;
        leaf = std.mem.span(path);
        handle.* = @ptrFromInt(0x100);
        return 0;
    }

    fn name(buf: *[4096:0]u16, path: [*:0]const u8) ?[]const u16 {
        const bytes = std.mem.span(path);
        for (bytes, 0..) |ch, i| buf[i] = ch;
        buf[bytes.len] = 0;
        return buf[0..bytes.len];
    }

    fn attributes(handle: HANDLE, out: *u32) c_int {
        _ = handle;
        out.* = attributes_;
        return 0;
    }

    fn set(handle: HANDLE, status: *IoStatus, info: *const anyopaque, len: u32, class: u32) i32 {
        _ = handle;
        _ = status;
        _ = info;
        classes[calls] = class;
        lengths[calls] = len;
        calls += 1;
        const rc = if (class == 64 or class == 65) primary else fallback;
        if (rc == 0) switch (class) {
            64, 13 => {
                deleted = true;
                present = false;
            },
            65, 10 => {
                renamed = true;
                present = false;
                destination = true;
            },
            else => unreachable,
        };
        return rc;
    }

    fn close(handle: HANDLE) void {
        _ = handle;
        closed += 1;
    }

    fn typeError(handle: HANDLE, cause_: c.E) void {
        cause = cause_;
        FakeMutation.close(handle);
    }

    fn failedStatus(status: i32) c_int {
        failed_status = status;
        return -1;
    }
};

fn fakeRoot() HANDLE {
    return @ptrFromInt(0x40);
}

const unsupported_class: i32 = @bitCast(@as(u32, 0xc000_0003));
const invalid_parameter_status: i32 = @bitCast(@as(u32, 0xc000_000d)); // FAT32 lacks the extended classes
const not_supported_status: i32 = @bitCast(@as(u32, 0xc000_00bb)); // an extended flag is unsupported
const extended_fallback_statuses = [_]i32{ invalid_parameter_status, not_supported_status };

test "Windows rename: unsupported class 65 uses legacy class 10" {
    const t = std.testing;
    FakeMutation.reset();
    FakeMutation.primary = unsupported_class;
    try t.expectEqual(@as(c_int, 0), renameAtWith(FakeMutation, fakeRoot(), "old", fakeRoot(), "new"));
    try t.expectEqualSlices(u32, &.{ 65, 10 }, &FakeMutation.classes);
    try t.expectEqualStrings("old", FakeMutation.leaf);
    try t.expectEqual(@as(u32, 0x4011_0000), FakeMutation.access);
    try t.expect(FakeMutation.renamed and FakeMutation.destination and !FakeMutation.present);
    try t.expectEqual(@as(usize, 1), FakeMutation.closed);
}

test "Windows rename: invalid parameter and unsupported flags fall back to class 10" {
    for (extended_fallback_statuses) |status| {
        FakeMutation.reset();
        FakeMutation.primary = status;
        try std.testing.expectEqual(@as(c_int, 0), renameAtWith(FakeMutation, fakeRoot(), "old", fakeRoot(), "new"));
        try std.testing.expectEqualSlices(u32, &.{ 65, 10 }, &FakeMutation.classes);
        try std.testing.expect(FakeMutation.renamed and FakeMutation.destination and !FakeMutation.present);
        try std.testing.expectEqual(@as(usize, 1), FakeMutation.closed);
    }
}

test "Windows rename: ordinary and error controls do not retry" {
    const t = std.testing;
    FakeMutation.reset();
    try t.expectEqual(@as(c_int, 0), renameAtWith(FakeMutation, fakeRoot(), "old", fakeRoot(), "new"));
    try t.expectEqualSlices(u32, &.{ 65, 0 }, &FakeMutation.classes);
    try t.expect(FakeMutation.renamed and FakeMutation.destination and !FakeMutation.present);

    FakeMutation.reset();
    FakeMutation.primary = @bitCast(@as(u32, 0xc000_0022)); // STATUS_ACCESS_DENIED
    try t.expectEqual(@as(c_int, -1), renameAtWith(FakeMutation, fakeRoot(), "old", fakeRoot(), "new"));
    try t.expectEqualSlices(u32, &.{ 65, 0 }, &FakeMutation.classes);
    try t.expectEqual(FakeMutation.primary, FakeMutation.failed_status.?);
    try t.expect(FakeMutation.present and !FakeMutation.destination and !FakeMutation.renamed);
}

fn expectLegacyDelete(file_attributes: u32, removedir: bool, status: i32) !void {
    const t = std.testing;
    FakeMutation.reset();
    FakeMutation.attributes_ = file_attributes;
    FakeMutation.primary = status;
    try t.expectEqual(@as(c_int, 0), unlinkAtWith(FakeMutation, fakeRoot(), "victim", removedir));
    try t.expectEqualSlices(u32, &.{ 64, 13 }, &FakeMutation.classes);
    try t.expectEqual(@as(u32, 1), FakeMutation.lengths[1]);
    try t.expectEqualStrings("victim", FakeMutation.leaf);
    try t.expectEqual(@as(u32, 0x0011_0080), FakeMutation.access);
    try t.expect(FakeMutation.deleted and !FakeMutation.present and FakeMutation.peer_present);
    try t.expectEqual(@as(usize, 1), FakeMutation.closed);
}

test "Windows deletion: unsupported class 64 removes the intended file through class 13" {
    try expectLegacyDelete(0, false, unsupported_class);
}

test "Windows deletion: unsupported class 64 removes the intended directory through class 13" {
    try expectLegacyDelete(0x10, true, unsupported_class);
}

test "Windows deletion: invalid parameter and unsupported flags fall back to class 13" {
    for (extended_fallback_statuses) |status| {
        try expectLegacyDelete(0, false, status);
        try expectLegacyDelete(0x10, true, status);
    }
}

test "Windows deletion: ordinary and error controls preserve checks and do not retry" {
    const t = std.testing;
    FakeMutation.reset();
    try t.expectEqual(@as(c_int, 0), unlinkAtWith(FakeMutation, fakeRoot(), "victim", false));
    try t.expectEqualSlices(u32, &.{ 64, 0 }, &FakeMutation.classes);
    try t.expect(FakeMutation.deleted and !FakeMutation.present);

    FakeMutation.reset();
    FakeMutation.primary = @bitCast(@as(u32, 0xc000_0022));
    try t.expectEqual(@as(c_int, -1), unlinkAtWith(FakeMutation, fakeRoot(), "victim", false));
    try t.expectEqualSlices(u32, &.{ 64, 0 }, &FakeMutation.classes);
    try t.expectEqual(FakeMutation.primary, FakeMutation.failed_status.?);
    try t.expect(FakeMutation.present and !FakeMutation.deleted);

    inline for (.{ .{ 0x10, false, c.E.ISDIR }, .{ 0, true, c.E.NOTDIR }, .{ 0x400, true, c.E.NOTDIR } }) |case| {
        FakeMutation.reset();
        FakeMutation.attributes_ = case[0];
        try t.expectEqual(@as(c_int, -1), unlinkAtWith(FakeMutation, fakeRoot(), "victim", case[1]));
        try t.expectEqual(case[2], FakeMutation.cause.?);
        try t.expectEqual(@as(usize, 0), FakeMutation.calls);
        try t.expect(FakeMutation.present and !FakeMutation.deleted);
        try t.expectEqual(@as(usize, 1), FakeMutation.closed);
    }

    FakeMutation.reset();
    FakeMutation.attributes_ = 0x400;
    FakeMutation.primary = unsupported_class;
    try t.expectEqual(@as(c_int, 0), unlinkAtWith(FakeMutation, fakeRoot(), "link", false));
    try t.expectEqualStrings("link", FakeMutation.leaf);
    try t.expect(FakeMutation.deleted and !FakeMutation.present and FakeMutation.peer_present);
}

pub fn close(handle: HANDLE) void {
    _ = CloseHandle(handle);
}
