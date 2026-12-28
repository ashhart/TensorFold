//! On Windows, which of read and write a file's ACL gives anyone but its owner, this user, SYSTEM or Administrators.
const std = @import("std");
const builtin = @import("builtin");

/// SYSTEM (S-1-5-18) and the Administrators group (S-1-5-32-544), which hold every file anyway.
const local_system = [_]u8{ 1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0 };
const administrators = [_]u8{ 1, 2, 0, 0, 0, 0, 0, 5, 32, 0, 0, 0, 0x20, 0x02, 0, 0 };
/// Everyone (S-1-1-0), whom shareForTest lets in.
const everyone = [_]u8{ 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0 };

/// Rights that read a file's bytes or extended attributes, directly or through GENERIC_READ or GENERIC_ALL: 0o044.
const read_rights: u32 = 0x1 | 0x8 | 0x10000000 | 0x80000000;
/// Rights that change a file's bytes or extended attributes, directly or through GENERIC_WRITE or GENERIC_ALL: 0o022.
const write_rights: u32 = 0x2 | 0x4 | 0x10 | 0x10000000 | 0x40000000;
/// WRITE_DAC and WRITE_OWNER let their holder give itself any right, so they count as read and write: 0o066.
const control_rights: u32 = 0x40000 | 0x80000;
/// The mode bits of a file anyone may read and write: no DACL, an unreadable or malformed one, or an unread allow kind.
pub const open: u32 = 0o066;
/// FILE_ALL_ACCESS, the full control restrictToOwner gives this user, SYSTEM and Administrators.
const all_access: u32 = 0x1f01ff;

const allowed_ace: u8 = 0;
const allowed_callback_ace: u8 = 9;
const inherit_only: u8 = 0x08;

/// A SID's bytes at the start of `bytes`: revision, sub-authority count, authority, then 4 bytes per sub-authority.
fn sid(bytes: []const u8) ?[]const u8 {
    if (bytes.len < 8 or bytes[0] != 1 or bytes[1] > 15) return null;
    const len = 8 + 4 * @as(usize, bytes[1]);
    return if (bytes.len < len) null else bytes[0..len];
}

/// The group and other mode bits an allowing entry's `mask` gives: 0o044 to read, 0o022 to write, 0o066 to both.
fn modeOf(mask: u32) u32 {
    var bits: u32 = 0;
    if (mask & read_rights != 0) bits |= 0o044;
    if (mask & write_rights != 0) bits |= 0o022;
    if (mask & control_rights != 0) bits |= open;
    return bits;
}

/// The mode bits `acl` gives SIDs not `trusted`; no DACL, a bad one or an unread allowing kind is `open`.
pub fn otherAccessBits(acl: ?[]const u8, trusted: []const []const u8) u32 {
    const bytes = acl orelse return open;
    if (bytes.len < 8) return open;
    const size = std.mem.readInt(u16, bytes[2..4], .little);
    const count = std.mem.readInt(u16, bytes[4..6], .little);
    if (size < 8 or size > bytes.len) return open;
    var bits: u32 = 0;
    var at: usize = 8;
    for (0..count) |_| {
        if (at + 4 > size) return open;
        const kind = bytes[at];
        const flags = bytes[at + 1];
        const ace_size = std.mem.readInt(u16, bytes[at + 2 ..][0..2], .little);
        if (ace_size < 4 or at + ace_size > size) return open;
        const ace = bytes[at .. at + ace_size];
        at += ace_size;
        if (flags & inherit_only != 0) continue; // applies to children, not to this file
        switch (kind) {
            allowed_ace, allowed_callback_ace => {
                if (ace.len < 8) return open;
                const gives = modeOf(std.mem.readInt(u32, ace[4..8], .little));
                if (gives == 0) continue;
                const who = sid(ace[8..]) orelse return open;
                for (trusted) |t| {
                    if (std.mem.eql(u8, who, t)) break;
                } else bits |= gives;
            },
            // denying, auditing and alarm entries grant nothing; a compound allow (4) is unread and so counts as open
            1, 2, 3, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19 => {},
            else => return open,
        }
    }
    return bits;
}

/// The group and other mode bits of the file open as `fd`; an unreadable DACL or owner is `open`, so checks refuse.
pub fn otherModeBits(fd: c_int) u32 {
    if (builtin.os.tag != .windows) @compileError("file_acl reads Windows ACLs only");
    const handle = _get_osfhandle(fd);
    if (handle == -1) return open;
    return handleBits(@ptrFromInt(@as(usize, @bitCast(handle))));
}

/// otherModeBits for a Windows file handle opened with READ_CONTROL.
fn handleBits(handle: ?*anyopaque) u32 {
    var owner: ?*anyopaque = null;
    var dacl: ?*anyopaque = null;
    var sd: ?*anyopaque = null;
    if (GetSecurityInfo(handle, se_file_object, owner_information | dacl_information, &owner, null, &dacl, null, &sd) != 0) return open;
    defer _ = LocalFree(sd);
    var token_buf: [256]u8 align(8) = undefined;
    const me = currentUser(&token_buf) orelse return open;
    const owner_sid = sid(sidBytes(owner orelse return open)) orelse return open;
    const trusted = [_][]const u8{ owner_sid, me, &local_system, &administrators };
    const d = dacl orelse return otherAccessBits(null, &trusted);
    const header: [*]const u8 = @ptrCast(d);
    return otherAccessBits(header[0..std.mem.readInt(u16, header[2..4], .little)], &trusted);
}

/// A SID's bytes from the pointer Windows gives: its length is in its own second byte.
fn sidBytes(p: *anyopaque) []const u8 {
    const b: [*]const u8 = @ptrCast(p);
    return b[0 .. 8 + 4 * @as(usize, @min(b[1], 15))];
}

/// The SID of the account this process runs as, read into `buf`.
fn currentUser(buf: *align(8) [256]u8) ?[]const u8 {
    var token: ?*anyopaque = null;
    if (OpenProcessToken(GetCurrentProcess(), token_query, &token) == 0) return null;
    defer _ = CloseHandle(token);
    var got: u32 = 0;
    if (GetTokenInformation(token, token_user, buf, buf.len, &got) == 0) return null;
    const user: *const extern struct { sid: *anyopaque, attributes: u32 } = @ptrCast(buf);
    return sid(sidBytes(user.sid));
}

/// One entry of an ACL: its kind, flags, access mask and SID.
const Ace = struct { kind: u8 = allowed_ace, flags: u8 = 0, mask: u32, who: []const u8 };

/// An ACL of `aces` in `buf`, laid out as Windows lays one out: an 8-byte header, then each entry and its SID.
fn layout(buf: []u8, aces: []const Ace) []u8 {
    var at: usize = 8;
    for (aces) |e| {
        const size: u16 = @intCast(8 + e.who.len);
        buf[at] = e.kind;
        buf[at + 1] = e.flags;
        std.mem.writeInt(u16, buf[at + 2 ..][0..2], size, .little);
        std.mem.writeInt(u32, buf[at + 4 ..][0..4], e.mask, .little);
        @memcpy(buf[at + 8 ..][0..e.who.len], e.who);
        at += size;
    }
    buf[0] = 2; // ACL_REVISION
    buf[1] = 0;
    std.mem.writeInt(u16, buf[2..4], @intCast(at), .little);
    std.mem.writeInt(u16, buf[4..6], @intCast(aces.len), .little);
    std.mem.writeInt(u16, buf[6..8], 0, .little);
    return buf[0..at];
}

/// The DACL restrictToOwner sets: full control for `me`, SYSTEM and Administrators, and `everyone_mask` for Everyone.
fn ownerOnlyAcl(buf: *align(4) [160]u8, me: []const u8, everyone_mask: u32) []u8 {
    const aces = [_]Ace{
        .{ .mask = all_access, .who = me },
        .{ .mask = all_access, .who = &local_system },
        .{ .mask = all_access, .who = &administrators },
        .{ .mask = everyone_mask, .who = &everyone },
    };
    return layout(buf, aces[0..if (everyone_mask == 0) 3 else 4]);
}

pub const RestrictError = error{ PathTooLong, InvalidPath, NoProcessUser, SetSecurityFailed };

/// Leaves `path` to this user, SYSTEM and Administrators, inheriting nothing; elsewhere callers chmod 600 instead.
pub fn restrictToOwner(path: [:0]const u8) RestrictError!void {
    return protect(path, 0);
}

/// As restrictToOwner, and Everyone holds `mask` too: a test's key file that other users may read or write.
pub fn shareForTest(path: [:0]const u8, mask: u32) RestrictError!void {
    return protect(path, mask);
}

/// Replaces the DACL of `path` with ownerOnlyAcl's, protected from its folder's inherited entries.
fn protect(path: [:0]const u8, everyone_mask: u32) RestrictError!void {
    if (builtin.os.tag != .windows) return;
    var token_buf: [256]u8 align(8) = undefined;
    const me = currentUser(&token_buf) orelse return error.NoProcessUser;
    var acl_buf: [160]u8 align(4) = undefined;
    const acl = ownerOnlyAcl(&acl_buf, me, everyone_mask);
    var wide: [1024:0]u16 = undefined;
    if (path.len >= wide.len) return error.PathTooLong; // UTF-16 never needs more units than UTF-8 has bytes
    const n = std.unicode.wtf8ToWtf16Le(&wide, path) catch return error.InvalidPath;
    wide[n] = 0;
    const info = dacl_information | protected_dacl_information;
    if (SetNamedSecurityInfoW(@ptrCast(&wide), se_file_object, info, null, null, acl.ptr, null) != 0) return error.SetSecurityFailed;
}

const se_file_object: u32 = 1;
const owner_information: u32 = 1;
const dacl_information: u32 = 4;
const protected_dacl_information: u32 = 0x80000000;
const token_query: u32 = 8;
const token_user: u32 = 1;
extern "c" fn _get_osfhandle(fd: c_int) isize;
extern "advapi32" fn GetSecurityInfo(handle: ?*anyopaque, kind: u32, info: u32, owner: ?*?*anyopaque, group: ?*?*anyopaque, dacl: ?*?*anyopaque, sacl: ?*?*anyopaque, sd: ?*?*anyopaque) callconv(.winapi) u32;
extern "advapi32" fn SetNamedSecurityInfoW(name: [*:0]u16, kind: u32, info: u32, owner: ?*anyopaque, group: ?*anyopaque, dacl: ?*anyopaque, sacl: ?*anyopaque) callconv(.winapi) u32;
extern "advapi32" fn OpenProcessToken(process: ?*anyopaque, access: u32, token: *?*anyopaque) callconv(.winapi) i32;
extern "advapi32" fn GetTokenInformation(token: ?*anyopaque, class: u32, info: *anyopaque, len: u32, got: *u32) callconv(.winapi) i32;
extern "kernel32" fn GetCurrentProcess() callconv(.winapi) ?*anyopaque;
extern "kernel32" fn CloseHandle(h: ?*anyopaque) callconv(.winapi) i32;
extern "kernel32" fn LocalFree(mem: ?*anyopaque) callconv(.winapi) ?*anyopaque;

const test_owner = [_]u8{ 1, 5, 0, 0, 0, 0, 0, 5, 21, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0xe9, 3, 0, 0 };
const test_users = [_]u8{ 1, 2, 0, 0, 0, 0, 0, 5, 32, 0, 0, 0, 0x21, 0x02, 0, 0 };
const test_trusted = [_][]const u8{ &test_owner, &local_system, &administrators };

test "security: a Windows file ACL: only the owner, SYSTEM and Administrators may hold data rights; anyone else, or no DACL, is open" {
    var buf: [512]u8 = undefined;
    var kept: [512]u8 = undefined;
    // a profile file: SYSTEM, Administrators and its owner with full control
    const private = layout(&kept, &.{ .{ .mask = 0x1f01ff, .who = &local_system }, .{ .mask = 0x1f01ff, .who = &administrators }, .{ .mask = 0x1f01ff, .who = &test_owner } });
    try std.testing.expectEqual(@as(u32, 0), otherAccessBits(private, &test_trusted));
    // seeing attributes or synchronizing reads no data; a deny and an inherit-only grant give no one anything
    try std.testing.expectEqual(@as(u32, 0), otherAccessBits(layout(&buf, &.{ .{ .mask = 0x100080, .who = &everyone }, .{ .kind = 1, .mask = 0x1f01ff, .who = &test_users }, .{ .flags = inherit_only, .mask = 0x1f01ff, .who = &test_users } }), &test_trusted));
    // no DACL at all is full access for everyone; a cut-short ACL, a bad SID or an unknown allowing kind is not trusted
    try std.testing.expectEqual(open, otherAccessBits(null, &test_trusted));
    try std.testing.expectEqual(open, otherAccessBits(private[0 .. private.len - 1], &test_trusted));
    var bad = layout(&buf, &.{.{ .mask = 0x1, .who = &test_owner }});
    bad[17] = 40;
    try std.testing.expectEqual(open, otherAccessBits(bad, &test_trusted));
    for ([_]u8{ 4, 5, 11 }) |unread| try std.testing.expectEqual(open, otherAccessBits(layout(&buf, &.{.{ .kind = unread, .mask = 0x1, .who = &test_owner }}), &test_trusted));
    try std.testing.expectEqual(@as(u32, 0), otherAccessBits(layout(&buf, &.{}), &test_trusted));
}

test "security: a Windows file ACL splits read from write: Users' read and execute is 0o044, a write right 0o022, both 0o066" {
    var buf: [512]u8 = undefined;
    const owner_full: Ace = .{ .mask = 0x1f01ff, .who = &test_owner };
    const cases = [_]struct { mask: u32, bits: u32 }{
        .{ .mask = 0x1200a9, .bits = 0o044 }, // a build folder's inherited BUILTIN\Users: Read & Execute
        .{ .mask = 0x1, .bits = 0o044 }, // FILE_READ_DATA
        .{ .mask = 0x8, .bits = 0o044 }, // FILE_READ_EA
        .{ .mask = 0x80000000, .bits = 0o044 }, // GENERIC_READ
        .{ .mask = 0x2, .bits = 0o022 }, // FILE_WRITE_DATA
        .{ .mask = 0x4 | 0x100, .bits = 0o022 }, // FILE_APPEND_DATA, with attributes
        .{ .mask = 0x10, .bits = 0o022 }, // FILE_WRITE_EA
        .{ .mask = 0x40000000, .bits = 0o022 }, // GENERIC_WRITE
        .{ .mask = 0x1301bf, .bits = 0o066 }, // Modify
        .{ .mask = 0x10000000, .bits = 0o066 }, // GENERIC_ALL
        .{ .mask = 0x40000, .bits = 0o066 }, // WRITE_DAC: its holder may give itself read
        .{ .mask = 0x80000, .bits = 0o066 }, // WRITE_OWNER
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.bits, otherAccessBits(layout(&buf, &.{ owner_full, .{ .mask = c.mask, .who = &test_users } }), &test_trusted));
        try std.testing.expectEqual(@as(u32, 0), otherAccessBits(layout(&buf, &.{ owner_full, .{ .mask = c.mask, .who = &administrators } }), &test_trusted));
    }
    // one entry reads and another writes: both bits; Everyone's GENERIC_READ beside Users' write the same
    try std.testing.expectEqual(open, otherAccessBits(layout(&buf, &.{ .{ .mask = 0x1200a9, .who = &test_users }, .{ .mask = 0x2, .who = &everyone } }), &test_trusted));
    try std.testing.expectEqual(@as(u32, 0o044), otherAccessBits(layout(&buf, &.{ .{ .mask = 0x80000000, .who = &everyone }, .{ .mask = 0x1200a9, .who = &test_users } }), &test_trusted));
}

test "security: the DACL restrictToOwner sets reads as owner-only, and with Everyone's share as that share's bits" {
    var buf: [160]u8 align(4) = undefined;
    const acl = ownerOnlyAcl(&buf, &test_owner, 0);
    try std.testing.expectEqual(@as(usize, 8 + (8 + test_owner.len) + (8 + local_system.len) + (8 + administrators.len)), acl.len);
    try std.testing.expectEqual(@as(u16, 3), std.mem.readInt(u16, acl[4..6], .little));
    try std.testing.expectEqual(@as(u32, 0), otherAccessBits(acl, &test_trusted));
    // the user's SID is what keeps it private: trusted without it, its own entry is another user's
    try std.testing.expectEqual(open, otherAccessBits(acl, &.{ &local_system, &administrators }));
    // the longest SID a token holds (15 sub-authorities) still fits
    const longest = [_]u8{ 1, 15, 0, 0, 0, 0, 0, 5 } ++ @as([60]u8, @splat(7));
    try std.testing.expectEqual(@as(u32, 0), otherAccessBits(ownerOnlyAcl(&buf, &longest, 0), &.{ &longest, &local_system, &administrators }));
    try std.testing.expectEqual(@as(u32, 0o044), otherAccessBits(ownerOnlyAcl(&buf, &test_owner, 0x120089), &test_trusted));
    try std.testing.expectEqual(@as(u32, 0o022), otherAccessBits(ownerOnlyAcl(&buf, &test_owner, 0x2), &test_trusted));
}

test "security: on Windows a key file made owner-only reads as mode 0, and Everyone's share as 0o044, 0o022 or 0o066" {
    if (builtin.os.tag != .windows) return error.SkipZigTest;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "key", .data = "sk-test\n" });
    var name: [128]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&name, ".zig-cache/tmp/{s}/key", .{tmp.sub_path}, 0);
    const file = try tmp.dir.openFile(io, "key", .{});
    defer file.close(io);
    for ([_]struct { share: u32, bits: u32 }{ .{ .share = 0, .bits = 0 }, .{ .share = 0x120089, .bits = 0o044 }, .{ .share = 0x2, .bits = 0o022 }, .{ .share = 0x40000, .bits = open }, .{ .share = 0, .bits = 0 } }) |c| {
        try shareForTest(path, c.share);
        try std.testing.expectEqual(c.bits, handleBits(file.handle));
    }
}
