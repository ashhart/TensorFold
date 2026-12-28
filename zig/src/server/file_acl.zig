//! On Windows, whether a file's ACL lets anyone but its owner, this user, SYSTEM or Administrators read or write it.
const std = @import("std");
const builtin = @import("builtin");

/// SYSTEM (S-1-5-18) and the Administrators group (S-1-5-32-544), which hold every file anyway.
const local_system = [_]u8{ 1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0 };
const administrators = [_]u8{ 1, 2, 0, 0, 0, 0, 0, 5, 32, 0, 0, 0, 0x20, 0x02, 0, 0 };

/// Rights that read or change a file's bytes, extended attributes or ACL, directly or through a generic right.
const data_rights: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x40000 | 0x80000 | 0x10000000 | 0x40000000 | 0x80000000;

const allowed_ace: u8 = 0;
const allowed_callback_ace: u8 = 9;
const inherit_only: u8 = 0x08;

/// A SID's bytes at the start of `bytes`: revision, sub-authority count, authority, then 4 bytes per sub-authority.
fn sid(bytes: []const u8) ?[]const u8 {
    if (bytes.len < 8 or bytes[0] != 1 or bytes[1] > 15) return null;
    const len = 8 + 4 * @as(usize, bytes[1]);
    return if (bytes.len < len) null else bytes[0..len];
}

/// Whether `acl` grants data rights to any SID not `trusted`; no DACL, a bad one or an unread allow kind counts as yes.
pub fn grantsOthers(acl: ?[]const u8, trusted: []const []const u8) bool {
    const bytes = acl orelse return true;
    if (bytes.len < 8) return true;
    const size = std.mem.readInt(u16, bytes[2..4], .little);
    const count = std.mem.readInt(u16, bytes[4..6], .little);
    if (size < 8 or size > bytes.len) return true;
    var at: usize = 8;
    for (0..count) |_| {
        if (at + 4 > size) return true;
        const kind = bytes[at];
        const flags = bytes[at + 1];
        const ace_size = std.mem.readInt(u16, bytes[at + 2 ..][0..2], .little);
        if (ace_size < 4 or at + ace_size > size) return true;
        const ace = bytes[at .. at + ace_size];
        at += ace_size;
        if (flags & inherit_only != 0) continue; // applies to children, not to this file
        switch (kind) {
            allowed_ace, allowed_callback_ace => {
                if (ace.len < 8) return true;
                if (std.mem.readInt(u32, ace[4..8], .little) & data_rights == 0) continue;
                const who = sid(ace[8..]) orelse return true;
                for (trusted) |t| {
                    if (std.mem.eql(u8, who, t)) break;
                } else return true;
            },
            // denying, auditing and alarm entries grant nothing; a compound allow (4) is unread and so counts as open
            1, 2, 3, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19 => {},
            else => return true,
        }
    }
    return false;
}

/// Whether anyone else may read or change the file open as `fd`; an unreadable DACL counts as yes, so checks refuse.
pub fn othersCanAccess(fd: c_int) bool {
    if (builtin.os.tag != .windows) @compileError("file_acl reads Windows ACLs only");
    const handle = _get_osfhandle(fd);
    if (handle == -1) return true;
    var owner: ?*anyopaque = null;
    var dacl: ?*anyopaque = null;
    var sd: ?*anyopaque = null;
    if (GetSecurityInfo(@ptrFromInt(@as(usize, @bitCast(handle))), se_file_object, owner_information | dacl_information, &owner, null, &dacl, null, &sd) != 0) return true;
    defer _ = LocalFree(sd);
    var token_buf: [256]u8 align(8) = undefined;
    const me = currentUser(&token_buf) orelse return true;
    const owner_sid = sid(sidBytes(owner orelse return true)) orelse return true;
    const trusted = [_][]const u8{ owner_sid, me, &local_system, &administrators };
    const d = dacl orelse return grantsOthers(null, &trusted);
    const header: [*]const u8 = @ptrCast(d);
    return grantsOthers(header[0..std.mem.readInt(u16, header[2..4], .little)], &trusted);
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

const se_file_object: u32 = 1;
const owner_information: u32 = 1;
const dacl_information: u32 = 4;
const token_query: u32 = 8;
const token_user: u32 = 1;
extern "c" fn _get_osfhandle(fd: c_int) isize;
extern "advapi32" fn GetSecurityInfo(handle: ?*anyopaque, kind: u32, info: u32, owner: ?*?*anyopaque, group: ?*?*anyopaque, dacl: ?*?*anyopaque, sacl: ?*?*anyopaque, sd: ?*?*anyopaque) callconv(.winapi) u32;
extern "advapi32" fn OpenProcessToken(process: ?*anyopaque, access: u32, token: *?*anyopaque) callconv(.winapi) i32;
extern "advapi32" fn GetTokenInformation(token: ?*anyopaque, class: u32, info: *anyopaque, len: u32, got: *u32) callconv(.winapi) i32;
extern "kernel32" fn GetCurrentProcess() callconv(.winapi) ?*anyopaque;
extern "kernel32" fn CloseHandle(h: ?*anyopaque) callconv(.winapi) i32;
extern "kernel32" fn LocalFree(mem: ?*anyopaque) callconv(.winapi) ?*anyopaque;

/// An ACL of `aces`, each an entry's kind, flags, access mask and SID, laid out as Windows lays one out.
fn testAcl(buf: []u8, aces: []const struct { kind: u8, flags: u8 = 0, mask: u32, who: []const u8 }) []u8 {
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
    buf[0] = 2;
    buf[1] = 0;
    std.mem.writeInt(u16, buf[2..4], @intCast(at), .little);
    std.mem.writeInt(u16, buf[4..6], @intCast(aces.len), .little);
    std.mem.writeInt(u16, buf[6..8], 0, .little);
    return buf[0..at];
}

test "security: a Windows file ACL: only the owner, SYSTEM and Administrators may hold data rights; anyone else, or no DACL, is open" {
    const owner = [_]u8{ 1, 5, 0, 0, 0, 0, 0, 5, 21, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0xe9, 3, 0, 0 };
    const users = [_]u8{ 1, 2, 0, 0, 0, 0, 0, 5, 32, 0, 0, 0, 0x21, 0x02, 0, 0 };
    const everyone = [_]u8{ 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0 };
    const trusted = [_][]const u8{ &owner, &local_system, &administrators };
    var buf: [512]u8 = undefined;
    var kept: [512]u8 = undefined;
    // a profile file: SYSTEM, Administrators and its owner with full control
    const private = testAcl(&kept, &.{ .{ .kind = 0, .mask = 0x1f01ff, .who = &local_system }, .{ .kind = 0, .mask = 0x1f01ff, .who = &administrators }, .{ .kind = 0, .mask = 0x1f01ff, .who = &owner } });
    try std.testing.expect(!grantsOthers(private, &trusted));
    // Users may read, or Everyone has GENERIC_READ: open to others
    try std.testing.expect(grantsOthers(testAcl(&buf, &.{ .{ .kind = 0, .mask = 0x1f01ff, .who = &owner }, .{ .kind = 0, .mask = 0x120089, .who = &users } }), &trusted));
    try std.testing.expect(grantsOthers(testAcl(&buf, &.{.{ .kind = 0, .mask = 0x80000000, .who = &everyone }}), &trusted));
    // seeing attributes or synchronizing reads no data; a deny and an inherit-only grant give no one anything
    try std.testing.expect(!grantsOthers(testAcl(&buf, &.{ .{ .kind = 0, .mask = 0x100080, .who = &everyone }, .{ .kind = 1, .mask = 0x1f01ff, .who = &users }, .{ .kind = 0, .flags = inherit_only, .mask = 0x1f01ff, .who = &users } }), &trusted));
    // no DACL at all is full access for everyone; a cut-short ACL, a bad SID or an unknown allowing kind is not trusted
    try std.testing.expect(grantsOthers(null, &trusted));
    try std.testing.expect(grantsOthers(private[0 .. private.len - 1], &trusted));
    var bad = testAcl(&buf, &.{.{ .kind = 0, .mask = 0x1, .who = &owner }});
    bad[17] = 40;
    try std.testing.expect(grantsOthers(bad, &trusted));
    for ([_]u8{ 4, 5, 11 }) |unread| try std.testing.expect(grantsOthers(testAcl(&buf, &.{.{ .kind = unread, .mask = 0x1, .who = &owner }}), &trusted));
    try std.testing.expect(!grantsOthers(testAcl(&buf, &.{}), &trusted));
}
