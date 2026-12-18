//! The key ranks prove when no key file is named: random bytes only this account can read, made on first use.
const std = @import("std");
const builtin = @import("builtin");
const key = @import("rank_key.zig");
const environment = @import("environment.zig");
const windows = builtin.os.tag == .windows;
const c = if (windows) @import("win_c.zig") else std.c;

/// Where the key is kept, under the account's home folder.
pub const folder = ".tensorfold";
pub const file = "rank-host.key";
pub const where = "~/" ++ folder ++ "/" ++ file;

pub const Error = error{ RankAuthNoHostKey, NoRandom };

/// This account's key, made if it is absent: every rank the account starts on this host reads the same bytes.
pub fn forAccount(least: usize) Error!key.Key {
    return under(home() orelse return error.RankAuthNoHostKey, least);
}

/// `forAccount` with the home folder named; an existing non-owner-only file is refused, not replaced.
pub fn under(home_dir: []const u8, least: usize) Error!key.Key {
    var bufs: [3][std.fs.max_path_bytes]u8 = undefined;
    const dir = std.fmt.bufPrintSentinel(&bufs[0], "{s}/" ++ folder, .{home_dir}, 0) catch return error.RankAuthNoHostKey;
    const path = std.fmt.bufPrintSentinel(&bufs[1], "{s}/" ++ file, .{dir}, 0) catch return error.RankAuthNoHostKey;
    if (key.fromFile(path, least)) |k| return k else |e| if (e != error.SecretUnreadable) return error.RankAuthNoHostKey;
    try make(dir, path, &bufs[2]);
    return key.fromFile(path, least) catch error.RankAuthNoHostKey;
}

/// Writes a new key beside `path` and links it; when ranks race, the first link stays and the rest read it.
fn make(dir: [:0]const u8, path: [:0]const u8, buf: *[std.fs.max_path_bytes]u8) Error!void {
    _ = c.mkdir(dir, 0o700);
    const fresh = try key.nonce();
    const tag = try key.nonce();
    var text = std.fmt.bytesToHex(fresh, .lower);
    defer std.crypto.secureZero(u8, &text);
    const name = std.fmt.bytesToHex(tag[0..8].*, .lower);
    const tmp = std.fmt.bufPrintSentinel(buf, "{s}.{s}.tmp", .{ path, &name }, 0) catch return error.RankAuthNoHostKey;
    const perm: c.mode_t = 0o600;
    const fd = c.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true }, perm);
    if (fd < 0) return error.RankAuthNoHostKey;
    defer _ = c.unlink(tmp);
    const wrote = c.write(fd, &text, text.len);
    if (!windows) _ = c.fchmod(fd, perm); // whatever the umask
    _ = c.close(fd);
    if (wrote != text.len) return error.RankAuthNoHostKey;
    _ = c.link(tmp, path);
}

/// The account's home folder: HOME, or the password database's entry when a service starts the rank without one.
fn home() ?[]const u8 {
    const set = if (windows) environment.Process.get(.{}, "USERPROFILE") else environment.Process.get(.{}, "HOME");
    if (set) |text| if (text.len != 0 and (windows or text[0] == '/')) return text;
    if (windows) return null;
    const entry = c.getpwuid(c.geteuid()) orelse return null;
    const text = std.mem.span(entry.dir orelse return null);
    return if (text.len != 0 and text[0] == '/') text else null;
}
