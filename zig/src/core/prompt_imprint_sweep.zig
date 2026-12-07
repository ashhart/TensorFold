//! Learned states: other identities' directories swept oldest first when the cap needs room.
const std = @import("std");
const platform = @import("sys");
const Allocator = std.mem.Allocator;

/// An identity directory's name: 16 hex digits.
fn identityName(name: []const u8) bool {
    if (name.len != 16) return false;
    for (name) |ch| if (!std.ascii.isHex(ch)) return false;
    return true;
}

/// Other identities' directories (16 hex digits, their files only) deleted, oldest first, down to `room` bytes.
pub fn sweep(gpa: Allocator, root: []const u8, keep: []const u8, room: u64) u64 {
    const Dir = struct { name: [16]u8, bytes: u64, used: u64 };
    var dirs: std.ArrayList(Dir) = .empty;
    defer dirs.deinit(gpa);
    var buf: [1100]u8 = undefined;
    const d = platform.c.opendir(std.fmt.bufPrintSentinel(&buf, "{s}", .{root}, 0) catch return 0) orelse return 0;
    var held: u64 = 0;
    while (platform.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!identityName(name) or std.mem.endsWith(u8, keep, name)) continue;
        var sub: [1100]u8 = undefined;
        const path = std.fmt.bufPrint(&sub, "{s}/{s}", .{ root, name }) catch continue;
        const used = @import("prompt_imprint.zig").readWord(std.fmt.bufPrintSentinel(&buf, "{s}/used", .{path}, 0) catch continue);
        const x: Dir = .{ .name = name[0..16].*, .bytes = files(path, false), .used = used };
        held += x.bytes;
        dirs.append(gpa, x) catch break;
    }
    _ = platform.c.closedir(d);
    std.mem.sort(Dir, dirs.items, {}, struct {
        fn older(_: void, a: Dir, b: Dir) bool {
            return a.used < b.used;
        }
    }.older);
    for (dirs.items) |x| {
        if (held <= room) break;
        var sub: [1100]u8 = undefined;
        const path = std.fmt.bufPrintSentinel(&sub, "{s}/{s}", .{ root, &x.name }, 0) catch continue;
        _ = files(path, true);
        @import("lanes").learned_dirs.dropLockFile(path); // a held identity keeps its lock file, so its folder stays
        if (platform.c.rmdir(path) == 0) {
            held -|= x.bytes;
            platform.atomic_file.syncParent(path) catch {};
        }
    }
    return held;
}

/// The bytes of the regular files directly in `dir`, each unlinked when `remove`.
fn files(dir: []const u8, remove: bool) u64 {
    var buf: [1100]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&buf, "{s}", .{dir}, 0) catch return 0;
    const dir_fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (dir_fd < 0) return 0;
    const d = platform.c.fdopendir(dir_fd) orelse {
        _ = platform.c.close(dir_fd);
        return 0;
    };
    defer _ = platform.c.closedir(d);
    var n: u64 = 0;
    while (platform.c.readdir(d)) |ent| {
        if (ent.type != platform.c.DT.REG or platform.folder_lock.isLockFile(std.mem.sliceTo(&ent.name, 0))) continue;
        const fd = platform.c.openat(dir_fd, @ptrCast(&ent.name), .{ .ACCMODE = .RDONLY, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
        if (fd < 0) continue;
        const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
        _ = platform.c.close(fd);
        if (end > 0) n += @intCast(end);
        if (remove) _ = platform.c.unlinkat(dir_fd, @ptrCast(&ent.name), 0);
    }
    if (remove) _ = platform.c.fsync(dir_fd);
    return n;
}
