//! Directory-handle-pinned path traversal, restrictive permission preservation, and synced atomic writes.
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const Allocator = std.mem.Allocator;

pub const Hooks = struct {
    sync_file: *const fn (std.Io, std.Io.File) anyerror!void = defaultSyncFile,
    sync_dir: *const fn (std.Io.Dir) anyerror!void = defaultSyncDir,
    open_dir: *const fn (std.Io, std.Io.Dir, []const u8, std.Io.Dir.OpenOptions) anyerror!std.Io.Dir = defaultOpenDir,
};

pub const PinnedTarget = struct {
    parent: ?std.Io.Dir,
    owns_parent: bool,
    leaf: []const u8,
    canonical_key: []const u8,

    pub fn deinit(self: *PinnedTarget, io: std.Io) void {
        if (self.owns_parent) if (self.parent) |p| p.close(io);
        self.parent = null;
        self.owns_parent = false;
    }
};

pub const ReadResult = struct {
    bytes: ?[]u8,
    perms: ?std.Io.File.Permissions,
};

var atomic_serial: std.atomic.Value(u64) = .init(0);

/// Returns HOME (falling back to USERPROFILE on Windows via `sys.getenv`), or null when unset.
pub fn defaultHomeDir() ?[]const u8 {
    const slice = sys.getenv("HOME") orelse return null;
    return if (slice.len == 0) null else slice;
}

/// Reads and validates `TENSORFOLD_API_KEY` through `platform/environment.zig`.
pub fn defaultApiKeyEnv() error{InvalidApiKey}!?[]const u8 {
    return sys.environment.path("TENSORFOLD_API_KEY", sys.environment.rawText("TENSORFOLD_API_KEY")) catch
        return error.InvalidApiKey;
}

fn defaultSyncFile(io: std.Io, file: std.Io.File) anyerror!void {
    try file.sync(io);
}

fn defaultOpenDir(io: std.Io, dir: std.Io.Dir, sub_path: []const u8, opts: std.Io.Dir.OpenOptions) anyerror!std.Io.Dir {
    return dir.openDir(io, sub_path, opts);
}

/// Synchronizes a directory descriptor to storage, rejecting invalid or path-only descriptors.
pub fn defaultSyncDir(dir: std.Io.Dir) anyerror!void {
    if (comptime builtin.os.tag == .windows) return;
    const rc = std.c.fsync(dir.handle);
    if (rc == 0) return;
    const e = std.c.errno(rc);
    if (e == .INVAL or e == .ROFS) return;
    return error.SyncFailed;
}

/// Compares two canonical paths respecting host filename case sensitivity.
pub fn sameCanonicalPath(lhs: []const u8, rhs: []const u8) bool {
    return if (comptime builtin.os.tag == .windows) std.ascii.eqlIgnoreCase(lhs, rhs) else std.mem.eql(u8, lhs, rhs);
}

/// Returns true if `path` is empty, has control characters, or contains a `..` component.
pub fn hasTraversal(path: []const u8) bool {
    if (path.len == 0) return true;
    for (path) |ch| if (ch < 0x20 or ch == 0x7f) return true;
    var it = std.mem.splitAny(u8, path, "/\\");
    while (it.next()) |seg| if (std.mem.eql(u8, seg, "..")) return true;
    return false;
}

fn isSep(ch: u8) bool {
    return ch == '/' or ch == '\\';
}

fn isInsideRoot(child: []const u8, root: []const u8) bool {
    const r = std.mem.trimEnd(u8, root, "/\\");
    if (r.len == 0) return child.len > 0 and isSep(child[0]);
    if (std.mem.eql(u8, child, r)) return true;
    return child.len > r.len and std.mem.startsWith(u8, child, r) and isSep(child[r.len]);
}

fn dirPerms() std.Io.File.Permissions {
    return if (comptime builtin.os.tag == .windows) .default_dir else .fromMode(0o700);
}

pub fn restrictiveFilePerms() std.Io.File.Permissions {
    return if (comptime builtin.os.tag == .windows) .default_file else .fromMode(0o600);
}

fn isMacRootFirmlink(depth: usize, seg: []const u8) bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (depth != 0) return false;
    return std.mem.eql(u8, seg, "tmp") or std.mem.eql(u8, seg, "var") or std.mem.eql(u8, seg, "etc");
}

fn isSymlinkSegment(io: std.Io, cur: std.Io.Dir, seg: []const u8) bool {
    if (cur.statFile(io, seg, .{ .follow_symlinks = false })) |info| {
        return info.kind == .sym_link;
    } else |_| {}
    var link_buf: [256]u8 = undefined;
    if (cur.readLink(io, seg, &link_buf)) |_| {
        return true;
    } else |re| switch (re) {
        error.NameTooLong, error.SymLinkLoop => return true,
        else => {},
    }
    if (comptime builtin.os.tag == .windows) {
        if (cur.stat(io)) |info| {
            if (info.kind == .sym_link) return true;
        } else |_| {}
    }
    return false;
}

fn classifyNonDir(io: std.Io, cur: std.Io.Dir, seg: []const u8) anyerror {
    return if (isSymlinkSegment(io, cur, seg)) error.SymlinkEscape else error.NotAFile;
}

fn classifyUnexpected(io: std.Io, cur: std.Io.Dir, seg: []const u8) anyerror {
    return if (isSymlinkSegment(io, cur, seg)) error.SymLinkLoop else error.Unexpected;
}

fn classifyOpenDirError(io: std.Io, cur: std.Io.Dir, seg: []const u8, allow_mac_root: bool, e: anyerror) anyerror {
    return switch (e) {
        error.SymLinkLoop => error.SymlinkEscape,
        error.NotDir => classifyNonDir(io, cur, seg),
        error.Unexpected => if (allow_mac_root) e else classifyUnexpected(io, cur, seg),
        else => e,
    };
}

fn rejectSymlinkDir(io: std.Io, dir: std.Io.Dir) !void {
    if (comptime builtin.os.tag != .windows) return;
    const info = dir.stat(io) catch return;
    if (info.kind == .sym_link) return error.SymlinkEscape;
}

fn checkLeafNoFollow(io: std.Io, parent: std.Io.Dir, leaf: []const u8) !void {
    if (parent.statFile(io, leaf, .{ .follow_symlinks = false })) |info| {
        if (info.kind == .sym_link) return error.SymlinkEscape;
        if (info.kind != .file) return error.NotAFile;
    } else |e| switch (e) {
        error.FileNotFound => {},
        error.Unexpected => return classifyUnexpected(io, parent, leaf),
        else => return e,
    }
}

pub const StepDir = struct { dir: std.Io.Dir, can_sync: bool };

fn requireParentSync(cur: std.Io.Dir, cur_can_sync: bool, hooks: Hooks) !void {
    if (!cur_can_sync) return error.SyncFailed;
    try hooks.sync_dir(cur);
}

/// Descends one path component without following symlinks and enforces mandatory parent sync.
pub fn openNoFollowStep(
    io: std.Io,
    cur: std.Io.Dir,
    cur_can_sync: bool,
    seg: []const u8,
    allow_mac_root: bool,
    create: bool,
    need_sync_fd: bool,
    sync_parent_always: bool,
    hooks: Hooks,
) !?StepDir {
    const want_iter = need_sync_fd or create;
    const opts: std.Io.Dir.OpenOptions = .{ .follow_symlinks = allow_mac_root, .iterate = want_iter };
    if (hooks.open_dir(io, cur, seg, opts)) |next| {
        errdefer next.close(io);
        if (!allow_mac_root) try rejectSymlinkDir(io, next);
        if (sync_parent_always) try requireParentSync(cur, cur_can_sync, hooks);
        return .{ .dir = next, .can_sync = want_iter };
    } else |e| switch (e) {
        error.AccessDenied => {
            if (!need_sync_fd and want_iter) {
                const next = hooks.open_dir(io, cur, seg, .{ .follow_symlinks = allow_mac_root, .iterate = false }) catch |ae|
                    return classifyOpenDirError(io, cur, seg, allow_mac_root, ae);
                errdefer next.close(io);
                if (!allow_mac_root) try rejectSymlinkDir(io, next);
                if (sync_parent_always) try requireParentSync(cur, cur_can_sync, hooks);
                return .{ .dir = next, .can_sync = false };
            }
            return e;
        },
        error.FileNotFound => {
            if (!create) return null;
            var created = true;
            cur.createDir(io, seg, dirPerms()) catch |ce| switch (ce) {
                error.PathAlreadyExists => created = false,
                else => return ce,
            };
            errdefer if (created) cur.deleteDir(io, seg) catch {};
            const child = hooks.open_dir(io, cur, seg, opts) catch |oe|
                return classifyOpenDirError(io, cur, seg, allow_mac_root, oe);
            errdefer child.close(io);
            if (!allow_mac_root) try rejectSymlinkDir(io, child);
            if (created or sync_parent_always) try requireParentSync(cur, cur_can_sync, hooks);
            return .{ .dir = child, .can_sync = want_iter };
        },
        else => return classifyOpenDirError(io, cur, seg, allow_mac_root, e),
    }
}

/// Walks every ancestor component with `follow_symlinks = false` and retains the parent Dir handle.
pub fn openPinned(
    a: Allocator,
    io: std.Io,
    home_dir: ?[]const u8,
    path: []const u8,
    under_home: bool,
    create_dirs: bool,
    sync_state_parent: bool,
    hooks: Hooks,
) !PinnedTarget {
    if (hasTraversal(path)) return error.PathTraversal;
    const cwd = std.Io.Dir.cwd();
    const use_home = under_home or (home_dir != null and std.fs.path.isAbsolute(path) and isInsideRoot(path, home_dir.?));
    var rel: []const u8 = path;
    var walking_from_fs_root = false;
    var win_disk: []const u8 = "";

    if (use_home) {
        const home = home_dir orelse return error.MissingHome;
        const trimmed = std.mem.trimEnd(u8, home, "/\\");
        if (!isInsideRoot(path, trimmed) or path.len <= trimmed.len) return error.PathTraversal;
        rel = std.mem.trimStart(u8, path[trimmed.len..], "/\\");
    } else if (std.fs.path.isAbsolute(path)) {
        walking_from_fs_root = true;
        if (comptime builtin.os.tag == .windows) {
            win_disk = std.fs.path.diskDesignator(path);
            rel = std.mem.trimStart(u8, path[win_disk.len..], "/\\");
        } else {
            rel = std.mem.trimStart(u8, path, "/");
        }
    }

    var segs: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitAny(u8, rel, "/\\");
    while (it.next()) |seg| if (seg.len > 0 and !std.mem.eql(u8, seg, ".")) try segs.append(a, seg);
    if (segs.items.len == 0) return error.NotAFile;
    const leaf = segs.items[segs.items.len - 1];
    const root_needs_sync = segs.items.len == 1 or create_dirs;

    var cur: std.Io.Dir = cwd;
    var owns_cur = false;
    var cur_can_sync = root_needs_sync;
    if (use_home) {
        cur = cwd.openDir(io, home_dir.?, .{ .follow_symlinks = true, .iterate = root_needs_sync }) catch return error.MissingHome;
        owns_cur = true;
    } else if (walking_from_fs_root) {
        if (comptime builtin.os.tag == .windows) {
            const root_str = try std.fmt.allocPrint(a, "{s}\\", .{win_disk});
            cur = cwd.openDir(io, root_str, .{ .follow_symlinks = true, .iterate = root_needs_sync }) catch return error.NotAFile;
        } else {
            cur = cwd.openDir(io, "/", .{ .follow_symlinks = false, .iterate = root_needs_sync }) catch return error.NotAFile;
        }
        owns_cur = true;
    } else if (root_needs_sync) {
        cur = cwd.openDir(io, ".", .{ .iterate = true }) catch return error.NotAFile;
        owns_cur = true;
    } else {
        cur_can_sync = false;
    }
    errdefer if (owns_cur) cur.close(io);

    for (segs.items[0 .. segs.items.len - 1], 0..) |seg, depth| {
        const allow_mac = walking_from_fs_root and isMacRootFirmlink(depth, seg);
        const is_leaf_parent = depth + 1 == segs.items.len - 1;
        const is_state_grandparent = sync_state_parent and depth + 2 == segs.items.len - 1;
        const need_sync_fd = is_leaf_parent or is_state_grandparent;
        const sync_parent = sync_state_parent and is_leaf_parent;
        const maybe_next = try openNoFollowStep(io, cur, cur_can_sync, seg, allow_mac, create_dirs, need_sync_fd, sync_parent, hooks);
        const next = maybe_next orelse {
            const real_base = cur.realPathFileAlloc(io, ".", a) catch path;
            var parts: std.ArrayList([]const u8) = .empty;
            try parts.append(a, real_base);
            try parts.appendSlice(a, segs.items[depth..]);
            const canon = try std.fs.path.join(a, parts.items);
            if (owns_cur) cur.close(io);
            owns_cur = false;
            return .{ .parent = null, .owns_parent = false, .leaf = leaf, .canonical_key = canon };
        };
        if (owns_cur) cur.close(io);
        cur = next.dir;
        cur_can_sync = next.can_sync;
        owns_cur = true;
    }

    try checkLeafNoFollow(io, cur, leaf);

    const real_parent = cur.realPathFileAlloc(io, ".", a) catch path;
    const canon = try std.fs.path.join(a, &.{ real_parent, leaf });
    return .{ .parent = cur, .owns_parent = owns_cur, .leaf = leaf, .canonical_key = canon };
}

/// Reads an existing regular file relative to `pinned.parent` without following symlinks.
pub fn readPinned(a: Allocator, io: std.Io, pinned: *const PinnedTarget) !ReadResult {
    const parent = pinned.parent orelse return .{ .bytes = null, .perms = null };
    const f = parent.openFile(io, pinned.leaf, .{ .follow_symlinks = false, .allow_directory = false }) catch |e| switch (e) {
        error.FileNotFound => return .{ .bytes = null, .perms = null },
        error.SymLinkLoop => return error.SymlinkEscape,
        error.IsDir => return classifyNonDir(io, parent, pinned.leaf),
        error.Unexpected => return classifyUnexpected(io, parent, pinned.leaf),
        else => return e,
    };
    defer f.close(io);
    const info = try f.stat(io);
    if (info.kind == .sym_link) return error.SymlinkEscape;
    if (info.kind != .file) return error.NotAFile;
    const len = std.math.cast(usize, info.size) orelse return error.MalformedJson;
    if (len > 4 << 20) return error.MalformedJson;
    const buf = try a.alloc(u8, len);
    if (len == 0) return .{ .bytes = buf, .perms = info.permissions };
    return .{ .bytes = buf[0..try f.readPositionalAll(io, buf, 0)], .perms = info.permissions };
}

/// Atomically writes via sibling exclusive temp file, distinguishing pre- and post-rename sync errors.
pub fn writePinnedAtomic(
    a: Allocator,
    io: std.Io,
    pinned: *const PinnedTarget,
    data: []const u8,
    existing_perms: ?std.Io.File.Permissions,
    hooks: Hooks,
) !void {
    const parent = pinned.parent orelse return error.NotAFile;
    try checkLeafNoFollow(io, parent, pinned.leaf);
    const target_perms = existing_perms orelse restrictiveFilePerms();
    const now_ns: u64 = @truncate(@as(u96, @bitCast(std.Io.Clock.awake.now(io).toNanoseconds())));
    var attempt: usize = 0;
    while (attempt < 32) : (attempt += 1) {
        const seq = atomic_serial.fetchAdd(1, .monotonic);
        const tmp_name = try std.fmt.allocPrint(a, ".{s}.tensorfold.{x}.{d}.tmp", .{ pinned.leaf, now_ns, seq });
        const file = parent.createFile(io, tmp_name, .{
            .exclusive = true,
            .truncate = true,
            .permissions = restrictiveFilePerms(),
        }) catch |e| switch (e) {
            error.PathAlreadyExists => continue,
            else => return e,
        };
        var closed = false;
        var renamed = false;
        errdefer {
            if (!closed) file.close(io);
            if (!renamed) parent.deleteFile(io, tmp_name) catch {};
        }
        try file.writeStreamingAll(io, data);
        // POSIX permission bits are preserved via fchmod; ACL/uid transfer stays outside unprivileged rename.
        if (comptime builtin.os.tag != .windows) {
            try file.setPermissions(io, .fromMode(target_perms.toMode() & 0o777));
        }
        try hooks.sync_file(io, file);
        file.close(io);
        closed = true;
        // Re-check leaf before renameat (POSIX has no RENAME_NOFOLLOW_DST against concurrent leaf swaps).
        try checkLeafNoFollow(io, parent, pinned.leaf);
        try parent.rename(tmp_name, parent, pinned.leaf, io);
        renamed = true;
        hooks.sync_dir(parent) catch return error.PostRenameSyncFailed;
        return;
    }
    return error.PathAlreadyExists;
}
