//! The Hugging Face cache on disk; cli/hub.zig and server/hub.zig share this walk so they refuse the same names.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// The value of `name` in `env`, or null when it is unset or there is no environment.
pub fn envValue(env: ?*const std.process.Environ.Map, name: []const u8) ?[]const u8 {
    return if (env) |m| m.get(name) else null;
}

/// The home directory: HOME, else USERPROFILE (Windows sets USERPROFILE, not HOME).
pub fn homeDir(env: ?*const std.process.Environ.Map) ?[]const u8 {
    return envValue(env, "HOME") orelse envValue(env, "USERPROFILE");
}

/// HF_HUB_CACHE, or HF_HOME/hub, or the default cache under the home directory.
pub fn cacheDir(a: Allocator, env: ?*const std.process.Environ.Map, override: ?[]const u8) ![]const u8 {
    if (override) |o| return o;
    if (envValue(env, "HF_HUB_CACHE")) |c| return c;
    if (envValue(env, "HF_HOME")) |h| return std.fs.path.join(a, &.{ h, "hub" });
    return std.fs.path.join(a, &.{ homeDir(env) orelse "", ".cache", "huggingface", "hub" });
}

/// The setting that chose cacheDir's folder, in cacheDir's order, for a message naming a folder that cannot be made.
pub fn cacheSource(env: ?*const std.process.Environ.Map, override: ?[]const u8) []const u8 {
    if (override != null) return "the cache folder given to this command";
    if (envValue(env, "HF_HUB_CACHE") != null) return "HF_HUB_CACHE";
    if (envValue(env, "HF_HOME") != null) return "HF_HOME";
    return "HOME (the default ~/.cache/huggingface/hub)";
}

/// The first leading part of `path` that exists but is not a folder: why a folder under it fails with NotDir.
pub fn blockedBy(a: Allocator, io: std.Io, path: []const u8) !?[]const u8 {
    var end: usize = 0;
    while (end < path.len) {
        end += 1;
        while (end < path.len and !std.fs.path.isSep(path[end])) end += 1;
        const stat = std.Io.Dir.cwd().statFile(io, path[0..end], .{}) catch |e| switch (e) {
            error.FileNotFound => return null,
            else => continue,
        };
        if (stat.kind != .directory) return try a.dupe(u8, path[0..end]);
    }
    return null;
}

/// The repo's cache folder name: models--org--name.
pub fn repoDirName(a: Allocator, repo: []const u8) ![]const u8 {
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return error.BadRepoId;
    return std.fmt.allocPrint(a, "models--{s}--{s}", .{ repo[0..slash], repo[slash + 1 ..] });
}

/// A git sha: 40 hex characters, the only strings ever joined into a cache path.
pub fn hexSha(text: []const u8) bool {
    if (text.len != 40) return false;
    for (text) |ch| {
        const ok = (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F');
        if (!ok) return false;
    }
    return true;
}

/// A branch, tag or sha as one URL path segment: letters, digits, '-', '_' and '.', never "." or "..".
pub fn revisionOk(text: []const u8) bool {
    if (text.len == 0 or std.mem.eql(u8, text, ".") or std.mem.indexOf(u8, text, "..") != null) return false;
    for (text) |ch| {
        const ok = std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.';
        if (!ok) return false;
    }
    return true;
}

/// The cached snapshot serving `repo`: refs/main's revision, else the newest snapshot with a config.json.
pub fn cachedSnapshot(a: Allocator, io: std.Io, hub: []const u8, repo: []const u8) !?[]const u8 {
    return cachedSnapshotRev(a, io, hub, repo, null);
}

/// The cached snapshot at one explicit revision, or the ordinary main/newest lookup when revision is null.
pub fn cachedSnapshotRev(a: Allocator, io: std.Io, hub: []const u8, repo: []const u8, revision: ?[]const u8) !?[]const u8 {
    const dir_name = try repoDirName(a, repo);
    const root = try std.fs.path.join(a, &.{ hub, dir_name });
    const snapshots = try std.fs.path.join(a, &.{ root, "snapshots" });
    if (revision) |requested| {
        if (!revisionOk(requested)) return null;
        if (readSmall(a, io, try std.fs.path.join(a, &.{ root, "refs", requested }))) |ref| {
            const rev = std.mem.trim(u8, ref, " \r\n");
            if (hexSha(rev)) {
                const snapshot = try std.fs.path.join(a, &.{ snapshots, rev });
                if (hasConfig(a, io, snapshot)) return snapshot;
            }
        }
        const snapshot = try std.fs.path.join(a, &.{ snapshots, requested });
        return if (hasConfig(a, io, snapshot)) snapshot else null;
    }
    if (readSmall(a, io, try std.fs.path.join(a, &.{ root, "refs", "main" }))) |ref| {
        const rev = std.mem.trim(u8, ref, " \r\n");
        // The ref names the snapshot dir: only a 40-hex git sha is ever joined into a cache path.
        if (hexSha(rev)) {
            const snapshot = try std.fs.path.join(a, &.{ root, "snapshots", rev });
            if (isDir(io, snapshot)) return snapshot;
        }
    }
    var dir = std.Io.Dir.cwd().openDir(io, snapshots, .{ .iterate = true }) catch return null;
    defer dir.close(io);
    var newest: ?[]const u8 = null;
    var newest_mtime: ?std.Io.Timestamp = null;
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .directory) continue;
        const snapshot = try std.fs.path.join(a, &.{ snapshots, e.name });
        if (@import("checkpoint_config").optional(a, io, snapshot) == null) continue;
        const st = std.Io.Dir.cwd().statFile(io, snapshot, .{}) catch continue;
        if (newest_mtime == null or st.mtime.nanoseconds > newest_mtime.?.nanoseconds) {
            newest_mtime = st.mtime;
            newest = snapshot;
        }
    }
    return newest;
}

/// ``owner/name`` shape, without consulting the filesystem.
pub fn isRepoIdLike(text: []const u8) bool {
    const slash = std.mem.indexOfScalar(u8, text, '/') orelse return false;
    if (std.mem.lastIndexOfScalar(u8, text, '/') != slash) return false;
    if (slash == 0 or slash == text.len - 1) return false;
    for ([_][]const u8{ text[0..slash], text[slash + 1 ..] }) |part| {
        if (part.len > 96) return false;
        for (part) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.')) return false;
    }
    return true;
}

pub fn isDir(io: std.Io, path: []const u8) bool {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    dir.close(io);
    return true;
}

/// A snapshot serves only when it holds a readable config.json: the bar the fallback walk applies.
fn hasConfig(a: Allocator, io: std.Io, snapshot: []const u8) bool {
    return isDir(io, snapshot) and @import("checkpoint_config").optional(a, io, snapshot) != null;
}

fn readSmall(a: Allocator, io: std.Io, path: []const u8) ?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch null;
}
