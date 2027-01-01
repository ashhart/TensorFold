//! A model argument as a checkpoint directory: a path, or a Hugging Face repo id already in the local cache.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// ``owner/name`` with Hugging Face's allowed characters.
pub fn isRepoId(text: []const u8) bool {
    const slash = std.mem.indexOfScalar(u8, text, '/') orelse return false;
    if (std.mem.lastIndexOfScalar(u8, text, '/') != slash) return false;
    for ([_][]const u8{ text[0..slash], text[slash + 1 ..] }) |part| {
        if (part.len == 0 or part.len > 96) return false;
        if (std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..") or std.mem.indexOf(u8, part, "..") != null) return false;
        for (part) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.')) return false;
    }
    return true;
}

pub fn isDir(io: std.Io, path: []const u8) bool {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    dir.close(io);
    return true;
}

/// A 40-hex git sha, the only text a cached ref may name.
fn hexSha(text: []const u8) bool {
    if (text.len != 40) return false;
    for (text) |ch| if (!((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F'))) return false;
    return true;
}

/// A small cache file's contents, or null when absent.
fn readSmall(a: Allocator, io: std.Io, path: []const u8) ?[]const u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256)) catch null;
}

/// The newest snapshot directory holding a config.json, for a cache with no refs/main.
fn newestSnapshot(a: Allocator, io: std.Io, snapshots: []const u8) !?[]const u8 {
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

/// The checkpoint directory for ``model``, or null with ``problem`` set (no downloads: the cache must hold it).
pub fn resolve(a: Allocator, io: std.Io, environ: ?*const std.process.Environ.Map, model: []const u8, problem: *[]const u8) !?[]const u8 {
    const home = if (environ) |e| e.get("HOME") orelse e.get("USERPROFILE") orelse "" else ""; // Windows sets USERPROFILE
    const expanded = if (std.mem.startsWith(u8, model, "~/")) try std.fs.path.join(a, &.{ home, model[2..] }) else model;
    if (isDir(io, expanded)) return expanded;
    if (@import("gguf_refusal.zig").isGguf(expanded)) {
        if (try @import("gguf_refusal.zig").admitPath(a, io, expanded, problem)) return expanded;
        return null;
    }
    if (@import("tfimage_loader.zig").isTfimage(expanded)) {
        if (try @import("tfimage_loader.zig").admitPath(a, io, expanded, problem)) return expanded;
        return null;
    }
    const at = std.mem.indexOfScalar(u8, model, '@');
    const id = if (at) |i| model[0..i] else model;
    const wanted = if (at) |i| model[i + 1 ..] else null;
    const revision_ok = wanted == null or @import("checkpoint_config").index.revisionOk(wanted.?);
    if (!isRepoId(id) or !revision_ok) {
        problem.* = try std.fmt.allocPrint(a, "{s} is neither a directory nor a Hugging Face repo id (owner/name[@revision])", .{model});
        return null;
    }
    const get = struct {
        fn f(env: ?*const std.process.Environ.Map, name: []const u8) ?[]const u8 {
            return if (env) |e| e.get(name) else null;
        }
    }.f;
    const hub = get(environ, "HF_HUB_CACHE") orelse if (get(environ, "HF_HOME")) |h| try std.fs.path.join(a, &.{ h, "hub" }) else try std.fs.path.join(a, &.{ home, ".cache", "huggingface", "hub" });
    const slash = std.mem.indexOfScalar(u8, id, '/') orelse return null;
    const repo = try std.fmt.allocPrint(a, "models--{s}--{s}", .{ id[0..slash], id[slash + 1 ..] });
    const snapshots = try std.fs.path.join(a, &.{ hub, repo, "snapshots" });
    if (wanted) |w| {
        if (!hexSha(w)) if (readSmall(a, io, try std.fs.path.join(a, &.{ hub, repo, "refs", w }))) |ref| {
            const rev = std.mem.trim(u8, ref, " \r\n");
            if (hexSha(rev)) {
                const snapshot = try std.fs.path.join(a, &.{ snapshots, rev });
                if (isDir(io, snapshot)) return snapshot;
            }
        };
        const snapshot = try std.fs.path.join(a, &.{ snapshots, w });
        if (isDir(io, snapshot)) return snapshot;
        problem.* = try std.fmt.allocPrint(a, "{s}@{s} is not in the Hugging Face cache; the native engine does not download: run tensorfold pull {s}@{s} first", .{ id, w, id, w });
        return null;
    }
    const ref_path = try std.fs.path.join(a, &.{ hub, repo, "refs", "main" });
    const ref = std.Io.Dir.cwd().readFileAlloc(io, ref_path, a, .limited(256)) catch {
        const snapshot = try newestSnapshot(a, io, snapshots) orelse {
            problem.* = try std.fmt.allocPrint(a, "{s} is not in the Hugging Face cache; the native engine does not download: run tensorfold pull {s} first", .{ id, id });
            return null;
        };
        return snapshot;
    };
    const rev = std.mem.trim(u8, ref, " \r\n");
    // The ref names the snapshot dir: only a 40-hex git sha is ever joined into a cache path.
    if (!hexSha(rev)) {
        problem.* = try std.fmt.allocPrint(a, "{s}'s cached ref does not name a revision; run tensorfold pull {s}", .{ id, id });
        return null;
    }
    const snapshot = try std.fs.path.join(a, &.{ snapshots, rev });
    if (!isDir(io, snapshot)) {
        problem.* = try std.fmt.allocPrint(a, "{s}'s cached snapshot is missing; run tensorfold pull {s}", .{ id, id });
        return null;
    }
    return snapshot;
}

/// The name a server answers to: --name, else the repo's or directory's last part.
pub fn servedName(name: []const u8, model: []const u8, dir: []const u8) []const u8 {
    if (name.len > 0) return name;
    // A model that resolved as itself is a directory: keep its name whole, '@' included.
    const local = std.mem.eql(u8, std.mem.trimEnd(u8, model, "/"), std.mem.trimEnd(u8, dir, "/"));
    const bare = if (local) model else if (std.mem.indexOfScalar(u8, model, '@')) |i| model[0..i] else model;
    const source = if (isRepoId(bare)) std.mem.trimEnd(u8, bare, "/") else std.mem.trimEnd(u8, dir, "/");
    return std.fs.path.basename(source);
}

test "repo ids" {
    try std.testing.expect(isRepoId("TensorFold/Qwen3.8-27B-MLX-4bit"));
    try std.testing.expect(!isRepoId("/models/x") and !isRepoId("a/b/c") and !isRepoId("plain"));
    try std.testing.expect(!isRepoId("../..") and !isRepoId("./.") and !isRepoId("org/..") and !isRepoId("../repo") and !isRepoId("a..b/c"));
    try std.testing.expectEqualStrings("x", servedName("", "/models/x/", "/models/x/"));
    try std.testing.expectEqualStrings("x@7b", servedName("", "models/x@7b", "models/x@7b"));
    try std.testing.expectEqualStrings("Repo", servedName("", "Org/Repo@snap2", "/h/models--Org--Repo/snapshots/abc"));
}

test "hub revisions: server rejects invalid revisions and accepts named refs" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    try tmp.dir.createDirPath(io, "models--Org--Repo/snapshots/" ++ sha);
    try tmp.dir.createDirPath(io, "models--Org--Repo/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "models--Org--Repo/refs/release-1.2_3", .data = sha ++ "\n" });
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_HUB_CACHE", root);
    var problem: []const u8 = "";
    for ([_][]const u8{ "", ".", "..", "../x", "a/b", "a\\b", ".hidden", "a..b", "a@b" }) |revision| {
        const model = try std.fmt.allocPrint(a, "Org/Repo@{s}", .{revision});
        try std.testing.expect(try resolve(a, io, &env, model, &problem) == null);
        try std.testing.expect(std.mem.indexOf(u8, problem, "repo id") != null);
    }
    const named = (try resolve(a, io, &env, "Org/Repo@release-1.2_3", &problem)).?;
    try std.testing.expectEqualStrings(try std.fs.path.join(a, &.{ root, "models--Org--Repo", "snapshots", sha }), named);
    try std.testing.expectEqualStrings("Repo", servedName("", "Org/Repo@release-1.2_3", named));
    try std.testing.expectEqualStrings(named, (try resolve(a, io, &env, named, &problem)).?);
    try tmp.dir.createDirPath(io, "models/x@7b");
    const local = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/models/x@7b", .{tmp.sub_path});
    try std.testing.expectEqualStrings(local, (try resolve(a, io, &env, local, &problem)).?);
    try std.testing.expectEqualStrings("x@7b", servedName("", local, local));
}

fn checkPinnedSnapshot(present: bool) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const sha_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const sha_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    if (present) try tmp.dir.createDirPath(io, "models--Org--Repo/snapshots/" ++ sha_a);
    try tmp.dir.createDirPath(io, "models--Org--Repo/snapshots/" ++ sha_b);
    try tmp.dir.writeFile(io, .{ .sub_path = "models--Org--Repo/snapshots/" ++ sha_b ++ "/config.json", .data = "{}" });
    try tmp.dir.createDirPath(io, "models--Org--Repo/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "models--Org--Repo/refs/" ++ sha_a, .data = sha_b ++ "\n" });
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_HUB_CACHE", root);
    var problem: []const u8 = "";
    const model = "Org/Repo@" ++ sha_a;
    const pinned = try resolve(a, io, &env, model, &problem);
    if (present) {
        try std.testing.expectEqualStrings(try std.fs.path.join(a, &.{ root, "models--Org--Repo", "snapshots", sha_a }), pinned.?);
        try std.testing.expectEqualStrings("Repo", servedName("", model, pinned.?));
    } else {
        try std.testing.expect(pinned == null);
        try std.testing.expect(std.mem.indexOf(u8, problem, model) != null);
    }
}

test "hub revisions: a full SHA ignores a conflicting cached ref" {
    try checkPinnedSnapshot(true);
}

test "hub revisions: a missing full SHA never falls back to another snapshot" {
    try checkPinnedSnapshot(false);
}

test "resolve takes REPO@REVISION and the no-refs/main fallback" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const repo = try std.fs.path.join(a, &.{ root, "models--Org--Repo" });
    const sha_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const sha_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const sha_c = "cccccccccccccccccccccccccccccccccccccccc";
    for ([_][]const u8{ sha_a, sha_b }) |sha| try std.Io.Dir.cwd().createDirPath(io, try std.fs.path.join(a, &.{ repo, "snapshots", sha }));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ repo, "snapshots", sha_b, "config.json" }), .data = "{}" });
    // The newest entry's config is a directory, not a readable file: the fallback must skip it, as info does.
    try std.Io.Dir.cwd().createDirPath(io, try std.fs.path.join(a, &.{ repo, "snapshots", sha_c, "config.json" }));
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_HUB_CACHE", root);
    var problem: []const u8 = "";
    const newest = try resolve(a, io, &env, "Org/Repo", &problem);
    try std.testing.expect(newest != null and std.mem.endsWith(u8, newest.?, sha_b));
    const pinned = try resolve(a, io, &env, try std.fmt.allocPrint(a, "Org/Repo@{s}", .{sha_a}), &problem);
    try std.testing.expect(pinned != null and std.mem.endsWith(u8, pinned.?, sha_a));
    const named = try resolve(a, io, &env, "Org/Repo@snap2", &problem);
    try std.testing.expect(named == null);
    const bad = try resolve(a, io, &env, "Org/Repo@../etc", &problem);
    try std.testing.expect(bad == null);
    const dot = try resolve(a, io, &env, "Org/Repo@.", &problem);
    try std.testing.expect(dot == null and std.mem.indexOf(u8, problem, "repo id") != null);
    const refs = try std.fs.path.join(a, &.{ repo, "refs" });
    try std.Io.Dir.cwd().createDirPath(io, refs);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ refs, "main" }), .data = sha_a });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ refs, "snap2" }), .data = sha_a });
    const main_hit = try resolve(a, io, &env, "Org/Repo", &problem);
    try std.testing.expect(main_hit != null and std.mem.endsWith(u8, main_hit.?, sha_a));
    const via_ref = try resolve(a, io, &env, "Org/Repo@snap2", &problem);
    try std.testing.expect(via_ref != null and std.mem.endsWith(u8, via_ref.?, sha_a));
}
