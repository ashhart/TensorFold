//! A model argument as a checkpoint directory, resolved through the shared cache walk in core.hub_cache.
const std = @import("std");
const Allocator = std.mem.Allocator;
const cache = @import("hub_cache");

/// ``owner/name`` with Hugging Face's allowed characters.
pub const isRepoId = cache.isRepoIdLike;

pub const isDir = cache.isDir;

/// The checkpoint dir for ``model`` (allowing ``name@revision``), or null with ``problem`` set (cache-only).
pub fn resolve(a: Allocator, io: std.Io, environ: ?*const std.process.Environ.Map, model: []const u8, problem: *[]const u8) !?[]const u8 {
    const home = if (environ) |e| e.get("HOME") orelse e.get("USERPROFILE") orelse "" else ""; // Windows sets USERPROFILE
    const expanded = if (std.mem.startsWith(u8, model, "~/")) try std.fs.path.join(a, &.{ home, model[2..] }) else model;
    if (isDir(io, expanded)) return expanded;
    if (@import("gguf_refusal.zig").forPath(expanded)) |why| {
        problem.* = why;
        return null;
    }
    const at = std.mem.indexOfScalar(u8, model, '@');
    const repo_id = if (at) |i| model[0..i] else model;
    const revision = if (at) |i| model[i + 1 ..] else null;
    if (!isRepoId(repo_id)) {
        problem.* = try std.fmt.allocPrint(a, "{s} is neither a directory nor a Hugging Face repo id (owner/name)", .{model});
        return null;
    }
    const hub = try cache.cacheDir(a, environ, null);
    if (revision != null and (revision.?.len == 0 or !cache.revisionOk(revision.?))) {
        problem.* = try std.fmt.allocPrint(a, "{s} does not name a revision: a branch, tag or sha of letters, digits, '-', '_' and '.'", .{model});
        return null;
    }
    if (try cache.cachedSnapshotRev(a, io, hub, repo_id, revision)) |snapshot| return snapshot;
    problem.* = try std.fmt.allocPrint(a, "{s} is not in the Hugging Face cache; the native engine does not download: run tensorfold pull {s} first", .{ model, model });
    return null;
}

/// The name a server answers to: --name, else the repo's or directory's last part.
pub fn servedName(name: []const u8, model: []const u8, dir: []const u8) []const u8 {
    if (name.len > 0) return name;
    const spec = if (std.mem.indexOfScalar(u8, model, '@')) |i| model[0..i] else model;
    const source = if (isRepoId(spec)) std.mem.trimEnd(u8, spec, "/") else std.mem.trimEnd(u8, dir, "/");
    return std.fs.path.basename(source);
}

test "repo ids" {
    try std.testing.expect(isRepoId("TensorFold/Qwen3.8-27B-MLX-4bit"));
    try std.testing.expect(!isRepoId("/models/x") and !isRepoId("a/b/c") and !isRepoId("plain"));
    try std.testing.expectEqualStrings("x", servedName("", "/models/x/", "/models/x/"));
}

test "resolve: REPO@REVISION picks a ref's snapshot and a snapshot sha" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const hub = try std.fmt.allocPrint(a, ".tf-resolve-test-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, hub) catch {};
    const w = std.Io.Dir.cwd();
    const sha_main = "0123456789abcdef0123456789abcdef01234567";
    const sha_tag = "fedcba9876543210fedcba9876543210fedcba98";
    for ([_][]const u8{ sha_main, sha_tag }) |sha| {
        const dir = try std.fs.path.join(a, &.{ hub, "models--Org--Name/snapshots", sha });
        try w.createDirPath(io, dir);
        try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "config.json" }), .data = "{\"model_type\": \"test\"}" });
    }
    const sha_empty = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    try w.createDirPath(io, try std.fs.path.join(a, &.{ hub, "models--Org--Name/snapshots", sha_empty }));
    try w.createDirPath(io, try std.fs.path.join(a, &.{ hub, "models--Org--Name/refs" }));
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ hub, "models--Org--Name/refs/main" }), .data = sha_main ++ "\n" });
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ hub, "models--Org--Name/refs/v2.1" }), .data = sha_tag ++ "\n" });
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ hub, "models--Org--Name/refs/v3" }), .data = sha_empty ++ "\n" });
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_HUB_CACHE", hub);
    var problem: []const u8 = "";
    const plain = (try resolve(a, io, &env, "Org/Name", &problem)).?;
    try std.testing.expect(std.mem.endsWith(u8, plain, sha_main));
    const tagged = (try resolve(a, io, &env, "Org/Name@v2.1", &problem)).?;
    try std.testing.expect(std.mem.endsWith(u8, tagged, sha_tag));
    const by_sha = (try resolve(a, io, &env, "Org/Name@" ++ sha_tag, &problem)).?;
    try std.testing.expect(std.mem.endsWith(u8, by_sha, sha_tag));
    try std.testing.expect((try resolve(a, io, &env, "Org/Name@nope/../other", &problem)) == null);
    try std.testing.expect(problem.len > 0);
    // A sha or ref naming an empty snapshot refuses like the fallback walk: no config.json, no serve.
    try std.testing.expect((try resolve(a, io, &env, "Org/Name@v3", &problem)) == null);
    try std.testing.expect((try resolve(a, io, &env, "Org/Name@" ++ sha_empty, &problem)) == null);
    // "." and ".." are not revisions even though either path joins onto a real directory (snapshots itself).
    try std.testing.expect((try resolve(a, io, &env, "Org/Name@.", &problem)) == null);
    try std.testing.expect((try resolve(a, io, &env, "Org/Name@..", &problem)) == null);
    try std.testing.expectEqualStrings("Name", servedName("", "Org/Name@v2.1", tagged));
}

test "resolve: without refs/main the newest snapshot with a config serves" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const hub = try std.fmt.allocPrint(a, ".tf-resolve-fallback-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, hub) catch {};
    const w = std.Io.Dir.cwd();
    const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const dir = try std.fs.path.join(a, &.{ hub, "models--Org--Cache/snapshots", sha });
    try w.createDirPath(io, dir);
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "config.json" }), .data = "{\"model_type\": \"test\"}" });
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_HUB_CACHE", hub);
    var problem: []const u8 = "";
    const found = (try resolve(a, io, &env, "Org/Cache", &problem)).?;
    try std.testing.expect(std.mem.endsWith(u8, found, sha));
    problem = "";
    try std.testing.expect((try resolve(a, io, &env, "Org/Absent", &problem)) == null);
    try std.testing.expect(std.mem.indexOf(u8, problem, "tensorfold pull") != null);
}
