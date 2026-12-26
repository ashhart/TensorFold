//! Contained file resolution, Hugging Face Hub blob symlink validation, and non-blocking regular-file checks.

const std = @import("std");

/// Validates that `rel` is a safe relative POSIX path with no traversal, backslashes, or NUL bytes.
pub fn validateSafeRelPath(rel: []const u8) !void {
    if (rel.len == 0 or rel[0] == '/') return error.UnsafeShardPath;
    for (rel) |c| {
        if (c == 0 or c == '\\') return error.UnsafeShardPath;
    }
    var segs = std.mem.splitScalar(u8, rel, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) {
            return error.UnsafeShardPath;
        }
    }
}

fn isWithin(real: []const u8, root_real: []const u8) bool {
    if (!std.mem.startsWith(u8, real, root_real)) return false;
    return real.len == root_real.len or real[root_real.len] == std.fs.path.sep;
}

fn joinLexical(a: std.mem.Allocator, base: []const u8, target: []const u8) ![]u8 {
    if (std.fs.path.isAbsolute(target)) return std.fs.path.resolve(a, &.{target});
    return std.fs.path.resolve(a, &.{ base, target });
}

fn lstatKind(io: std.Io, path: []const u8) ?std.Io.File.Kind {
    const st = std.Io.Dir.cwd().statFile(io, path, .{ .follow_symlinks = false }) catch return null;
    return st.kind;
}

/// Allows canonical Hugging Face Hub snapshot symlinks (1-hop `<repo>/blobs/<etag>`).
fn isHfHubSnapshotBlob(a: std.mem.Allocator, io: std.Io, root_real: []const u8, dir: []const u8, rel: []const u8, cand_path: []const u8, cand_real: []const u8) bool {
    if (lstatKind(io, cand_path) != .sym_link) return false;

    const snaps_dir = std.fs.path.dirname(root_real) orelse return false;
    if (!std.mem.eql(u8, std.fs.path.basename(snaps_dir), "snapshots")) return false;
    const repo_dir = std.fs.path.dirname(snaps_dir) orelse return false;

    // Reject any symlinked interior subdirectory strictly inside `dir` (while allowing `dir` itself to be a symlink).
    var walk = a.dupe(u8, dir) catch return false;
    var segs = std.mem.splitScalar(u8, rel, '/');
    while (segs.next()) |seg| {
        if (segs.peek() == null) break;
        walk = std.fs.path.join(a, &.{ walk, seg }) catch return false;
        if (lstatKind(io, walk) == .sym_link) return false;
    }

    const cand_parent = std.fs.path.dirname(cand_path) orelse return false;
    const cur_res = std.Io.Dir.cwd().realPathFileAlloc(io, cand_parent, a) catch return false;
    if (!isWithin(cur_res, root_real)) return false;

    const repo_blobs_raw = std.fs.path.join(a, &.{ repo_dir, "blobs" }) catch return false;
    if (lstatKind(io, repo_blobs_raw) != .directory) return false;
    const repo_blobs_res = std.Io.Dir.cwd().realPathFileAlloc(io, repo_blobs_raw, a) catch return false;

    var link1_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n1 = std.Io.Dir.cwd().readLink(io, cand_path, &link1_buf) catch return false;
    const hop1 = joinLexical(a, cur_res, link1_buf[0..n1]) catch return false;
    const hop1_parent = std.fs.path.dirname(hop1) orelse return false;
    const hop1_parent_res = std.Io.Dir.cwd().realPathFileAlloc(io, hop1_parent, a) catch return false;
    if (!std.mem.eql(u8, hop1_parent_res, repo_blobs_res)) return false;

    const hop1_kind = lstatKind(io, hop1) orelse return false;
    if (hop1_kind == .file) {
        const hop1_real = std.Io.Dir.cwd().realPathFileAlloc(io, hop1, a) catch return false;
        return std.mem.eql(u8, cand_real, hop1_real);
    }
    return false;
}

/// Resolves `rel` under `dir`, enforces containment (plus HF Hub blobs), and stats regular-file kind before open.
pub fn resolveContainedRegularFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    root_real: []const u8,
    dir: []const u8,
    rel: []const u8,
) ![:0]u8 {
    try validateSafeRelPath(rel);
    const joined = try std.fs.path.join(gpa, &.{ dir, rel });
    defer gpa.free(joined);
    const real = std.Io.Dir.cwd().realPathFileAlloc(io, joined, gpa) catch return error.MissingShard;
    errdefer gpa.free(real);

    if (!isWithin(real, root_real)) {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        if (!isHfHubSnapshotBlob(arena.allocator(), io, root_real, dir, rel, joined, real)) {
            return error.PathEscape;
        }
    }

    // Stat before open so a FIFO or special device cannot block the reader indefinitely.
    const st = std.Io.Dir.cwd().statFile(io, real, .{}) catch return error.MissingShard;
    if (st.kind != .file) return error.MissingShard;
    return real;
}

test "utq paths: accepts direct Hub blobs and rejects chained and external links" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // 1-hop classic HF Hub layout: <cache>/models--org--m/snapshots/<rev>/x -> ../../blobs/<etag>
    try tmp.dir.createDirPath(io, "hub/models--org--m/blobs");
    try tmp.dir.createDirPath(io, "hub/models--org--m/snapshots/rev1");
    try tmp.dir.writeFile(io, .{ .sub_path = "hub/models--org--m/blobs/etag1", .data = "ok1" });
    tmp.dir.symLink(io, "../../blobs/etag1", "hub/models--org--m/snapshots/rev1/a.json", .{}) catch return error.SkipZigTest;

    // 2-hop shared Xet blob layout: snapshots/<rev>/b.json -> ../../blobs/etag2 -> ../../blobs/ab/<64-hex>
    const h64 = "ab0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd";
    try tmp.dir.createDirPath(io, "hub/blobs/ab");
    try tmp.dir.writeFile(io, .{ .sub_path = "hub/blobs/.huggingface-shared-blobs", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hub/blobs/ab/" ++ h64, .data = "ok2" });
    tmp.dir.symLink(io, "../../blobs/ab/" ++ h64, "hub/models--org--m/blobs/etag2", .{}) catch return error.SkipZigTest;
    tmp.dir.symLink(io, "../../blobs/etag2", "hub/models--org--m/snapshots/rev1/b.json", .{}) catch return error.SkipZigTest;

    // Plain external symlink outside blobs/ must still be rejected with PathEscape.
    try tmp.dir.writeFile(io, .{ .sub_path = "outside.json", .data = "secret" });
    tmp.dir.symLink(io, "../../../../outside.json", "hub/models--org--m/snapshots/rev1/escape.json", .{}) catch return error.SkipZigTest;

    // Directory named like a config must be rejected before open.
    try tmp.dir.createDirPath(io, "hub/models--org--m/snapshots/rev1/subdir_not_file");

    const snap = try tmp.dir.realPathFileAlloc(io, "hub/models--org--m/snapshots/rev1", gpa);
    defer gpa.free(snap);

    const r1 = try resolveContainedRegularFile(gpa, io, snap, snap, "a.json");
    defer gpa.free(r1);
    try std.testing.expectError(error.PathEscape, resolveContainedRegularFile(gpa, io, snap, snap, "b.json"));
    try std.testing.expectError(error.PathEscape, resolveContainedRegularFile(gpa, io, snap, snap, "escape.json"));
    try std.testing.expectError(error.MissingShard, resolveContainedRegularFile(gpa, io, snap, snap, "subdir_not_file"));
}
