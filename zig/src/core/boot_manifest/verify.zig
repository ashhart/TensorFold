//! Two-tier boot-manifest cryptographic verification (fast stat+header and strict full-content) and atomic writes.
const std = @import("std");
const mf = @import("manifest.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Reason = enum {
    missing_shard,
    symlink_or_non_file,
    size_mismatch,
    mtime_mismatch,
    header_len_mismatch,
    header_hash_mismatch,
    content_hash_mismatch,
    overlapping_tensors,
    tensor_out_of_bounds,
    trailer_mismatch,
    malformed_manifest,
    io_error,
};

pub const Detail = struct {
    reason: Reason,
    shard_idx: ?u32 = null,
    tensor_idx: ?u32 = null,
};

pub const Verdict = union(enum) {
    valid: void,
    stale: Detail,
    corrupt: Detail,
};

pub const PinnedParent = struct {
    dir: Io.Dir,
    leaf: []const u8,
    owns_dir: bool,

    pub fn close(self: PinnedParent, io: Io) void {
        if (self.owns_dir) self.dir.close(io);
    }
};

/// Walks each parent segment with `follow_symlinks = false` so intermediate symlinks cannot escape.
pub fn openPinnedParent(io: Io, root_dir: Io.Dir, rel_path: []const u8) !PinnedParent {
    try mf.validateRelPath(rel_path);
    const slash = std.mem.lastIndexOfScalar(u8, rel_path, '/') orelse {
        return .{ .dir = root_dir, .leaf = rel_path, .owns_dir = false };
    };
    const parent_path = rel_path[0..slash];
    const leaf = rel_path[slash + 1 ..];
    var cur = root_dir;
    var owns = false;
    errdefer if (owns) cur.close(io);
    var it = std.mem.splitScalar(u8, parent_path, '/');
    while (it.next()) |seg| {
        const next = cur.openDir(io, seg, .{ .follow_symlinks = false }) catch |e| switch (e) {
            error.SymLinkLoop, error.NotDir => return error.SymlinkOrNotDir,
            else => return e,
        };
        if (owns) cur.close(io);
        cur = next;
        owns = true;
    }
    return .{ .dir = cur, .leaf = leaf, .owns_dir = owns };
}

const Span = struct {
    shard_idx: u32,
    tensor_idx: u32,
    start: u64,
    end: u64,
};

fn spanLess(_: void, lhs: Span, rhs: Span) bool {
    if (lhs.shard_idx != rhs.shard_idx) return lhs.shard_idx < rhs.shard_idx;
    if (lhs.start != rhs.start) return lhs.start < rhs.start;
    return lhs.tensor_idx < rhs.tensor_idx;
}

/// Checks every tensor fits inside [8 + header_len, file_size] and no non-empty tensors overlap.
pub fn verifyLayout(a: Allocator, m: mf.Manifest) Allocator.Error!Verdict {
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(a);
    try spans.ensureTotalCapacity(a, m.tensors.len);

    for (m.tensors, 0..) |tensor, idx| {
        if (tensor.shard_idx >= m.shards.len) {
            return .{ .corrupt = .{ .reason = .tensor_out_of_bounds, .tensor_idx = @intCast(idx) } };
        }
        const shard = m.shards[tensor.shard_idx];
        const data_start = std.math.add(u64, 8, shard.header_len) catch {
            return .{ .corrupt = .{ .reason = .tensor_out_of_bounds, .shard_idx = tensor.shard_idx, .tensor_idx = @intCast(idx) } };
        };
        const end = std.math.add(u64, tensor.byte_offset, tensor.byte_len) catch {
            return .{ .corrupt = .{ .reason = .tensor_out_of_bounds, .shard_idx = tensor.shard_idx, .tensor_idx = @intCast(idx) } };
        };
        if (tensor.byte_offset < data_start or end > shard.file_size) {
            return .{ .corrupt = .{ .reason = .tensor_out_of_bounds, .shard_idx = tensor.shard_idx, .tensor_idx = @intCast(idx) } };
        }
        if (tensor.byte_len > 0) {
            spans.appendAssumeCapacity(.{
                .shard_idx = tensor.shard_idx,
                .tensor_idx = @intCast(idx),
                .start = tensor.byte_offset,
                .end = end,
            });
        }
    }

    if (spans.items.len >= 2) {
        std.mem.sort(Span, spans.items, {}, spanLess);
        for (1..spans.items.len) |i| {
            const prev = spans.items[i - 1];
            const cur = spans.items[i];
            if (prev.shard_idx == cur.shard_idx and cur.start < prev.end) {
                return .{ .corrupt = .{
                    .reason = .overlapping_tensors,
                    .shard_idx = cur.shard_idx,
                    .tensor_idx = cur.tensor_idx,
                } };
            }
        }
    }
    return .valid;
}

fn mtimeNs(st: Io.File.Stat) ?i64 {
    return std.math.cast(i64, st.mtime.toNanoseconds());
}

fn hashRange(io: Io, file: Io.File, start: u64, len: u64, out: *[32]u8) !void {
    var hasher = Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var off: u64 = start;
    var left: u64 = len;
    while (left > 0) {
        const take: usize = @intCast(@min(left, buf.len));
        const got = try file.readPositionalAll(io, buf[0..take], off);
        if (got != take) return error.UnexpectedEof;
        hasher.update(buf[0..take]);
        off += take;
        left -= take;
    }
    hasher.final(out);
}

fn hashShardSinglePass(
    io: Io,
    file: Io.File,
    hdr_len_bytes: *const [8]u8,
    header_len: u64,
    file_size: u64,
    header_out: *[32]u8,
    content_out: *[32]u8,
) !void {
    const data_start = std.math.add(u64, 8, header_len) catch return error.InvalidShardBounds;
    if (data_start > file_size) return error.InvalidShardBounds;

    var hdr_hasher = Sha256.init(.{});
    var full_hasher = Sha256.init(.{});
    full_hasher.update(hdr_len_bytes);

    var buf: [64 * 1024]u8 = undefined;
    var off: u64 = 8;
    while (off < file_size) {
        const take: usize = @intCast(@min(file_size - off, buf.len));
        const got = try file.readPositionalAll(io, buf[0..take], off);
        if (got != take) return error.UnexpectedEof;
        full_hasher.update(buf[0..take]);
        if (off < data_start) {
            const hdr_take: usize = @intCast(@min(data_start - off, @as(u64, take)));
            hdr_hasher.update(buf[0..hdr_take]);
        }
        off += take;
    }

    hdr_hasher.final(header_out);
    full_hasher.final(content_out);
}

fn checkShard(io: Io, dir: Io.Dir, shard: mf.ShardRecord, idx: u32, full: bool) Verdict {
    const pinned = openPinnedParent(io, dir, shard.rel_path) catch |e| switch (e) {
        error.FileNotFound => return .{ .stale = .{ .reason = .missing_shard, .shard_idx = idx } },
        error.SymlinkOrNotDir => return .{ .corrupt = .{ .reason = .symlink_or_non_file, .shard_idx = idx } },
        else => return .{ .corrupt = .{ .reason = .io_error, .shard_idx = idx } },
    };
    defer pinned.close(io);

    const st_path = pinned.dir.statFile(io, pinned.leaf, .{ .follow_symlinks = false }) catch |e| switch (e) {
        error.FileNotFound => return .{ .stale = .{ .reason = .missing_shard, .shard_idx = idx } },
        error.SymLinkLoop, error.NotDir => return .{ .corrupt = .{ .reason = .symlink_or_non_file, .shard_idx = idx } },
        else => return .{ .corrupt = .{ .reason = .io_error, .shard_idx = idx } },
    };
    if (st_path.kind != .file) return .{ .corrupt = .{ .reason = .symlink_or_non_file, .shard_idx = idx } };
    if (st_path.size != shard.file_size) return .{ .stale = .{ .reason = .size_mismatch, .shard_idx = idx } };
    const path_mtime = mtimeNs(st_path) orelse return .{ .corrupt = .{ .reason = .io_error, .shard_idx = idx } };
    if (path_mtime != shard.mtime_ns) return .{ .stale = .{ .reason = .mtime_mismatch, .shard_idx = idx } };

    const file = pinned.dir.openFile(io, pinned.leaf, .{ .follow_symlinks = false }) catch |e| switch (e) {
        error.FileNotFound => return .{ .stale = .{ .reason = .missing_shard, .shard_idx = idx } },
        error.SymLinkLoop, error.NotDir => return .{ .corrupt = .{ .reason = .symlink_or_non_file, .shard_idx = idx } },
        else => return .{ .corrupt = .{ .reason = .io_error, .shard_idx = idx } },
    };
    defer file.close(io);

    const st_fd = file.stat(io) catch return .{ .corrupt = .{ .reason = .io_error, .shard_idx = idx } };
    if (st_fd.kind != .file) return .{ .corrupt = .{ .reason = .symlink_or_non_file, .shard_idx = idx } };
    if (st_fd.size != shard.file_size) return .{ .stale = .{ .reason = .size_mismatch, .shard_idx = idx } };
    const fd_mtime = mtimeNs(st_fd) orelse return .{ .corrupt = .{ .reason = .io_error, .shard_idx = idx } };
    if (fd_mtime != shard.mtime_ns) return .{ .stale = .{ .reason = .mtime_mismatch, .shard_idx = idx } };

    var hdr_len_bytes: [8]u8 = undefined;
    const n = file.readPositionalAll(io, &hdr_len_bytes, 0) catch return .{ .corrupt = .{ .reason = .io_error, .shard_idx = idx } };
    if (n != 8) return .{ .stale = .{ .reason = .header_len_mismatch, .shard_idx = idx } };
    const hdr_len = std.mem.readInt(u64, &hdr_len_bytes, .little);
    if (hdr_len != shard.header_len) return .{ .stale = .{ .reason = .header_len_mismatch, .shard_idx = idx } };

    if (!full) {
        var actual_hdr_sha: [32]u8 = undefined;
        hashRange(io, file, 8, hdr_len, &actual_hdr_sha) catch return .{ .corrupt = .{ .reason = .io_error, .shard_idx = idx } };
        if (!std.mem.eql(u8, &actual_hdr_sha, &shard.header_sha256)) {
            return .{ .stale = .{ .reason = .header_hash_mismatch, .shard_idx = idx } };
        }
        return .valid;
    }

    var actual_hdr_sha: [32]u8 = undefined;
    var actual_full_sha: [32]u8 = undefined;
    hashShardSinglePass(io, file, &hdr_len_bytes, hdr_len, shard.file_size, &actual_hdr_sha, &actual_full_sha) catch {
        return .{ .corrupt = .{ .reason = .io_error, .shard_idx = idx } };
    };
    if (!std.mem.eql(u8, &actual_hdr_sha, &shard.header_sha256)) {
        return .{ .stale = .{ .reason = .header_hash_mismatch, .shard_idx = idx } };
    }
    if (!std.mem.eql(u8, &actual_full_sha, &shard.content_sha256)) {
        return .{ .corrupt = .{ .reason = .content_hash_mismatch, .shard_idx = idx } };
    }
    return .valid;
}

/// Fast boot verification: checks trailer SHA-256, non-symlink file stat, mtime, and header SHA-256.
pub fn verifyFast(a: Allocator, io: Io, dir: Io.Dir, manifest_bytes: []const u8) Allocator.Error!Verdict {
    var owned = mf.decodeAlloc(a, manifest_bytes) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.TrailerMismatch => return .{ .corrupt = .{ .reason = .trailer_mismatch } },
        else => return .{ .corrupt = .{ .reason = .malformed_manifest } },
    };
    defer owned.deinit(a);

    for (owned.manifest.shards, 0..) |shard, i| {
        const v = checkShard(io, dir, shard, @intCast(i), false);
        if (v != .valid) return v;
    }
    return .valid;
}

/// Strict verification: non-overlapping tensor layout + single-open stat, header, and content SHA-256.
pub fn verifyFull(a: Allocator, io: Io, dir: Io.Dir, manifest_bytes: []const u8) Allocator.Error!Verdict {
    var owned = mf.decodeAlloc(a, manifest_bytes) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.TrailerMismatch => return .{ .corrupt = .{ .reason = .trailer_mismatch } },
        else => return .{ .corrupt = .{ .reason = .malformed_manifest } },
    };
    defer owned.deinit(a);

    const layout = try verifyLayout(a, owned.manifest);
    if (layout != .valid) return layout;

    for (owned.manifest.shards, 0..) |shard, i| {
        const v = checkShard(io, dir, shard, @intCast(i), true);
        if (v != .valid) return v;
    }
    return .valid;
}

/// Single-pass shard measurement producing a ShardRecord from a pinned open file descriptor.
pub fn measureShard(io: Io, dir: Io.Dir, rel_path: []const u8) !mf.ShardRecord {
    const pinned = try openPinnedParent(io, dir, rel_path);
    defer pinned.close(io);
    const st_pre = try pinned.dir.statFile(io, pinned.leaf, .{ .follow_symlinks = false });
    if (st_pre.kind != .file) return error.NotRegularFile;
    const file = try pinned.dir.openFile(io, pinned.leaf, .{ .follow_symlinks = false });
    defer file.close(io);

    const st_fd = try file.stat(io);
    if (st_fd.kind != .file) return error.NotRegularFile;
    const mtime = mtimeNs(st_fd) orelse return error.InvalidTimestamp;

    var hdr_len_bytes: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &hdr_len_bytes, 0) != 8) return error.InvalidShardBounds;
    const header_len = std.mem.readInt(u64, &hdr_len_bytes, .little);
    if (header_len > mf.max_header_bytes) return error.InvalidShardBounds;

    var header_sha256: [32]u8 = undefined;
    var content_sha256: [32]u8 = undefined;
    try hashShardSinglePass(io, file, &hdr_len_bytes, header_len, st_fd.size, &header_sha256, &content_sha256);
    return .{
        .rel_path = rel_path,
        .file_size = st_fd.size,
        .header_len = header_len,
        .header_sha256 = header_sha256,
        .content_sha256 = content_sha256,
        .mtime_ns = mtime,
    };
}

/// Atomically publishes manifest bytes in a pinned parent via exclusive temp file, fsync, and rename.
pub fn writeAtomic(io: Io, dir: Io.Dir, rel_path: []const u8, bytes: []const u8) !void {
    const pinned = try openPinnedParent(io, dir, rel_path);
    defer pinned.close(io);
    if (pinned.dir.statFile(io, pinned.leaf, .{ .follow_symlinks = false })) |st| {
        if (st.kind != .file) return error.NotRegularFile;
    } else |e| switch (e) {
        error.FileNotFound => {},
        else => return e,
    }

    var name_buf: [mf.max_path_bytes + 32]u8 = undefined;
    var seq: u64 = 0;
    var tmp_name: []const u8 = undefined;
    const tmp = while (true) {
        seq += 1;
        if (seq > 1024) return error.TempNameExhausted;
        tmp_name = try std.fmt.bufPrint(&name_buf, "{s}.{d}.tmp", .{ pinned.leaf, seq });
        break pinned.dir.createFile(io, tmp_name, .{ .exclusive = true, .truncate = false }) catch |e| {
            if (e == error.PathAlreadyExists) continue;
            return e;
        };
    };

    errdefer pinned.dir.deleteFile(io, tmp_name) catch {};
    {
        defer tmp.close(io);
        if (bytes.len > 0) try tmp.writePositionalAll(io, bytes, 0);
        try tmp.sync(io);
    }
    try pinned.dir.rename(tmp_name, pinned.dir, pinned.leaf, io);
}
