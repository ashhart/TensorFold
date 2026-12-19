//! Deterministic parser, structural validator and canonical hasher for recipe pack-pin manifests.
const std = @import("std");

pub const manifest_format: []const u8 = "tensorfold-pack-pins-v1";
pub const max_repo_id_len: usize = 256;
pub const max_rel_path_len: usize = 512;
pub const revision_len: usize = 40;
pub const sha256_len: usize = 32;
pub const sha256_hex_len: usize = 64;

const hex_alphabet = "0123456789abcdef";

pub const Error = error{
    InvalidFormat,
    MissingFormat,
    DuplicateHeader,
    MissingRepoId,
    MissingRevision,
    UnknownField,
    MalformedLine,
    EmptyFileList,
    InvalidRepoId,
    InvalidRevision,
    InvalidPath,
    InvalidByteSize,
    InvalidHexDigest,
    DuplicatePath,
    PathCollision,
    OutOfMemory,
};

pub const PinEntry = struct {
    path: []const u8,
    byte_size: u64,
    sha256: [sha256_len]u8,
};

pub const PinTable = struct {
    repo_id: []const u8,
    revision: [revision_len]u8,
    entries: []PinEntry,

    /// Releases all heap slices owned by a parsed pin table.
    pub fn deinit(self: *PinTable, allocator: std.mem.Allocator) void {
        for (self.entries) |entry| allocator.free(entry.path);
        allocator.free(self.entries);
        allocator.free(self.repo_id);
        self.* = undefined;
    }
};

/// Validates a Hugging Face style `<owner>/<name>` repository identifier.
pub fn validateRepoId(repo_id: []const u8) Error!void {
    if (repo_id.len == 0 or repo_id.len > max_repo_id_len) return error.InvalidRepoId;
    const slash = std.mem.indexOfScalar(u8, repo_id, '/') orelse return error.InvalidRepoId;
    if (std.mem.indexOfScalarPos(u8, repo_id, slash + 1, '/') != null) return error.InvalidRepoId;
    const owner = repo_id[0..slash];
    const name = repo_id[slash + 1 ..];
    if (!isValidRepoSegment(owner) or !isValidRepoSegment(name)) return error.InvalidRepoId;
}

fn isValidRepoSegment(seg: []const u8) bool {
    if (seg.len == 0) return false;
    if (std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    for (seg) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '-';
        if (!ok) return false;
    }
    return true;
}

/// Validates an exact 40-character lowercase hexadecimal commit revision.
pub fn validateRevision(revision: []const u8) Error!void {
    if (revision.len != revision_len) return error.InvalidRevision;
    for (revision) |c| {
        if (hexNibble(c) == null) return error.InvalidRevision;
    }
}

/// Validates a normalized relative file path, rejecting traversal, absolute paths, drives and control bytes.
pub fn validateRelPath(path: []const u8) Error!void {
    if (path.len == 0 or path.len > max_rel_path_len) return error.InvalidPath;
    if (path[0] == '/' or path[path.len - 1] == '/') return error.InvalidPath;
    for (path) |c| {
        if (c < 0x20 or c == 0x7f or c == '\\' or c == ':') return error.InvalidPath;
    }
    var segs = std.mem.splitScalar(u8, path, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0) return error.InvalidPath;
        if (std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return error.InvalidPath;
    }
}

/// Parses a canonical unsigned base-10 byte length without signs, whitespace or redundant leading zeros.
pub fn parseByteSize(text: []const u8) Error!u64 {
    if (text.len == 0) return error.InvalidByteSize;
    if (text.len > 1 and text[0] == '0') return error.InvalidByteSize;
    var acc: u64 = 0;
    for (text) |c| {
        if (c < '0' or c > '9') return error.InvalidByteSize;
        const digit: u64 = c - '0';
        acc = std.math.mul(u64, acc, 10) catch return error.InvalidByteSize;
        acc = std.math.add(u64, acc, digit) catch return error.InvalidByteSize;
    }
    return acc;
}

/// Parses an exact lowercase hexadecimal byte sequence of fixed length `N`.
pub fn parseHexBytes(comptime N: usize, text: []const u8) Error![N]u8 {
    if (text.len != N * 2) return error.InvalidHexDigest;
    var out: [N]u8 = undefined;
    for (0..N) |i| {
        const hi = hexNibble(text[i * 2]) orelse return error.InvalidHexDigest;
        const lo = hexNibble(text[i * 2 + 1]) orelse return error.InvalidHexDigest;
        out[i] = (@as(u8, hi) << 4) | @as(u8, lo);
    }
    return out;
}

/// Parses an exact 64-character lowercase SHA-256 digest.
pub fn parseHexDigest(text: []const u8) Error![sha256_len]u8 {
    return parseHexBytes(sha256_len, text);
}

/// Encodes `N` bytes as exact lowercase hexadecimal text.
pub fn formatHexBytes(comptime N: usize, bytes: [N]u8) [N * 2]u8 {
    var out: [N * 2]u8 = undefined;
    for (bytes, 0..) |b, i| {
        out[i * 2] = hex_alphabet[b >> 4];
        out[i * 2 + 1] = hex_alphabet[b & 0x0f];
    }
    return out;
}

/// Encodes a 32-byte SHA-256 digest as 64 lowercase hexadecimal characters.
pub fn formatHexDigest(digest: [sha256_len]u8) [sha256_hex_len]u8 {
    return formatHexBytes(sha256_len, digest);
}

fn hexNibble(c: u8) ?u4 {
    return switch (c) {
        '0'...'9' => @intCast(c - '0'),
        'a'...'f' => @intCast(c - 'a' + 10),
        else => null,
    };
}

const IndexSortCtx = struct {
    entries: []const PinEntry,

    fn lessThan(ctx: IndexSortCtx, a: usize, b: usize) bool {
        return std.mem.order(u8, ctx.entries[a].path, ctx.entries[b].path) == .lt;
    }
};

/// Returns entry indices sorted lexicographically by relative path.
pub fn sortedEntryIndices(allocator: std.mem.Allocator, entries: []const PinEntry) Error![]usize {
    const order = try allocator.alloc(usize, entries.len);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, IndexSortCtx{ .entries = entries }, IndexSortCtx.lessThan);
    return order;
}

/// Binary-searches `entries` through `order` for an exact relative path match.
pub fn findEntryIndex(entries: []const PinEntry, order: []const usize, path: []const u8) ?usize {
    var lo: usize = 0;
    var hi: usize = order.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const idx = order[mid];
        switch (std.mem.order(u8, path, entries[idx].path)) {
            .lt => hi = mid,
            .gt => lo = mid + 1,
            .eq => return idx,
        }
    }
    return null;
}

/// Validates entries for path syntax, non-emptiness, uniqueness and file/directory prefix collisions.
pub fn validateEntries(allocator: std.mem.Allocator, entries: []const PinEntry) Error![]usize {
    if (entries.len == 0) return error.EmptyFileList;
    for (entries) |entry| try validateRelPath(entry.path);
    const order = try sortedEntryIndices(allocator, entries);
    errdefer allocator.free(order);
    for (1..order.len) |i| {
        if (std.mem.eql(u8, entries[order[i - 1]].path, entries[order[i]].path)) {
            return error.DuplicatePath;
        }
    }
    for (entries) |entry| {
        var slash_pos: usize = 0;
        while (std.mem.indexOfScalarPos(u8, entry.path, slash_pos, '/')) |idx| {
            const parent = entry.path[0..idx];
            if (findEntryIndex(entries, order, parent) != null) return error.PathCollision;
            slash_pos = idx + 1;
        }
    }
    return order;
}

/// Structurally validates a pin table including repo ID, revision, paths, duplicates and prefix collisions.
pub fn validate(allocator: std.mem.Allocator, table: *const PinTable) Error!void {
    try validateRepoId(table.repo_id);
    try validateRevision(&table.revision);
    const order = try validateEntries(allocator, table.entries);
    allocator.free(order);
}

/// Parses a `tensorfold-pack-pins-v1` manifest deterministically into an owned `PinTable`.
pub fn parseManifest(allocator: std.mem.Allocator, text: []const u8) Error!PinTable {
    if (text.len == 0) return error.MissingFormat;
    const body = if (text[text.len - 1] == '\n') text[0 .. text.len - 1] else text;
    if (body.len == 0) return error.MissingFormat;

    var has_format = false;
    var repo_id_raw: ?[]const u8 = null;
    var revision: [revision_len]u8 = undefined;
    var has_revision = false;

    var entries: std.ArrayList(PinEntry) = .empty;
    errdefer {
        for (entries.items) |entry| allocator.free(entry.path);
        entries.deinit(allocator);
    }

    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or std.mem.indexOfScalar(u8, line, '\r') != null) return error.MalformedLine;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.MalformedLine;
        const key = line[0..eq];
        const val = line[eq + 1 ..];
        if (std.mem.eql(u8, key, "format")) {
            if (has_format) return error.DuplicateHeader;
            if (!std.mem.eql(u8, val, manifest_format)) return error.InvalidFormat;
            has_format = true;
        } else if (std.mem.eql(u8, key, "repo_id")) {
            if (repo_id_raw != null) return error.DuplicateHeader;
            try validateRepoId(val);
            repo_id_raw = val;
        } else if (std.mem.eql(u8, key, "revision")) {
            if (has_revision) return error.DuplicateHeader;
            try validateRevision(val);
            @memcpy(&revision, val);
            has_revision = true;
        } else if (std.mem.eql(u8, key, "file")) {
            const parsed = try parseFileValue(val);
            const owned_path = try allocator.dupe(u8, parsed.path);
            errdefer allocator.free(owned_path);
            try entries.append(allocator, .{
                .path = owned_path,
                .byte_size = parsed.byte_size,
                .sha256 = parsed.sha256,
            });
        } else {
            return error.UnknownField;
        }
    }

    if (!has_format) return error.MissingFormat;
    const repo_slice = repo_id_raw orelse return error.MissingRepoId;
    if (!has_revision) return error.MissingRevision;
    const order = try validateEntries(allocator, entries.items);
    allocator.free(order);

    const owned_repo = try allocator.dupe(u8, repo_slice);
    errdefer allocator.free(owned_repo);
    const owned_entries = try entries.toOwnedSlice(allocator);
    return .{
        .repo_id = owned_repo,
        .revision = revision,
        .entries = owned_entries,
    };
}

fn parseFileValue(val: []const u8) Error!PinEntry {
    const tab1 = std.mem.indexOfScalar(u8, val, '\t') orelse return error.MalformedLine;
    const tab2 = std.mem.indexOfScalarPos(u8, val, tab1 + 1, '\t') orelse return error.MalformedLine;
    if (std.mem.indexOfScalarPos(u8, val, tab2 + 1, '\t') != null) return error.MalformedLine;
    const path = val[0..tab1];
    const size_str = val[tab1 + 1 .. tab2];
    const hash_str = val[tab2 + 1 ..];
    try validateRelPath(path);
    return .{
        .path = path,
        .byte_size = try parseByteSize(size_str),
        .sha256 = try parseHexDigest(hash_str),
    };
}

/// Serializes a validated pin table into canonical path-sorted `tensorfold-pack-pins-v1` bytes.
pub fn canonicalSerialize(allocator: std.mem.Allocator, table: *const PinTable) Error![]u8 {
    try validateRepoId(table.repo_id);
    try validateRevision(&table.revision);
    const order = try validateEntries(allocator, table.entries);
    defer allocator.free(order);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "format=");
    try out.appendSlice(allocator, manifest_format);
    try out.appendSlice(allocator, "\nrepo_id=");
    try out.appendSlice(allocator, table.repo_id);
    try out.appendSlice(allocator, "\nrevision=");
    try out.appendSlice(allocator, &table.revision);
    try out.append(allocator, '\n');

    var num_buf: [24]u8 = undefined;
    for (order) |idx| {
        const entry = table.entries[idx];
        const size_str = std.fmt.bufPrint(&num_buf, "{d}", .{entry.byte_size}) catch unreachable;
        const hash_hex = formatHexDigest(entry.sha256);
        try out.appendSlice(allocator, "file=");
        try out.appendSlice(allocator, entry.path);
        try out.append(allocator, '\t');
        try out.appendSlice(allocator, size_str);
        try out.append(allocator, '\t');
        try out.appendSlice(allocator, &hash_hex);
        try out.append(allocator, '\n');
    }
    return out.toOwnedSlice(allocator);
}

/// Computes the canonical whole-pin-table SHA-256 digest over its sorted serialization.
pub fn computeDigest(allocator: std.mem.Allocator, table: *const PinTable) Error![sha256_len]u8 {
    const canonical = try canonicalSerialize(allocator, table);
    defer allocator.free(canonical);
    var digest: [sha256_len]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(canonical, &digest, .{});
    return digest;
}
