//! Immutable validated drafter-only vocabulary slice descriptor and sidecar loader.
const std = @import("std");

pub const switch_name = "TF_DRAFTER_VOCAB_SLICE";
pub const magic = "TFDVSL01".*;
pub const format_version: u32 = 1;
pub const flag_sorted: u32 = 1;
pub const header_bytes: usize = 56;
pub const max_slice_bytes: usize = 64 << 20;

pub const Error = error{
    InvalidSliceHeader,
    VocabSizeMismatch,
    EmptyVocabSlice,
    SliceExceedsVocab,
    SliceChecksumMismatch,
    TokenOutOfRange,
    DuplicateTokenId,
    UnsortedSliceIds,
    InvalidSliceIndex,
    InvalidTile,
    Overflow,
};

pub const LookupEntry = struct {
    full_id: u32,
    slice_idx: u32,
};

pub const Slice = struct {
    gpa: std.mem.Allocator,
    full_vocab: u32,
    sorted: bool,
    ids: []u32,
    lookup: []LookupEntry,
    payload_sha256: [32]u8,

    pub fn deinit(s: *Slice) void {
        if (s.lookup.len > 0) s.gpa.free(s.lookup);
        s.gpa.free(s.ids);
        s.* = undefined;
    }

    pub fn len(s: *const Slice) u32 {
        return @intCast(s.ids.len);
    }

    pub fn isSorted(s: *const Slice) bool {
        return s.sorted;
    }

    pub fn sliceToFull(s: *const Slice, slice_idx: u32) error{InvalidSliceIndex}!u32 {
        if (slice_idx >= s.ids.len) return error.InvalidSliceIndex;
        return s.ids[slice_idx];
    }

    pub fn fullToSlice(s: *const Slice, full_id: u32) ?u32 {
        if (full_id >= s.full_vocab) return null;
        if (s.sorted) {
            var lo: usize = 0;
            var hi: usize = s.ids.len;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (s.ids[mid] < full_id) lo = mid + 1 else hi = mid;
            }
            return if (lo < s.ids.len and s.ids[lo] == full_id) @intCast(lo) else null;
        }
        var lo: usize = 0;
        var hi: usize = s.lookup.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (s.lookup[mid].full_id < full_id) lo = mid + 1 else hi = mid;
        }
        return if (lo < s.lookup.len and s.lookup[lo].full_id == full_id) s.lookup[lo].slice_idx else null;
    }

    pub fn contains(s: *const Slice, full_id: u32) bool {
        return s.fullToSlice(full_id) != null;
    }

    pub fn paddedLen(s: *const Slice, tile: u32) error{ InvalidTile, Overflow }!u32 {
        if (tile == 0) return error.InvalidTile;
        const n: u32 = s.len();
        const tiles = n / tile + @as(u32, @intFromBool(n % tile != 0));
        return std.math.mul(u32, tiles, tile) catch return error.Overflow;
    }
};

fn entryLess(_: void, a: LookupEntry, b: LookupEntry) bool {
    return a.full_id < b.full_id;
}

fn validateIds(gpa: std.mem.Allocator, full_vocab: u32, ids: []const u32, require_sorted: bool) !bool {
    if (full_vocab == 0) return error.VocabSizeMismatch;
    if (ids.len == 0) return error.EmptyVocabSlice;
    if (ids.len > full_vocab) return error.SliceExceedsVocab;
    const words: usize = (@as(usize, full_vocab) + 63) / 64;
    const seen = try gpa.alloc(u64, words);
    defer gpa.free(seen);
    @memset(seen, 0);
    var is_sorted = true;
    for (ids, 0..) |id, i| {
        if (id >= full_vocab) return error.TokenOutOfRange;
        if (i > 0 and ids[i - 1] >= id) {
            if (require_sorted) return error.UnsortedSliceIds;
            is_sorted = false;
        }
        const word_idx: usize = @intCast(id / 64);
        const mask: u64 = @as(u64, 1) << @as(u6, @intCast(id % 64));
        if ((seen[word_idx] & mask) != 0) return error.DuplicateTokenId;
        seen[word_idx] |= mask;
    }
    return is_sorted;
}

fn payloadDigest(ids: []const u32) [32]u8 {
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [4]u8 = undefined;
    for (ids) |id| {
        std.mem.writeInt(u32, &buf, id, .little);
        sha.update(&buf);
    }
    return sha.finalResult();
}

pub fn fromIds(gpa: std.mem.Allocator, full_vocab: u32, ids: []const u32) !Slice {
    const is_sorted = try validateIds(gpa, full_vocab, ids, false);
    const owned = try gpa.dupe(u32, ids);
    errdefer gpa.free(owned);
    var lookup: []LookupEntry = &.{};
    if (!is_sorted) {
        lookup = try gpa.alloc(LookupEntry, owned.len);
        for (lookup, owned, 0..) |*slot, id, i| slot.* = .{ .full_id = id, .slice_idx = @intCast(i) };
        std.mem.sort(LookupEntry, lookup, {}, entryLess);
    }
    return .{
        .gpa = gpa,
        .full_vocab = full_vocab,
        .sorted = is_sorted,
        .ids = owned,
        .lookup = lookup,
        .payload_sha256 = payloadDigest(owned),
    };
}

pub fn encodeSidecar(gpa: std.mem.Allocator, full_vocab: u32, ids: []const u32, mark_sorted: bool) ![]u8 {
    const is_sorted = try validateIds(gpa, full_vocab, ids, mark_sorted);
    const payload_len = try std.math.mul(usize, ids.len, 4);
    const total = try std.math.add(usize, header_bytes, payload_len);
    if (total > max_slice_bytes) return error.InvalidSliceHeader;
    const out = try gpa.alloc(u8, total);
    errdefer gpa.free(out);
    @memcpy(out[0..8], &magic);
    std.mem.writeInt(u32, out[8..12], format_version, .little);
    const flags: u32 = if (mark_sorted or is_sorted) flag_sorted else 0;
    std.mem.writeInt(u32, out[12..16], flags, .little);
    std.mem.writeInt(u32, out[16..20], full_vocab, .little);
    std.mem.writeInt(u32, out[20..24], @intCast(ids.len), .little);
    for (ids, 0..) |id, i| {
        std.mem.writeInt(u32, out[header_bytes + i * 4 ..][0..4], id, .little);
    }
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(out[header_bytes..], &digest, .{});
    @memcpy(out[24..56], &digest);
    return out;
}

pub fn loadFromBytes(gpa: std.mem.Allocator, bytes: []const u8, expected_vocab: u32) !Slice {
    if (bytes.len < header_bytes or bytes.len > max_slice_bytes) return error.InvalidSliceHeader;
    if (!std.mem.eql(u8, bytes[0..8], &magic)) return error.InvalidSliceHeader;
    const version = std.mem.readInt(u32, bytes[8..12], .little);
    if (version != format_version) return error.InvalidSliceHeader;
    const flags = std.mem.readInt(u32, bytes[12..16], .little);
    if ((flags & ~flag_sorted) != 0) return error.InvalidSliceHeader;
    const full_vocab = std.mem.readInt(u32, bytes[16..20], .little);
    const slice_len = std.mem.readInt(u32, bytes[20..24], .little);
    if (expected_vocab == 0 or full_vocab != expected_vocab) return error.VocabSizeMismatch;
    if (slice_len == 0) return error.EmptyVocabSlice;
    if (slice_len > full_vocab) return error.SliceExceedsVocab;
    const payload_bytes = std.math.mul(usize, slice_len, 4) catch return error.InvalidSliceHeader;
    if (bytes.len != header_bytes + payload_bytes) return error.InvalidSliceHeader;
    var actual_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes[header_bytes..], &actual_sha, .{});
    if (!std.mem.eql(u8, &actual_sha, bytes[24..56])) return error.SliceChecksumMismatch;
    const owned = try gpa.alloc(u32, slice_len);
    errdefer gpa.free(owned);
    for (owned, 0..) |*slot, i| {
        slot.* = std.mem.readInt(u32, bytes[header_bytes + i * 4 ..][0..4], .little);
    }
    const require_sorted = (flags & flag_sorted) != 0;
    const is_sorted = try validateIds(gpa, full_vocab, owned, require_sorted);
    var lookup: []LookupEntry = &.{};
    if (!is_sorted) {
        lookup = try gpa.alloc(LookupEntry, owned.len);
        for (lookup, owned, 0..) |*slot, id, i| slot.* = .{ .full_id = id, .slice_idx = @intCast(i) };
        std.mem.sort(LookupEntry, lookup, {}, entryLess);
    }
    return .{
        .gpa = gpa,
        .full_vocab = full_vocab,
        .sorted = is_sorted,
        .ids = owned,
        .lookup = lookup,
        .payload_sha256 = actual_sha,
    };
}

pub fn loadFromFile(gpa: std.mem.Allocator, io: std.Io, file_path: []const u8, expected_vocab: u32) !Slice {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, file_path, gpa, .limited(max_slice_bytes));
    defer gpa.free(bytes);
    return loadFromBytes(gpa, bytes, expected_vocab);
}

/// This setting's sidecar path: unset, blank or exactly "0" disables it here, leaving shared path parsing unchanged.
pub fn configuredPath(raw: ?[]const u8) !?[]const u8 {
    if (raw) |text| if (std.mem.eql(u8, text, "0")) return null;
    return @import("sys").environment.path(switch_name, raw);
}

pub fn readConfiguredPath() !?[]const u8 {
    return configuredPath(@import("sys").environment.rawText(switch_name));
}

/// The configured sidecar loaded for `vocab` tokens, or null when the setting is off: then no file is opened.
pub fn openConfigured(gpa: std.mem.Allocator, io: std.Io, vocab: u32) !?Slice {
    const file_path = (try readConfiguredPath()) orelse return null;
    return try loadFromFile(gpa, io, file_path, vocab);
}
