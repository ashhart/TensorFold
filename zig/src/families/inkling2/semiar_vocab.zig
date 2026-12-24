//! The mapped draft head's hot vocabulary: 65,536 distinct live token ids, in the order the file lists them.
const std = @import("std");

pub const file_name = "hot_vocab_64k_v2.json";
pub const size: usize = 65_536;
pub const max_bytes: usize = 16 << 20;

pub const Error = error{
    OutOfMemory,
    HotVocabUnreadable,
    HotVocabFormat,
    HotVocabCount,
    HotVocabRange,
    HotVocabDuplicate,
};

const File = struct { token_ids: []std.json.Value };

/// Parses the file's text into ids the caller owns; the other keys the file carries are not read.
pub fn parse(gpa: std.mem.Allocator, text: []const u8, live_vocab: u32) Error![]u32 {
    const doc = std.json.parseFromSlice(File, gpa, text, .{ .ignore_unknown_fields = true }) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.HotVocabFormat;
    defer doc.deinit();
    const listed = doc.value.token_ids;
    if (listed.len != size) return error.HotVocabCount;
    const ids = try gpa.alloc(u32, size);
    errdefer gpa.free(ids);
    var seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, live_vocab);
    defer seen.deinit(gpa);
    // A float that happens to be whole is still not a token id.
    for (listed, ids) |v, *id| {
        if (v != .integer) return error.HotVocabFormat;
        if (v.integer < 0 or v.integer >= live_vocab) return error.HotVocabRange;
        id.* = @intCast(v.integer);
        if (seen.isSet(id.*)) return error.HotVocabDuplicate;
        seen.set(id.*);
    }
    return ids;
}

/// The file beside the checkpoint, or null when that folder has none; no other folder is looked at.
pub fn readBeside(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, live_vocab: u32) Error!?[]u32 {
    const path = try std.fs.path.join(gpa, &.{ dir, file_name });
    defer gpa.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_bytes)) catch |err| switch (err) {
        error.FileNotFound => return null,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.HotVocabUnreadable,
    };
    defer gpa.free(text);
    return try parse(gpa, text, live_vocab);
}
