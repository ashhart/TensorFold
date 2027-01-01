//! Draft-only vocabulary projection. Target verification always scores the full output matrix.
const std = @import("std");
const c = @import("config.zig");
const Tekken = @import("core").tokenizer.tekken.Tekken;

pub const Ids = [c.draft_vocab]u32;

fn ascii(piece: []const u8) bool {
    if (piece.len == 0) return false;
    for (piece) |b| switch (b) {
        0x20...0x7e, '\t', '\n', '\r' => {},
        else => return false,
    };
    return true;
}

// Specials, raw bytes and printable ASCII merges in rank order keep the lowest ID on ties.
fn fill(out: []u32, specials: u32, pieces: []const []const u8) bool {
    if (pieces.len < 256 or out.len < 256 or specials > out.len - 256) return false;
    for (pieces[0..256], 0..) |raw, i| if (raw.len != 1 or raw[0] != i) return false;
    var n: usize = specials + 256;
    for (out[0..n], 0..) |*id, i| id.* = @intCast(i);
    for (pieces[256..], 256..) |piece, rank| {
        if (n == out.len) break;
        if (!ascii(piece)) continue;
        out[n] = @intCast(specials + rank);
        n += 1;
    }
    return n == out.len;
}

/// A missing or unsuitable tokenizer is not a reason to disable MTP. Use the full head instead.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !?*const Ids {
    const path = try std.fs.path.join(gpa, &.{ dir, "tekken.json" });
    defer gpa.free(path);
    var tok = Tekken.load(gpa, io, path) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer tok.deinit();
    if (tok.vocab_size != c.vocab) return null;
    const ids = try gpa.create(Ids);
    if (fill(ids, tok.num_special, tok.vocab_bytes)) return ids;
    gpa.destroy(ids);
    return null;
}

test "draft ranks include specials and raw bytes, skip non-ASCII and refuse incomplete maps" {
    const t = std.testing;
    var raw: [256]u8 = undefined;
    var pieces: [263][]const u8 = undefined;
    for (&raw, 0..) |*byte, i| {
        byte.* = @intCast(i);
        pieces[i] = raw[i..][0..1];
    }
    pieces[256..].* = .{ "", "\xc3\xa9", " the", "\x7f", "\r\n", "a\tb", "c" };
    var out: [261]u32 = undefined;
    try t.expect(fill(&out, 2, &pieces));
    for (out[0..258], 0..) |v, i| try t.expectEqual(i, v);
    try t.expectEqualSlices(u32, &.{ 260, 262, 263 }, out[258..]);
    try t.expect(!fill(&out, 2, pieces[0..261]));
    try t.expect(!fill(&out, 6, &pieces));
    pieces[255] = "";
    try t.expect(!fill(&out, 2, &pieces));
}
