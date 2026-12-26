//! The HTTP contract of POST /v1/kv/fork (README.md): a fork's id, its time to live, its answers and its refusals.
const std = @import("std");

pub const Id = [16]u8;

/// POST opens a fork here, and DELETE ends the one `match` reads after it.
pub const route = "/v1/kv/fork";
/// The field of a chat or Responses request that names the fork it branches from.
pub const field = "kv_fork_id";

const head = "kvf_";
pub const id_len = head.len + 2 * @sizeOf(Id);

/// Idle seconds a fork lives when its request names none, and the most one may name.
pub const default_ttl_s = 600;
pub const max_ttl_s = 3600;

/// `id` as its client sees it: kvf_ and 32 lower-case hex digits.
pub fn spell(id: Id) [id_len]u8 {
    var out: [id_len]u8 = undefined;
    @memcpy(out[0..head.len], head);
    @memcpy(out[head.len..], &std.fmt.bytesToHex(id, .lower));
    return out;
}

/// The id `text` spells, or null unless it is written exactly as `spell` writes it: a fork has one name.
pub fn parse(text: []const u8) ?Id {
    if (text.len != id_len or !std.mem.startsWith(u8, text, head)) return null;
    var id: Id = undefined;
    _ = std.fmt.hexToBytes(&id, text[head.len..]) catch return null;
    return if (std.mem.eql(u8, &spell(id), text)) id else null;
}

/// The id text of a /v1/kv/fork/{id} path, or null for any other path.
pub fn match(path: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, path, route ++ "/")) return null;
    const id = path[route.len + 1 ..];
    if (id.len == 0 or std.mem.indexOfScalar(u8, id, '/') != null) return null;
    return id;
}

/// The idle nanoseconds `ttl_seconds` asks for; null when it is outside 1 to max_ttl_s.
pub fn ttl(seconds: ?i64) ?i96 {
    const s = seconds orelse default_ttl_s;
    if (s < 1 or s > max_ttl_s) return null;
    return @as(i96, s) * std.time.ns_per_s;
}

/// What opening a fork answers: the tokens no branch prefills again and the pool pages it keeps for them.
pub fn writeOpened(w: *std.Io.Writer, id: Id, tokens: u32, pages: usize, ttl_s: u32) std.Io.Writer.Error!void {
    const text = "{{\"id\":\"{s}\",\"object\":\"kv.fork\",\"tokens\":{d},\"pages\":{d},\"expires_in_seconds\":{d}}}";
    try w.print(text, .{ spell(id), tokens, pages, ttl_s });
}

/// What deleting one answers; `in_use` requests still hold its pages, which go back as the last of them ends.
pub fn writeDeleted(w: *std.Io.Writer, id: Id, in_use: u32) std.Io.Writer.Error!void {
    try w.print("{{\"id\":\"{s}\",\"object\":\"kv.fork.deleted\",\"deleted\":true,\"in_use\":{d}}}", .{ spell(id), in_use });
}

/// Why a fork, or a request that names one, is refused: never a quiet prefill of the tokens the fork was to share.
pub const Refusal = enum {
    bad_id,
    bad_ttl,
    mismatch,
    not_found,
    not_cached,
    lost,
    unaligned,
    limit,
    no_room,
    unsupported,
    no_memory,

    pub fn status(r: Refusal) u16 {
        return switch (r) {
            .bad_id, .bad_ttl, .mismatch => 400,
            .not_found => 404,
            .not_cached, .lost, .unaligned => 409,
            .limit, .no_room => 429,
            .unsupported => 501,
            .no_memory => 503,
        };
    }

    pub fn code(r: Refusal) []const u8 {
        return switch (r) {
            .bad_id => "kv_fork_bad_id",
            .bad_ttl => "kv_fork_bad_ttl",
            .mismatch => "kv_fork_mismatch",
            .not_found => "kv_fork_not_found",
            .not_cached => "kv_fork_not_cached",
            .lost => "kv_fork_lost",
            .unaligned => "kv_fork_unaligned",
            .limit => "kv_fork_limit",
            .no_room => "kv_fork_no_room",
            .unsupported => "kv_fork_unsupported",
            .no_memory => "kv_fork_no_memory",
        };
    }

    /// What the client reads: what is wrong and what to do about it.
    pub fn words(r: Refusal) []const u8 {
        return switch (r) {
            .bad_id => "kv_fork_id must be an id POST /v1/kv/fork returned: kvf_ and 32 lower-case hex digits",
            .bad_ttl => std.fmt.comptimePrint("ttl_seconds must be a whole number from 1 to {d}", .{max_ttl_s}),
            .mismatch => "the prompt must repeat every token the fork holds, under its cache_salt, and add at least one",
            .not_found => "no such fork: it was deleted, its idle time ran out, or another key opened it",
            .not_cached => "the prompt's state is not in the cache to its last cut: send the prompt once, then fork it",
            .lost => "the fork's pages were dropped by a flush, a forgotten prefix or a failed restore: fork the prompt again",
            .unaligned => "this request's own prompt chunks do not start where the fork ends, so it cannot resume there exactly",
            .limit => "this server holds as many forks as it may: delete one, or let one's idle time run out",
            .no_room => "the fork's pages would leave too few for the other requests: delete a fork, or fork a shorter prompt",
            .unsupported => "this model serves without the shared page cache that forks need",
            .no_memory => "out of memory while opening the fork",
        };
    }
};

const testing = std.testing;

test "an id has one spelling, and a DELETE path names exactly one" {
    const id: Id = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff };
    const text = "kvf_00010203040506070809aabbccddeeff";
    try testing.expectEqualStrings(text, &spell(id));
    try testing.expectEqual(id, parse(text).?);
    for ([_][]const u8{ "", "kvf_", text[0 .. text.len - 1], text ++ "0", "kvg_00010203040506070809aabbccddeeff", "kvf_00010203040506070809AABBCCDDEEFF", "kvf_0001020304050607080 aabbccddeeff" }) |bad|
        try testing.expectEqual(@as(?Id, null), parse(bad));
    try testing.expectEqualStrings(text, match(route ++ "/" ++ text).?);
    for ([_][]const u8{ route, route ++ "/", route ++ "s/" ++ text, route ++ "/" ++ text ++ "/x", "/v1/kv" }) |other|
        try testing.expect(match(other) == null);
}

test "a time to live defaults to ten minutes and stays within an hour" {
    try testing.expectEqual(@as(?i96, 600 * std.time.ns_per_s), ttl(null));
    try testing.expectEqual(@as(?i96, std.time.ns_per_s), ttl(1));
    try testing.expectEqual(@as(?i96, 3600 * std.time.ns_per_s), ttl(max_ttl_s));
    for ([_]i64{ std.math.minInt(i64), -1, 0, max_ttl_s + 1, std.math.maxInt(i64) }) |bad| try testing.expectEqual(@as(?i96, null), ttl(bad));
}

test "the answers' exact bytes" {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    const id: Id = @splat(0x5a);
    try writeOpened(&w, id, 199680, 390, 600);
    try testing.expectEqualStrings("{\"id\":\"kvf_5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\",\"object\":\"kv.fork\",\"tokens\":199680,\"pages\":390,\"expires_in_seconds\":600}", w.buffered());
    w = .fixed(&buf);
    try writeDeleted(&w, id, 3);
    try testing.expectEqualStrings("{\"id\":\"kvf_5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\",\"object\":\"kv.fork.deleted\",\"deleted\":true,\"in_use\":3}", w.buffered());
}

test "every refusal has the status and code README.md gives it, and a code of its own" {
    const all = std.enums.values(Refusal);
    for (all, 0..) |r, i| {
        var buf: [64]u8 = undefined;
        const row = try std.fmt.bufPrint(&buf, "\n| {d} | `{s}` | ", .{ r.status(), r.code() });
        try testing.expect(std.mem.indexOf(u8, @embedFile("README.md"), row) != null);
        try testing.expect(r.words().len > 0);
        try testing.expect(std.mem.startsWith(u8, r.code(), "kv_fork_"));
        for (all[0..i]) |o| try testing.expect(!std.mem.eql(u8, o.code(), r.code()));
    }
}
