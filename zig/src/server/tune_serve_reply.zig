//! One `tensorfold tune` corpus reply read from serve's JSON: token ids, the rows digest, decode time and first token.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const served_name = ".tensorfold-tune";
pub const top_logprobs = 20;

pub const Reply = struct {
    /// Owned by the caller's allocator.
    tokens: []u32,
    /// Serve's `logprob_rows_sha256`: every position's top-20 log-probability row as f32 bits, not every logit.
    logits_sha256: [32]u8,
    decode_ns: u64,
    ttft_ns: u64,
};

pub const Error = error{
    OutOfMemory,
    MalformedReply,
    MissingTokenIds,
    TokenIdsDisagree,
    LogitEvidenceUnavailable,
    MissingTiming,
};

/// The chat request: greedy, no stream, token ids and the most log-probabilities serve returns.
pub fn requestBody(a: Allocator, prompt: []const u8, max_tokens: u32) ![]u8 {
    const Message = struct { role: []const u8, content: []const u8 };
    return std.json.Stringify.valueAlloc(a, .{
        .model = served_name,
        .messages = &[_]Message{.{ .role = "user", .content = prompt }},
        .max_tokens = max_tokens,
        .temperature = 0,
        .stream = false,
        .return_token_ids = true,
        .logprobs = true,
        .top_logprobs = top_logprobs,
    }, .{});
}

fn field(obj: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    return obj.get(key);
}

fn seconds(v: ?std.json.Value) ?f64 {
    const x = v orelse return null;
    const text = switch (x) {
        .number_string => |s| s,
        .integer => |i| return @floatFromInt(i),
        .float => |f| return f,
        else => return null,
    };
    const s = std.fmt.parseFloat(f64, text) catch return null;
    return if (std.math.isFinite(s) and s >= 0) s else null;
}

fn toNs(s: f64) u64 {
    return @intFromFloat(@min(s * std.time.ns_per_s, @as(f64, @floatFromInt(std.math.maxInt(u63)))));
}

/// The decimal comma-joined ids' SHA-256, as serve's own `token_sha256` field hashes them.
pub fn tokenSha256(ids: []const u32) [64]u8 {
    var h = Sha256.init(.{});
    var buf: [16]u8 = undefined;
    for (ids, 0..) |t, i| {
        if (i > 0) h.update(",");
        h.update(std.fmt.bufPrint(&buf, "{d}", .{t}) catch unreachable);
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return std.fmt.bytesToHex(d, .lower);
}

/// Parses one non-streamed chat completion; refuses one without token ids, a complete rows digest or decode timing.
pub fn parse(a: Allocator, body: []const u8) Error!Reply {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body, .{ .parse_numbers = false }) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MalformedReply,
    };
    if (doc != .object) return error.MalformedReply;
    const choices = field(doc.object, "choices") orelse return error.MalformedReply;
    if (choices != .array or choices.array.items.len != 1 or choices.array.items[0] != .object) return error.MalformedReply;
    const choice = choices.array.items[0].object;
    const runtime = field(doc.object, "tensorfold") orelse field(doc.object, "runtime") orelse return error.MissingTokenIds;
    if (runtime != .object) return error.MalformedReply;
    const ids_v = field(runtime.object, "token_ids") orelse return error.MissingTokenIds;
    if (ids_v != .array) return error.MissingTokenIds;
    const tokens = try a.alloc(u32, ids_v.array.items.len);
    errdefer a.free(tokens);
    for (ids_v.array.items, tokens) |v, *t| {
        const text = switch (v) {
            .number_string => |s| s,
            else => return error.MalformedReply,
        };
        t.* = std.fmt.parseInt(u32, text, 10) catch return error.MalformedReply;
    }
    if (field(runtime.object, "token_sha256")) |sha| {
        if (sha != .string) return error.MalformedReply;
        if (!std.mem.eql(u8, sha.string, &tokenSha256(tokens))) return error.TokenIdsDisagree;
    }
    if (field(choice, "logprobs") == null) return error.LogitEvidenceUnavailable;
    // shown entries follow the visible text and may skip or split tokens; serve's digest needs every token's own row
    const rows = field(runtime.object, "logprob_rows_sha256") orelse return error.LogitEvidenceUnavailable;
    if (rows != .string or rows.string.len != 64) return error.MalformedReply;
    for (rows.string) |ch| if (!std.ascii.isDigit(ch) and (ch < 'a' or ch > 'f')) return error.MalformedReply;
    var out: Reply = .{ .tokens = tokens, .logits_sha256 = undefined, .decode_ns = 0, .ttft_ns = 0 };
    _ = std.fmt.hexToBytes(&out.logits_sha256, rows.string) catch return error.MalformedReply;
    out.decode_ns = toNs(seconds(field(runtime.object, "seconds")) orelse return error.MissingTiming);
    out.ttft_ns = if (seconds(field(runtime.object, "time_to_first_token"))) |s| toNs(s) else 0;
    return out;
}

test {
    _ = @import("tune_serve_reply_test.zig");
}
