const std = @import("std");
const cache = @import("index.zig");
const Gate = @import("gate.zig").Gate;

pub const header_len = 104;
const digest_len = 32;
const record_len = 12;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Snapshot = struct {
    index: cache.Index,
    gate: Gate,

    pub fn deinit(self: *Snapshot) void {
        self.index.deinit();
        self.* = undefined;
    }
};

pub fn encodedLen(index: *const cache.Index) !usize {
    return payloadLen(index.count());
}

fn payloadLen(count: usize) error{InvalidPayload}!usize {
    const records = std.math.mul(usize, count, record_len) catch return error.InvalidPayload;
    return std.math.add(usize, header_len + digest_len, records) catch return error.InvalidPayload;
}

// TFQ version one stores chronological token spans and scheduling metadata in little-endian integers.
pub fn encode(index: *const cache.Index, gate: Gate, out: []u8) ![]const u8 {
    try index.identity.check(gate.identity);
    if (!gate.valid()) return error.InvalidPayload;
    const len = try encodedLen(index);
    if (out.len < len) return error.OutputTooSmall;
    @memcpy(out[0..3], "TFQ");
    out[3] = 1;
    @memcpy(out[4..36], &index.identity.workspace);
    @memcpy(out[36..68], &index.identity.tokenizer_sha);
    var cursor: usize = 68;
    put(u64, out, &cursor, @intCast(index.cells.len));
    put(u64, out, &cursor, @intCast(index.buckets.len));
    put(u64, out, &cursor, index.next);
    put(u32, out, &cursor, gate.max_draft_len);
    put(u32, out, &cursor, gate.draft_limit);
    put(u8, out, &cursor, gate.rejection_streak);
    put(u8, out, &cursor, gate.cooldown);
    put(u8, out, &cursor, gate.recent_outcomes);
    put(u8, out, &cursor, gate.recent_count);
    const first = index.next - index.count();
    for (0..index.count()) |offset| {
        const stamp = first + offset;
        const cell = index.cells[@intCast(stamp % index.cells.len)];
        put(u32, out, &cursor, cell.token);
        put(u64, out, &cursor, cell.span_start);
    }
    var digest: [digest_len]u8 = undefined;
    Sha256.hash(out[0..cursor], &digest, .{});
    @memcpy(out[cursor..][0..digest_len], &digest);
    return out[0..len];
}

// No allocation or state publication occurs until the entire payload and every retained span validate.
pub fn decode(allocator: std.mem.Allocator, expected: cache.Identity, config: cache.Config, bytes: []const u8) !Snapshot {
    if (try config.memoryRequired() > config.memory_budget) return error.BudgetExceeded;
    if (bytes.len < header_len + digest_len or !std.mem.eql(u8, bytes[0..3], "TFQ")) return error.InvalidPayload;
    if (bytes[3] != 1) return error.UnsupportedVersion;
    var digest: [digest_len]u8 = undefined;
    Sha256.hash(bytes[0 .. bytes.len - digest_len], &digest, .{});
    if (!std.mem.eql(u8, &digest, bytes[bytes.len - digest_len ..])) return error.InvalidPayload;
    const identity: cache.Identity = .{ .workspace = bytes[4..36].*, .tokenizer_sha = bytes[36..68].* };
    try expected.check(identity);
    var cursor: usize = 68;
    const capacity = get(u64, bytes, &cursor);
    const buckets = get(u64, bytes, &cursor);
    const next = get(u64, bytes, &cursor);
    if (capacity != config.token_capacity or buckets != config.bucket_count) return error.ConfigurationMismatch;
    const count: usize = @intCast(@min(next, capacity));
    if (bytes.len != try payloadLen(count)) return error.InvalidPayload;
    const gate: Gate = .{
        .identity = identity,
        .max_draft_len = get(u32, bytes, &cursor),
        .draft_limit = get(u32, bytes, &cursor),
        .rejection_streak = get(u8, bytes, &cursor),
        .cooldown = get(u8, bytes, &cursor),
        .recent_outcomes = get(u8, bytes, &cursor),
        .recent_count = get(u8, bytes, &cursor),
    };
    if (!gate.valid()) return error.InvalidPayload;
    const first = next - count;
    var span_start: u64 = 0;
    for (0..count) |offset| {
        _ = get(u32, bytes, &cursor);
        const span = get(u64, bytes, &cursor);
        const stamp = first + offset;
        if (span > stamp or (offset > 0 and span != span_start and span != stamp)) return error.InvalidPayload;
        span_start = span;
    }
    var index = try cache.Index.init(allocator, expected, config);
    cursor = header_len;
    for (0..count) |offset| {
        const token = get(u32, bytes, &cursor);
        const span = get(u64, bytes, &cursor);
        const stamp = first + offset;
        const bucket = &index.buckets[index.bucketFor(token)];
        index.cells[@intCast(stamp % capacity)] = .{
            .stamp = stamp,
            .span_start = span,
            .previous = bucket.stamp,
            .token = token,
        };
        bucket.stamp = stamp;
    }
    index.next = next;
    return .{ .index = index, .gate = gate };
}

fn put(comptime T: type, out: []u8, cursor: *usize, value: T) void {
    std.mem.writeInt(T, out[cursor.*..][0..@sizeOf(T)], value, .little);
    cursor.* += @sizeOf(T);
}

fn get(comptime T: type, bytes: []const u8, cursor: *usize) T {
    const value = std.mem.readInt(T, bytes[cursor.*..][0..@sizeOf(T)], .little);
    cursor.* += @sizeOf(T);
    return value;
}
