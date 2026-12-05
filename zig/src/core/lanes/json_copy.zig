//! Lazy JSON-escaped prompt shadow index for SuffixLookup, recovering copies split by JSON escaping.
const std = @import("std");
const Allocator = std.mem.Allocator;
const proposer = @import("proposer.zig");
const Key = [proposer.max_ngram]u32;

const max_prompt_tokens: usize = 16384;

pub const Match = struct {
    len: i64 = 0,
    end: usize = 0,
};

pub const JsonCopy = struct {
    gpa: Allocator,
    tokens: []u32 = &.{},
    index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    recent: std.ArrayList(i64) = .empty,
    silent_for: i64 = 0,
    built: bool = false,
    cue_scanned: usize = 0,
    prev_backslash: bool = false,

    pub fn init(gpa: Allocator) JsonCopy {
        return .{ .gpa = gpa };
    }

    pub fn deinit(j: *JsonCopy) void {
        var it = j.index.valueIterator();
        while (it.next()) |list| list.deinit(j.gpa);
        j.index.deinit(j.gpa);
        if (j.tokens.len > 0) j.gpa.free(j.tokens);
        j.recent.deinit(j.gpa);
    }

    pub fn observe(j: *JsonCopy, proposed: i64, accepted: i64, window: usize, silence_rounds: i64) void {
        if (proposed <= 0) return;
        j.recent.append(j.gpa, accepted) catch return;
        if (j.recent.items.len > window) {
            const drop = j.recent.items.len - window;
            std.mem.copyForwards(i64, j.recent.items, j.recent.items[drop..]);
            j.recent.shrinkRetainingCapacity(window);
        }
        if (j.recent.items.len >= window and std.mem.max(i64, j.recent.items) == 0) {
            j.silent_for = silence_rounds;
            j.recent.clearRetainingCapacity();
        }
    }

    /// Incrementally scans newly generated tokens past `prompt_len` for literal JSON escapes (`\n` or `\"`).
    pub fn checkCue(j: *JsonCopy, codec: proposer.TextCodec, history: []const u32, tail: []const u32, prompt_len: usize) bool {
        if (prompt_len == 0 or history.len + tail.len <= prompt_len) return false;
        const start = @max(prompt_len, j.cue_scanned);
        if (codec.piece) |piece_fn| {
            if (start < history.len) {
                j.cue_scanned = history.len;
                for (history[start..]) |id| {
                    const bytes = piece_fn(codec.ctx, id) orelse {
                        j.prev_backslash = false;
                        continue;
                    };
                    if (scanEscapes(bytes, &j.prev_backslash)) return true;
                }
            }
            if (tail.len > 0) {
                const tail_start = prompt_len -| history.len;
                var carried = j.prev_backslash;
                for (tail[tail_start..]) |id| {
                    const bytes = piece_fn(codec.ctx, id) orelse {
                        carried = false;
                        continue;
                    };
                    if (scanEscapes(bytes, &carried)) return true;
                }
            }
            return false;
        }
        if (start < history.len) {
            j.cue_scanned = history.len;
            const decoded = codec.decode(codec.ctx, j.gpa, history[start..]) catch return false;
            defer j.gpa.free(decoded);
            if (scanEscapes(decoded, &j.prev_backslash)) return true;
        }
        if (tail.len > 0) {
            const tail_start = prompt_len -| history.len;
            const decoded = codec.decode(codec.ctx, j.gpa, tail[tail_start..]) catch return false;
            defer j.gpa.free(decoded);
            var carried = j.prev_backslash;
            if (scanEscapes(decoded, &carried)) return true;
        }
        return false;
    }

    pub fn build(j: *JsonCopy, codec: proposer.TextCodec, prompt_src: []const u32, ngram: usize) void {
        j.built = true;
        if (prompt_src.len < ngram + 1) return;
        const slice = if (prompt_src.len > max_prompt_tokens)
            prompt_src[prompt_src.len - max_prompt_tokens ..]
        else
            prompt_src;
        const decoded = codec.decode(codec.ctx, j.gpa, slice) catch return;
        defer j.gpa.free(decoded);
        const escaped = jsonEscape(j.gpa, decoded) catch return;
        defer j.gpa.free(escaped);
        if (escaped.len == decoded.len) return;
        const ids = codec.encode(codec.ctx, j.gpa, escaped) catch return;
        if (ids.len < ngram + 1) {
            j.gpa.free(ids);
            return;
        }
        j.tokens = ids;
        var pos: usize = ngram - 1;
        while (pos < ids.len) : (pos += 1) {
            var k: Key = @splat(0xFFFF_FFFF);
            @memcpy(k[0..ngram], ids[pos + 1 - ngram .. pos + 1]);
            const got = j.index.getOrPut(j.gpa, k) catch return;
            if (!got.found_existing) got.value_ptr.* = .empty;
            got.value_ptr.append(j.gpa, @intCast(pos)) catch return;
        }
    }

    pub fn match(j: *JsonCopy, history: []const u32, tail: []const u32, ngram: usize, min_match: i64, max_extension: i64) Match {
        if (j.silent_for > 0) {
            j.silent_for -= 1;
            return .{};
        }
        if (j.tokens.len < ngram + 1) return .{};
        const total = history.len + tail.len;
        if (total < ngram) return .{};
        var k: Key = @splat(0xFFFF_FFFF);
        for (0..ngram) |idx| k[idx] = joined(history, tail, total - ngram + idx);
        const positions = (j.index.get(k) orelse return .{}).items;
        var best_end: usize = 0;
        var best_len: i64 = 0;
        var i = positions.len;
        while (i > 0) {
            i -= 1;
            const end: usize = positions[i] + 1;
            if (end >= j.tokens.len) continue;
            var length: i64 = 0;
            while (length < max_extension and length < end and length < total and
                j.tokens[end - 1 - @as(usize, @intCast(length))] == joined(history, tail, total - 1 - @as(usize, @intCast(length))))
            {
                length += 1;
            }
            if (length > best_len) {
                best_len = length;
                best_end = end;
                if (length >= max_extension) break;
            }
        }
        if (best_len < min_match) return .{};
        return .{ .len = best_len, .end = best_end };
    }

    fn joined(history: []const u32, tail: []const u32, i: usize) u32 {
        return if (i < history.len) history[i] else tail[i - history.len];
    }
};

fn scanEscapes(bytes: []const u8, prev_bs: *bool) bool {
    for (bytes) |c| {
        if (prev_bs.*) {
            if (c == 'n' or c == '"') return true;
            prev_bs.* = (c == '\\');
            continue;
        }
        prev_bs.* = (c == '\\');
    }
    return false;
}

/// JSON string escaping for quotes, backslashes, newlines, carriage returns and tabs.
pub fn jsonEscape(gpa: Allocator, input: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, input.len + input.len / 8);
    for (input) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => try out.append(gpa, c),
        }
    }
    return out.toOwnedSlice(gpa);
}
