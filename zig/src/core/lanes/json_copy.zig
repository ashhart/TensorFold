//! Lazy JSON-escaped prompt shadow index for SuffixLookup, recovering copies split by JSON escaping.
const std = @import("std");
const Allocator = std.mem.Allocator;
const proposer = @import("proposer.zig");
const Key = [proposer.max_ngram]u32;

const source_break: u32 = 0xFFFF_FFFE;
const min_numbered_run: usize = 3;

const LineDelim = enum { tab, arrow, colon_space, pipe };

const NumberedLine = struct {
    num: u32,
    delim: LineDelim,
    body: []const u8,
};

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
    prompt_limit: usize = 16384,
    position_limit: usize = std.math.maxInt(usize),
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
        const slice = prompt_src[prompt_src.len -| j.prompt_limit..];
        const decoded = codec.decode(codec.ctx, j.gpa, slice) catch return;
        defer j.gpa.free(decoded);
        var tok_buf: std.ArrayList(u32) = .empty;
        defer tok_buf.deinit(j.gpa);
        const escaped = jsonEscape(j.gpa, decoded) catch return;
        defer j.gpa.free(escaped);
        if (escaped.len != decoded.len) {
            j.appendEncoded(codec, escaped, ngram, &tok_buf);
        }
        j.appendNumberedRuns(codec, decoded, ngram, &tok_buf);
        if (tok_buf.items.len < ngram + 1) return;
        j.tokens = tok_buf.toOwnedSlice(j.gpa) catch return;
        j.indexTokens(ngram);
    }

    fn appendEncoded(j: *JsonCopy, codec: proposer.TextCodec, text: []const u8, ngram: usize, out: *std.ArrayList(u32)) void {
        const ids = codec.encode(codec.ctx, j.gpa, text) catch return;
        defer j.gpa.free(ids);
        if (ids.len < ngram + 1) return;
        if (out.items.len > 0) out.append(j.gpa, source_break) catch return;
        out.appendSlice(j.gpa, ids) catch return;
    }

    fn appendNumberedRuns(j: *JsonCopy, codec: proposer.TextCodec, decoded: []const u8, ngram: usize, out: *std.ArrayList(u32)) void {
        var stripped: std.ArrayList(u8) = .empty;
        defer stripped.deinit(j.gpa);
        var run_start: usize = 0;
        var run_count: usize = 0;
        var run_delim: LineDelim = .tab;
        var prev_num: u32 = 0;
        var pos: usize = 0;
        while (pos < decoded.len) {
            const nl = std.mem.indexOfScalarPos(u8, decoded, pos, '\n');
            const line_end = nl orelse decoded.len;
            const next_pos = if (nl) |k| k + 1 else decoded.len;
            const line = decoded[pos..line_end];
            if (parseNumberedLine(line)) |parsed| {
                if (run_count == 0) {
                    run_start = pos;
                    run_delim = parsed.delim;
                    prev_num = parsed.num;
                    run_count = 1;
                } else if (parsed.delim == run_delim and parsed.num == prev_num + 1) {
                    prev_num = parsed.num;
                    run_count += 1;
                } else {
                    if (run_count >= min_numbered_run) j.emitRun(codec, decoded[run_start..pos], ngram, &stripped, out);
                    run_start = pos;
                    run_delim = parsed.delim;
                    prev_num = parsed.num;
                    run_count = 1;
                }
            } else {
                if (run_count >= min_numbered_run) j.emitRun(codec, decoded[run_start..pos], ngram, &stripped, out);
                run_count = 0;
            }
            pos = next_pos;
        }
        if (run_count >= min_numbered_run) j.emitRun(codec, decoded[run_start..], ngram, &stripped, out);
    }

    fn emitRun(j: *JsonCopy, codec: proposer.TextCodec, raw_run: []const u8, ngram: usize, scratch: *std.ArrayList(u8), out: *std.ArrayList(u32)) void {
        scratch.clearRetainingCapacity();
        var pos: usize = 0;
        while (pos < raw_run.len) {
            const nl = std.mem.indexOfScalarPos(u8, raw_run, pos, '\n');
            const line_end = nl orelse raw_run.len;
            const line = raw_run[pos..line_end];
            const parsed = parseNumberedLine(line) orelse break;
            scratch.appendSlice(j.gpa, parsed.body) catch return;
            if (nl != null) scratch.append(j.gpa, '\n') catch return;
            pos = if (nl) |k| k + 1 else raw_run.len;
        }
        if (scratch.items.len == 0) return;
        const escaped = jsonEscape(j.gpa, scratch.items) catch return;
        defer j.gpa.free(escaped);
        j.appendEncoded(codec, escaped, ngram, out);
    }

    fn indexTokens(j: *JsonCopy, ngram: usize) void {
        var run_len: usize = 0;
        for (j.tokens, 0..) |tok, pos| {
            if (tok == source_break) {
                run_len = 0;
                continue;
            }
            run_len += 1;
            if (run_len < ngram) continue;
            var k: Key = @splat(0xFFFF_FFFF);
            @memcpy(k[0..ngram], j.tokens[pos + 1 - ngram .. pos + 1]);
            const got = j.index.getOrPut(j.gpa, k) catch return;
            if (!got.found_existing) got.value_ptr.* = .empty;
            got.value_ptr.append(j.gpa, @intCast(pos)) catch return;
        }
    }

    /// Returns up to `limit` continuation tokens starting at `end`, stopping before any segment break.
    pub fn continuation(j: *const JsonCopy, end: usize, limit: usize) []const u32 {
        if (end >= j.tokens.len) return &.{};
        const max_len = @min(j.tokens.len - end, limit);
        var n: usize = 0;
        while (n < max_len and j.tokens[end + n] != source_break) : (n += 1) {}
        return j.tokens[end..][0..n];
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
        const oldest = positions.len -| j.position_limit;
        while (i > oldest) {
            i -= 1;
            const end: usize = positions[i] + 1;
            if (end >= j.tokens.len or j.tokens[end] == source_break) continue;
            var length: i64 = 0;
            while (length < max_extension and length < end and length < total and
                j.tokens[end - 1 - @as(usize, @intCast(length))] != source_break and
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

/// Parses a single tool-numbered line (`  12\t`, `  12→`, `12: `, or `12|`) into its line number and unnumbered body.
pub fn parseNumberedLine(line: []const u8) ?NumberedLine {
    var i: usize = 0;
    while (i < line.len and line[i] == ' ') : (i += 1) {}
    const num_start = i;
    while (i < line.len and line[i] >= '0' and line[i] <= '9' and i - num_start < 7) : (i += 1) {}
    if (i == num_start or i >= line.len) return null;
    const num = std.fmt.parseInt(u32, line[num_start..i], 10) catch return null;
    if (line[i] == '\t') return .{ .num = num, .delim = .tab, .body = line[i + 1 ..] };
    if (i + 3 <= line.len and std.mem.eql(u8, line[i .. i + 3], "\xe2\x86\x92")) {
        return .{ .num = num, .delim = .arrow, .body = line[i + 3 ..] };
    }
    if (line[i] == ':') {
        if (i + 1 == line.len or line[i + 1] == '\r') return .{ .num = num, .delim = .colon_space, .body = line[i + 1 ..] };
        if (line[i + 1] == ' ') return .{ .num = num, .delim = .colon_space, .body = line[i + 2 ..] };
        return null;
    }
    if (line[i] == '|') {
        const body_start = if (i + 1 < line.len and line[i + 1] == ' ') i + 2 else i + 1;
        return .{ .num = num, .delim = .pipe, .body = line[body_start..] };
    }
    return null;
}
