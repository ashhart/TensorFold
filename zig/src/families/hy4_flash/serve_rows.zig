//! The host's side of a pass: each row's lookup windows, positions, cache slots and keys.
const std = @import("std");
const serve = @import("serve_metal.zig");
const index = @import("metal_index.zig");
const engram = @import("engram.zig");
const Metal = serve.Metal;
const prompt_rows = serve.prompt_rows;
const window = serve.window;

/// Lookup rows read before their pass: their first slot, the tokens their windows reach back to, and their own.
pub const Ahead = struct { start: u32, before: [engram.order - 1]?u32, tokens: [prompt_rows]u32, n: u32 };

/// Each row's token and those before it: from its own pass, then `before` (the tokens up to it), then padding.
fn windows(self: *const Metal, out: *[prompt_rows][engram.order]u32, before: []const []const u32, tokens: []const u32) void {
    for (tokens, 0..) |tk, r| {
        out[r][0] = tk;
        for (1..engram.order) |lag| out[r][lag] = if (lag <= r) tokens[r - lag] else back(before, lag - r) orelse self.pad;
    }
}

/// The token `lag` places before the end of `runs` laid end to end.
fn back(runs: []const []const u32, lag: usize) ?u32 {
    var left = lag;
    var i = runs.len;
    while (i > 0) {
        i -= 1;
        if (left <= runs[i].len) return runs[i][runs[i].len - left];
        left -= runs[i].len;
    }
    return null;
}

/// The tokens before a pass that its rows' windows read, nearest first.
fn reach(runs: []const []const u32) [engram.order - 1]?u32 {
    var out: [engram.order - 1]?u32 = undefined;
    for (&out, 1..) |*x, lag| x.* = back(runs, lag);
    return out;
}

/// Picture rows take no lookup.
fn pictures(self: *const Metal, out: *[prompt_rows]u32, tokens: []const u32) []const u32 {
    const mark: ?u32 = if (self.vision) |v| v.c.image_token else null;
    for (tokens, out[0..tokens.len]) |tk, *o| o.* = @intFromBool(mark != null and tk == mark.?);
    return out[0..tokens.len];
}

/// Engram windows and ids for `tokens` at slots start.. (the cache's history holds the tokens before start).
pub fn stage(self: *Metal, c: *const serve.Cache, start: u32, tokens: []const u32) !void {
    const before = [_][]const u32{c.hist.items[0..start]};
    const ready = if (self.ahead) |a| a.start == start and std.meta.eql(a.before, reach(&before)) and std.mem.eql(u32, a.tokens[0..a.n], tokens) else false;
    self.ahead = null;
    if (ready) return self.frame.takeAhead(&self.model, tokens);
    var rows: [prompt_rows][engram.order]u32 = undefined;
    var media: [prompt_rows]u32 = undefined;
    windows(self, &rows, &before, tokens);
    try self.frame.stage(&self.model, tokens, rows[0..tokens.len], pictures(self, &media, tokens));
}

/// Read the lookup rows of the pass after `tokens`, into the buffers the running pass does not use.
pub fn prepare(self: *Metal, c: *const serve.Cache, start: u32, tokens: []const u32, next: []const u32) !void {
    if (next.len == 0) return;
    var rows: [prompt_rows][engram.order]u32 = undefined;
    var media: [prompt_rows]u32 = undefined;
    const before = [_][]const u32{ c.hist.items[0..start], tokens };
    windows(self, &rows, &before, next);
    try self.frame.stageAhead(&self.model, rows[0..next.len], pictures(self, &media, next));
    self.ahead = .{ .start = start + @as(u32, @intCast(tokens.len)), .before = reach(&before), .tokens = undefined, .n = @intCast(next.len) };
    @memcpy(self.ahead.?.tokens[0..next.len], next);
}

/// Positions, write slots and the key lists and ranges of `n` rows at start.., and the indexer's rows.
pub fn layout(self: *Metal, c: *const serve.Cache, start: u32, n: u32) !void {
    const base = c.base;
    const pos3 = self.positions.slice(i32, prompt_rows * 3);
    const wr = self.writes.slice(i32, prompt_rows);
    const sw = self.slide_writes.slice(i32, prompt_rows);
    const last_end = start + n;
    try self.frame.index.stage(start, n);
    if (c.pictures != null) {
        const g0, const count = self.frame.index.groupRange();
        for (self.frame.index.group_positions.slice([3]i32, count), 0..) |*p, g| p.* = c.position((g0 + @as(u32, @intCast(g))) * 4);
    }
    const lists = self.frame.index.selects();
    const sparse_stride: u32 = if (lists) index.keys_a_row else ((last_end + window - 1) / window) * window;
    const sk = self.slide_keys.slice(u32, prompt_rows * window);
    const sc = self.slide_counts.slice(u32, prompt_rows);
    const pk = self.sparse_keys.slice(u32, prompt_rows * index.keys_a_row);
    const pc = self.sparse_counts.slice(u32, prompt_rows);
    for (0..n) |r| {
        const pos = start + @as(u32, @intCast(r));
        const end = pos + 1;
        pos3[r * 3 ..][0..3].* = c.position(pos);
        wr[r] = @intCast(pos);
        sw[r] = @intCast(pos - base);
        const count = @min(end, window);
        for (0..count) |j| sk[r * window + j] = end - base - count + @as(u32, @intCast(j));
        sc[r] = count;
        if (!lists) {
            for (0..end) |j| pk[r * sparse_stride + j] = @intCast(j);
            pc[r] = end;
        }
        self.slide_ranges.slice([2]u32, prompt_rows)[r] = .{ end - base - count, end - base };
        self.sparse_ranges.slice([2]u32, prompt_rows)[r] = .{ 0, end };
    }
    for (self.lanes, self.sliding) |*lane, slide| {
        lane.key_stride = if (slide) window else sparse_stride;
        lane.rows.live_keys = if (slide) @min(last_end, window) else if (lists) index.keys_a_row else last_end;
    }
}

test "Hy4 rows: a token's place back crosses from the pass before into the history, then runs out" {
    const runs = [_][]const u32{ &.{ 1, 2, 3 }, &.{ 4, 5 } };
    for ([_]usize{ 1, 2, 3, 5 }, [_]u32{ 5, 4, 3, 1 }) |lag, want| try std.testing.expectEqual(@as(?u32, want), back(&runs, lag));
    try std.testing.expectEqual(@as(?u32, null), back(&runs, 6));
}
