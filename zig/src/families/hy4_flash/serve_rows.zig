//! The host's side of a pass: each row's lookup windows, positions, cache slots and keys.
const std = @import("std");
const serve = @import("serve_metal.zig");
const index = @import("metal_index.zig");
const lookup = @import("lookup_rows.zig");
const Metal = serve.Metal;
const prompt_rows = serve.prompt_rows;
const window = serve.window;

/// Picture rows take no lookup.
fn pictures(self: *const Metal, out: *[prompt_rows]u32, tokens: []const u32) []const u32 {
    const mark: ?u32 = if (self.vision) |v| v.c.image_token else null;
    for (tokens, out[0..tokens.len]) |tk, *o| o.* = @intFromBool(mark != null and tk == mark.?);
    return out[0..tokens.len];
}

/// Engram windows and ids for `tokens` at slots start.. (the cache's history holds the tokens before start).
pub fn stage(self: *Metal, c: *const serve.Cache, start: u32, tokens: []const u32) !void {
    const before = [_][]const u32{c.hist.items[0..start]};
    const ready = if (self.ahead) |*a| a.serves(start, &before, tokens) else false;
    self.ahead = null;
    if (ready) return self.frame.takeAhead(&self.model, tokens);
    var rows: [prompt_rows]lookup.Window = undefined;
    var media: [prompt_rows]u32 = undefined;
    lookup.windows(&rows, &before, tokens, self.pad);
    try self.frame.stage(&self.model, tokens, rows[0..tokens.len], pictures(self, &media, tokens));
}

/// Read the next pass's lookup rows into the buffers this one does not use; if that fails, it reads its own.
pub fn prepare(self: *Metal, c: *const serve.Cache, start: u32, tokens: []const u32, next: []const u32) void {
    if (next.len == 0) return;
    var rows: [prompt_rows]lookup.Window = undefined;
    var media: [prompt_rows]u32 = undefined;
    const before = [_][]const u32{ c.hist.items[0..start], tokens };
    lookup.windows(&rows, &before, next, self.pad);
    self.frame.stageAhead(&self.model, rows[0..next.len], pictures(self, &media, next)) catch |err| {
        return std.log.warn("hy4: lookup rows could not be read ahead ({s})", .{@errorName(err)});
    };
    self.ahead = .of(start + @as(u32, @intCast(tokens.len)), &before, next);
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
