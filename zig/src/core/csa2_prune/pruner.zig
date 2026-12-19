const std = @import("std");
const higham = @import("higham.zig");
const Allocator = std.mem.Allocator;

pub const Candidate = struct { index: usize, score: f32 };

/// NaNs sort last; equal scores (including signed zeros and infinities) use ascending key index.
pub fn better(_: void, a: Candidate, b: Candidate) bool {
    if (std.math.isNan(a.score)) return std.math.isNan(b.score) and a.index < b.index;
    if (std.math.isNan(b.score)) return true;
    return a.score > b.score or (a.score == b.score and a.index < b.index);
}

pub const SubPage = struct {
    keys: []const f32,
    first_index: usize,
    summary: higham.SubPageSummary,

    pub fn init(a: Allocator, keys: []const f32, dimensions: usize, first_index: usize, finalized: bool) !SubPage {
        var summary = try higham.SubPageSummary.init(a, keys, dimensions, finalized);
        errdefer summary.deinit(a);
        _ = std.math.add(usize, first_index, summary.rows - 1) catch return error.InvalidShape;
        return .{ .keys = keys, .first_index = first_index, .summary = summary };
    }

    pub fn deinit(self: *SubPage, a: Allocator) void {
        self.summary.deinit(a);
        self.* = undefined;
    }
};

pub const Telemetry = struct {
    pages_total: usize = 0,
    pages_pruned: usize = 0,
    pages_scanned: usize = 0,
    prune_ratio_bps: u16 = 0,

    fn finish(self: *Telemetry) void {
        if (self.pages_total != 0)
            self.prune_ratio_bps = @intCast(@as(u128, self.pages_pruned) * 10000 / self.pages_total);
    }
};

pub const Result = struct {
    items: []Candidate,
    telemetry: Telemetry,

    pub fn deinit(self: *Result, a: Allocator) void {
        a.free(self.items);
        self.* = undefined;
    }
};

/// Separate FP32 multiply and add, left to right; strict mode forbids contraction and reassociation.
pub fn score(query: []const f32, key: []const f32) f32 {
    @setFloatMode(.strict);
    std.debug.assert(query.len == key.len);
    var sum: f32 = 0;
    for (query, key) |q, k| {
        const product: f32 = q * k;
        sum = sum + product;
    }
    return sum;
}

fn validate(query: []const f32, pages: []const SubPage) !usize {
    if (query.len == 0) return error.InvalidShape;
    var total: usize = 0;
    for (pages) |page| {
        if (page.summary.center.len != query.len or page.keys.len % query.len != 0 or
            page.keys.len / query.len != page.summary.rows) return error.InvalidShape;
        total = std.math.add(usize, total, page.summary.rows) catch return error.InvalidShape;
    }
    return total;
}

fn insert(top: []Candidate, used: *usize, candidate: Candidate) void {
    var at: usize = 0;
    while (at < used.* and !better({}, candidate, top[at])) : (at += 1) {}
    if (at == top.len) return;
    const next_used = @min(used.* + 1, top.len);
    var i = next_used - 1;
    while (i > at) : (i -= 1) top[i] = top[i - 1];
    top[at] = candidate;
    used.* = next_used;
}

/// Stage one checks summaries against an exact cutoff; stage two scores every key in surviving pages.
pub fn topK(a: Allocator, query: []const f32, pages: []const SubPage, k: usize) !Result {
    const total = try validate(query, pages);
    const top = try a.alloc(Candidate, @min(k, total));
    var telemetry: Telemetry = .{ .pages_total = pages.len };
    var used: usize = 0;
    for (pages) |page| {
        if (top.len != 0 and used == top.len and higham.canPrune(query, page.summary, top[used - 1].score)) {
            telemetry.pages_pruned += 1;
            continue;
        }
        telemetry.pages_scanned += 1;
        for (0..page.summary.rows) |row| {
            const key = page.keys[row * query.len ..][0..query.len];
            const value = score(query, key);
            if (top.len != 0) insert(top, &used, .{ .index = page.first_index + row, .score = value });
        }
    }
    telemetry.finish();
    return .{ .items = top, .telemetry = telemetry };
}

/// Independent exhaustive scorer and full sort provide a planted oracle for pruning and threshold selection.
pub fn exhaustiveTopK(a: Allocator, query: []const f32, pages: []const SubPage, k: usize) !Result {
    @setFloatMode(.strict);
    const total = try validate(query, pages);
    const all = try a.alloc(Candidate, total);
    defer a.free(all);
    var at: usize = 0;
    for (pages) |page| {
        for (0..page.summary.rows) |row| {
            var sum: f32 = 0;
            for (0..query.len) |d| {
                const term: f32 = query[d] * page.keys[row * query.len + d];
                sum = sum + term;
            }
            all[at] = .{ .index = page.first_index + row, .score = sum };
            at += 1;
        }
    }
    std.mem.sort(Candidate, all, {}, better);
    const top = try a.dupe(Candidate, all[0..@min(k, total)]);
    return .{ .items = top, .telemetry = .{ .pages_total = pages.len, .pages_scanned = pages.len } };
}
