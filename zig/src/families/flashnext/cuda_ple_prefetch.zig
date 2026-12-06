//! Cached positional PLE gathers and background prompt/draft read-ahead.
const std = @import("std");
const core = @import("core");
const ple = @import("cuda_ple.zig");
const reader_mod = @import("cuda_ple_cached.zig");
const Ngram = ple.Ngram;
const max_n = ple.max_n;
const max_heads = ple.max_heads;
const max_shards = 128;
const lastIds = ple.lastIds;

/// The positional reader over the shards' files: where each shard's codes and scales sit in them.
pub fn open(g: *Ngram, io: std.Io) !void {
    const dh = g.hash.dh;
    var paths: [max_shards][:0]const u8 = undefined;
    var shards: [max_shards]reader_mod.Shard = undefined;
    if (g.reader != null or g.format != .nvfp4 or g.files.items.len > paths.len or dh % 16 != 0) return error.UnexpectedTensor;
    for (g.files.items, 0..) |o, i| paths[i] = o.path;
    for (g.tables[0..g.hash.shards], 0..) |t, s| {
        const at = @intFromPtr(t.codes.ptr);
        const fi = for (g.files.items, 0..) |o, i| {
            const base = @intFromPtr(o.file.map.memory.ptr);
            if (at >= base and at < base + o.file.map.memory.len) break i;
        } else return error.UnexpectedTensor;
        const base = @intFromPtr(g.files.items[fi].file.map.memory.ptr);
        const scales_at = @intFromPtr(t.scales.ptr);
        if (scales_at < base or scales_at + t.scales.len > base + g.files.items[fi].file.map.memory.len) return error.UnexpectedTensor;
        shards[s] = .{ .file = @intCast(fi), .codes_at = at - base, .scales_at = scales_at - base };
    }
    g.reader = try reader_mod.Reader.create(g.gpa, io, paths[0..g.files.items.len], shards[0..g.hash.shards], g.hash.starts[0 .. g.hash.shards + 1], dh / 2, dh / 16, reader_mod.cacheSlots(), reader_mod.workers());
}

/// Reads a copied prompt chunk's rows into the reader cache in the background.
pub fn chunk(g: *Ngram, history: []const i64, tokens: []const u32) void {
    const rd = g.reader orelse return;
    if (rd.want_workers == 0 or history.len != g.hash.n - 1 or tokens.len == 0) return;
    if (g.ahead_thread) |th| th.join();
    g.ahead_thread = null;
    const job = g.gpa.create(AheadJob) catch return;
    job.* = .{ .g = g, .tokens = g.gpa.dupe(u32, tokens) catch {
        g.gpa.destroy(job);
        return;
    }, .hist = undefined };
    @memcpy(job.hist[0..history.len], history);
    g.ahead_thread = std.Thread.spawn(.{}, AheadJob.run, .{job}) catch {
        g.gpa.free(job.tokens);
        g.gpa.destroy(job);
        return;
    };
}

const AheadJob = struct {
    g: *Ngram,
    tokens: []u32,
    hist: [max_n]i64,

    fn run(job: *AheadJob) void {
        const g = job.g;
        defer {
            g.gpa.free(job.tokens);
            g.gpa.destroy(job);
        }
        const heads = g.hash.heads;
        const ids = g.gpa.alloc(i64, job.tokens.len * heads) catch return;
        defer g.gpa.free(ids);
        const hist = job.hist[0 .. g.hash.n - 1];
        for (job.tokens, 0..) |token, t| {
            lastIds(g.hash, hist, token, ids[t * heads ..][0..heads]) catch return;
            for (0..hist.len - 1) |i| hist[i] = hist[i + 1];
            hist[hist.len - 1] = token;
        }
        g.reader.?.prefetch(ids);
    }
};

/// A decode round's drafted tokens as the head picks them: their rows are read while the head drafts the next ones.
pub const Ahead = struct {
    const max_lanes = 64;
    g: *const Ngram,
    hist: [max_lanes][max_n]i64 = undefined,
    initialized: [max_lanes]bool = @splat(false),
    ids: [max_lanes * max_heads]i64 = undefined,
    n: usize = 0,

    /// Null unless TF_FLASHNEXT_DRAFT_AHEAD=1 and the table is read by positional reads.
    pub fn init(g: *const Ngram) ?Ahead {
        const rd = g.reader orelse return null;
        if (!reader_mod.draftAhead() or rd.want_workers == 0) return null;
        return .{ .g = g };
    }

    /// Lane `k`'s history (the n - 1 ids before its next token).
    pub fn lane(a: *Ahead, k: usize, history: []const i64) void {
        if (k >= max_lanes) return;
        a.initialized[k] = history.len == a.g.hash.n - 1;
        if (a.initialized[k]) @memcpy(a.hist[k][0..history.len], history);
    }

    /// Lane `k`'s next token: its row ids join the batch `flush` sends.
    pub fn push(a: *Ahead, k: usize, token: u32) void {
        const heads = a.g.hash.heads;
        if (k >= max_lanes or !a.initialized[k]) return;
        if (a.n + heads > a.ids.len) a.flush();
        const hist = a.hist[k][0 .. a.g.hash.n - 1];
        lastIds(a.g.hash, hist, token, a.ids[a.n..][0..heads]) catch return;
        a.n += heads;
        for (0..hist.len - 1) |i| hist[i] = hist[i + 1];
        hist[hist.len - 1] = token;
    }

    /// Asks the reader's threads for the rows pushed since the last flush.
    pub fn flush(a: *Ahead) void {
        if (a.n > 0) a.g.reader.?.prefetch(a.ids[0..a.n]);
        a.n = 0;
    }
};

/// Dequantize a row from the positional row cache, propagating short-read or I/O errors.
pub fn fill(g: *const Ngram, id: i64, shard: usize, row: []u16) !void {
    var raw: [reader_mod.max_row]u8 = undefined;
    try g.reader.?.get(id, &raw);
    const t = g.tables[shard];
    const rc = t.width / 2;
    const one: core.nvfp4_rows.Table = .{ .codes = raw[0..rc], .scales = raw[rc..][0 .. t.width / 16], .rows = 1, .width = t.width, .global = t.global };
    try one.gather(&.{0}, row);
}

/// Read the current and next chunk ahead, owning their tokens and retaining the sequence history.
pub fn warmNext(g: *Ngram, ahead_to: *usize, ids: []const u32, history: []const i64, at: usize, stop: usize, rows: usize) void {
    if (!g.warm_ahead) return;
    if (g.reader == null) return g.warmAhead(ids, stop, @min(ids.len, stop + rows));
    const n1 = g.hash.n - 1;
    if (n1 != history.len) return;
    const to = @min(ids.len, stop + rows);
    const from = @max(ahead_to.*, at);
    if (from >= to) return;
    var hist: [max_n]i64 = undefined;
    if (from == at) {
        @memcpy(hist[0..n1], history);
    } else {
        if (from < n1) return;
        for (0..n1) |k| hist[k] = ids[from - n1 + k];
    }
    chunk(g, hist[0..n1], ids[from..to]);
    ahead_to.* = to;
}

var shared_gathers: usize = 0;

/// TF_FLASHNEXT_GATHER_LOG=1 reports prompt gathers and the cache counters of every hundred shared gathers.
pub fn join(g: *const Ngram, io: std.Io, thread: ?std.Thread, gather: anytype, n: usize, pos: usize, prompt: bool) void {
    const on = @import("sys").environment.read(bool, "TF_FLASHNEXT_GATHER_LOG", false) catch false;
    const t0 = if (on) std.Io.Clock.awake.now(io).toNanoseconds() else 0;
    if (thread) |th| th.join();
    if (!on or thread == null) return;
    if (prompt) {
        const wait = std.Io.Clock.awake.now(io).toNanoseconds() - t0;
        std.debug.print("gather: prompt chunk of {d} rows at {d}: gather {d:.2} ms, join wait {d:.2} ms\n", .{ n, pos, @as(f64, @floatFromInt(gather.ns)) / 1e6, @as(f64, @floatFromInt(wait)) / 1e6 });
    } else {
        shared_gathers += 1;
        if (shared_gathers % 100 != 0) return;
    }
    if (g.reader) |rd| {
        const q = rd.take();
        std.debug.print("gather rows: {d} cache hits ({d} after a wait), {d} own reads, {d} read ahead ({d} skipped) of {d} asked\n", .{ q.hits, q.waited, q.own, q.ahead, q.skipped, q.rows });
    }
}
