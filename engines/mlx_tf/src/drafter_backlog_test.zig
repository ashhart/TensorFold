//! The batched context backlog against the per-chunk append loop it replaces, and its one-buffer sequence.
const std = @import("std");
const backlog = @import("drafter_backlog.zig");
const t = std.testing;

const Run = struct { chunks: [80]backlog.Chunk = undefined, len: usize = 0, ctx_begin: u64, ctx_end: u64, clamped_begin: u64, clamped_end: u64 };

/// The flush loop as it ran before batching: one append and wait per chunk, state moved after each.
fn perChunk(window: u32, max_rows: u32, committed_end: u64, begin: u64, end: u64) Run {
    var r: Run = .{ .ctx_begin = begin, .ctx_end = end, .clamped_begin = begin, .clamped_end = end };
    const oldest = committed_end -| (@as(u64, window) - 1);
    if (r.ctx_end < oldest) {
        r.ctx_begin = oldest;
        r.ctx_end = oldest;
    }
    r.clamped_begin = r.ctx_begin;
    r.clamped_end = r.ctx_end;
    while (committed_end > r.ctx_end) {
        const behind = committed_end - r.ctx_end;
        const slot: u32 = @intCast(r.ctx_end % window);
        if (behind <= 16 and slot + behind <= window) break;
        const n: u32 = @intCast(@min(@min(behind, max_rows), window - slot));
        r.chunks[r.len] = .{ .slot = slot, .first_pos = @intCast(r.ctx_end), .rows = n };
        r.len += 1;
        r.ctx_end += n;
        r.ctx_begin = @max(r.ctx_begin, r.ctx_end -| (@as(u64, window) - 1));
    }
    return r;
}

fn expectSame(comptime window: u32, comptime max_rows: u32, committed_end: u64, begin: u64, end: u64) !void {
    const want = perChunk(window, max_rows, committed_end, begin, end);
    const got = try backlog.Plan(window, max_rows).make(committed_end, begin, end);
    try t.expectEqualSlices(backlog.Chunk, want.chunks[0..want.len], got.chunks());
    try t.expectEqual(want.ctx_begin, got.ctx_begin);
    try t.expectEqual(want.ctx_end, got.ctx_end);
    try t.expectEqual(want.clamped_begin, got.clamped_begin);
    try t.expectEqual(want.clamped_end, got.clamped_end);
}

test "drafter backlog: every small-ring state plans the per-chunk loop's chunks and range" {
    const window = 64;
    var cases: usize = 0;
    var most: usize = 0;
    for (0..3 * window + 1) |committed| {
        for (0..committed + 2) |end| {
            if (end > committed) {
                try t.expectError(error.InvalidContextRange, backlog.Plan(window, 8).make(committed, 0, end));
                continue;
            }
            for ([_]u64{ 0, end -| (window - 1), end -| 5, end }) |begin| {
                try expectSame(window, 8, committed, begin, end);
                most = @max(most, (try backlog.Plan(window, 8).make(committed, begin, end)).len);
                cases += 1;
            }
        }
    }
    try t.expect(cases > 70_000);
    try t.expect(most <= backlog.Plan(window, 8).capacity);
    try t.expect(most > 1);
}

test "drafter backlog: production window and batch at ring, clamp and fusion boundaries" {
    const window = 2048;
    const edges = [_]u64{ 0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 2031, 2032, 2033, 2047, 2048, 2049, 4095, 4096, 4097, (1 << 32) - 8192 };
    var most: usize = 0;
    for (edges) |base| {
        for ([_]u64{ 0, 1, 16, 17, 64, 65, 1000, 2046, 2047, 2048, 5000 }) |ahead| {
            for ([_]u64{ 0, 1, 7, 2047 }) |lag| {
                const committed = base + ahead;
                const end = base;
                try expectSame(window, 64, committed, end -| lag, end);
                most = @max(most, (try backlog.Plan(window, 64).make(committed, end -| lag, end)).len);
            }
        }
    }
    try t.expectEqual(@as(usize, 33), backlog.Plan(window, 64).capacity);
    try t.expect(most <= backlog.Plan(window, 64).capacity);
    try t.expectEqual(@as(usize, 0), (try backlog.Plan(window, 64).make(100, 90, 90)).len);
    const wrapped = try backlog.Plan(window, 64).make(2047 + 2, 2040, 2047);
    try t.expectEqualSlices(backlog.Chunk, &.{.{ .slot = 2047, .first_pos = 2047, .rows = 1 }}, wrapped.chunks());
    try t.expectEqual(@as(u64, 2048), wrapped.ctx_end);
}

const Event = union(enum) { begin, compute, chunk: backlog.Chunk, end, commit, wait };

const Fake = struct {
    events: [64]Event = undefined,
    len: usize = 0,
    fail_wait: bool = false,
    fn add(f: *Fake, e: Event) void {
        f.events[f.len] = e;
        f.len += 1;
    }
    pub fn beginCommandBuffer(f: *Fake) Cb {
        f.add(.begin);
        return .{ .f = f };
    }
    pub fn waitIdle(f: *Fake) !void {
        f.add(.wait);
        if (f.fail_wait) return error.GpuTimeout;
    }
    const Cb = struct {
        f: *Fake,
        pub fn beginCompute(cb: *Cb) Enc {
            cb.f.add(.compute);
            return .{ .f = cb.f };
        }
        pub fn commit(cb: *Cb) void {
            cb.f.add(.commit);
        }
    };
    const Enc = struct {
        f: *Fake,
        pub fn end(e: *Enc) void {
            e.f.add(.end);
        }
    };
    pub fn encodeChunk(f: *Fake, enc: *Enc, c: backlog.Chunk) void {
        std.debug.assert(enc.f == f);
        f.add(.{ .chunk = c });
    }
};

test "drafter backlog: all chunks share one command buffer, in order, then one wait" {
    const plan = try backlog.Plan(2048, 64).make(2047 + 200, 2000, 2040);
    try t.expectEqual(@as(usize, 4), plan.len);
    var f: Fake = .{};
    try backlog.appendAll(&f, &f, plan.chunks());
    var want: [12]Event = undefined;
    want[0] = .begin;
    want[1] = .compute;
    for (plan.chunks(), 0..) |c, i| want[2 + i] = .{ .chunk = c };
    want[6] = .end;
    want[7] = .commit;
    want[8] = .wait;
    try t.expectEqual(@as(usize, 9), f.len);
    for (want[0..9], f.events[0..9]) |w, g| try t.expect(std.meta.eql(w, g));
    var idle: Fake = .{};
    try backlog.appendAll(&idle, &idle, &.{});
    try t.expectEqual(@as(usize, 0), idle.len);
    var failing: Fake = .{ .fail_wait = true };
    try t.expectError(error.GpuTimeout, backlog.appendAll(&failing, &failing, plan.chunks()));
}

test "drafter backlog: the flush keeps the window clamp on failure and each chunk ends in a barrier" {
    const src = @embedFile("drafter_context.zig");
    const flush = src[std.mem.indexOf(u8, src, "pub fn flushBacklog").?..std.mem.indexOf(u8, src, "pub fn runContextAppend").?];
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, flush, "backlog.appendAll("));
    try t.expect(std.mem.indexOf(u8, flush, "waitIdle") == null);
    const keep = std.mem.indexOf(u8, flush, "self.ctx_end = plan.clamped_end;").?;
    const append = std.mem.indexOf(u8, flush, "backlog.appendAll(").?;
    const land = std.mem.indexOf(u8, flush, "self.ctx_end = plan.ctx_end;").?;
    try t.expect(keep < append and append < land);
    const project = src[std.mem.indexOf(u8, src, "pub fn encodeContextProject").?..];
    const tail = std.mem.trimEnd(u8, project, " \n};");
    try t.expect(std.mem.endsWith(u8, tail, "enc.barrier()"));
}
