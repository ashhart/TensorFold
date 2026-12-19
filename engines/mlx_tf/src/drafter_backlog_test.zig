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

const GuardedCtx = struct {
    can_reset: bool = true,
    begun: usize = 0,
    encoded: usize = 0,
    ended: usize = 0,
    committed: usize = 0,
    waited: usize = 0,

    pub fn canReset(self: *const @This()) bool {
        return self.can_reset;
    }
    pub fn beginCommandBuffer(self: *@This()) Cb {
        self.begun += 1;
        return .{ .ctx = self };
    }
    pub fn waitIdle(self: *@This()) !void {
        self.waited += 1;
    }
    const Cb = struct {
        ctx: *GuardedCtx,
        pub fn beginCompute(cb: *Cb) Enc {
            return .{ .ctx = cb.ctx };
        }
        pub fn commit(cb: *Cb) void {
            cb.ctx.committed += 1;
        }
    };
    const Enc = struct {
        ctx: *GuardedCtx,
        pub fn end(e: *Enc) void {
            e.ctx.ended += 1;
        }
    };
    pub fn encodeChunk(self: *@This(), enc: *Enc, _: backlog.Chunk) void {
        std.debug.assert(enc.ctx == self);
        self.encoded += 1;
    }
};

test "drafter backlog: appendAll refuses busy or poisoned context before beginCommandBuffer" {
    const plan = try backlog.Plan(2048, 64).make(2047 + 200, 2000, 2040);
    var busy = GuardedCtx{ .can_reset = false };
    try t.expectError(error.ModelBusy, backlog.appendAll(&busy, &busy, plan.chunks()));
    try t.expectEqual(@as(usize, 0), busy.begun);
    try t.expectEqual(@as(usize, 0), busy.encoded);
    try t.expectEqual(@as(usize, 0), busy.ended);
    try t.expectEqual(@as(usize, 0), busy.committed);
    try t.expectEqual(@as(usize, 0), busy.waited);

    var ready = GuardedCtx{ .can_reset = true };
    try backlog.appendAll(&ready, &ready, plan.chunks());
    try t.expectEqual(@as(usize, 1), ready.begun);
    try t.expectEqual(plan.len, ready.encoded);
    try t.expectEqual(@as(usize, 1), ready.ended);
    try t.expectEqual(@as(usize, 1), ready.committed);
    try t.expectEqual(@as(usize, 1), ready.waited);
}

test "drafter backlog: runContextAppend and propose gate on ctx.canReset before GPU work" {
    const ctx_src = @embedFile("drafter_context.zig");
    const run_fn = ctx_src[std.mem.indexOf(u8, ctx_src, "pub fn runContextAppend").?..std.mem.indexOf(u8, ctx_src, "pub fn encodeContextProject").?];
    const run_guard = std.mem.indexOf(u8, run_fn, "self.ctx.canReset()") orelse return error.MissingRunContextGuard;
    const run_begin = std.mem.indexOf(u8, run_fn, "self.ctx.beginCommandBuffer()").?;
    try t.expect(run_guard < run_begin);

    const prop_src = @embedFile("drafter_propose.zig");
    const prop_fn = prop_src[std.mem.indexOf(u8, prop_src, "pub fn propose(").?..];
    const prop_guard = std.mem.indexOf(u8, prop_fn, "self.ctx.canReset()") orelse return error.MissingProposeGuard;
    const prop_stage = std.mem.indexOf(u8, prop_fn, "self.tokens_buf.slice(").?;
    const prop_begin = std.mem.indexOf(u8, prop_fn, "self.ctx.beginCommandBuffer()").?;
    try t.expect(prop_guard < prop_stage and prop_stage < prop_begin);
}

const FallibleCtx = struct {
    fail_begin: bool = false,
    fail_compute: bool = false,
    fail_chunk_at: ?usize = null,
    fail_commit: bool = false,
    begun: usize = 0,
    computed: usize = 0,
    encoded: usize = 0,
    ended: usize = 0,
    committed: usize = 0,
    waited: usize = 0,

    pub fn beginCommandBuffer(self: *@This()) !Cb {
        self.begun += 1;
        if (self.fail_begin) return error.BeginFailed;
        return .{ .ctx = self };
    }
    pub fn waitIdle(self: *@This()) !void {
        self.waited += 1;
    }
    const Cb = struct {
        ctx: *FallibleCtx,
        pub fn beginCompute(cb: *Cb) !Enc {
            cb.ctx.computed += 1;
            if (cb.ctx.fail_compute) return error.ComputeFailed;
            return .{ .ctx = cb.ctx };
        }
        pub fn commit(cb: *Cb) !void {
            cb.ctx.committed += 1;
            if (cb.ctx.fail_commit) return error.CommitFailed;
        }
    };
    const Enc = struct {
        ctx: *FallibleCtx,
        pub fn end(e: *Enc) void {
            e.ctx.ended += 1;
        }
    };
    pub fn encodeChunk(self: *@This(), enc: *Enc, _: backlog.Chunk) !void {
        std.debug.assert(enc.ctx == self);
        if (self.fail_chunk_at == self.encoded) return error.EncodeFailed;
        self.encoded += 1;
    }
};

test "drafter backlog: fallible encodeChunk ends encoder without committing or waiting" {
    const plan = try backlog.Plan(2048, 64).make(2047 + 200, 2000, 2040);
    var mid = FallibleCtx{ .fail_chunk_at = 1 };
    try t.expectError(error.EncodeFailed, backlog.appendAll(&mid, &mid, plan.chunks()));
    try t.expectEqual(@as(usize, 1), mid.begun);
    try t.expectEqual(@as(usize, 1), mid.computed);
    try t.expectEqual(@as(usize, 1), mid.encoded);
    try t.expectEqual(@as(usize, 1), mid.ended);
    try t.expectEqual(@as(usize, 0), mid.committed);
    try t.expectEqual(@as(usize, 0), mid.waited);

    var bad_begin = FallibleCtx{ .fail_begin = true };
    try t.expectError(error.BeginFailed, backlog.appendAll(&bad_begin, &bad_begin, plan.chunks()));
    try t.expectEqual(@as(usize, 0), bad_begin.computed);
    try t.expectEqual(@as(usize, 0), bad_begin.ended);

    var bad_compute = FallibleCtx{ .fail_compute = true };
    try t.expectError(error.ComputeFailed, backlog.appendAll(&bad_compute, &bad_compute, plan.chunks()));
    try t.expectEqual(@as(usize, 0), bad_compute.encoded);
    try t.expectEqual(@as(usize, 0), bad_compute.ended);

    var bad_commit = FallibleCtx{ .fail_commit = true };
    try t.expectError(error.CommitFailed, backlog.appendAll(&bad_commit, &bad_commit, plan.chunks()));
    try t.expectEqual(plan.len, bad_commit.encoded);
    try t.expectEqual(@as(usize, 1), bad_commit.ended);
    try t.expectEqual(@as(usize, 1), bad_commit.committed);
    try t.expectEqual(@as(usize, 0), bad_commit.waited);
}
