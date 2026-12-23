//! Persistent worker-pool multi-row picks (greedy and sampled): zero per-round thread spawns or page allocations.
const std = @import("std");
const host = @import("dsv41");
const pick = @import("pick.zig");
const target_ = @import("target.zig");

const lanes = host.lanes;
const c = std.c;

/// Rows of a window picked in parallel at once.
pub const rows = 8;
const max_workers = rows - 1;

const Batch = struct {
    logits: []const f32 = &.{},
    draws: []const u64 = &.{},
    vals: []f64 = &.{},
    ids: []const u64 = &.{},
    smp: ?lanes.Sampling = null,
    out: []u32 = &.{},
    errs: [16]?anyerror = @splat(null),
    n: usize = 0,
    vocab: usize = 0,
};

const Pool = struct {
    call_mu: c.pthread_mutex_t = .{},
    mu: c.pthread_mutex_t = .{},
    wake: c.pthread_cond_t = .{},
    done_cv: c.pthread_cond_t = .{},
    started: bool = false,
    n_workers: usize = 0,
    gen: u64 = 0,
    active: usize = 0,
    batch: Batch = .{},
    next: std.atomic.Value(u32) = .init(0),
    rem: std.atomic.Value(u32) = .init(0),

    fn ensureStarted(p: *Pool) void {
        if (p.started) return;
        p.started = true;
        const cpus = std.Thread.getCpuCount() catch 4;
        const want = @min(max_workers, if (cpus > 1) cpus - 1 else 0);
        for (0..want) |wid| {
            const th = std.Thread.spawn(.{ .stack_size = 512 * 1024 }, workerMain, .{ p, wid + 1 }) catch break;
            th.detach();
            p.n_workers += 1;
        }
    }

    fn runOne(b: *Batch, r: usize, slot: usize) void {
        const V = b.vocab;
        const row = b.logits[r * V ..][0..V];
        const smp = b.smp;
        if (smp == null or smp.?.temperature <= 0) {
            b.out[r] = pick.argmax(row);
            return;
        }
        if (pick.chooseFast(row, b.draws[r], smp.?)) |id| {
            b.out[r] = id;
            return;
        }
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const vals = b.vals[slot * V ..][0..V];
        for (vals, row) |*dst, x| dst.* = x;
        const id = lanes.sampling.choose(arena.allocator(), vals, b.ids, b.draws[r], smp.?) catch |e| {
            b.errs[r] = e;
            return;
        };
        b.out[r] = @intCast(id);
    }

    fn workerMain(p: *Pool, slot: usize) void {
        var seen: u64 = 0;
        while (true) {
            _ = c.pthread_mutex_lock(&p.mu);
            while (p.gen == seen) _ = c.pthread_cond_wait(&p.wake, &p.mu);
            seen = p.gen;
            const act = p.active;
            _ = c.pthread_mutex_unlock(&p.mu);
            if (slot > act) continue;
            const n = p.batch.n;
            while (true) {
                const r = p.next.fetchAdd(1, .acq_rel);
                if (r >= n) break;
                runOne(&p.batch, r, slot);
            }
            if (p.rem.fetchSub(1, .acq_rel) == 1) {
                _ = c.pthread_mutex_lock(&p.mu);
                _ = c.pthread_cond_signal(&p.done_cv);
                _ = c.pthread_mutex_unlock(&p.mu);
            }
        }
    }

    fn dispatch(p: *Pool, logits: []const f32, draws: []const u64, smp: ?lanes.Sampling, vals: []f64, ids: []const u64, out: []u32) !void {
        const V = ids.len;
        const n = out.len;
        if (n == 0) return;
        if (n == 1) {
            var b: Batch = .{ .logits = logits, .draws = draws, .vals = vals, .ids = ids, .smp = smp, .out = out, .n = 1, .vocab = V };
            runOne(&b, 0, 0);
            if (b.errs[0]) |e| return e;
            return;
        }
        _ = c.pthread_mutex_lock(&p.call_mu);
        defer _ = c.pthread_mutex_unlock(&p.call_mu);
        p.ensureStarted();
        if (p.n_workers == 0 or n > 16) {
            var b: Batch = .{ .logits = logits, .draws = draws, .vals = vals, .ids = ids, .smp = smp, .out = out, .n = n, .vocab = V };
            for (0..n) |r| {
                runOne(&b, r, 0);
                if (b.errs[r]) |e| return e;
            }
            return;
        }
        const act = @min(p.n_workers, n - 1);
        p.batch = .{ .logits = logits, .draws = draws, .vals = vals, .ids = ids, .smp = smp, .out = out, .n = n, .vocab = V };
        p.next.store(0, .release);
        p.rem.store(@intCast(act), .release);
        _ = c.pthread_mutex_lock(&p.mu);
        p.active = act;
        p.gen +%= 1;
        _ = c.pthread_cond_broadcast(&p.wake);
        _ = c.pthread_mutex_unlock(&p.mu);
        while (true) {
            const r = p.next.fetchAdd(1, .acq_rel);
            if (r >= n) break;
            runOne(&p.batch, r, 0);
        }
        var spins: usize = 0;
        while (p.rem.load(.acquire) > 0 and spins < 4096) : (spins += 1) std.atomic.spinLoopHint();
        if (p.rem.load(.acquire) > 0) {
            _ = c.pthread_mutex_lock(&p.mu);
            while (p.rem.load(.acquire) > 0) _ = c.pthread_cond_wait(&p.done_cv, &p.mu);
            _ = c.pthread_mutex_unlock(&p.mu);
        }
        for (0..n) |r| if (p.batch.errs[r]) |e| return e;
    }
};

var shared_pool: Pool = .{};

/// Each row's keyed pick (row r drawn at `draws[r]`) across persistent workers, bit-exact with choose.
pub fn keyed(logits: []const f32, draws: []const u64, s: lanes.Sampling, vals: []f64, ids: []const u64, out: []u32) !void {
    const V = ids.len;
    var at: usize = 0;
    while (at < draws.len) : (at += 16) {
        const n = @min(16, draws.len - at);
        try shared_pool.dispatch(logits[at * V ..][0 .. n * V], draws[at..][0..n], s, vals, ids, out[at..][0..n]);
    }
}

/// Unified window picker for both greedy and sampled segments (single or multi-row) on the persistent pool.
pub fn chooseWindow(t: *const target_.Target, logits: []const f32, draws: []const u64, smp: ?lanes.Sampling, out: []u32) !void {
    const n = out.len;
    const V = t.pick_ids.len;
    if (n == 1 or ((smp == null or smp.?.temperature <= 0) and n <= 6)) {
        for (0..n) |r| out[r] = try pick.choose(t, logits[r * V ..][0..V], draws[r], smp);
        return;
    }
    var at: usize = 0;
    while (at < n) : (at += 16) {
        const m = @min(16, n - at);
        try shared_pool.dispatch(logits[at * V ..][0 .. m * V], draws[at..][0..m], smp, t.pick_vals, t.pick_ids, out[at..][0..m]);
    }
}

test "keyed picks of a window's rows on threads equal each row picked alone" {
    const a = std.testing.allocator;
    const V = 3001;
    const n = 11;
    var prng = std.Random.DefaultPrng.init(4103);
    const logits = try a.alloc(f32, n * V);
    defer a.free(logits);
    for (logits) |*x| x.* = prng.random().floatNorm(f32) * 3;
    const ids = try a.alloc(u64, V);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    const vals = try a.alloc(f64, rows * V);
    defer a.free(vals);
    var draws: [n]u64 = undefined;
    for (&draws, 0..) |*d, i| d.* = 900 + i;
    const cases = [_]lanes.Sampling{
        .{ .seed = 7, .temperature = 0.9 },
        .{ .seed = 8, .temperature = 1.0, .top_k = 0, .top_p = 1.0 },
        .{ .seed = 9, .temperature = 0.7, .top_k = 0, .top_p = 0.8 },
        .{ .seed = 10, .temperature = 1.0, .top_k = 0, .top_p = 0.95 },
    };
    for (cases) |s| {
        var got: [n]u32 = undefined;
        try keyed(logits, &draws, s, vals, ids, &got);
        for (0..n) |r| {
            const one = vals[0..V];
            for (one, logits[r * V ..][0..V]) |*v, x| v.* = x;
            const want = try lanes.sampling.choose(a, one, ids, draws[r], s);
            try std.testing.expectEqual(@as(u32, @intCast(want)), got[r]);
        }
    }
}

test "chooseRow matches lanes.sampling.choose bit-for-bit across all regimes and edge cases" {
    const a = std.testing.allocator;
    const V: usize = 8192;
    const row = try a.alloc(f32, V);
    defer a.free(row);
    const vals = try a.alloc(f64, V);
    defer a.free(vals);
    const ids = try a.alloc(u64, V);
    defer a.free(ids);
    for (ids, 0..) |*id, idx| id.* = idx;
    var prng = std.Random.DefaultPrng.init(2026);
    const rnd = prng.random();
    const cases = [_]lanes.Sampling{
        .{ .seed = 1, .temperature = 0.0 },
        .{ .seed = 2, .temperature = 1.0, .top_k = 0, .top_p = 0.95 },
        .{ .seed = 3, .temperature = 0.7, .top_k = 0, .top_p = 0.9 },
        .{ .seed = 4, .temperature = 1.2, .top_k = 0, .top_p = 0.95, .min_p = 0.02 },
        .{ .seed = 5, .temperature = 1.0, .top_k = 20, .top_p = 0.95 },
        .{ .seed = 6, .temperature = 0.8, .top_k = 64, .top_p = 0.9, .min_p = 0.05 },
        .{ .seed = 7, .temperature = 1.0, .top_k = 0, .top_p = 1.0 },
        .{ .seed = 8, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.05 },
        .{ .seed = 9, .temperature = 1e-9, .top_k = 0, .top_p = 0.95 },
        .{ .seed = 10, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 1.5 },
    };
    for (0..8) |kind| {
        for (row, 0..) |*x, idx| {
            x.* = switch (kind) {
                0 => rnd.floatNorm(f32) * 2.5,
                1 => @floatFromInt(rnd.intRangeAtMost(i32, -8, 8)),
                2 => -20.0 + @as(f32, @floatFromInt(idx % 7)) * 0.5,
                3 => 0.0,
                4 => rnd.floatNorm(f32) * 0.1,
                5 => rnd.floatNorm(f32) * 10.0,
                6 => rnd.floatNorm(f32) * 2.5,
                else => rnd.floatNorm(f32) * 2.5,
            };
        }
        if (kind == 0) for (0..40) |k| {
            row[(k * 173 + 7) % V] = 16.0 - @as(f32, @floatFromInt(k)) * 0.2;
        };
        if (kind == 6) row[17] = std.math.nan(f32);
        if (kind == 7) row[93] = std.math.inf(f32);
        for (cases, 0..) |s, ci| {
            const draw: u64 = 500 + kind * 31 + ci;
            const got = try pick.chooseRow(a, row, vals, ids, draw, s);
            for (vals, row) |*v, x| v.* = x;
            const want: u32 = @intCast(try lanes.sampling.choose(a, vals, ids, draw, s));
            try std.testing.expectEqual(want, got);
        }
    }
}
