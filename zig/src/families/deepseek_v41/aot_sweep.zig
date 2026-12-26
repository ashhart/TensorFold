//! Parallel sweep for independent prefill row counts in `aot_needs.zig`, merging deterministically.
const std = @import("std");
const builtin = @import("builtin");
const aot_needs = @import("aot_needs.zig");
const block = @import("block.zig");
const block_prefill = @import("block_prefill.zig");
const Config = @import("config.zig").Config;

const max_workers = 8;

/// Every rank's shapes in one list: one kit serves them all, and at three ranks the 16-head rank's differ.
pub fn everyRank(gpa: std.mem.Allocator, n: *aot_needs.Needs, cfg: *const Config, tables: []const block.Widths, sv: aot_needs.Served, log: *std.Io.Writer) !void {
    var sr = sv;
    sr.o.rank = 0;
    while (sr.o.rank < sv.o.world) : (sr.o.rank += 1) for (tables) |*t| try aot_needs.enumerate(gpa, n, cfg, t, sr, log);
}

/// Runs `emitReplay(..., .decoder)` for short row counts `1..<max_rows`.
pub fn sweepReplayShort(
    gpa: std.mem.Allocator,
    n: *aot_needs.Needs,
    cfg: *const Config,
    w: *const block.Widths,
    o: block.Options,
    dec_layers: []const u32,
    limit: i64,
) !void {
    var m: i64 = 1;
    while (m < limit) : (m += 1) {
        var pa = std.heap.ArenaAllocator.init(gpa);
        defer pa.deinit();
        _ = try n.program(try block_prefill.emitReplay(pa.allocator(), cfg, w, o, dec_layers, m, 0, .decoder));
    }
}

/// Runs `emitCone` and records every Triton launch for `rows` in `1..=max_rows` on decoder layers.
pub fn sweepCone(
    gpa: std.mem.Allocator,
    n: *aot_needs.Needs,
    cfg: *const Config,
    w: *const block.Widths,
    o: block.Options,
    dec_layers: []const u32,
    s0: i64,
    max_rows: i64,
) !void {
    var rows: i64 = 1;
    while (rows <= max_rows) : (rows += 1) {
        var pa = std.heap.ArenaAllocator.init(gpa);
        defer pa.deinit();
        _ = try n.program(try block_prefill.emitCone(pa.allocator(), cfg, w, o, dec_layers, rows, s0, s0));
    }
}

/// Runs `emitPrefill` and records every Triton launch for `rows` in `1..=max_rows`, merging deterministically.
pub fn sweepPrefill(
    n: *aot_needs.Needs,
    cfg: *const Config,
    w: *const block.Widths,
    o: block.Options,
    layers: []const u32,
    s0: i64,
    max_rows: i64,
) !void {
    if (max_rows <= 0) return;
    const total: usize = @intCast(max_rows);
    const workers: usize = if (builtin.single_threaded or total < 32)
        1
    else
        @min(max_workers, @min(total, @max(1, std.Thread.getCpuCount() catch 4)));
    return sweepPrefillWorkers(n, cfg, w, o, layers, s0, max_rows, workers);
}

fn sweepPrefillWorkers(
    n: *aot_needs.Needs,
    cfg: *const Config,
    w: *const block.Widths,
    o: block.Options,
    layers: []const u32,
    s0: i64,
    max_rows: i64,
    workers_in: usize,
) !void {
    if (max_rows <= 0) return;
    const total: usize = @intCast(max_rows);
    const workers = @min(max_workers, @min(total, @max(1, workers_in)));
    if (workers == 1) {
        var pa = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer pa.deinit();
        var ra = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer ra.deinit();
        var rows: i64 = 1;
        while (rows <= max_rows) : (rows += 1) {
            _ = pa.reset(.retain_capacity);
            _ = ra.reset(.retain_capacity);
            const prog = try block_prefill.emitPrefill(pa.allocator(), cfg, w, o, layers, rows, s0, true);
            for (prog) |*c| if (c.triton) {
                const key = try n.reduce(ra.allocator(), c);
                const got = try n.keys.getOrPut(n.gpa, key);
                if (!got.found_existing) {
                    got.key_ptr.* = try n.gpa.dupe(u8, key);
                    got.value_ptr.* = 0;
                }
                got.value_ptr.* += 1;
            };
            n.programs += 1;
        }
        return;
    }

    const Job = struct {
        sigs: *const aot_needs.Sigs,
        cfg: *const Config,
        w: *const block.Widths,
        o: block.Options,
        layers: []const u32,
        s0: i64,
        lo: i64,
        hi: i64,
        keys_arena: std.heap.ArenaAllocator,
        keys: std.StringArrayHashMapUnmanaged(u64) = .empty,
        programs: u64 = 0,
        err: ?anyerror = null,

        fn run(job: *@This()) void {
            const view: aot_needs.Needs = .{ .gpa = std.heap.page_allocator, .sigs = job.sigs };
            var pa = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer pa.deinit();
            var ra = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer ra.deinit();
            const ka = job.keys_arena.allocator();
            var rows: i64 = job.lo;
            while (rows <= job.hi) : (rows += 1) {
                _ = pa.reset(.retain_capacity);
                _ = ra.reset(.retain_capacity);
                const prog = block_prefill.emitPrefill(pa.allocator(), job.cfg, job.w, job.o, job.layers, rows, job.s0, true) catch |e| {
                    job.err = e;
                    return;
                };
                for (prog) |*c| if (c.triton) {
                    const key = view.reduce(ra.allocator(), c) catch |e| {
                        job.err = e;
                        return;
                    };
                    const got = job.keys.getOrPut(ka, key) catch |e| {
                        job.err = e;
                        return;
                    };
                    if (!got.found_existing) {
                        got.key_ptr.* = ka.dupe(u8, key) catch |e| {
                            job.err = e;
                            return;
                        };
                        got.value_ptr.* = 0;
                    }
                    got.value_ptr.* += 1;
                };
                job.programs += 1;
            }
        }
    };

    var jobs: [max_workers]Job = undefined;
    var threads: [max_workers]?std.Thread = @splat(null);
    const base = total / workers;
    const rem = total % workers;
    var cur: i64 = 1;
    for (0..workers) |i| {
        const len: i64 = @intCast(base + @intFromBool(i < rem));
        jobs[i] = .{
            .sigs = n.sigs,
            .cfg = cfg,
            .w = w,
            .o = o,
            .layers = layers,
            .s0 = s0,
            .lo = cur,
            .hi = cur + len - 1,
            .keys_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator),
        };
        cur += len;
    }
    defer for (0..workers) |i| jobs[i].keys_arena.deinit();

    for (1..workers) |i| {
        threads[i] = std.Thread.spawn(.{}, Job.run, .{&jobs[i]}) catch null;
        if (threads[i] == null) jobs[i].run();
    }
    jobs[0].run();
    for (threads[0..workers]) |t| if (t) |th| th.join();

    for (0..workers) |i| {
        if (jobs[i].err) |e| return e;
        n.programs += jobs[i].programs;
        for (jobs[i].keys.keys(), jobs[i].keys.values()) |k, cnt| {
            const got = try n.keys.getOrPut(n.gpa, k);
            if (!got.found_existing) {
                got.key_ptr.* = try n.gpa.dupe(u8, k);
                got.value_ptr.* = 0;
            }
            got.value_ptr.* += cnt;
        }
    }
}

test "aot-sweep: parallel prefill sweep matches serial sweep exactly" {
    const gpa = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(struct { kernels: aot_needs.Sigs }, gpa, @embedFile("fixtures/aot-sigs.json"), .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    const check = @import("calls_check.zig");
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    for (0..cfg.layers) |L| try w.gm.put(a, @intCast(L), .{ (1 << 4) | (1 << 6) | (1 << 8), (1 << 4) | (1 << 10) });
    try w.dense.put(a, "dspark.main_proj", try w.k2("L40.attn.wkv"));
    var backbone: [64]u32 = undefined;
    for (backbone[0..cfg.layers], 0..) |*l, i| l.* = @intCast(i);
    const layers = backbone[0..cfg.layers];
    const Case = struct { o: block.Options, starts: []const i64 };
    const cases = [_]Case{
        .{ .o = .{ .limit = 4096 }, .starts = &.{0} },
        .{ .o = .{ .limit = 4096, .image_keep = true, .image_rows = -1 }, .starts = &.{ 0, 1, 255, 2048, 4076 } },
    };
    for (cases) |c| {
        var serial: aot_needs.Needs = .{ .gpa = gpa, .sigs = &parsed.value.kernels };
        defer serial.deinit();
        var parallel: aot_needs.Needs = .{ .gpa = gpa, .sigs = &parsed.value.kernels };
        defer parallel.deinit();
        for (c.starts) |s0| {
            try sweepPrefillWorkers(&serial, &cfg, &w, c.o, layers, s0, 20, 1);
            try sweepPrefillWorkers(&parallel, &cfg, &w, c.o, layers, s0, 20, 4);
        }
        try std.testing.expectEqual(@as(u64, 20 * c.starts.len), serial.programs);
        try std.testing.expectEqual(serial.programs, parallel.programs);
        try std.testing.expectEqual(serial.keys.count(), parallel.keys.count());
        for (serial.keys.keys(), parallel.keys.keys(), serial.keys.values()) |k, pk, cnt| {
            try std.testing.expectEqualStrings(k, pk);
            try std.testing.expectEqual(cnt, parallel.keys.get(k).?);
        }
    }
}
