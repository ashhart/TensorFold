//! Host tests of gpu_plan: 40- vs 80-core command-buffer cuts, their FLOP bounds, and the seam's buffer sequence.
const std = @import("std");
const t = std.testing;
const mg = @import("muse_glimmer");
const config = mg.config;
const plan = mg.gpu_plan;

fn glimmer() config.Config {
    var c: config.Config = .{};
    for (0..c.layers) |li| c.is_full[li] = (li % 6 == 5);
    return c;
}

fn groups(c: *const config.Config, rows: u32, kv_end: u32, cores: u32, out: []u32) []u32 {
    var cuts: plan.Cuts = .{ .budget = plan.budget(cores) };
    var n: usize = 0;
    out[0] = 0;
    for (0..c.layers) |li| {
        if (cuts.take(plan.layerFlops(c, li, rows, kv_end))) {
            n += 1;
            out[n] = 0;
        }
        out[n] += 1;
    }
    return out[0 .. n + 1];
}

test "EXL3 fallback rows planning uses the detected 40 or 80 cores, else the earlier fixed guess" {
    try t.expectEqual(@as(u32, 40), plan.exl3Cores(40, true));
    try t.expectEqual(@as(u32, 80), plan.exl3Cores(80, true));
    try t.expectEqual(@as(u32, 10), plan.exl3Cores(10, true));
    try t.expectEqual(@as(u32, 64), plan.exl3Cores(0, true));
    try t.expectEqual(@as(u32, 32), plan.exl3Cores(0, false));
}

test "layer FLOPs follow the config: dense weights plus every key of full layers, the window of sliding ones" {
    const c = glimmer();
    const dense: u64 = 967_835_648;
    try t.expectEqual(dense, plan.layerFlops(&c, 0, 1, 0));
    try t.expectEqual(2048 * (dense + 2048 * 16384), plan.layerFlops(&c, 0, 2048, 8192));
    try t.expectEqual(2048 * (dense + 8192 * 16384), plan.layerFlops(&c, 5, 2048, 8192));
    try t.expectEqual(16 * (dense + 100 * 16384), plan.layerFlops(&c, 4, 16, 100));
    try t.expectEqual(std.math.maxInt(u64), plan.layerFlops(&c, 5, std.math.maxInt(u32), std.math.maxInt(u32)));
}

test "a 2048-row 8K prefill takes 11 buffers on 40 cores and 6 on 80, each within its core-scaled budget" {
    const c = glimmer();
    var buf: [64]u32 = undefined;
    try t.expectEqualSlices(u32, &.{ 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 2 }, groups(&c, 2048, 8192, 40, &buf));
    try t.expectEqualSlices(u32, &.{ 10, 10, 10, 10, 10, 2 }, groups(&c, 2048, 8192, 80, &buf));
    for ([_]u32{ 10, 40, 80 }) |cores| {
        for ([_]u32{ 4096, 8192 }) |kv| {
            var li: usize = 0;
            for (groups(&c, 2048, kv, cores, &buf)) |len| {
                var sum: u64 = 0;
                for (li..li + len) |l| sum += plan.layerFlops(&c, l, 2048, kv);
                try t.expect(len == 1 or sum <= plan.budget(cores));
                li += len;
            }
            try t.expectEqual(@as(usize, c.layers), li);
        }
    }
    try t.expectEqual(@as(u32, 11), plan.bufferCount(&c, 2048, 4096, 40));
    try t.expectEqual(@as(u32, 6), plan.bufferCount(&c, 2048, 4096, 80));
}

test "decode and 4-slot verify rounds stay one buffer on 40 and 80 cores; unknown cores plan as 10 cores" {
    const c = glimmer();
    for ([_]u32{ 0, 10, 40, 80 }) |cores| {
        try t.expectEqual(@as(u32, 1), plan.bufferCount(&c, 1, 4096, cores));
        try t.expectEqual(@as(u32, 1), plan.bufferCount(&c, 16, 4096, cores));
    }
    for ([_]u32{ 40, 80 }) |cores| {
        try t.expectEqual(@as(u32, 1), plan.bufferCount(&c, 64, 8192, cores));
        try t.expectEqual(@as(u32, 1), plan.bufferCount(&c, 64, 131072, cores));
    }
    try t.expectEqual(@as(u32, 2), plan.bufferCount(&c, 64, 8192, 10));
    try t.expectEqual(plan.bufferCount(&c, 2048, 8192, 10), plan.bufferCount(&c, 2048, 8192, 0));
    try t.expectEqual(@as(u32, 52), plan.bufferCount(&c, 2048, 8192, 0));
}

test "more cores never add buffers and more rows or keys never remove them; a lone layer is never split" {
    const c = glimmer();
    const rows = [_]u32{ 1, 16, 64, 128, 512, 1024, 2048 };
    const keys = [_]u32{ 1, 2048, 4096, 8192, 131072, 1048576 };
    const cores = [_]u32{ 10, 20, 40, 60, 80 };
    for (rows) |r| for (keys) |kv| for (cores[0 .. cores.len - 1], cores[1..]) |lo, hi| {
        try t.expect(plan.bufferCount(&c, r, kv, hi) <= plan.bufferCount(&c, r, kv, lo));
    };
    for (cores) |n| for (keys) |kv| for (rows[0 .. rows.len - 1], rows[1..]) |lo, hi| {
        try t.expect(plan.bufferCount(&c, lo, kv, n) <= plan.bufferCount(&c, hi, kv, n));
    };
    for (cores) |n| for (rows) |r| for (keys[0 .. keys.len - 1], keys[1..]) |lo, hi| {
        try t.expect(plan.bufferCount(&c, r, lo, n) <= plan.bufferCount(&c, r, hi, n));
    };
    try t.expectEqual(@as(u32, 17), plan.bufferCount(&c, 2048, 1048576, 40));
    try t.expect(plan.bufferCount(&c, 2048, 1048576, 10) <= c.layers);
}

test "kvEnd is the furthest slot position plus its segment rows" {
    const S = struct { pos: u32 };
    const G = struct { slot: u32, rows: u32 };
    const streams = [_]S{ .{ .pos = 4000 }, .{ .pos = 100 }, .{ .pos = 7000 } };
    try t.expectEqual(@as(u32, 4016), plan.kvEnd(&streams, &[_]G{ .{ .slot = 1, .rows = 16 }, .{ .slot = 0, .rows = 16 } }));
    try t.expectEqual(@as(u32, 9048), plan.kvEnd(&streams, &[_]G{.{ .slot = 2, .rows = 2048 }}));
    try t.expectEqual(@as(u32, 0), plan.kvEnd(&streams, &[_]G{}));
}

const Fake = struct {
    const Mode = enum { serial, concurrent };
    const Ev = union(enum) { open: Mode, dispatch: u32, end, commit, wait };
    const Log = struct { ev: std.ArrayList(Ev) = .empty, fail_at: ?u32 = null, cbs: u32 = 0 };

    const Enc = struct {
        id: usize,
        log: *Log,
        mode: Mode,
        pub fn dispatchType(e: Enc) Mode {
            return e.mode;
        }
        pub fn end(e: Enc) void {
            e.log.ev.append(t.allocator, .end) catch unreachable;
        }
        fn dispatch(e: Enc, n: u32) void {
            e.log.ev.append(t.allocator, .{ .dispatch = n }) catch unreachable;
        }
    };
    const Cb = struct {
        n: u32,
        log: *Log,
        pub fn compute(cb: Cb, mode: Mode) Enc {
            cb.log.ev.append(t.allocator, .{ .open = mode }) catch unreachable;
            return .{ .id = cb.n, .log = cb.log, .mode = mode };
        }
        pub fn commit(cb: Cb) void {
            cb.log.ev.append(t.allocator, .commit) catch unreachable;
        }
        pub fn wait(cb: Cb) void {
            cb.log.ev.append(t.allocator, .wait) catch unreachable;
        }
        pub fn failure(cb: Cb) ?[*:0]const u8 {
            return if (cb.log.fail_at == cb.n) "fake failure" else null;
        }
    };
    const Queue = struct {
        log: *Log,
        pub fn commandBufferUnretained(q: Queue) Cb {
            q.log.cbs += 1;
            return .{ .n = q.log.cbs, .log = q.log };
        }
    };
};

fn runPass(log: *Fake.Log, c: *const config.Config, rows: u32, pos: u32, cores: u32) !struct { buffers: u32, ok: bool } {
    const SeamT = plan.Seam(Fake.Queue);
    const S = struct { pos: u32 };
    const G = struct { slot: u32, rows: u32 };
    var seam = SeamT.open(.{ .log = log }, c, rows, &[_]S{.{ .pos = pos }}, &[_]G{.{ .slot = 0, .rows = rows }}, cores);
    var e = seam.enc;
    e.dispatch(1000);
    for (0..c.layers) |li| {
        e.dispatch(@intCast(li));
        e = seam.after(li, e);
    }
    e.dispatch(2000);
    const ok = seam.finish();
    return .{ .buffers = seam.buffers, .ok = ok };
}

test "the seam keeps every dispatch in order and cuts only between the planned layers" {
    const c = glimmer();
    for ([_]u32{ 10, 40, 80 }) |cores| {
        for ([_]struct { rows: u32, pos: u32 }{ .{ .rows = 2048, .pos = 6144 }, .{ .rows = 16, .pos = 4096 }, .{ .rows = 1, .pos = 0 } }) |p| {
            var log: Fake.Log = .{};
            defer log.ev.deinit(t.allocator);
            const r = try runPass(&log, &c, p.rows, p.pos, cores);
            try t.expect(r.ok);
            const want = plan.bufferCount(&c, p.rows, p.pos + p.rows, cores);
            try t.expectEqual(want, r.buffers);
            var buf: [64]u32 = undefined;
            const g = groups(&c, p.rows, p.pos + p.rows, cores, &buf);
            var order: std.ArrayList(u32) = .empty;
            defer order.deinit(t.allocator);
            var opens: u32 = 0;
            var commits: u32 = 0;
            var last_dispatch: ?u32 = null;
            var boundaries: std.ArrayList(u32) = .empty;
            defer boundaries.deinit(t.allocator);
            for (log.ev.items, 0..) |ev, i| switch (ev) {
                .open => |mode| {
                    try t.expectEqual(Fake.Mode.concurrent, mode);
                    opens += 1;
                    if (opens > 1) try boundaries.append(t.allocator, last_dispatch.?);
                },
                .dispatch => |n| {
                    try order.append(t.allocator, n);
                    last_dispatch = n;
                },
                .end => try t.expect(log.ev.items[i + 1] == .commit and log.ev.items[i + 2] == .wait),
                .commit => commits += 1,
                .wait => {},
            };
            try t.expectEqual(want, opens);
            try t.expectEqual(want, commits);
            try t.expectEqual(@as(usize, c.layers + 2), order.items.len);
            try t.expectEqual(@as(u32, 1000), order.items[0]);
            for (order.items[1 .. order.items.len - 1], 0..) |n, li| try t.expectEqual(@as(u32, @intCast(li)), n);
            try t.expectEqual(@as(u32, 2000), order.items[order.items.len - 1]);
            var at: u32 = 0;
            for (g[0 .. g.len - 1], boundaries.items) |len, b| {
                at += len;
                try t.expectEqual(at - 1, b);
            }
        }
    }
}

test "the seam reopens a serial encoder serially and reports a failed middle buffer" {
    const c = glimmer();
    var log: Fake.Log = .{ .fail_at = 2 };
    defer log.ev.deinit(t.allocator);
    const r = try runPass(&log, &c, 2048, 6144, 40);
    try t.expectEqual(@as(u32, 11), r.buffers);
    try t.expect(!r.ok);
    var serial_log: Fake.Log = .{};
    defer serial_log.ev.deinit(t.allocator);
    var seam = plan.Seam(Fake.Queue).open(.{ .log = &serial_log }, &c, 2048, &[_]struct { pos: u32 }{.{ .pos = 0 }}, &[_]struct { slot: u32, rows: u32 }{.{ .slot = 0, .rows = 2048 }}, 40);
    seam.enc.mode = .serial;
    var e = seam.enc;
    for (0..c.layers) |li| e = seam.after(li, e);
    try t.expect(seam.finish());
    var serial_opens: u32 = 0;
    for (serial_log.ev.items) |ev| if (ev == .open and ev.open == .serial) {
        serial_opens += 1;
    };
    try t.expectEqual(seam.buffers - 1, serial_opens);
}
