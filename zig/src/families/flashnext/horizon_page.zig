//! Rows an attention layer reads past its window: gathered at their own positions, so its ids stay as they are.
const std = @import("std");
pub const host_pool = @import("host_pool.zig");
pub const store = @import("horizon_file.zig");

const BLOCK = store.BLOCK;
const Rows = store.Rows;
/// Most blocks in a row that no row reads and one run still passes through.
const GAP = 2;
/// Most blocks of one run: what one part copies before it takes the next.
const RUN = 128;

pub const Error = store.Error || error{ HorizonId, HorizonOutOfStep };

const Run = struct { block: u32, n: u32 };

/// The selector's rows: `counts[r]` ids of row r at r * stride, whole blocks first, then a tail.
pub const Ids = struct { ids: [*]const i32, counts: [*]const i32, rows: usize, stride: usize, whole: usize };

pub const Page = struct {
    file: store.File,
    window: usize, // tokens a layer keeps in memory: [from, from + window)
    from: usize = 0, // a block's first token; every token before it is in the file
    touched: []u8, // a byte a block: some row reads it
    runs: []Run,
    pool: *host_pool.Pool,
    workers: usize,

    pub fn init(gpa: std.mem.Allocator, file: store.File, window: usize, pool: *host_pool.Pool, workers: usize) !Page {
        const n = file.shape.blocks();
        const touched = try gpa.alloc(u8, n);
        errdefer gpa.free(touched);
        @memset(touched, 0);
        return .{ .file = file, .window = window, .touched = touched, .runs = try gpa.alloc(Run, n / 2 + 1), .pool = pool, .workers = std.math.clamp(workers, 1, 16) };
    }

    pub fn deinit(p: *Page, gpa: std.mem.Allocator) void {
        gpa.free(p.touched);
        gpa.free(p.runs);
        p.file.close();
    }

    /// Whether `rows` more tokens at `pos` need the window moved first.
    pub fn full(p: *const Page, pos: usize, rows: usize) bool {
        return pos + rows > p.from + p.window;
    }

    /// Lets go of an ended conversation's rows: its file is emptied, or closed and replaced when it can't be.
    pub fn release(p: *Page) void {
        p.from = 0;
        if (p.file.truncate()) |_| return else |_| p.file.close(); // it has no name, so its storage goes with it
        p.file = store.File.create(p.file.dir, p.file.shape) catch |err| {
            p.file.fd = -1; // a write then fails and ends that conversation alone; the next release tries again
            return std.log.warn("--horizon-kv: a slot has no file ({t}): a conversation in it ends once it needs one", .{err});
        };
    }

    /// Every layer's whole blocks below `pos` go to the file; then the open block moves to the window's start.
    pub fn absorb(p: *Page, pos: usize, layers: []const Rows) Error!void {
        const to = pos / BLOCK * BLOCK;
        if (pos < p.from or pos > p.from + p.window or layers.len != p.file.shape.layers) return error.HorizonOutOfStep;
        if (to == p.from) return;
        var job: Absorb = .{ .p = p, .layers = layers, .n = (to - p.from) / BLOCK };
        try p.each(layers.len, &job, Absorb.write);
        const row = p.file.shape.row;
        for (layers) |l| for ([_][*]u8{ l.keys, l.vals }) |base| for (0..p.file.shape.heads) |h| {
            const head = base + h * l.stride * row;
            std.mem.copyForwards(u8, head[0 .. (pos - to) * row], head[(to - p.from) * row ..][0 .. (pos - to) * row]);
        };
        p.from = to;
    }

    const Absorb = struct {
        p: *const Page,
        layers: []const Rows,
        n: usize,

        fn write(j: *Absorb, layer: usize) Error!void {
            try j.p.file.write(layer, j.p.from / BLOCK, j.n, j.layers[layer], 0);
        }
    };

    /// Every block `ids` names below token `end` into `to` at its own position: from the file, or from the window.
    pub fn gather(p: *Page, layer: usize, ids: Ids, end: usize, window: Rows, to: Rows) Error!void {
        if (end > p.from + p.window or end > p.file.shape.cap) return error.HorizonOutOfStep;
        const blocks = (end + BLOCK - 1) / BLOCK;
        @memset(p.touched[0..blocks], 0);
        const parts = @min(p.workers, @max(ids.rows / 16, 1));
        var mark: Mark = .{ .p = p, .ids = ids, .end = end, .parts = parts };
        try p.each(parts, &mark, Mark.rows);
        var copy: Copy = .{ .p = p, .layer = layer, .window = window, .to = to, .n = p.runsOf(blocks) };
        try p.each(@min(p.workers, @max(copy.n / 16, 1)), &copy, Copy.some);
    }

    const Mark = struct {
        p: *Page,
        ids: Ids,
        end: usize,
        parts: usize,

        fn rows(j: *Mark, part: usize) Error!void {
            for (j.ids.rows * part / j.parts..j.ids.rows * (part + 1) / j.parts) |r| {
                const count = std.math.cast(usize, j.ids.counts[r]) orelse return error.HorizonId;
                if (count > j.ids.stride) return error.HorizonId;
                const keys = (j.ids.ids + r * j.ids.stride)[0..count];
                var k: usize = 0;
                while (k < count) {
                    const n = if (k < j.ids.whole) @min(BLOCK, count - k) else 1; // a block's tokens are in a row
                    const id = std.math.cast(usize, keys[k]) orelse return error.HorizonId;
                    if (id + n > j.end or (k < j.ids.whole and id % BLOCK != 0)) return error.HorizonId;
                    for (keys[k..][0..n], id..) |key, want| if (key != want) return error.HorizonId;
                    @atomicStore(u8, &j.p.touched[id / BLOCK], 1, .monotonic);
                    k += n;
                }
            }
        }
    };

    /// The touched blocks as runs on one side of `from`, short gaps read through.
    fn runsOf(p: *Page, blocks: usize) usize {
        const edge = p.from / BLOCK;
        var n: usize = 0;
        var b: usize = 0;
        while (std.mem.findScalarPos(u8, p.touched[0..blocks], b, 1)) |first| {
            const stop = @min(first + RUN, if (first < edge) edge else blocks);
            var last = first;
            b = first + 1;
            while (b < stop and b - last <= GAP + 1) : (b += 1) {
                if (p.touched[b] != 0) last = b;
            }
            b = last + 1;
            p.runs[n] = .{ .block = @intCast(first), .n = @intCast(b - first) };
            n += 1;
        }
        return n;
    }

    const Copy = struct {
        p: *const Page,
        layer: usize,
        window: Rows,
        to: Rows,
        n: usize,
        next: std.atomic.Value(usize) = .init(0),

        fn some(j: *Copy, _: usize) Error!void {
            while (true) {
                const at = j.next.fetchAdd(8, .monotonic);
                if (at >= j.n) return;
                for (j.p.runs[at..@min(j.n, at + 8)]) |run| {
                    const first = run.block * BLOCK;
                    if (first < j.p.from) try j.p.file.read(j.layer, run.block, run.n, j.to, first) else j.near(first, run.n * BLOCK);
                }
            }
        }

        fn near(j: *const Copy, first: usize, rows: usize) void {
            const row = j.p.file.shape.row;
            for ([_][2][*]u8{ .{ j.window.keys, j.to.keys }, .{ j.window.vals, j.to.vals } }) |b| for (0..j.p.file.shape.heads) |h|
                @memcpy((b[1] + (h * j.to.stride + first) * row)[0 .. rows * row], b[0] + (h * j.window.stride + first - j.p.from) * row);
        }
    };

    /// `run(job, part)` for every part: here when there is one, else on the pool.
    fn each(p: *const Page, parts: usize, job: anytype, comptime run: anytype) Error!void {
        if (parts == 1) return run(job, 0);
        const Job = @TypeOf(job);
        const Call = struct {
            fn part(ctx: *const anyopaque, k: usize) anyerror!void {
                return run(@as(Job, @ptrCast(@alignCast(@constCast(ctx)))), k);
            }
        };
        p.pool.run(parts, .{ .ctx = job, .run = Call.part }) catch |err| return switch (err) {
            error.HorizonId, error.HorizonRead, error.HorizonWrite => |e| e,
            else => error.HorizonOutOfStep, // a worker that could not start: nothing was gathered
        };
    }
};

const testing = std.testing;

/// One conversation kept twice: every row in one plane, and paged.
const Twin = struct {
    const LAYERS = 3;
    shape: store.Shape,
    tmp: testing.TmpDir,
    pool: *host_pool.Pool,
    page: Page,
    plain: [LAYERS]Rows,
    near: [LAYERS]Rows,
    stage: Rows,
    pos: usize = 0,
    rng: std.Random.DefaultPrng = .init(5),
    arena: std.heap.ArenaAllocator = .init(testing.allocator),

    fn init(t: *Twin, cap: usize, window: usize) !void {
        const shape: store.Shape = .{ .layers = LAYERS, .heads = 2, .row = 16, .cap = cap };
        t.* = .{ .shape = shape, .tmp = testing.tmpDir(.{}), .pool = undefined, .page = undefined, .plain = undefined, .near = undefined, .stage = undefined };
        errdefer t.tmp.cleanup();
        t.pool = try .create(testing.allocator, testing.io);
        errdefer t.pool.destroy();
        const file = try store.File.create(t.tmp.dir.handle, shape);
        t.page = Page.init(testing.allocator, file, window, t.pool, 4) catch |err| {
            file.close();
            return err;
        };
        errdefer t.page.deinit(testing.allocator);
        errdefer t.arena.deinit();
        for (&t.plain) |*r| r.* = try t.rows(cap);
        for (&t.near) |*r| r.* = try t.rows(window);
        t.stage = try t.rows(cap);
    }

    fn rows(t: *Twin, stride: usize) !Rows {
        const n = 2 * stride * t.shape.row;
        const k = try t.arena.allocator().alloc(u8, 2 * n);
        @memset(k, 0xAA);
        return .{ .keys = k.ptr, .vals = k.ptr + n, .stride = stride };
    }

    fn deinit(t: *Twin) void {
        t.page.deinit(testing.allocator);
        t.pool.destroy();
        t.arena.deinit();
        t.tmp.cleanup();
    }

    /// `n` new tokens, as the write kernel stores them: at pos - from in the window.
    fn write(t: *Twin, n: usize) !void {
        if (t.page.full(t.pos, n)) try t.page.absorb(t.pos, &t.near);
        const row = t.shape.row;
        for (t.plain, t.near) |a, b| for ([_][2][*]u8{ .{ a.keys, b.keys }, .{ a.vals, b.vals } }) |v| for (0..2) |h| {
            const new = (v[0] + (h * a.stride + t.pos) * row)[0 .. n * row];
            t.rng.random().bytes(new);
            @memcpy((v[1] + (h * b.stride + t.pos - t.page.from) * row)[0..new.len], new);
        };
        t.pos += n;
    }

    /// Puts a file with rows in place of the page's own, open to read only: it can't be emptied.
    fn stick(t: *Twin) !void {
        const dir = t.tmp.dir;
        try dir.writeFile(testing.io, .{ .sub_path = "rows", .data = "rows" });
        const f = try dir.openFile(testing.io, "rows", .{});
        errdefer f.close(testing.io);
        try dir.deleteFile(testing.io, "rows");
        t.page.file.close();
        t.page.file.fd = f.handle;
    }

    /// Selections like the kernel's for the last `n` rows, checked at every id a row reads.
    fn check(t: *Twin, n: usize) !void {
        const TOP = 32;
        const stride = 4 * TOP + 3;
        const a = t.arena.allocator();
        const ids = try a.alloc(i32, n * stride);
        const counts = try a.alloc(i32, n);
        for (0..n) |r| {
            const end = t.pos - n + r + 1;
            const nb = end / 4;
            const out = ids[r * stride ..];
            for (0..TOP) |k| {
                const b = nb * k / TOP + t.rng.random().uintLessThan(usize, @max(nb / TOP, 1));
                for (0..4) |j| out[4 * k + j] = @intCast(4 * b + j);
            }
            for (4 * nb..end, 0..) |id, k| out[4 * TOP + k] = @intCast(id);
            counts[r] = @intCast(4 * TOP + end - 4 * nb);
        }
        for (0..LAYERS) |l| {
            const size = 4 * t.shape.cap * t.shape.row;
            @memset(t.stage.keys[0..size], 0xAA);
            try t.page.gather(l, .{ .ids = ids.ptr, .counts = counts.ptr, .rows = n, .stride = stride, .whole = 4 * TOP }, t.pos, t.near[l], t.stage);
            for (0..n) |r| for (ids[r * stride ..][0..@intCast(counts[r])]) |id| for (0..2) |h| {
                const at = (h * t.shape.cap + @as(usize, @intCast(id))) * t.shape.row;
                try testing.expectEqualSlices(u8, t.plain[l].keys[at..][0..t.shape.row], t.stage.keys[at..][0..t.shape.row]);
                try testing.expectEqualSlices(u8, t.plain[l].vals[at..][0..t.shape.row], t.stage.vals[at..][0..t.shape.row]);
            };
        }
    }
};

test "horizon page: every id a row reads has the unpaged row's bytes, from prompt chunks to single tokens" {
    var t: Twin = undefined;
    try t.init(8192, 1024);
    defer t.deinit();
    var moved: usize = 0;
    for ([_]usize{ 512, 511, 1, 300, 517, 512, 509, 512, 3, 2, 1, 1, 1, 16, 512, 512, 512, 7 }) |n| {
        const before = t.page.from;
        try t.write(n);
        try t.check(n);
        moved += @intFromBool(t.page.from != before);
        try testing.expect(t.page.from % 4 == 0 and t.pos - t.page.from <= 1024);
    }
    for (0..1100) |_| {
        const before = t.page.from;
        try t.write(1);
        moved += @intFromBool(t.page.from != before);
        if (t.pos % 37 == 0 or t.page.from != before) try t.check(1);
    }
    try testing.expect(moved >= 5);
}

test "horizon page: a window that moves with 0 to 3 tokens of an open block keeps them" {
    for (0..4) |open| {
        var t: Twin = undefined;
        try t.init(4096, 512);
        defer t.deinit();
        try t.write(508 + open);
        try t.write(256);
        try testing.expectEqual(@as(usize, 508), t.page.from);
        try t.check(256);
    }
}

test "horizon page: ids past the end, below zero or off their block are refused" {
    var t: Twin = undefined;
    try t.init(4096, 512);
    defer t.deinit();
    try t.write(500);
    try t.write(100);
    var ids: [5]i32 = undefined;
    var counts = [_]i32{5};
    var sel: Ids = .{ .ids = &ids, .counts = &counts, .rows = 1, .stride = 5, .whole = 4 };
    for ([_][5]i32{
        .{ 0, 1, 2, 3, 600 },  .{ 0, 1, 2, 3, -1 },    .{ 2, 3, 4, 5, 599 },         .{ -4, -3, -2, -1, 599 },
        .{ 0, -1, 2, 3, 599 }, .{ 0, 1, 6, 3, 599 },   .{ 0, 1, 2, 4, 599 },         .{ 0, 0, 0, 0, 599 },
        .{ 3, 2, 1, 0, 599 },  .{ 0, 1, 2, 600, 599 }, .{ 600, 601, 602, 603, 599 }, .{ 0, 1, 2, 3, std.math.maxInt(i32) },
    }) |bad| {
        ids = bad;
        errdefer std.debug.print("taken: {any}\n", .{bad});
        try testing.expectError(error.HorizonId, t.page.gather(0, sel, t.pos, t.near[0], t.stage));
    }
    ids = .{ 0, 1, 2, 3, 599 };
    try t.page.gather(0, sel, t.pos, t.near[0], t.stage);
    counts[0] = 6;
    try testing.expectError(error.HorizonId, t.page.gather(0, sel, t.pos, t.near[0], t.stage));
    counts[0] = 3; // fewer blocks than the selector's most: the open block's tokens come where a block would
    sel.whole = 5;
    ids = .{ 596, 597, 598, 0, 0 };
    try t.page.gather(0, sel, 599, t.near[0], t.stage);
    try testing.expectError(error.HorizonId, t.page.gather(0, sel, 598, t.near[0], t.stage));
    ids[2] = 599;
    try testing.expectError(error.HorizonId, t.page.gather(0, sel, t.pos, t.near[0], t.stage));
    sel.whole = 4;
    try testing.expectError(error.HorizonOutOfStep, t.page.gather(0, sel, t.page.from + 513, t.near[0], t.stage));
    t.page.from = 3600; // a window that reaches past the context
    try testing.expectError(error.HorizonOutOfStep, t.page.gather(0, sel, 4097, t.near[0], t.stage));
}

test "horizon page: a failed write leaves the window as it was" {
    var t: Twin = undefined;
    try t.init(4096, 512);
    defer t.deinit();
    try t.write(400);
    const good = t.page.file.fd;
    t.page.file.fd = -1;
    try testing.expectError(error.HorizonWrite, t.page.absorb(t.pos, &t.near));
    try testing.expectEqual(@as(usize, 0), t.page.from);
    t.page.file.fd = good;
    try t.check(200);
    try testing.expectError(error.HorizonOutOfStep, t.page.absorb(600, &t.near));
    try testing.expectError(error.HorizonOutOfStep, t.page.absorb(t.pos, t.near[0 .. Twin.LAYERS - 1]));
}

test "horizon page: releasing an ended conversation empties its spill file while a saved clone keeps its rows" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var t: Twin = undefined;
    try t.init(4096, 512);
    defer t.deinit();
    try t.write(400);
    try t.write(300); // 100 blocks spilled below the window
    try testing.expectEqual(@as(usize, 400), t.page.from);
    const saved = try t.page.file.clone();
    defer saved.close();
    t.page.release();
    try testing.expectEqual(@as(usize, 0), t.page.from);
    try testing.expectEqual(@as(u64, 0), try (std.Io.File{ .handle = t.page.file.fd, .flags = .{ .nonblocking = false } }).length(std.testing.io));
    const back = try t.rows(t.shape.cap);
    try testing.expectError(error.HorizonRead, t.page.file.read(0, 0, 1, back, 0));
    try saved.read(0, 0, 100, back, 0);
    const row = t.shape.row;
    for (0..2) |h| for ([_][2][*]u8{ .{ t.plain[0].keys, back.keys }, .{ t.plain[0].vals, back.vals } }) |p| {
        const at = h * t.shape.cap * row;
        try testing.expectEqualSlices(u8, p[0][at..][0 .. 400 * row], p[1][at..][0 .. 400 * row]);
    };
}

test "horizon page: a file that can't be emptied is closed and replaced, and a slot without one fails only past its window" {
    const level = std.testing.log_level;
    std.testing.log_level = .err; // a warning is part of it
    defer std.testing.log_level = level;
    var t: Twin = undefined;
    try t.init(4096, 512);
    defer t.deinit();
    const dir = t.page.file.dir;
    const free = std.c.dup(dir); // the lowest descriptor nothing uses
    _ = std.c.close(free);
    for ([_]c_int{ dir, -1, dir }) |to| {
        try t.stick();
        t.page.file.dir = to;
        t.page.release();
        t.pos = 0;
        try t.write(400);
        try testing.expectEqual(to >= 0, t.page.file.fd >= 0);
        if (to < 0) {
            try testing.expectError(error.HorizonWrite, t.write(300));
            try testing.expectEqual(@as(usize, 0), t.page.from);
            try t.check(200); // what the window holds is still read
            continue;
        }
        const now = std.c.dup(dir);
        _ = std.c.close(now);
        try testing.expectEqual(free, now); // the file it replaced is closed
        try t.write(300);
        try testing.expectEqual(@as(usize, 400), t.page.from);
        try t.check(300);
    }
}
