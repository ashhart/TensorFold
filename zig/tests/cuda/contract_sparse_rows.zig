//! sparse_rows.cu under the contract on CUDA: rows of several streams, linear or paged caches, each row's own keys.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const sr = cuda.sparse_rows;

const D = 128;
const hk = 4; // key heads a cache row (Kolibri 1.1's); scores read key head 0
const H = 12; // query heads scored (one group of 48 over 4)
const qs = 48 * D;
const sink = 8;
const local = 128;
const streams = 3;
const page = 64;

fn noSums(_: c.Shape) usize {
    return 0;
}

const scores_rule = "each row's scores bit-equal to fp32 fma chains over d, ReLU, heads summed in order (NaN propagates), " ++
    "over its own stream's keys sink + j for j < t + 1 - sink - local, -inf after, its count beside";
const lists_rule = "each row's list equal to the host's: every key 0..t up to sink + k + local keys, else the sinks, " ++
    "the picks + sink and the local keys, as its stream's cache rows (linear or through its page table), per key head";

/// What the test plants: a paged cache, or the control (scores told each row one position early, lists one pick short).
pub const Plant = enum { linear, paged, early };

/// Shape: rows, keys a stream's cache (n) and the picks a row (k; scores: 128, the key width).
pub fn scoresSpec(p: Plant) c.Spec {
    const served = &[_]c.Shape{ .{ .rows = 1, .n = 16384, .k = D }, .{ .rows = 4, .n = 16384, .k = D }, .{ .rows = 64, .n = 4096, .k = D }, .{ .rows = 7, .n = 2300, .k = D }, .{ .rows = 3, .n = 200, .k = D } };
    return .{
        .name = switch (p) {
            .linear => "cuda sparse rows tf_index_scores_rows (linear caches, three streams)",
            .paged => "cuda sparse rows tf_index_scores_rows (paged caches, three streams)",
            .early => "control: sparse rows scores told each row one position early",
        },
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = scores_rule },
        .tiles = .{ .{}, .{ .size = 64 }, .{} },
        .served = served,
    };
}

pub fn listsSpec(p: Plant) c.Spec {
    const served = &[_]c.Shape{ .{ .rows = 1, .n = 16384, .k = 2048 }, .{ .rows = 16, .n = 16384, .k = 2048 }, .{ .rows = 64, .n = 4096, .k = 2048 }, .{ .rows = 9, .n = 2300, .k = 2048 }, .{ .rows = 5, .n = 300, .k = 64 } };
    return .{
        .name = switch (p) {
            .linear => "cuda sparse rows tf_index_lists (linear caches, three streams)",
            .paged => "cuda sparse rows tf_index_lists (paged caches, three streams)",
            .early => "control: sparse rows lists told each row one pick fewer",
        },
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = lists_rule },
        .tiles = .{ .{}, .{ .size = 256 }, .{ .size = 256 } },
        .served = served,
    };
}

/// Rows of three streams at spread positions (the last at n - 1, one under the dense edge), and a page table.
const Streams = struct {
    pos: []i32 = &.{},
    slots: []i32 = &.{},
    table: []i32 = &.{},
    pages: usize = 0, // a stream's table row

    fn free(s: *Streams, a: std.mem.Allocator) void {
        a.free(s.pos);
        a.free(s.slots);
        a.free(s.table);
        s.* = .{};
    }

    fn make(s: *Streams, a: std.mem.Allocator, rng: std.Random, rows: usize, n: usize, edge: usize) !void {
        s.free(a);
        s.pos = try a.alloc(i32, rows);
        s.slots = try a.alloc(i32, rows);
        for (s.pos, s.slots, 0..) |*p, *sl, r| {
            p.* = @intCast(if (r + 1 == rows) n - 1 else if (r == 1) @min(n - 1, edge -| 1) else rng.uintLessThan(usize, n));
            sl.* = @intCast(r % streams);
        }
        s.pages = (n + page - 1) / page;
        s.table = try a.alloc(i32, streams * s.pages);
        for (s.table, 0..) |*t, i| t.* = @intCast(i);
        rng.shuffle(i32, s.table); // every stream's pages scattered over one arena
    }

    fn row(s: *const Streams, paged: bool, n: usize, r: usize, p: usize) usize {
        const sl: usize = @intCast(s.slots[r]);
        if (!paged) return sl * n + p;
        return @as(usize, @intCast(s.table[sl * s.pages + p / page])) * page + p % page;
    }

    fn cache(s: *const Streams, paged: bool, n: usize, k: u64, t: u64) sr.Cache {
        return if (paged) .{ .k = k, .ks = hk * D, .ctx = n, .table = t, .stride = s.pages, .tokens = page } else .{ .k = k, .ks = hk * D, .ctx = n };
    }

    /// Rows the arena holds: linear, streams * n; paged, every page.
    fn arena(s: *const Streams, paged: bool, n: usize) usize {
        return if (paged) streams * s.pages * page else streams * n;
    }
};

fn bf(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

pub const Scores = struct {
    rig: rig_.Rig,
    x: *const sr.SparseRows,
    plant_: Plant = .linear,
    shape: c.Shape = undefined,
    st: Streams = .{},
    q: []u16 = &.{},
    k: []u16 = &.{},
    told: []i32 = &.{},
    dev: [5]u64 = @splat(0), // q, k, pos, slots, table
    out: u64 = 0,
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Scores) void {
        const a = self.rig.gpu.gpa;
        self.st.free(a);
        a.free(self.q);
        a.free(self.k);
        a.free(self.told);
        self.rig.deinit();
    }

    pub fn kernel(self: *Scores) g.Kernel {
        return .{ .spec = scoresSpec(self.plant_), .ctx = self, .vt = &vt, .control = if (self.plant_ == .early) .shapes else null };
    }

    const vt = g.hooks(Scores);

    fn paged(self: *const Scores) bool {
        return self.plant_ != .linear;
    }

    pub fn prepare(self: *Scores, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 2 or shape.k != D) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        try self.st.make(a, rng, shape.rows, shape.n, sink + 2048 + local);
        a.free(self.q);
        a.free(self.k);
        a.free(self.told);
        self.q = &.{};
        self.k = &.{};
        self.told = &.{};
        self.q = try a.alloc(u16, shape.rows * qs);
        self.k = try a.alloc(u16, self.st.arena(self.paged(), shape.n) * hk * D);
        for (self.q) |*v| v.* = c.toBf16(rng.floatNorm(f32));
        for (self.k) |*v| v.* = c.toBf16(rng.floatNorm(f32));
        if (fill == .nonfinite) {
            self.q[5] = c.toBf16(std.math.nan(f32));
            const r0 = self.st.row(self.paged(), shape.n, 0, sink);
            self.k[r0 * hk * D + 3] = c.toBf16(std.math.inf(f32));
            if (shape.rows > 1) self.q[qs + 7] = c.toBf16(-std.math.inf(f32));
        }
        self.told = try a.dupe(i32, self.st.pos);
        if (self.plant_ == .early) for (self.told) |*p| {
            p.* = @max(0, p.* - 1);
        };
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(self.q)), try self.rig.input(std.mem.sliceAsBytes(self.k)), try self.rig.input(std.mem.sliceAsBytes(self.told)), try self.rig.input(std.mem.sliceAsBytes(self.st.slots)), try self.rig.input(std.mem.sliceAsBytes(self.st.table)) };
        self.out = try self.rig.output(shape.rows * (shape.n + 1) * 4);
        return true;
    }

    fn sh(self: *const Scores) sr.Scores {
        return .{ .rows = self.shape.rows, .h = H, .qs = qs, .ld = self.shape.n, .sink = sink, .local = local, .scale = 1 };
    }

    pub fn run(self: *Scores) !void {
        const cache = self.st.cache(self.paged(), self.shape.n, self.dev[1], if (self.paged()) self.dev[4] else 0);
        try self.x.runScores(self.rig.s, self.dev[0], cache, self.dev[2], self.dev[3], self.out, self.out + self.shape.rows * self.shape.n * 4, self.sh());
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Scores) usize {
        return self.shape.rows * (self.shape.n + 1) * 4;
    }

    pub fn reference(_: *Scores, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Scores, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    /// The kernel's arithmetic on the host at the true positions (the control misses): every score's bits and count.
    pub fn check(self: *Scores, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const got = try self.rig.outputBytes();
        const out = std.mem.bytesAsSlice(f32, got[0 .. x.rows * x.n * 4]);
        const counts = std.mem.bytesAsSlice(i32, got[x.rows * x.n * 4 ..][0 .. x.rows * 4]);
        for (0..x.rows) |r| {
            const t: i64 = self.st.pos[r];
            const n: usize = @intCast(std.math.clamp(t + 1 - sink - local, 0, @as(i64, @intCast(x.n))));
            if (counts[r] != n) return self.fail("row {d} at {d}: count {d}, {d} due", .{ r, t, counts[r], n });
            for (0..x.n) |j| {
                const have = out[r * x.n + j];
                var want: f32 = -std.math.inf(f32);
                if (j < n) {
                    const kr = self.st.row(self.paged(), x.n, r, sink + j);
                    var acc: f32 = 0;
                    for (0..H) |h| {
                        var dot: f32 = 0;
                        for (0..D) |e| dot = @mulAdd(f32, bf(self.q[r * qs + h * D + e]), bf(self.k[kr * hk * D + e]), dot);
                        if (dot < 0) dot = 0;
                        acc = if (h == 0) dot else acc + dot;
                    }
                    want = acc;
                }
                const same = @as(u32, @bitCast(have)) == @as(u32, @bitCast(want)) or (std.math.isNan(have) and std.math.isNan(want));
                if (!same) return self.fail("row {d} key {d}: {e}, the host's chain gives {e}", .{ r, j, have, want });
            }
        }
        return null;
    }
};

pub const Lists = struct {
    rig: rig_.Rig,
    x: *const sr.SparseRows,
    plant_: Plant = .linear,
    shape: c.Shape = undefined,
    st: Streams = .{},
    top: []i32 = &.{},
    picked: []i32 = &.{},
    told: []i32 = &.{},
    dev: [5]u64 = @splat(0), // pos, slots, top, picked, table
    out: u64 = 0,
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Lists) void {
        const a = self.rig.gpu.gpa;
        self.st.free(a);
        a.free(self.top);
        a.free(self.picked);
        a.free(self.told);
        self.rig.deinit();
    }

    pub fn kernel(self: *Lists) g.Kernel {
        return .{ .spec = listsSpec(self.plant_), .ctx = self, .vt = &vt, .control = if (self.plant_ == .early) .shapes else null };
    }

    const vt = g.hooks(Lists);

    fn paged(self: *const Lists) bool {
        return self.plant_ != .linear;
    }

    fn cap(self: *const Lists) usize {
        return sink + self.shape.k + local;
    }

    /// Each row past the dense edge picks k distinct positions of its scored range, ascending (topk_rows' form).
    pub fn prepare(self: *Lists, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 2 or shape.k == 0) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        try self.st.make(a, rng, shape.rows, shape.n, self.cap());
        a.free(self.top);
        a.free(self.picked);
        a.free(self.told);
        self.top = &.{};
        self.picked = &.{};
        self.told = &.{};
        self.top = try a.alloc(i32, shape.rows * shape.k);
        self.picked = try a.alloc(i32, shape.rows);
        @memset(self.top, -1);
        for (0..shape.rows) |r| {
            const t: usize = @intCast(self.st.pos[r]);
            const range = (t + 1) -| (sink + local);
            const take = @min(range, shape.k);
            self.picked[r] = @intCast(take);
            var i: usize = 0;
            var have: usize = 0;
            while (i < range and have < take) : (i += 1) { // selection sampling: k of range, ascending
                if (rng.uintLessThan(usize, range - i) < take - have) {
                    self.top[r * shape.k + have] = @intCast(i);
                    have += 1;
                }
            }
        }
        self.told = try a.dupe(i32, self.picked);
        if (self.plant_ == .early) {
            for (self.told) |*p| p.* = @max(0, p.* - 1);
        } else if (shape.rows >= 3) {
            if (self.picked[0] == shape.k) self.told[0] = @intCast(shape.k + 5); // clamped to k
        }
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(self.st.pos)), try self.rig.input(std.mem.sliceAsBytes(self.st.slots)), try self.rig.input(std.mem.sliceAsBytes(self.top)), try self.rig.input(std.mem.sliceAsBytes(self.told)), try self.rig.input(std.mem.sliceAsBytes(self.st.table)) };
        self.out = try self.rig.output(shape.rows * hk * (self.cap() + 1) * 4);
        return true;
    }

    pub fn run(self: *Lists) !void {
        const x = self.shape;
        const cache = self.st.cache(self.paged(), x.n, 1, if (self.paged()) self.dev[4] else 0);
        const l: sr.Lists = .{ .rows = x.rows, .k = x.k, .sink = sink, .local = local, .hk = hk, .cap = self.cap() };
        try self.x.runLists(self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.dev[3], cache, self.out, self.out + x.rows * hk * self.cap() * 4, l);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Lists) usize {
        return self.shape.rows * hk * (self.cap() + 1) * 4;
    }

    pub fn reference(_: *Lists, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Lists, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    /// The host's list from the true picks (the control misses); slots past a row's count are not read.
    pub fn check(self: *Lists, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const cp = self.cap();
        const got = try self.rig.outputBytes();
        const list = std.mem.bytesAsSlice(i32, got[0 .. x.rows * hk * cp * 4]);
        const counts = std.mem.bytesAsSlice(i32, got[x.rows * hk * cp * 4 ..][0 .. x.rows * hk * 4]);
        for (0..x.rows) |r| {
            const t: usize = @intCast(self.st.pos[r]);
            const dense = t + 1 <= cp;
            const p: usize = @intCast(self.picked[r]);
            const n = if (dense) t + 1 else sink + p + local;
            for (0..hk) |kh| {
                if (counts[r * hk + kh] != n) return self.fail("row {d} head {d}: {d} keys, {d} due", .{ r, kh, counts[r * hk + kh], n });
                for (0..n) |i| {
                    const at: usize = if (dense or i < sink) i else if (i < sink + p) sink + @as(usize, @intCast(self.top[r * x.k + i - sink])) else t + 1 - local + (i - sink - p);
                    const want = self.st.row(self.paged(), x.n, r, at);
                    const have = list[(r * hk + kh) * cp + i];
                    if (have != want) return self.fail("row {d} head {d} slot {d}: cache row {d}, position {d} is row {d}", .{ r, kh, i, have, at, want });
                }
            }
        }
        return null;
    }
};

/// The kernels, a paged form each and the planted controls, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    x: sr.SparseRows,
    scores: [3]Scores,
    lists: [3]Lists,

    pub fn init(gpu: tc.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.gpa = gpu.gpa;
        set.x = try sr.SparseRows.load(gpu.d);
        errdefer set.x.unload();
        const plants = [_]Plant{ .linear, .paged, .early };
        for (&set.scores, plants) |*t, p| t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .x = &set.x, .plant_ = p };
        for (&set.lists, plants) |*t, p| t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .x = &set.x, .plant_ = p };
        for (&set.scores) |*t| try list.append(a, t.kernel());
        for (&set.lists) |*t| try list.append(a, t.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.scores) |*t| t.deinit();
        for (&set.lists) |*t| t.deinit();
        set.x.unload();
        set.gpa.destroy(set);
    }
};
