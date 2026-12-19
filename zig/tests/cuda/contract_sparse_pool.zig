//! sparse_pool.cu under the contract: summaries + ring, pool scores, positions, bit for bit vs the host's rule.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const sp = cuda.sparse_pool;
const sr = cuda.sparse_rows;
const fp4 = core.nvfp4_round;
const pos_ = @import("contract_sparse_pool_pos.zig");

const D = 128;
const B = 16; // Kolibri 1.1's index_compression
const hk = 4;
const ks = hk * D;
const H = 12;
const qs = 48 * D;
const sink = 8;
const local = 128;
const streams = 3;
const page = 64;

pub fn noSums(_: c.Shape) usize {
    return 0;
}

fn bf(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn sameBits(a: f32, b: f32) bool {
    return @as(u32, @bitCast(a)) == @as(u32, @bitCast(b)) or (std.math.isNan(a) and std.math.isNan(b));
}

pub fn upload(gpu: tc.Gpu, ptr: u64, bytes: []const u8) !void {
    const b: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = ptr, .len = bytes.len };
    try b.upload(0, bytes);
}

const write_rule = "each block a row closes: its 16 keys (this call's rows, earlier ones from the ring) summed in fp32 " ++
    "in position order, / 16, NVFP4 by 16 dims (a NaN: the group's NaN); no other summary written; ring row t % R " ++
    "takes row t's key unless the call holds t + R; last[r] = (t + 1) / 16 - 1";
const scores_rule = "pool token j of row r at 16 * blocks[r][j / 16] + j % 16 scored as tf_index_scores_rows (NVFP4 " ++
    "query, fp32 fma chains, ReLU, heads in order, times scale) inside [sink, t + 1 - local), else -inf; count 16 * picked";

/// Write: a ring of 16 or 48 rows; the control reads the ring one row off (a stale key).
pub const WritePlant = enum { ring16, ring48, stale };

fn writeSpec(p: WritePlant) c.Spec {
    return .{
        .name = switch (p) {
            .ring16 => "cuda sparse pool tf_pool_summaries + tf_pool_ring (ring 16, three streams)",
            .ring48 => "cuda sparse pool tf_pool_summaries + tf_pool_ring (ring 48, three streams)",
            .stale => "control: sparse pool summaries read the ring one row off",
        },
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = write_rule },
        .tiles = .{ .{ .size = 16 }, .{ .size = 16 }, .{} },
        .served = &[_]c.Shape{ .{ .rows = 1, .n = 32768, .k = D }, .{ .rows = 4, .n = 32768, .k = D }, .{ .rows = 48, .n = 4096, .k = D }, .{ .rows = 31, .n = 512, .k = D }, .{ .rows = 8192, .n = 32768, .k = D }, .{ .rows = 17, .n = 100, .k = D } },
    };
}

/// Three streams' chains over one call: stream s at positions p0[s] .. p0[s] + len[s], rows in stream order.
const Chains = struct {
    p0: [streams]usize = @splat(0),
    len: [streams]usize = @splat(0),
    pos: []i32 = &.{},
    slots: []i32 = &.{},

    fn free(x: *Chains, a: std.mem.Allocator) void {
        a.free(x.pos);
        a.free(x.slots);
        x.* = .{};
    }

    fn make(x: *Chains, a: std.mem.Allocator, rng: std.Random, rows: usize, n: usize) !void {
        x.free(a);
        x.pos = try a.alloc(i32, rows);
        x.slots = try a.alloc(i32, rows);
        var left = rows;
        for (0..streams) |s| {
            const lo = left -| (streams - 1 - s) * n; // the later streams take at most n rows each
            const hi = @min(left, n);
            x.len[s] = if (s + 1 == streams) left else lo + rng.uintLessThan(usize, hi - lo + 1);
            left -= x.len[s];
            // stream 0 starts 5 past a block edge (its first block straddles the call), the others anywhere
            const room = n - x.len[s];
            x.p0[s] = if (s == 0 and room >= B + 5) (rng.uintLessThan(usize, (room - 5) / B) * B + 5) else rng.uintLessThan(usize, room + 1);
        }
        var r: usize = 0;
        for (0..streams) |s| for (0..x.len[s]) |j| {
            x.pos[r] = @intCast(x.p0[s] + j);
            x.slots[r] = @intCast(s);
            r += 1;
        };
    }
};

pub const Write = struct {
    rig: rig_.Rig,
    x: *const sp.SparsePool,
    plant_: WritePlant = .ring16,
    shape: c.Shape = undefined,
    ch: Chains = .{},
    keys: []u16 = &.{}, // every stream's key head 0 at every position, [streams, n, D]
    kn: []u16 = &.{}, // the call's rows [rows, ks]
    ring0: []u16 = &.{}, // the ring before the call
    dev: [3]u64 = @splat(0), // kn, pos, slots
    out: [3]u64 = @splat(0), // ring, sums, last
    msg: [240]u8 = undefined,

    fn R(self: *const Write) usize {
        return if (self.plant_ == .ring48) 48 else B;
    }

    fn nb(self: *const Write) usize {
        return (self.shape.n + B - 1) / B;
    }

    pub fn deinit(self: *Write) void {
        const a = self.rig.gpu.gpa;
        self.ch.free(a);
        a.free(self.keys);
        a.free(self.kn);
        a.free(self.ring0);
        self.rig.deinit();
    }

    pub fn kernel(self: *Write) g.Kernel {
        return .{ .spec = writeSpec(self.plant_), .ctx = self, .vt = &vt, .control = if (self.plant_ == .stale) .shapes else null };
    }

    const vt = g.hooks(Write);

    pub fn prepare(self: *Write, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < B or shape.k != D or shape.rows > streams * shape.n) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        try self.ch.make(a, rng, shape.rows, shape.n);
        a.free(self.keys);
        a.free(self.kn);
        a.free(self.ring0);
        self.keys = &.{};
        self.kn = &.{};
        self.ring0 = &.{};
        self.keys = try a.alloc(u16, streams * shape.n * D);
        for (self.keys) |*v| v.* = c.toBf16(rng.floatNorm(f32));
        if (fill == .nonfinite) {
            self.keys[(self.ch.p0[0]) * D + 3] = c.toBf16(std.math.nan(f32)); // stream 0's first call row
            const r1 = shape.n + self.ch.p0[1] -| 1; // stream 1's newest ring row
            if (self.ch.p0[1] > 0) self.keys[r1 * D + 9] = c.toBf16(std.math.inf(f32));
        }
        self.kn = try a.alloc(u16, shape.rows * ks);
        for (self.kn) |*v| v.* = c.toBf16(rng.floatNorm(f32)); // heads 1..3 junk
        for (0..shape.rows) |r| {
            const s: usize = @intCast(self.ch.slots[r]);
            const p: usize = @intCast(self.ch.pos[r]);
            @memcpy(self.kn[r * ks ..][0..D], self.keys[(s * shape.n + p) * D ..][0..D]);
        }
        self.ring0 = try a.alloc(u16, streams * self.R() * D);
        for (self.ring0) |*v| v.* = c.toBf16(rng.floatNorm(f32));
        for (0..streams) |s| { // the R positions before each chain, as earlier calls left them
            const p0 = self.ch.p0[s];
            for (p0 -| self.R()..p0) |p| @memcpy(self.ring0[(s * self.R() + p % self.R()) * D ..][0..D], self.keys[(s * shape.n + p) * D ..][0..D]);
        }
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(self.kn)), try self.rig.input(std.mem.sliceAsBytes(self.ch.pos)), try self.rig.input(std.mem.sliceAsBytes(self.ch.slots)) };
        self.out = .{ try self.rig.output(self.ring0.len * 2), try self.rig.output(streams * self.nb() * D * 2), try self.rig.output(shape.rows * 4) };
        return true;
    }

    /// The ring as earlier calls left it, then the call (the ring is read and written: each run starts from it).
    pub fn run(self: *Write) !void {
        const a = self.rig.gpu.gpa;
        const ring = try a.dupe(u16, self.ring0);
        defer a.free(ring);
        if (self.plant_ == .stale) for (0..streams) |s| { // planted: each stream's ring one row off (a stale key)
            std.mem.rotate(u16, ring[s * self.R() * D ..][0 .. self.R() * D], D);
        };
        try upload(self.rig.gpu, self.out[0], std.mem.sliceAsBytes(ring));
        const rows: sp.Rows = .{ .k = self.dev[0], .ks = ks, .pos = self.dev[1], .slots = self.dev[2], .rows = self.shape.rows, .last = self.out[2] };
        const st: sp.Store = .{ .ring = self.out[0], .sums = self.out[1], .ring_rows = self.R(), .blocks = self.nb(), .block = B };
        try self.x.write(self.rig.s, rows, st);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Write) usize {
        return self.ring0.len * 2 + streams * self.nb() * D * 2 + self.shape.rows * 4;
    }

    pub fn reference(_: *Write, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Write, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    pub fn check(self: *Write, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const n = x.n;
        const Rr = self.R();
        const got = try self.rig.outputBytes();
        const ring = std.mem.bytesAsSlice(u16, got[0 .. self.ring0.len * 2]);
        const sums = std.mem.bytesAsSlice(u16, got[self.ring0.len * 2 ..][0 .. streams * self.nb() * D * 2]);
        const last = std.mem.bytesAsSlice(i32, got[self.ring0.len * 2 + streams * self.nb() * D * 2 ..][0 .. x.rows * 4]);
        for (0..x.rows) |r| {
            const t: i64 = self.ch.pos[r];
            if (last[r] != @as(i32, @intCast(@divFloor(t + 1, B) - 1))) return self.fail("row {d} at {d}: last block {d}", .{ r, t, last[r] });
        }
        for (0..streams) |s| {
            const p0 = self.ch.p0[s];
            const end = p0 + self.ch.len[s];
            for (0..self.nb()) |b| {
                const closes = (b + 1) * B - 1 >= p0 and (b + 1) * B - 1 < end;
                if (!closes) {
                    for (0..D) |d| {
                        const have = sums[(s * self.nb() + b) * D + d];
                        if (have != 0xffff) return self.fail("stream {d} block {d} (call {d}..{d}): written, closed by no row", .{ s, b, p0, end });
                    }
                    continue;
                }
                var e: [D]f32 = undefined;
                for (0..D) |d| {
                    var acc: f32 = 0;
                    for (0..B) |j| {
                        const v = bf(self.keys[(s * n + b * B + j) * D + d]);
                        acc = if (j == 0) v else acc + v;
                    }
                    e[d] = acc / B;
                }
                fp4.roundRow(&e);
                for (0..D) |d| {
                    const have = sums[(s * self.nb() + b) * D + d];
                    if (!sameBits(bf(have), e[d])) return self.fail("stream {d} block {d} dim {d}: {e}, the host's {e}", .{ s, b, d, bf(have), e[d] });
                }
            }
            if (self.plant_ == .stale) continue; // the planted ring is off by construction: its summaries must show it
            for (0..Rr) |row| {
                var want = self.ring0[(s * Rr + row) * D ..][0..D];
                var p = end;
                while (p > p0) { // the newest position of this ring row in the call, if any
                    p -= 1;
                    if (p % Rr == row) {
                        want = self.keys[(s * n + p) * D ..][0..D];
                        break;
                    }
                    if (end - p >= Rr) break;
                }
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(ring[(s * Rr + row) * D ..][0..D]), std.mem.sliceAsBytes(want))) return self.fail("stream {d} ring row {d} (call {d}..{d}): not the newest key", .{ s, row, p0, end });
            }
        }
        return null;
    }
};

/// Scores: linear or paged key caches; the control tells each row one position early.
pub const ScorePlant = enum { linear, paged, early };

fn scoresSpec(p: ScorePlant) c.Spec {
    return .{
        .name = switch (p) {
            .linear => "cuda sparse pool tf_pool_scores (linear caches, three streams)",
            .paged => "cuda sparse pool tf_pool_scores (paged caches, three streams)",
            .early => "control: sparse pool scores told each row one position early",
        },
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = scores_rule },
        .tiles = .{ .{}, .{ .size = 64 }, .{ .size = 4 } },
        .served = &[_]c.Shape{ .{ .rows = 1, .n = 32768, .k = 1024 }, .{ .rows = 4, .n = 20000, .k = 1024 }, .{ .rows = 9, .n = 2300, .k = 64 }, .{ .rows = 3, .n = 400, .k = 3 } },
    };
}

/// Rows of three streams at spread positions (one closing a block, the last at n - 1) and each one's picked blocks.
const Pools = struct {
    pos: []i32 = &.{},
    slots: []i32 = &.{},
    table: []i32 = &.{},
    blocks: []i32 = &.{},
    picked: []i32 = &.{},
    pages: usize = 0,

    fn free(x: *Pools, a: std.mem.Allocator) void {
        for ([_][]i32{ x.pos, x.slots, x.table, x.blocks, x.picked }) |v| a.free(v);
        x.* = .{};
    }

    fn make(x: *Pools, a: std.mem.Allocator, rng: std.Random, rows: usize, n: usize, kb: usize) !void {
        x.free(a);
        x.pos = try a.alloc(i32, rows);
        x.slots = try a.alloc(i32, rows);
        x.blocks = try a.alloc(i32, rows * kb);
        x.picked = try a.alloc(i32, rows);
        @memset(x.blocks, -1);
        for (0..rows) |r| {
            const t = if (r + 1 == rows) n - 1 else if (r == 1) @min(n - 1, 16 * (n / 32) + 15) else rng.uintLessThan(usize, n);
            x.pos[r] = @intCast(t);
            x.slots[r] = @intCast(r % streams);
            const nb = (t + 1) / B;
            const take = @min(nb, kb);
            x.picked[r] = @intCast(take);
            var have: usize = 0;
            var i: usize = 0;
            while (i < nb and have < take) : (i += 1) if (rng.uintLessThan(usize, nb - i) < take - have) {
                x.blocks[r * kb + have] = @intCast(i);
                have += 1;
            };
        }
        x.pages = (n + page - 1) / page;
        x.table = try a.alloc(i32, streams * x.pages);
        for (x.table, 0..) |*t, i| t.* = @intCast(i);
        rng.shuffle(i32, x.table);
    }

    fn row(x: *const Pools, paged: bool, n: usize, r: usize, p: usize) usize {
        const sl: usize = @intCast(x.slots[r]);
        if (!paged) return sl * n + p;
        return @as(usize, @intCast(x.table[sl * x.pages + p / page])) * page + p % page;
    }
};

pub const Scores = struct {
    rig: rig_.Rig,
    x: *const sp.SparsePool,
    plant_: ScorePlant = .linear,
    shape: c.Shape = undefined,
    pl: Pools = .{},
    q: []u16 = &.{},
    k: []u16 = &.{},
    told: []i32 = &.{},
    dev: [6]u64 = @splat(0), // q, k, pos, slots, table, blocks + picked
    out: u64 = 0,
    msg: [240]u8 = undefined,

    fn paged(self: *const Scores) bool {
        return self.plant_ == .paged;
    }

    fn P(self: *const Scores) usize {
        return self.shape.k * B;
    }

    pub fn deinit(self: *Scores) void {
        const a = self.rig.gpu.gpa;
        self.pl.free(a);
        a.free(self.q);
        a.free(self.k);
        a.free(self.told);
        self.rig.deinit();
    }

    pub fn kernel(self: *Scores) g.Kernel {
        return .{ .spec = scoresSpec(self.plant_), .ctx = self, .vt = &vt, .control = if (self.plant_ == .early) .shapes else null };
    }

    const vt = g.hooks(Scores);

    pub fn prepare(self: *Scores, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 2 * B or shape.k == 0 or shape.k * B > shape.n) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        try self.pl.make(a, rng, shape.rows, shape.n, shape.k);
        a.free(self.q);
        a.free(self.k);
        a.free(self.told);
        self.q = &.{};
        self.k = &.{};
        self.told = &.{};
        self.q = try a.alloc(u16, shape.rows * qs);
        const arena = if (self.paged()) streams * self.pl.pages * page else streams * shape.n;
        self.k = try a.alloc(u16, arena * ks);
        for (self.q) |*v| v.* = c.toBf16(rng.floatNorm(f32));
        for (self.k) |*v| v.* = c.toBf16(rng.floatNorm(f32));
        if (fill == .nonfinite) {
            self.q[5] = c.toBf16(std.math.nan(f32));
            if (self.pl.picked[0] > 0) {
                const p: usize = @intCast(self.pl.blocks[0] * B + 9);
                self.k[self.pl.row(self.paged(), shape.n, 0, p) * ks + 3] = c.toBf16(std.math.inf(f32));
            }
        }
        self.told = try a.dupe(i32, self.pl.pos);
        if (self.plant_ == .early) for (self.told) |*p| {
            p.* = @max(0, p.* - 1);
        };
        const bp = try a.alloc(i32, self.pl.blocks.len + self.pl.picked.len);
        defer a.free(bp);
        @memcpy(bp[0..self.pl.blocks.len], self.pl.blocks);
        @memcpy(bp[self.pl.blocks.len..], self.pl.picked);
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(self.q)), try self.rig.input(std.mem.sliceAsBytes(self.k)), try self.rig.input(std.mem.sliceAsBytes(self.told)), try self.rig.input(std.mem.sliceAsBytes(self.pl.slots)), try self.rig.input(std.mem.sliceAsBytes(self.pl.table)), try self.rig.input(std.mem.sliceAsBytes(bp)) };
        self.out = try self.rig.output(shape.rows * (self.P() + 1) * 4);
        return true;
    }

    pub fn run(self: *Scores) !void {
        const x = self.shape;
        const cache: sr.Cache = if (self.paged()) .{ .k = self.dev[1], .ks = ks, .ctx = x.n, .table = self.dev[4], .stride = self.pl.pages, .tokens = page } else .{ .k = self.dev[1], .ks = ks, .ctx = x.n };
        const pool: sp.Pool = .{ .blocks = self.dev[5], .picked = self.dev[5] + self.pl.blocks.len * 4, .kb = x.k, .block = B, .sink = sink, .local = local };
        const sh: sr.Scores = .{ .rows = x.rows, .h = H, .qs = qs, .ld = self.P(), .sink = sink, .local = local, .scale = 0.25, .round_q = true };
        try self.x.runScores(self.rig.s, self.dev[0], cache, self.dev[2], self.dev[3], pool, self.out, self.out + x.rows * self.P() * 4, sh);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Scores) usize {
        return self.shape.rows * (self.P() + 1) * 4;
    }

    pub fn reference(_: *Scores, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Scores, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    /// The host's arithmetic at the true positions (the control misses): every score's bits and the counts.
    pub fn check(self: *Scores, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const P_ = self.P();
        const got = try self.rig.outputBytes();
        const out = std.mem.bytesAsSlice(f32, got[0 .. x.rows * P_ * 4]);
        const counts = std.mem.bytesAsSlice(i32, got[x.rows * P_ * 4 ..][0 .. x.rows * 4]);
        for (0..x.rows) |r| {
            const t: usize = @intCast(self.pl.pos[r]);
            const nb: usize = @intCast(self.pl.picked[r]);
            if (counts[r] != nb * B) return self.fail("row {d} at {d}: count {d}, {d} due", .{ r, t, counts[r], nb * B });
            var q: [H * D]f32 = undefined;
            for (&q, 0..) |*v, e| v.* = bf(self.q[r * qs + e]);
            fp4.roundRow(&q);
            for (0..P_) |j| {
                var want: f32 = -std.math.inf(f32);
                if (j < nb * B) {
                    const p: usize = @as(usize, @intCast(self.pl.blocks[r * x.k + j / B])) * B + j % B;
                    if (p >= sink and p + local < t + 1) {
                        const kr = self.pl.row(self.paged(), x.n, r, p);
                        var acc: f32 = 0;
                        for (0..H) |h| {
                            var dot: f32 = 0;
                            for (0..D) |e| dot = @mulAdd(f32, q[h * D + e], bf(self.k[kr * ks + e]), dot);
                            if (dot < 0) dot = 0;
                            acc = if (h == 0) dot else acc + dot;
                        }
                        want = acc * 0.25;
                    }
                }
                if (!sameBits(out[r * P_ + j], want)) return self.fail("row {d} at {d} token {d}: {e}, the host's {e}", .{ r, t, j, out[r * P_ + j], want });
            }
        }
        return null;
    }
};

/// The kernels and their planted controls, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    x: sp.SparsePool,
    write: [3]Write,
    scores: [3]Scores,
    positions: [2]pos_.Positions,

    pub fn init(gpu: tc.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.gpa = gpu.gpa;
        set.x = try sp.SparsePool.load(gpu.d);
        errdefer set.x.unload();
        for (&set.write, [_]WritePlant{ .ring16, .ring48, .stale }) |*t, p| t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .x = &set.x, .plant_ = p };
        for (&set.scores, [_]ScorePlant{ .linear, .paged, .early }) |*t, p| t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .x = &set.x, .plant_ = p };
        for (&set.positions, [_]pos_.PosPlant{ .plain, .half }) |*t, p| t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .x = &set.x, .plant_ = p };
        for (&set.write) |*t| try list.append(a, t.kernel());
        for (&set.scores) |*t| try list.append(a, t.kernel());
        for (&set.positions) |*t| try list.append(a, t.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.write) |*t| t.deinit();
        for (&set.scores) |*t| t.deinit();
        for (&set.positions) |*t| t.deinit();
        set.x.unload();
        set.gpa.destroy(set);
    }
};
