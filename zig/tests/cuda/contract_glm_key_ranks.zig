//! Index keys over the ranks (glm_kv_ranks.cu) under the contract: scores, picks and rows moved as the host moves them.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const kvr = glm.kv_ranks;
const topk = kvr.head;
const world = kvr.most_ranks;

/// `store`: tf_glm_kvr_store at TF_GLM_KV4's two row sizes, a latent row's and an index key's.
pub const Which = enum { hide, send, join, name, store };

const Said = struct { clean: []const u8, planted: []const u8, rule: []const u8 };
const said = std.enums.EnumArray(Which, Said).init(.{
    .hide = .{ .clean = "cuda glm tf_glm_kvr_hide: -inf over a rank's keys a row does not see yet", .planted = "control: GLM key ranks hide as the next rank", .rule = "it writes -inf over the keys it hides and leaves every other score's bits, NaN included" },
    .send = .{ .clean = "cuda glm tf_glm_kvr_send: a rank's picks as positions and scores", .planted = "control: GLM key ranks send names the next rank's positions", .rule = "positions, and scores as stored, NaN and infinities included" },
    .join = .{ .clean = "cuda glm tf_glm_kvr_join: the ranks' picks as one ascending list a row", .planted = "control: GLM key ranks join leaves each rank's last pick out", .rule = "positions, and scores as stored, NaN and infinities included" },
    .name = .{ .clean = "cuda glm tf_glm_kvr_name: places in joined lists as positions", .planted = "control: GLM key ranks name reads lists one place short", .rule = "integers only: places and positions" },
    .store = .{ .clean = "cuda glm tf_glm_kvr_store: 4.5-bit rows and int8 index keys into a rank's cache", .planted = "control: GLM key ranks store takes the next rank's", .rule = "row copies: every byte as stored, NaN and infinities included" },
});

fn noSums(_: c.Shape) usize {
    return 0;
}

const picks = [_]c.Shape{ .{ .rows = 8, .n = topk, .k = 1 }, .{ .rows = 1, .n = topk, .k = 1 }, .{ .rows = 64, .n = topk, .k = 1 } };
/// n: a row's 4-byte words.
const stored = [_]c.Shape{ .{ .rows = 8, .n = glm.kvt.row_bytes / 4, .k = 1 }, .{ .rows = 2048, .n = glm.kvt.row_bytes / 4, .k = 1 }, .{ .rows = 8, .n = glm.config.kvt_key_bytes / 4, .k = 1 }, .{ .rows = 2048, .n = glm.config.kvt_key_bytes / 4, .k = 1 } };

/// One kernel's case on rank 1 of three: its inputs, and the bytes the host says its outputs hold.
pub const Case = struct {
    rig: rig_.Rig,
    k: *const kvr.Kernels,
    which: Which,
    planted: bool = false,
    shape: c.Shape = undefined,
    at: usize = 0, // the first row's position
    np: usize = 0, // the scores a row has, or the entries of its joined list
    in: [2]u64 = @splat(0),
    out: [2]u64 = @splat(0),
    want: std.ArrayList(u8) = .empty,
    msg: [120]u8 = undefined,

    const rank = 1;
    const row0 = 3; // hide's first row is a pass's fourth
    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        const s = said.get(self.which);
        return .{ .spec = .{ .name = if (self.planted) s.planted else s.clean, .accum = .none, .depth = noSums, .out = .raw, .in_place = self.which == .hide or self.which == .name, .nan = .{ .stated = s.rule }, .served = if (self.which == .store) &stored else &picks }, .ctx = self, .vt = &vt, .control = if (self.planted) .shapes else null };
    }

    pub fn deinit(self: *Case) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    /// Ascending distinct numbers below `most` into `to`, times `by` and up `add`.
    fn ascending(rng: std.Random, to: anytype, most: usize, by: usize, up: usize) void {
        var left = to.len;
        for (0..most) |p| if (rng.uintLessThan(usize, most - p) < left) {
            to[to.len - left] = @intCast(p * by + up);
            left -= 1;
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0) return false;
        self.rig.reset();
        self.shape = shape;
        self.want.clearRetainingCapacity();
        const gpa = self.rig.gpu.gpa;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const n = shape.n;
        self.at = 7000;
        self.np = 4096;
        switch (self.which) {
            .hide, .send => {
                const scores = try a.alloc(f32, rows * self.np);
                for (scores) |*v| v.* = rng.floatNorm(f32);
                if (fill == .nonfinite) for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| {
                    scores[i * self.np] = v; // a row's first key: seen, and each list's first pick
                };
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(scores));
                if (self.which == .hide) {
                    const p: i32 = @intCast(self.at);
                    self.in[1] = try self.rig.input(std.mem.asBytes(&p));
                    // the score tiles gave each row one key more than the row before
                    const own = (self.at + row0 + 1 + world - 1 - rank) / world;
                    for (0..rows) |r| for (0..@min(self.np, own + r)) |i| if (i * world + rank > self.at + row0 + r) {
                        scores[r * self.np + i] = -std.math.inf(f32);
                    };
                    try self.want.appendSlice(gpa, std.mem.sliceAsBytes(scores));
                } else {
                    const own = try a.alloc(i64, rows * n);
                    for (0..rows) |r| {
                        own[r * n] = 0;
                        ascending(rng, own[r * n + 1 ..][0 .. n - 1], self.np - 1, 1, 1);
                        for (own[r * n ..][0..n]) |i| {
                            const pair = [2]u32{ @intCast(i * world + rank), @bitCast(scores[r * self.np + @as(usize, @intCast(i))]) };
                            try self.want.appendSlice(gpa, std.mem.asBytes(&pair));
                        }
                    }
                    self.in[1] = try self.rig.input(std.mem.sliceAsBytes(own));
                }
            },
            .join => {
                const Pick = struct { p: i32, score: u32 };
                const sent = try a.alloc(Pick, world * rows * n);
                for (0..world) |q| for (0..rows) |r| {
                    const own = try a.alloc(i32, n);
                    ascending(rng, own, 3 * n, world, q);
                    for (sent[(q * rows + r) * n ..][0..n], own) |*x, p| x.* = .{ .p = p, .score = @bitCast(rng.floatNorm(f32)) };
                };
                if (fill == .nonfinite) for ([_]u32{ 0x7fc00000, 0x7f800000, 0xff800000 }, 0..) |v, i| {
                    sent[i * n + i].score = v;
                };
                self.np = world * n;
                const scores = try a.alloc(u32, rows * self.np);
                const names = try a.alloc(i32, rows * self.np);
                for (0..rows) |r| {
                    const all = try a.alloc(Pick, self.np);
                    for (0..world) |q| @memcpy(all[q * n ..][0..n], sent[(q * rows + r) * n ..][0..n]);
                    std.mem.sortUnstable(Pick, all, {}, struct {
                        fn before(_: void, x: Pick, y: Pick) bool {
                            return x.p < y.p;
                        }
                    }.before);
                    for (all, scores[r * self.np ..][0..self.np], names[r * self.np ..][0..self.np]) |x, *s, *p| {
                        s.* = x.score;
                        p.* = x.p;
                    }
                }
                try self.want.appendSlice(gpa, std.mem.sliceAsBytes(scores));
                try self.want.appendSlice(gpa, std.mem.sliceAsBytes(names));
                self.in[0] = try self.rig.input(std.mem.sliceAsBytes(sent));
                for (&self.out) |*o| o.* = try self.rig.output(rows * self.np * 4);
                return true;
            },
            .name => {
                self.np = world * n;
                const names = try a.alloc(i32, rows * self.np);
                const places = try a.alloc(i64, rows * n);
                const want = try a.alloc(i64, rows * n);
                for (0..rows) |r| {
                    ascending(rng, names[r * self.np ..][0..self.np], 3 * self.np, 1, 0);
                    ascending(rng, places[r * n ..][0..n], self.np, 1, 0);
                    for (want[r * n ..][0..n], places[r * n ..][0..n]) |*w, i| w.* = names[r * self.np + @as(usize, @intCast(i))];
                }
                try self.want.appendSlice(gpa, std.mem.sliceAsBytes(want));
                self.in = .{ try self.rig.input(std.mem.sliceAsBytes(places)), try self.rig.input(std.mem.sliceAsBytes(names)) };
            },
            .store => {
                self.at = topk - 3; // the rows straddle the head's last position
                const head = self.first();
                const size = n * 4;
                const win = try a.alloc(u8, rows * size);
                rng.bytes(win);
                try self.want.appendNTimes(gpa, 0xff, (head + (self.at + rows - head + world - 1) / world + 1) * size);
                for (0..rows) |r| {
                    const p = self.at + r;
                    if (p >= head and (p - head) % world != rank) continue;
                    const to = if (p < head) p else head + (p - head) / world;
                    @memcpy(self.want.items[to * size ..][0..size], win[r * size ..][0..size]);
                }
                const p: i32 = @intCast(self.at);
                self.in = .{ try self.rig.input(win), try self.rig.input(std.mem.asBytes(&p)) };
            },
        }
        self.out[0] = try self.rig.output(self.want.items.len);
        return true;
    }

    /// The positions every rank stores: the head's latent rows; of the index keys, none.
    fn first(self: *const Case) usize {
        return if (self.shape.n * 4 == glm.config.kvt_key_bytes) 0 else topk;
    }

    /// As cuda_key_ranks.zig and cuda_kvt_ranks.zig launch each.
    pub fn run(self: *Case) !void {
        const s = self.rig.s;
        const i = kvr.cint;
        const k = self.k;
        const rows = self.shape.rows;
        const n = self.shape.n;
        const off: usize = @intFromBool(self.planted);
        const np: i64 = @intCast(self.np);
        switch (self.which) {
            .hide => {
                try kvr.copy(s, self.out[0], self.in[0], self.want.items.len);
                try kvr.launch(k.hide, s, rows, 32, .{ self.out[0], self.in[1], i(row0), np, i(rank + off), i(world) });
            },
            .send => try kvr.launch(k.send, s, rows, 256, .{ self.in[0], self.in[1], self.out[0], np, i(n), i(rank + off), i(world) }),
            .join => try kvr.launch(k.join, s, 8 * rows, 256, .{ self.in[0], self.out[0], self.out[1], i(rows), i(n - off), i(world) }),
            .name => {
                try kvr.copy(s, self.out[0], self.in[0], self.want.items.len);
                try kvr.launch(k.name, s, rows, 256, .{ self.out[0], self.in[1], i(n), i(self.np - off) });
            },
            .store => {
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.out[0], .len = self.want.items.len }).fill8(0xff, s.handle);
                try kvr.launch(k.store, s, rows, 64, .{ self.in[0], self.out[0], self.in[1], i(n), i(rank + off), i(world), i(self.first()) });
            },
        }
        try s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.want.items.len;
    }

    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0); // held to bytes, not to a bound
        @memset(mag, 0);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (got.len != self.want.items.len) return "its outputs are of another size";
        const at = std.mem.indexOfDiff(u8, got, self.want.items) orelse return null;
        return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} is not the host's", .{ at, got.len });
    }
};

/// The five cases, and a planted control of each.
pub const Set = struct {
    k: kvr.Kernels,
    cases: [2 * std.enums.values(Which).len]Case,

    pub fn create(a: std.mem.Allocator, gpu: check_.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.k = try kvr.Kernels.load(gpu.d, false);
        errdefer self.k.unload();
        for (&self.cases, 0..) |*x, i| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &self.k, .which = std.enums.values(Which)[i / 2], .planted = i % 2 == 1 };
        for (&self.cases) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Set, a: std.mem.Allocator) void {
        for (&self.cases) |*x| x.deinit();
        self.k.unload();
        a.destroy(self);
    }
};
