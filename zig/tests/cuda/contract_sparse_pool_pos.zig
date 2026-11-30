//! sparse_pool.cu's tf_pool_positions under the contract: pool indices to positions - sink, against the host's rule.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const base = @import("contract_sparse_pool.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const sp = cuda.sparse_pool;
const B = 16;
const sink = 8;
const local = 128;
const noSums = base.noSums;
const upload = base.upload;

const pos_rule = "each row's first picked[r] pool indices j become 16 * blocks[r][j / 16] + j % 16 - sink, the rest stay";

/// Positions: B as given; the control tells the kernel 8-key blocks.
pub const PosPlant = enum { plain, half };

fn posSpec(p: PosPlant) c.Spec {
    return .{
        .name = switch (p) {
            .plain => "cuda sparse pool tf_pool_positions",
            .half => "control: sparse pool positions told 8-key blocks",
        },
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = pos_rule },
        .tiles = .{ .{}, .{ .size = 256 }, .{ .size = 4 } },
        .served = &[_]c.Shape{ .{ .rows = 1, .n = 2048, .k = 1024 }, .{ .rows = 512, .n = 2048, .k = 1024 }, .{ .rows = 7, .n = 300, .k = 64 }, .{ .rows = 3, .n = 5, .k = 2 } },
    };
}

/// Shape: rows, n = top-k width, k = blocks a row.
pub const Positions = struct {
    rig: rig_.Rig,
    x: *const sp.SparsePool,
    plant_: PosPlant = .plain,
    shape: c.Shape = undefined,
    top: []i32 = &.{},
    blocks: []i32 = &.{},
    picked: []i32 = &.{},
    dev: [2]u64 = @splat(0),
    out: u64 = 0,
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Positions) void {
        const a = self.rig.gpu.gpa;
        for ([_][]i32{ self.top, self.blocks, self.picked }) |v| a.free(v);
        self.rig.deinit();
    }

    pub fn kernel(self: *Positions) g.Kernel {
        return .{ .spec = posSpec(self.plant_), .ctx = self, .vt = &vt, .control = if (self.plant_ == .half) .shapes else null };
    }

    const vt = g.hooks(Positions);

    pub fn prepare(self: *Positions, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for ([_][]i32{ self.top, self.blocks, self.picked }) |v| a.free(v);
        self.top = &.{};
        self.blocks = &.{};
        self.picked = &.{};
        self.top = try a.alloc(i32, shape.rows * shape.n);
        self.blocks = try a.alloc(i32, shape.rows * shape.k);
        self.picked = try a.alloc(i32, shape.rows);
        @memset(self.top, -1);
        for (0..shape.rows) |r| {
            var at: i32 = 1 + @as(i32, @intCast(rng.uintLessThan(usize, 4)));
            for (self.blocks[r * shape.k ..][0..shape.k]) |*b| {
                b.* = at;
                at += 1 + @as(i32, @intCast(rng.uintLessThan(usize, 3)));
            }
            const pool = shape.k * B;
            const take = @min(pool, shape.n) - (if (r == 1) @min(pool, shape.n) / 2 else 0);
            self.picked[r] = @intCast(if (r == 2 and take == shape.n) take + 7 else take); // clamped to n by the kernel
            var have: usize = 0;
            var i: usize = 0;
            while (i < pool and have < take) : (i += 1) if (rng.uintLessThan(usize, pool - i) < take - have) {
                self.top[r * shape.n + have] = @intCast(i);
                have += 1;
            };
        }
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(self.picked)), try self.rig.input(std.mem.sliceAsBytes(self.blocks)) };
        self.out = try self.rig.output(self.top.len * 4);
        return true;
    }

    pub fn run(self: *Positions) !void {
        try upload(self.rig.gpu, self.out, std.mem.sliceAsBytes(self.top));
        const blk: usize = if (self.plant_ == .half) B / 2 else B;
        const pool: sp.Pool = .{ .blocks = self.dev[1], .picked = self.dev[0], .kb = self.shape.k, .block = blk, .sink = sink, .local = local };
        try self.x.runPositions(self.rig.s, self.out, self.dev[0], self.shape.n, pool, self.shape.rows);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Positions) usize {
        return self.top.len * 4;
    }

    pub fn reference(_: *Positions, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Positions, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    pub fn check(self: *Positions, _: g.Gate) !?[]const u8 {
        const x = self.shape;
        const got = std.mem.bytesAsSlice(i32, try self.rig.outputBytes());
        for (0..x.rows) |r| {
            const n: usize = @intCast(std.math.clamp(self.picked[r], 0, @as(i32, @intCast(x.n))));
            for (0..x.n) |i| {
                const j = self.top[r * x.n + i];
                const want: i32 = if (i < n) self.blocks[r * x.k + @as(usize, @intCast(j)) / B] * B + @mod(j, B) - sink else j;
                if (got[r * x.n + i] != want) return self.fail("row {d} pick {d}: {d}, {d} due", .{ r, i, got[r * x.n + i], want });
            }
        }
        return null;
    }
};
