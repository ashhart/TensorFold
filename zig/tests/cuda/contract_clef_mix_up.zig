//! Clef-2's fast-tier mix, second pass: the up projection on tensor cores inside expert.combine_fused's arithmetic.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_clef_common.zig");
const bf = common.bf;
const sum = contract.rows.sumIn;

/// mix_fast::up::SMEM: four stages of 64 low rows and 256 weight rows, 64 bytes a row.
const smem: u32 = 4 * (64 * 64 + 256 * 64);

/// A projection: 16 MMAs of 16 products (up to 15 roundings inside each).
fn depth(_: c.Shape) usize {
    return 256 / 16 + 15;
}

/// Rows the float64 checks visit: all of a small call, and a spread of a large one's.
fn visited(rows: usize, r: usize) bool {
    return rows <= 1100 or r < 70 or r + 70 >= rows or r % 61 == 0;
}

fn label(comptime which: Case.Which) []const u8 {
    return switch (which) {
        .up_combine => "clef_cuda mix_fast.up_combine",
        .up_combine_first => "clef_cuda mix_fast.up_combine first",
    };
}

fn sigmoid(x: f64) f64 {
    return 1 / (1 + @exp(-x));
}

pub const Case = struct {
    pub const Which = enum { up_combine, up_combine_first };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    which: Which,
    control: bool,
    f: cuda.Function,
    rows: usize = 0,
    low: []u16 = &.{},
    w: []u16 = &.{},
    h: []f32 = &.{},
    inv: []f32 = &.{},
    scale: []u16 = &.{},
    in: [5]u64 = @splat(0),
    out: u64 = 0,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const f = try module.function(contract.registry.clefSymbol("mix_fast.up_combine"));
        try f.allowDynamicShared(smem);
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .f = f, .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    /// The first mix of a record rounds the normalized values, products and output to BF16.
    fn first(self: *const Case) bool {
        return self.which == .up_combine_first;
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline else => |w| if (self.control) "control " ++ comptime label(w) ++ " drops its last row" else comptime label(w),
        };
        return .{
            .name = name,
            .accum = .f32,
            .depth = depth,
            // The combine's FP32 products and sums after the projection's sums.
            .ops = 8,
            // The projection's and the sigmoid's BF16 roundings before the output's.
            .mids = 2,
            .out = .bf16,
            .tiles = .{ .{ .size = 64, .min = 4 }, .{}, .{} },
            .served = &.{ .{ .rows = 4, .n = 2048, .k = 256 }, .{ .rows = 5, .n = 2048, .k = 256 }, .{ .rows = 33, .n = 2048, .k = 256 }, .{ .rows = 8192, .n = 2048, .k = 256 } },
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return self.rows * 2048;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows < 4 or shape.rows > 8192 or shape.n != 2048 or shape.k != 256) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        const n = shape.rows;
        self.rows = n;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.low = try a.alloc(u16, n * 256);
        self.w = try a.alloc(u16, 8192 * 256);
        self.h = try a.alloc(f32, n * 8192);
        self.inv = try a.alloc(f32, n * 4);
        self.scale = try a.alloc(u16, 8192);
        for (self.low) |*v| v.* = c.toBf16(rng.float(f32) - 0.3);
        for (self.w) |*v| v.* = c.toBf16(0.1 * rng.float(f32) - 0.05);
        for (self.h) |*v| v.* = 4 * rng.float(f32) - 2;
        for (self.inv) |*v| v.* = 0.5 + rng.float(f32);
        for (self.scale) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
        if (self.first()) for (self.h) |*v| {
            v.* = @floatCast(bf(v.*));
        };
        if (fill == .stress) self.stress();
        if (fill == .nonfinite) {
            self.h[3] = std.math.nan(f32);
            self.h[8192 + 2048 + 9] = std.math.inf(f32);
            self.low[2 * 256 + 17] = 0x7f80;
            self.low[3 * 256 + 40] = 0x7fc0;
            self.inv[4 * 4 + 1] = -std.math.inf(f32);
        }
        self.in = .{
            try self.rig.input(std.mem.sliceAsBytes(self.low)),
            try self.rig.input(std.mem.sliceAsBytes(self.w)),
            try self.rig.input(std.mem.sliceAsBytes(self.h)),
            try self.rig.input(std.mem.sliceAsBytes(self.inv)),
            try self.rig.input(std.mem.sliceAsBytes(self.scale)),
        };
        self.out = try self.rig.output(n * 2048 * 2);
        return true;
    }

    /// Gate 4: K halves cancel but for a -2..2 term; in even columns streams 2, 3 negate 0, 1, so the output is 0.
    fn stress(self: *Case) void {
        for (self.low, 0..) |*v, i| {
            const k = i % 256;
            v.* = c.toBf16(if (k % 128 == 5) 1 else @floatFromInt((k % 128 * 37 + i / 256 * 11) % 120 + 8));
        }
        for (self.w, 0..) |*v, i| {
            const q = i / 256;
            const k = i % 256;
            const m: f32 = @floatFromInt((q * 7 + k % 128 * 5) % 120 + 8);
            const e: f32 = @floatFromInt(@as(i32, @intCast(q % 2048 * 3 % 5)) - 2);
            v.* = c.toBf16(if (k >= 128) -m else if (k == 5) m + e else m);
        }
        for (self.h, 0..) |*v, i| {
            const col = i % 2048;
            const mirrored = col % 2 == 0 and i % 8192 >= 4096;
            const stream = if (mirrored) i - 4096 else i;
            const base: f32 = @floatFromInt(1 + stream % 2048 % 3 + stream % 8192 / 2048);
            v.* = if (mirrored) -base else base;
        }
        @memset(self.inv, 1);
        @memset(self.scale, 0);
    }

    pub fn run(self: *Case) !void {
        const n = self.rows;
        const rows: i32 = @intCast(if (self.control) n - 1 else n);
        var args: cuda.Args = .{};
        inline for (.{ self.in[0], self.in[1], self.in[2], self.in[3], self.in[4], self.out, rows, @as(u8, @intFromBool(self.first())) }) |v| args.add(v);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast((n + 63) / 64 * 32) }, .block = .{ .x = 512 }, .shared = smem }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    /// The projection for row r, column q of 8192: float64, or summed in acc; mag gets the terms' magnitude.
    fn high(self: *const Case, r: usize, q: usize, acc: c.Accum, order: g.Order, mag: ?*f64) f64 {
        var terms: [256]f64 = undefined;
        var m: f64 = 0;
        for (&terms, 0..) |*t, k| {
            t.* = @as(f64, c.fromBf16(self.low[r * 256 + k])) * c.fromBf16(self.w[q * 256 + k]);
            m += @abs(t.*);
        }
        if (mag) |p| p.* = m;
        return sum(acc, order, &terms);
    }

    /// combine_fused's FP32 arithmetic for output (r, col), given each stream's BF16 sigmoid.
    fn combine(self: *const Case, r: usize, col: usize, sig: [4]f32) f64 {
        var total: f32 = 0;
        for (0..4) |j| {
            const k = j * 2048 + col;
            const a = (self.h[r * 8192 + k] * self.inv[r * 4 + j]) * (1 + c.fromBf16(self.scale[k]));
            const norm: f32 = if (self.first()) @floatCast(bf(a)) else a;
            const product = sig[j] * norm;
            total += if (self.first()) @as(f32, @floatCast(bf(product))) else product;
        }
        return bf(total * 0.25);
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        try self.simulate(.none, .sequential, want);
        @memset(mag, 0);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (out, 0..) |*v, i| {
            var sig: [4]f32 = undefined;
            for (&sig, 0..) |*s, j| s.* = @floatCast(bf(sigmoid(bf(self.high(i / 2048, j * 2048 + i % 2048, acc, order, null)))));
            v.* = self.combine(i / 2048, i % 2048, sig);
        }
    }

    /// Each output lies between the combines of the least and greatest sigmoids its projections' float64 bounds allow.
    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        const n = self.rows;
        const out = try self.rig.outputBytes();
        const unit = c.gamma(@floatFromInt(depth(.{ .rows = n, .n = 2048, .k = 256 })), 0x1p-24);
        for (0..n) |r| {
            if (!visited(n, r)) continue;
            for (0..2048) |col| {
                const got = c.read(.bf16, out, r * 2048 + col);
                var lo: [4]f32 = undefined;
                var hi: [4]f32 = undefined;
                var exact: [4]f32 = undefined;
                for (0..4) |j| {
                    var mag: f64 = 0;
                    const p = self.high(r, j * 2048 + col, .none, .sequential, &mag);
                    exact[j] = @floatCast(bf(sigmoid(bf(p))));
                    if (!std.math.isFinite(p)) {
                        lo[j] = exact[j];
                        hi[j] = exact[j];
                        continue;
                    }
                    const b = unit * mag;
                    lo[j] = @floatCast(bf(sigmoid(bf(p - b)) * (1 - 0x1p-20)));
                    hi[j] = @floatCast(bf(sigmoid(bf(p + b)) * (1 + 0x1p-20)));
                }
                const want = self.combine(r, col, exact);
                if (gate == .nonfinite or !std.math.isFinite(want)) {
                    if (c.classOf(want) != c.classOf(got)) return "output class differs from float64";
                    continue;
                }
                // The combine is monotone in each sigmoid, rising where the normalized value is positive.
                var least: [4]f32 = undefined;
                var most: [4]f32 = undefined;
                for (0..4) |j| {
                    const k = j * 2048 + col;
                    const up = self.h[r * 8192 + k] * self.inv[r * 4 + j] * (1 + c.fromBf16(self.scale[k])) >= 0;
                    least[j] = if (up) lo[j] else hi[j];
                    most[j] = if (up) hi[j] else lo[j];
                }
                const a = self.combine(r, col, least);
                const b = self.combine(r, col, most);
                if (!(got >= @min(a, b) and got <= @max(a, b))) return "output leaves the combines its projections' bounds allow";
            }
        }
        return null;
    }
};
