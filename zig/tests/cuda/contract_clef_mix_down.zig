//! Clef-2's fast-tier mix, first pass: inject, then the down and inject projections of BF16(h (1 + scale)).
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_clef_common.zig");
const bf = common.bf;
const sum = contract.rows.sumIn;

/// mix_fast::down::Shape<BM>::SMEM: two BM-row A stages and four 264-row weight stages, 64 bytes a row.
fn smem(rows: usize) u32 {
    return @intCast(2 * rows * 64 + 4 * 264 * 64);
}

/// A stream's dot: 128 MMAs of 16 products (up to 15 roundings inside each), then its scale and the four-stream sum.
fn depth(_: c.Shape) usize {
    return 2048 / 16 + 15 + 1 + 3;
}

/// The inverse RMS: 64 products a thread in each of four accumulators, their three adds, three shuffle adds, rsqrtf.
const inv_err = 48 * 0x1p-24;

/// Rows the float64 checks visit: all of a small call, a spread of a large one's (rows don't depend on their place).
fn visited(rows: usize, r: usize) bool {
    return rows <= 1100 or r < 70 or r + 70 >= rows or r % 61 == 0;
}

fn label(comptime which: Case.Which) []const u8 {
    return switch (which) {
        .bf16_32, .bf16_64 => "clef_cuda mix_fast." ++ symbolName(which),
        .f32_32, .f32_64 => "clef_cuda mix_fast." ++ symbolName(which) ++ " without inject weights",
        .first_64 => "clef_cuda mix_fast." ++ symbolName(which) ++ " first inject",
        .fresh_32 => "clef_cuda mix_fast." ++ symbolName(which) ++ " nothing pending",
    };
}

/// The registry name of a case's kernel: the pending rows' type and the row tile.
fn symbolName(comptime which: Case.Which) []const u8 {
    return switch (which) {
        .bf16_32, .fresh_32 => "down_bf16_32",
        .bf16_64, .first_64 => "down_bf16_64",
        .f32_32 => "down_f32_32",
        .f32_64 => "down_f32_64",
    };
}

pub const Case = struct {
    /// Both row tiles of both pending types; the first inject and nothing pending on one tile each.
    pub const Which = enum { bf16_32, bf16_64, f32_32, f32_64, first_64, fresh_32 };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    which: Which,
    control: bool,
    f: cuda.Function,
    rows: usize = 0,
    h: []f32 = &.{},
    x: []f32 = &.{},
    coeff: []u16 = &.{},
    scale: []u16 = &.{},
    wd: []u16 = &.{},
    wi: []u16 = &.{},
    h_in: u64 = 0,
    x_in: u64 = 0,
    coeff_in: u64 = 0,
    scale_in: u64 = 0,
    wd_in: u64 = 0,
    wi_in: u64 = 0,
    out: u64 = 0,
    inv_out: u64 = 0,
    h_out: u64 = 0,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const symbol = switch (which) {
            inline else => |w| contract.registry.clefSymbol("mix_fast." ++ comptime symbolName(w)),
        };
        const f = try module.function(symbol);
        const self: Case = .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .f = f, .which = which, .control = control };
        try f.allowDynamicShared(smem(self.bm()));
        return self;
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    /// The row tile: 32 or 64 rows a block.
    fn bm(self: *const Case) usize {
        return switch (self.which) {
            .bf16_32, .f32_32, .fresh_32 => 32,
            .bf16_64, .f32_64, .first_64 => 64,
        };
    }

    /// The previous block's output still to be injected.
    fn pending(self: *const Case) bool {
        return self.which != .fresh_32;
    }

    fn wide(self: *const Case) bool {
        return self.which == .f32_32 or self.which == .f32_64;
    }

    fn first(self: *const Case) bool {
        return self.which == .first_64;
    }

    /// The final mixer has no inject weights: 256 outputs a row instead of 260.
    fn width(self: *const Case) usize {
        return if (self.wide()) 256 else 260;
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline else => |w| if (self.control) "control " ++ comptime label(w) ++ " drops its last row" else comptime label(w),
        };
        const served: []const c.Shape = if (self.width() == 256) &.{ .{ .rows = 4, .n = 256, .k = 8192 }, .{ .rows = 5, .n = 256, .k = 8192 }, .{ .rows = 33, .n = 256, .k = 8192 }, .{ .rows = 8192, .n = 256, .k = 8192 } } else &.{ .{ .rows = 4, .n = 260, .k = 8192 }, .{ .rows = 5, .n = 260, .k = 8192 }, .{ .rows = 33, .n = 260, .k = 8192 }, .{ .rows = 8192, .n = 260, .k = 8192 } };
        return .{
            .name = name,
            .accum = .f32,
            .depth = depth,
            // The scale by the inverse RMS (and its error), then silu's or the sigmoid's FP32 ops.
            .ops = 8,
            // The pre-activation's BF16 rounding before the activation's.
            .mids = 1,
            .out = .bf16,
            .in_place = self.pending(),
            // A cluster finishes a tile of rows; the engine runs the fast mix from four rows.
            .tiles = .{ .{ .size = self.bm(), .min = 4 }, .{}, .{} },
            .served = served,
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    /// Gate 4 reads the first output: the activated down projections (n x 256), then the inject coefficients (n x 4).
    pub fn count(self: *Case) usize {
        return self.rows * self.width();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows < 4 or shape.rows > 8192 or shape.n != self.width() or shape.k != 8192) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        const n = shape.rows;
        self.rows = n;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.h = try a.alloc(f32, n * 8192);
        self.x = try a.alloc(f32, n * 2048);
        self.coeff = try a.alloc(u16, n * 4);
        self.scale = try a.alloc(u16, 8192);
        self.wd = try a.alloc(u16, 256 * 8192);
        self.wi = try a.alloc(u16, if (self.width() == 260) 4 * 8192 else 0);
        for (self.h) |*v| v.* = 4 * rng.float(f32) - 2;
        // The first inject's streams come from the embedding: BF16 values.
        if (self.first()) for (self.h) |*v| {
            v.* = @floatCast(bf(v.*));
        };
        for (self.x) |*v| v.* = 4 * rng.float(f32) - 2;
        for (self.coeff) |*v| v.* = c.toBf16(2 * rng.float(f32));
        for (self.scale) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
        for (self.wd) |*v| v.* = c.toBf16(0.04 * rng.float(f32) - 0.02);
        for (self.wi) |*v| v.* = c.toBf16(0.04 * rng.float(f32) - 0.02);
        if (fill == .stress) self.stress();
        if (fill == .nonfinite) {
            self.h[0] = std.math.nan(f32);
            self.h[8192 + 2048 + 5] = std.math.inf(f32);
            self.h[8192 + 6144 + 9] = -std.math.inf(f32);
            if (self.pending()) {
                self.x[2 * 2048 + 7] = std.math.nan(f32);
                self.coeff[3 * 4 + 2] = 0x7f80;
            }
        }
        self.h_in = try self.rig.input(std.mem.sliceAsBytes(self.h));
        self.x_in = 0;
        self.coeff_in = 0;
        if (self.pending()) {
            if (self.wide()) self.x_in = try self.rig.input(std.mem.sliceAsBytes(self.x)) else {
                const bits = try a.alloc(u16, self.x.len);
                for (bits, self.x) |*b, *v| {
                    b.* = c.toBf16(v.*);
                    v.* = c.fromBf16(b.*);
                }
                self.x_in = try self.rig.input(std.mem.sliceAsBytes(bits));
            }
            self.coeff_in = try self.rig.input(std.mem.sliceAsBytes(self.coeff));
        }
        self.scale_in = try self.rig.input(std.mem.sliceAsBytes(self.scale));
        self.wd_in = try self.rig.input(std.mem.sliceAsBytes(self.wd));
        self.wi_in = if (self.wi.len > 0) try self.rig.input(std.mem.sliceAsBytes(self.wi)) else 0;
        // Outputs in this order: low then inject (one buffer), the inverse RMS, the streams.
        self.out = try self.rig.output(n * self.width() * 2);
        self.inv_out = try self.rig.output(n * 4 * 4);
        self.h_out = if (self.pending()) try self.rig.output(n * 8192 * 4) else 0;
        return true;
    }

    /// Gate 4: streams of 16, integer scales; weights whose halves cancel but for a small term, partial sums near 1e7.
    fn stress(self: *Case) void {
        @memset(self.x, 1);
        @memset(self.coeff, c.toBf16(1));
        @memset(self.h, if (self.pending()) 15 else 16);
        for (self.scale, 0..) |*v, i| v.* = c.toBf16(@floatFromInt(i % 1024 * 5 % 7));
        for (0..256 + self.wi.len / 8192) |j| for (0..8192) |i| {
            const p = i % 2048;
            const m: f32 = @floatFromInt((j * 7 + p % 1024 * 3) % 97 + 4);
            var v: f32 = if (p < 1024) m else -m;
            // Position 7 has scale 0: it leaves (1 + 0) e to the stream's sum.
            if (p == 7) v += @floatFromInt(@as(i32, @intCast((j + 3 * (i / 2048)) % 5)) - 2);
            const w = if (j < 256) &self.wd[j * 8192 + i] else &self.wi[(j - 256) * 8192 + i];
            w.* = c.toBf16(v);
        };
    }

    pub fn run(self: *Case) !void {
        const n = self.rows;
        if (self.pending()) try common.copy(&self.rig, self.h_out, self.h_in, n * 8192 * 4);
        const h = if (self.pending()) self.h_out else self.h_in;
        const inject: u64 = if (self.width() == 260) self.out + n * 256 * 2 else 0;
        const rows: i32 = @intCast(if (self.control) n - 1 else n);
        var args: cuda.Args = .{};
        inline for (.{ h, self.x_in, self.coeff_in, @as(u8, @intFromBool(self.first())), self.scale_in, self.wd_in, self.wi_in, self.inv_out, self.out, inject, rows }) |v| args.add(v);
        const tile = self.bm();
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast((n + tile - 1) / tile * 4) }, .block = .{ .x = @intCast(8 * tile) }, .shared = smem(tile) }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    /// A stream value after the inject, with the kernel's FP32 product, BF16 roundings and FP32 sum.
    fn after(self: *const Case, i: usize) f32 {
        if (!self.pending()) return self.h[i];
        var add: f32 = self.x[(i / 8192) * 2048 + i % 2048] * c.fromBf16(self.coeff[i / 2048]);
        if (!self.wide()) add = @floatCast(bf(add));
        const s = self.h[i] + add;
        return if (self.first()) @floatCast(bf(s)) else s;
    }

    /// The BF16 operand the kernel multiplies: BF16(h (1 + scale)) from its FP32 product.
    fn operand(self: *const Case, i: usize) f64 {
        return bf(self.after(i) * (1 + c.fromBf16(self.scale[i % 8192])));
    }

    fn inverse(self: *const Case, item: usize, acc: c.Accum, order: g.Order) f64 {
        var terms: [2048]f64 = undefined;
        for (&terms, 0..) |*t, j| {
            const v: f64 = self.after(item * 2048 + j);
            t.* = v * v;
        }
        return 1 / @sqrt(sum(acc, order, &terms) / 2048 + 1e-6);
    }

    /// One row's operands and its streams' inverse RMS, computed once for all its outputs.
    const Row = struct { ops: [8192]f64, inv: [4]f64 };

    fn row(self: *const Case, r: usize, acc: c.Accum, order: g.Order, out: *Row) void {
        for (&out.ops, 0..) |*v, j| v.* = self.operand(r * 8192 + j);
        for (&out.inv, 0..) |*v, s| v.* = self.inverse(r * 4 + s, acc, order);
    }

    /// Output o's pre-activation: the streams' scaled dots in stream order, with the terms' magnitude and dots' sizes.
    fn pre(self: *const Case, r: *const Row, o: usize, acc: c.Accum, order: g.Order, mag: ?*f64, size: ?*f64) f64 {
        var total: f64 = 0;
        var m: f64 = 0;
        var big: f64 = 0;
        const w = if (o < 256) self.wd[o * 8192 ..][0..8192] else self.wi[(o - 256) * 8192 ..][0..8192];
        for (0..4) |s| {
            var terms: [2048]f64 = undefined;
            var ms: f64 = 0;
            for (&terms, 0..) |*t, j| {
                t.* = r.ops[s * 2048 + j] * c.fromBf16(w[s * 2048 + j]);
                ms += @abs(t.*);
            }
            const d = sum(acc, order, &terms);
            total = common.narrow(total + common.narrow(r.inv[s] * d, acc), acc);
            m += r.inv[s] * ms;
            big += r.inv[s] * @abs(d);
        }
        if (mag) |p| p.* = m;
        if (size) |p| p.* = big;
        return total;
    }

    /// Where silu turns: its minimum, at the root of 1 + e^-x (1 + x) = 0.
    const silu_turn = -1.2784645427610738;

    fn silu(x: f64) f64 {
        return x / (1 + @exp(-x));
    }

    fn sigmoid(x: f64) f64 {
        return 1 / (1 + @exp(-x));
    }

    /// The activation of a BF16 pre-activation as float64 gives it: silu for the down projection, 2 sigmoid for inject.
    fn act(o: usize, v: f64) f64 {
        return if (o < 256) bf(silu(v * 0.25)) else 2 * bf(sigmoid(v * 0.25));
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        try self.simulate(.none, .sequential, want);
        @memset(mag, 0);
    }

    /// Where output o of a row sits in the first output buffer.
    fn at(self: *const Case, r: usize, o: usize) usize {
        return if (o < 256) r * 256 + o else self.rows * 256 + r * 4 + o - 256;
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const data = try self.arena.allocator().create(Row);
        for (0..self.rows) |r| {
            self.row(r, acc, order, data);
            for (0..self.width()) |o| out[self.at(r, o)] = act(o, bf(self.pre(data, o, acc, order, null, null)));
        }
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        const n = self.rows;
        const out = try self.rig.outputBytes();
        const inv_bytes = out[n * self.width() * 2 ..];
        const h_bytes = inv_bytes[n * 16 ..];
        if (self.pending()) for (0..n * 8192) |i| {
            const want = self.after(i);
            const got: f32 = @floatCast(c.read(.f32, h_bytes, i));
            if (c.classOf(want) != c.classOf(got)) return "stream class differs from the inject";
            if (std.math.isFinite(want) and @as(u32, @bitCast(want)) != @as(u32, @bitCast(got))) return "stream differs from residual.inject's values";
        };
        for (0..n * 4) |item| {
            if (!visited(n, item / 4)) continue;
            const want = self.inverse(item, .none, .sequential);
            const got = c.read(.f32, inv_bytes, item);
            if (c.classOf(want) != c.classOf(got)) return "inverse RMS class differs from float64";
            if (std.math.isFinite(want) and !(@abs(got - want) <= inv_err * want)) return "inverse RMS leaves its float64 bound";
        }
        const shape: c.Shape = .{ .rows = n, .n = self.width(), .k = 8192 };
        const unit = c.gamma(@floatFromInt(depth(shape)), 0x1p-24);
        const data = try self.arena.allocator().create(Row);
        for (0..n) |r| {
            if (!visited(n, r)) continue;
            self.row(r, .none, .sequential, data);
            for (0..self.width()) |o| {
                var mag: f64 = 0;
                var size: f64 = 0;
                const p = self.pre(data, o, .none, .sequential, &mag, &size);
                const got = c.read(.bf16, out, self.at(r, o));
                if (gate == .nonfinite or !std.math.isFinite(p)) {
                    if (c.classOf(act(o, p)) != c.classOf(got)) return "output class differs from float64";
                    continue;
                }
                // Pre-activations round into [lo, hi]; activations within an FP32 margin round between their extremes.
                const b = unit * mag + inv_err * size + 4 * 0x1p-24 * @abs(p);
                const lo = bf(p - b);
                const hi = bf(p + b);
                const f_lo = if (o < 256) silu(lo * 0.25) else sigmoid(lo * 0.25);
                const f_hi = if (o < 256) silu(hi * 0.25) else sigmoid(hi * 0.25);
                var least = @min(f_lo, f_hi);
                const most = @max(f_lo, f_hi);
                // silu falls to its minimum at x = -1.2785 and rises after it.
                if (o < 256 and lo < 4 * silu_turn and hi > 4 * silu_turn) least = silu(silu_turn);
                const scale: f64 = if (o < 256) 1 else 2;
                const floor = scale * bf(least - 0x1p-20 * @abs(least));
                const ceil = scale * bf(most + 0x1p-20 * @abs(most));
                if (!(got >= floor and got <= ceil)) return "output is no activation of a pre-activation within its float64 bound";
            }
        }
        return null;
    }
};
