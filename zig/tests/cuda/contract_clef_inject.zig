//! Clef-2's inject folded into the next mix's norm: residual.inject then normalize_warp's bits, plus fast coefficients.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_clef_common.zig");
const bf = common.bf;
const sum = contract.rows.sumIn;

/// The inverse RMS: 16 products a lane in each of four accumulators, their three adds, five shuffle adds.
fn normDepth(_: c.Shape) usize {
    return 24;
}

/// An inject coefficient: 64 fused products a lane, five shuffle adds, then the three adds of the row's stream parts.
fn coefDepth(_: c.Shape) usize {
    return 72;
}

fn label(comptime which: Case.Which) []const u8 {
    return switch (which) {
        .bf16 => "clef_cuda expert.inject_normalize_bf16",
        .bf16_first => "clef_cuda expert.inject_normalize_bf16 first",
        .f32 => "clef_cuda expert.inject_normalize_f32",
        .fast => "clef_cuda expert.inject_normalize_bf16 inject_w, nothing pending",
        .fast_bf16 => "clef_cuda expert.inject_normalize_bf16 inject_w",
        .fast_f32 => "clef_cuda expert.inject_normalize_f32 inject_w",
    };
}

pub const Case = struct {
    pub const Which = enum { bf16, bf16_first, f32, fast, fast_bf16, fast_f32 };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    which: Which,
    control: bool,
    f: cuda.Function,
    inject: cuda.Function,
    warp: cuda.Function,
    rows: usize = 0,
    h: []f32 = &.{},
    x: []f32 = &.{},
    coeff: []u16 = &.{},
    scale: []u16 = &.{},
    weight: []u16 = &.{},
    h_in: u64 = 0,
    x_in: u64 = 0,
    coeff_in: u64 = 0,
    scale_in: u64 = 0,
    weight_in: u64 = 0,
    coef_out: u64 = 0,
    inv_out: u64 = 0,
    h_out: u64 = 0,
    proj_out: u64 = 0,
    base_h: u64 = 0,
    base_inv: u64 = 0,
    base_proj: u64 = 0,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const r = contract.registry;
        const f32_x = which == .f32 or which == .fast_f32;
        return .{
            .rig = .{ .gpu = gpu, .s = s },
            .arena = .init(gpu.gpa),
            .f = try module.function(if (f32_x) r.clefSymbol("expert.inject_normalize_f32") else r.clefSymbol("expert.inject_normalize_bf16")),
            .inject = try module.function(if (f32_x) r.clefSymbol("residual.inject_f32") else r.clefSymbol("residual.inject_bf16")),
            .warp = try module.function(r.clefSymbol("expert.normalize_warp")),
            .which = which,
            .control = control,
        };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn fast(self: *const Case) bool {
        return self.which == .fast or self.which == .fast_bf16 or self.which == .fast_f32;
    }

    /// The previous block's output still to be injected (all but the fast tier's first mix of a run of mixes).
    fn pending(self: *const Case) bool {
        return self.which != .fast;
    }

    fn wide(self: *const Case) bool {
        return self.which == .f32 or self.which == .fast_f32;
    }

    fn first(self: *const Case) bool {
        return self.which == .bf16_first;
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline else => |w| if (!self.control) comptime label(w) else if (w == .bf16_first) "control " ++ comptime label(w) ++ " skips first rounding" else "control " ++ comptime label(w) ++ " short launch",
        };
        const served: []const c.Shape = &.{ .{ .rows = 4, .n = 8192, .k = 2048 }, .{ .rows = 5, .n = 8192, .k = 2048 }, .{ .rows = 33, .n = 8192, .k = 2048 }, .{ .rows = 8192, .n = 8192, .k = 2048 } };
        return .{
            .name = name,
            .accum = .f32,
            .depth = if (self.fast()) coefDepth else normDepth,
            .ops = if (self.fast()) 0 else 5,
            .out = if (self.fast()) .bf16 else .f32,
            .in_place = self.pending(),
            .replaces = if (self.fast()) null else "residual.inject then expert.normalize_warp",
            // A block normalizes two rows; the engine folds an inject only from four rows.
            .tiles = .{ .{ .size = 2, .min = 4 }, .{}, .{} },
            .served = served,
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    /// Gate 4 reads the first output: the inverse RMS of each (row, stream), or the fast tier's coefficients.
    pub fn count(self: *Case) usize {
        return self.rows * 4;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows < 4 or shape.rows > 8192 or shape.n != 8192 or shape.k != 2048) return false;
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
        self.weight = try a.alloc(u16, if (self.fast()) 4 * 8192 else 0);
        for (self.h) |*v| v.* = 4 * rng.float(f32) - 2;
        // The first inject's streams come from the embedding: BF16 values.
        if (self.first()) for (self.h) |*v| {
            v.* = @floatCast(bf(v.*));
        };
        for (self.x) |*v| v.* = 4 * rng.float(f32) - 2;
        for (self.coeff) |*v| v.* = c.toBf16(2 * rng.float(f32));
        for (self.scale) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
        for (self.weight) |*v| v.* = c.toBf16(2 * rng.float(f32) - 1);
        if (fill == .stress) self.stress();
        if (fill == .nonfinite) {
            self.h[0] = std.math.nan(f32);
            self.h[2048] = std.math.inf(f32);
            self.h[4096] = -std.math.inf(f32);
            self.h[6144] = std.math.inf(f32);
            self.h[6145] = -std.math.inf(f32);
            if (self.pending()) {
                self.x[2048 + 7] = std.math.nan(f32);
                self.coeff[2 * 4 + 1] = 0x7f80;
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
        self.weight_in = if (self.fast()) try self.rig.input(std.mem.sliceAsBytes(self.weight)) else 0;
        // Outputs in this order: the coefficients (fast tier), the inverse RMS, the streams, the projections.
        self.coef_out = if (self.fast()) try self.rig.output(n * 4 * 2) else 0;
        self.inv_out = try self.rig.output(n * 4 * 4);
        self.h_out = if (self.pending()) try self.rig.output(n * 8192 * 4) else 0;
        self.proj_out = try self.rig.output(n * 8192 * 2);
        self.base_h = if (self.pending()) try self.rig.scratch(n * 8192 * 4) else 0;
        self.base_inv = try self.rig.scratch(n * 4 * 4);
        self.base_proj = try self.rig.scratch(n * 8192 * 2);
        return true;
    }

    /// Gate 4: exact integer sums (exact streams 247 or 1; fast streams +-16 with mirrored odd weights: 2 (1 + scale)).
    fn stress(self: *Case) void {
        @memset(self.x, 1);
        for (self.h, 0..) |*v, i| {
            const sign: f32 = if (i % 8192 < 4096) 1 else -1;
            v.* = if (!self.fast()) (if (i % 2048 == 0) 246 else 0) else if (self.pending()) 15 * sign else 16 * sign;
        }
        for (self.coeff, 0..) |*v, i| v.* = c.toBf16(if (self.fast() and i % 4 >= 2) -1 else 1);
        if (!self.fast()) return;
        for (self.scale, 0..) |*v, i| v.* = c.toBf16(@floatFromInt(2 * ((i % 4096) * 5 % 7) + 2));
        for (self.weight, 0..) |*v, i| {
            const pos = i % 8192;
            const o = i / 8192;
            v.* = c.toBf16(@floatFromInt(2 * ((pos % 4096) * 11 % 16) + 1 + @as(usize, if (pos == o) 2 else 0)));
        }
    }

    pub fn run(self: *Case) !void {
        const items = self.rows * 4;
        const blocks = (items + 7) / 8 - @intFromBool(self.control and !self.first());
        const rounds = if (self.first()) !self.control else false;
        const h = if (self.pending()) self.h_out else self.h_in;
        if (self.pending()) try common.copy(&self.rig, self.h_out, self.h_in, items * 2048 * 4);
        try common.launch(&self.rig, self.f, blocks, 1, 256, .{ h, self.x_in, self.coeff_in, @as(u8, @intFromBool(rounds)), self.scale_in, self.inv_out, self.proj_out, @as(i32, @intCast(items)), self.weight_in, self.coef_out });
    }

    /// residual.inject (when one is pending) and then expert.normalize_warp, on copies of the same inputs.
    pub fn replaced(self: *Case) ![]const u8 {
        const items = self.rows * 4;
        var h = self.h_in;
        if (self.pending()) {
            try common.copy(&self.rig, self.base_h, self.h_in, items * 2048 * 4);
            try common.launch(&self.rig, self.inject, self.rows * 32, 1, 256, .{ self.base_h, self.x_in, self.coeff_in, @as(u8, @intFromBool(self.first())) });
            h = self.base_h;
        }
        try common.launch(&self.rig, self.warp, (items + 7) / 8, 1, 256, .{ h, self.scale_in, self.base_inv, self.base_proj, @as(i32, @intCast(items)) });
        const parts = [_]struct { u64, usize }{ .{ self.base_inv, items * 4 }, .{ self.base_h, if (self.pending()) items * 2048 * 4 else 0 }, .{ self.base_proj, items * 2048 * 2 } };
        const out = try self.arena.allocator().alloc(u8, parts[0][1] + parts[1][1] + parts[2][1]);
        var at: usize = 0;
        for (parts) |p| if (p[1] > 0) {
            @memcpy(out[at..][0..p[1]], try self.rig.bytes(p[0], p[1]));
            at += p[1];
        };
        return out;
    }

    /// A stream value after the inject, with the kernel's FP32 product, BF16 roundings and FP32 sum.
    fn after(self: *const Case, i: usize) f32 {
        if (!self.pending()) return self.h[i];
        var add: f32 = self.x[(i / 8192) * 2048 + i % 2048] * c.fromBf16(self.coeff[i / 2048]);
        if (!self.wide()) add = @floatCast(bf(add));
        const s = self.h[i] + add;
        return if (self.first()) @floatCast(bf(s)) else s;
    }

    fn inverse(self: *const Case, item: usize, acc: c.Accum, order: g.Order) f64 {
        var terms: [2048]f64 = undefined;
        for (&terms, 0..) |*t, j| {
            const v: f64 = self.after(item * 2048 + j);
            t.* = v * v;
        }
        return 1 / @sqrt(sum(acc, order, &terms) / 2048 + 1e-6);
    }

    /// Projections as float64 rounds them (gate 4's are exact); gates 1 and 3 use the kernel's own.
    fn projections(self: *Case) ![]f64 {
        const p = try self.arena.allocator().alloc(f64, self.rows * 8192);
        for (0..self.rows * 4) |item| {
            const inv = self.inverse(item, .none, .sequential);
            for (item * 2048..(item + 1) * 2048) |i| p[i] = bf(self.after(i) * inv * (1 + @as(f64, c.fromBf16(self.scale[i % 8192]))));
        }
        return p;
    }

    fn coefficient(self: *const Case, p: []const f64, row: usize, o: usize, acc: c.Accum, order: g.Order) f64 {
        var terms: [8192]f64 = undefined;
        for (&terms, 0..) |*t, pos| t.* = p[row * 8192 + pos] * c.fromBf16(self.weight[o * 8192 + pos]);
        return sum(acc, order, &terms);
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (!self.fast()) {
            for (want, 0..) |*w, item| w.* = self.inverse(item, .none, .sequential);
            @memset(mag, 0);
            return;
        }
        const p = try self.projections();
        for (want, mag, 0..) |*w, *m, i| {
            w.* = self.coefficient(p, i / 4, i % 4, .none, .sequential);
            m.* = 0;
            for (0..8192) |pos| m.* += @abs(p[i / 4 * 8192 + pos] * c.fromBf16(self.weight[i % 4 * 8192 + pos]));
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (!self.fast()) {
            for (out, 0..) |*v, item| v.* = self.inverse(item, acc, order);
            return;
        }
        const p = try self.projections();
        for (out, 0..) |*v, i| v.* = bf(self.coefficient(p, i / 4, i % 4, acc, order));
    }

    /// Gate 1 for every tier, and gate 3 for the fast tier (the exact tier's gate 3 compares the replaced bytes).
    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        const items = self.rows * 4;
        const out = try self.rig.outputBytes();
        const coefs = out[0..if (self.fast()) items * 2 else 0];
        const rest = out[coefs.len..];
        const proj = rest[items * 4 + (if (self.pending()) items * 8192 else 0) ..];
        if (gate == .nonfinite) return self.classes(coefs, rest, proj);
        if (!std.mem.eql(u8, rest, try self.replaced())) return "streams, inverse RMS or projections differ from inject then normalize_warp";
        return self.coefficients(coefs, proj);
    }

    fn classes(self: *Case, coefs: []const u8, rest: []const u8, proj: []const u8) ?[]const u8 {
        for (0..self.rows * 4) |item| {
            const inv = self.inverse(item, .none, .sequential);
            if (c.classOf(inv) != c.classOf(c.read(.f32, rest, item))) return "inverse RMS class differs from float64";
            for (item * 2048..(item + 1) * 2048) |i| {
                const v: f64 = self.after(i);
                if (self.pending() and c.classOf(v) != c.classOf(c.read(.f32, rest[self.rows * 16 ..], i))) return "stream class differs from float64";
                if (c.classOf(v * inv * (1 + @as(f64, c.fromBf16(self.scale[i % 8192])))) != c.classOf(c.read(.bf16, proj, i))) return "projection class differs from float64";
            }
        }
        for (0..coefs.len / 2) |i| {
            var w: f64 = 0;
            for (0..8192) |pos| w += c.read(.bf16, proj, i / 4 * 8192 + pos) * c.fromBf16(self.weight[i % 4 * 8192 + pos]);
            if (c.classOf(w) != c.classOf(c.read(.bf16, coefs, i))) return "inject coefficient class differs from float64";
        }
        return null;
    }

    /// Each coefficient from the kernel's BF16 projections: bit-equal to the stated FP32 order, within float64's bound.
    fn coefficients(self: *Case, coefs: []const u8, proj: []const u8) ?[]const u8 {
        const shape: c.Shape = .{ .rows = self.rows, .n = 8192, .k = 2048 };
        for (0..self.rows * 4) |i| {
            const row = i / 4;
            const o = i % 4;
            var parts: [4]f32 = undefined;
            var want: f64 = 0;
            var mag: f64 = 0;
            for (&parts, 0..) |*part, s| {
                var lanes: [32]f32 = undefined;
                for (&lanes, 0..) |*d, t| {
                    var acc: f32 = 0;
                    for (0..16) |step| for (0..4) |q| {
                        const pos = s * 2048 + t * 4 + step * 128 + q;
                        const p: f32 = @floatCast(c.read(.bf16, proj, row * 8192 + pos));
                        const w = c.fromBf16(self.weight[o * 8192 + pos]);
                        acc = @mulAdd(f32, p, w, acc);
                        want += @as(f64, p) * w;
                        mag += @abs(@as(f64, p) * w);
                    };
                    d.* = acc;
                }
                var k: usize = 16;
                while (k > 0) : (k /= 2) for (0..k) |t| {
                    lanes[t] += lanes[t + k];
                };
                part.* = lanes[0];
            }
            const got = std.mem.readInt(u16, coefs[2 * i ..][0..2], .little);
            if (got != c.toBf16(((parts[0] + parts[1]) + parts[2]) + parts[3])) return "inject coefficient differs from the stated FP32 order";
            if (!(@abs(c.fromBf16(got) - want) <= c.bound(self.spec(), shape, want, mag))) return "inject coefficient leaves its float64 bound";
        }
        return null;
    }
};
