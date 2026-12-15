//! The Clef-2 lexical stream norms, signed-root gate and four-tap dilated convolution.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_clef_common.zig");

const width = 2048;
const wide = 4 * width;
fn shapes(comptime k: usize) []const c.Shape {
    return &.{
        .{ .rows = 5, .n = wide, .k = k },
        .{ .rows = 7, .n = wide, .k = k },
        .{ .rows = 9, .n = wide, .k = k },
        .{ .rows = 10, .n = wide, .k = k },
        .{ .rows = 11, .n = wide, .k = k },
        .{ .rows = 8192, .n = wide, .k = k },
    };
}

fn depth(s: c.Shape) usize {
    return if (s.k == 4) 5 else 16 + 3 + 5;
}

fn sum(terms: []const f64, acc: c.Accum, order: g.Order) f64 {
    if (acc != .none) return contract.rows.sumIn(acc, order, terms);
    var total: f64 = 0;
    for (terms) |v| total += v;
    return total;
}

pub const Case = struct {
    pub const Which = enum { norm_bf16, norm_f32, gate, conv };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    which: Which,
    control: bool,
    f: cuda.Function,
    shape: c.Shape = undefined,
    x: []f32 = &.{},
    weight: []u16 = &.{},
    value: []u16 = &.{},
    initial: []f32 = &.{},
    input: u64 = 0,
    w: u64 = 0,
    v: u64 = 0,
    out: u64 = 0,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const symbol = switch (which) {
            inline else => |op| contract.registry.clefSymbol("ple." ++ @tagName(op)),
        };
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .which = which, .control = control, .f = try module.function(symbol) };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn norm(self: *const Case) bool {
        return self.which == .norm_bf16 or self.which == .norm_f32;
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline .norm_bf16, .norm_f32 => |op| if (self.control) "control clef_cuda ple." ++ @tagName(op) ++ " ignores gamma" else "clef_cuda ple." ++ @tagName(op),
            .gate => if (self.control) "control clef_cuda ple.gate uses the key twice" else "clef_cuda ple.gate",
            .conv => if (self.control) "control clef_cuda ple.conv skips the final channel tile" else "clef_cuda ple.conv",
        };
        return .{
            .name = name,
            .accum = .f32,
            .depth = depth,
            .ops = if (self.which == .gate) 16 else 6,
            .out = if (self.norm()) .bf16 else .f32,
            .nan = if (self.which == .gate) .{ .stated = "fmax maps a NaN dot magnitude to the finite floor and the value row propagates nonfinite inputs" } else .propagate,
            .in_place = self.which == .conv,
            .tiles = .{ .{ .size = if (self.which == .conv) 3 else 1 }, .{}, .{} },
            .served = if (self.which == .conv) shapes(4) else shapes(width),
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * wide;
    }

    fn stress(self: *Case) void {
        switch (self.which) {
            .norm_bf16, .norm_f32 => {
                // Each 560128 square sum is exact in FP32. All three BF16 trees change a stored output.
                for (self.x, 0..) |*x, i| x.* = @floatFromInt(15 + (i * 7) % 4);
                @memset(self.weight, 0);
            },
            .gate => {
                // The 8-unit excess survives cancellation only in FP32.
                for (self.x, 0..) |*x, i| x.* = if (i % width == 0) 1032 else if (i % width < width / 2) 1024 else -1024;
                @memset(self.weight, c.toBf16(1));
                @memset(self.value, c.toBf16(1));
            },
            .conv => {
                // Token three computes 129*129 - 130*128 = 1. A narrow first accumulation loses the unit.
                for (self.x, 0..) |*x, i| x.* = if (i / wide == 0) 129 else -130;
                for (self.weight, 0..) |*w, i| w.* = c.toBf16(if (i % 4 == 2) 129 else 128);
                @memset(self.initial, 0);
            },
        }
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8192 or shape.n != wide or shape.k != self.spec().served[0].k) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        self.shape = shape;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.x = try a.alloc(f32, self.count());
        const weights = switch (self.which) {
            .gate => self.count(),
            .conv => wide * 4,
            else => wide,
        };
        self.weight = try a.alloc(u16, weights);
        // Dyadic gate and convolution operands keep their FP32 dot products exact across reduction orders.
        for (self.x) |*x| x.* = switch (self.which) {
            .gate, .conv => @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -4, 4))) / 4,
            else => rng.float(f32) * 2 - 1,
        };
        for (self.weight) |*w| w.* = c.toBf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -4, 4))) / 8);
        if (self.which == .gate) {
            self.value = try a.alloc(u16, shape.rows * width);
            for (self.value) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        }
        if (self.which == .conv) {
            self.initial = try a.alloc(f32, self.count());
            for (self.initial) |*x| x.* = rng.float(f32) * 2 - 1;
        }
        if (fill == .stress) self.stress();
        if (fill == .nonfinite) {
            self.x[0] = std.math.nan(f32);
            self.x[width] = std.math.inf(f32);
            self.x[2 * width] = -std.math.inf(f32);
            self.x[3 * width] = std.math.inf(f32);
            self.x[3 * width + 1] = -std.math.inf(f32);
            if (self.which == .gate) {
                for ([_]usize{ 0, width, 2 * width, 3 * width, 3 * width + 1 }) |i| self.weight[i] = c.toBf16(1);
                self.value[width] = c.toBf16(std.math.nan(f32));
                self.value[width + 1] = c.toBf16(std.math.inf(f32));
                self.value[width + 2] = c.toBf16(-std.math.inf(f32));
            }
        }
        if (self.which == .norm_f32) {
            self.input = try self.rig.input(std.mem.sliceAsBytes(self.x));
        } else {
            const bits = try a.alloc(u16, self.x.len);
            for (bits, self.x) |*b, *x| {
                b.* = c.toBf16(x.*);
                x.* = c.fromBf16(b.*);
            }
            self.input = try self.rig.input(std.mem.sliceAsBytes(bits));
        }
        self.w = if (self.control and self.norm()) try self.rig.scratch(weights * 2) else try self.rig.input(std.mem.sliceAsBytes(self.weight));
        if (self.which == .gate) self.v = try self.rig.input(std.mem.sliceAsBytes(self.value));
        if (self.which == .conv) self.v = try self.rig.input(std.mem.sliceAsBytes(self.initial));
        self.out = try self.rig.output(self.count() * c.size(self.spec().out));
        return true;
    }

    pub fn run(self: *Case) !void {
        const rows = self.shape.rows;
        switch (self.which) {
            .norm_bf16, .norm_f32 => try common.launch(&self.rig, self.f, rows * 4, 1, 32, .{ self.input, self.w, self.out }),
            .gate => try common.launch(&self.rig, self.f, rows * 4, 1, 32, .{ self.input, if (self.control) self.input else self.w, self.v, self.out }),
            .conv => {
                try common.copy(&self.rig, self.out, self.v, self.count() * 4);
                try common.launch(&self.rig, self.f, if (self.control) 31 else 32, rows, 256, .{ self.input, self.w, self.out });
            },
        }
    }

    fn convolution(self: *Case, i: usize, acc: c.Accum, order: g.Order) f64 {
        var terms: [4]f64 = @splat(0);
        for (&terms, 0..) |*term, j| {
            const lag = (3 - j) * 3 * wide;
            if (i >= lag) term.* = @as(f64, self.x[i - lag]) * c.fromBf16(self.weight[(i % wide) * 4 + j]);
        }
        const z = common.bf(sum(&terms, acc, order));
        const gated = common.bf(z / (1 + @exp(-z)));
        return common.narrow(@as(f64, self.initial[i]) + gated, acc);
    }

    fn row(self: *Case, r: usize, acc: c.Accum, order: g.Order, out: []f64) void {
        const start = r * width;
        if (self.which == .conv) {
            for (out, 0..) |*v, j| v.* = self.convolution(start + j, acc, order);
            return;
        }
        var terms: [width]f64 = undefined;
        for (&terms, 0..) |*t, j| {
            const x: f64 = self.x[start + j];
            t.* = if (self.norm()) x * x else common.bf(x * c.fromBf16(self.weight[start + j]));
        }
        const total = sum(&terms, acc, order);
        if (self.norm()) {
            const inv = 1 / @sqrt(total / width + 1e-6);
            for (out, 0..) |*v, j| v.* = self.x[start + j] * inv * (1 + @as(f64, c.fromBf16(self.weight[start % wide + j])));
        } else {
            const score = total / @sqrt(@as(f64, width));
            const arg = if (score == 0) 0 else std.math.copysign(@sqrt(@max(@abs(score), 1e-6)), score);
            const scale = 1 / (1 + @exp(-arg));
            for (out, 0..) |*v, j| v.* = scale * c.fromBf16(self.value[r / 4 * width + j]);
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows * 4) |r| self.row(r, .none, .sequential, want[r * width ..][0..width]);
        for (want, mag) |*v, *m| {
            m.* = @abs(v.*);
            if (self.norm()) {
                // An exact integer sum leaves only the final FP32 scale operations before BF16 storage.
                if (common.bf(v.* * (1 - 6 * 0x1p-24)) != common.bf(v.* * (1 + 6 * 0x1p-24))) return error.AmbiguousNormWitness;
                v.* = common.bf(v.*);
            }
        }
    }

    pub fn bounds(self: *Case, _: []const f64, _: []const f64, allow: []f64) !void {
        if (self.norm()) @memset(allow, 0x1p-133);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (0..self.shape.rows * 4) |r| self.row(r, acc, order, out[r * width ..][0..width]);
        if (self.norm()) for (out) |*v| {
            v.* = common.bf(v.*);
        };
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        const s = self.spec();
        var want: [width]f64 = undefined;
        for (0..self.shape.rows * 4) |r| {
            self.row(r, .none, .sequential, &want);
            for (want, 0..) |w, j| {
                const got = c.read(s.out, out, r * width + j);
                if (gate == .nonfinite) {
                    if (c.classOf(got) != c.classOf(w)) return "lexical output differs in nonfinite class";
                } else if (!(@abs(got - w) <= c.bound(s, self.shape, w, @abs(w)))) return "lexical output exceeds its float64 bound";
            }
        }
        return null;
    }
};
