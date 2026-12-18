//! Clef-2's inject folded into the next mix's norm: residual.inject then normalize_warp's bits.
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

fn label(comptime which: Case.Which) []const u8 {
    return switch (which) {
        .bf16 => "clef_cuda expert.inject_normalize_bf16",
        .bf16_first => "clef_cuda expert.inject_normalize_bf16 first",
        .f32 => "clef_cuda expert.inject_normalize_f32",
    };
}

pub const Case = struct {
    pub const Which = enum { bf16, bf16_first, f32 };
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
    h_in: u64 = 0,
    x_in: u64 = 0,
    coeff_in: u64 = 0,
    scale_in: u64 = 0,
    inv_out: u64 = 0,
    h_out: u64 = 0,
    proj_out: u64 = 0,
    base_h: u64 = 0,
    base_inv: u64 = 0,
    base_proj: u64 = 0,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const r = contract.registry;
        const f32_x = which == .f32;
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

    fn wide(self: *const Case) bool {
        return self.which == .f32;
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
            .depth = normDepth,
            .ops = 5,
            .out = .f32,
            .in_place = true,
            .replaces = "residual.inject then expert.normalize_warp",
            // A block normalizes two rows; the engine folds an inject only from four rows.
            .tiles = .{ .{ .size = 2, .min = 4 }, .{}, .{} },
            .served = served,
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    /// Gate 4 reads the first output: the inverse RMS of each (row, stream).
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
        for (self.h) |*v| v.* = 4 * rng.float(f32) - 2;
        // The first inject's streams come from the embedding: BF16 values.
        if (self.first()) for (self.h) |*v| {
            v.* = @floatCast(bf(v.*));
        };
        for (self.x) |*v| v.* = 4 * rng.float(f32) - 2;
        for (self.coeff) |*v| v.* = c.toBf16(2 * rng.float(f32));
        for (self.scale) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
        if (fill == .stress) self.stress();
        if (fill == .nonfinite) {
            self.h[0] = std.math.nan(f32);
            self.h[2048] = std.math.inf(f32);
            self.h[4096] = -std.math.inf(f32);
            self.h[6144] = std.math.inf(f32);
            self.h[6145] = -std.math.inf(f32);
            self.x[2048 + 7] = std.math.nan(f32);
            self.coeff[2 * 4 + 1] = 0x7f80;
        }
        self.h_in = try self.rig.input(std.mem.sliceAsBytes(self.h));
        if (self.wide()) self.x_in = try self.rig.input(std.mem.sliceAsBytes(self.x)) else {
            const bits = try a.alloc(u16, self.x.len);
            for (bits, self.x) |*b, *v| {
                b.* = c.toBf16(v.*);
                v.* = c.fromBf16(b.*);
            }
            self.x_in = try self.rig.input(std.mem.sliceAsBytes(bits));
        }
        self.coeff_in = try self.rig.input(std.mem.sliceAsBytes(self.coeff));
        self.scale_in = try self.rig.input(std.mem.sliceAsBytes(self.scale));
        // Outputs in this order: the inverse RMS, the streams, the projections.
        self.inv_out = try self.rig.output(n * 4 * 4);
        self.h_out = try self.rig.output(n * 8192 * 4);
        self.proj_out = try self.rig.output(n * 8192 * 2);
        self.base_h = try self.rig.scratch(n * 8192 * 4);
        self.base_inv = try self.rig.scratch(n * 4 * 4);
        self.base_proj = try self.rig.scratch(n * 8192 * 2);
        return true;
    }

    /// Gate 4: exact integer sums. The streams become 247 or 1 (squares summing to 63,056).
    fn stress(self: *Case) void {
        @memset(self.x, 1);
        for (self.h, 0..) |*v, i| v.* = if (i % 2048 == 0) 246 else 0;
        for (self.coeff) |*v| v.* = c.toBf16(1);
    }

    pub fn run(self: *Case) !void {
        const items = self.rows * 4;
        const blocks = (items + 7) / 8 - @intFromBool(self.control and !self.first());
        const rounds = if (self.first()) !self.control else false;
        try common.copy(&self.rig, self.h_out, self.h_in, items * 2048 * 4);
        try common.launch(&self.rig, self.f, blocks, 1, 256, .{ self.h_out, self.x_in, self.coeff_in, @as(u8, @intFromBool(rounds)), self.scale_in, self.inv_out, self.proj_out, @as(i32, @intCast(items)) });
    }

    /// residual.inject and then expert.normalize_warp, on copies of the same inputs.
    pub fn replaced(self: *Case) ![]const u8 {
        const items = self.rows * 4;
        try common.copy(&self.rig, self.base_h, self.h_in, items * 2048 * 4);
        try common.launch(&self.rig, self.inject, self.rows * 32, 1, 256, .{ self.base_h, self.x_in, self.coeff_in, @as(u8, @intFromBool(self.first())) });
        try common.launch(&self.rig, self.warp, (items + 7) / 8, 1, 256, .{ self.base_h, self.scale_in, self.base_inv, self.base_proj, @as(i32, @intCast(items)) });
        const parts = [_]struct { u64, usize }{ .{ self.base_inv, items * 4 }, .{ self.base_h, items * 2048 * 4 }, .{ self.base_proj, items * 2048 * 2 } };
        const out = try self.arena.allocator().alloc(u8, parts[0][1] + parts[1][1] + parts[2][1]);
        var at: usize = 0;
        for (parts) |p| {
            @memcpy(out[at..][0..p[1]], try self.rig.bytes(p[0], p[1]));
            at += p[1];
        }
        return out;
    }

    /// A stream value after the inject, with the kernel's FP32 product, BF16 roundings and FP32 sum.
    fn after(self: *const Case, i: usize) f32 {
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

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        for (want, 0..) |*w, item| w.* = self.inverse(item, .none, .sequential);
        @memset(mag, 0);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (out, 0..) |*v, item| v.* = self.inverse(item, acc, order);
    }

    /// Gate 1: every stream, inverse RMS and projection in float64's class (gate 3 compares the replaced bytes).
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        const streams = out[self.rows * 16 ..];
        const proj = streams[self.rows * 4 * 8192 ..];
        for (0..self.rows * 4) |item| {
            const inv = self.inverse(item, .none, .sequential);
            if (c.classOf(inv) != c.classOf(c.read(.f32, out, item))) return "inverse RMS class differs from float64";
            for (item * 2048..(item + 1) * 2048) |i| {
                const v: f64 = self.after(i);
                if (c.classOf(v) != c.classOf(c.read(.f32, streams, i))) return "stream class differs from float64";
                if (c.classOf(v * inv * (1 + @as(f64, c.fromBf16(self.scale[i % 8192])))) != c.classOf(c.read(.bf16, proj, i))) return "projection class differs from float64";
            }
        }
        return null;
    }
};
