//! tf_nd_add_rms: h = bf16(h + y) in place, x = bf16(w * bf16(h * inv_rms)), every row or a listed row's.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const rows_ = contract.rows;
const common = @import("contract_nemotron_decision_common.zig");

const D = common.hidden;

/// A thread's 16 strided squares, the warp's 5 butterflies and the 8 warps in order.
fn depth(_: c.Shape) usize {
    return 16 + 5 + 8;
}

/// Rows a pass normalizes: one, a short read, a tile and a long read.
const served = [_]c.Shape{
    .{ .rows = 1, .n = D, .k = D },
    .{ .rows = 7, .n = D, .k = D },
    .{ .rows = 64, .n = D, .k = D },
    .{ .rows = 600, .n = D, .k = D },
};

pub const Case = struct {
    /// first: layer 0 (no y); add: h += y; rows: the final norm, h += y and x packed for the listed readout rows.
    pub const Which = enum { first, add, rows };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    k: *const common.nd.Kernels,
    which: Which,
    control: bool,
    r: usize = 0,
    hr: usize = 0,
    h: []u16 = &.{},
    y: []u16 = &.{},
    w: []u16 = &.{},
    list: []i32 = &.{},
    dev: struct { h: u64 = 0, y: u64 = 0, w: u64 = 0, list: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, k: *const common.nd.Kernels, which: Which, control: bool) !Case {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .k = k, .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline else => |w| if (self.control) "control nemotron_decision tf_nd_add_rms " ++ @tagName(w) ++ " omits the last row" else "nemotron_decision tf_nd_add_rms " ++ @tagName(w),
        };
        return .{
            .name = name,
            .accum = .f32,
            .depth = depth,
            .ops = 4,
            .out = .bf16,
            .in_place = self.which != .first,
            .tiles = .{ .{ .size = 1 }, .{}, .{} },
            .served = &served,
            .sums = .{ .bf16 = 2, .why = "squares cannot cancel: a bf16 sum of 4,096 of them misses by about 3x, and an fp16 one overflows" },
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    fn adds(self: *const Case) bool {
        return self.which != .first;
    }

    pub fn count(self: *Case) usize {
        return (if (self.adds()) self.hr * D else 0) + self.r * D;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != D or shape.k != D) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.r = shape.rows;
        self.hr = if (self.which == .rows) 2 * self.r + 3 else self.r;
        self.h = try a.alloc(u16, self.hr * D);
        self.y = try a.alloc(u16, if (self.adds()) self.hr * D else 0);
        self.w = try a.alloc(u16, D);
        for (self.w) |*v| v.* = c.toBf16(0.5 + rng.float(f32));
        for (self.h, 0..) |*v, i| v.* = c.toBf16((rng.float(f32) * 2 - 1) * (if (i % 64 == 7) @as(f32, 20) else 1));
        for (self.y) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        self.list = try a.alloc(i32, if (self.which == .rows) self.r else 0);
        for (self.list, 0..) |*v, i| v.* = @intCast(2 * i + 1 + @intFromBool(i % 3 == 0));
        switch (fill) {
            .random => {},
            .nonfinite => {
                // NaN, +inf and -inf in one row each, both infinities in a fourth, and a NaN y (the sum's)
                const at = [_][2]usize{ .{ 0, D / 3 }, .{ 1, D / 2 }, .{ 2, D - 1 }, .{ 3, 0 }, .{ 3, D - 1 } };
                const put = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), std.math.inf(f32), -std.math.inf(f32) };
                for (at, put) |p, v| if (p[0] < self.r) {
                    const hrow = if (self.which == .rows) @as(usize, @intCast(self.list[p[0]])) else p[0];
                    self.h[hrow * D + p[1]] = c.toBf16(v);
                };
                if (self.adds() and self.r > 4) self.y[(if (self.which == .rows) @as(usize, @intCast(self.list[4])) else 4) * D + 9] = c.toBf16(std.math.nan(f32));
            },
            .stress => {
                // integers whose squares sum exactly in fp32 in any order, past fp16's range, with y zero
                for (0..self.hr) |hrow| for (0..D) |i| {
                    const v: f32 = if (i < D / 2) @as(f32, @floatFromInt(1 + rng.uintLessThan(u32, 64))) - 32 else @as(f32, @floatFromInt(rng.uintLessThan(u32, 65))) - 32;
                    self.h[hrow * D + i] = c.toBf16(v);
                };
                @memset(self.y, 0);
            },
        }
        self.dev = .{};
        self.dev.h = try self.rig.input(std.mem.sliceAsBytes(self.h));
        if (self.adds()) self.dev.y = try self.rig.input(std.mem.sliceAsBytes(self.y));
        self.dev.w = try self.rig.input(std.mem.sliceAsBytes(self.w));
        if (self.which == .rows) self.dev.list = try self.rig.input(std.mem.sliceAsBytes(self.list));
        self.dev.out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *Case) !void {
        const n = self.r - @intFromBool(self.control);
        if (self.adds()) {
            try common.copy(&self.rig, self.dev.out, self.dev.h, self.hr * D * 2);
            const x = self.dev.out + self.hr * D * 2;
            try self.k.addRms(self.rig.s, self.dev.out, self.dev.y, self.dev.w, x, if (self.which == .rows) self.dev.list else null, n, D, common.eps);
        } else try self.k.addRms(self.rig.s, self.dev.h, null, self.dev.w, self.dev.out, null, n, D, common.eps);
        try self.rig.s.synchronize();
    }

    fn source(self: *const Case, b: usize) usize {
        return if (self.which == .rows) @intCast(self.list[b]) else b;
    }

    /// The sum's row after h += y, as the kernel holds it (bf16 values).
    fn row(self: *const Case, b: usize, out: []f32) void {
        const at = self.source(b) * D;
        for (out, 0..) |*x, i| x.* = if (self.adds()) common.rbf(common.val(self.h[at + i]) + common.val(self.y[at + i])) else common.val(self.h[at + i]);
    }

    /// x from row values and an fp32 inverse rms, at the kernel's two bf16 points.
    fn norm(self: *const Case, x: []const f32, inv: f32, out: []u16) void {
        for (out, x, self.w) |*o, v, w| o.* = c.toBf16(common.val(w) * common.rbf(v * inv));
    }

    /// The kernel's steps on the host: h's sums, the strided per-thread squares, block_sum and rms_scale.
    fn emulate(self: *const Case, out: []u16) void {
        var x: [D]f32 = undefined;
        const xs = out[if (self.adds()) self.hr * D else 0..];
        if (self.adds()) {
            @memcpy(out[0 .. self.hr * D], self.h);
            for (0..self.r) |b| {
                self.row(b, &x);
                for (out[self.source(b) * D ..][0..D], x) |*o, v| o.* = c.toBf16(v);
            }
        }
        for (0..self.r) |b| {
            self.row(b, &x);
            var acc: [common.threads]f32 = @splat(0);
            for (&acc, 0..) |*s, t| {
                var i = t;
                while (i < D) : (i += common.threads) s.* += x[i] * x[i];
            }
            self.norm(&x, common.rmsScale(common.blockSum(&acc), D, common.eps), xs[b * D ..][0..D]);
        }
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const want = try self.arena.allocator().alloc(u16, self.count());
        self.emulate(want);
        const S = struct {
            var msg: [200]u8 = undefined;
        };
        return common.same(try self.rig.outputBytes(), std.mem.sliceAsBytes(want), .bf16, &S.msg);
    }

    /// Gate 4: the squares summed in float64 (or `acc`), the steps after the sum at the kernel's fp32 points.
    fn outputs(self: *Case, acc: ?c.Accum, order: g.Order, out: []f64, mag: ?[]f64) !void {
        const a = self.arena.allocator();
        var x: [D]f32 = undefined;
        const t = try a.alloc(f64, D);
        const bits = try a.alloc(u16, D);
        const base = if (self.adds()) self.hr * D else 0;
        if (self.adds()) for (0..self.hr * D) |i| {
            out[i] = common.val(self.h[i]);
        };
        for (0..self.r) |b| {
            self.row(b, &x);
            if (self.adds()) for (0..D) |i| {
                out[self.source(b) * D + i] = x[i];
            };
            var ss: f64 = 0;
            for (t, x) |*q, v| q.* = @as(f64, v) * v;
            if (acc) |ac| {
                ss = rows_.sumIn(ac, order, t);
            } else {
                for (t) |q| ss += q;
            }
            self.norm(&x, common.rmsScale(@floatCast(ss), D, common.eps), bits);
            for (out[base + b * D ..][0..D], bits) |*o, v| o.* = common.val(v);
        }
        if (mag) |m| @memset(m, 0);
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        return self.outputs(null, .sequential, want, mag);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(acc, order, out, null);
    }
};
