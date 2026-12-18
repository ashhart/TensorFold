//! tf_nd_silu_mul (bf16(bf16(silu(gate)) * up)) and tf_nd_readout (a readout row's bf16 logit for each candidate).
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const rows_ = contract.rows;
const common = @import("contract_nemotron_decision_common.zig");

const D = common.hidden;
const F = common.ffn;
const T = common.threads;
/// Readout rows and head rows the candidates index.
const x_rows = 40;
const e_rows = 300;

fn one(_: c.Shape) usize {
    return 1;
}

/// A thread's 16 strided fmas, the warp's 5 butterflies and the 8 warps in order.
fn dotDepth(s: c.Shape) usize {
    return (s.k + T - 1) / T + 5 + 8;
}

const silu_served = [_]c.Shape{ .{ .rows = 1, .n = F, .k = 1 }, .{ .rows = 7, .n = F, .k = 1 }, .{ .rows = 64, .n = F, .k = 1 }, .{ .rows = 600, .n = F, .k = 1 } };
/// Candidates a pass reads out (rows): one question's few, and a request's many.
const readout_served = [_]c.Shape{ .{ .rows = 1, .n = 1, .k = D }, .{ .rows = 3, .n = 1, .k = D }, .{ .rows = 150, .n = 1, .k = D }, .{ .rows = 1000, .n = 1, .k = D } };

pub const Case = struct {
    pub const Which = enum { silu_mul, readout };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    k: *const common.nd.Kernels,
    which: Which,
    control: bool,
    r: usize = 0,
    x: []u16 = &.{},
    e: []u16 = &.{},
    cand: []i32 = &.{},
    row: []i32 = &.{},
    dev: [4]u64 = @splat(0),
    out: u64 = 0,
    msg: [200]u8 = undefined,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, k: *const common.nd.Kernels, which: Which, control: bool) !Case {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .k = k, .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn spec(self: *const Case) c.Spec {
        return switch (self.which) {
            .silu_mul => .{
                .name = if (self.control) "control nemotron_decision tf_nd_silu_mul omits the last row" else "nemotron_decision tf_nd_silu_mul",
                .accum = .none,
                .depth = one,
                .out = .bf16,
                .tiles = .{ .{ .size = 1 }, .{}, .{} },
                .served = &silu_served,
            },
            .readout => .{
                .name = if (self.control) "control nemotron_decision tf_nd_readout omits the last candidate" else "nemotron_decision tf_nd_readout",
                .accum = .f32,
                .depth = dotDepth,
                .out = .f32,
                .store = .bf16,
                .tiles = .{ .{ .size = 1 }, .{}, .{} },
                .served = &readout_served,
            },
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return if (self.which == .silu_mul) self.r * F else self.r;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0) return false;
        if (self.which == .silu_mul and shape.n != F) return false;
        if (self.which == .readout and shape.k != D) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.r = shape.rows;
        const b = common.gm.f32ToBf16;
        const nan = std.math.nan(f32);
        const inf = std.math.inf(f32);
        if (self.which == .silu_mul) {
            self.x = try a.alloc(u16, self.r * 2 * F);
            for (self.x) |*v| v.* = b(rng.float(f32) * 16 - 8);
            if (fill == .nonfinite) {
                // gate NaN, +inf and -inf (silu(-inf) is NaN), and the same in up, rows 0 to 3
                const at = [_][2]usize{ .{ 0, 5 }, .{ 1, 6 }, .{ 2, 7 }, .{ 3, F + 8 }, .{ 3, F + 9 }, .{ 0, F + 10 } };
                const put = [_]f32{ nan, inf, -inf, inf, -inf, nan };
                for (at, put) |p, v| if (p[0] < self.r) {
                    self.x[p[0] * 2 * F + p[1]] = b(v);
                };
            }
            self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.x));
            self.out = try self.rig.output(self.count() * 2);
            return true;
        }
        self.x = try a.alloc(u16, x_rows * D);
        self.e = try a.alloc(u16, e_rows * D);
        for (self.x) |*v| v.* = b(rng.float(f32) * 6 - 3);
        for (self.e) |*v| v.* = b((rng.float(f32) * 2 - 1) * 0.05);
        self.cand = try a.alloc(i32, self.r);
        self.row = try a.alloc(i32, self.r);
        for (self.cand, self.row) |*cv, *rv| {
            cv.* = @intCast(rng.uintLessThan(u32, e_rows));
            rv.* = @intCast(rng.uintLessThan(u32, x_rows));
        }
        switch (fill) {
            .random => {},
            .nonfinite => {
                // candidate 0's row holds NaN, 1's +inf, 2's -inf, 3's both (NaN); the head rows of 4 hold +inf
                const put = [_]f32{ nan, inf, -inf, inf };
                for (put, 0..) |v, j| if (j < self.r) {
                    const rr: usize = @intCast(j);
                    self.row[j] = @intCast(rr);
                    self.x[rr * D + 17 * j + 3] = b(v);
                };
                if (self.r > 3) self.x[3 * D + 100] = b(-inf);
                if (self.r > 4) {
                    self.cand[4] = 7;
                    self.row[4] = 4;
                    self.e[7 * D + 11] = b(inf);
                }
            },
            .stress => {
                // integer dots exact in fp32 in any order, past fp16's range: halves that cancel but for eight terms
                const h = D / 2;
                for (0..x_rows) |rr| for (0..h) |i| {
                    const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 255));
                    self.x[rr * D + i] = b(v);
                    self.x[rr * D + h + i] = b(v + @as(f32, if (i < 8) 1 else 0));
                };
                for (0..e_rows) |rr| for (0..h) |i| {
                    const w: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 15));
                    self.e[rr * D + i] = b(w);
                    self.e[rr * D + h + i] = b(-w);
                };
            },
        }
        for ([_][]const u8{ std.mem.sliceAsBytes(self.x), std.mem.sliceAsBytes(self.e), std.mem.sliceAsBytes(self.cand), std.mem.sliceAsBytes(self.row) }, &self.dev) |bytes, *p| p.* = try self.rig.input(bytes);
        self.out = try self.rig.output(self.r * 4);
        return true;
    }

    pub fn run(self: *Case) !void {
        const n = self.r - @intFromBool(self.control);
        switch (self.which) {
            .silu_mul => try self.k.siluMul(self.rig.s, self.dev[0], self.out, n, F),
            .readout => try self.k.readout(self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.out, n, D),
        }
        try self.rig.s.synchronize();
    }

    fn term(self: *const Case, j: usize, i: usize) [2]f32 {
        const xr: usize = @intCast(self.row[j]);
        const er: usize = @intCast(self.cand[j]);
        return .{ common.val(self.x[xr * D + i]), common.val(self.e[er * D + i]) };
    }

    /// The kernel's steps on the host.
    fn emulate(self: *const Case, out: []u8) void {
        const gm = common.gm;
        if (self.which == .silu_mul) {
            const o = std.mem.bytesAsSlice(u16, out);
            for (0..self.r) |t| for (0..F) |i| {
                const s = gm.rbf(gm.silu(common.val(self.x[t * 2 * F + i])));
                o[t * F + i] = gm.f32ToBf16(s * common.val(self.x[t * 2 * F + F + i]));
            };
            return;
        }
        for (0..self.r) |j| {
            var acc: [T]f32 = @splat(0);
            for (&acc, 0..) |*s, t| {
                var i = t;
                while (i < D) : (i += T) {
                    const p = self.term(j, i);
                    s.* = gm.fma(p[0], p[1], s.*);
                }
            }
            std.mem.writeInt(u32, out[4 * j ..][0..4], @bitCast(gm.rbf(common.blockSum(&acc))), .little);
        }
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const elem: c.Elem = if (self.which == .silu_mul) .bf16 else .f32;
        const want = try self.arena.allocator().alloc(u8, self.count() * c.size(elem));
        self.emulate(want);
        return common.same(try self.rig.outputBytes(), want, elem, &self.msg);
    }

    /// Gate 4: each candidate's dot in float64 (or `acc`), then fp32 and the logit's bf16, as the kernel stores it.
    fn logits(self: *Case, acc: ?c.Accum, order: g.Order, out: []f64, mag: ?[]f64) !void {
        const t = try self.arena.allocator().alloc(f64, D);
        for (0..self.r) |j| {
            var abs: f64 = 0;
            for (t, 0..) |*q, i| {
                const p = self.term(j, i);
                q.* = @as(f64, p[0]) * p[1];
                abs += @abs(q.*);
            }
            var s: f64 = 0;
            if (acc) |ac| {
                s = rows_.sumIn(ac, order, t);
            } else {
                for (t) |q| s += q;
            }
            out[j] = common.rbf(@floatCast(s));
            if (mag) |m| m[j] = abs;
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.which != .readout) return error.CheckedByItsOwnSteps;
        return self.logits(null, .sequential, want, mag);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (self.which != .readout) return error.NoSums;
        return self.logits(acc, order, out, null);
    }
};
