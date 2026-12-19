//! The fast tier's activation quantizers: FP8 and NVFP4 codes, alone or fused after SiLU or the add and RMS norm.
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
/// The static input scale the codes divide by (a checkpoint's input_scale or global scale).
const scale: f32 = 0.0371;

const nan_rule = "NaN gives e4m3's NaN code 0x7f and inf the largest finite code; in an NVFP4 block fmaxf drops a NaN from the maximum and a NaN reads as e2m1's largest code";

/// A thread's 16 contiguous squares, the warp's 5 butterflies and the 8 warps in order.
fn rmsDepth(_: c.Shape) usize {
    return 16 + 5 + 8;
}

fn one(_: c.Shape) usize {
    return 1;
}

/// Rows a projection's input holds; n is its width.
fn shapes(comptime n: usize) [4]c.Shape {
    return .{ .{ .rows = 1, .n = n, .k = 16 }, .{ .rows = 7, .n = n, .k = 16 }, .{ .rows = 129, .n = n, .k = 16 }, .{ .rows = 600, .n = n, .k = 16 } };
}
const hidden_served = shapes(D);
const ffn_served = shapes(F);
/// Widths whose block-scale tiles keep padding columns (3 and 13 blocks a row, 4 and 16 scale columns).
const padded = [_]c.Shape{ .{ .rows = 7, .n = 48, .k = 16 }, .{ .rows = 129, .n = 208, .k = 16 } };
const both_served = hidden_served ++ ffn_served ++ padded;

pub const Case = struct {
    pub const Which = enum { fp8, nvfp4, silu_fp8, silu_nvfp4, rms_fp8_first, rms_fp8_add, rms_nvfp4_first, rms_nvfp4_add };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    k: *const common.nd.Kernels,
    which: Which,
    control: bool,
    r: usize = 0,
    n: usize = 0,
    x: []u16 = &.{},
    y: []u16 = &.{},
    w: []u16 = &.{},
    dev: [3]u64 = @splat(0),
    out: u64 = 0,
    msg: [200]u8 = undefined,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, k: *const common.nd.Kernels, which: Which, control: bool) !Case {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .k = k, .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn nvfp4(self: *const Case) bool {
        return switch (self.which) {
            .nvfp4, .silu_nvfp4, .rms_nvfp4_first, .rms_nvfp4_add => true,
            else => false,
        };
    }

    fn rms(self: *const Case) bool {
        return switch (self.which) {
            .rms_fp8_first, .rms_fp8_add, .rms_nvfp4_first, .rms_nvfp4_add => true,
            else => false,
        };
    }

    fn adds(self: *const Case) bool {
        return self.which == .rms_fp8_add or self.which == .rms_nvfp4_add;
    }

    fn symbol(self: *const Case) []const u8 {
        return switch (self.which) {
            .fp8 => "tf_nd_quant_fp8",
            .nvfp4 => "tf_nd_quant_nvfp4",
            .silu_fp8, .silu_nvfp4 => "tf_nd_silu_quant",
            else => "tf_nd_add_rms_quant",
        };
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline else => |w| if (self.control) "control nemotron_decision quant " ++ @tagName(w) ++ " omits the last row" else "nemotron_decision quant " ++ @tagName(w),
        };
        return .{
            .name = name,
            .accum = if (self.rms()) .f32 else .none,
            .depth = if (self.rms()) rmsDepth else one,
            .out = .raw,
            .in_place = self.adds(),
            .nan = .{ .stated = nan_rule },
            .tiles = .{ .{ .size = if (self.nvfp4()) 128 else 1 }, .{}, .{} },
            .served = switch (self.which) {
                .fp8, .nvfp4 => &both_served,
                .silu_fp8, .silu_nvfp4 => &ffn_served,
                else => &hidden_served,
            },
            .sums = if (self.rms()) .{ .why = "codes compare exactly: an fp16 or bf16 sum of squares moves them" } else .{},
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    fn cp(self: *const Case) usize {
        return std.mem.alignForward(usize, self.n / 16, 4);
    }

    fn codeBytes(self: *const Case) usize {
        return if (self.nvfp4()) self.r * self.n / 2 else self.r * self.n;
    }

    fn sfBytes(self: *const Case) usize {
        return if (self.nvfp4()) common.sfBytes(self.r, self.cp()) else 0;
    }

    fn hBytes(self: *const Case) usize {
        return if (self.adds()) self.r * self.n * 2 else 0;
    }

    pub fn count(self: *Case) usize {
        return self.hBytes() + self.codeBytes() + self.sfBytes();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n % 16 != 0 or shape.n > @as(usize, if (self.rms()) D else F)) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.r = shape.rows;
        self.n = shape.n;
        const b = common.gm.f32ToBf16;
        const width = if (self.which == .silu_fp8 or self.which == .silu_nvfp4) 2 * self.n else self.n;
        self.x = try a.alloc(u16, self.r * width);
        // a scale's worth of spread, one value in 64 ten times out, and quiet blocks of small values
        for (self.x, 0..) |*v, i| v.* = b((rng.float(f32) * 2 - 1) * (if (i % 64 == 7) @as(f32, 10) else if (i / 16 % 9 == 4) @as(f32, 0.01) else 1) * (if (self.rms()) @as(f32, 1) else 8));
        self.y = try a.alloc(u16, if (self.adds()) self.r * self.n else 0);
        for (self.y) |*v| v.* = b(rng.float(f32) * 2 - 1);
        self.w = try a.alloc(u16, if (self.rms()) self.n else 0);
        for (self.w) |*v| v.* = b(0.5 + rng.float(f32));
        switch (fill) {
            .random => {},
            .nonfinite => {
                const put = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), std.math.inf(f32) };
                const at = [_]usize{ 3, width / 2 + 5, width - 1, 17 };
                for (put, at, 0..) |v, col, row| if (row < self.r) {
                    self.x[row * width + col] = b(v);
                };
                if (self.r > 3) self.x[3 * width + 18] = b(-std.math.inf(f32));
            },
            .stress => {
                for (0..self.r) |row| for (0..self.n) |i| {
                    const v: f32 = if (i < self.n / 2) @as(f32, @floatFromInt(1 + rng.uintLessThan(u32, 64))) - 32 else @as(f32, @floatFromInt(rng.uintLessThan(u32, 65))) - 32;
                    self.x[row * width + i] = b(v);
                };
                @memset(self.y, 0);
            },
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.x));
        if (self.adds()) self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(self.y));
        if (self.rms()) self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(self.w));
        self.out = try self.rig.output(self.count());
        return true;
    }

    pub fn run(self: *Case) !void {
        const n = self.r - @intFromBool(self.control);
        const q = self.out + self.hBytes();
        const out: common.nd.Kernels.Quantized = .{ .q = q, .sf = q + self.codeBytes(), .scale = scale, .nvfp4 = self.nvfp4() };
        switch (self.which) {
            .fp8 => try self.k.quantFp8(self.rig.s, self.dev[0], q, scale, n * self.n),
            .nvfp4 => try self.k.quantNvfp4(self.rig.s, self.dev[0], q, out.sf, scale, n, self.n),
            .silu_fp8, .silu_nvfp4 => try self.k.siluQuant(self.rig.s, self.dev[0], out, n, self.n),
            else => {
                const h = if (self.adds()) self.out else self.dev[0];
                if (self.adds()) try common.copy(&self.rig, self.out, self.dev[0], self.hBytes());
                try self.k.addRmsQuant(self.rig.s, h, if (self.adds()) self.dev[1] else null, self.dev[2], out, n, self.n, common.eps);
            },
        }
        try self.rig.s.synchronize();
    }

    /// The value row r column i holds before its codes, at the kernel's fp32 and bf16 points.
    fn value(self: *const Case, r: usize, i: usize, inv: f32) f32 {
        const v = common.val;
        const rbf = common.rbf;
        return switch (self.which) {
            .fp8, .nvfp4 => v(self.x[r * self.n + i]),
            .silu_fp8, .silu_nvfp4 => rbf(rbf(common.gm.silu(v(self.x[r * 2 * self.n + i]))) * v(self.x[r * 2 * self.n + self.n + i])),
            else => rbf(v(self.w[i]) * rbf(self.summed(r, i) * inv)),
        };
    }

    /// The norm's input after h += y.
    fn summed(self: *const Case, r: usize, i: usize) f32 {
        const h = common.val(self.x[r * self.n + i]);
        return if (self.adds()) common.rbf(h + common.val(self.y[r * self.n + i])) else h;
    }

    /// A row's inverse rms: the kernel's per-thread contiguous squares and block_sum, or the squares' sum given.
    fn inverse(self: *const Case, r: usize, given: ?f64) f32 {
        if (!self.rms()) return 0;
        if (given) |ss| return common.rmsScale(@floatCast(ss), self.n, common.eps);
        var acc: [T]f32 = @splat(0);
        for (&acc, 0..) |*s, t| if (t * 16 < self.n) for (0..16) |j| {
            const x = self.summed(r, t * 16 + j);
            s.* += x * x;
        };
        return common.rmsScale(common.blockSum(&acc), self.n, common.eps);
    }

    /// Every output byte the kernel writes, from each row's inverse rms (null: the kernel's own sum); 0xff elsewhere.
    fn emulate(self: *const Case, out: []u8, inv: []const f32) void {
        @memset(out, 0xff);
        const hs = out[0..self.hBytes()];
        const qs = out[self.hBytes()..][0..self.codeBytes()];
        const sf = out[self.hBytes() + self.codeBytes() ..];
        const g8 = 1.0 / scale;
        if (self.adds()) for (0..self.r * self.n) |i| {
            std.mem.writeInt(u16, hs[2 * i ..][0..2], common.gm.f32ToBf16(self.summed(i / self.n, i % self.n)), .little);
        };
        for (0..self.r) |r| for (0..self.n / 16) |col| {
            var x: [16]f32 = undefined;
            for (&x, 0..) |*e, j| e.* = self.value(r, col * 16 + j, inv[r]);
            if (self.nvfp4()) {
                const blk = common.quant16(&x, g8);
                @memcpy(qs[r * self.n / 2 + col * 8 ..][0..8], &blk.codes);
                sf[common.sfAt(r, col, self.cp())] = blk.sf;
            } else for (x, 0..) |e, j| {
                qs[r * self.n + col * 16 + j] = common.e4m3(e * g8);
            }
        };
    }

    fn inverses(self: *Case, acc: ?c.Accum, order: g.Order, exact: bool) ![]f32 {
        const inv = try self.arena.allocator().alloc(f32, self.r);
        const t = try self.arena.allocator().alloc(f64, self.n);
        for (inv, 0..) |*v, r| {
            if (exact) {
                v.* = self.inverse(r, null);
                continue;
            }
            for (t, 0..) |*q, i| {
                const x: f64 = self.summed(r, i);
                q.* = x * x;
            }
            var ss: f64 = 0;
            if (acc) |ac| {
                ss = rows_.sumIn(ac, order, t);
            } else {
                for (t) |q| ss += q;
            }
            v.* = self.inverse(r, ss);
        }
        return inv;
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const want = try self.arena.allocator().alloc(u8, self.count());
        self.emulate(want, try self.inverses(null, .sequential, true));
        return common.same(try self.rig.outputBytes(), want, .raw, &self.msg);
    }

    /// Gate 4: the codes from each row's squares summed in float64 (or `acc`); bytes compare exactly.
    fn bytes(self: *Case, acc: ?c.Accum, order: g.Order, out: []f64) !void {
        const b = try self.arena.allocator().alloc(u8, self.count());
        self.emulate(b, try self.inverses(acc, order, false));
        for (out, b) |*o, v| o.* = @floatFromInt(v);
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (!self.rms()) return error.CheckedByItsOwnSteps;
        @memset(mag, 0);
        return self.bytes(null, .sequential, want);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (!self.rms()) return error.NoSums;
        return self.bytes(acc, order, out);
    }
};
