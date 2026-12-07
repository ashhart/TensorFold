//! TFQ5 dense decode under the contract on CUDA: every row of a batch bit-equal to its single-row launch (#6326).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const tf5 = cuda.tfq5;
const fmt = cuda.tfq3_format.tfq5;

const why = "K sums of decoded fp16 weights: no input makes them exact in fp32, so gate 4 proves fp16's miss alone";
const rule = "each row's single-row launch's bytes: a NaN or an infinity in a row's x reaches that row's outputs alike";

/// The K sums in any order (gate 4 simulates them), then both FWHT-128s, the warp shuffles and the split adds.
fn depth(s: c.Shape) usize {
    return s.k + 32;
}

/// The split main picked from the live row count before #6482: the planted fault the control launches with.
pub fn rowSplit(n: u32, k: u32, rows: usize) u32 {
    if (rows == 0 or rows > 4 or n < 128 or k < 256) return 1;
    const active: u32 = (n >> 7) * @as(u32, @intCast(rows));
    if (active >= 128) return 1;
    return @max(@as(u32, 1), @min(@as(u32, 8), @min((128 + active - 1) / active, k >> 7)));
}

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

/// Qwen3.5-0.8B's projections (k 1024, 2048, 3584) at every decode width dense() serves (1-8 rows) and n 16384.
const served = [_]c.Shape{
    sh(1, 1024, 2048), sh(2, 4096, 1024), sh(3, 512, 1024),  sh(4, 3584, 1024), sh(5, 16384, 1024),
    sh(6, 2048, 1024), sh(7, 1024, 3584), sh(8, 6144, 1024), sh(8, 1024, 1024),
};

pub fn spec(rate: u32, control: bool) c.Spec {
    return .{
        .name = if (control) "control: tfq5 decode with main's row-count split posing as its rows' single-row launches" else if (rate == 4) "cuda tfq5 dense() decode at rate 4, 2-8 rows (tf_tfq5_decode_rows_r4 or one-row blocks)" else "cuda tfq5 dense() decode at rate 10, 2-8 rows (tf_tfq5_decode_rows_r10 or one-row blocks)",
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = .bf16,
        .replaces = "each row's single-row tf_tfq5_decode launch",
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = 4 }, .{}, .{} },
        .served = &served,
        .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = why },
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    k5: *tf5.Kernels,
    tables: *const tf5.UploadedTables,
    rate: u32 = 10,
    control: bool = false,
    shape: c.Shape = undefined,
    words: []u32 = &.{},
    scales: []u16 = &.{},
    su: []u16 = &.{},
    sv: []u16 = &.{},
    x: []u16 = &.{},
    w: tf5.DenseWeight = undefined,
    xd: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Case) void {
        const a = self.rig.gpu.gpa;
        a.free(self.words);
        a.free(self.scales);
        a.free(self.su);
        a.free(self.sv);
        a.free(self.x);
        self.words = &.{};
        self.scales = &.{};
        self.su = &.{};
        self.sv = &.{};
        self.x = &.{};
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.rate, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub const vt = g.hooks(Case);

    fn half(v: f32) u16 {
        return @bitCast(@as(f16, @floatCast(v)));
    }

    /// Random weights and x; stress: one weight, unit scales, one x a block; x[1][3] NaN, x[2][5] +Inf, x[2][9] -Inf.
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n: u32 = @intCast(shape.n);
        const k: u32 = @intCast(shape.k);
        self.words = try a.alloc(u32, @intCast(try fmt.tensorU32Words(n, k, self.rate)));
        self.scales = try a.alloc(u16, @intCast(fmt.matScales(n, k)));
        self.su = try a.alloc(u16, k);
        self.sv = try a.alloc(u16, n);
        self.x = try a.alloc(u16, shape.rows * shape.k);
        if (fill == .stress) {
            @memset(self.words, 0xffff_ffff);
            @memset(self.scales, 0x3c00);
            @memset(self.su, 0x3c00);
            @memset(self.sv, 0x3c00);
            @memset(self.x, 0);
            for (0..shape.rows * shape.k / 128) |b| self.x[b * 128] = c.toBf16(46336);
        } else {
            for (self.words) |*v| v.* = rng.int(u32);
            for (self.scales) |*v| v.* = half(0.04 + rng.float(f32) * 0.16);
            for (self.su) |*v| v.* = half(if (rng.boolean()) @as(f32, 1) else -1);
            for (self.sv) |*v| v.* = half(0.5 + rng.float(f32));
            for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        }
        if (fill == .nonfinite and shape.rows > 2) {
            self.x[shape.k + 3] = 0x7fc0;
            self.x[2 * shape.k + 5] = 0x7f80;
            self.x[2 * shape.k + 9] = 0xff80;
        }
        self.w = .{
            .words = try self.rig.input(std.mem.sliceAsBytes(self.words)),
            .scales = try self.rig.input(std.mem.sliceAsBytes(self.scales)),
            .lut_fp16 = self.tables.lutFp16Ptr(),
            .lut_e4m3 = self.tables.lutE4m3Ptr(),
            .su = try self.rig.input(std.mem.sliceAsBytes(self.su)),
            .sv = try self.rig.input(std.mem.sliceAsBytes(self.sv)),
            .n = n,
            .k = k,
            .rate_x2 = @intCast(self.rate),
        };
        self.xd = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.out = try self.rig.output(shape.rows * shape.n * 2);
        self.base = try self.rig.scratch(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *Case) !void {
        const s = self.shape;
        if (self.control) {
            const split = rowSplit(self.w.n, self.w.k, s.rows);
            try self.k5.matvecDecode(self.rig.s, self.w, self.xd, s.k, self.out, s.n, s.rows, split, false, false);
        } else try self.k5.dense(self.rig.s, self.w, self.xd, s.k, self.out, s.n, s.rows, false, false, .fp8);
        try self.rig.s.synchronize();
    }

    /// Each row alone through dense(): the bytes a solo request's row gets.
    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.shape;
        for (0..s.rows) |r| {
            try self.k5.dense(self.rig.s, self.w, self.xd + r * s.k * 2, s.k, self.base + r * s.n * 2, s.n, 1, false, false, .fp8);
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, s.rows * s.n * 2);
    }

    /// Gate 1: the single-row launches' bytes, with some output non-finite to prove the planted values reach it.
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from the single-row launches'", .{ at, got.len });
        for (0..self.count()) |i| if (c.classOf(c.read(.bf16, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    /// The decoded fp16 weights `[n, k]` before the rotations, without the block scales.
    fn weights(self: *Case, wq: []f64) !void {
        const n = self.shape.n;
        const k = self.shape.k;
        const rp = try fmt.rateParams(self.rate);
        const pw = fmt.buildCanonicalPwV5();
        var tile: [256]u16 = undefined;
        for (0..n / 128) |br| for (0..k / 128) |bc| for (0..8) |tc8| for (0..8) |tr8| {
            const off = (br * (k / 128) + bc) * rp.block128_words + (8 * tc8 + tr8) * rp.tile_words;
            try fmt.decodeTileFp16Bits(self.words[off..][0..rp.tile_words], self.rate, &pw.lut_fp16, &tile);
            for (0..16) |r| for (0..16) |q| {
                wq[(br * 128 + tr8 * 16 + r) * k + bc * 128 + tc8 * 16 + q] = @floatCast(@as(f16, @bitCast(tile[r * 16 + q])));
            };
        };
    }

    /// Float64 outputs and their terms' magnitude; with `acc`, the K sums simulated in that accumulator and order.
    fn outputs(self: *Case, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const n = self.shape.n;
        const k = self.shape.k;
        const wq = try a.alloc(f64, n * k);
        defer a.free(wq);
        try self.weights(wq);
        const xr = try a.alloc(f64, k);
        defer a.free(xr);
        const t = try a.alloc(f64, k);
        defer a.free(t);
        const s1 = try a.alloc(f64, n);
        defer a.free(s1);
        for (0..self.shape.rows) |r| {
            for (0..k / 128) |b| {
                const v: *[128]f64 = xr[b * 128 ..][0..128];
                for (v, 0..) |*e, q| e.* = c.fromBf16(self.x[r * k + b * 128 + q]) * @as(f64, @floatCast(@as(f16, @bitCast(self.su[b * 128 + q]))));
                fmt.fwht128(v);
            }
            const y = want[r * n ..][0..n];
            for (0..n) |j| {
                var abs: f64 = 0;
                for (0..k) |q| {
                    const sc: f64 = @floatCast(@as(f16, @bitCast(self.scales[(j / 128) * (k / 128) + q / 128])));
                    t[q] = wq[j * k + q] * xr[q] * sc;
                    abs += @abs(t[q]);
                }
                var sum: f64 = 0;
                if (acc) |ac| {
                    sum = contract.rows.sumIn(ac, order, t);
                } else {
                    for (t) |v| sum += v;
                }
                y[j] = sum;
                s1[j] = abs;
            }
            for (0..n / 128) |b| fmt.fwht128(y[b * 128 ..][0..128]);
            for (0..n) |j| {
                const sv: f64 = @floatCast(@as(f16, @bitCast(self.sv[j])));
                y[j] *= sv;
                if (mag) |m| {
                    var s: f64 = 0;
                    for (j / 128 * 128..j / 128 * 128 + 128) |q| s += s1[q];
                    m[r * n + j] = @abs(sv) * s / @sqrt(128.0);
                }
            }
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

/// dense() at rate 4 and the pack's rate 10, and the control: main's row-count split, red at gate 3.
pub const Set = struct {
    k5: tf5.Kernels,
    tables: tf5.UploadedTables,
    cases: [3]Case = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.k5 = try tf5.Kernels.load(gpu.d);
        errdefer set.k5.unload();
        try set.k5.reserve(0, 8 * 16384 * 8); // the engine's reservation: 8 rows at split 8
        set.tables = try tf5.uploadCanonicalTables(gpu.d);
        errdefer set.tables.deinit();
        for (&set.cases, [_]u32{ 4, 10, 10 }, 0..) |*cs, rate, i| cs.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k5 = &set.k5, .tables = &set.tables, .rate = rate, .control = i == 2 };
        for (&set.cases) |*cs| try list.append(a, cs.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.cases) |*cs| cs.deinit();
        set.tables.deinit();
        set.k5.unload();
        set.cases[0].rig.gpu.gpa.destroy(set);
    }
};

/// `tf-cuda-test tfq5-rows-contract`: these registrations' gates 1-4 and the control alone (kernel-contract runs all).
pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const set = try Set.init(gpu, s, gpu.gpa, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(gpu.gpa, list.items, 0x6b63, &t);
    std.debug.print("SUMMARY tfq5 {d} kernels: {d} pass gates 1-4, {d} fail; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.controls, t.caught, t.missed });
    if (t.problems() > 0) return error.TestFailed;
}

test "contract_tfq5: the old row-count split equals the shape's at one row and differs at 2-8 rows" {
    try std.testing.expectEqual(tf5.pickSplitK(1024, 1024), rowSplit(1024, 1024, 1));
    for ([_]usize{ 2, 4, 8 }) |rows| try std.testing.expect(rowSplit(4096, 1024, rows) != tf5.pickSplitK(4096, 1024));
}
