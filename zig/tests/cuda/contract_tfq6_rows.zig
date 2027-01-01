//! TFQ6 dense rows under the contract on CUDA, A16 and 6 bits on A8 or FP16 inputs: bit-equal to single-row launches.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const tf6 = cuda.tfq6;
const fmt = cuda.tfq3_format.tfq6;

const why = "K sums of int8 weights times rotated fp32 x: no input makes them exact in fp32, so gate 4 proves fp16's miss alone";
const rule = "each row's single-row launch's bytes: a NaN or an infinity in a row's x reaches that row's outputs alike";

/// The K sums in any order (gate 4 simulates them), then both FWHT-128s, the warp shuffles and the split adds.
fn depth(s: c.Shape) usize {
    return up(s.k) + 32;
}

/// A8: a block's scale (su, 7 adds and a product, / 127, two products), an fmaf a block, y's 7 adds and two products.
fn blockDepth(s: c.Shape) usize {
    return up(s.k) / 128 + 21;
}

fn up(v: usize) usize {
    return std.mem.alignForward(usize, v, 128);
}

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

/// Large MoE projections at TP=2, unsplit matrix, 11 rows in 2 groups, padded input; gate 4 on 2 rows.
const served = [_]c.Shape{
    sh(2, 4096, 4096), sh(1, 4096, 4096), sh(3, 5120, 4096), sh(4, 640, 4096),  sh(5, 576, 4096),
    sh(8, 4096, 640),  sh(3, 16384, 512), sh(11, 640, 2048), sh(7, 1024, 1000),
};

/// Full GLM's o_proj on a rank of three, then smaller matrices to reach every row count, one with a padded output.
const projected = [_]c.Shape{
    sh(8, 6144, 5632), sh(1, 6144, 5376), sh(2, 640, 1024), sh(3, 1000, 2048), sh(4, 640, 512), sh(5, 512, 1024), sh(6, 256, 640),
};

/// Both block sizes and their tails on GLM-5.4's shapes: o_proj's share of three ranks, q_a, a padded kv_a, small ones.
const halved = [_]c.Shape{
    sh(3, 6144, 5632), sh(1, 2048, 6144), sh(16, 576, 1024), sh(17, 640, 1024), sh(65, 256, 640), sh(130, 128, 1000),
};

/// 6 bits on FP16 inputs: the K sums as A16's, from inputs that the reference rounds to FP16 as the kernel does.
fn halves(control: bool) c.Spec {
    return .{
        .name = if (control) "control: tfq6 A16 decode, whose inputs stay fp32, posing as the FP16 rows' single-row launches" else "cuda tfq6 projection at 6 bits on fp16 inputs, any rows (tf_tfq6_f16_rows, tf_tfq6_f16_prompt)",
        .accum = .f32,
        .depth = depth,
        .ops = 5,
        .out = .f32,
        .replaces = "each row's single-row tf_tfq6_f16_rows launch",
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = 16 }, .{}, .{} },
        .served = &halved,
        .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "K sums of int8 weights times rotated fp16 x: no input makes them exact in fp32, so gate 4 proves fp16's miss alone" },
    };
}

fn projection(control: bool, narrow: bool) c.Spec {
    return .{
        .name = if (narrow) "control: tfq6 A8 projection's blocks summed in bf16 by the host's replay" else if (control) "control: tfq6 A8 projection's columns summed in two slices, posing as its rows' single-row launches" else "cuda tfq6 A8 projection at 6 bits, 1-8 rows (tf_tfq6_project_a8_m1 to _m8)",
        .accum = .f32, // over the blocks: a block's own dot is an exact int32
        .depth = blockDepth,
        .out = .f32,
        .replaces = "each row's single-row tf_tfq6_decode_a8_r12 launch",
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = 8 }, .{}, .{} },
        .served = &projected,
        .sums = .{ .exact = false },
    };
}

pub fn spec(rate: u32, control: bool) c.Spec {
    return .{
        .name = if (control) "control: tfq6 A16 decode with main's row-count split posing as its rows' single-row launches" else if (rate == 8) "cuda tfq6 A16 decode at rate 8, 2-16 rows (tf_tfq6_decode_a16_rows_r8)" else "cuda tfq6 A16 decode at rate 10, 2-16 rows (tf_tfq6_decode_a16_rows_r10)",
        .accum = .f32,
        .depth = depth,
        .ops = 5,
        .out = .bf16,
        .replaces = "each row's single-row tf_tfq6_decode_a16 launch",
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = 8 }, .{}, .{} },
        .served = &served,
        .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = why },
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    k6: *tf6.Kernels,
    rate: u32 = 8,
    control: bool = false,
    a8: bool = false,
    fp16: bool = false, // FP16 inputs
    narrow: bool = false, // A8's control at gate 4
    shape: c.Shape = undefined,
    words: []u32 = &.{},
    scales: []u16 = &.{},
    su: []u16 = &.{},
    sv: []u16 = &.{},
    x: []u16 = &.{},
    w: tf6.DenseWeight = undefined,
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
        inline for (.{ &self.words, &self.scales, &self.su, &self.sv, &self.x }) |s| {
            a.free(s.*);
            s.* = &.{};
        }
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = if (self.fp16) halves(self.control) else if (self.a8) projection(self.control, self.narrow) else spec(self.rate, self.control), .ctx = self, .vt = &vt, .control = if (self.narrow) .sums else if (self.control) .shapes else null };
    }

    pub const vt = g.hooks(Case);

    fn half(v: f32) u16 {
        return @bitCast(@as(f16, @floatCast(v)));
    }

    /// Random weights and x, or one weight with NaN/inf in x; an n or k off 128 is a padded original size.
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k < 16) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n: u32 = @intCast(up(shape.n));
        const k: u32 = @intCast(up(shape.k));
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
            // a spike turns into 128 equal inputs: A8's codes are all 127, each block at its own scale
            for (0..shape.rows) |r| for (0..shape.k / 128) |b| {
                self.x[r * shape.k + b * 128] = c.toBf16(if (self.a8) 23168 * (1 + rng.float(f32)) else 46336);
            };
            if (self.a8) for (self.scales) |*v| {
                v.* = half(0.5 + rng.float(f32) * 0.5);
            };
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
            .su = try self.rig.input(std.mem.sliceAsBytes(self.su)),
            .sv = try self.rig.input(std.mem.sliceAsBytes(self.sv)),
            .n = n,
            .k = k,
            .orig_n = @intCast(shape.n),
            .orig_k = @intCast(shape.k),
            .rate_x2 = @intCast(self.rate),
            .flags = if (self.a8) fmt.flag_a8_hadamard else 0,
        };
        self.xd = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.out = try self.rig.output(self.count() * self.width());
        self.base = try self.rig.scratch(self.count() * self.width());
        return true;
    }

    pub fn run(self: *Case) !void {
        const s = self.shape;
        if (self.narrow) return self.inBf16();
        if (self.fp16) {
            if (self.control) try self.k6.matvecDecodeA16Rows(self.rig.s, self.w, self.xd, s.k, self.out, s.n, s.rows, 0, false, true) else try cuda.tfq6_f16.project(self.k6, self.rig.s, self.w, self.xd, s.k, self.out, s.n, s.rows, false, true);
            return self.rig.s.synchronize();
        }
        if (self.a8) {
            if (self.control) try self.singles(self.out, 2) else try self.k6.projectA8(self.rig.s, self.w, self.xd, s.k, self.out, s.n, s.rows, false, true);
        } else if (self.control) {
            try self.k6.matvecDecodeA16(self.rig.s, self.w, self.xd, s.k, self.out, s.n, s.rows, 0, false, false);
        } else try self.k6.matvecDecodeA16Rows(self.rig.s, self.w, self.xd, s.k, self.out, s.n, s.rows, 0, false, false);
        try self.rig.s.synchronize();
    }

    /// A control's outputs: the host's replay with the blocks' terms summed in bf16, in place of a launch.
    fn inBf16(self: *Case) !void {
        const a = self.rig.gpu.gpa;
        const wide = try a.alloc(f64, self.count());
        defer a.free(wide);
        try self.outputs(wide, null, .bf16, .sequential);
        const out = try a.alloc(f32, wide.len);
        defer a.free(out);
        for (out, wide) |*o, v| o.* = @floatCast(v);
        const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.out, .len = out.len * 4 };
        try b.upload(0, std.mem.sliceAsBytes(out));
    }

    /// A8: each row alone through the one-row kernel, its columns in `slices`.
    fn singles(self: *Case, out: u64, slices: u32) !void {
        const s = self.shape;
        const k = self.k6;
        for (0..s.rows) |r| {
            try k.launchFwhtA8(self.rig.s, self.xd + r * s.k * 2, self.w.su, k.x_i8.?.ptr, k.x_sc.?.ptr, self.w.k, self.w.orig_k, s.k, 1, false);
            try k.matvecDecodeA8FromQuant(self.rig.s, self.w, k.x_i8.?.ptr, k.x_sc.?.ptr, out + r * s.n * 4, s.n, 1, slices, true);
        }
    }

    /// Each row alone through the one-row kernel: the bytes a solo request's row gets.
    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.shape;
        if (self.a8) try self.singles(self.base, 1) else for (0..s.rows) |r| {
            if (self.fp16) {
                try cuda.tfq6_f16.project(self.k6, self.rig.s, self.w, self.xd + r * s.k * 2, s.k, self.base + r * s.n * 4, s.n, 1, false, true);
                continue;
            }
            try self.k6.matvecDecodeA16(self.rig.s, self.w, self.xd + r * s.k * 2, s.k, self.base + r * s.n * 2, s.n, 1, 0, false, false);
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, self.count() * self.width());
    }

    /// Gate 1: the single-row launches' bytes, with some output non-finite to prove the planted values reach it.
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from the single-row launches'", .{ at, got.len });
        for (0..self.count()) |i| if (c.classOf(c.read(if (self.a8 or self.fp16) .f32 else .bf16, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    fn width(self: *Case) usize {
        return if (self.a8 or self.fp16) 4 else 2;
    }

    /// The decoded int8 weights `[n, k]` (padded sizes) before the rotations, without the block scales.
    fn weights(self: *Case, wq: []f64) !void {
        const n = up(self.shape.n);
        const k = up(self.shape.k);
        const rp = try fmt.rateSpec(self.rate);
        var tile: [256]i8 = undefined;
        for (0..n / 128) |br| for (0..k / 128) |bc| for (0..8) |tc8| for (0..8) |tr8| {
            const off = (br * (k / 128) + bc) * rp.block128Words() + (8 * tc8 + tr8) * rp.w_tot;
            try fmt.decodeTileI8(self.words[off..][0..rp.w_tot], self.rate, &tile, null);
            for (0..16) |r| for (0..16) |q| {
                wq[(br * 128 + tr8 * 16 + r) * k + bc * 128 + tc8 * 16 + q] = @floatFromInt(tile[r * 16 + q]);
            };
        };
    }

    fn f16of(h: u16) f64 {
        return @floatCast(@as(f16, @bitCast(h)));
    }

    /// A8's inputs as its int8 codes read back: the block's largest is 127.
    fn quantized(v: *[128]f64) void {
        var top: f64 = 0;
        for (v) |e| top = @max(top, @abs(e));
        if (top > 0) for (v) |*e| {
            e.* = fmt.rintF64(e.* / (top / 127)) * (top / 127);
        };
    }

    /// Each block's 128 terms as the one term its exact int32 dot adds.
    fn dots(t: []f64) []f64 {
        for (0..t.len / 128) |b| {
            var sum: f64 = 0;
            for (t[b * 128 ..][0..128]) |v| sum += v;
            t[b] = sum;
        }
        return t[0 .. t.len / 128];
    }

    /// Float64 outputs and their terms' magnitude; with `acc`, the sums simulated in that accumulator and order.
    fn outputs(self: *Case, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const on = self.shape.n;
        const ok = self.shape.k;
        const n = up(on);
        const k = up(ok);
        const unit: f64 = @floatCast((try fmt.rateSpec(self.rate)).unitF32());
        const wq = try a.alloc(f64, n * k);
        defer a.free(wq);
        try self.weights(wq);
        const xr = try a.alloc(f64, k);
        defer a.free(xr);
        const t = try a.alloc(f64, k);
        defer a.free(t);
        const y = try a.alloc(f64, n);
        defer a.free(y);
        const s1 = try a.alloc(f64, n);
        defer a.free(s1);
        for (0..self.shape.rows) |r| {
            for (0..k / 128) |b| {
                const v: *[128]f64 = xr[b * 128 ..][0..128];
                for (v, 0..) |*e, q| {
                    const col = b * 128 + q;
                    e.* = if (col < ok) c.fromBf16(self.x[r * ok + col]) * f16of(self.su[col]) else 0;
                }
                fmt.fwht128(v);
                if (self.a8) quantized(v);
                if (self.fp16) for (v) |*e| {
                    e.* = @as(f16, @floatCast(e.*));
                };
            }
            for (0..n) |j| {
                var abs: f64 = 0;
                for (0..k) |q| t[q] = wq[j * k + q] * xr[q] * (f16of(self.scales[(j / 128) * (k / 128) + q / 128]) * unit);
                const terms = if (self.a8) dots(t) else t;
                for (terms) |v| abs += @abs(v);
                var sum: f64 = 0;
                if (acc) |ac| {
                    sum = contract.rows.sumIn(ac, order, terms);
                } else {
                    for (terms) |v| sum += v;
                }
                y[j] = sum;
                s1[j] = abs;
            }
            for (0..n / 128) |b| fmt.fwht128(y[b * 128 ..][0..128]);
            for (0..on) |j| {
                const sv = f16of(self.sv[j]);
                want[r * on + j] = y[j] * sv;
                if (mag) |m| {
                    var s: f64 = 0;
                    for (j / 128 * 128..j / 128 * 128 + 128) |q| s += s1[q];
                    m[r * on + j] = @abs(sv) * s / @sqrt(128.0);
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

/// The A16 rows kernel at rates 8 and 10, the 6-bit projections, a control of each at gate 3, and A8's at gate 4.
pub const Set = struct {
    k6: tf6.Kernels,
    cases: [8]Case = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.k6 = try tf6.Kernels.load(gpu.d);
        errdefer set.k6.unload();
        try set.k6.reserve(16 * 8192, 16 * 32768); // 16 rows of 8,192 codes, and at n x split-K of 32,768 floats
        try cuda.tfq6_f16.reserve(&set.k6, 8192);
        for (&set.cases, [_]u32{ 8, 10, 8, 12, 12, 12, 12, 12 }, 0..) |*cs, rate, i| cs.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k6 = &set.k6, .rate = rate, .control = i == 2 or i == 4 or i == 7, .a8 = i > 2 and i < 6, .narrow = i == 5, .fp16 = i > 5 };
        for (&set.cases) |*cs| try list.append(a, cs.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.cases) |*cs| cs.deinit();
        set.k6.unload();
        set.cases[0].rig.gpu.gpa.destroy(set);
    }
};

/// `tf-cuda-test tfq6-rows-contract`: these registrations' gates 1-4 and the controls alone.
pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const set = try Set.init(gpu, s, gpu.gpa, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(gpu.gpa, list.items, 0x6b64, &t);
    std.debug.print("SUMMARY tfq6 rows {d} kernels: {d} pass gates 1-4, {d} fail; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.controls, t.caught, t.missed });
    if (t.problems() > 0) return error.TestFailed;
}
