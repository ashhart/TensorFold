//! Kernel contract tests and planted red controls for SiOQ v0.9.8 Metal HI6 and FWHT-128 quant kernels.
const std = @import("std");
const M = @import("metal");
const c = @import("contract").spec;
const g = @import("contract").gates;
const sources = @import("kernel_sources");
const R = @import("rig.zig");

const GemmArgs = extern struct { m: u32, n: u32, k: u32, rate_q4: u32 };
const RmsArgs = extern struct { m: u32, k: u32, eps: f32, flags: u32 };

const Mode = enum { decode, prefill, rms_fwht };
const Fault = enum { none, drop_last_block, bad_scale };

fn noDepth(_: c.Shape) usize {
    return 0;
}

fn hi6Depth(s: c.Shape) usize {
    return s.k / 128;
}

fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn bitsF32(v: f32) u32 {
    return @bitCast(v);
}

fn fwht128Cpu(x: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = x[i + j];
                const b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    const inv: f32 = 0.088388347648318443;
    for (x) |*v| v.* *= inv;
}

fn rintTiesEven(v: f32) i32 {
    const fl = @floor(v);
    const fr = v - fl;
    if (fr > 0.5) return @intFromFloat(fl + 1.0);
    if (fr < 0.5) return @intFromFloat(fl);
    const iv: i32 = @intFromFloat(fl);
    return if (@mod(iv, 2) == 0) iv else iv + 1;
}

fn quantI8(v: f32) i8 {
    if (!std.math.isFinite(v)) return 0;
    return @intCast(std.math.clamp(rintTiesEven(v), -127, 127));
}

fn roundAs(v: f64, acc: c.Accum) f64 {
    return switch (acc) {
        .f32 => @floatCast(@as(f32, @floatCast(v))),
        .f16 => @floatCast(@as(f16, @floatCast(v))),
        .bf16 => @floatCast(c.fromBf16(c.toBf16(@floatCast(v)))),
        .none => v,
    };
}

fn sumOrder(vals: []const f64, acc: c.Accum, order: g.Order) f64 {
    if (vals.len == 0) return 0;
    switch (order) {
        .sequential => {
            var s: f64 = 0;
            for (vals) |v| s = roundAs(s + roundAs(v, acc), acc);
            return s;
        },
        .pairwise => {
            if (vals.len == 1) return roundAs(vals[0], acc);
            var tmp: [64]f64 = undefined;
            var n = vals.len;
            for (vals, 0..) |v, i| tmp[i] = roundAs(v, acc);
            while (n > 1) {
                var out: usize = 0;
                var i: usize = 0;
                while (i + 1 < n) : (i += 2) {
                    tmp[out] = roundAs(tmp[i] + tmp[i + 1], acc);
                    out += 1;
                }
                if (i < n) {
                    tmp[out] = tmp[i];
                    out += 1;
                }
                n = out;
            }
            return tmp[0];
        },
        .strided => {
            var s0: f64 = 0;
            var s1: f64 = 0;
            for (vals, 0..) |v, i| {
                if ((i & 1) == 0) s0 = roundAs(s0 + roundAs(v, acc), acc) else s1 = roundAs(s1 + roundAs(v, acc), acc);
            }
            return roundAs(s0 + s1, acc);
        },
    }
}

fn sameClass(a: f32, b: f32) bool {
    return c.classOf(a) == c.classOf(b);
}

fn rmsSumSqTree(row: []const f32) struct { total_ss: f32, row_nf: bool } {
    const nb = row.len / 128;
    var sg_sum: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    var any_nf = false;
    for (0..4) |sg| {
        var cur: [32]f32 = @splat(0.0);
        var sg_nf = false;
        var kb: usize = sg;
        while (kb < nb) : (kb += 4) {
            for (0..32) |lane| {
                const off = kb * 128 + lane * 4;
                const x0 = row[off];
                const x1 = row[off + 1];
                const x2 = row[off + 2];
                const x3 = row[off + 3];
                if (!std.math.isFinite(x0) or !std.math.isFinite(x1) or !std.math.isFinite(x2) or !std.math.isFinite(x3)) {
                    sg_nf = true;
                }
                cur[lane] += ((x0 * x0 + x1 * x1) + x2 * x2) + x3 * x3;
            }
        }
        var stride: usize = 16;
        while (stride > 0) : (stride >>= 1) {
            var next: [32]f32 = undefined;
            for (0..32) |lane| next[lane] = cur[lane] + cur[lane ^ stride];
            cur = next;
        }
        if (sg_nf) any_nf = true;
        sg_sum[sg] = if (sg_nf) std.math.nan(f32) else cur[0];
    }
    return .{ .total_ss = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3]), .row_nf = any_nf };
}

fn pipelinePrecise(device: M.Device, source: []const u8, sym: [:0]const u8) !M.Pipeline {
    var lib = try M.Library.fromSource(device, source, M.CompileOptions.mlxPrecise());
    defer lib.deinit();
    return M.Pipeline.init(device, lib, sym, false);
}

fn matchF32Bits(got: f32, want: f32) bool {
    if (!std.math.isFinite(want)) return sameClass(got, want);
    if (!std.math.isFinite(got)) return false;
    return bitsF32(got) == bitsF32(want);
}

const hi6_dec_served = [_]c.Shape{
    .{ .rows = 1, .n = 4, .k = 128 },
    .{ .rows = 4, .n = 11, .k = 256 },
    .{ .rows = 8, .n = 16, .k = 512 },
};
const hi6_pre_served = [_]c.Shape{
    .{ .rows = 16, .n = 19, .k = 128 },
    .{ .rows = 65, .n = 65, .k = 512 },
};
const rms_served = [_]c.Shape{
    .{ .rows = 1, .n = 1, .k = 128 },
    .{ .rows = 3, .n = 1, .k = 256 },
    .{ .rows = 5, .n = 1, .k = 384 },
};

const Case = struct {
    a: std.mem.Allocator,
    rig: R.Rig,
    pipe: M.Pipeline,
    mode: Mode,
    fault: Fault,
    shape: c.Shape = .{ .rows = 1, .n = 1, .k = 128 },
    act_i8: []i8 = &.{},
    act_sc: []f32 = &.{},
    codes: []u8 = &.{},
    scales_packed: []u8 = &.{},
    lut: [64]i8 = undefined,
    x_in: []f32 = &.{},
    norm_w: []f32 = &.{},
    rot_s: []f32 = &.{},
    want_f32: []f32 = &.{},
    want_i8: []i8 = &.{},
    terms: []f64 = &.{},
    in_bufs: [4]R.Ref = undefined,
    in_count: usize = 0,
    out_ref: R.Ref = undefined,
    out_ref2: R.Ref = undefined,
    has_out2: bool = false,

    const vtable = g.hooks(Case);

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.mode) {
            .decode => if (self.fault == .none) "metal sioq k_sioq_hi6_lut64_decode" else "control: metal sioq k_sioq_hi6_lut64_decode drops last block",
            .prefill => if (self.fault == .none) "metal sioq k_sioq_hi6_lut64_prefill" else "control: metal sioq k_sioq_hi6_lut64_prefill drops last block",
            .rms_fwht => if (self.fault == .none) "metal sioq k_sioq_rmsnorm_fwht128_quant_i8_blk128" else "control: metal sioq rmsnorm_fwht128 bad scale",
        };
        const is_rms = self.mode == .rms_fwht;
        const row_tile: usize = switch (self.mode) {
            .decode => 8,
            .prefill => 64,
            .rms_fwht => 1,
        };
        const col_tile: usize = switch (self.mode) {
            .decode => 8,
            .prefill => 64,
            .rms_fwht => 1,
        };
        return .{
            .name = name,
            .accum = if (is_rms) .none else .f32,
            .depth = if (is_rms) noDepth else hi6Depth,
            .out = if (is_rms) .raw else .f32,
            .nan = .{ .stated = if (is_rms)
                "any NaN, +Inf, or -Inf in a row sets NAN block scales and finite-safe 0 codes; finite rows stay exact"
            else
                "NaN, +Inf, or -Inf in act_scales propagates per FP32 block dot; finite rows match bit-exact" },
            .tiles = .{ .{ .size = row_tile, .step = 1, .min = 1 }, .{ .size = col_tile, .step = 1, .min = 1 }, .{ .size = 128, .step = 128, .min = 128 } },
            .served = switch (self.mode) {
                .decode => &hi6_dec_served,
                .prefill => &hi6_pre_served,
                .rms_fwht => &rms_served,
            },
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "per-blk128 int8 dot <= 2^21 is exact in FP32 and misses in FP16/BF16" },
        };
    }

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vtable, .control = if (self.fault == .none) null else .shapes };
    }

    fn clearData(self: *Case) void {
        inline for (.{ "act_i8", "act_sc", "codes", "scales_packed", "x_in", "norm_w", "rot_s", "want_f32", "want_i8", "terms" }) |f| {
            if (@field(self, f).len > 0) self.a.free(@field(self, f));
            @field(self, f) = &.{};
        }
        self.rig.reset();
        self.in_count = 0;
        self.has_out2 = false;
    }

    fn deinit(self: *Case) void {
        self.clearData();
        self.rig.deinit();
        self.pipe.deinit();
    }

    fn buildHi6(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const m = shape.rows;
        const n = shape.n;
        const k = shape.k;
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return false;
        if (self.mode == .decode and m > 8) return false;
        const nb = k / 128;
        const lo_b = k / 2;
        const row_b = lo_b + k / 4;
        var prng = std.Random.DefaultPrng.init(seed +% m *% 131 +% n *% 17 +% k);
        const rnd = prng.random();
        self.act_i8 = try self.a.alloc(i8, m * k);
        self.act_sc = try self.a.alloc(f32, m * nb);
        self.codes = try self.a.alloc(u8, n * row_b);
        self.scales_packed = try self.a.alloc(u8, 64 + n * nb * 2);
        self.want_f32 = try self.a.alloc(f32, m * n);
        self.terms = try self.a.alloc(f64, m * n * nb);
        if (fill == .stress) {
            for (&self.lut) |*v| v.* = 1;
            @memset(self.codes, 0);
        } else {
            for (&self.lut, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i)) * 3 - 96);
            for (self.codes) |*v| v.* = rnd.int(u8);
        }
        for (self.lut, 0..) |v, i| self.scales_packed[i] = @bitCast(v);
        for (0..m) |r| {
            for (0..nb) |kb| {
                const a_val: i8 = if (fill == .stress) (if (kb == 0) 64 else if (kb + 1 == nb) -64 else 1) else 0;
                for (0..128) |j| {
                    self.act_i8[r * k + kb * 128 + j] = if (fill == .stress) a_val else rnd.intRangeAtMost(i8, -32, 32);
                }
                self.act_sc[r * nb + kb] = if (fill == .stress)
                    (if (kb == 0 or kb + 1 == nb) 256.0 else 1.0)
                else
                    0.125 + @as(f32, @floatFromInt(rnd.intRangeAtMost(u8, 0, 7))) * 0.0625;
            }
        }
        if (fill == .nonfinite and m >= 3) {
            self.act_sc[0] = std.math.nan(f32);
            self.act_sc[nb] = std.math.inf(f32);
            self.act_sc[2 * nb] = -std.math.inf(f32);
        }
        for (0..n * nb) |i| {
            const h = f32ToF16(if (fill == .stress) 1.0 else 0.0625 * @as(f32, @floatFromInt(1 + (i % 8))));
            std.mem.writeInt(u16, self.scales_packed[64 + i * 2 ..][0..2], h, .little);
        }
        const eff_nb: usize = if (self.fault == .drop_last_block and nb > 1) nb - 1 else nb;
        for (0..m) |r| for (0..n) |col| {
            var acc: f32 = 0.0;
            for (0..eff_nb) |kb| {
                var dot: i32 = 0;
                const cbase = col * row_b;
                for (0..128) |j| {
                    const kk = kb * 128 + j;
                    const lo: u8 = (self.codes[cbase + kk / 2] >> @intCast((kk & 1) * 4)) & 0xF;
                    const hi: u8 = (self.codes[cbase + lo_b + kk / 4] >> @intCast((kk & 3) * 2)) & 0x3;
                    dot += @as(i32, self.act_i8[r * k + kk]) * @as(i32, self.lut[lo | (hi << 4)]);
                }
                const as = self.act_sc[r * nb + kb];
                const ws = f16ToF32(std.mem.readInt(u16, self.scales_packed[64 + (col * nb + kb) * 2 ..][0..2], .little));
                const term: f32 = (@as(f32, @floatFromInt(dot)) * as) * ws;
                self.terms[(r * n + col) * nb + kb] = @floatCast(term);
                acc += term;
            }
            if (eff_nb < nb) for (eff_nb..nb) |kb| {
                self.terms[(r * n + col) * nb + kb] = 0;
            };
            self.want_f32[r * n + col] = acc;
        };
        self.in_bufs[0] = try self.rig.input(std.mem.sliceAsBytes(self.act_i8));
        self.in_bufs[1] = try self.rig.input(std.mem.sliceAsBytes(self.act_sc));
        self.in_bufs[2] = try self.rig.input(self.codes);
        self.in_bufs[3] = try self.rig.input(self.scales_packed);
        self.in_count = 4;
        self.out_ref = try self.rig.output(m * n * 4);
        return true;
    }

    fn buildRms(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const m = shape.rows;
        const k = shape.k;
        if (m == 0 or k == 0 or (k & 127) != 0) return false;
        const nb = k / 128;
        const eps: f32 = 1e-5;
        var prng = std.Random.DefaultPrng.init(seed +% m *% 19 +% k);
        const rnd = prng.random();
        self.x_in = try self.a.alloc(f32, m * k);
        self.norm_w = try self.a.alloc(f32, k);
        self.rot_s = try self.a.alloc(f32, k);
        self.want_i8 = try self.a.alloc(i8, m * k);
        self.want_f32 = try self.a.alloc(f32, m * nb);
        for (self.x_in) |*v| v.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i16, -200, 200))) * 0.01;
        for (self.norm_w) |*v| v.* = 0.5 + @as(f32, @floatFromInt(rnd.intRangeAtMost(u8, 0, 15))) * 0.0625;
        for (self.rot_s) |*v| v.* = if (rnd.boolean()) 1.0 else -1.0;
        if (fill == .nonfinite and m >= 4) {
            self.x_in[0] = std.math.nan(f32);
            self.x_in[k] = std.math.inf(f32);
            self.x_in[2 * k] = -std.math.inf(f32);
        }
        for (0..m) |r| {
            const red = rmsSumSqTree(self.x_in[r * k ..][0..k]);
            const ss = red.total_ss;
            const row_nf = red.row_nf;
            const inv_rms: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(k)) + eps);
            const rms_nf = row_nf or !std.math.isFinite(ss) or !std.math.isFinite(inv_rms);
            for (0..nb) |kb| {
                var blk: [128]f32 = undefined;
                for (0..128) |j| {
                    const off = kb * 128 + j;
                    blk[j] = self.x_in[r * k + off] * self.norm_w[off] * inv_rms * self.rot_s[off];
                }
                fwht128Cpu(&blk);
                var blk_nf = rms_nf;
                var amax: f32 = 0.0;
                for (blk) |v| {
                    if (!std.math.isFinite(v)) blk_nf = true;
                    amax = @max(amax, @abs(v));
                }
                const sc: f32 = if (blk_nf or !std.math.isFinite(amax))
                    std.math.nan(f32)
                else if (amax > 1e-12)
                    amax / 127.0
                else
                    1.0;
                self.want_f32[r * nb + kb] = if (self.fault == .bad_scale) sc * 2.0 else sc;
                const inv_sc = 1.0 / sc;
                for (0..128) |j| self.want_i8[r * k + kb * 128 + j] = quantI8(blk[j] * inv_sc);
            }
        }
        self.in_bufs[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_in));
        self.in_bufs[1] = try self.rig.input(std.mem.sliceAsBytes(self.norm_w));
        self.in_bufs[2] = try self.rig.input(std.mem.sliceAsBytes(self.rot_s));
        self.in_count = 3;
        self.out_ref = try self.rig.output(m * k);
        self.out_ref2 = try self.rig.output(m * nb * 4);
        self.has_out2 = true;
        return true;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.clearData();
        self.shape = shape;
        if (self.mode == .rms_fwht) return self.buildRms(shape, fill, seed);
        return self.buildHi6(shape, fill, seed);
    }

    pub fn run(self: *Case) !void {
        const out_bytes = if (self.mode == .rms_fwht) self.shape.rows * self.shape.k else self.shape.rows * self.shape.n * 4;
        @memset(self.rig.bytes(self.out_ref, out_bytes), 0xFF);
        if (self.has_out2) @memset(self.rig.bytes(self.out_ref2, self.shape.rows * (self.shape.k / 128) * 4), 0xFF);
        const pass = self.rig.begin();
        pass.e.setPipeline(self.pipe);
        for (0..self.in_count) |i| pass.e.setBuffer(self.in_bufs[i].buf, self.in_bufs[i].off, @intCast(i));
        if (self.mode == .rms_fwht) {
            pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 3);
            pass.e.setBuffer(self.out_ref2.buf, self.out_ref2.off, 4);
            const args: RmsArgs = .{ .m = @intCast(self.shape.rows), .k = @intCast(self.shape.k), .eps = 1e-5, .flags = 3 };
            pass.e.setValue(args, 5);
            pass.e.dispatchGroups(M.Size.of(@intCast(self.shape.rows), 1, 1), M.Size.of(128, 1, 1));
        } else {
            pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 4);
            const args: GemmArgs = .{ .m = @intCast(self.shape.rows), .n = @intCast(self.shape.n), .k = @intCast(self.shape.k), .rate_q4 = 0 };
            pass.e.setValue(args, 5);
            const gx: u32 = if (self.mode == .decode) @intCast((self.shape.n + 7) / 8) else @intCast((self.shape.n + 63) / 64);
            const gy: u32 = if (self.mode == .decode) 1 else @intCast((self.shape.rows + 63) / 64);
            pass.e.dispatchGroups(M.Size.of(gx, gy, 1), M.Size.of(128, 1, 1));
        }
        try self.rig.finish(pass);
    }

    pub fn count(self: *Case) usize {
        return if (self.mode == .rms_fwht) self.shape.rows * self.shape.k else self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.mode == .rms_fwht) {
            for (want, mag, self.want_i8) |*w, *mg, v| {
                w.* = @floatFromInt(v);
                mg.* = 0.0;
            }
            return;
        }
        const nb = self.shape.k / 128;
        for (want, mag, self.want_f32, 0..) |*w, *mg, v, i| {
            w.* = @floatCast(v);
            var sum_mag: f64 = 0;
            for (self.terms[i * nb ..][0..nb]) |t| sum_mag += @abs(t);
            mg.* = sum_mag;
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const nb = self.shape.k / 128;
        for (out, 0..) |*o, i| o.* = sumOrder(self.terms[i * nb ..][0..nb], acc, order);
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        if (self.mode == .rms_fwht) {
            const got = self.rig.bytes(self.out_ref, self.want_i8.len);
            const sc_got = std.mem.bytesAsSlice(f32, self.rig.bytes(self.out_ref2, self.want_f32.len * 4));
            var nonfinite_seen: usize = 0;
            var finite_seen: usize = 0;
            for (sc_got, self.want_f32) |x, y| {
                if (!std.math.isFinite(y)) nonfinite_seen += 1 else finite_seen += 1;
                if (!matchF32Bits(x, y)) return "rmsnorm_fwht128 scale mismatch";
            }
            if (gate == .nonfinite and (nonfinite_seen == 0 or finite_seen == 0)) return "rmsnorm_fwht128 nonfinite proof missing";
            if (!std.mem.eql(u8, got, std.mem.sliceAsBytes(self.want_i8))) return "rmsnorm_fwht128 int8 mismatch";
            return null;
        }
        const got = std.mem.bytesAsSlice(f32, self.rig.bytes(self.out_ref, self.want_f32.len * 4));
        var nonfinite_seen: usize = 0;
        var finite_seen: usize = 0;
        for (got, self.want_f32) |x, y| {
            if (!std.math.isFinite(y)) nonfinite_seen += 1 else finite_seen += 1;
            if (!matchF32Bits(x, y)) return "hi6 output mismatch";
        }
        if (gate == .nonfinite and (nonfinite_seen == 0 or finite_seen == 0)) return "hi6 nonfinite proof missing";
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: std.ArrayList(*Case),

    pub fn create(a: std.mem.Allocator, device: M.Device, queue: M.Queue, list: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const self = try a.create(Suite);
        self.* = .{ .a = a, .cases = .empty };
        errdefer self.destroy();
        const specs = [_]struct { sym: [:0]const u8, mode: Mode, fault: Fault, need_nax: bool }{
            .{ .sym = "k_sioq_hi6_lut64_decode", .mode = .decode, .fault = .none, .need_nax = false },
            .{ .sym = "k_sioq_hi6_lut64_decode", .mode = .decode, .fault = .drop_last_block, .need_nax = false },
            .{ .sym = "k_sioq_hi6_lut64_prefill", .mode = .prefill, .fault = .none, .need_nax = true },
            .{ .sym = "k_sioq_hi6_lut64_prefill", .mode = .prefill, .fault = .drop_last_block, .need_nax = true },
            .{ .sym = "k_sioq_rmsnorm_fwht128_quant_i8_blk128", .mode = .rms_fwht, .fault = .none, .need_nax = false },
            .{ .sym = "k_sioq_rmsnorm_fwht128_quant_i8_blk128", .mode = .rms_fwht, .fault = .bad_scale, .need_nax = false },
        };
        for (specs) |sp| {
            if (sp.need_nax and !device.tensorUnits()) continue;
            if (only) |needle| {
                if (std.mem.indexOf(u8, sp.sym, needle) == null and std.mem.indexOf(u8, "sioq", needle) == null) continue;
            }
            const item = try a.create(Case);
            errdefer a.destroy(item);
            item.* = .{
                .a = a,
                .rig = .{ .a = a, .device = device, .queue = queue },
                .pipe = try pipelinePrecise(device, sources.core_sioq_hi6_lut64, sp.sym),
                .mode = sp.mode,
                .fault = sp.fault,
            };
            try self.cases.append(a, item);
            try list.append(a, item.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Suite) void {
        for (self.cases.items) |item| {
            item.deinit();
            self.a.destroy(item);
        }
        self.cases.deinit(self.a);
        self.a.destroy(self);
    }
};
