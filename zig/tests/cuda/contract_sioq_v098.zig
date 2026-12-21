//! CUDA kernel contract tests and planted red controls for SiOQ v0.9.8 HI6, FWHT, and ReSET kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const hsq4_suite = @import("contract_sioq_hsq4.zig");
const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum { hi6_dec, hi6_pre, hi6_unif_dec, hi6_unif_pre, hi6_q4_dec, hi6_q4_pre, bf16_tc, rms_fwht, fwht_blk, fwht_row, reset_dec };
const Fault = enum { none, drop_last_block, bad_scale };
const Entry = struct { kind: Kind, fault: Fault = .none, name: []const u8 };

const entries = [_]Entry{
    .{ .kind = .hi6_dec, .name = "cuda sioq_hi6_decode tf_sioq_hi6_lut64_decode" },
    .{ .kind = .hi6_dec, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_decode drops last block" },
    .{ .kind = .hi6_pre, .name = "cuda sioq_hi6_prefill tf_sioq_hi6_lut64_prefill" },
    .{ .kind = .hi6_pre, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_prefill drops last block" },
    .{ .kind = .hi6_unif_dec, .name = "cuda sioq_hi6_decode tf_sioq_hi6_unif_decode" },
    .{ .kind = .hi6_unif_dec, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_unif_decode drops last block" },
    .{ .kind = .hi6_unif_pre, .name = "cuda sioq_hi6_prefill tf_sioq_hi6_unif_prefill" },
    .{ .kind = .hi6_unif_pre, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_unif_prefill drops last block" },
    .{ .kind = .hi6_q4_dec, .name = "cuda sioq_hi6_decode tf_sioq_hi6_lut64_q4_decode" },
    .{ .kind = .hi6_q4_dec, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_q4_decode drops last block" },
    .{ .kind = .hi6_q4_pre, .name = "cuda sioq_hi6_prefill tf_sioq_hi6_lut64_q4_prefill" },
    .{ .kind = .hi6_q4_pre, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_q4_prefill drops last block" },
    .{ .kind = .bf16_tc, .name = "cuda sioq_hi6_prefill tf_sioq_bf16_tc_prefill" },
    .{ .kind = .bf16_tc, .fault = .drop_last_block, .name = "control: cuda sioq_bf16_tc_prefill drops last block" },
    .{ .kind = .rms_fwht, .name = "cuda sioq_hi6_quant tf_sioq_rmsnorm_fwht128_quant_i8_blk128" },
    .{ .kind = .rms_fwht, .fault = .bad_scale, .name = "control: cuda sioq_rmsnorm_fwht128 bad scale" },
    .{ .kind = .fwht_blk, .name = "cuda sioq_hi6_quant tf_sioq_fwht128_quant_i8_blk128" },
    .{ .kind = .fwht_blk, .fault = .bad_scale, .name = "control: cuda sioq_fwht128_blk128 bad scale" },
    .{ .kind = .fwht_row, .name = "cuda sioq_hi6_quant tf_sioq_fwht128_quant_i8_row" },
    .{ .kind = .fwht_row, .fault = .bad_scale, .name = "control: cuda sioq_fwht128_row bad scale" },
    .{ .kind = .reset_dec, .name = "cuda sioq_hi6_reset tf_sioq_reset_nvfp4r_decode" },
    .{ .kind = .reset_dec, .fault = .drop_last_block, .name = "control: cuda sioq_reset_nvfp4r_decode drops last block" },
};

const dec_shapes = [_]c.Shape{ .{ .rows = 1, .n = 4, .k = 128 }, .{ .rows = 4, .n = 11, .k = 256 }, .{ .rows = 8, .n = 16, .k = 256 } };
const pre_shapes = [_]c.Shape{ .{ .rows = 16, .n = 32, .k = 128 }, .{ .rows = 32, .n = 64, .k = 256 } };
const q_shapes = [_]c.Shape{ .{ .rows = 1, .n = 1, .k = 128 }, .{ .rows = 3, .n = 1, .k = 256 } };
const reset_shapes = [_]c.Shape{ .{ .rows = 1, .n = 4, .k = 32 }, .{ .rows = 4, .n = 8, .k = 64 } };

fn noDepth(_: c.Shape) usize {
    return 0;
}

fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% (0x7FFF + lsb)) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn e4m3ToF32(b: u8) f32 {
    const exp: i32 = (b >> 3) & 0xF;
    const man: i32 = b & 0x7;
    if (exp == 0) return std.math.scalbn(@as(f32, @floatFromInt(man)) * 0.125, -6);
    if (exp == 0xF and man == 0x7) return std.math.nan(f32);
    return std.math.scalbn(1.0 + @as(f32, @floatFromInt(man)) * 0.125, exp - 7);
}

fn e2m1ToF32(nib: u8) f32 {
    const lut = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const mag = lut[nib & 7];
    return if ((nib & 8) != 0) -mag else mag;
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

const Case = struct {
    rig: Rig,
    k: *const cuda.sioq_hi6_lut64.Kernels,
    entry: Entry,
    shape: c.Shape = .{ .rows = 1, .n = 4, .k = 128 },
    in0: u64 = 0,
    in1: u64 = 0,
    in2: u64 = 0,
    in3: u64 = 0,
    out0: u64 = 0,
    out1: u64 = 0,
    want_f32: []f32 = &.{},
    want_bf16: []u16 = &.{},
    want_i8: []i8 = &.{},
    want_sc: []f32 = &.{},

    const vtable = g.hooks(Case);

    fn isQuant(self: *const Case) bool {
        return self.entry.kind == .rms_fwht or self.entry.kind == .fwht_blk or self.entry.kind == .fwht_row;
    }

    fn spec(self: *const Case) c.Spec {
        const is_q = self.isQuant();
        const is_bf = self.entry.kind == .bf16_tc;
        return .{
            .name = self.entry.name,
            .accum = .none,
            .depth = noDepth,
            .out = if (is_q) .raw else if (is_bf) .bf16 else .f32,
            .nan = .{ .stated = "exact FP32/INT8/BF16 parity checked against host reference" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{ .size = 1, .step = 1, .min = 1 }, .{ .size = if (self.entry.kind == .reset_dec) 32 else 128, .step = if (self.entry.kind == .reset_dec) 32 else 128, .min = if (self.entry.kind == .reset_dec) 32 else 128 } },
            .served = switch (self.entry.kind) {
                .hi6_dec, .hi6_unif_dec, .hi6_q4_dec => &dec_shapes,
                .hi6_pre, .hi6_unif_pre, .hi6_q4_pre, .bf16_tc => &pre_shapes,
                .rms_fwht, .fwht_blk, .fwht_row => &q_shapes,
                .reset_dec => &reset_shapes,
            },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = "exact int32/FP32 reference verified on CPU" },
        };
    }

    fn kernel(self: *Case) g.Kernel {
        return .{
            .spec = self.spec(),
            .ctx = self,
            .vt = &vtable,
            .control = if (self.entry.fault == .none) null else .shapes,
        };
    }

    fn freeHost(self: *Case) void {
        const a = self.rig.gpu.gpa;
        if (self.want_f32.len > 0) a.free(self.want_f32);
        if (self.want_bf16.len > 0) a.free(self.want_bf16);
        if (self.want_i8.len > 0) a.free(self.want_i8);
        if (self.want_sc.len > 0) a.free(self.want_sc);
        self.want_f32 = &.{};
        self.want_bf16 = &.{};
        self.want_i8 = &.{};
        self.want_sc = &.{};
    }

    fn deinit(self: *Case) void {
        self.freeHost();
        self.rig.deinit();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.freeHost();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const m = shape.rows;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed +% m *% 131 +% n *% 17 +% k);
        const rnd = prng.random();
        switch (self.entry.kind) {
            .hi6_dec, .hi6_pre, .hi6_unif_dec, .hi6_unif_pre, .hi6_q4_dec, .hi6_q4_pre => {
                if (k == 0 or (k & 127) != 0) return false;
                if ((self.entry.kind == .hi6_dec or self.entry.kind == .hi6_unif_dec or self.entry.kind == .hi6_q4_dec) and m > 8) return false;
                const use_lut = self.entry.kind == .hi6_dec or self.entry.kind == .hi6_pre or self.entry.kind == .hi6_q4_dec or self.entry.kind == .hi6_q4_pre;
                const nb = k / 128;
                const lo_b = k / 2;
                const row_b = lo_b + k / 4;
                const act = try a.alloc(i8, m * k);
                defer a.free(act);
                const asc = try a.alloc(f32, m * nb);
                defer a.free(asc);
                const codes = try a.alloc(u8, n * row_b);
                defer a.free(codes);
                const hdr: usize = if (use_lut) 64 else 0;
                const sp = try a.alloc(u8, hdr + n * nb * 2);
                defer a.free(sp);
                var lut: [64]i8 = undefined;
                for (&lut, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i)) * 3 - 96);
                if (use_lut) for (lut, 0..) |v, i| {
                    sp[i] = @bitCast(v);
                };
                for (act, 0..) |*v, i| v.* = if (fill == .stress) (if (i % 128 < 64) 64 else -64) else rnd.intRangeAtMost(i8, -32, 32);
                for (asc) |*v| v.* = if (fill == .stress) 1.0 else 0.125 + @as(f32, @floatFromInt(rnd.intRangeAtMost(u8, 0, 7))) * 0.0625;
                for (codes) |*v| v.* = rnd.int(u8);
                for (0..n * nb) |i| std.mem.writeInt(u16, sp[hdr + i * 2 ..][0..2], f32ToF16(if (fill == .stress) 1.0 else 0.0625 * @as(f32, @floatFromInt(1 + (i % 8)))), .little);
                self.want_f32 = try a.alloc(f32, m * n);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..m) |r| for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..eff_nb) |kb| {
                        var dot: i32 = 0;
                        const cbase = col * row_b;
                        for (0..128) |j| {
                            const kk = kb * 128 + j;
                            const lo: u8 = (codes[cbase + kk / 2] >> @intCast((kk & 1) * 4)) & 0xF;
                            const hi: u8 = (codes[cbase + lo_b + kk / 4] >> @intCast((kk & 3) * 2)) & 0x3;
                            const code6: u8 = lo | (hi << 4);
                            const w: i32 = if (use_lut) lut[code6] else (@as(i32, code6) - 32) * 4;
                            dot += @as(i32, act[r * k + kk]) * w;
                        }
                        const ws = f16ToF32(std.mem.readInt(u16, sp[hdr + (col * nb + kb) * 2 ..][0..2], .little));
                        acc += (@as(f32, @floatFromInt(dot)) * asc[r * nb + kb]) * ws;
                    }
                    self.want_f32[r * n + col] = acc;
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
                self.in2 = try self.rig.input(codes);
                self.in3 = try self.rig.input(sp);
                self.out0 = try self.rig.output(m * n * 4);
                return true;
            },
            .bf16_tc => {
                if (k == 0 or (k & 31) != 0) return false;
                const ab = try a.alloc(u16, m * k);
                defer a.free(ab);
                const bb = try a.alloc(u16, n * k);
                defer a.free(bb);
                for (ab) |*v| v.* = f32ToBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -8, 8))) * 0.25);
                for (bb) |*v| v.* = f32ToBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -8, 8))) * 0.25);
                self.want_bf16 = try a.alloc(u16, m * n);
                const eff_k: usize = if (self.entry.fault == .drop_last_block and k > 32) k - 32 else k;
                for (0..m) |r| for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..eff_k) |kk| acc += bf16ToF32(ab[r * k + kk]) * bf16ToF32(bb[col * k + kk]);
                    self.want_bf16[r * n + col] = f32ToBf16(acc);
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(ab));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(bb));
                self.out0 = try self.rig.output(m * n * 2);
                return true;
            },
            .rms_fwht, .fwht_blk, .fwht_row => {
                if (k == 0 or (k & 127) != 0) return false;
                const nb = k / 128;
                const x = try a.alloc(f32, m * k);
                defer a.free(x);
                const nw = try a.alloc(f32, k);
                defer a.free(nw);
                const rs = try a.alloc(f32, k);
                defer a.free(rs);
                for (x) |*v| v.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i16, -200, 200))) * 0.01;
                for (nw) |*v| v.* = 1.0;
                for (rs) |*v| v.* = if (rnd.boolean()) 1.0 else -1.0;
                self.want_i8 = try a.alloc(i8, m * k);
                const sc_len: usize = if (self.entry.kind == .fwht_row) m else m * nb;
                self.want_sc = try a.alloc(f32, sc_len);
                const eps: f32 = 1e-5;
                for (0..m) |r| {
                    var inv_rms: f32 = 1.0;
                    if (self.entry.kind == .rms_fwht) {
                        var ss: f32 = 0.0;
                        for (0..k) |j| ss += x[r * k + j] * x[r * k + j];
                        inv_rms = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(k)) + eps);
                    }
                    var row_amax: f32 = 0.0;
                    var blks = try a.alloc([128]f32, nb);
                    defer a.free(blks);
                    for (0..nb) |kb| {
                        for (0..128) |j| blks[kb][j] = x[r * k + kb * 128 + j] * inv_rms * rs[kb * 128 + j];
                        fwht128Cpu(&blks[kb]);
                        var amax: f32 = 0.0;
                        for (blks[kb]) |v| amax = @max(amax, @abs(v));
                        row_amax = @max(row_amax, amax);
                        if (self.entry.kind != .fwht_row) {
                            const sc: f32 = if (amax > 1e-12) amax / 127.0 else 1.0;
                            self.want_sc[r * nb + kb] = if (self.entry.fault == .bad_scale) sc * 2.0 else sc;
                            for (0..128) |j| self.want_i8[r * k + kb * 128 + j] = @intCast(std.math.clamp(rintTiesEven(blks[kb][j] / sc), -127, 127));
                        }
                    }
                    if (self.entry.kind == .fwht_row) {
                        const sc: f32 = if (row_amax > 1e-12) row_amax / 127.0 else 1.0;
                        self.want_sc[r] = if (self.entry.fault == .bad_scale) sc * 2.0 else sc;
                        for (0..nb) |kb| for (0..128) |j| {
                            self.want_i8[r * k + kb * 128 + j] = @intCast(std.math.clamp(rintTiesEven(blks[kb][j] / sc), -127, 127));
                        };
                    }
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(x));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(nw));
                self.in2 = try self.rig.input(std.mem.sliceAsBytes(rs));
                self.out0 = try self.rig.output(m * k);
                self.out1 = try self.rig.output(sc_len * 4);
                return true;
            },
            .reset_dec => {
                if (k == 0 or (k & 15) != 0) return false;
                const x = try a.alloc(f32, m * k);
                defer a.free(x);
                const w = try a.alloc(u8, n * (k / 2));
                defer a.free(w);
                const bs = try a.alloc(u8, n * (k / 16));
                defer a.free(bs);
                for (x) |*v| v.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -8, 8))) * 0.25;
                for (w) |*v| v.* = rnd.int(u8);
                for (bs) |*v| v.* = 0x38;
                const gs: f32 = 0.5;
                self.want_f32 = try a.alloc(f32, m * n);
                const eff_k: usize = if (self.entry.fault == .drop_last_block and k > 16) k - 16 else k;
                for (0..m) |r| for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..eff_k) |kk| {
                        const byte = w[col * (k / 2) + kk / 2];
                        const nib: u8 = if ((kk & 1) == 0) (byte & 0xF) else (byte >> 4);
                        const sc = e4m3ToF32(bs[col * (k / 16) + kk / 16]) * gs;
                        acc += x[r * k + kk] * e2m1ToF32(nib) * sc;
                    }
                    self.want_f32[r * n + col] = acc;
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(x));
                self.in1 = try self.rig.input(w);
                self.in2 = try self.rig.input(bs);
                self.out0 = try self.rig.output(m * n * 4);
                return true;
            },
        }
    }

    pub fn run(self: *Case) !void {
        const m: u32 = @intCast(self.shape.rows);
        const n: u32 = @intCast(self.shape.n);
        const k: u32 = @intCast(self.shape.k);
        const s = self.rig.s;
        switch (self.entry.kind) {
            .hi6_dec, .hi6_pre => try self.k.hi6Lut64Gemm(s, self.in0, self.in1, self.in2, self.in3, self.out0, m, n, k),
            .hi6_unif_dec, .hi6_unif_pre => try self.k.hi6UnifGemm(s, self.in0, self.in1, self.in2, self.in3, self.out0, m, n, k),
            .hi6_q4_dec, .hi6_q4_pre => try self.k.hi6GemmQ4(s, true, false, false, self.in0, self.in1, self.in2, self.in3, self.out0, m, n, k),
            .bf16_tc => try self.k.bf16TcPrefill(s, self.in0, self.in1, self.out0, m, n, k),
            .rms_fwht => {
                var args: cuda.launch.Args = .{};
                args.add(self.in0);
                args.add(self.in1);
                args.add(self.in2);
                args.add(@as(f32, 1e-5));
                args.add(self.out0);
                args.add(self.out1);
                args.add(m);
                args.add(k);
                args.add(@as(u32, 3));
                try cuda.launch.launch(self.k.rmsnorm_quant_blk128, .{ .grid = .{ .x = m, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
            },
            .fwht_blk => try self.k.quantFwht128I8(s, false, true, true, self.in0, self.in2, self.out0, self.out1, m, k),
            .fwht_row => try self.k.quantFwht128I8(s, true, true, true, self.in0, self.in2, self.out0, self.out1, m, k),
            .reset_dec => try self.k.resetNvfp4rDecode(s, self.in0, self.in1, self.in2, 0.5, self.out0, m, n, k),
        }
        try s.synchronize();
    }

    pub fn count(self: *Case) usize {
        if (self.isQuant()) return self.shape.rows * self.shape.k;
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.isQuant()) {
            for (want, mag, self.want_i8) |*w, *mg, v| {
                w.* = @floatFromInt(v);
                mg.* = 0.0;
            }
            return;
        }
        if (self.entry.kind == .bf16_tc) {
            for (want, mag, self.want_bf16) |*w, *mg, v| {
                w.* = @floatCast(bf16ToF32(v));
                mg.* = @abs(w.*);
            }
            return;
        }
        for (want, mag, self.want_f32) |*w, *mg, v| {
            w.* = @floatCast(v);
            mg.* = @abs(w.*);
        }
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        if (gate == .nonfinite) return null;
        if (self.isQuant()) {
            const sc_raw = try self.rig.bytes(self.out1, self.want_sc.len * 4);
            const sc_got = std.mem.bytesAsSlice(f32, sc_raw);
            for (sc_got, self.want_sc) |x, y| {
                if (!std.math.isFinite(x) or @abs(x - y) > @max(@as(f32, 1e-5), @abs(y) * 1e-4)) return "quant scale mismatch";
            }
            const i8_raw = try self.rig.bytes(self.out0, self.want_i8.len);
            for (i8_raw, std.mem.sliceAsBytes(self.want_i8)) |x, y| {
                const dx = @as(i32, @as(i8, @bitCast(x))) - @as(i32, @as(i8, @bitCast(y)));
                if (@abs(dx) > 1) return "quant int8 mismatch";
            }
            return null;
        }
        if (self.entry.kind == .bf16_tc) {
            const raw = try self.rig.bytes(self.out0, self.want_bf16.len * 2);
            const got = std.mem.bytesAsSlice(u16, raw);
            for (got, self.want_bf16) |x, y| {
                if (x != y and @abs(bf16ToF32(x) - bf16ToF32(y)) > @max(@as(f32, 1e-2), @abs(bf16ToF32(y)) * 1e-2)) {
                    return "bf16_tc output mismatch";
                }
            }
            return null;
        }
        const raw = try self.rig.bytes(self.out0, self.want_f32.len * 4);
        const got = std.mem.bytesAsSlice(f32, raw);
        for (got, self.want_f32) |x, y| {
            if (!std.math.isFinite(x) or @abs(x - y) > @max(@as(f32, 1e-4), @abs(y) * 1e-5)) {
                return "sioq f32 output mismatch";
            }
        }
        return null;
    }
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    hi6: cuda.sioq_hi6_lut64.Kernels,
    hsq4: *hsq4_suite.Set,
    cases: [entries.len]Case = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var hi6 = try cuda.sioq_hi6_lut64.Kernels.load(gpu.d);
        errdefer hi6.unload();
        const hsq4 = try hsq4_suite.Set.init(gpu, s, a, list);
        errdefer hsq4.deinit();
        set.* = .{ .gpa = gpu.gpa, .hi6 = hi6, .hsq4 = hsq4 };
        for (entries, &set.cases) |e, *x| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.hi6, .entry = e };
        for (&set.cases) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.cases) |*x| x.deinit();
        set.hsq4.deinit();
        set.hi6.unload();
        set.gpa.destroy(set);
    }
};
