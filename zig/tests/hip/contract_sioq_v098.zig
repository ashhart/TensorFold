//! HIP kernel contract entry for SiOQ v0.9.8 (HI6_LUT64, HI6 unif, HSQ4_GAUSS_G16, cast, concat, FWHT-128 quant).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("contract_sioq_v098_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const hsq4_tab = ref.hsq4_tab;
const noDepth = ref.noDepth;
const k128Depth = ref.k128Depth;
const f16ToF32 = ref.f16ToF32;
const f32ToF16 = ref.f32ToF16;
const f32ToBf16 = ref.f32ToBf16;
const bf16ToF32 = ref.bf16ToF32;
const fwht128Cpu = ref.fwht128Cpu;
const quantI8 = ref.quantI8;
const sumOrder = ref.sumOrder;
const matchF32 = ref.matchF32;
const matchBf16 = ref.matchBf16;

const Kind = enum { hi6_dec1, hi6_dec4, hi6_dec8, hi6_unif1, hi6_unif4, hi6_unif8, hsq4_dec1, hsq4_dec4, hsq4_dec8, hsq4_blk1, hsq4_blk4, hsq4_blk8, f32_to_bf16, concat_bf16, fwht_blk, fwht_row };
const Fault = enum { none, drop_last_block, bad_val };
const Entry = struct { kind: Kind, fault: Fault = .none, name: []const u8 };

const entries = [_]Entry{
    .{ .kind = .hi6_dec1, .name = "hip sioq_v098 tf_hip_sioq_hi6_lut64_decode_m1" },
    .{ .kind = .hi6_dec1, .fault = .drop_last_block, .name = "control: hip sioq_hi6_lut64_decode_m1 drops last block" },
    .{ .kind = .hi6_dec4, .name = "hip sioq_v098 tf_hip_sioq_hi6_lut64_decode_m4" },
    .{ .kind = .hi6_dec8, .name = "hip sioq_v098 tf_hip_sioq_hi6_lut64_decode_m8" },
    .{ .kind = .hi6_unif1, .name = "hip sioq_v098 tf_hip_sioq_hi6_unif_decode_m1" },
    .{ .kind = .hi6_unif1, .fault = .drop_last_block, .name = "control: hip sioq_hi6_unif_decode_m1 drops last block" },
    .{ .kind = .hi6_unif4, .name = "hip sioq_v098 tf_hip_sioq_hi6_unif_decode_m4" },
    .{ .kind = .hi6_unif8, .name = "hip sioq_v098 tf_hip_sioq_hi6_unif_decode_m8" },
    .{ .kind = .hsq4_dec1, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_decode_m1" },
    .{ .kind = .hsq4_dec1, .fault = .drop_last_block, .name = "control: hip sioq_hsq4_g16_decode_m1 drops last block" },
    .{ .kind = .hsq4_dec4, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_decode_m4" },
    .{ .kind = .hsq4_dec8, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_decode_m8" },
    .{ .kind = .hsq4_blk1, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_decode_blk128_m1" },
    .{ .kind = .hsq4_blk4, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_decode_blk128_m4" },
    .{ .kind = .hsq4_blk8, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_decode_blk128_m8" },
    .{ .kind = .f32_to_bf16, .name = "hip sioq_v098 tf_hip_sioq_f32_to_bf16" },
    .{ .kind = .f32_to_bf16, .fault = .bad_val, .name = "control: hip sioq_f32_to_bf16 wrong value" },
    .{ .kind = .concat_bf16, .name = "hip sioq_v098 tf_hip_sioq_concat_cols_bf16" },
    .{ .kind = .fwht_blk, .name = "hip sioq_v098 tf_hip_sioq_fwht128_quant_i8_blk128" },
    .{ .kind = .fwht_row, .name = "hip sioq_v098 tf_hip_sioq_fwht128_quant_i8_row" },
};

const dec1_shapes = [_]c.Shape{ .{ .rows = 1, .n = 4, .k = 128 }, .{ .rows = 1, .n = 11, .k = 512 } };
const dec4_shapes = [_]c.Shape{ .{ .rows = 4, .n = 9, .k = 128 }, .{ .rows = 4, .n = 17, .k = 512 } };
const dec8_shapes = [_]c.Shape{ .{ .rows = 8, .n = 9, .k = 128 }, .{ .rows = 8, .n = 65, .k = 512 } };
const cast_shapes = [_]c.Shape{ .{ .rows = 1, .n = 33, .k = 1 }, .{ .rows = 1, .n = 257, .k = 1 } };
const cat_shapes = [_]c.Shape{ .{ .rows = 3, .n = 12, .k = 1 }, .{ .rows = 5, .n = 20, .k = 1 } };
const q_shapes = [_]c.Shape{ .{ .rows = 4, .n = 1, .k = 128 }, .{ .rows = 5, .n = 1, .k = 384 } };

const Fns = struct {
    hi6_1: hip.Function,
    hi6_4: hip.Function,
    hi6_8: hip.Function,
    unif_1: hip.Function,
    unif_4: hip.Function,
    unif_8: hip.Function,
    hsq4_1: hip.Function,
    hsq4_4: hip.Function,
    hsq4_8: hip.Function,
    blk_1: hip.Function,
    blk_4: hip.Function,
    blk_8: hip.Function,
    cast: hip.Function,
    concat: hip.Function,
    q_blk: hip.Function,
    q_row: hip.Function,
};

const Case = struct {
    rig: Rig,
    fns: Fns,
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
    terms: []f64 = &.{},

    const vtable = g.hooks(Case);

    fn isQuant(self: *const Case) bool {
        return self.entry.kind == .fwht_blk or self.entry.kind == .fwht_row;
    }
    fn isF32Accum(self: *const Case) bool {
        return switch (self.entry.kind) {
            .hi6_dec1, .hi6_dec4, .hi6_dec8, .hi6_unif1, .hi6_unif4, .hi6_unif8, .hsq4_blk1, .hsq4_blk4, .hsq4_blk8 => true,
            else => false,
        };
    }
    fn spec(self: *const Case) c.Spec {
        const is_q = self.isQuant();
        const is_bf = self.entry.kind == .f32_to_bf16 or self.entry.kind == .concat_bf16;
        const is_hi = self.isF32Accum();
        const col_tile: usize = switch (self.entry.kind) {
            .hi6_dec4, .hi6_dec8 => 64,
            .hi6_dec1, .hi6_unif1, .hi6_unif4, .hi6_unif8, .hsq4_dec1, .hsq4_dec4, .hsq4_dec8, .hsq4_blk1, .hsq4_blk4, .hsq4_blk8 => 4,
            else => 1,
        };
        return .{
            .name = self.entry.name,
            .accum = if (is_hi) .f32 else .none,
            .depth = if (is_hi) k128Depth else noDepth,
            .out = if (is_q) .raw else if (is_bf) .bf16 else .f32,
            .nan = .{ .stated = if (is_q)
                "any NaN, +Inf, or -Inf in block/row yields NAN scale and finite-safe 0 codes"
            else
                "NaN, +Inf, and -Inf propagate per IEEE FP32/BF16; finite outputs match bit-exact" },
            .tiles = .{
                .{ .size = 1, .step = 1, .min = 1 },
                .{ .size = col_tile, .step = 1, .min = 1 },
                .{ .size = if (self.entry.kind == .f32_to_bf16 or self.entry.kind == .concat_bf16) 0 else 128, .step = 128, .min = 128 },
            },
            .served = switch (self.entry.kind) {
                .hi6_dec1, .hi6_unif1, .hsq4_dec1, .hsq4_blk1 => &dec1_shapes,
                .hi6_dec4, .hi6_unif4, .hsq4_dec4, .hsq4_blk4 => &dec4_shapes,
                .hi6_dec8, .hi6_unif8, .hsq4_dec8, .hsq4_blk8 => &dec8_shapes,
                .f32_to_bf16 => &cast_shapes,
                .concat_bf16 => &cat_shapes,
                .fwht_blk, .fwht_row => &q_shapes,
            },
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "blk128 FP32 sums stay exact while FP16/BF16 miss" },
        };
    }

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vtable, .control = if (self.entry.fault == .none) null else .shapes };
    }

    fn freeHost(self: *Case) void {
        inline for (.{ "want_f32", "want_bf16", "want_i8", "want_sc", "terms" }) |f| {
            if (@field(self, f).len > 0) self.rig.a.free(@field(self, f));
            @field(self, f) = &.{};
        }
    }

    fn deinit(self: *Case) void {
        self.freeHost();
        self.rig.deinit();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.freeHost();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        const m = shape.rows;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed +% m *% 37 +% n *% 17 +% k);
        const rnd = prng.random();
        switch (self.entry.kind) {
            .hi6_dec1, .hi6_dec4, .hi6_dec8, .hi6_unif1, .hi6_unif4, .hi6_unif8 => {
                if (k == 0 or (k & 127) != 0) return false;
                const use_lut = self.entry.kind == .hi6_dec1 or self.entry.kind == .hi6_dec4 or self.entry.kind == .hi6_dec8;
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
                if (fill == .stress) {
                    for (&lut) |*v| v.* = 1;
                    @memset(codes, if (use_lut) 0 else 0x11);
                } else {
                    for (&lut, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i)) * 3 - 96);
                    for (codes) |*v| v.* = rnd.int(u8);
                }
                if (use_lut) for (lut, 0..) |v, i| {
                    sp[i] = @bitCast(v);
                };
                for (0..m) |r| for (0..nb) |kb| {
                    const av: i8 = if (fill == .stress) (if (kb == 0) 64 else if (kb + 1 == nb) -64 else 1) else 0;
                    for (0..128) |j| act[r * k + kb * 128 + j] = if (fill == .stress) av else rnd.intRangeAtMost(i8, -32, 32);
                    asc[r * nb + kb] = if (fill == .stress) (if (kb == 0 or kb + 1 == nb) 256.0 else 1.0) else 0.25;
                };
                if (fill == .nonfinite) {
                    if (m >= 3) {
                        asc[0] = std.math.nan(f32);
                        asc[nb] = std.math.inf(f32);
                        asc[2 * nb] = -std.math.inf(f32);
                    } else {
                        std.mem.writeInt(u16, sp[hdr..][0..2], f32ToF16(std.math.nan(f32)), .little);
                        if (n >= 3) {
                            std.mem.writeInt(u16, sp[hdr + nb * 2 ..][0..2], f32ToF16(std.math.inf(f32)), .little);
                            std.mem.writeInt(u16, sp[hdr + 2 * nb * 2 ..][0..2], f32ToF16(-std.math.inf(f32)), .little);
                        }
                    }
                }
                for (0..n * nb) |i| {
                    if (fill == .nonfinite and m < 3 and (i == 0 or i == nb or i == 2 * nb)) continue;
                    std.mem.writeInt(u16, sp[hdr + i * 2 ..][0..2], f32ToF16(if (fill == .stress) 1.0 else 0.125), .little);
                }
                self.want_f32 = try a.alloc(f32, m * n);
                self.terms = try a.alloc(f64, m * n * nb);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..m) |r| for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..eff_nb) |kb| {
                        var dot: i32 = 0;
                        for (0..128) |j| {
                            const kk = kb * 128 + j;
                            const lo: u8 = (codes[col * row_b + kk / 2] >> @intCast((kk & 1) * 4)) & 0xF;
                            const hi: u8 = (codes[col * row_b + lo_b + kk / 4] >> @intCast((kk & 3) * 2)) & 0x3;
                            const w: i32 = if (use_lut) lut[lo | (hi << 4)] else (@as(i32, lo | (hi << 4)) - 32) * 4;
                            dot += @as(i32, act[r * k + kk]) * w;
                        }
                        const ws = f16ToF32(std.mem.readInt(u16, sp[hdr + (col * nb + kb) * 2 ..][0..2], .little));
                        const t = (@as(f32, @floatFromInt(dot)) * asc[r * nb + kb]) * ws;
                        self.terms[(r * n + col) * nb + kb] = @floatCast(t);
                        acc += t;
                    }
                    if (eff_nb < nb) for (eff_nb..nb) |kb| {
                        self.terms[(r * n + col) * nb + kb] = 0;
                    };
                    self.want_f32[r * n + col] = acc;
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
                self.in2 = try self.rig.input(codes);
                self.in3 = try self.rig.input(sp);
                self.out0 = try self.rig.output(m * n * 4);
                return true;
            },
            .hsq4_dec1, .hsq4_dec4, .hsq4_dec8, .hsq4_blk1, .hsq4_blk4, .hsq4_blk8 => {
                if (k == 0 or (k & 127) != 0) return false;
                const is_blk = self.entry.kind == .hsq4_blk1 or self.entry.kind == .hsq4_blk4 or self.entry.kind == .hsq4_blk8;
                const nb = k / 128;
                const act = try a.alloc(i8, m * k);
                defer a.free(act);
                const asc = try a.alloc(f32, if (is_blk) m * nb else m);
                defer a.free(asc);
                const codes = try a.alloc(u8, n * (k / 2));
                defer a.free(codes);
                const sub_b = k / 32;
                const hsc = try a.alloc(u8, n * 2 + n * sub_b);
                defer a.free(hsc);
                if (fill == .stress and is_blk) {
                    @memset(codes, 0x99);
                    @memset(hsc[n * 2 ..], 0x00);
                    for (0..n) |col| std.mem.writeInt(u16, hsc[col * 2 ..][0..2], f32ToF16(1.0), .little);
                    for (0..m) |r| for (0..nb) |kb| {
                        const av: i8 = if (kb == 0) 64 else if (kb + 1 == nb) -64 else 1;
                        for (0..128) |j| act[r * k + kb * 128 + j] = av;
                        asc[r * nb + kb] = if (kb == 0 or kb + 1 == nb) 256.0 else 1.0;
                    };
                } else {
                    for (act) |*v| v.* = rnd.intRangeAtMost(i8, -24, 24);
                    for (asc) |*v| v.* = 0.25;
                    for (codes) |*v| v.* = rnd.int(u8);
                    for (0..n) |col| std.mem.writeInt(u16, hsc[col * 2 ..][0..2], f32ToF16(0.125), .little);
                    for (hsc[n * 2 ..]) |*v| v.* = rnd.int(u8);
                }
                if (fill == .nonfinite) {
                    std.mem.writeInt(u16, hsc[0..2], f32ToF16(std.math.nan(f32)), .little);
                    if (n >= 3) {
                        std.mem.writeInt(u16, hsc[2..4], f32ToF16(std.math.inf(f32)), .little);
                        std.mem.writeInt(u16, hsc[4..6], f32ToF16(-std.math.inf(f32)), .little);
                    }
                }
                self.want_f32 = try a.alloc(f32, m * n);
                self.terms = try a.alloc(f64, m * n * nb);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..m) |r| for (0..n) |col| {
                    var facc: f32 = 0.0;
                    var iacc: i32 = 0;
                    for (0..eff_nb) |kb| {
                        var dot: i32 = 0;
                        for (0..128) |j| {
                            const kk = kb * 128 + j;
                            const cb = codes[col * (k / 2) + kk / 2];
                            const q4: u8 = if ((kk & 1) == 0) (cb & 0xF) else (cb >> 4);
                            const sb = hsc[n * 2 + col * sub_b + kk / 32];
                            const mg4: u8 = if (((kk / 16) & 1) == 0) (sb & 0xF) else (sb >> 4);
                            dot += @as(i32, act[r * k + kk]) * hsq4_tab[(@as(usize, mg4) << 4) | q4];
                        }
                        if (is_blk) {
                            const t = @as(f32, @floatFromInt(dot)) * asc[r * nb + kb];
                            self.terms[(r * n + col) * nb + kb] = @floatCast(t);
                            facc += t;
                        } else {
                            iacc += dot;
                        }
                    }
                    if (eff_nb < nb) for (eff_nb..nb) |kb| {
                        self.terms[(r * n + col) * nb + kb] = 0;
                    };
                    const ws = f16ToF32(std.mem.readInt(u16, hsc[col * 2 ..][0..2], .little));
                    self.want_f32[r * n + col] = if (is_blk) facc * ws else (@as(f32, @floatFromInt(iacc)) * asc[r]) * ws;
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
                self.in2 = try self.rig.input(codes);
                self.in3 = try self.rig.input(hsc);
                self.out0 = try self.rig.output(m * n * 4);
                return true;
            },
            .f32_to_bf16 => {
                const total = m * n;
                const src = try a.alloc(f32, total);
                defer a.free(src);
                self.want_bf16 = try a.alloc(u16, total);
                for (src, 0..) |*x, i| {
                    x.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i16, -200, 200))) * 0.125;
                    if (fill == .nonfinite and i == 0) x.* = std.math.nan(f32);
                    if (fill == .nonfinite and i == 1) x.* = std.math.inf(f32);
                    if (fill == .nonfinite and i == 2) x.* = -std.math.inf(f32);
                    self.want_bf16[i] = f32ToBf16(if (self.entry.fault == .bad_val) x.* + 4.0 else x.*);
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(src));
                self.out0 = try self.rig.output(total * 2);
                return true;
            },
            .concat_bf16 => {
                const ca = n / 2;
                const cb = n - ca;
                const aa = try a.alloc(u16, m * ca);
                defer a.free(aa);
                const bb = try a.alloc(u16, m * cb);
                defer a.free(bb);
                for (aa) |*v| v.* = f32ToBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -32, 32))) * 0.5);
                for (bb) |*v| v.* = f32ToBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -32, 32))) * 0.5);
                if (fill == .nonfinite and m >= 3 and ca > 0 and cb > 0) {
                    aa[0] = f32ToBf16(std.math.nan(f32));
                    bb[0] = f32ToBf16(std.math.inf(f32));
                    aa[ca] = f32ToBf16(-std.math.inf(f32));
                }
                self.want_bf16 = try a.alloc(u16, m * n);
                for (0..m) |r| {
                    @memcpy(self.want_bf16[r * n ..][0..ca], aa[r * ca ..][0..ca]);
                    @memcpy(self.want_bf16[r * n + ca ..][0..cb], bb[r * cb ..][0..cb]);
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(aa));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(bb));
                self.out0 = try self.rig.output(m * n * 2);
                return true;
            },
            .fwht_blk, .fwht_row => {
                if (k == 0 or (k & 127) != 0) return false;
                const nb = k / 128;
                const x = try a.alloc(f32, m * k);
                defer a.free(x);
                const rs = try a.alloc(f32, k);
                defer a.free(rs);
                for (x) |*v| v.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i16, -200, 200))) * 0.01;
                for (rs) |*v| v.* = if (rnd.boolean()) 1.0 else -1.0;
                if (fill == .nonfinite and m >= 4) {
                    x[0] = std.math.nan(f32);
                    x[k] = std.math.inf(f32);
                    x[2 * k] = -std.math.inf(f32);
                }
                self.want_i8 = try a.alloc(i8, m * k);
                const sc_len: usize = if (self.entry.kind == .fwht_row) m else m * nb;
                self.want_sc = try a.alloc(f32, sc_len);
                for (0..m) |r| {
                    var row_amax: f32 = 0.0;
                    var row_nf = false;
                    var blks = try a.alloc([128]f32, nb);
                    defer a.free(blks);
                    for (0..nb) |kb| {
                        for (0..128) |j| blks[kb][j] = x[r * k + kb * 128 + j] * rs[kb * 128 + j];
                        fwht128Cpu(&blks[kb]);
                        var blk_nf = false;
                        var amax: f32 = 0.0;
                        for (blks[kb]) |v| {
                            if (!std.math.isFinite(v)) blk_nf = true;
                            amax = @max(amax, @abs(v));
                        }
                        row_nf = row_nf or blk_nf;
                        row_amax = @max(row_amax, amax);
                        if (self.entry.kind == .fwht_blk) {
                            const sc: f32 = if (blk_nf or !std.math.isFinite(amax)) std.math.nan(f32) else if (amax > 1e-12) amax / 127.0 else 1.0;
                            self.want_sc[r * nb + kb] = sc;
                            const inv_sc = 1.0 / sc;
                            for (0..128) |j| self.want_i8[r * k + kb * 128 + j] = quantI8(blks[kb][j] * inv_sc);
                        }
                    }
                    if (self.entry.kind == .fwht_row) {
                        const sc: f32 = if (row_nf or !std.math.isFinite(row_amax)) std.math.nan(f32) else if (row_amax > 1e-12) row_amax / 127.0 else 1.0;
                        self.want_sc[r] = sc;
                        const inv_sc = 1.0 / sc;
                        for (0..nb) |kb| for (0..128) |j| {
                            self.want_i8[r * k + kb * 128 + j] = quantI8(blks[kb][j] * inv_sc);
                        };
                    }
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(x));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(rs));
                self.out0 = try self.rig.output(m * k);
                self.out1 = try self.rig.output(sc_len * 4);
                return true;
            },
        }
    }

    pub fn run(self: *Case) !void {
        const m: u32 = @intCast(self.shape.rows);
        const n: u32 = @intCast(self.shape.n);
        const k: u32 = @intCast(self.shape.k);
        var args: hip.launch.Args = .{};
        if (self.entry.kind == .f32_to_bf16) {
            const total: u64 = @as(u64, m) * @as(u64, n);
            try args.add(self.in0);
            try args.add(self.out0);
            try args.add(total);
            try hip.launch.launch(self.fns.cast, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &args);
        } else if (self.entry.kind == .concat_bf16) {
            const ca: u32 = n / 2;
            const cb: u32 = n - ca;
            try args.add(self.in0);
            try args.add(self.in1);
            try args.add(self.out0);
            try args.add(m);
            try args.add(ca);
            try args.add(cb);
            try hip.launch.launch(self.fns.concat, .{ .grid = .{ .x = (m * n + 255) / 256 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        } else if (self.isQuant()) {
            try args.add(self.in0);
            try args.add(self.in1);
            try args.add(self.out0);
            try args.add(self.out1);
            try args.add(m);
            try args.add(k);
            try args.add(@as(u32, 0));
            const f = if (self.entry.kind == .fwht_blk) self.fns.q_blk else self.fns.q_row;
            try hip.launch.launch(f, .{ .grid = .{ .x = m }, .block = .{ .x = 128 } }, self.rig.s, &args);
        } else {
            const mt: u32 = switch (self.entry.kind) {
                .hi6_dec1, .hi6_unif1, .hsq4_dec1, .hsq4_blk1 => 1,
                .hi6_dec4, .hi6_unif4, .hsq4_dec4, .hsq4_blk4 => 4,
                else => 8,
            };
            const per_row = self.entry.kind == .hsq4_dec1 or self.entry.kind == .hsq4_dec4 or self.entry.kind == .hsq4_dec8;
            const f = switch (self.entry.kind) {
                .hi6_dec1 => self.fns.hi6_1,
                .hi6_dec4 => self.fns.hi6_4,
                .hi6_dec8 => self.fns.hi6_8,
                .hi6_unif1 => self.fns.unif_1,
                .hi6_unif4 => self.fns.unif_4,
                .hi6_unif8 => self.fns.unif_8,
                .hsq4_dec1 => self.fns.hsq4_1,
                .hsq4_dec4 => self.fns.hsq4_4,
                .hsq4_dec8 => self.fns.hsq4_8,
                .hsq4_blk1 => self.fns.blk_1,
                .hsq4_blk4 => self.fns.blk_4,
                else => self.fns.blk_8,
            };
            const gx: u32 = if (self.entry.kind == .hi6_dec4 or self.entry.kind == .hi6_dec8) (n + 63) / 64 else (n + 3) / 4;
            const bx: u32 = if (self.entry.kind == .hi6_dec1) 64 else if (self.entry.kind == .hi6_dec4 or self.entry.kind == .hi6_dec8) 256 else 128;
            const sc_stride: u64 = if (per_row) 1 else k / 128;
            var r0: u32 = 0;
            while (r0 < m) : (r0 += mt) {
                const rows_chunk: u32 = @min(mt, m - r0);
                var cargs: hip.launch.Args = .{};
                try cargs.add(self.in0 + @as(u64, r0) * k);
                try cargs.add(self.in1 + @as(u64, r0) * sc_stride * 4);
                try cargs.add(self.in2);
                try cargs.add(self.in3);
                try cargs.add(self.out0 + @as(u64, r0) * n * 4);
                try cargs.add(rows_chunk);
                try cargs.add(n);
                try cargs.add(k);
                try hip.launch.launch(f, .{ .grid = .{ .x = gx }, .block = .{ .x = bx } }, self.rig.s, &cargs);
            }
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return if (self.isQuant()) self.shape.rows * self.shape.k else self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.isQuant()) {
            for (want, mag, self.want_i8) |*w, *mg, v| {
                w.* = @floatFromInt(v);
                mg.* = 0.0;
            }
            return;
        }
        if (self.entry.kind == .f32_to_bf16 or self.entry.kind == .concat_bf16) {
            for (want, mag, self.want_bf16) |*w, *mg, v| {
                w.* = @floatCast(bf16ToF32(v));
                mg.* = @abs(w.*);
            }
            return;
        }
        if (self.isF32Accum()) {
            const nb = self.shape.k / 128;
            for (want, mag, self.want_f32, 0..) |*w, *mg, v, i| {
                w.* = @floatCast(v);
                var sum_mag: f64 = 0;
                for (self.terms[i * nb ..][0..nb]) |t| sum_mag += @abs(t);
                mg.* = sum_mag;
            }
            return;
        }
        for (want, mag, self.want_f32) |*w, *mg, v| {
            w.* = @floatCast(v);
            mg.* = @abs(w.*);
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const nb = self.shape.k / 128;
        for (out, 0..) |*o, i| o.* = sumOrder(self.terms[i * nb ..][0..nb], acc, order);
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        var nf: usize = 0;
        var fin: usize = 0;
        if (self.isQuant()) {
            const sc_got = std.mem.bytesAsSlice(f32, try self.rig.bytes(self.out1, self.want_sc.len * 4));
            for (sc_got, self.want_sc) |x, y| {
                if (!std.math.isFinite(y)) nf += 1 else fin += 1;
                if (!matchF32(x, y)) return "hip quant scale mismatch";
            }
            if (gate == .nonfinite and (nf == 0 or fin == 0)) return "hip quant nonfinite proof missing";
            if (!std.mem.eql(u8, try self.rig.bytes(self.out0, self.want_i8.len), std.mem.sliceAsBytes(self.want_i8))) return "hip quant int8 mismatch";
            return null;
        }
        if (self.entry.kind == .f32_to_bf16 or self.entry.kind == .concat_bf16) {
            const got = std.mem.bytesAsSlice(u16, try self.rig.bytes(self.out0, self.want_bf16.len * 2));
            for (got, self.want_bf16) |x, y| {
                if (!std.math.isFinite(bf16ToF32(y))) nf += 1 else fin += 1;
                if (!matchBf16(x, y)) return "hip bf16 mismatch";
            }
            if (gate == .nonfinite and (nf == 0 or fin == 0)) return "hip bf16 nonfinite proof missing";
            return null;
        }
        const got = std.mem.bytesAsSlice(f32, try self.rig.bytes(self.out0, self.want_f32.len * 4));
        for (got, self.want_f32) |x, y| {
            if (!std.math.isFinite(y)) nf += 1 else fin += 1;
            if (!matchF32(x, y)) return "hip sioq f32 output mismatch";
        }
        if (gate == .nonfinite and (nf == 0 or fin == 0)) return "hip sioq nonfinite proof missing";
        return null;
    }
};

pub fn run(a: std.mem.Allocator, _: std.Io, _: @import("contract_entry.zig").Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    const bytes = hip.kernels.images[@backingInt(hip.kernels.Group.sioq_v098)];
    var mod = try hip.Module.load(&r, bytes);
    defer mod.unload();
    const fns: Fns = .{
        .hi6_1 = try mod.function("tf_hip_sioq_hi6_lut64_decode_m1"),
        .hi6_4 = try mod.function("tf_hip_sioq_hi6_lut64_decode_m4"),
        .hi6_8 = try mod.function("tf_hip_sioq_hi6_lut64_decode_m8"),
        .unif_1 = try mod.function("tf_hip_sioq_hi6_unif_decode_m1"),
        .unif_4 = try mod.function("tf_hip_sioq_hi6_unif_decode_m4"),
        .unif_8 = try mod.function("tf_hip_sioq_hi6_unif_decode_m8"),
        .hsq4_1 = try mod.function("tf_hip_sioq_hsq4_g16_decode_m1"),
        .hsq4_4 = try mod.function("tf_hip_sioq_hsq4_g16_decode_m4"),
        .hsq4_8 = try mod.function("tf_hip_sioq_hsq4_g16_decode_m8"),
        .blk_1 = try mod.function("tf_hip_sioq_hsq4_g16_decode_blk128_m1"),
        .blk_4 = try mod.function("tf_hip_sioq_hsq4_g16_decode_blk128_m4"),
        .blk_8 = try mod.function("tf_hip_sioq_hsq4_g16_decode_blk128_m8"),
        .cast = try mod.function("tf_hip_sioq_f32_to_bf16"),
        .concat = try mod.function("tf_hip_sioq_concat_cols_bf16"),
        .q_blk = try mod.function("tf_hip_sioq_fwht128_quant_i8_blk128"),
        .q_row = try mod.function("tf_hip_sioq_fwht128_quant_i8_row"),
    };
    var cases: [entries.len]Case = undefined;
    var list: [entries.len]g.Kernel = undefined;
    for (entries, &cases, &list) |e, *cs, *k| {
        cs.* = .{ .rig = .{ .a = a, .r = &r, .s = s }, .fns = fns, .entry = e };
        k.* = cs.kernel();
    }
    defer for (&cases) |*cs| cs.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, &list, 0x5109, &t);
    const ex = try @import("contract_sioq_v098_prefill_moe.zig").run(a, &r, s, &mod);
    inline for (.{ "kernels", "passed", "failed", "controls", "caught", "missed", "known" }) |f| @field(t, f) += @field(ex, f);
    return t;
}
