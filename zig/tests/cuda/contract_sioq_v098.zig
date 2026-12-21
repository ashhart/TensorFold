//! CUDA kernel contract tests and planted red controls for SiOQ v0.9.8 HI6, FWHT, and ReSET kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const hsq4_suite = @import("contract_sioq_hsq4.zig");
const ref = @import("contract_sioq_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum {
    hi6_dec,
    hi6_pre,
    hi6_unif_dec,
    hi6_unif_pre,
    hi6_q4_dec,
    hi6_q4_pre,
    unif_q4_dec,
    unif_q4_pre,
    hi6_q4_dec_rb,
    hi6_q4_pre_rb,
    unif_q4_dec_rb,
    unif_q4_pre_rb,
    bf16_tc,
    rms_fwht,
    fwht_blk,
    fwht_row,
    reset_dec,
};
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
    .{ .kind = .hi6_q4_dec, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_lut64_q4_decode drops last block" },
    .{ .kind = .hi6_q4_pre, .name = "cuda sioq_hi6_prefill tf_sioq_hi6_lut64_q4_prefill" },
    .{ .kind = .hi6_q4_pre, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_lut64_q4_prefill drops last block" },
    .{ .kind = .unif_q4_dec, .name = "cuda sioq_hi6_decode tf_sioq_hi6_unif_q4_decode" },
    .{ .kind = .unif_q4_dec, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_unif_q4_decode drops last block" },
    .{ .kind = .unif_q4_pre, .name = "cuda sioq_hi6_prefill tf_sioq_hi6_unif_q4_prefill" },
    .{ .kind = .unif_q4_pre, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_unif_q4_prefill drops last block" },
    .{ .kind = .hi6_q4_dec_rb, .name = "cuda sioq_hi6_decode tf_sioq_hi6_lut64_q4_decode row_bf16" },
    .{ .kind = .hi6_q4_dec_rb, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_lut64_q4_decode row_bf16 drops last block" },
    .{ .kind = .hi6_q4_pre_rb, .name = "cuda sioq_hi6_prefill tf_sioq_hi6_lut64_q4_prefill row_bf16" },
    .{ .kind = .hi6_q4_pre_rb, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_lut64_q4_prefill row_bf16 drops last block" },
    .{ .kind = .unif_q4_dec_rb, .name = "cuda sioq_hi6_decode tf_sioq_hi6_unif_q4_decode row_bf16" },
    .{ .kind = .unif_q4_dec_rb, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_unif_q4_decode row_bf16 drops last block" },
    .{ .kind = .unif_q4_pre_rb, .name = "cuda sioq_hi6_prefill tf_sioq_hi6_unif_q4_prefill row_bf16" },
    .{ .kind = .unif_q4_pre_rb, .fault = .drop_last_block, .name = "control: cuda sioq_hi6_unif_q4_prefill row_bf16 drops last block" },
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

const dec_shapes = [_]c.Shape{ .{ .rows = 1, .n = 4, .k = 128 }, .{ .rows = 4, .n = 11, .k = 256 }, .{ .rows = 8, .n = 16, .k = 512 } };
const pre_shapes = [_]c.Shape{ .{ .rows = 16, .n = 32, .k = 128 }, .{ .rows = 129, .n = 65, .k = 512 } };
const q_shapes = [_]c.Shape{ .{ .rows = 1, .n = 1, .k = 128 }, .{ .rows = 5, .n = 1, .k = 384 } };
const reset_shapes = [_]c.Shape{ .{ .rows = 1, .n = 4, .k = 32 }, .{ .rows = 4, .n = 9, .k = 64 } };

const Case = struct {
    rig: Rig,
    k: *cuda.sioq_hi6_lut64.Kernels,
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
        return switch (self.entry.kind) {
            .rms_fwht, .fwht_blk, .fwht_row => true,
            else => false,
        };
    }
    fn isRowBf16(self: *const Case) bool {
        return switch (self.entry.kind) {
            .hi6_q4_dec_rb, .hi6_q4_pre_rb, .unif_q4_dec_rb, .unif_q4_pre_rb => true,
            else => false,
        };
    }
    fn isBfOut(self: *const Case) bool {
        return self.entry.kind == .bf16_tc or self.isRowBf16();
    }
    fn isHi6(self: *const Case) bool {
        return switch (self.entry.kind) {
            .hi6_dec, .hi6_pre, .hi6_unif_dec, .hi6_unif_pre, .hi6_q4_dec, .hi6_q4_pre, .unif_q4_dec, .unif_q4_pre, .hi6_q4_dec_rb, .hi6_q4_pre_rb, .unif_q4_dec_rb, .unif_q4_pre_rb => true,
            else => false,
        };
    }
    fn termCount(self: *const Case) usize {
        return switch (self.entry.kind) {
            .bf16_tc => self.shape.k / 32,
            .reset_dec => self.shape.k / 16,
            else => self.shape.k / 128,
        };
    }
    fn spec(self: *const Case) c.Spec {
        const is_q = self.isQuant();
        const is_bf = self.isBfOut();
        const is_pre = switch (self.entry.kind) {
            .hi6_pre, .hi6_unif_pre, .hi6_q4_pre, .unif_q4_pre, .hi6_q4_pre_rb, .unif_q4_pre_rb, .bf16_tc => true,
            else => false,
        };
        const is_dec = self.isHi6() and !is_pre;
        const has_f32_sums = self.isHi6() or self.entry.kind == .bf16_tc or self.entry.kind == .reset_dec;
        const depth_fn: *const fn (c.Shape) usize = if (self.entry.kind == .bf16_tc) &ref.k32Depth else if (self.entry.kind == .reset_dec) &ref.k16Depth else if (has_f32_sums) &ref.k128Depth else &ref.noDepth;
        return .{
            .name = self.entry.name,
            .accum = if (has_f32_sums) .f32 else .none,
            .depth = depth_fn,
            .out = if (is_q) .raw else if (is_bf) .bf16 else .f32,
            .nan = .{ .stated = if (is_q)
                "any NaN, +Inf, or -Inf in block/row yields NAN scale and finite-safe 0 codes; finite blocks/rows stay exact"
            else
                "NaN, +Inf, or -Inf propagate per IEEE FP32/BF16; finite outputs match bit-exact" },
            .tiles = .{
                .{ .size = if (is_pre) 128 else if (is_dec) 8 else if (self.entry.kind == .reset_dec) 4 else 1, .step = 1, .min = 1 },
                .{ .size = if (is_pre) 64 else if (is_dec) 8 else if (self.entry.kind == .reset_dec) 4 else 1, .step = 1, .min = 1 },
                .{ .size = if (self.entry.kind == .reset_dec) 16 else if (self.entry.kind == .bf16_tc) 32 else 128, .step = if (self.entry.kind == .reset_dec) 16 else if (self.entry.kind == .bf16_tc) 32 else 128, .min = if (self.entry.kind == .reset_dec) 16 else if (self.entry.kind == .bf16_tc) 32 else 128 },
            },
            .served = switch (self.entry.kind) {
                .hi6_dec, .hi6_unif_dec, .hi6_q4_dec, .unif_q4_dec, .hi6_q4_dec_rb, .unif_q4_dec_rb => &dec_shapes,
                .hi6_pre, .hi6_unif_pre, .hi6_q4_pre, .unif_q4_pre, .hi6_q4_pre_rb, .unif_q4_pre_rb, .bf16_tc => &pre_shapes,
                .rms_fwht, .fwht_blk, .fwht_row => &q_shapes,
                .reset_dec => &reset_shapes,
            },
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "FP32 sums stay exact under cancellation while FP16/BF16 miss" },
        };
    }

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vtable, .control = if (self.entry.fault == .none) null else .shapes };
    }

    fn freeHost(self: *Case) void {
        const a = self.rig.gpu.gpa;
        inline for (.{ "want_f32", "want_bf16", "want_i8", "want_sc", "terms" }) |f| {
            if (@field(self, f).len > 0) a.free(@field(self, f));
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
        const a = self.rig.gpu.gpa;
        const m = shape.rows;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed +% m *% 131 +% n *% 17 +% k);
        const rnd = prng.random();
        switch (self.entry.kind) {
            .hi6_dec, .hi6_pre, .hi6_unif_dec, .hi6_unif_pre, .hi6_q4_dec, .hi6_q4_pre, .unif_q4_dec, .unif_q4_pre, .hi6_q4_dec_rb, .hi6_q4_pre_rb, .unif_q4_dec_rb, .unif_q4_pre_rb => {
                if (k == 0 or (k & 127) != 0) return false;
                const is_dec = switch (self.entry.kind) {
                    .hi6_dec, .hi6_unif_dec, .hi6_q4_dec, .unif_q4_dec, .hi6_q4_dec_rb, .unif_q4_dec_rb => true,
                    else => false,
                };
                if (is_dec and m > 8) return false;
                const use_lut = switch (self.entry.kind) {
                    .hi6_dec, .hi6_pre, .hi6_q4_dec, .hi6_q4_pre, .hi6_q4_dec_rb, .hi6_q4_pre_rb => true,
                    else => false,
                };
                const per_row = self.isRowBf16();
                const nb = k / 128;
                const lo_b = k / 2;
                const row_b = lo_b + k / 4;
                const act = try a.alloc(i8, m * k);
                defer a.free(act);
                const asc_len = if (per_row) m else m * nb;
                const asc = try a.alloc(f32, asc_len);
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
                for (0..m) |r| {
                    if (per_row) asc[r] = if (fill == .stress) 1.0 else 0.125 + @as(f32, @floatFromInt(rnd.intRangeAtMost(u8, 0, 7))) * 0.0625;
                    for (0..nb) |kb| {
                        const av: i8 = if (fill == .stress) (if (kb == 0) 64 else if (kb + 1 == nb) -64 else 1) else 0;
                        for (0..128) |j| act[r * k + kb * 128 + j] = if (fill == .stress) av else rnd.intRangeAtMost(i8, -32, 32);
                        if (!per_row) asc[r * nb + kb] = if (fill == .stress) (if (kb == 0 or kb + 1 == nb) 256.0 else 1.0) else 0.125 + @as(f32, @floatFromInt(rnd.intRangeAtMost(u8, 0, 7))) * 0.0625;
                    }
                }
                if (fill == .nonfinite and m >= 3) {
                    const stride = if (per_row) @as(usize, 1) else nb;
                    asc[0] = std.math.nan(f32);
                    asc[stride] = std.math.inf(f32);
                    asc[2 * stride] = -std.math.inf(f32);
                }
                for (0..n * nb) |i| {
                    const ws_f: f32 = if (fill == .stress) (if (per_row) (if ((i % nb) == 0 or (i % nb) + 1 == nb) 256.0 else 1.0) else 1.0) else 0.0625 * @as(f32, @floatFromInt(1 + (i % 8)));
                    std.mem.writeInt(u16, sp[hdr + i * 2 ..][0..2], ref.f32ToF16(ws_f), .little);
                }
                self.terms = try a.alloc(f64, m * n * nb);
                if (per_row) self.want_bf16 = try a.alloc(u16, m * n) else self.want_f32 = try a.alloc(f32, m * n);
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
                            const w: i32 = if (use_lut) lut[lo | (hi << 4)] else (@as(i32, lo | (hi << 4)) - 32) * 4;
                            dot += @as(i32, act[r * k + kk]) * w;
                        }
                        const ws = ref.f16ToF32(std.mem.readInt(u16, sp[hdr + (col * nb + kb) * 2 ..][0..2], .little));
                        const t: f32 = if (per_row) @as(f32, @floatFromInt(dot)) * ws else (@as(f32, @floatFromInt(dot)) * asc[r * nb + kb]) * ws;
                        self.terms[(r * n + col) * nb + kb] = @floatCast(t);
                        acc += t;
                    }
                    if (eff_nb < nb) for (eff_nb..nb) |kb| {
                        self.terms[(r * n + col) * nb + kb] = 0;
                    };
                    if (per_row) {
                        self.want_bf16[r * n + col] = ref.f32ToBf16(acc * asc[r]);
                    } else {
                        self.want_f32[r * n + col] = acc;
                    }
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
                self.in2 = try self.rig.input(codes);
                self.in3 = try self.rig.input(sp);
                self.out0 = try self.rig.output(m * n * (if (per_row) @as(usize, 2) else 4));
                return true;
            },
            .bf16_tc => {
                if (k == 0 or (k & 31) != 0) return false;
                const nt = k / 32;
                const aa = try a.alloc(u16, m * k);
                defer a.free(aa);
                const bb = try a.alloc(u16, n * k);
                defer a.free(bb);
                if (fill == .stress) {
                    for (0..m) |r| for (0..nt) |kt| {
                        const av: f32 = if (kt == 0) 1024.0 else if (kt + 1 == nt) -1024.0 else 0.125;
                        for (0..32) |j| aa[r * k + kt * 32 + j] = ref.f32ToBf16(av);
                    };
                    for (bb) |*v| v.* = ref.f32ToBf16(1.0);
                } else {
                    for (aa) |*v| v.* = ref.f32ToBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -8, 8))) * 0.25);
                    for (bb) |*v| v.* = ref.f32ToBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -8, 8))) * 0.25);
                }
                if (fill == .nonfinite and m >= 3) {
                    aa[0] = ref.f32ToBf16(std.math.nan(f32));
                    aa[k] = ref.f32ToBf16(std.math.inf(f32));
                    aa[2 * k] = ref.f32ToBf16(-std.math.inf(f32));
                }
                self.want_bf16 = try a.alloc(u16, m * n);
                self.terms = try a.alloc(f64, m * n * nt);
                const eff_k: usize = if (self.entry.fault == .drop_last_block and k > 32) k - 32 else k;
                const eff_nt = eff_k / 32;
                for (0..m) |r| for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..eff_nt) |kt| {
                        var tacc: f32 = 0.0;
                        for (0..32) |j| {
                            const kk = kt * 32 + j;
                            tacc += ref.bf16ToF32(aa[r * k + kk]) * ref.bf16ToF32(bb[col * k + kk]);
                        }
                        self.terms[(r * n + col) * nt + kt] = @floatCast(tacc);
                        acc += tacc;
                    }
                    if (eff_nt < nt) self.terms[(r * n + col) * nt + eff_nt] = 0;
                    self.want_bf16[r * n + col] = ref.f32ToBf16(acc);
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(aa));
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
                if (fill == .nonfinite and m >= 4) {
                    x[0] = std.math.nan(f32);
                    x[k] = std.math.inf(f32);
                    x[2 * k] = -std.math.inf(f32);
                }
                self.want_i8 = try a.alloc(i8, m * k);
                const sc_len: usize = if (self.entry.kind == .fwht_row) m else m * nb;
                self.want_sc = try a.alloc(f32, sc_len);
                const eps: f32 = 1e-5;
                for (0..m) |r| {
                    var inv_rms: f32 = 1.0;
                    var rms_nf = false;
                    if (self.entry.kind == .rms_fwht) {
                        const red = ref.rmsSumSqTree(x[r * k ..][0..k]);
                        inv_rms = 1.0 / @sqrt(red.total_ss / @as(f32, @floatFromInt(k)) + eps);
                        rms_nf = red.row_nf or !std.math.isFinite(red.total_ss) or !std.math.isFinite(inv_rms);
                    }
                    var row_amax: f32 = 0.0;
                    var row_nf = rms_nf;
                    var blks = try a.alloc([128]f32, nb);
                    defer a.free(blks);
                    for (0..nb) |kb| {
                        for (0..128) |j| blks[kb][j] = x[r * k + kb * 128 + j] * inv_rms * rs[kb * 128 + j];
                        ref.fwht128Cpu(&blks[kb]);
                        var blk_nf = rms_nf;
                        var amax: f32 = 0.0;
                        for (blks[kb]) |v| {
                            if (!std.math.isFinite(v)) blk_nf = true;
                            amax = @max(amax, @abs(v));
                        }
                        row_nf = row_nf or blk_nf;
                        row_amax = @max(row_amax, amax);
                        if (self.entry.kind != .fwht_row) {
                            const sc: f32 = if (blk_nf or !std.math.isFinite(amax)) std.math.nan(f32) else if (amax > 1e-12) amax / 127.0 else 1.0;
                            self.want_sc[r * nb + kb] = if (self.entry.fault == .bad_scale) sc * 2.0 else sc;
                            const inv_sc = 1.0 / sc;
                            for (0..128) |j| self.want_i8[r * k + kb * 128 + j] = ref.quantI8(blks[kb][j] * inv_sc);
                        }
                    }
                    if (self.entry.kind == .fwht_row) {
                        const sc: f32 = if (row_nf or !std.math.isFinite(row_amax)) std.math.nan(f32) else if (row_amax > 1e-12) row_amax / 127.0 else 1.0;
                        self.want_sc[r] = if (self.entry.fault == .bad_scale) sc * 2.0 else sc;
                        const inv_sc = 1.0 / sc;
                        for (0..nb) |kb| for (0..128) |j| {
                            self.want_i8[r * k + kb * 128 + j] = ref.quantI8(blks[kb][j] * inv_sc);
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
                const nb = k / 16;
                const x = try a.alloc(f32, m * k);
                defer a.free(x);
                const w = try a.alloc(u8, n * (k / 2));
                defer a.free(w);
                const bs = try a.alloc(u8, n * nb);
                defer a.free(bs);
                if (fill == .stress) {
                    for (0..m) |r| for (0..nb) |blk| {
                        const xv: f32 = if (blk == 0) 2048.0 else if (blk + 1 == nb) -2048.0 else 0.125;
                        for (0..16) |j| x[r * k + blk * 16 + j] = xv;
                    };
                    @memset(w, 0x22);
                    @memset(bs, 0x38);
                } else {
                    for (x) |*v| v.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -8, 8))) * 0.25;
                    for (w) |*v| v.* = rnd.int(u8);
                    for (bs) |*v| v.* = 0x38;
                }
                if (fill == .nonfinite and m >= 3) {
                    x[0] = std.math.nan(f32);
                    x[k] = std.math.inf(f32);
                    x[2 * k] = -std.math.inf(f32);
                }
                const gs: f32 = 0.5;
                self.want_f32 = try a.alloc(f32, m * n);
                self.terms = try a.alloc(f64, m * n * nb);
                const eff_k: usize = if (self.entry.fault == .drop_last_block and k > 16) k - 16 else k;
                const eff_nb = eff_k / 16;
                for (0..m) |r| for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..eff_nb) |blk| {
                        const sc = ref.e4m3ToF32(bs[col * nb + blk]);
                        var dot: f32 = 0.0;
                        for (0..16) |j| {
                            const kk = blk * 16 + j;
                            const byte = w[col * (k / 2) + kk / 2];
                            const nib: u8 = if ((kk & 1) == 0) (byte & 0xF) else (byte >> 4);
                            dot = @mulAdd(f32, x[r * k + kk], ref.e2m1ToF32(nib), dot);
                        }
                        const term = dot * sc;
                        self.terms[(r * n + col) * nb + blk] = @floatCast(term);
                        acc = @mulAdd(f32, dot, sc, acc);
                    }
                    if (eff_nb < nb) self.terms[(r * n + col) * nb + eff_nb] = 0;
                    self.want_f32[r * n + col] = acc * gs;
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
            .unif_q4_dec, .unif_q4_pre => try self.k.hi6GemmQ4(s, false, false, false, self.in0, self.in1, self.in2, self.in3, self.out0, m, n, k),
            .hi6_q4_dec_rb, .hi6_q4_pre_rb => try self.k.hi6GemmQ4(s, true, true, true, self.in0, self.in1, self.in2, self.in3, self.out0, m, n, k),
            .unif_q4_dec_rb, .unif_q4_pre_rb => try self.k.hi6GemmQ4(s, false, true, true, self.in0, self.in1, self.in2, self.in3, self.out0, m, n, k),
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
        const nt = self.termCount();
        const scale: f64 = if (self.entry.kind == .reset_dec) 0.5 else 1.0;
        if (self.isBfOut()) {
            for (want, mag, self.want_bf16, 0..) |*w, *mg, v, i| {
                w.* = @floatCast(ref.bf16ToF32(v));
                var sum_mag: f64 = 0;
                for (self.terms[i * nt ..][0..nt]) |t| sum_mag += @abs(t);
                mg.* = sum_mag;
            }
            return;
        }
        for (want, mag, self.want_f32, 0..) |*w, *mg, v, i| {
            w.* = @floatCast(v);
            var sum_mag: f64 = 0;
            for (self.terms[i * nt ..][0..nt]) |t| sum_mag += @abs(t * scale);
            mg.* = sum_mag;
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const nt = self.termCount();
        const scale: f64 = if (self.entry.kind == .reset_dec) 0.5 else 1.0;
        for (out, 0..) |*o, i| o.* = ref.sumOrder(self.terms[i * nt ..][0..nt], acc, order) * scale;
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        var nf: usize = 0;
        var fin: usize = 0;
        if (self.isQuant()) {
            const sc_got = std.mem.bytesAsSlice(f32, try self.rig.bytes(self.out1, self.want_sc.len * 4));
            for (sc_got, self.want_sc) |x, y| {
                if (!std.math.isFinite(y)) nf += 1 else fin += 1;
                if (!ref.matchF32(x, y)) return "quant scale mismatch";
            }
            if (gate == .nonfinite and (nf == 0 or fin == 0)) return "quant nonfinite proof missing";
            const i8_raw = try self.rig.bytes(self.out0, self.want_i8.len);
            if (!std.mem.eql(u8, i8_raw, std.mem.sliceAsBytes(self.want_i8))) return "quant int8 mismatch";
            return null;
        }
        if (self.isBfOut()) {
            const got = std.mem.bytesAsSlice(u16, try self.rig.bytes(self.out0, self.want_bf16.len * 2));
            for (got, self.want_bf16) |x, y| {
                if (!std.math.isFinite(ref.bf16ToF32(y))) nf += 1 else fin += 1;
                if (!ref.matchBf16(x, y)) return "sioq bf16 output mismatch";
            }
            if (gate == .nonfinite and (nf == 0 or fin == 0)) return "sioq bf16 nonfinite proof missing";
            return null;
        }
        const got = std.mem.bytesAsSlice(f32, try self.rig.bytes(self.out0, self.want_f32.len * 4));
        for (got, self.want_f32) |x, y| {
            if (!std.math.isFinite(y)) nf += 1 else fin += 1;
            if (!ref.matchF32(x, y)) return "sioq f32 output mismatch";
        }
        if (gate == .nonfinite and (nf == 0 or fin == 0)) return "sioq nonfinite proof missing";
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
