//! CUDA kernel contract tests and planted red controls for SiOQ v0.9.8 HSQ4_GAUSS_G16, cast, quant, and MoE.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("contract_sioq_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum {
    blk_dec,
    blk_pre,
    rot_dec,
    rot_pre,
    cast_bf16,
    bcast_sc,
    q_bf16_blk,
    q_bf16_row,
    q_f32_blk,
    q_f32_row,
    moe_gu,
    moe_down,
};
const Fault = enum { none, drop_last_block, bad_cast };
const Entry = struct { kind: Kind, fault: Fault = .none, name: []const u8 };

const entries = [_]Entry{
    .{ .kind = .blk_dec, .name = "cuda sioq_hsq4_decode tf_sioq_hsq4_g16_decode_blk128" },
    .{ .kind = .blk_dec, .fault = .drop_last_block, .name = "control: cuda sioq_hsq4_decode blk128 drops last block" },
    .{ .kind = .blk_pre, .name = "cuda sioq_hsq4_prefill tf_sioq_hsq4_g16_prefill_blk128" },
    .{ .kind = .blk_pre, .fault = .drop_last_block, .name = "control: cuda sioq_hsq4_prefill blk128 drops last block" },
    .{ .kind = .rot_dec, .name = "cuda sioq_hsq4_decode tf_sioq_hsq4_g16_decode_rot" },
    .{ .kind = .rot_dec, .fault = .drop_last_block, .name = "control: cuda sioq_hsq4_decode rot drops last block" },
    .{ .kind = .rot_pre, .name = "cuda sioq_hsq4_prefill tf_sioq_hsq4_g16_prefill_rot" },
    .{ .kind = .rot_pre, .fault = .drop_last_block, .name = "control: cuda sioq_hsq4_prefill rot drops last block" },
    .{ .kind = .cast_bf16, .name = "cuda sioq_hsq4_quant tf_sioq_f32_to_out" },
    .{ .kind = .cast_bf16, .fault = .bad_cast, .name = "control: cuda sioq_f32_to_out wrong value" },
    .{ .kind = .bcast_sc, .name = "cuda sioq_hsq4_quant tf_sioq_bcast_row_scales" },
    .{ .kind = .bcast_sc, .fault = .bad_cast, .name = "control: cuda sioq_bcast_row_scales wrong value" },
    .{ .kind = .q_bf16_blk, .name = "cuda sioq_hsq4_quant tf_sioq_bf16_fwht_quant_i8 blk128" },
    .{ .kind = .q_bf16_blk, .fault = .bad_cast, .name = "control: cuda sioq_bf16_fwht_quant_i8 blk128 bad scale" },
    .{ .kind = .q_bf16_row, .name = "cuda sioq_hsq4_quant tf_sioq_bf16_fwht_quant_i8 row" },
    .{ .kind = .q_bf16_row, .fault = .bad_cast, .name = "control: cuda sioq_bf16_fwht_quant_i8 row bad scale" },
    .{ .kind = .q_f32_blk, .name = "cuda sioq_hsq4_quant tf_sioq_f32_fwht_quant_i8 blk128" },
    .{ .kind = .q_f32_blk, .fault = .bad_cast, .name = "control: cuda sioq_f32_fwht_quant_i8 blk128 bad scale" },
    .{ .kind = .q_f32_row, .name = "cuda sioq_hsq4_quant tf_sioq_f32_fwht_quant_i8 row" },
    .{ .kind = .q_f32_row, .fault = .bad_cast, .name = "control: cuda sioq_f32_fwht_quant_i8 row bad scale" },
    .{ .kind = .moe_gu, .name = "cuda sioq_hsq4_moe tf_sioq_hsq4_moe_gate_up_swiglu" },
    .{ .kind = .moe_gu, .fault = .drop_last_block, .name = "control: cuda sioq_hsq4_moe_gate_up_swiglu drops last block" },
    .{ .kind = .moe_down, .name = "cuda sioq_hsq4_moe tf_sioq_hsq4_moe_down" },
    .{ .kind = .moe_down, .fault = .drop_last_block, .name = "control: cuda sioq_hsq4_moe_down drops last block" },
};

const dec_shapes = [_]c.Shape{ .{ .rows = 1, .n = 4, .k = 128 }, .{ .rows = 4, .n = 9, .k = 256 }, .{ .rows = 8, .n = 11, .k = 512 } };
const pre_shapes = [_]c.Shape{ .{ .rows = 16, .n = 32, .k = 128 }, .{ .rows = 129, .n = 65, .k = 512 } };
const cast_shapes = [_]c.Shape{ .{ .rows = 4, .n = 19, .k = 1 }, .{ .rows = 5, .n = 257, .k = 1 } };
const bcast_shapes = [_]c.Shape{ .{ .rows = 4, .n = 5, .k = 1 }, .{ .rows = 7, .n = 12, .k = 1 } };
const q_shapes = [_]c.Shape{ .{ .rows = 1, .n = 1, .k = 128 }, .{ .rows = 5, .n = 1, .k = 384 } };
const moe_shapes = [_]c.Shape{ .{ .rows = 6, .n = 5, .k = 128 }, .{ .rows = 5, .n = 9, .k = 512 } };

const Case = struct {
    rig: Rig,
    ops: *cuda.sioq_hi6_lut64_ops.Hsq4Kernels,
    hsq4: *cuda.sioq_hsq4_g16.Kernels,
    entry: Entry,
    shape: c.Shape = .{ .rows = 1, .n = 4, .k = 128 },
    in0: u64 = 0,
    in1: u64 = 0,
    in2: u64 = 0,
    in3: u64 = 0,
    in4: u64 = 0,
    in5: u64 = 0,
    out0: u64 = 0,
    out1: u64 = 0,
    want_f32: []f32 = &.{},
    want_bf16: []u16 = &.{},
    want_i8: []i8 = &.{},
    want_sc: []f32 = &.{},
    terms: []f64 = &.{},
    aux_terms: []f64 = &.{},
    aux_ws: []f64 = &.{},
    moe_stress: bool = false,

    const vtable = g.hooks(Case);

    fn isQuant(self: *const Case) bool {
        return switch (self.entry.kind) {
            .q_bf16_blk, .q_bf16_row, .q_f32_blk, .q_f32_row => true,
            else => false,
        };
    }
    fn isBlk128(self: *const Case) bool {
        return switch (self.entry.kind) {
            .blk_dec, .blk_pre, .moe_gu, .moe_down => true,
            else => false,
        };
    }
    fn isBfOut(self: *const Case) bool {
        return self.entry.kind == .cast_bf16 or self.entry.kind == .moe_gu or self.entry.kind == .moe_down;
    }
    fn spec(self: *const Case) c.Spec {
        const is_q = self.isQuant();
        const is_pre = self.entry.kind == .blk_pre or self.entry.kind == .rot_pre;
        const is_dec = self.entry.kind == .blk_dec or self.entry.kind == .rot_dec;
        const is_moe = self.entry.kind == .moe_gu or self.entry.kind == .moe_down;
        return .{
            .name = self.entry.name,
            .accum = if (self.isBlk128()) .f32 else .none,
            .depth = if (self.isBlk128()) ref.k128Depth else ref.noDepth,
            .out = if (is_q) .raw else if (self.isBfOut()) .bf16 else .f32,
            .nan = .{ .stated = if (is_q)
                "any NaN, +Inf, or -Inf in block/row yields NAN scale and finite-safe 0 codes"
            else
                "NaN, +Inf, and -Inf propagate per IEEE FP32/BF16; invalid MoE experts write 0" },
            .tiles = .{
                .{ .size = if (is_pre) 128 else if (is_dec) 8 else 1, .step = 1, .min = 1 },
                .{ .size = if (is_pre) 64 else if (is_dec) 8 else if (is_moe) 4 else 1, .step = 1, .min = 1 },
                .{ .size = if (self.entry.kind == .cast_bf16 or self.entry.kind == .bcast_sc) 0 else 128, .step = 128, .min = 128 },
            },
            .served = switch (self.entry.kind) {
                .blk_dec, .rot_dec => &dec_shapes,
                .blk_pre, .rot_pre => &pre_shapes,
                .cast_bf16 => &cast_shapes,
                .bcast_sc => &bcast_shapes,
                .q_bf16_blk, .q_bf16_row, .q_f32_blk, .q_f32_row => &q_shapes,
                .moe_gu, .moe_down => &moe_shapes,
            },
            .sums = .{ .f16 = 100, .bf16 = 100, .why = "blk128 FP32 sums stay exact while FP16/BF16 miss" },
        };
    }

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vtable, .control = if (self.entry.fault == .none) null else .shapes };
    }

    fn freeHost(self: *Case) void {
        const a = self.rig.gpu.gpa;
        inline for (.{ "want_f32", "want_bf16", "want_i8", "want_sc", "terms", "aux_terms", "aux_ws" }) |f| {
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
        self.moe_stress = (fill == .stress);
        const a = self.rig.gpu.gpa;
        const m = shape.rows;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed +% m *% 109 +% n *% 23 +% k);
        const rnd = prng.random();
        switch (self.entry.kind) {
            .blk_dec, .blk_pre, .rot_dec, .rot_pre => {
                if (k == 0 or (k & 127) != 0) return false;
                const is_dec = self.entry.kind == .blk_dec or self.entry.kind == .rot_dec;
                if (is_dec and m > 8) return false;
                const per_row = self.entry.kind == .rot_dec or self.entry.kind == .rot_pre;
                const nb = k / 128;
                const code_b = k / 2;
                const sub_b = k / 32;
                const act = try a.alloc(i8, m * k);
                defer a.free(act);
                const asc = try a.alloc(f32, if (per_row) m else m * nb);
                defer a.free(asc);
                const codes = try a.alloc(u8, n * code_b);
                defer a.free(codes);
                const hsc = try a.alloc(u8, n * 2 + n * sub_b);
                defer a.free(hsc);
                if (fill == .stress) {
                    @memset(codes, 0xFF);
                    @memset(hsc[n * 2 ..], 0x00);
                } else {
                    for (codes) |*v| v.* = rnd.int(u8);
                    for (hsc[n * 2 ..]) |*v| v.* = rnd.int(u8);
                }
                for (0..n) |col| std.mem.writeInt(u16, hsc[col * 2 ..][0..2], ref.f32ToF16(if (fill == .stress) 1.0 else 0.0625 * @as(f32, @floatFromInt(1 + (col % 8)))), .little);
                for (0..m) |r| {
                    if (per_row) {
                        asc[r] = if (fill == .stress) 1.0 else 0.25;
                        for (0..nb) |kb| {
                            const av: i8 = if (fill == .stress) (if (kb == 0) 64 else if (kb + 1 == nb) -64 else 1) else 0;
                            for (0..128) |j| act[r * k + kb * 128 + j] = if (fill == .stress) av else rnd.intRangeAtMost(i8, -16, 16);
                        }
                    } else for (0..nb) |kb| {
                        const av: i8 = if (fill == .stress) (if (kb == 0) 64 else if (kb + 1 == nb) -64 else 1) else 0;
                        for (0..128) |j| act[r * k + kb * 128 + j] = if (fill == .stress) av else rnd.intRangeAtMost(i8, -16, 16);
                        asc[r * nb + kb] = if (fill == .stress) (if (kb == 0 or kb + 1 == nb) 256.0 else 1.0) else 0.25;
                    }
                }
                if (fill == .nonfinite and m >= 3) {
                    const stride = if (per_row) @as(usize, 1) else nb;
                    asc[0] = std.math.nan(f32);
                    asc[stride] = std.math.inf(f32);
                    asc[2 * stride] = -std.math.inf(f32);
                }
                self.want_f32 = try a.alloc(f32, m * n);
                self.terms = try a.alloc(f64, m * n * nb);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..m) |r| for (0..n) |col| {
                    const super_w = ref.f16ToF32(std.mem.readInt(u16, hsc[col * 2 ..][0..2], .little));
                    var facc: f32 = 0.0;
                    var iacc: i32 = 0;
                    for (0..eff_nb) |kb| {
                        const dot = ref.hsq4Dot(act, codes, hsc[n * 2 ..], r, col, k, kb);
                        if (per_row) {
                            iacc += dot;
                            self.terms[(r * n + col) * nb + kb] = @floatFromInt(dot);
                        } else {
                            const t = @as(f32, @floatFromInt(dot)) * asc[r * nb + kb];
                            self.terms[(r * n + col) * nb + kb] = @floatCast(t);
                            facc += t;
                        }
                    }
                    if (eff_nb < nb) for (eff_nb..nb) |kb| {
                        self.terms[(r * n + col) * nb + kb] = 0;
                    };
                    self.want_f32[r * n + col] = if (per_row) (@as(f32, @floatFromInt(iacc)) * asc[r]) * super_w else facc * super_w;
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
                self.in2 = try self.rig.input(codes);
                self.in3 = try self.rig.input(hsc);
                self.out0 = try self.rig.output(m * n * 4);
                return true;
            },
            .cast_bf16 => {
                const src = try a.alloc(f32, m * n);
                defer a.free(src);
                self.want_bf16 = try a.alloc(u16, m * n);
                for (src, 0..) |*x, i| {
                    x.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i16, -200, 200))) * 0.125;
                    if (fill == .nonfinite and i == 0) x.* = std.math.nan(f32);
                    if (fill == .nonfinite and i == 1) x.* = std.math.inf(f32);
                    if (fill == .nonfinite and i == 2) x.* = -std.math.inf(f32);
                    self.want_bf16[i] = ref.f32ToBf16(if (self.entry.fault == .bad_cast) x.* + 4.0 else x.*);
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(src));
                self.out0 = try self.rig.output(m * n * 2);
                return true;
            },
            .bcast_sc => {
                const rs = try a.alloc(f32, m);
                defer a.free(rs);
                for (rs, 0..) |*v, r| v.* = @as(f32, @floatFromInt(r + 1)) * 0.25;
                if (fill == .nonfinite and m >= 4) {
                    rs[0] = std.math.nan(f32);
                    rs[1] = std.math.inf(f32);
                    rs[2] = -std.math.inf(f32);
                }
                self.want_f32 = try a.alloc(f32, m * n);
                for (rs, 0..) |v, r| for (0..n) |col| {
                    self.want_f32[r * n + col] = if (self.entry.fault == .bad_cast) v * 2.0 else v;
                };
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(rs));
                self.out0 = try self.rig.output(m * n * 4);
                return true;
            },
            .q_bf16_blk, .q_bf16_row, .q_f32_blk, .q_f32_row => {
                if (k == 0 or (k & 127) != 0) return false;
                const is_f32 = self.entry.kind == .q_f32_blk or self.entry.kind == .q_f32_row;
                const blk128 = self.entry.kind == .q_bf16_blk or self.entry.kind == .q_f32_blk;
                const nb = k / 128;
                const xf = try a.alloc(f32, m * k);
                defer a.free(xf);
                const xb = try a.alloc(u16, m * k);
                defer a.free(xb);
                const rs = try a.alloc(f32, k);
                defer a.free(rs);
                for (xf, xb) |*vf, *vb| {
                    const raw = @as(f32, @floatFromInt(rnd.intRangeAtMost(i16, -200, 200))) * 0.01;
                    vb.* = ref.f32ToBf16(raw);
                    vf.* = if (is_f32) raw else ref.bf16ToF32(vb.*);
                }
                for (rs) |*v| v.* = if (rnd.boolean()) 1.0 else -1.0;
                if (fill == .nonfinite and m >= 4) {
                    xb[0] = ref.f32ToBf16(std.math.nan(f32));
                    xb[k] = ref.f32ToBf16(std.math.inf(f32));
                    xb[2 * k] = ref.f32ToBf16(-std.math.inf(f32));
                    xf[0] = std.math.nan(f32);
                    xf[k] = std.math.inf(f32);
                    xf[2 * k] = -std.math.inf(f32);
                }
                self.want_i8 = try a.alloc(i8, m * k);
                const sc_len: usize = if (blk128) m * nb else m;
                self.want_sc = try a.alloc(f32, sc_len);
                for (0..m) |r| {
                    var row_amax: f32 = 0.0;
                    var row_nf = false;
                    var blks = try a.alloc([128]f32, nb);
                    defer a.free(blks);
                    for (0..nb) |kb| {
                        for (0..128) |j| blks[kb][j] = xf[r * k + kb * 128 + j] * rs[kb * 128 + j];
                        ref.fwht128Cpu(&blks[kb]);
                        var blk_nf = false;
                        var amax: f32 = 0.0;
                        for (blks[kb]) |v| {
                            if (!std.math.isFinite(v)) blk_nf = true;
                            amax = @max(amax, @abs(v));
                        }
                        row_nf = row_nf or blk_nf;
                        row_amax = @max(row_amax, amax);
                        if (blk128) {
                            const sc: f32 = if (blk_nf or !std.math.isFinite(amax)) std.math.nan(f32) else if (amax > 1e-12) amax / 127.0 else 1.0;
                            self.want_sc[r * nb + kb] = if (self.entry.fault == .bad_cast) sc * 2.0 else sc;
                            const inv_sc = 1.0 / sc;
                            for (0..128) |j| self.want_i8[r * k + kb * 128 + j] = ref.quantI8(blks[kb][j] * inv_sc);
                        }
                    }
                    if (!blk128) {
                        const sc: f32 = if (row_nf or !std.math.isFinite(row_amax)) std.math.nan(f32) else if (row_amax > 1e-12) row_amax / 127.0 else 1.0;
                        self.want_sc[r] = if (self.entry.fault == .bad_cast) sc * 2.0 else sc;
                        const inv_sc = 1.0 / sc;
                        for (0..nb) |kb| for (0..128) |j| {
                            self.want_i8[r * k + kb * 128 + j] = ref.quantI8(blks[kb][j] * inv_sc);
                        };
                    }
                }
                self.in0 = try self.rig.input(if (is_f32) std.mem.sliceAsBytes(xf) else std.mem.sliceAsBytes(xb));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(rs));
                self.out0 = try self.rig.output(m * k);
                self.out1 = try self.rig.output(sc_len * 4);
                return true;
            },
            .moe_gu, .moe_down => {
                if (k == 0 or (k & 127) != 0) return false;
                const num_experts: usize = 2;
                const rpe: usize = if (self.entry.kind == .moe_gu) 2 * n else n;
                const nb = k / 128;
                const cs = k / 2;
                const ss = k / 32;
                const act = try a.alloc(i8, m * k);
                defer a.free(act);
                const asc = try a.alloc(f32, m * nb);
                defer a.free(asc);
                const codes = try a.alloc(u8, num_experts * rpe * cs);
                defer a.free(codes);
                const sup = try a.alloc(u16, num_experts * rpe);
                defer a.free(sup);
                const sub = try a.alloc(u8, num_experts * rpe * ss);
                defer a.free(sub);
                const picks = try a.alloc(i32, m);
                defer a.free(picks);
                if (fill == .stress) {
                    @memset(codes, 0xFF);
                    @memset(sub, 0x00);
                    for (sup) |*v| v.* = ref.f32ToF16(1.0);
                    for (picks) |*p| p.* = 0;
                    for (0..m) |r| for (0..nb) |kb| {
                        const av: i8 = if (kb == 0) 64 else if (kb + 1 == nb) -64 else 1;
                        for (0..128) |j| act[r * k + kb * 128 + j] = av;
                        asc[r * nb + kb] = if (kb == 0 or kb + 1 == nb) 256.0 else 1.0;
                    };
                } else {
                    for (act) |*v| v.* = rnd.intRangeAtMost(i8, -16, 16);
                    for (asc) |*v| v.* = 0.25;
                    for (codes) |*v| v.* = rnd.int(u8);
                    for (sup) |*v| v.* = ref.f32ToF16(0.125);
                    for (sub) |*v| v.* = rnd.int(u8);
                    for (picks, 0..) |*p, r| p.* = @intCast(r % num_experts);
                    if (m >= 6) {
                        picks[0] = 0;
                        picks[1] = 1;
                        picks[2] = 0;
                        picks[3] = -1;
                        picks[4] = @intCast(num_experts);
                        picks[5] = 1;
                    }
                }
                if (fill == .nonfinite and m >= 6) {
                    asc[0] = std.math.nan(f32);
                    asc[nb] = std.math.inf(f32);
                    asc[2 * nb] = -std.math.inf(f32);
                }
                self.want_bf16 = try a.alloc(u16, m * n);
                self.terms = try a.alloc(f64, m * n * nb);
                self.aux_ws = try a.alloc(f64, m * n);
                if (self.entry.kind == .moe_gu) self.aux_terms = try a.alloc(f64, m * n * nb);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..m) |r| {
                    const eid = picks[r];
                    if (eid < 0 or @as(usize, @intCast(eid)) >= num_experts) {
                        for (0..n) |col| {
                            self.want_bf16[r * n + col] = 0;
                            self.aux_ws[r * n + col] = 0;
                            @memset(self.terms[(r * n + col) * nb ..][0..nb], 0);
                            if (self.entry.kind == .moe_gu) @memset(self.aux_terms[(r * n + col) * nb ..][0..nb], 0);
                        }
                        continue;
                    }
                    const eu: usize = @intCast(eid);
                    const e_c = codes[eu * rpe * cs ..];
                    const e_s = sub[eu * rpe * ss ..];
                    for (0..n) |col| {
                        const sup_g = ref.f16ToF32(sup[eu * rpe + col]);
                        self.aux_ws[r * n + col] = @floatCast(sup_g);
                        var fg: f32 = 0.0;
                        for (0..eff_nb) |kb| {
                            const dot = ref.hsq4Dot(act, e_c, e_s, r, col, k, kb);
                            const t = @as(f32, @floatFromInt(dot)) * asc[r * nb + kb];
                            self.terms[(r * n + col) * nb + kb] = @floatCast(t);
                            fg += t;
                        }
                        if (eff_nb < nb) for (eff_nb..nb) |kb| {
                            self.terms[(r * n + col) * nb + kb] = 0;
                        };
                        if (self.entry.kind == .moe_gu) {
                            var fu: f32 = 0.0;
                            const sup_u = ref.f16ToF32(sup[eu * rpe + n + col]);
                            for (0..eff_nb) |kb| {
                                const dot = ref.hsq4Dot(act, e_c, e_s, r, n + col, k, kb);
                                const t = @as(f32, @floatFromInt(dot)) * asc[r * nb + kb];
                                self.aux_terms[(r * n + col) * nb + kb] = @floatCast(t);
                                fu += t;
                            }
                            if (eff_nb < nb) for (eff_nb..nb) |kb| {
                                self.aux_terms[(r * n + col) * nb + kb] = 0;
                            };
                            const gb = ref.bf16ToF32(ref.f32ToBf16(fg * sup_g));
                            const ub = ref.bf16ToF32(ref.f32ToBf16(fu * sup_u));
                            const sg = ref.bf16ToF32(ref.f32ToBf16(ref.siluF32(gb)));
                            self.want_bf16[r * n + col] = ref.f32ToBf16(sg * ub);
                        } else {
                            self.want_bf16[r * n + col] = ref.f32ToBf16(fg * sup_g);
                        }
                    }
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
                self.in2 = try self.rig.input(codes);
                self.in3 = try self.rig.input(std.mem.sliceAsBytes(sup));
                self.in4 = try self.rig.input(sub);
                self.in5 = try self.rig.input(std.mem.sliceAsBytes(picks));
                self.out0 = try self.rig.output(m * n * 2);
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
            .blk_dec, .blk_pre => try self.hsq4.hsq4G16Gemm(s, self.in0, self.in1, self.in2, self.in3, self.out0, m, n, k, true),
            .rot_dec, .rot_pre => try self.hsq4.hsq4G16Gemm(s, self.in0, self.in1, self.in2, self.in3, self.out0, m, n, k, false),
            .cast_bf16 => try self.hsq4.castOut(s, self.in0, self.out0, m, n, n, .bf16),
            .bcast_sc => try self.ops.bcastRowScales(s, self.in0, self.out0, m, n),
            .q_bf16_blk => try self.ops.quantize(s, self.in0, self.in1, self.out0, self.out1, m, k, k, true, true, false, false),
            .q_bf16_row => try self.ops.quantize(s, self.in0, self.in1, self.out0, self.out1, m, k, k, true, false, false, false),
            .q_f32_blk => try self.ops.quantize(s, self.in0, self.in1, self.out0, self.out1, m, k, k, true, true, true, false),
            .q_f32_row => try self.ops.quantize(s, self.in0, self.in1, self.out0, self.out1, m, k, k, true, false, true, false),
            .moe_gu => try self.ops.moeGateUpSwiglu(s, self.in0, self.in1, self.in2, self.in3, self.in4, self.in5, self.out0, m, 1, n, k, 2),
            .moe_down => try self.ops.moeDown(s, self.in0, self.in1, self.in2, self.in3, self.in4, self.in5, self.out0, m, n, k, 2),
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
        const nb = self.shape.k / 128;
        if (self.isBfOut()) {
            for (want, mag, self.want_bf16, 0..) |*w, *mg, v, i| {
                w.* = @floatCast(ref.bf16ToF32(v));
                if (self.isBlk128()) {
                    var sum_mag: f64 = 0;
                    for (self.terms[i * nb ..][0..nb]) |t| sum_mag += @abs(t);
                    mg.* = sum_mag;
                } else mg.* = @abs(w.*);
            }
            return;
        }
        for (want, mag, self.want_f32, 0..) |*w, *mg, v, i| {
            w.* = @floatCast(v);
            if (self.isBlk128()) {
                var sum_mag: f64 = 0;
                for (self.terms[i * nb ..][0..nb]) |t| sum_mag += @abs(t);
                mg.* = sum_mag;
            } else mg.* = @abs(w.*);
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const nb = self.shape.k / 128;
        if (self.entry.kind == .moe_gu) {
            for (out, 0..) |*o, i| {
                const ws = self.aux_ws[i];
                const fg: f32 = @floatCast(ref.sumOrder(self.terms[i * nb ..][0..nb], acc, order) * ws);
                const fu: f32 = @floatCast(ref.sumOrder(self.aux_terms[i * nb ..][0..nb], acc, order) * ws);
                const gb = ref.bf16ToF32(ref.f32ToBf16(fg));
                const ub = ref.bf16ToF32(ref.f32ToBf16(fu));
                const sg = ref.bf16ToF32(ref.f32ToBf16(ref.siluF32(gb)));
                o.* = @floatCast(ref.bf16ToF32(ref.f32ToBf16(sg * ub)));
            }
            return;
        }
        if (self.entry.kind == .moe_down) {
            for (out, 0..) |*o, i| {
                const dv: f32 = @floatCast(ref.sumOrder(self.terms[i * nb ..][0..nb], acc, order) * self.aux_ws[i]);
                o.* = @floatCast(ref.bf16ToF32(ref.f32ToBf16(dv)));
            }
            return;
        }
        for (out, 0..) |*o, i| o.* = ref.sumOrder(self.terms[i * nb ..][0..nb], acc, order);
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        var nf: usize = 0;
        var fin: usize = 0;
        if (self.isQuant()) {
            const sc_got = std.mem.bytesAsSlice(f32, try self.rig.bytes(self.out1, self.want_sc.len * 4));
            for (sc_got, self.want_sc) |x, y| {
                if (!std.math.isFinite(y)) nf += 1 else fin += 1;
                if (!ref.matchF32(x, y)) return "sioq hsq4 quant scale mismatch";
            }
            if (gate == .nonfinite and (nf == 0 or fin == 0)) return "sioq hsq4 quant nonfinite proof missing";
            if (!std.mem.eql(u8, try self.rig.bytes(self.out0, self.want_i8.len), std.mem.sliceAsBytes(self.want_i8))) return "sioq hsq4 quant int8 mismatch";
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
            if (!ref.matchF32(x, y)) return "sioq hsq4 f32 output mismatch";
        }
        if (gate == .nonfinite and (nf == 0 or fin == 0)) return "sioq hsq4 nonfinite proof missing";
        return null;
    }
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    ops: cuda.sioq_hi6_lut64_ops.Hsq4Kernels,
    hsq4: cuda.sioq_hsq4_g16.Kernels,
    cases: [entries.len]Case = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var ops = try cuda.sioq_hi6_lut64_ops.Hsq4Kernels.load(gpu.d);
        errdefer ops.unload();
        var hsq4 = try cuda.sioq_hsq4_g16.Kernels.load(gpu.d);
        errdefer hsq4.unload();
        set.* = .{ .gpa = gpu.gpa, .ops = ops, .hsq4 = hsq4 };
        for (entries, &set.cases) |e, *x| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .ops = &set.ops, .hsq4 = &set.hsq4, .entry = e };
        for (&set.cases) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.cases) |*x| x.deinit();
        set.hsq4.unload();
        set.ops.unload();
        set.gpa.destroy(set);
    }
};
