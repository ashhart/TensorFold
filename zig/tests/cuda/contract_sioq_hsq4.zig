//! CUDA kernel contract tests and planted red controls for SiOQ v0.9.8 HSQ4_GAUSS_G16, cast, quant, and MoE.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum { blk_dec, blk_pre, rot_dec, rot_pre, cast_bf16, bcast_sc, moe_gu, moe_down };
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
    .{ .kind = .moe_gu, .name = "cuda sioq_hsq4_moe tf_sioq_hsq4_moe_gate_up_swiglu" },
    .{ .kind = .moe_gu, .fault = .drop_last_block, .name = "control: cuda sioq_hsq4_moe_gate_up_swiglu drops last block" },
    .{ .kind = .moe_down, .name = "cuda sioq_hsq4_moe tf_sioq_hsq4_moe_down" },
    .{ .kind = .moe_down, .fault = .drop_last_block, .name = "control: cuda sioq_hsq4_moe_down drops last block" },
};

const hsq4_tab = [256]i8{
    -8,   -6,   -5,  -4,  -3,  -2,  -1,  0,  0, 1,  2,  3,  4,  5,  6,   8,
    -16,  -13,  -10, -8,  -6,  -4,  -3,  -1, 1, 3,  4,  6,  8,  10, 13,  16,
    -23,  -19,  -15, -12, -9,  -6,  -4,  -1, 1, 4,  6,  9,  12, 15, 19,  23,
    -31,  -25,  -20, -16, -12, -9,  -5,  -2, 2, 5,  9,  12, 16, 20, 25,  31,
    -39,  -31,  -25, -20, -15, -11, -6,  -2, 2, 6,  11, 15, 20, 25, 31,  39,
    -47,  -38,  -30, -24, -18, -13, -8,  -3, 3, 8,  13, 18, 24, 30, 38,  47,
    -54,  -44,  -35, -28, -21, -15, -9,  -3, 3, 9,  15, 21, 28, 35, 44,  54,
    -62,  -50,  -40, -32, -24, -17, -10, -4, 4, 10, 17, 24, 32, 40, 50,  62,
    -70,  -56,  -45, -35, -27, -19, -11, -4, 4, 11, 19, 27, 35, 45, 56,  70,
    -78,  -63,  -50, -39, -30, -21, -13, -4, 4, 13, 21, 30, 39, 50, 63,  78,
    -85,  -69,  -55, -43, -33, -23, -14, -5, 5, 14, 23, 33, 43, 55, 69,  85,
    -93,  -75,  -60, -47, -36, -26, -15, -5, 5, 15, 26, 36, 47, 60, 75,  93,
    -101, -81,  -65, -51, -39, -28, -16, -6, 6, 16, 28, 39, 51, 65, 81,  101,
    -109, -88,  -70, -55, -42, -30, -18, -6, 6, 18, 30, 42, 55, 70, 88,  109,
    -116, -94,  -75, -59, -45, -32, -19, -7, 7, 19, 32, 45, 59, 75, 94,  116,
    -124, -100, -80, -63, -48, -34, -20, -7, 7, 20, 34, 48, 63, 80, 100, 124,
};

const dec_shapes = [_]c.Shape{ .{ .rows = 1, .n = 4, .k = 128 }, .{ .rows = 4, .n = 9, .k = 256 }, .{ .rows = 8, .n = 11, .k = 512 } };
const pre_shapes = [_]c.Shape{ .{ .rows = 16, .n = 32, .k = 128 }, .{ .rows = 129, .n = 65, .k = 512 } };
const cast_shapes = [_]c.Shape{ .{ .rows = 4, .n = 19, .k = 1 }, .{ .rows = 5, .n = 257, .k = 1 } };
const bcast_shapes = [_]c.Shape{ .{ .rows = 4, .n = 5, .k = 1 }, .{ .rows = 7, .n = 12, .k = 1 } };
const moe_shapes = [_]c.Shape{ .{ .rows = 4, .n = 5, .k = 128 }, .{ .rows = 5, .n = 9, .k = 256 } };

fn noDepth(_: c.Shape) usize {
    return 0;
}
fn k128Depth(s: c.Shape) usize {
    return s.k / 128;
}
fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}
fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}
fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0) return 0x7FC0;
    return @truncate((u +% (0x7FFF + ((u >> 16) & 1))) >> 16);
}
fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}
fn roundAs(v: f64, acc: c.Accum) f64 {
    return switch (acc) {
        .f32 => @floatCast(@as(f32, @floatCast(v))),
        .f16 => @floatCast(@as(f16, @floatCast(v))),
        .bf16 => @floatCast(bf16ToF32(f32ToBf16(@floatCast(v)))),
        .none => v,
    };
}
fn sumOrder(vals: []const f64, acc: c.Accum, order: g.Order) f64 {
    if (vals.len == 0) return 0;
    if (order == .sequential) {
        var s: f64 = 0;
        for (vals) |v| s = roundAs(s + roundAs(v, acc), acc);
        return s;
    }
    if (order == .strided) {
        var s0: f64 = 0;
        var s1: f64 = 0;
        for (vals, 0..) |v, i| if ((i & 1) == 0) {
            s0 = roundAs(s0 + roundAs(v, acc), acc);
        } else {
            s1 = roundAs(s1 + roundAs(v, acc), acc);
        };
        return roundAs(s0 + s1, acc);
    }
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
}
fn matchF32(got: f32, want: f32) bool {
    if (!std.math.isFinite(want)) return c.classOf(got) == c.classOf(want);
    if (!std.math.isFinite(got)) return false;
    return @as(u32, @bitCast(got)) == @as(u32, @bitCast(want));
}
fn matchBf16(got: u16, want: u16) bool {
    const wf = bf16ToF32(want);
    const gf = bf16ToF32(got);
    if (!std.math.isFinite(wf)) return c.classOf(gf) == c.classOf(wf);
    if (!std.math.isFinite(gf)) return false;
    return got == want;
}
fn hsq4Dot(act: []const i8, codes: []const u8, sub: []const u8, r: usize, col: usize, k: usize, kb: usize) i32 {
    const sub_b = k / 32;
    var dot: i32 = 0;
    for (0..128) |j| {
        const kk = kb * 128 + j;
        const cb = codes[col * (k / 2) + kk / 2];
        const q4: u8 = if ((kk & 1) == 0) (cb & 0xF) else (cb >> 4);
        const sb = sub[col * sub_b + kk / 32];
        const mg4: u8 = if (((kk / 16) & 1) == 0) (sb & 0xF) else (sb >> 4);
        dot += @as(i32, act[r * k + kk]) * hsq4_tab[(@as(usize, mg4) << 4) | q4];
    }
    return dot;
}

const Case = struct {
    rig: Rig,
    ops: *const cuda.sioq_hi6_lut64_ops.Hsq4Kernels,
    hsq4: *const cuda.sioq_hsq4_g16.Kernels,
    entry: Entry,
    shape: c.Shape = .{ .rows = 1, .n = 4, .k = 128 },
    in0: u64 = 0,
    in1: u64 = 0,
    in2: u64 = 0,
    in3: u64 = 0,
    in4: u64 = 0,
    in5: u64 = 0,
    out0: u64 = 0,
    want_f32: []f32 = &.{},
    want_bf16: []u16 = &.{},
    terms: []f64 = &.{},

    const vtable = g.hooks(Case);

    fn isBlk128(self: *const Case) bool {
        return self.entry.kind == .blk_dec or self.entry.kind == .blk_pre;
    }
    fn isBfOut(self: *const Case) bool {
        return self.entry.kind == .cast_bf16 or self.entry.kind == .moe_gu or self.entry.kind == .moe_down;
    }
    fn spec(self: *const Case) c.Spec {
        const is_pre = self.entry.kind == .blk_pre or self.entry.kind == .rot_pre;
        const is_dec = self.entry.kind == .blk_dec or self.entry.kind == .rot_dec;
        const is_moe = self.entry.kind == .moe_gu or self.entry.kind == .moe_down;
        return .{
            .name = self.entry.name,
            .accum = if (self.isBlk128()) .f32 else .none,
            .depth = if (self.isBlk128()) k128Depth else noDepth,
            .out = if (self.isBfOut()) .bf16 else .f32,
            .nan = .{ .stated = "NaN, +Inf, and -Inf propagate per IEEE FP32/BF16; invalid MoE experts write 0" },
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
        inline for (.{ "want_f32", "want_bf16", "terms" }) |f| {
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
        var prng = std.Random.DefaultPrng.init(seed +% m *% 109 +% n *% 23 +% k);
        const rnd = prng.random();
        switch (self.entry.kind) {
            .blk_dec, .blk_pre, .rot_dec, .rot_pre => {
                if (k == 0 or (k & 127) != 0) return false;
                const is_dec = self.entry.kind == .blk_dec or self.entry.kind == .rot_dec;
                if (is_dec and m > 8) return false;
                const per_row = !self.isBlk128();
                const nb = k / 128;
                const act = try a.alloc(i8, m * k);
                defer a.free(act);
                const asc = try a.alloc(f32, if (per_row) m else m * nb);
                defer a.free(asc);
                const codes = try a.alloc(u8, n * (k / 2));
                defer a.free(codes);
                const sub_b = k / 32;
                const hsc = try a.alloc(u8, n * 2 + n * sub_b);
                defer a.free(hsc);
                if (fill == .stress and !per_row) {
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
                    for (asc) |*v| v.* = 0.125 + @as(f32, @floatFromInt(rnd.intRangeAtMost(u8, 0, 7))) * 0.0625;
                    for (codes) |*v| v.* = rnd.int(u8);
                    for (0..n) |col| std.mem.writeInt(u16, hsc[col * 2 ..][0..2], f32ToF16(0.0625 * @as(f32, @floatFromInt(1 + (col % 8)))), .little);
                    for (hsc[n * 2 ..]) |*v| v.* = rnd.int(u8);
                }
                if (fill == .nonfinite and m >= 3) {
                    const stride: usize = if (per_row) 1 else nb;
                    asc[0] = std.math.nan(f32);
                    asc[stride] = std.math.inf(f32);
                    asc[2 * stride] = -std.math.inf(f32);
                }
                self.want_f32 = try a.alloc(f32, m * n);
                self.terms = try a.alloc(f64, m * n * nb);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..m) |r| for (0..n) |col| {
                    const super_w = f16ToF32(std.mem.readInt(u16, hsc[col * 2 ..][0..2], .little));
                    var facc: f32 = 0.0;
                    var iacc: i32 = 0;
                    for (0..eff_nb) |kb| {
                        const dot = hsq4Dot(act, codes, hsc[n * 2 + col * sub_b ..], r, col, k, kb);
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
                    self.want_bf16[i] = f32ToBf16(if (self.entry.fault == .bad_cast) x.* + 4.0 else x.*);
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
                for (act) |*v| v.* = rnd.intRangeAtMost(i8, -16, 16);
                for (asc) |*v| v.* = 0.25;
                for (codes) |*v| v.* = rnd.int(u8);
                for (sup) |*v| v.* = f32ToF16(0.125);
                for (sub) |*v| v.* = rnd.int(u8);
                for (picks, 0..) |*p, r| p.* = @intCast(r % num_experts);
                if (m >= 4) {
                    picks[2] = -1;
                    picks[3] = @intCast(num_experts);
                }
                if (fill == .nonfinite and m >= 4) {
                    asc[0] = std.math.nan(f32);
                    asc[nb] = std.math.inf(f32);
                }
                self.want_bf16 = try a.alloc(u16, m * n);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..m) |r| for (0..n) |col| {
                    const eid = picks[r];
                    if (eid < 0 or @as(usize, @intCast(eid)) >= num_experts) {
                        self.want_bf16[r * n + col] = 0;
                        continue;
                    }
                    const e: usize = @intCast(eid);
                    var acc_g: f32 = 0;
                    var acc_u: f32 = 0;
                    for (0..eff_nb) |kb| {
                        const dg = hsq4Dot(act, codes[e * rpe * cs ..], sub[e * rpe * ss ..], r, col, k, kb);
                        acc_g += @as(f32, @floatFromInt(dg)) * asc[r * nb + kb];
                        if (self.entry.kind == .moe_gu) {
                            const du = hsq4Dot(act, codes[e * rpe * cs ..], sub[e * rpe * ss ..], r, n + col, k, kb);
                            acc_u += @as(f32, @floatFromInt(du)) * asc[r * nb + kb];
                        }
                    }
                    const gv = acc_g * f16ToF32(sup[e * rpe + col]);
                    if (self.entry.kind == .moe_gu) {
                        const gb = bf16ToF32(f32ToBf16(gv));
                        const ub = bf16ToF32(f32ToBf16(acc_u * f16ToF32(sup[e * rpe + n + col])));
                        const sg = bf16ToF32(f32ToBf16(gb / (1.0 + @exp(-gb))));
                        self.want_bf16[r * n + col] = f32ToBf16(sg * ub);
                    } else {
                        self.want_bf16[r * n + col] = f32ToBf16(gv);
                    }
                };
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
            .moe_gu => try self.ops.moeGateUpSwiglu(s, self.in0, self.in1, self.in2, self.in3, self.in4, self.in5, self.out0, m, 1, n, k, 2),
            .moe_down => try self.ops.moeDown(s, self.in0, self.in1, self.in2, self.in3, self.in4, self.in5, self.out0, m, n, k, 2),
        }
        try s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.isBfOut()) {
            for (want, mag, self.want_bf16) |*w, *mg, v| {
                w.* = @floatCast(bf16ToF32(v));
                mg.* = @abs(w.*);
            }
            return;
        }
        if (self.isBlk128()) {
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
        if (self.isBfOut()) {
            const got = std.mem.bytesAsSlice(u16, try self.rig.bytes(self.out0, self.want_bf16.len * 2));
            for (got, self.want_bf16) |x, y| {
                if (!std.math.isFinite(bf16ToF32(y))) nf += 1 else fin += 1;
                if (!matchBf16(x, y)) return "sioq bf16 output mismatch";
            }
            if (gate == .nonfinite and (nf == 0 or fin == 0)) return "sioq bf16 nonfinite proof missing";
            return null;
        }
        const got = std.mem.bytesAsSlice(f32, try self.rig.bytes(self.out0, self.want_f32.len * 4));
        for (got, self.want_f32) |x, y| {
            if (!std.math.isFinite(y)) nf += 1 else fin += 1;
            if (!matchF32(x, y)) return "sioq hsq4 f32 output mismatch";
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
