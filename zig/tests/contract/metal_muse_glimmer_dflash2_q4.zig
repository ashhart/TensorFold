//! Five-gate Metal contract suite for Muse Glimmer 1.5 DFlash-2 SWAR Q4_g64 and softcap Top-K kernels.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;

const base = "muse_glimmer exl3 ";
const sums_why = "fp32 NAX tensor accumulation of bf16 Q4_g64 terms overflows fp16 under stress while fp32 stays exact";
const quant_rule = "finite groups match exact SWAR affine Q4_g64 layout (Wp + half2 Sp); +/-Inf yields non-finite Sp; isolated NaN leaves finite Sp and untouched groups exact";
const topk_rule = "NaN logits are skipped in Top-16 selection; +Inf saturates to +softcap*tanh(15); ties break to lower id";

const Kind = enum { quant, ks4_bf16, ks8_bf16, ks4_f32, ks8_f32, ks4_gu, topk_p1 };
const Control = enum { none, bad_pack_shift, bad_lo_mask, drop_ks8_hi, bad_hi_shift, group_ks8_f32, drop_gu_silu, drop_topk_cap };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = base ++ "df_q4 quant_packed", .kind = .quant },
    .{ .name = base ++ "df_q4 nax_ks4_bf16", .kind = .ks4_bf16 },
    .{ .name = base ++ "df_q4 nax_ks8_bf16", .kind = .ks8_bf16 },
    .{ .name = base ++ "df_q4 nax_ks4_f32", .kind = .ks4_f32 },
    .{ .name = base ++ "df_q4 nax_ks8_f32", .kind = .ks8_f32 },
    .{ .name = base ++ "df_q4 nax_ks4_gu_swiglu", .kind = .ks4_gu },
    .{ .name = base ++ "df softcap_topk_p1", .kind = .topk_p1 },
    .{ .name = base ++ "control: q4 quant bad nibble shift", .kind = .quant, .ctl = .bad_pack_shift },
    .{ .name = base ++ "control: q4 ks4 bad lo mask", .kind = .ks4_bf16, .ctl = .bad_lo_mask },
    .{ .name = base ++ "control: q4 ks8 drop upper half", .kind = .ks8_bf16, .ctl = .drop_ks8_hi },
    .{ .name = base ++ "control: q4 f32 bad hi shift", .kind = .ks4_f32, .ctl = .bad_hi_shift },
    .{ .name = base ++ "control: q4 ks8 f32 grouped sum", .kind = .ks8_f32, .ctl = .group_ks8_f32 },
    .{ .name = base ++ "control: q4 gu drop silu", .kind = .ks4_gu, .ctl = .drop_gu_silu },
    .{ .name = base ++ "control: df topk drop softcap", .kind = .topk_p1, .ctl = .drop_topk_cap },
};

const Q8SetupArgs = extern struct { N: u32, K: u32 };
const DenseArgs = extern struct { K: u32, N: u32, rows: u32, x_stride: u32, y_stride: u32 };
const DfTopkP1Args = extern struct { vocab: u32, rows: u32, chunks: u32, out_mult: f32, softcap: f32 };

fn bfToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}
fn bfToF64(u: u16) f64 {
    return @floatCast(bfToF32(u));
}
fn depthOf(sh: c.Shape) usize {
    return @max(sh.k, 16);
}
fn noDepth(_: c.Shape) usize {
    return 0;
}
fn needsNax(k: Kind) bool {
    return k != .quant and k != .topk_p1;
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const base_src: []const u8 = if (v.kind == .topk_p1) sources.muse_glimmer_dflash2 else sources.muse_glimmer_dflash2_q8;
    const fn_name: []const u8 = switch (v.kind) {
        .quant => "mg_q4g64_quant_packed",
        .ks4_bf16 => "mg_q4g64_nax_ks4_bf16",
        .ks8_bf16 => "mg_q4g64_nax_ks8_bf16",
        .ks4_f32 => "mg_q4g64_nax_ks4_f32",
        .ks8_f32 => "mg_q4g64_nax_ks8_f32",
        .ks4_gu => "mg_q4g64_nax_ks4_gu_swiglu",
        .topk_p1 => "mg_df_softcap_topk_p1",
    };
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, base_src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fn_name, false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .bad_pack_shift => "(w_tmp[hy][u1] << 4u)",
        .bad_lo_mask => "word & 0x0f0f0f0fu",
        .drop_ks8_hi => "for (uint s = 0u; s < uint(KS); ++s) v += part[s][r][cc];",
        .bad_hi_shift => "(word >> 4u) & 0x0f0f0f0fu",
        .group_ks8_f32 => "for (uint s = 0u; s < uint(KS); ++s) v += part[s][r][cc];",
        .drop_gu_silu => "bfloat(mg_silu(gv) * uv)",
        .drop_topk_cap => "if (do_cap) val = a.softcap * precise::tanh(",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .bad_pack_shift => "(w_tmp[hy][u1] << 3u)",
        .bad_lo_mask => "word & 0x07070707u",
        .drop_ks8_hi => "for (uint s = 0u; s < 4u; ++s) v += part[s][r][cc];",
        .bad_hi_shift => "(word >> 3u) & 0x0f0f0f0fu",
        .group_ks8_f32 => "for (uint grp = 0u; grp < uint(KS); grp += 4u) { float h = 0.0f; for (uint j = 0u; j < 4u; ++j) h += part[grp + j][r][cc]; v += h; }",
        .drop_gu_silu => "bfloat(gv * uv)",
        .drop_topk_cap => "if (do_cap) val = 1.0f * precise::tanh(",
        .none => unreachable,
    };
    if (std.mem.indexOf(u8, base_src, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, base_src, needle, repl);
    defer a.free(mutated);
    const lib = try mtl.Library.fromSource(device, mutated, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, fn_name, false);
}

fn rintNearestEven(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const f = @floor(x);
    const diff = x - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    const fi: i64 = @intFromFloat(f);
    return if (@mod(fi, 2) == 0) f else f + 1.0;
}

/// Host reference SWAR affine Q4_g64 packer matching `mg_q4g64_quant_packed`, also outputting decoded BF16 weights.
fn packQ4Host(w_bf: []const u16, n: usize, k: usize, wp: [][4]u32, sp: [][2]f16, dec_bf: ?[]u16) void {
    const groups = k / 64;
    const n_tiles = n / 16;
    for (0..n_tiles) |nt| {
        for (0..groups) |gr| {
            var w_tmp: [16][16]u32 = undefined;
            for (0..16) |rr| {
                const row = nt * 16 + rr;
                const off = row * k + gr * 64;
                var wmin: f32 = std.math.inf(f32);
                var wmax: f32 = -std.math.inf(f32);
                for (0..64) |ci| {
                    const v = bfToF32(w_bf[off + ci]);
                    if (!std.math.isNan(v)) {
                        if (v < wmin) wmin = v;
                        if (v > wmax) wmax = v;
                    }
                }
                const h_bias: f16 = @floatCast(wmin);
                const bias: f32 = @floatCast(h_bias);
                const range: f32 = @max(wmax - bias, 0.0);
                const h_sc: f16 = @floatCast(if (range > 0.0) range / 15.0 else 0.0);
                const sc: f32 = @floatCast(h_sc);
                const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                sp[(nt * groups + gr) * 16 + rr] = .{ h_sc, h_bias };
                for (0..16) |j| {
                    var word: u32 = 0;
                    for (0..4) |b| {
                        const ci = j * 4 + b;
                        const v = bfToF32(w_bf[off + ci]);
                        const qf = std.math.clamp(rintNearestEven((v - bias) * inv), 0.0, 15.0);
                        const q: u32 = if (std.math.isFinite(qf)) @intFromFloat(qf) else 0;
                        word |= (q & 0xf) << @intCast(b * 8);
                        if (dec_bf) |db| db[off + ci] = c.toBf16(@mulAdd(f32, @floatFromInt(q), sc, bias));
                    }
                    w_tmp[rr][j] = word;
                }
            }
            for (0..32) |lane| {
                const hx = (lane & 8) + ((lane & 1) << 2);
                const hy = ((lane & 16) >> 2) | ((lane >> 1) & 3);
                const wu0 = hx >> 2;
                const wu1 = wu0 + 4;
                const wv0 = wu0 + 8;
                const wv1 = wu1 + 8;
                wp[(nt * groups + gr) * 32 + lane] = .{
                    w_tmp[hy][wu0] | (w_tmp[hy][wu1] << 4),
                    w_tmp[hy + 8][wu0] | (w_tmp[hy + 8][wu1] << 4),
                    w_tmp[hy][wv0] | (w_tmp[hy][wv1] << 4),
                    w_tmp[hy + 8][wv0] | (w_tmp[hy + 8][wv1] << 4),
                };
            }
        }
    }
}

fn sumSlice(vals: []const f64, acc: ?c.Accum, order: g.Order) f64 {
    if (acc) |a| return contract.rows.sumIn(a, order, vals);
    var s: f64 = 0.0;
    for (vals) |v| s += v;
    return s;
}

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipe: mtl.Pipeline,
    served_buf: [3]c.Shape = undefined,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    out_mult: f32 = 0.5,
    softcap: f32 = 30.0,
    chunks: u32 = 2,
    h_x: []u16 = &.{},
    h_w: []u16 = &.{},
    h_dec_g: []u16 = &.{},
    h_dec_u: []u16 = &.{},
    h_wp_ref: [][4]u32 = &.{},
    h_sp_ref: [][2]f16 = &.{},
    h_logits: []f32 = &.{},
    r_in0: rig_.Ref = undefined,
    r_in1: rig_.Ref = undefined,
    r_in2: rig_.Ref = undefined,
    r_in3: rig_.Ref = undefined,
    r_in4: rig_.Ref = undefined,
    r_out0: rig_.Ref = undefined,
    r_out1: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        var p = Probe{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .pipe = try compilePipe(a, device, v),
        };
        p.served_buf = switch (v.kind) {
            .quant => .{ .{ .rows = 1, .n = 32, .k = 256 }, .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 1, .n = 32, .k = 1024 } },
            .ks8_bf16, .ks8_f32 => .{ .{ .rows = 1, .n = 32, .k = 512 }, .{ .rows = 15, .n = 64, .k = 1024 }, .{ .rows = 16, .n = 32, .k = 1024 } },
            .ks4_bf16, .ks4_f32, .ks4_gu => .{ .{ .rows = 1, .n = 32, .k = 256 }, .{ .rows = 15, .n = 64, .k = 512 }, .{ .rows = 16, .n = 32, .k = 1024 } },
            .topk_p1 => .{ .{ .rows = 1, .n = 512, .k = 512 }, .{ .rows = 4, .n = 1024, .k = 1024 }, .{ .rows = 15, .n = 512, .k = 512 } },
        };
        return p;
    }

    fn deinit(p: *Probe) void {
        p.drop();
        p.pipe.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Probe) void {
        inline for (.{ &p.h_x, &p.h_w, &p.h_dec_g, &p.h_dec_u, &p.h_wp_ref, &p.h_sp_ref, &p.h_logits }) |s| {
            p.a.free(s.*);
            s.* = &.{};
        }
        p.rig.reset();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const k_align: usize = if (p.v.kind == .ks8_bf16 or p.v.kind == .ks8_f32) 512 else 256;
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        if (p.v.kind == .topk_p1) {
            if (shape.n < 64 or shape.n > 4096) return false;
        } else {
            if (shape.n % 16 != 0 or shape.k % k_align != 0 or shape.k > 4096) return false;
        }
        p.drop();
        p.shape = shape;
        p.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        switch (p.v.kind) {
            .quant => {
                const n = shape.n;
                const k = shape.k;
                const groups = k / 64;
                const n_tiles = n / 16;
                p.h_w = try p.a.alloc(u16, n * k);
                p.h_wp_ref = try p.a.alloc([4]u32, n_tiles * groups * 32);
                p.h_sp_ref = try p.a.alloc([2]f16, n_tiles * groups * 16);
                for (p.h_w) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
                if (fill == .nonfinite) {
                    p.h_w[0] = 0x7f80;
                    p.h_w[k] = 0xff80;
                    p.h_w[2 * k] = 0x7fc1;
                }
                packQ4Host(p.h_w, n, k, p.h_wp_ref, p.h_sp_ref, null);
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_w));
                p.r_out0 = try p.rig.output(p.h_wp_ref.len * @sizeOf([4]u32));
                p.r_out1 = try p.rig.output(p.h_sp_ref.len * @sizeOf([2]f16));
            },
            .ks4_bf16, .ks8_bf16, .ks4_f32, .ks8_f32, .ks4_gu => {
                const rows = shape.rows;
                const n = shape.n;
                const k = shape.k;
                const groups = k / 64;
                const n_tiles = n / 16;
                p.h_x = try p.a.alloc(u16, rows * k);
                p.h_dec_g = try p.a.alloc(u16, n * k);
                const w_tmp = try p.a.alloc(u16, n * k);
                defer p.a.free(w_tmp);
                const wp = try p.a.alloc([4]u32, n_tiles * groups * 32);
                defer p.a.free(wp);
                const sp = try p.a.alloc([2]f16, n_tiles * groups * 16);
                defer p.a.free(sp);
                if (fill == .stress) {
                    @memset(p.h_x, c.toBf16(128.0));
                    @memset(w_tmp, c.toBf16(15.0));
                    for (0..n) |r| w_tmp[r * k] = c.toBf16(0.0);
                } else {
                    for (p.h_x) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
                    for (w_tmp) |*w| w.* = c.toBf16(if (fill == .nonfinite) 0.25 + rng.float(f32) * 0.75 else (rng.float(f32) * 2.0 - 1.0) * 0.5);
                    if (fill == .nonfinite) {
                        p.h_x[0] = 0x7fc1;
                        if (rows > 1) p.h_x[k] = 0x7f80;
                    } else if (p.v.kind == .ks8_f32) {
                        const s_step = (groups / 8) * 64; // Partials {1,0,0,0,-1,2^-25,0,0} -> 0x33000000.
                        @memset(p.h_x[0..k], 0);
                        p.h_x[0] = 0x3f80;
                        p.h_x[4 * s_step] = 0x3f80;
                        p.h_x[5 * s_step] = 0x3300;
                        @memset(w_tmp[0..64], 0x3f80);
                        @memset(w_tmp[4 * s_step ..][0..64], 0xbf80);
                        @memset(w_tmp[5 * s_step ..][0..64], 0x3f80);
                    }
                }
                packQ4Host(w_tmp, n, k, wp, sp, p.h_dec_g);
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_x));
                p.r_in1 = try p.rig.input(std.mem.sliceAsBytes(wp));
                p.r_in2 = try p.rig.input(std.mem.sliceAsBytes(sp));
                if (p.v.kind == .ks4_gu) {
                    p.h_dec_u = try p.a.alloc(u16, n * k);
                    if (fill == .stress) {
                        @memset(w_tmp, c.toBf16(15.0));
                        for (0..n) |r| w_tmp[r * k] = c.toBf16(0.0);
                    } else for (w_tmp) |*w| w.* = c.toBf16(if (fill == .nonfinite) 0.25 + rng.float(f32) * 0.75 else (rng.float(f32) * 2.0 - 1.0) * 0.5);
                    packQ4Host(w_tmp, n, k, wp, sp, p.h_dec_u);
                    p.r_in3 = try p.rig.input(std.mem.sliceAsBytes(wp));
                    p.r_in4 = try p.rig.input(std.mem.sliceAsBytes(sp));
                }
                const elem_bytes: usize = if (p.v.kind == .ks4_f32 or p.v.kind == .ks8_f32) 4 else 2;
                p.r_out0 = try p.rig.output(rows * n * elem_bytes);
            },
            .topk_p1 => {
                const rows = shape.rows;
                const vocab = shape.n;
                p.h_logits = try p.a.alloc(f32, rows * vocab);
                for (p.h_logits) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 10.0;
                if (fill == .random and rows > 1) {
                    const base_row = (rows - 1) * vocab;
                    for (0..vocab) |v| p.h_logits[base_row + v] = 1000.0 + @as(f32, @floatFromInt(v));
                }
                if (fill == .nonfinite) {
                    p.h_logits[3] = std.math.nan(f32);
                    p.h_logits[7] = std.math.inf(f32);
                    p.h_logits[vocab / 2 + 5] = -std.math.inf(f32);
                }
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_logits));
                p.r_out0 = try p.rig.output(rows * p.chunks * 16 * 4);
                p.r_out1 = try p.rig.output(rows * p.chunks * 16 * 4);
            },
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const n: u32 = @intCast(p.shape.n);
        const k: u32 = @intCast(p.shape.k);
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        switch (p.v.kind) {
            .quant => {
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_out0.buf, p.r_out0.off, 1);
                e.setBuffer(p.r_out1.buf, p.r_out1.off, 2);
                e.setValue(Q8SetupArgs{ .N = n, .K = k }, 3);
                e.dispatchGroups(mtl.Size.of(k / 64, n / 16, 1), mtl.Size.of(128, 1, 1));
            },
            .ks4_bf16, .ks8_bf16, .ks4_f32, .ks8_f32 => {
                const threads: usize = if (p.v.kind == .ks8_bf16 or p.v.kind == .ks8_f32) 256 else 128;
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_in1.buf, p.r_in1.off, 1);
                e.setBuffer(p.r_in2.buf, p.r_in2.off, 2);
                e.setBuffer(p.r_out0.buf, p.r_out0.off, 3);
                e.setValue(DenseArgs{ .K = k, .N = n, .rows = rows, .x_stride = k, .y_stride = n }, 4);
                e.dispatchGroups(mtl.Size.of(n / 16, (rows + 15) / 16, 1), mtl.Size.of(threads, 1, 1));
            },
            .ks4_gu => {
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_in1.buf, p.r_in1.off, 1);
                e.setBuffer(p.r_in2.buf, p.r_in2.off, 2);
                e.setBuffer(p.r_in3.buf, p.r_in3.off, 3);
                e.setBuffer(p.r_in4.buf, p.r_in4.off, 4);
                e.setBuffer(p.r_out0.buf, p.r_out0.off, 5);
                e.setValue(DenseArgs{ .K = k, .N = n, .rows = rows, .x_stride = k, .y_stride = n }, 6);
                e.dispatchGroups(mtl.Size.of(n / 16, (rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
            },
            .topk_p1 => {
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_out0.buf, p.r_out0.off, 1);
                e.setBuffer(p.r_out1.buf, p.r_out1.off, 2);
                e.setValue(DfTopkP1Args{ .vocab = n, .rows = rows, .chunks = p.chunks, .out_mult = p.out_mult, .softcap = p.softcap }, 3);
                e.dispatchGroups(mtl.Size.of(p.chunks, rows, 1), mtl.Size.of(256, 1, 1));
            },
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return switch (p.v.kind) {
            .quant => p.h_wp_ref.len * 16 + p.h_sp_ref.len * 4,
            .topk_p1 => p.shape.rows * p.chunks * 16 * 8,
            else => p.shape.rows * p.shape.n,
        };
    }

    fn evalGemm(p: *Probe, acc: ?c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        const rows = p.shape.rows;
        const n = p.shape.n;
        const k = p.shape.k;
        const tg = try p.a.alloc(f64, k);
        defer p.a.free(tg);
        const tu: []f64 = if (p.v.kind == .ks4_gu) try p.a.alloc(f64, k) else &.{};
        defer if (p.v.kind == .ks4_gu) p.a.free(tu);
        for (0..rows) |r| {
            for (0..n) |col| {
                var mg: f64 = 0.0;
                var mu: f64 = 0.0;
                for (0..k) |t| {
                    const xv = bfToF64(p.h_x[r * k + t]);
                    const pg = xv * bfToF64(p.h_dec_g[col * k + t]);
                    tg[t] = pg;
                    mg += @abs(pg);
                    if (p.v.kind == .ks4_gu) {
                        const pu = xv * bfToF64(p.h_dec_u[col * k + t]);
                        tu[t] = pu;
                        mu += @abs(pu);
                    }
                }
                const sg = sumSlice(tg, acc, order);
                const oi = r * n + col;
                if (p.v.kind == .ks4_gu) {
                    const su = sumSlice(tu, acc, order);
                    const gv = bfToF64(c.toBf16(@floatCast(sg)));
                    const uv = bfToF64(c.toBf16(@floatCast(su)));
                    want[oi] = siluF64(gv) * uv;
                    if (mag) |mb| mb[oi] = @max(mg * @abs(uv), mu * @abs(gv)) + @abs(want[oi]);
                } else {
                    want[oi] = sg;
                    if (mag) |mb| mb[oi] = mg;
                }
            }
        }
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        if (p.v.kind == .quant or p.v.kind == .topk_p1) {
            @memset(want, 0.0);
            @memset(mag, 0.0);
            return;
        }
        try p.evalGemm(null, .sequential, want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.evalGemm(acc, order, out, null);
    }

    pub fn check(p: *Probe, gate: g.Gate) !?[]const u8 {
        if (p.v.kind == .quant) {
            const wp_bytes = p.h_wp_ref.len * @sizeOf([4]u32);
            const sp_bytes = p.h_sp_ref.len * @sizeOf([2]f16);
            const got_wp = p.rig.bytes(p.r_out0, wp_bytes);
            const got_sp = p.rig.bytes(p.r_out1, sp_bytes);
            if (gate == .nonfinite) {
                const sp_sl = std.mem.bytesAsSlice([2]f16, got_sp);
                const wp_sl = std.mem.bytesAsSlice([4]u32, got_wp);
                if (std.math.isFinite(@as(f32, @floatCast(sp_sl[0][0])))) return "expected non-finite Sp scale for +Inf group";
                if (std.math.isFinite(@as(f32, @floatCast(sp_sl[1][0]))) or std.math.isFinite(@as(f32, @floatCast(sp_sl[1][1])))) return "expected non-finite Sp for -Inf group";
                for (sp_sl[2..], 2..) |s, idx| {
                    if (!std.math.isFinite(@as(f32, @floatCast(s[0]))) or !std.math.isFinite(@as(f32, @floatCast(s[1])))) return "expected finite Sp for NaN and finite groups";
                    if (!std.mem.eql(u8, std.mem.asBytes(&s), std.mem.asBytes(&p.h_sp_ref[idx]))) return "finite or NaN-group Sp mismatch";
                }
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(wp_sl[32..]), std.mem.sliceAsBytes(p.h_wp_ref[32..]))) return "untouched finite group Wp mismatch";
                return null;
            }
            if (!std.mem.eql(u8, got_sp, std.mem.sliceAsBytes(p.h_sp_ref))) return "Q4_g64 Sp half2 mismatch";
            if (!std.mem.eql(u8, got_wp, std.mem.sliceAsBytes(p.h_wp_ref))) return "Q4_g64 Wp packed nibbles mismatch";
            return null;
        }
        if (p.v.kind == .topk_p1) {
            const rows = p.shape.rows;
            const vocab = p.shape.n;
            const per = (vocab + p.chunks - 1) / p.chunks;
            const out_elems = rows * p.chunks * 16;
            const got_v = std.mem.bytesAsSlice(f32, p.rig.bytes(p.r_out0, out_elems * 4));
            const got_i = std.mem.bytesAsSlice(u32, p.rig.bytes(p.r_out1, out_elems * 4));
            var used = try p.a.alloc(bool, per);
            defer p.a.free(used);
            for (0..rows) |r| {
                for (0..p.chunks) |ch| {
                    const v0 = ch * per;
                    const v1 = @min(vocab, v0 + per);
                    @memset(used[0 .. v1 - v0], false);
                    for (0..16) |m| {
                        var bv: f32 = -std.math.inf(f32);
                        var bi: u32 = 0xffffffff;
                        for (v0..v1) |v| {
                            if (used[v - v0]) continue;
                            const raw = p.h_logits[r * vocab + v];
                            const val: f32 = if (std.math.isNan(raw)) raw else @floatCast(@as(f64, p.softcap) * std.math.tanh(std.math.clamp(@as(f64, raw * p.out_mult) / @as(f64, p.softcap), -15.0, 15.0)));
                            if (val > bv or (val == bv and @as(u32, @intCast(v)) < bi)) {
                                bv = val;
                                bi = @intCast(v);
                            }
                        }
                        if (bi != 0xffffffff) used[bi - v0] = true;
                        const oi = (r * p.chunks + ch) * 16 + m;
                        if (got_i[oi] != bi) return "df softcap_topk_p1 winner index mismatch";
                        if (std.math.isNan(got_v[oi]) or @abs(@as(f64, got_v[oi]) - @as(f64, bv)) > 2e-4) return "df softcap_topk_p1 softcapped value mismatch";
                    }
                }
            }
            return null;
        }
        return null;
    }

    pub fn intervals(p: *Probe, low: []f64, high: []f64) !void {
        @memset(low, -std.math.floatMax(f64));
        @memset(high, std.math.floatMax(f64));
        if (p.v.kind == .ks8_f32 and p.fill == .random) {
            const exact: f64 = @as(f32, @bitCast(@as(u32, 0x33000000)));
            low[0] = exact;
            high[0] = exact;
        }
    }

    pub fn kernel(p: *Probe) g.Kernel {
        const is_raw = (p.v.kind == .quant or p.v.kind == .topk_p1);
        const out_dt: @FieldType(c.Spec, "out") = switch (p.v.kind) {
            .quant, .topk_p1 => .raw,
            .ks4_f32, .ks8_f32 => .f32,
            .ks4_bf16, .ks8_bf16, .ks4_gu => .bf16,
        };
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = if (is_raw) .none else .f32,
                .depth = if (is_raw) noDepth else depthOf,
                .ops = if (is_raw) 0 else 8,
                .out = out_dt,
                .nan = switch (p.v.kind) {
                    .quant => .{ .stated = quant_rule },
                    .topk_p1 => .{ .stated = topk_rule },
                    else => .propagate,
                },
                .served = &p.served_buf,
                .sums = if (is_raw)
                    .{ .f16 = 0, .bf16 = 0, .exact = true, .why = "packing / selection kernel, no dot-product sums" }
                else
                    .{ .f16 = 4, .bf16 = 0, .exact = false, .why = sums_why },
            },
            .ctx = p,
            .vt = if (is_raw) &vt_raw else if (p.v.kind == .ks8_f32) &vt_ks8_f32 else &vt_gemm,
            .control = if (p.v.ctl == .none) null else .shapes,
        };
    }

    fn vtable(comptime no_sim: bool, comptime no_chk: bool, comptime no_int: bool) g.VTable {
        var v = g.hooks(Probe);
        if (no_sim) v.simulate = null;
        if (no_chk) v.check = null;
        if (no_int) v.intervals = null;
        return v;
    }
    const vt_raw = vtable(true, false, true);
    const vt_gemm = vtable(false, true, true);
    const vt_ks8_f32 = vtable(false, true, false);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (variants) |v| {
            if (needsNax(v.kind) and !device.tensorUnits()) continue;
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, v);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
