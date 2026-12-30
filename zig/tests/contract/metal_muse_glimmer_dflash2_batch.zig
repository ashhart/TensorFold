//! Five-gate Metal 4 NAX contract suite for batched multi-slot DFlash-2 Q8_g64 SK=8 kernels + planted controls.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;

const base = "muse_glimmer exl3 dfq8_nax ";
const sums_why = "fp32 NAX tensor and threadgroup partial accumulation rejects fp16 overflow under stress magnitudes";

const Kind = enum { dense_m2_bf16, dense_m2_f32, dense_m4_bf16, dense_m4_f32, gu_m2 };
const Control = enum { none, drop_last_sg, drop_silu, fp16_part };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    ctl: Control = .none,

    fn fnName(self: Variant) []const u8 {
        return switch (self.kind) {
            .dense_m2_bf16 => "mg_q8g64_nax_ks8_m2_bf16",
            .dense_m2_f32 => "mg_q8g64_nax_ks8_m2_f32",
            .dense_m4_bf16 => "mg_q8g64_nax_ks8_m4_bf16",
            .dense_m4_f32 => "mg_q8g64_nax_ks8_m4_f32",
            .gu_m2 => "mg_q8g64_nax_ks8_m2_gu_swiglu",
        };
    }

    fn bm(self: Variant) u32 {
        return switch (self.kind) {
            .dense_m4_bf16, .dense_m4_f32 => 64,
            else => 32,
        };
    }

    fn isF32Out(self: Variant) bool {
        return self.kind == .dense_m2_f32 or self.kind == .dense_m4_f32;
    }

    fn isGu(self: Variant) bool {
        return self.kind == .gu_m2;
    }
};

const variants = [_]Variant{
    .{ .name = base ++ "mg_q8g64_nax_ks8_m2_bf16", .kind = .dense_m2_bf16 },
    .{ .name = base ++ "mg_q8g64_nax_ks8_m2_f32", .kind = .dense_m2_f32 },
    .{ .name = base ++ "mg_q8g64_nax_ks8_m4_bf16", .kind = .dense_m4_bf16 },
    .{ .name = base ++ "mg_q8g64_nax_ks8_m4_f32", .kind = .dense_m4_f32 },
    .{ .name = base ++ "mg_q8g64_nax_ks8_m2_gu_swiglu", .kind = .gu_m2 },
    .{ .name = base ++ "control: m2_bf16 drop last sg", .kind = .dense_m2_bf16, .ctl = .drop_last_sg },
    .{ .name = base ++ "control: m2_gu_swiglu drop silu", .kind = .gu_m2, .ctl = .drop_silu },
    .{ .name = base ++ "control: m2_f32 fp16 part", .kind = .dense_m2_f32, .ctl = .fp16_part },
};

const m2_served = [_]c.Shape{
    .{ .rows = 17, .n = 16, .k = 512 },
    .{ .rows = 30, .n = 32, .k = 512 },
    .{ .rows = 32, .n = 32, .k = 512 },
    .{ .rows = 48, .n = 32, .k = 1024 },
};

const m4_served = [_]c.Shape{
    .{ .rows = 33, .n = 16, .k = 512 },
    .{ .rows = 45, .n = 32, .k = 512 },
    .{ .rows = 64, .n = 32, .k = 512 },
    .{ .rows = 120, .n = 32, .k = 1024 },
};

const DenseArgs = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
};

fn depthOf(sh: c.Shape) usize {
    return sh.k + 16;
}

fn bf16ToF64(u: u16) f64 {
    const f: f32 = @bitCast(@as(u32, u) << 16);
    return @as(f64, f);
}

fn packQ8Host(
    a: std.mem.Allocator,
    q: []const i8,
    scales: []const f16,
    n: usize,
    k: usize,
) !struct { wp: []u32, sp: []f16, deq: []f64 } {
    const groups = k / 64;
    const n_tiles = n / 16;
    const wp = try a.alloc(u32, n_tiles * groups * 64 * 4);
    errdefer a.free(wp);
    const sp = try a.alloc(f16, n_tiles * groups * 16);
    errdefer a.free(sp);
    const deq = try a.alloc(f64, n * k);
    errdefer a.free(deq);

    for (0..n_tiles) |nt| {
        const n0 = nt * 16;
        for (0..groups) |gr| {
            var w_tmp: [16][16]u32 = @splat(@splat(0));
            for (0..16) |rr| {
                const row = n0 + rr;
                const sc = scales[row * groups + gr];
                sp[(nt * groups + gr) * 16 + rr] = sc;
                const sc_f32: f32 = @floatCast(sc);
                for (0..16) |u| {
                    var word: u32 = 0;
                    for (0..4) |bi| {
                        const col = gr * 64 + u * 4 + bi;
                        const qv = q[row * k + col];
                        const byte: u32 = @as(u8, @bitCast(qv));
                        word |= byte << @intCast(bi * 8);
                        const bf = c.toBf16(@as(f32, @floatFromInt(qv)) * sc_f32);
                        deq[row * k + col] = bf16ToF64(bf);
                    }
                    w_tmp[rr][u] = word;
                }
            }
            for (0..2) |sg| {
                for (0..32) |lane| {
                    const hx = (lane & 8) + ((lane & 1) << 2);
                    const hy = ((lane & 16) >> 2) | ((lane >> 1) & 3);
                    const col0 = (sg << 3) + (hx >> 2);
                    const col1 = col0 + 4;
                    const idx = (((nt * groups + gr) * 2 + sg) * 32 + lane) * 4;
                    wp[idx + 0] = w_tmp[hy][col0];
                    wp[idx + 1] = w_tmp[hy][col1];
                    wp[idx + 2] = w_tmp[hy + 8][col0];
                    wp[idx + 3] = w_tmp[hy + 8][col1];
                }
            }
        }
    }
    return .{ .wp = wp, .sp = sp, .deq = deq };
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const src = sources.muse_glimmer_dflash2_q8;
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, v.fnName(), false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .drop_last_sg => "for (uint s = 0u; s < NSG; ++s) v += part[s][r][cc];",
        .drop_silu => "bfloat(mg_silu(gv) * uv)",
        .fp16_part => "threadgroup float part[8][16][16];\n  mg_q8g64_nax_ks_impl<OutT, 8u, MB>",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .drop_last_sg => "for (uint s = 0u; s < NSG - 1u; ++s) v += part[s][r][cc];",
        .drop_silu => "bfloat(gv * uv)",
        .fp16_part => "threadgroup float part[8][16][16];\n  mg_q8g64_nax_ks_impl<OutT, 8u, MB>",
        .none => unreachable,
    };
    if (v.ctl == .fp16_part) {
        // Plant an FP16 threadgroup partial store in mg_store_q8_tile so stress sums overflow 65504 -> +inf.
        const n1 = "part[sg][hy][hx + e] = acc[base_e + e];";
        const r1 = "part[sg][hy][hx + e] = float(half(acc[base_e + e]));";
        const n2 = "part[sg][hy + 8u][hx + e] = acc[base_e + 4 + e];";
        const r2 = "part[sg][hy + 8u][hx + e] = float(half(acc[base_e + 4 + e]));";
        if (std.mem.indexOf(u8, src, n1) == null or std.mem.indexOf(u8, src, n2) == null) return error.ControlNotPlanted;
        const m1 = try std.mem.replaceOwned(u8, a, src, n1, r1);
        defer a.free(m1);
        const m2 = try std.mem.replaceOwned(u8, a, m1, n2, r2);
        defer a.free(m2);
        const lib = try mtl.Library.fromSource(device, m2, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, v.fnName(), false);
    }
    if (std.mem.indexOf(u8, src, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, src, needle, repl);
    defer a.free(mutated);
    const lib = try mtl.Library.fromSource(device, mutated, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, v.fnName(), false);
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipe: mtl.Pipeline,
    shape: c.Shape = undefined,
    h_x: []u16 = &.{},
    h_wg: []f64 = &.{},
    h_wu: []f64 = &.{},
    r_x: rig_.Ref = undefined,
    r_wgp: rig_.Ref = undefined,
    r_sgp: rig_.Ref = undefined,
    r_wup: rig_.Ref = undefined,
    r_sup: rig_.Ref = undefined,
    r_y: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .pipe = try compilePipe(a, device, v),
        };
    }

    fn deinit(p: *Probe) void {
        p.drop();
        p.pipe.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Probe) void {
        p.a.free(p.h_x);
        p.a.free(p.h_wg);
        p.a.free(p.h_wu);
        p.h_x = &.{};
        p.h_wg = &.{};
        p.h_wu = &.{};
        p.rig.reset();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 128 or shape.n == 0 or (shape.n & 15) != 0 or shape.k < 512 or (shape.k & 511) != 0)
            return false;
        p.drop();
        p.shape = shape;
        const rows = shape.rows;
        const n = shape.n;
        const k = shape.k;
        const groups = k / 64;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        p.h_x = try p.a.alloc(u16, rows * k);
        const qg = try p.a.alloc(i8, n * k);
        defer p.a.free(qg);
        const scg = try p.a.alloc(f16, n * groups);
        defer p.a.free(scg);

        if (fill == .stress) {
            // Each term is 256 * 127 * 0.0625 = 2032 -> SG partial (64 terms) = 130048 > 65504 (overflows fp16!).
            @memset(p.h_x, c.toBf16(256.0));
            @memset(qg, 127);
            @memset(scg, @as(f16, 0.0625));
        } else if (fill == .nonfinite) {
            for (p.h_x) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            @memset(qg, 1);
            @memset(scg, @as(f16, 0.25));
            p.h_x[0 * k + 0] = 0x7fc0; // row 0: NaN
            if (rows > 1) p.h_x[1 * k + 0] = 0x7f80; // row 1: +inf
            if (rows > 2) p.h_x[2 * k + 0] = 0xff80; // row 2: -inf
        } else {
            for (p.h_x) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.75);
            for (qg) |*q| q.* = rng.intRangeAtMost(i8, -127, 127);
            for (scg) |*s| s.* = @floatCast(0.002 + rng.float(f32) * 0.006);
        }

        const packed_g = try packQ8Host(p.a, qg, scg, n, k);
        defer p.a.free(packed_g.wp);
        defer p.a.free(packed_g.sp);
        p.h_wg = packed_g.deq;

        p.r_x = try p.rig.input(std.mem.sliceAsBytes(p.h_x));
        p.r_wgp = try p.rig.input(std.mem.sliceAsBytes(packed_g.wp));
        p.r_sgp = try p.rig.input(std.mem.sliceAsBytes(packed_g.sp));

        if (p.v.isGu()) {
            const qu = try p.a.alloc(i8, n * k);
            defer p.a.free(qu);
            const scu = try p.a.alloc(f16, n * groups);
            defer p.a.free(scu);
            if (fill == .stress) {
                @memset(qu, 1);
                @memset(scu, @as(f16, 0.0009765625)); // 1/1024 -> sum_u = 128.0 exact
            } else if (fill == .nonfinite) {
                @memset(qu, 1);
                @memset(scu, @as(f16, 0.25));
            } else {
                for (qu) |*q| q.* = rng.intRangeAtMost(i8, -127, 127);
                for (scu) |*s| s.* = @floatCast(0.002 + rng.float(f32) * 0.006);
            }
            const packed_u = try packQ8Host(p.a, qu, scu, n, k);
            defer p.a.free(packed_u.wp);
            defer p.a.free(packed_u.sp);
            p.h_wu = packed_u.deq;
            p.r_wup = try p.rig.input(std.mem.sliceAsBytes(packed_u.wp));
            p.r_sup = try p.rig.input(std.mem.sliceAsBytes(packed_u.sp));
        }

        const out_elem_bytes: usize = if (p.v.isF32Out()) 4 else 2;
        p.r_y = try p.rig.output(rows * n * out_elem_bytes);
        return true;
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const n: u32 = @intCast(p.shape.n);
        const k: u32 = @intCast(p.shape.k);
        const bm = p.v.bm();
        const m_tiles = (rows + bm - 1) / bm;
        const n_tiles = n / 16;
        const args = DenseArgs{ .K = k, .N = n, .rows = rows, .x_stride = k, .y_stride = n };

        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        e.setBuffer(p.r_x.buf, p.r_x.off, 0);
        e.setBuffer(p.r_wgp.buf, p.r_wgp.off, 1);
        e.setBuffer(p.r_sgp.buf, p.r_sgp.off, 2);
        if (p.v.isGu()) {
            e.setBuffer(p.r_wup.buf, p.r_wup.off, 3);
            e.setBuffer(p.r_sup.buf, p.r_sup.off, 4);
            e.setBuffer(p.r_y.buf, p.r_y.off, 5);
            e.setValue(args, 6);
        } else {
            e.setBuffer(p.r_y.buf, p.r_y.off, 3);
            e.setValue(args, 4);
        }
        e.dispatchGroups(mtl.Size.of(m_tiles, n_tiles, 1), mtl.Size.of(256, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return p.shape.rows * p.shape.n;
    }

    fn eval(p: *Probe, acc: ?c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        const rows = p.shape.rows;
        const n = p.shape.n;
        const k = p.shape.k;
        const terms = try p.a.alloc(f64, k);
        defer p.a.free(terms);
        const terms_u: []f64 = if (p.v.isGu()) try p.a.alloc(f64, k) else &.{};
        defer if (p.v.isGu()) p.a.free(terms_u);

        for (0..rows) |r| {
            for (0..n) |j| {
                var abs_g: f64 = 0;
                for (0..k) |q| {
                    const xv = bf16ToF64(p.h_x[r * k + q]);
                    const tg = xv * p.h_wg[j * k + q];
                    terms[q] = tg;
                    abs_g += @abs(tg);
                }
                const sg = if (acc) |ac| contract.rows.sumIn(ac, order, terms) else blk: {
                    var s: f64 = 0;
                    for (terms) |t| s += t;
                    break :blk s;
                };
                if (!p.v.isGu()) {
                    want[r * n + j] = sg;
                    if (mag) |m| m[r * n + j] = abs_g;
                } else {
                    var abs_u: f64 = 0;
                    for (0..k) |q| {
                        const xv = bf16ToF64(p.h_x[r * k + q]);
                        const tu = xv * p.h_wu[j * k + q];
                        terms_u[q] = tu;
                        abs_u += @abs(tu);
                    }
                    const su = if (acc) |ac| contract.rows.sumIn(ac, order, terms_u) else blk: {
                        var s: f64 = 0;
                        for (terms_u) |t| s += t;
                        break :blk s;
                    };
                    const gv = if (std.math.isFinite(sg)) bf16ToF64(c.toBf16(@floatCast(sg))) else sg;
                    const uv = if (std.math.isFinite(su)) bf16ToF64(c.toBf16(@floatCast(su))) else su;
                    const silu_g = gv * (1.0 / (1.0 + @exp(-gv)));
                    want[r * n + j] = silu_g * uv;
                    if (mag) |m| m[r * n + j] = abs_g * @abs(uv) + abs_u * @abs(silu_g) + @abs(silu_g * uv);
                }
            }
        }
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.eval(null, .sequential, want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.eval(acc, order, out, null);
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = .f32,
                .depth = depthOf,
                .ops = if (p.v.isGu()) 16 else 4,
                .out = if (p.v.isF32Out()) .f32 else .bf16,
                .nan = .propagate,
                .served = if (p.v.bm() == 64) &m4_served else &m2_served,
                .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = sums_why },
            },
            .ctx = p,
            .vt = &vt,
            .control = switch (p.v.ctl) {
                .none => null,
                .drop_last_sg, .drop_silu => .shapes,
                .fp16_part => .sums,
            },
        };
    }

    const vt = g.hooks(Probe);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        for (variants) |v| {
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
