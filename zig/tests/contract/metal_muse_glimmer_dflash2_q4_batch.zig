//! Five-gate Metal 4 NAX contract suite for batched multi-slot DFlash-2 Q4_g64 SK=8 lm_head kernels + controls.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;

const base = "muse_glimmer exl3 dfq8_nax ";
const sums_why = "fp32 NAX tensor and threadgroup partial accumulation rejects fp16 overflow under stress magnitudes";
const replaced_name = "mg_q4g64_nax_ks8_f32";

const Kind = enum { m2_f32, m4_f32 };
const Control = enum { none, drop_last_sg, bad_nib_shift, fp16_part };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    ctl: Control = .none,

    fn fnName(self: Variant) []const u8 {
        return switch (self.kind) {
            .m2_f32 => "mg_q4g64_nax_ks8_m2_f32",
            .m4_f32 => "mg_q4g64_nax_ks8_m4_f32",
        };
    }

    fn bm(self: Variant) u32 {
        return switch (self.kind) {
            .m2_f32 => 32,
            .m4_f32 => 64,
        };
    }
};

const variants = [_]Variant{
    .{ .name = base ++ "mg_q4g64_nax_ks8_m2_f32", .kind = .m2_f32 },
    .{ .name = base ++ "mg_q4g64_nax_ks8_m4_f32", .kind = .m4_f32 },
    .{ .name = base ++ "control: q4 m2 drop last sg", .kind = .m2_f32, .ctl = .drop_last_sg },
    .{ .name = base ++ "control: q4 m4 bad nib shift", .kind = .m4_f32, .ctl = .bad_nib_shift },
    .{ .name = base ++ "control: q4 m2 fp16 part", .kind = .m2_f32, .ctl = .fp16_part },
};

const m2_served = [_]c.Shape{
    .{ .rows = 15, .n = 16, .k = 512 },
    .{ .rows = 1, .n = 16, .k = 512 },
    .{ .rows = 16, .n = 16, .k = 512 },
    .{ .rows = 17, .n = 16, .k = 512 },
    .{ .rows = 30, .n = 32, .k = 6656 },
    .{ .rows = 31, .n = 16, .k = 512 },
    .{ .rows = 32, .n = 32, .k = 512 },
    .{ .rows = 48, .n = 32, .k = 1024 },
};

const m4_served = [_]c.Shape{
    .{ .rows = 15, .n = 16, .k = 512 },
    .{ .rows = 1, .n = 16, .k = 512 },
    .{ .rows = 16, .n = 16, .k = 512 },
    .{ .rows = 31, .n = 16, .k = 512 },
    .{ .rows = 33, .n = 16, .k = 512 },
    .{ .rows = 45, .n = 32, .k = 512 },
    .{ .rows = 60, .n = 32, .k = 6656 },
    .{ .rows = 63, .n = 16, .k = 512 },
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

fn packQ4Host(
    a: std.mem.Allocator,
    q: []const u4,
    scales: []const f16,
    mins: []const f16,
    n: usize,
    k: usize,
) !struct { wp: []u32, sp: []f16, deq: []f64 } {
    const groups = k / 64;
    const n_tiles = n / 16;
    const wp = try a.alloc(u32, n_tiles * groups * 32 * 4);
    errdefer a.free(wp);
    const sp = try a.alloc(f16, n_tiles * groups * 16 * 2);
    errdefer a.free(sp);
    const deq = try a.alloc(f64, n * k);
    errdefer a.free(deq);

    for (0..n_tiles) |nt| {
        const n0 = nt * 16;
        for (0..groups) |gr| {
            var w_tmp: [16][8]u32 = @splat(@splat(0));
            for (0..16) |rr| {
                const row = n0 + rr;
                const sc = scales[row * groups + gr];
                const mn = mins[row * groups + gr];
                const sp_idx = ((nt * groups + gr) * 16 + rr) * 2;
                sp[sp_idx + 0] = sc;
                sp[sp_idx + 1] = mn;
                const sc_f32: f32 = @floatCast(sc);
                const mn_f32: f32 = @floatCast(mn);
                for (0..8) |u| {
                    var word: u32 = 0;
                    for (0..8) |ni| {
                        const col = gr * 64 + u * 8 + ni;
                        const qv: u32 = q[row * k + col];
                        word |= qv << @intCast(ni * 4);
                        const bf = c.toBf16(@as(f32, @floatFromInt(qv)) * sc_f32 + mn_f32);
                        deq[row * k + col] = bf16ToF64(bf);
                    }
                    w_tmp[rr][u] = word;
                }
            }
            for (0..32) |lane| {
                const hx = (lane & 8) + ((lane & 1) << 2);
                const hy = ((lane & 16) >> 2) | ((lane >> 1) & 3);
                const w_off = hx >> 3;
                const sub_w = (lane & 1) << 2;
                const idx = ((nt * groups + gr) * 32 + lane) * 4;
                wp[idx + 0] = w_tmp[hy][sub_w + w_off];
                wp[idx + 1] = w_tmp[hy][sub_w + w_off + 2];
                wp[idx + 2] = w_tmp[hy + 8][sub_w + w_off];
                wp[idx + 3] = w_tmp[hy + 8][sub_w + w_off + 2];
            }
        }
    }
    return .{ .wp = wp, .sp = sp, .deq = deq };
}

fn compilePipes(a: std.mem.Allocator, device: mtl.Device, v: Variant) !struct { cand: mtl.Pipeline, base: mtl.Pipeline } {
    const src = sources.muse_glimmer_dflash2_q8;
    const base_lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
    defer base_lib.deinit();
    const base_pipe = try mtl.Pipeline.init(device, base_lib, replaced_name, false);
    errdefer base_pipe.deinit();
    if (v.ctl == .none) {
        const cand = try mtl.Pipeline.init(device, base_lib, v.fnName(), false);
        return .{ .cand = cand, .base = base_pipe };
    }
    if (v.ctl == .fp16_part) {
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
        return .{ .cand = try mtl.Pipeline.init(device, lib, v.fnName(), false), .base = base_pipe };
    }
    const needle: []const u8 = switch (v.ctl) {
        .drop_last_sg => "for (uint s = 0u; s < NSG; ++s) v += part[s][r][cc];",
        .bad_nib_shift => "const uint nibs = word >> nib_shift;",
        .fp16_part, .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .drop_last_sg => "for (uint s = 0u; s < NSG - 1u; ++s) v += part[s][r][cc];",
        .bad_nib_shift => "const uint nibs = word;",
        .fp16_part, .none => unreachable,
    };
    if (std.mem.indexOf(u8, src, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, src, needle, repl);
    defer a.free(mutated);
    const lib = try mtl.Library.fromSource(device, mutated, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return .{ .cand = try mtl.Pipeline.init(device, lib, v.fnName(), false), .base = base_pipe };
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipe: mtl.Pipeline,
    base_pipe: mtl.Pipeline,
    shape: c.Shape = undefined,
    h_x: []u16 = &.{},
    h_w: []f64 = &.{},
    r_x: rig_.Ref = undefined,
    r_wp: rig_.Ref = undefined,
    r_sp: rig_.Ref = undefined,
    r_y: rig_.Ref = undefined,
    r_ref_y: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        const pipes = try compilePipes(a, device, v);
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .pipe = pipes.cand,
            .base_pipe = pipes.base,
        };
    }

    fn deinit(p: *Probe) void {
        p.drop();
        p.pipe.deinit();
        p.base_pipe.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Probe) void {
        p.a.free(p.h_x);
        p.a.free(p.h_w);
        p.h_x = &.{};
        p.h_w = &.{};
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
        const q = try p.a.alloc(u4, n * k);
        defer p.a.free(q);
        const sc = try p.a.alloc(f16, n * groups);
        defer p.a.free(sc);
        const mn = try p.a.alloc(f16, n * groups);
        defer p.a.free(mn);

        if (fill == .stress) {
            // Each term is 256 * (15 * 0.5) = 1920 -> SG partial (64 terms) = 122880 > 65504 (overflows fp16!).
            @memset(p.h_x, c.toBf16(256.0));
            @memset(q, 15);
            @memset(sc, @as(f16, 0.5));
            @memset(mn, @as(f16, 0.0));
        } else if (fill == .nonfinite) {
            for (p.h_x) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            @memset(q, 1);
            @memset(sc, @as(f16, 0.25));
            @memset(mn, @as(f16, 0.0));
            p.h_x[0 * k + 0] = 0x7fc0; // row 0: NaN
            if (rows > 1) p.h_x[1 * k + 0] = 0x7f80; // row 1: +inf
            if (rows > 2) p.h_x[2 * k + 0] = 0xff80; // row 2: -inf
        } else {
            for (p.h_x) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.75);
            for (q) |*qv| qv.* = rng.int(u4);
            for (sc) |*s| s.* = @floatCast(0.01 + rng.float(f32) * 0.03);
            for (mn) |*m| m.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.2);
        }

        const packed_q4 = try packQ4Host(p.a, q, sc, mn, n, k);
        defer p.a.free(packed_q4.wp);
        defer p.a.free(packed_q4.sp);
        p.h_w = packed_q4.deq;

        p.r_x = try p.rig.input(std.mem.sliceAsBytes(p.h_x));
        p.r_wp = try p.rig.input(std.mem.sliceAsBytes(packed_q4.wp));
        p.r_sp = try p.rig.input(std.mem.sliceAsBytes(packed_q4.sp));
        p.r_y = try p.rig.output(rows * n * 4);
        p.r_ref_y = try p.rig.scratch(rows * n * 4);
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
        e.setBuffer(p.r_wp.buf, p.r_wp.off, 1);
        e.setBuffer(p.r_sp.buf, p.r_sp.off, 2);
        e.setBuffer(p.r_y.buf, p.r_y.off, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(m_tiles, n_tiles, 1), mtl.Size.of(256, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        const rows: u32 = @intCast(p.shape.rows);
        const n: u32 = @intCast(p.shape.n);
        const k: u32 = @intCast(p.shape.k);
        const m_tiles = (rows + 15) / 16;
        const n_tiles = n / 16;
        const args = DenseArgs{ .K = k, .N = n, .rows = rows, .x_stride = k, .y_stride = n };

        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.base_pipe);
        e.setBuffer(p.r_x.buf, p.r_x.off, 0);
        e.setBuffer(p.r_wp.buf, p.r_wp.off, 1);
        e.setBuffer(p.r_sp.buf, p.r_sp.off, 2);
        e.setBuffer(p.r_ref_y.buf, p.r_ref_y.off, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(n_tiles, m_tiles, 1), mtl.Size.of(256, 1, 1));
        try p.rig.finish(pass);
        return p.rig.bytes(p.r_ref_y, p.shape.rows * p.shape.n * 4);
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

        for (0..rows) |r| {
            for (0..n) |j| {
                var abs_s: f64 = 0;
                for (0..k) |q| {
                    const t = bf16ToF64(p.h_x[r * k + q]) * p.h_w[j * k + q];
                    terms[q] = t;
                    abs_s += @abs(t);
                }
                want[r * n + j] = if (acc) |ac| contract.rows.sumIn(ac, order, terms) else blk: {
                    var s: f64 = 0;
                    for (terms) |t| s += t;
                    break :blk s;
                };
                if (mag) |m| m[r * n + j] = abs_s;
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
        const bm: usize = p.v.bm();
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = .f32,
                .depth = depthOf,
                .ops = 4,
                .out = .f32,
                .nan = .propagate,
                .replaces = replaced_name,
                .tiles = .{ .{ .size = bm }, .{ .size = 16, .step = 16, .min = 16 }, .{ .size = 512, .step = 512, .min = 512 } },
                .served = if (bm == 64) &m4_served else &m2_served,
                .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = sums_why },
            },
            .ctx = p,
            .vt = &vt,
            .control = switch (p.v.ctl) {
                .none => null,
                .drop_last_sg, .bad_nib_shift => .shapes,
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
