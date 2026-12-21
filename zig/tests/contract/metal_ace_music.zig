//! Five-gate Metal contract suite and Gate 5 source resolver for ACE-Music-V1-Flash kernels.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ace_sources = @import("ace_music_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("metal_ace_music_ref.zig");

const c = contract.spec;
const g = contract.gates;
const rows_mod = contract.rows;
const Dense = contract.dense.Dense;

const rms_why = "a bf16 output follows the sum of squares as ss^-1/2: a bf16 sum's error is a few output ulps";
const no_sum_why = "pointwise op has no reductions";

const zero_pad: [64]u8 = @splat(0);

const MvArgs = extern struct { rows: u32, n: u32, k: u32, ldx: u32, ldy: u32, has_bias: u32, add_res: u32, out_f32: u32 };
const GemmArgs = extern struct { m: i32, n: i32, k: i32, ldx: i32, ldw: i32, ldy: i32, has_bias: i32, add_res: i32 };
const RmsNormArgs = extern struct { t: u32, d: u32, add_res: u32, eps: f32 };
const UnaryArgs = extern struct { n: u32 };
const MarkovArgs = extern struct { n: u32, rank: u32, prev_tok: u32, use_subset: u32 };
const Snake1dArgs = extern struct { t: u32, c: u32 };
const OutConvArgs = extern struct { t: u32, f: u32, c_in: u32 };

const Kind = enum { mv_f32, mv_bf16, gemm_bf16, rmsnorm, swiglu, markov, snake1d, conv7x7 };
const Control = enum { none, mv_fp16_sums, gemm_drop_tail, rms_drop_add_one, markov_fp16_sums };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = "ace_music linear am_bf16_mv fp32", .kind = .mv_f32 },
    .{ .name = "ace_music linear am_bf16_mv bf16", .kind = .mv_bf16 },
    .{ .name = "ace_music linear am_bf16_gemm", .kind = .gemm_bf16 },
    .{ .name = "ace_music qwen am_rmsnorm", .kind = .rmsnorm },
    .{ .name = "ace_music qwen am_swiglu", .kind = .swiglu },
    .{ .name = "ace_music dit_dec am_dspark_markov", .kind = .markov },
    .{ .name = "ace_music dit_dec am_snake1d", .kind = .snake1d },
    .{ .name = "ace_music dit_dec am_output_conv7x7", .kind = .conv7x7 },
    .{ .name = "control: ace_music linear am_bf16_mv fp16 sums", .kind = .mv_f32, .ctl = .mv_fp16_sums },
    .{ .name = "control: ace_music linear am_bf16_gemm drop tail", .kind = .gemm_bf16, .ctl = .gemm_drop_tail },
    .{ .name = "control: ace_music qwen am_rmsnorm drop add_one", .kind = .rmsnorm, .ctl = .rms_drop_add_one },
    .{ .name = "control: ace_music dit_dec am_dspark_markov fp16 sums", .kind = .markov, .ctl = .markov_fp16_sums },
};

fn ceilDiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

fn compileOptions() mtl.CompileOptions {
    var o = mtl.CompileOptions.mlx();
    o.math_mode = .safe;
    o.math_functions = .precise;
    return o;
}

pub const LimitsText = struct { here: []u8, pre_m5: []u8 };

/// Gate 5 source assembly matching gpu.zig for linear, qwen, and dit_dec libraries.
pub fn limitsText(a: std.mem.Allocator, device: mtl.Device, name: []const u8) !LimitsText {
    if (std.mem.startsWith(u8, name, "ace_music linear ")) {
        const prefix = if (device.tensorUnits()) "" else "#define TF_SIMD_FRAGS\n";
        const here = try std.mem.concat(a, u8, &.{ prefix, sources.nax, "\n", ace_sources.common, "\n", ace_sources.linear, "\n" });
        errdefer a.free(here);
        const pre = try std.mem.concat(a, u8, &.{ "#define TF_SIMD_FRAGS\n", sources.nax, "\n", ace_sources.common, "\n", ace_sources.linear, "\n" });
        return .{ .here = here, .pre_m5 = pre };
    }
    if (std.mem.startsWith(u8, name, "ace_music qwen ")) {
        const body = try std.mem.concat(a, u8, &.{ ace_sources.common, "\n", ace_sources.qwen, "\n" });
        errdefer a.free(body);
        return .{ .here = body, .pre_m5 = try a.dupe(u8, body) };
    }
    if (std.mem.startsWith(u8, name, "ace_music dit_dec ")) {
        const body = try std.mem.concat(a, u8, &.{ ace_sources.common, "\n", ace_sources.dit_dec, "\n" });
        errdefer a.free(body);
        return .{ .here = body, .pre_m5 = try a.dupe(u8, body) };
    }
    return error.UnknownLaunch;
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const fn_name: []const u8 = switch (v.kind) {
        .mv_f32, .mv_bf16 => "am_bf16_mv",
        .gemm_bf16 => "am_bf16_gemm",
        .rmsnorm => "am_rmsnorm",
        .swiglu => "am_swiglu",
        .markov => "am_dspark_markov",
        .snake1d => "am_snake1d",
        .conv7x7 => "am_output_conv7x7",
    };
    const prefix = if (device.tensorUnits()) "" else "#define TF_SIMD_FRAGS\n";
    const base_src = switch (v.kind) {
        .mv_f32, .mv_bf16, .gemm_bf16 => try std.mem.concat(a, u8, &.{ prefix, sources.nax, "\n", ace_sources.common, "\n", ace_sources.linear, "\n" }),
        .rmsnorm, .swiglu => try std.mem.concat(a, u8, &.{ ace_sources.common, "\n", ace_sources.qwen, "\n" }),
        .markov, .snake1d, .conv7x7 => try std.mem.concat(a, u8, &.{ ace_sources.common, "\n", ace_sources.dit_dec, "\n" }),
    };
    defer a.free(base_src);
    if (v.ctl == .none) return rig_.pipelineWith(device, base_src, fn_name, compileOptions());
    const needle: []const u8 = switch (v.ctl) {
        .mv_fp16_sums => "acc[r] += dot8_bf16(wv, xv);",
        .gemm_drop_tail => "for (int k0 = k_full; k0 < a.K; k0 += 16)",
        .rms_drop_add_one => "float(w[i]) + 1.0f",
        .markov_fp16_sums => "for (uint r = 0; r < a.rank; ++r) acc = fma(float(v2[r]), float(v1[r]), acc);",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .mv_fp16_sums => "acc[r] = float(half(acc[r]) + half(dot8_bf16(wv, xv)));",
        .gemm_drop_tail => "for (int k0 = k_full; k0 < k_full; k0 += 16)",
        .rms_drop_add_one => "float(w[i])",
        .markov_fp16_sums => "half hacc = 0.0h; for (uint r = 0; r < a.rank; ++r) hacc += half(v2[r]) * half(v1[r]); acc = float(hacc);",
        .none => unreachable,
    };
    if (std.mem.indexOf(u8, base_src, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, base_src, needle, repl);
    defer a.free(mutated);
    return rig_.pipelineWith(device, mutated, fn_name, compileOptions());
}

fn mvDepth(s: c.Shape) usize {
    return 8 * ((s.k + 255) / 256) + 8;
}

fn gemmDepth(s: c.Shape) usize {
    return s.k + 16;
}

fn rmsDepth(s: c.Shape) usize {
    return (s.k + 255) / 256 + 10;
}

fn markovDepth(s: c.Shape) usize {
    return s.k;
}

fn convDepth(s: c.Shape) usize {
    return 1 + 49 * s.k;
}

fn flatDepth(_: c.Shape) usize {
    return 1;
}

fn specOf(v: Variant) c.Spec {
    return switch (v.kind) {
        .mv_f32 => .{
            .name = v.name,
            .accum = .f32,
            .depth = mvDepth,
            .out = .f32,
            .tiles = .{ .{}, .{ .size = 8 }, .{ .size = 256, .step = 8, .min = 8 } },
            .served = &.{ .{ .rows = 1, .n = 256, .k = 2048 }, .{ .rows = 8, .n = 64, .k = 260 } },
        },
        .mv_bf16 => .{
            .name = v.name,
            .accum = .f32,
            .depth = mvDepth,
            .out = .bf16,
            .tiles = .{ .{}, .{ .size = 8 }, .{ .size = 256, .step = 8, .min = 8 } },
            .served = &.{ .{ .rows = 1, .n = 256, .k = 2048 }, .{ .rows = 8, .n = 64, .k = 260 } },
        },
        .gemm_bf16 => .{
            .name = v.name,
            .accum = .f32,
            .depth = gemmDepth,
            .out = .bf16,
            .tiles = .{ .{ .size = 64, .step = 16, .min = 16 }, .{ .size = 128, .step = 32, .min = 32 }, .{ .size = 16, .step = 16, .min = 16 } },
            .served = &.{ .{ .rows = 16, .n = 128, .k = 256 }, .{ .rows = 64, .n = 256, .k = 2048 }, .{ .rows = 17, .n = 35, .k = 24 } },
        },
        .rmsnorm => .{
            .name = v.name,
            .accum = .f32,
            .depth = rmsDepth,
            .ops = 8,
            .mids = 1,
            .out = .bf16,
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 32, .min = 32 } },
            .served = &.{ .{ .rows = 4, .n = 2048, .k = 2048 }, .{ .rows = 16, .n = 1024, .k = 1024 } },
            .sums = .{ .bf16 = 0, .why = rms_why },
        },
        .swiglu => .{
            .name = v.name,
            .accum = .none,
            .depth = flatDepth,
            .ops = 8,
            .mids = 1,
            .out = .bf16,
            .tiles = .{ .{}, .{ .size = 256, .step = 64, .min = 64 }, .{} },
            .served = &.{ .{ .rows = 4, .n = 512, .k = 1 }, .{ .rows = 16, .n = 1024, .k = 1 } },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = no_sum_why },
        },
        .markov => .{
            .name = v.name,
            .accum = .f32,
            .depth = markovDepth,
            .out = .f32,
            .tiles = .{ .{}, .{ .size = 256, .step = 64, .min = 64 }, .{} },
            .served = &.{ .{ .rows = 1, .n = 256, .k = 256 }, .{ .rows = 4, .n = 1024, .k = 256 } },
        },
        .snake1d => .{
            .name = v.name,
            .accum = .none,
            .depth = flatDepth,
            .ops = 16,
            .out = .f32,
            .tiles = .{ .{}, .{ .size = 256, .step = 64, .min = 64 }, .{} },
            .served = &.{ .{ .rows = 4, .n = 256, .k = 1 }, .{ .rows = 16, .n = 1024, .k = 1 } },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = no_sum_why },
        },
        .conv7x7 => .{
            .name = v.name,
            .accum = .f32,
            .depth = convDepth,
            .out = .f32,
            .served = &.{ .{ .rows = 5, .n = 8, .k = 128 }, .{ .rows = 8, .n = 16, .k = 128 } },
        },
    };
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipe: mtl.Pipeline,
    shape: c.Shape = undefined,
    dense: ?Dense = null,
    rms: ?rows_mod.Rows = null,
    h_bf_a: []u16 = &.{},
    h_bf_b: []u16 = &.{},
    h_f32_a: []f32 = &.{},
    h_f32_b: []f32 = &.{},
    h_f32_c: []f32 = &.{},
    conv_bias: [2]f32 = .{ 0, 0 },
    r_0: rig_.Ref = undefined,
    r_1: rig_.Ref = undefined,
    r_2: rig_.Ref = undefined,
    r_dummy: rig_.Ref = undefined,
    r_out: rig_.Ref = undefined,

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
        if (p.dense) |d| d.deinit();
        if (p.rms) |r| r.deinit();
        p.dense = null;
        p.rms = null;
        p.a.free(p.h_bf_a);
        p.a.free(p.h_bf_b);
        p.a.free(p.h_f32_a);
        p.a.free(p.h_f32_b);
        p.a.free(p.h_f32_c);
        p.h_bf_a = &.{};
        p.h_bf_b = &.{};
        p.h_f32_a = &.{};
        p.h_f32_b = &.{};
        p.h_f32_c = &.{};
        p.rig.reset();
    }

    fn prepareDense(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64, is_markov: bool) !void {
        const d = try Dense.init(p.a, shape, 1);
        p.dense = d;
        const w_bits = try p.a.alloc(u16, d.w.len);
        defer p.a.free(w_bits);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x5a5a);
        const rng = prng.random();
        const k = shape.k;
        if (fill == .stress) {
            const w_base: f32 = if (is_markov) 128.0 else 32.0;
            for (0..shape.rows) |r| for (0..k / 2) |i| {
                const v: f32 = 128.0;
                d.x[r * k + i] = c.toBf16(v);
                d.x[r * k + k / 2 + i] = c.toBf16(if (i < 8) v + 1.0 else v);
            };
            for (0..shape.n) |j| for (0..k / 2) |i| {
                w_bits[j * k + i] = c.toBf16(w_base);
                w_bits[j * k + k / 2 + i] = c.toBf16(-w_base);
            };
        } else {
            d.fillX(fill, seed, 2.0);
            for (w_bits) |*b| b.* = c.toBf16(if (fill == .nonfinite) 0.5 + rng.float(f32) else rng.float(f32) * 2 - 1);
        }
        for (d.w, w_bits) |*w, b| w.* = c.fromBf16(b);
        p.r_0 = try p.rig.input(std.mem.sliceAsBytes(w_bits));
        p.r_1 = try p.rig.input(std.mem.sliceAsBytes(d.x));
        p.r_dummy = try p.rig.input(&zero_pad);
        const elem_sz: usize = if (p.v.kind == .mv_f32 or is_markov) 4 else 2;
        p.r_out = try p.rig.output(d.outputs() * elem_sz);
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        if ((p.v.kind == .mv_f32 or p.v.kind == .mv_bf16) and shape.rows > 8) return false;
        if (p.v.kind == .rmsnorm and shape.k % 32 != 0) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        switch (p.v.kind) {
            .mv_f32, .mv_bf16, .gemm_bf16 => try p.prepareDense(shape, fill, seed, false),
            .markov => try p.prepareDense(shape, fill, seed, true),
            .rmsnorm => {
                const r = try rows_mod.Rows.init(p.a, .rms, shape);
                p.rms = r;
                r.fill(fill, seed);
                const w_raw = try p.a.alloc(u16, shape.k);
                defer p.a.free(w_raw);
                for (w_raw, r.w) |*raw, *eff| {
                    raw.* = c.toBf16(rng.float(f32) - 0.5);
                    eff.* = c.toBf16(c.fromBf16(raw.*) + 1.0);
                }
                p.r_0 = try p.rig.input(std.mem.sliceAsBytes(r.x));
                p.r_1 = try p.rig.input(std.mem.sliceAsBytes(w_raw));
                p.r_dummy = try p.rig.input(&zero_pad);
                p.r_out = try p.rig.output(r.outputs() * 2);
            },
            .swiglu => {
                const total = shape.rows * shape.n;
                p.h_bf_a = try p.a.alloc(u16, total);
                p.h_bf_b = try p.a.alloc(u16, total);
                for (p.h_bf_a) |*x| x.* = c.toBf16(rng.float(f32) * 8 - 4);
                for (p.h_bf_b) |*x| x.* = c.toBf16(if (fill == .nonfinite) 0.5 + rng.float(f32) else rng.float(f32) * 4 - 2);
                if (fill == .nonfinite) {
                    p.h_bf_a[0] = c.toBf16(std.math.nan(f32));
                    p.h_bf_a[shape.n] = c.toBf16(std.math.inf(f32));
                    p.h_bf_a[2 * shape.n] = c.toBf16(-std.math.inf(f32));
                    p.h_bf_b[3 * shape.n] = c.toBf16(std.math.inf(f32));
                }
                p.r_0 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_a));
                p.r_1 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_b));
                p.r_out = try p.rig.output(total * 2);
            },
            .snake1d => {
                const total = shape.rows * shape.n;
                p.h_f32_a = try p.a.alloc(f32, total);
                p.h_f32_b = try p.a.alloc(f32, shape.n);
                p.h_f32_c = try p.a.alloc(f32, shape.n);
                for (p.h_f32_a) |*x| x.* = rng.float(f32) * 8 - 4;
                for (p.h_f32_b) |*x| x.* = 0.5 + rng.float(f32);
                for (p.h_f32_c) |*x| x.* = 0.5 + rng.float(f32);
                if (fill == .nonfinite) {
                    p.h_f32_a[0] = std.math.nan(f32);
                    p.h_f32_a[shape.n] = std.math.inf(f32);
                    p.h_f32_a[2 * shape.n] = -std.math.inf(f32);
                }
                p.r_0 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_a));
                p.r_1 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_b));
                p.r_2 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_c));
                p.r_out = try p.rig.output(total * 4);
            },
            .conv7x7 => {
                const x_len = shape.rows * shape.n * shape.k;
                const w_len = 2 * 49 * shape.k;
                p.h_f32_a = try p.a.alloc(f32, x_len);
                p.h_f32_b = try p.a.alloc(f32, w_len);
                if (fill == .stress) {
                    p.conv_bias = .{ 0, 0 };
                    const half = shape.k / 2;
                    for (0..shape.rows * shape.n) |px| {
                        for (0..half) |ch| p.h_f32_a[px * shape.k + ch] = 256.0;
                        for (0..half) |ch| p.h_f32_a[px * shape.k + half + ch] = if (ch == 0) 257.0 else 256.0;
                    }
                    for (0..2 * 49) |tap| {
                        for (0..half) |ch| p.h_f32_b[tap * shape.k + ch] = 128.0;
                        for (0..half) |ch| p.h_f32_b[tap * shape.k + half + ch] = -128.0;
                    }
                } else {
                    p.conv_bias = .{ rng.float(f32) - 0.5, rng.float(f32) - 0.5 };
                    for (p.h_f32_a) |*x| x.* = rng.float(f32) * 2 - 1;
                    for (p.h_f32_b) |*w| w.* = if (fill == .nonfinite) 0.25 + rng.float(f32) else rng.float(f32) * 2 - 1;
                    if (fill == .nonfinite) {
                        p.h_f32_a[0] = std.math.nan(f32);
                        p.h_f32_a[(shape.n - 1) * shape.k + 1] = std.math.inf(f32);
                        p.h_f32_a[(shape.rows - 1) * shape.n * shape.k + 2] = -std.math.inf(f32);
                    }
                }
                p.r_0 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_a));
                p.r_1 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_b));
                p.r_2 = try p.rig.input(std.mem.asBytes(&p.conv_bias));
                p.r_out = try p.rig.output(shape.rows * shape.n * 2 * 4);
            },
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        const s = p.shape;
        if (p.v.kind == .markov) @memset(p.rig.bytes(p.r_out, s.rows * s.n * 4), 0);
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        switch (p.v.kind) {
            .mv_f32, .mv_bf16 => {
                e.setBuffer(p.r_0.buf, p.r_0.off, 0);
                e.setBuffer(p.r_1.buf, p.r_1.off, 1);
                e.setBuffer(p.r_dummy.buf, p.r_dummy.off, 2);
                e.setBuffer(p.r_out.buf, p.r_out.off, 3);
                e.setValue(MvArgs{ .rows = @intCast(s.rows), .n = @intCast(s.n), .k = @intCast(s.k), .ldx = @intCast(s.k), .ldy = @intCast(s.n), .has_bias = 0, .add_res = 0, .out_f32 = @intFromBool(p.v.kind == .mv_f32) }, 4);
                e.dispatchGroups(mtl.Size.of(ceilDiv(s.n, 8), 1, 1), mtl.Size.of(256, 1, 1));
            },
            .gemm_bf16 => {
                e.setBuffer(p.r_1.buf, p.r_1.off, 0);
                e.setBuffer(p.r_0.buf, p.r_0.off, 1);
                e.setBuffer(p.r_dummy.buf, p.r_dummy.off, 2);
                e.setBuffer(p.r_out.buf, p.r_out.off, 3);
                e.setValue(GemmArgs{ .m = @intCast(s.rows), .n = @intCast(s.n), .k = @intCast(s.k), .ldx = @intCast(s.k), .ldw = @intCast(s.k), .ldy = @intCast(s.n), .has_bias = 0, .add_res = 0 }, 4);
                e.dispatchGroups(mtl.Size.of(ceilDiv(s.n, 128), ceilDiv(s.rows, 64), 1), mtl.Size.of(128, 1, 1));
            },
            .rmsnorm => {
                e.setBuffer(p.r_0.buf, p.r_0.off, 0);
                e.setBuffer(p.r_dummy.buf, p.r_dummy.off, 1);
                e.setBuffer(p.r_1.buf, p.r_1.off, 2);
                e.setBuffer(p.r_out.buf, p.r_out.off, 3);
                e.setValue(RmsNormArgs{ .t = @intCast(s.rows), .d = @intCast(s.k), .add_res = 0, .eps = p.rms.?.eps }, 4);
                e.dispatchGroups(mtl.Size.of(s.rows, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .swiglu => {
                const n = s.rows * s.n;
                e.setBuffer(p.r_0.buf, p.r_0.off, 0);
                e.setBuffer(p.r_1.buf, p.r_1.off, 1);
                e.setBuffer(p.r_out.buf, p.r_out.off, 2);
                e.setValue(UnaryArgs{ .n = @intCast(n) }, 3);
                e.dispatchThreads(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .markov => {
                for (0..s.rows) |r| {
                    e.setBuffer(p.r_1.buf, p.r_1.off, 0);
                    e.setBuffer(p.r_0.buf, p.r_0.off, 1);
                    e.setBuffer(p.r_dummy.buf, p.r_dummy.off, 2);
                    e.setBuffer(p.r_out.buf, p.r_out.off + r * s.n * 4, 3);
                    e.setValue(MarkovArgs{ .n = @intCast(s.n), .rank = @intCast(s.k), .prev_tok = @intCast(r), .use_subset = 0 }, 4);
                    e.dispatchThreads(mtl.Size.of(s.n, 1, 1), mtl.Size.of(256, 1, 1));
                }
            },
            .snake1d => {
                const n = s.rows * s.n;
                e.setBuffer(p.r_0.buf, p.r_0.off, 0);
                e.setBuffer(p.r_1.buf, p.r_1.off, 1);
                e.setBuffer(p.r_2.buf, p.r_2.off, 2);
                e.setBuffer(p.r_out.buf, p.r_out.off, 3);
                e.setValue(Snake1dArgs{ .t = @intCast(s.rows), .c = @intCast(s.n) }, 4);
                e.dispatchThreads(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .conv7x7 => {
                e.setBuffer(p.r_0.buf, p.r_0.off, 0);
                e.setBuffer(p.r_1.buf, p.r_1.off, 1);
                e.setBuffer(p.r_2.buf, p.r_2.off, 2);
                e.setBuffer(p.r_out.buf, p.r_out.off, 3);
                e.setValue(OutConvArgs{ .t = @intCast(s.rows), .f = @intCast(s.n), .c_in = @intCast(s.k) }, 4);
                e.dispatchThreads(mtl.Size.of(s.n, s.rows, 1), mtl.Size.of(32, 8, 1));
            },
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return switch (p.v.kind) {
            .mv_f32, .mv_bf16, .gemm_bf16, .markov => p.dense.?.outputs(),
            .rmsnorm => p.rms.?.outputs(),
            .swiglu, .snake1d => p.shape.rows * p.shape.n,
            .conv7x7 => p.shape.rows * p.shape.n * 2,
        };
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        switch (p.v.kind) {
            .mv_f32, .mv_bf16, .gemm_bf16, .markov => try p.dense.?.reference(want, mag),
            .rmsnorm => try p.rms.?.reference(want, mag),
            .swiglu => ref.evalSwiglu(p.h_bf_a, p.h_bf_b, want, mag),
            .snake1d => ref.evalSnake1d(p.shape.rows, p.shape.n, p.h_f32_a, p.h_f32_b, p.h_f32_c, want, mag),
            .conv7x7 => try ref.evalConv7x7(p.a, p.shape.rows, p.shape.n, p.shape.k, p.h_f32_a, p.h_f32_b, p.conv_bias, null, .sequential, want, mag),
        }
    }

    pub fn bounds(p: *Probe, _: []const f64, _: []const f64, allow: []f64) !void {
        if (p.v.kind == .snake1d) ref.snake1dBounds(p.shape.rows, p.shape.n, p.h_f32_a, p.h_f32_c, allow);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        switch (p.v.kind) {
            .mv_f32, .mv_bf16, .gemm_bf16, .markov => try p.dense.?.simulate(acc, order, out),
            .rmsnorm => try p.rms.?.simulate(acc, order, out),
            .conv7x7 => try ref.evalConv7x7(p.a, p.shape.rows, p.shape.n, p.shape.k, p.h_f32_a, p.h_f32_b, p.conv_bias, acc, order, out, null),
            .swiglu, .snake1d => unreachable,
        }
    }

    pub fn kernel(p: *Probe) g.Kernel {
        const is_pointwise = p.v.kind == .swiglu or p.v.kind == .snake1d;
        return .{
            .spec = specOf(p.v),
            .ctx = p,
            .vt = if (is_pointwise) &vt_pointwise else &vt_full,
            .control = switch (p.v.ctl) {
                .none => null,
                .mv_fp16_sums, .markov_fp16_sums => .sums,
                .gemm_drop_tail, .rms_drop_add_one => .shapes,
            },
        };
    }

    const vt_full = g.hooks(Probe);
    const vt_pointwise = blk: {
        var v = vt_full;
        v.simulate = null;
        break :blk v;
    };
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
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
