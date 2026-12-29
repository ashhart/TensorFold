//! gfx12 NVFP4 W4A16 WMMA (quant/nvfp4_wmma.hpp): packed codes, fp32/BF16/SwiGLU, byte baselines and controls.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const quant = core.quant;
const nw = hip.nvfp4_wmma;

/// Registrations: three epilogues, row invariance, SwiGLU & scalar-scale byte baselines, and five planted controls.
pub const Mode = enum {
    f32,
    bf16,
    swiglu,
    /// Each row its own m = 1 launch, each projection alone, replacing the grouped launch of every row.
    rows,
    /// Fused SwiGLU decode/wide kernels byte-equal to separate BF16 gate/up projections followed by tf_silu_mul.
    swiglu_bytes,
    /// Post-group scale placement byte-equal to scalar tf_nvfp4_gemm on overflow, underflow, cancellation & exact sums.
    scalar_scale,
    /// Each 16-deep step summed in BF16: red at gate 4.
    ctl_bf16_sum,
    /// One-row launches summing each step's K halves high half first: red at gate 3 against the all-rows launch.
    ctl_halves,
    /// The 128-row wide kernel with each 16-deep step summed in BF16: red at gate 4.
    ctl_wide_bf16_sum,
    /// Fused SwiGLU without intermediate BF16 round points: red at gate 3 against separate BF16 + tf_silu_mul.
    ctl_swiglu_unrounded,
    /// Pre-scaled e2m1 levels before WMMA instead of post-group fmaf: red at gate 3 against scalar tf_nvfp4_gemm.
    ctl_prescaled,

    pub fn symbol(m: Mode) [:0]const u8 {
        return switch (m) {
            .ctl_bf16_sum => "tf_ctl_nv4_bf16_sum",
            .ctl_halves => "tf_ctl_nv4_halves",
            .ctl_wide_bf16_sum => "tf_ctl_nv4_wide_bf16_sum",
            .ctl_swiglu_unrounded => "tf_ctl_nv4_swiglu_unrounded",
            .ctl_prescaled => "tf_ctl_nv4_prescaled",
            else => unreachable,
        };
    }

    fn epi(m: Mode) nw.Epi {
        return switch (m) {
            .bf16 => .bf16,
            .swiglu, .swiglu_bytes, .ctl_swiglu_unrounded => .swiglu,
            else => .f32,
        };
    }

    fn isSwiglu(m: Mode) bool {
        return m.epi() == .swiglu;
    }

    fn isScalarScale(m: Mode) bool {
        return m == .scalar_scale or m == .ctl_prescaled;
    }

    pub fn control(m: Mode) ?g.Gate {
        return switch (m) {
            .ctl_bf16_sum, .ctl_wide_bf16_sum => .sums,
            .ctl_halves, .ctl_swiglu_unrounded, .ctl_prescaled => .shapes,
            else => null,
        };
    }
};

/// The WMMA chain of the dense gfx12 tile: k exact products through at most k fp32 roundings.
fn depth(s: c.Shape) usize {
    return @FieldType(hip.Launcher, "dense").depthWmma12(s.k);
}

/// Every `choose` pick: r16, r32_w4, r32, r48, r64, d128 across 1-3 grouped projections.
const served = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 256 },     .{ .rows = 7, .n = 128, .k = 512 },    .{ .rows = 16, .n = 96, .k = 1024 },
    .{ .rows = 17, .n = 256, .k = 256 },   .{ .rows = 32, .n = 64, .k = 1024 },   .{ .rows = 32, .n = 7712, .k = 256 },
    .{ .rows = 33, .n = 160, .k = 512 },   .{ .rows = 48, .n = 128, .k = 512 },   .{ .rows = 64, .n = 256, .k = 1024 },
    .{ .rows = 65, .n = 64, .k = 512 },    .{ .rows = 100, .n = 256, .k = 256 },  .{ .rows = 128, .n = 128, .k = 256 },
    .{ .rows = 129, .n = 96, .k = 1024 },  .{ .rows = 200, .n = 160, .k = 256 },  .{ .rows = 256, .n = 64, .k = 512 },
    .{ .rows = 100, .n = 7712, .k = 256 }, .{ .rows = 65, .n = 32768, .k = 256 }, .{ .rows = 1, .n = 64, .k = 16384 },
    .{ .rows = 7, .n = 64, .k = 16384 },   .{ .rows = 33, .n = 64, .k = 16384 },
};
/// SwiGLU: r16, r32_pair, r48, r64, and d128_pair across all tile boundaries.
const served_swiglu = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 256 },   .{ .rows = 7, .n = 128, .k = 1024 },  .{ .rows = 16, .n = 64, .k = 512 },
    .{ .rows = 17, .n = 96, .k = 256 },  .{ .rows = 32, .n = 64, .k = 1024 },  .{ .rows = 33, .n = 128, .k = 512 },
    .{ .rows = 48, .n = 96, .k = 512 },  .{ .rows = 49, .n = 64, .k = 256 },   .{ .rows = 64, .n = 96, .k = 512 },
    .{ .rows = 65, .n = 64, .k = 256 },  .{ .rows = 100, .n = 128, .k = 256 }, .{ .rows = 128, .n = 64, .k = 512 },
    .{ .rows = 129, .n = 32, .k = 256 }, .{ .rows = 200, .n = 96, .k = 256 },  .{ .rows = 256, .n = 64, .k = 256 },
    .{ .rows = 4, .n = 64, .k = 4096 },
};
/// Scalar scale placement baseline across col1..col4, gemm, and every WMMA decode/wide tile regime.
const served_scalar = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 256 },  .{ .rows = 4, .n = 64, .k = 256 },   .{ .rows = 5, .n = 64, .k = 256 },
    .{ .rows = 16, .n = 96, .k = 512 }, .{ .rows = 17, .n = 128, .k = 256 }, .{ .rows = 32, .n = 64, .k = 512 },
    .{ .rows = 33, .n = 96, .k = 256 }, .{ .rows = 48, .n = 64, .k = 256 },  .{ .rows = 64, .n = 128, .k = 256 },
    .{ .rows = 65, .n = 64, .k = 256 }, .{ .rows = 128, .n = 96, .k = 256 }, .{ .rows = 129, .n = 64, .k = 256 },
    .{ .rows = 4, .n = 64, .k = 4096 },
};
const served_bf16_sum = [_]c.Shape{.{ .rows = 4, .n = 64, .k = 4096 }};
const served_halves = [_]c.Shape{ .{ .rows = 7, .n = 64, .k = 1024 }, .{ .rows = 17, .n = 96, .k = 512 }, .{ .rows = 200, .n = 128, .k = 256 } };
const served_wide_bf16_sum = [_]c.Shape{.{ .rows = 200, .n = 64, .k = 4096 }};
const served_unit_ctl = [_]c.Shape{.{ .rows = 4, .n = 64, .k = 256 }};

pub fn spec(m: Mode) c.Spec {
    const tiles: [3]c.Tile = if (m.control() == null)
        .{ .{ .size = 128 }, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = nw.block, .step = nw.block, .min = nw.block } }
    else
        .{ .{}, .{}, .{} };
    return .{
        .name = switch (m) {
            .f32 => "hip tf_nv4 NVFP4 W4A16 WMMA (fp32 out)",
            .bf16 => "hip tf_nv4 NVFP4 W4A16 WMMA (bf16 out)",
            .swiglu => "hip tf_nv4 NVFP4 W4A16 WMMA (bf16 silu(gate) * up)",
            .rows => "hip tf_nv4 NVFP4 W4A16 WMMA, one row a launch",
            .swiglu_bytes => "hip tf_nv4 NVFP4 W4A16 WMMA SwiGLU == separate bf16 + tf_silu_mul",
            .scalar_scale => "hip tf_nv4 NVFP4 W4A16 WMMA scale placement == scalar tf_nvfp4_gemm",
            .ctl_bf16_sum => "control: NVFP4 WMMA tile summed in bf16",
            .ctl_halves => "control: NVFP4 WMMA one-row launch summing K halves high first",
            .ctl_wide_bf16_sum => "control: NVFP4 WMMA wide 128-row tile summed in bf16",
            .ctl_swiglu_unrounded => "control: NVFP4 WMMA SwiGLU without intermediate bf16 round points",
            .ctl_prescaled => "control: NVFP4 WMMA pre-scaled e2m1 levels before dot product",
        },
        .accum = .f32,
        .depth = depth,
        .ops = 1,
        .out = if (m.epi() == .f32) .f32 else .bf16,
        .served = switch (m) {
            .swiglu, .swiglu_bytes => &served_swiglu,
            .scalar_scale => &served_scalar,
            .ctl_bf16_sum => &served_bf16_sum,
            .ctl_halves => &served_halves,
            .ctl_wide_bf16_sum => &served_wide_bf16_sum,
            .ctl_swiglu_unrounded, .ctl_prescaled => &served_unit_ctl,
            else => &served,
        },
        .tiles = tiles,
        .replaces = switch (m) {
            .rows, .ctl_halves => "tf_nv4 grouped launch of every row (Launcher.nvfp4_wmma.go)",
            .swiglu_bytes, .ctl_swiglu_unrounded => "separate tf_nv4 (.bf16) gate and up then tf_silu_mul",
            .scalar_scale, .ctl_prescaled => "scalar tf_nvfp4_gemm (quant/nvfp4_tiles.hpp)",
            else => null,
        },
    };
}

/// Up to three projections a launch of whole 32-column tiles (q | k | v), each with its own global scale.
const Split = struct {
    n: [3]usize = .{ 0, 0, 0 },
    at: [3]usize = .{ 0, 0, 0 },
    len: usize = 0,

    fn of(n: usize) Split {
        const t = n / 32;
        var s: Split = .{};
        const widths: [3]usize = if (t >= 3) .{ 32, 32 * ((t - 1) / 2), n - 32 - 32 * ((t - 1) / 2) } else if (t == 2) .{ 32, 32, 0 } else .{ n, 0, 0 };
        var at: usize = 0;
        for (widths) |w| if (w > 0) {
            s.n[s.len] = w;
            s.at[s.len] = at;
            at += w;
            s.len += 1;
        };
        return s;
    }
};

const multipliers = [_]f32{ 1, 0.75, 1.25 };
const exact_x_vals = [_]u16{ 0xc000, 0xbfc0, 0xbf80, 0xbf00, 0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000 };

pub const Nv4 = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    mode: Mode,
    arena: std.heap.ArenaAllocator,
    planted: ?hip.Function = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    split: Split = .{},
    projections: usize = 1,
    x: []u16 = &.{},
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    globals: [3]f32 = .{ 1, 1, 1 },
    gv: []f64 = &.{},
    uv: []f64 = &.{},
    gm: []f64 = &.{},
    um: []f64 = &.{},
    dx: u64 = 0,
    dc: u64 = 0,
    ds: u64 = 0,
    ds_bf16: u64 = 0,
    dp: u64 = 0,
    out: u64 = 0,

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, m: Mode) Nv4 {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .l = l, .mode = m, .arena = .init(a) };
    }

    pub fn deinit(t: *Nv4) void {
        t.arena.deinit();
        t.rig.deinit();
    }

    const vt = g.hooks(Nv4);

    pub fn kernel(t: *Nv4) g.Kernel {
        return .{ .spec = spec(t.mode), .ctx = t, .vt = &vt, .control = t.mode.control() };
    }

    fn width(t: *const Nv4) usize {
        return if (t.mode.epi() == .f32) 4 else 2;
    }

    fn plantSwigluCounterexample(t: *Nv4) void {
        const s = t.shape;
        const k = s.k;
        // Row 0, col 0: gate = 0.5 + 1/512 = 0.501953125, up = 1.0 -> 0x3e9f (rounded) vs 0x3ea0 (unrounded)
        @memset(t.x[0..k], 0);
        t.x[0] = 0x3f00;
        t.x[1] = 0x3b00;
        @memset(t.codes[0 .. k / 2], 0);
        @memset(t.codes[s.n * (k / 2) ..][0 .. k / 2], 0);
        t.codes[0] = 0x22;
        t.codes[s.n * (k / 2)] = 0x04;
        @memset(t.scales[0 .. k / 16], 0x38);
        @memset(t.scales[s.n * (k / 16) ..][0 .. k / 16], 0x38);
        if (s.rows >= 5) {
            t.x[1 * k + 3] = c.toBf16(std.math.nan(f32));
            t.x[2 * k + 5] = c.toBf16(std.math.inf(f32));
            t.x[3 * k + 7] = c.toBf16(std.math.inf(f32));
            t.x[3 * k + k - 1] = c.toBf16(-std.math.inf(f32));
        }
    }

    fn plantScalarScaleCases(t: *Nv4) void {
        const s = t.shape;
        const k = s.k;
        const k2 = k / 2;
        const kg = k / 16;
        for (0..s.n) |col| t.codes[col * k2] = (t.codes[col * k2] & 0xf0) | (2 | @as(u8, @intCast((col & 1) << 3)));
        // Col 0: 0x7f7f * 6.0 * (1/8) -> +inf; col 1: * 0 -> NaN; col 2: 2^-125 * 0.5 * 2^-9; col 3: +2^23 + 0.5 - 2^23
        t.codes[0] = (t.codes[0] & 0xf0) | 7;
        t.scales[0] = 0x20;
        t.codes[1 * k2] = (t.codes[1 * k2] & 0xf0) | 7;
        t.scales[1 * kg] = 0x00;
        t.codes[2 * k2] = (t.codes[2 * k2] & 0xf0) | 1;
        t.scales[2 * kg] = 0x01;
        t.codes[3 * k2 + 0] = (t.codes[3 * k2 + 0] & 0xf0) | 4;
        t.codes[3 * k2 + 8] = (t.codes[3 * k2 + 8] & 0xf0) | 2;
        t.codes[3 * k2 + 16] = (t.codes[3 * k2 + 16] & 0xf0) | 12;
        t.scales[3 * kg + 0] = 0x78;
        t.scales[3 * kg + 1] = 0x38;
        t.scales[3 * kg + 2] = 0x78;
        const specials = [_]u16{ 0x7f7f, 0x0100, 0x4680, c.toBf16(std.math.inf(f32)) };
        for (specials, 0..) |val, r| if (r < s.rows) {
            @memset(t.x[r * k ..][0..k], 0);
            t.x[r * k] = val;
        };
        if (s.rows >= 3) {
            t.x[2 * k + 16] = 0x3f00;
            t.x[2 * k + 32] = 0x4680;
        }
    }

    /// x BF16 in [-1, 1), any code, scales over E4M3's finite range (SwiGLU: [0.5, 2)); stress: integers, see below.
    pub fn prepare(t: *Nv4, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or !nw.fits(s.n, s.k)) return false;
        if ((t.mode == .ctl_bf16_sum or t.mode == .ctl_swiglu_unrounded or t.mode == .ctl_prescaled) and s.rows > 16) return false;
        t.rig.reset();
        _ = t.arena.reset(.retain_capacity);
        const a = t.arena.allocator();
        t.shape = s;
        t.fill = fill;
        const is_sw = t.mode.isSwiglu();
        const is_sc = t.mode.isScalarScale();
        t.projections = if (is_sw) 2 else 1;
        t.split = if (is_sw or is_sc) .{ .n = .{ s.n, 0, 0 }, .at = .{ 0, 0, 0 }, .len = 1 } else Split.of(s.n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const k = s.k;
        const x_scale: f32 = if (t.mode == .swiglu_bytes or t.mode == .ctl_swiglu_unrounded) @floatCast(1 / @sqrt(@as(f64, @floatFromInt(k)))) else 1;

        t.x = try a.alloc(u16, s.rows * k);
        for (0..s.rows) |r| for (0..k) |j| {
            const row = t.x[r * k ..][0..k];
            row[j] = switch (fill) {
                .stress => if (j < k / 2) c.toBf16(@as(f32, @floatFromInt(1 + rng.uintLessThan(u8, 3))) / 2) else row[j - k / 2] ^ 0x8000,
                else => if (is_sc and fill == .random) exact_x_vals[rng.uintLessThan(usize, exact_x_vals.len)] else c.toBf16((rng.float(f32) * 2 - 1) * x_scale),
            };
        };
        if (fill == .nonfinite and s.rows >= 4) {
            t.x[1 * k + 3] = c.toBf16(std.math.nan(f32));
            t.x[2 * k + 5] = c.toBf16(std.math.inf(f32));
            t.x[3 * k + 7] = c.toBf16(std.math.inf(f32));
            t.x[3 * k + k - 1] = c.toBf16(-std.math.inf(f32));
        }
        const p = t.projections;
        t.codes = try a.alloc(u8, p * s.n * k / 2);
        const levels = [_]u8{ 2, 4, 5, 6, 7 };
        for (t.codes) |*b| b.* = if (fill == .stress)
            levels[rng.uintLessThan(u8, levels.len)] | (levels[rng.uintLessThan(u8, levels.len)] << 4)
        else
            rng.int(u8);
        t.scales = try a.alloc(u8, p * s.n * (k / quant.nvfp4.group));
        for (t.scales, 0..) |*b, idx| b.* = if (fill == .stress)
            0x38
        else if (idx == 1)
            0x80
        else if (is_sw)
            (0x30 + rng.uintLessThan(u8, 0x10)) | (if (rng.boolean()) @as(u8, 0x80) else 0)
        else
            rng.uintLessThan(u8, 0x7f) | (if (rng.boolean()) @as(u8, 0x80) else 0);
        const unit_global = fill == .random and (is_sc or t.mode == .swiglu_bytes or t.mode == .ctl_swiglu_unrounded);
        const base: f32 = if (fill == .stress) 0.5 else if (unit_global) 1 else @floatCast(1 / @sqrt(@as(f64, @floatFromInt(k))));
        for (&t.globals, multipliers) |*gl, mul| gl.* = if (fill == .stress or unit_global) base else base * mul;

        if (fill == .random) {
            if (t.mode == .swiglu_bytes or t.mode == .ctl_swiglu_unrounded) t.plantSwigluCounterexample();
            if (is_sc) t.plantScalarScaleCases();
        }

        t.dx = try t.rig.input(std.mem.sliceAsBytes(t.x));
        t.dc = try t.rig.input(t.codes);
        t.ds = try t.rig.input(t.scales);
        t.ds_bf16 = 0;
        if (is_sc) {
            const sb = try a.alloc(u16, t.scales.len);
            for (sb, t.scales) |*dst, b| {
                const scale: f32 = @floatCast(quant.fp8.e4m3(b));
                dst.* = @truncate(@as(u32, @bitCast(scale)) >> 16);
            }
            t.ds_bf16 = try t.rig.input(std.mem.sliceAsBytes(sb));
        }
        t.dp = try t.rig.scratch(p * nw.packBytes(s.n, k));
        t.out = try t.rig.output(s.rows * s.n * t.width());
        if (is_sw) {
            t.gv = try a.alloc(f64, s.rows * s.n);
            t.uv = try a.alloc(f64, s.rows * s.n);
            t.gm = try a.alloc(f64, s.rows * s.n);
            t.um = try a.alloc(f64, s.rows * s.n);
        }
        return true;
    }

    fn pack(t: *Nv4) !void {
        const s = t.shape;
        const h = t.rig.s.handle;
        for (0..t.projections) |pi| {
            const c0 = pi * s.n;
            if (t.mode.isSwiglu()) {
                try t.l.nvfp4_wmma.pack(t.l.r, t.dc + c0 * s.k / 2, t.ds + c0 * s.k / 16, t.dp + nw.packBytes(c0, s.k), s.n, s.k, h);
                continue;
            }
            for (t.split.n[0..t.split.len], t.split.at[0..t.split.len]) |n, at| {
                try t.l.nvfp4_wmma.pack(t.l.r, t.dc + at * s.k / 2, t.ds + at * s.k / 16, t.dp + nw.packBytes(at, s.k), n, s.k, h);
            }
        }
    }

    fn parts(t: *const Nv4, out: u64, buf: *[3]nw.Part) []nw.Part {
        const s = t.shape;
        if (t.mode.isSwiglu()) {
            buf[0] = .{ .pack = t.dp, .out = out, .global = t.globals[0], .n = s.n, .ldo = s.n };
            buf[1] = .{ .pack = t.dp + nw.packBytes(s.n, s.k), .out = out, .global = t.globals[1], .n = s.n, .ldo = s.n };
            return buf[0..2];
        }
        for (buf[0..t.split.len], t.split.n[0..t.split.len], t.split.at[0..t.split.len], 0..) |*part, n, at, i| {
            part.* = .{ .pack = t.dp + nw.packBytes(at, s.k), .out = out + at * t.width(), .global = t.globals[i], .n = n, .ldo = s.n };
        }
        return buf[0..t.split.len];
    }

    fn launchPlanted(t: *Nv4, f: hip.Function, x: u64, m: usize, ps: []const nw.Part, epi: nw.Epi, wide: bool) !void {
        const s = t.shape;
        const a = try nw.retile(try nw.args(x, s.k, m, s.k, ps, epi), ps, epi, 16);
        var la: hip.launch.Args = .{};
        try la.add(a);
        const total: usize = @intCast(a.tiles);
        const per: usize = if (epi == .swiglu) 4 else 8;
        const gx = (total + per - 1) / per * if (wide) (m + 127) / 128 else 1;
        try hip.launch.launch(f, .{ .grid = .{ .x = @intCast(gx) }, .block = .{ .x = 256 } }, t.rig.s, &la);
    }

    pub fn run(t: *Nv4) !void {
        const s = t.shape;
        try t.pack();
        var buf: [3]nw.Part = undefined;
        switch (t.mode) {
            .rows, .ctl_halves => for (0..s.rows) |r| {
                const all = t.parts(t.out + r * s.n * 4, &buf);
                for (all) |part| {
                    const x = t.dx + r * s.k * 2;
                    if (t.planted) |f| try t.launchPlanted(f, x, 1, &.{part}, .f32, false) else try t.l.nvfp4_wmma.go(t.l.r, x, s.k, 1, s.k, &.{part}, .f32, t.rig.s.handle);
                }
            },
            .ctl_bf16_sum, .ctl_wide_bf16_sum, .ctl_swiglu_unrounded, .ctl_prescaled => try t.launchPlanted(t.planted.?, t.dx, s.rows, t.parts(t.out, &buf), t.mode.epi(), t.mode == .ctl_wide_bf16_sum),
            else => try t.l.nvfp4_wmma.go(t.l.r, t.dx, s.k, s.rows, s.k, t.parts(t.out, &buf), t.mode.epi(), t.rig.s.handle),
        }
        try t.rig.s.synchronize();
    }

    /// The replaced baseline's bytes: grouped launch, separate bf16 + tf_silu_mul, or scalar tf_nvfp4_gemm.
    pub fn replaced(t: *Nv4) ![]const u8 {
        const s = t.shape;
        const h = t.rig.s.handle;
        try t.pack();
        var buf: [3]nw.Part = undefined;
        if (t.mode == .swiglu_bytes or t.mode == .ctl_swiglu_unrounded) {
            const n_el = s.rows * s.n;
            const gate_d = try t.rig.scratch(n_el * 2);
            const up_d = try t.rig.scratch(n_el * 2);
            const base = try t.rig.scratch(n_el * 2);
            const gp = nw.Part{ .pack = t.dp, .out = gate_d, .global = t.globals[0], .n = s.n, .ldo = s.n };
            const up = nw.Part{ .pack = t.dp + nw.packBytes(s.n, s.k), .out = up_d, .global = t.globals[1], .n = s.n, .ldo = s.n };
            try t.l.nvfp4_wmma.go(t.l.r, t.dx, s.k, s.rows, s.k, &.{gp}, .bf16, h);
            try t.l.nvfp4_wmma.go(t.l.r, t.dx, s.k, s.rows, s.k, &.{up}, .bf16, h);
            try t.l.tf_silu_mul(@ptrFromInt(gate_d), @ptrFromInt(up_d), @ptrFromInt(base), 2, @intCast(n_el), h);
            try t.rig.s.synchronize();
            const want = try t.arena.allocator().dupe(u8, try t.rig.bytes(base, n_el * 2));
            if (t.planted != null) {
                const sv = try t.rig.scratch(want.len);
                try t.l.nvfp4_wmma.go(t.l.r, t.dx, s.k, s.rows, s.k, t.parts(sv, &buf), .swiglu, h);
                try t.rig.s.synchronize();
                if (!std.mem.eql(u8, want, try t.rig.bytes(sv, want.len))) return error.ServedDiffersFromBaseline;
            }
            return want;
        }
        const len = s.rows * s.n * 4;
        const base = try t.rig.scratch(len);
        if (t.mode.isScalarScale()) {
            try t.l.nvfp4.gemmGo(t.l.r, .{ .x = t.dx, .words = t.dc, .scale = .{ .p = t.ds_bf16, .kind = @backingInt(quant.Tables.bf16) }, .out = base, .m = @intCast(s.rows), .n = @intCast(s.n), .k = @intCast(s.k), .global = t.globals[0] }, h);
            try t.rig.s.synchronize();
            const want = try t.arena.allocator().dupe(u8, try t.rig.bytes(base, len));
            if (t.planted != null) {
                const sv = try t.rig.scratch(len);
                try t.l.nvfp4_wmma.go(t.l.r, t.dx, s.k, s.rows, s.k, t.parts(sv, &buf), .f32, h);
                try t.rig.s.synchronize();
                if (!std.mem.eql(u8, want, try t.rig.bytes(sv, len))) return error.ServedDiffersFromBaseline;
            }
            return want;
        }
        try t.l.nvfp4_wmma.go(t.l.r, t.dx, s.k, s.rows, s.k, t.parts(base, &buf), .f32, h);
        try t.rig.s.synchronize();
        return t.rig.bytes(base, len);
    }

    pub fn count(t: *Nv4) usize {
        return t.shape.rows * t.shape.n;
    }

    fn column(t: *const Nv4, pi: usize, col: usize, w: []f64) void {
        const s = t.shape;
        const row = pi * s.n + col;
        var gl: f64 = t.globals[pi];
        if (!t.mode.isSwiglu()) {
            for (t.split.at[0..t.split.len], 0..) |at, i| if (col >= at) {
                gl = t.globals[i];
            };
        }
        for (w, 0..) |*v, j| {
            const byte = t.codes[row * (s.k / 2) + j / 2];
            const code: u8 = if (j & 1 == 0) byte & 0xf else byte >> 4;
            v.* = quant.nvfp4.e2m1(code) * quant.fp8.e4m3(t.scales[row * (s.k / 16) + j / 16]) * gl;
        }
    }

    fn dot(t: *const Nv4, r: usize, w: []const f64) [2]f64 {
        const x = t.x[r * t.shape.k ..][0..t.shape.k];
        var acc: f64 = 0;
        var abs: f64 = 0;
        for (x, w) |xv, wv| {
            const term = @as(f64, c.fromBf16(xv)) * wv;
            acc += term;
            abs += @abs(term);
        }
        return .{ acc, abs };
    }

    pub fn reference(t: *Nv4, want: []f64, mag: []f64) !void {
        const s = t.shape;
        const w = try t.rig.a.alloc(f64, 2 * s.k);
        defer t.rig.a.free(w);
        const is_sw = t.mode.isSwiglu();
        for (0..s.n) |col| {
            t.column(0, col, w[0..s.k]);
            if (is_sw) t.column(1, col, w[s.k..]);
            for (0..s.rows) |r| {
                const i = r * s.n + col;
                const gate = t.dot(r, w[0..s.k]);
                if (!is_sw) {
                    want[i], mag[i] = gate;
                    continue;
                }
                const up = t.dot(r, w[s.k..]);
                t.gv[i], t.gm[i] = gate;
                t.uv[i], t.um[i] = up;
                want[i] = silu(gate[0]) * up[0];
                mag[i] = gate[1] + up[1];
            }
        }
    }

    pub fn simulate(t: *Nv4, acc: c.Accum, order: g.Order, out: []f64) !void {
        _ = order;
        const s = t.shape;
        const w = try t.rig.a.alloc(f64, 2 * s.k);
        defer t.rig.a.free(w);
        const is_sw = t.mode.isSwiglu();
        for (0..s.n) |col| {
            t.column(0, col, w[0..s.k]);
            if (is_sw) t.column(1, col, w[s.k..]);
            for (0..s.rows) |r| {
                const gate = t.chain(r, w[0..s.k], acc);
                out[r * s.n + col] = if (is_sw) silu(gate) * t.chain(r, w[s.k..], acc) else gate;
            }
        }
    }

    fn chain(t: *const Nv4, r: usize, w: []const f64, acc: c.Accum) f64 {
        const x = t.x[r * t.shape.k ..][0..t.shape.k];
        var exact: f64 = 0;
        var a: f32 = 0;
        for (x, w) |xv, wv| {
            const term = @as(f64, c.fromBf16(xv)) * wv;
            switch (acc) {
                .f32 => exact += term,
                .bf16 => a = @floatCast(core.bf16_round.bf16(@as(f64, a) + term)),
                .f16 => a = @floatCast(@as(f16, @floatCast(@as(f64, a) + term))),
                .none => unreachable,
            }
        }
        return if (acc == .f32) exact else a;
    }

    /// Products below fp32's normal range may flush; SwiGLU propagates fp32 sums and its three bf16 rounding points.
    pub fn bounds(t: *Nv4, want: []const f64, _: []const f64, allow: []f64) !void {
        const k: f64 = @floatFromInt(t.shape.k);
        const floor = k * 0x1p-126 * (1 + 0x1p-8);
        if (!t.mode.isSwiglu()) {
            for (allow) |*l| l.* += floor;
            return;
        }
        const half = 0x1p-8;
        const ulp = 0x1p-24;
        const tiny = 0x1p-126;
        const sum_g = if (t.fill == .stress) 0 else c.gamma(@floatFromInt(spec(t.mode).depth(t.shape)), ulp);
        for (allow, want, t.gv, t.uv, t.gm, t.um) |*l, v, gv, uv, gmag, umag| {
            const gi = widen(widen(.{ gv, gv }, 2 * ulp, sum_g * gmag + floor), half, tiny);
            const ui = widen(widen(.{ uv, uv }, 2 * ulp, sum_g * umag + floor), half, tiny);
            const sv = widen(widen(siluRange(gi), 8 * ulp, 0x1p-118), half, tiny);
            const ends = [_]f64{ sv[0] * ui[0], sv[0] * ui[1], sv[1] * ui[0], sv[1] * ui[1] };
            const pr = widen(widen(.{ @min(@min(ends[0], ends[1]), @min(ends[2], ends[3])), @max(@max(ends[0], ends[1]), @max(ends[2], ends[3])) }, ulp, tiny), half, 0x1p-133);
            l.* = @max(pr[1] - v, v - pr[0]);
        }
    }
};

fn widen(x: [2]f64, rel: f64, floor: f64) [2]f64 {
    return .{ x[0] - rel * @abs(x[0]) - floor, x[1] + rel * @abs(x[1]) + floor };
}

fn siluRange(x: [2]f64) [2]f64 {
    const turn = -1.2784645427610738;
    const ends = [_]f64{ silu(x[0]), silu(x[1]) };
    return .{ if (x[0] <= turn and turn <= x[1]) silu(turn) else @min(ends[0], ends[1]), @max(ends[0], ends[1]) };
}

fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}
