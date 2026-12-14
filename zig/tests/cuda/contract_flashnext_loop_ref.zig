//! The loop kernels' contract on the host: specs, each gate's inputs, float64 references and the sums replayed.
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const rows_ = core.contract.rows;

pub const streams = 4;
pub const eps: f32 = 1e-6;

pub const Kind = enum { rms, down_bf16, down_f32, up_bf16, up_add, up_set, entry, mixer, swiglu_act, swiglu_sums, widen, cd, cd_group, cd_plain };
/// A planted fault: the real kernel launched short, over one column fewer, onto the last run's rows or its own rows.
pub const Fault = enum { none, short_k, short_rank, rms_divisor, stale_y, ref_is_m, short_h, stale_m };
pub const Registration = struct { kind: Kind, fault: Fault = .none };

pub const registrations = [_]Registration{
    .{ .kind = .rms },                          .{ .kind = .down_bf16 },                  .{ .kind = .down_f32 },
    .{ .kind = .up_bf16 },                      .{ .kind = .up_add },                     .{ .kind = .up_set },
    .{ .kind = .entry },                        .{ .kind = .mixer },                      .{ .kind = .swiglu_act },
    .{ .kind = .swiglu_sums },                  .{ .kind = .widen },                      .{ .kind = .down_bf16, .fault = .short_k },
    .{ .kind = .up_set, .fault = .short_rank }, .{ .kind = .rms, .fault = .rms_divisor }, .{ .kind = .up_add, .fault = .stale_y },
    .{ .kind = .cd },                           .{ .kind = .cd_group },                   .{ .kind = .cd_plain },
    .{ .kind = .cd, .fault = .ref_is_m },       .{ .kind = .cd, .fault = .short_h },      .{ .kind = .cd, .fault = .stale_m },
};

pub fn symbol(k: Kind) [:0]const u8 {
    return switch (k) {
        .rms => "fn_loop_rms",
        .down_bf16 => "fn_loop_down_bf16",
        .down_f32 => "fn_loop_down_f32",
        .up_bf16 => "fn_loop_up_bf16",
        .up_add, .up_set => "fn_loop_up_f32",
        .entry => "fn_loop_entry",
        .mixer => "fn_loop_mixer",
        .swiglu_act, .swiglu_sums => "fn_loop_swiglu",
        .widen => "fn_loop_widen",
        .cd, .cd_group, .cd_plain => "fn_loop_cd",
    };
}

pub fn controlGate(f: Fault) ?g.Gate {
    return switch (f) {
        .none => null,
        .short_k, .short_rank, .rms_divisor, .ref_is_m, .short_h => .shapes,
        .stale_y, .stale_m => .repeat,
    };
}

const rms_served = [_]c.Shape{ .{ .rows = 1, .n = 2560, .k = 2560 }, .{ .rows = 17, .n = 2560, .k = 2560 }, .{ .rows = 128, .n = 2560, .k = 2560 } };
const down_served = [_]c.Shape{ .{ .rows = 1, .n = 16, .k = 2560 }, .{ .rows = 17, .n = 16, .k = 6144 }, .{ .rows = 64, .n = 128, .k = 10240 }, .{ .rows = 2, .n = 128, .k = 20480 } };
const up_served = [_]c.Shape{ .{ .rows = 1, .n = 2560, .k = 16 }, .{ .rows = 17, .n = 640, .k = 16 }, .{ .rows = 3, .n = 257, .k = 64 }, .{ .rows = 64, .n = 10240, .k = 128 } };
const wide_served = [_]c.Shape{ .{ .rows = 1, .n = 10240, .k = 1 }, .{ .rows = 17, .n = 10240, .k = 1 }, .{ .rows = 128, .n = 10240, .k = 1 } };
const swiglu_served = [_]c.Shape{ .{ .rows = 1, .n = 640, .k = 32 }, .{ .rows = 17, .n = 640, .k = 32 }, .{ .rows = 128, .n = 1280, .k = 32 } };
/// LoopCD's shapes are {rows, groups, columns a group}; a group's columns share one RMS, so every k edge is valid.
const cd_served = [_]c.Shape{ .{ .rows = 1, .n = 1, .k = 10240 }, .{ .rows = 17, .n = 1, .k = 10240 }, .{ .rows = 128, .n = 1, .k = 10240 } };
const cd_group_served = [_]c.Shape{ .{ .rows = 1, .n = 4, .k = 2560 }, .{ .rows = 17, .n = 4, .k = 2560 }, .{ .rows = 128, .n = 4, .k = 2560 } };
const widen_served = [_]c.Shape{ .{ .rows = 1, .n = 2560, .k = 1 }, .{ .rows = 17, .n = 2560, .k = 1 }, .{ .rows = 128, .n = 2560, .k = 1 } };

/// A block's sums: a thread's strided chain, its product, the warp's five halvings and the eight warps in order.
fn depthBlock(s: c.Shape) usize {
    return (s.k + 255) / 256 + 14;
}

fn depthChain(s: c.Shape) usize {
    return s.k;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

const cd_hidden = "one scale serves a whole group of columns and the bf16 output rounds it, which hides how its sums were ordered";
const hidden = "the delta is rounded to bf16 before it meets the bf16 row, which hides how its rank terms were summed";
const rounded = "its terms are bf16-rounded products, a rounding the bound allows, so fp16 and bf16 sums cannot be told apart";
const k_tile: [3]c.Tile = .{ .{}, .{}, .{ .size = 256 } };
const n_tile: [3]c.Tile = .{ .{}, .{ .size = 256 }, .{} };

pub fn spec(kind: Kind, fault: Fault) c.Spec {
    var s: c.Spec = switch (kind) {
        .rms => .{ .name = "cuda flashnext fn_loop_rms (each stream's RMS norm into fp32 rows, and its RMS)", .accum = .f32, .depth = depthBlock, .ops = 6, .out = .f32, .tiles = k_tile, .served = &rms_served },
        .down_bf16 => .{ .name = "cuda flashnext fn_loop_down_bf16 (a LoRA's down step over bf16 rows)", .accum = .f32, .depth = depthBlock, .out = .f32, .tiles = k_tile, .served = &down_served },
        .down_f32 => .{ .name = "cuda flashnext fn_loop_down_f32 (a LoRA's down step over fp32 rows)", .accum = .f32, .depth = depthBlock, .out = .f32, .tiles = k_tile, .served = &down_served },
        .up_bf16 => .{ .name = "cuda flashnext fn_loop_up_bf16 (a LoRA's delta added into bf16 columns)", .accum = .f32, .depth = depthChain, .ops = 1, .out = .bf16, .in_place = true, .tiles = n_tile, .served = &up_served, .sums = .{ .f16 = 0, .bf16 = 0, .why = hidden, .exact = false } },
        .up_add => .{ .name = "cuda flashnext fn_loop_up_f32 (a LoRA's delta added into fp32 columns)", .accum = .f32, .depth = depthChain, .ops = 1, .out = .f32, .in_place = true, .tiles = n_tile, .served = &up_served },
        .up_set => .{ .name = "cuda flashnext fn_loop_up_f32 (a LoRA's delta stored as fp32 columns)", .accum = .f32, .depth = depthChain, .out = .f32, .tiles = n_tile, .served = &up_served },
        .entry => .{ .name = "cuda flashnext fn_loop_entry (the workspace entry onto the anchor)", .accum = .none, .depth = noSums, .out = .bf16, .served = &wide_served },
        .mixer => .{ .name = "cuda flashnext fn_loop_mixer (the cross-pass mixer on the streams in place)", .accum = .none, .depth = noSums, .out = .bf16, .in_place = true, .served = &wide_served },
        .swiglu_act => .{ .name = "cuda flashnext fn_loop_swiglu (the shared expert's bf16 act rows)", .accum = .none, .depth = noSums, .ops = 4, .mids = 1, .out = .bf16, .served = &swiglu_served },
        .swiglu_sums => .{ .name = "cuda flashnext fn_loop_swiglu (the act's 32-wide group sums)", .accum = .f32, .depth = depthChain, .out = .f32, .served = &swiglu_served, .sums = .{ .f16 = 0, .bf16 = 0, .why = rounded, .exact = false } },
        .cd => .{ .name = "cuda flashnext fn_loop_cd (LoopCD-Hidden on the four streams in place, one RMS over the row)", .accum = .f32, .depth = depthBlock, .ops = 8, .out = .bf16, .in_place = true, .tiles = k_tile, .served = &cd_served, .sums = .{ .f16 = 0, .bf16 = 0, .why = cd_hidden } },
        .cd_group => .{ .name = "cuda flashnext fn_loop_cd (LoopCD-Hidden in place, one RMS over each stream's 2,560 columns)", .accum = .f32, .depth = depthBlock, .ops = 8, .out = .bf16, .in_place = true, .tiles = k_tile, .served = &cd_group_served, .sums = .{ .f16 = 0, .bf16 = 0, .why = cd_hidden } },
        .cd_plain => .{ .name = "cuda flashnext fn_loop_cd (LoopCD-Hidden in place without the RMS match)", .accum = .none, .depth = noSums, .out = .bf16, .in_place = true, .served = &cd_group_served },
        .widen => .{ .name = "cuda flashnext fn_loop_widen (bf16 rows into fp32 rows)", .accum = .none, .depth = noSums, .out = .f32, .tiles = n_tile, .served = &widen_served },
    };
    switch (fault) {
        .none => {},
        .short_k => s.name = "control: loop down_bf16 launched one input short",
        .short_rank => s.name = "control: loop up_f32 launched one rank term short",
        .rms_divisor => s.name = "control: loop rms launched over one column fewer",
        .stale_y => s.name = "control: loop up_f32 adds onto the last run's columns",
        .ref_is_m => s.name = "control: loop cd reads its own rows as the reference",
        .short_h => s.name = "control: loop cd launched over one column fewer",
        .stale_m => s.name = "control: loop cd extrapolates the last run's rows again",
    }
    return s;
}

pub fn admits(kind: Kind, s: c.Shape) bool {
    if (s.rows == 0 or s.n == 0 or s.k == 0) return false;
    return switch (kind) {
        .entry, .mixer => s.n % 256 == 0 and s.n % streams == 0,
        .swiglu_act, .swiglu_sums => s.n % 32 == 0 and s.k == 32,
        else => true,
    };
}

pub const Out = struct { bytes: usize, kept: bool = true };

pub fn outBytes(kind: Kind, s: c.Shape) [2]Out {
    const r = s.rows;
    return switch (kind) {
        .rms => .{ .{ .bytes = r * streams * s.k * 4 }, .{ .bytes = r * streams * 4 } },
        .down_bf16, .down_f32, .up_add, .up_set, .widen => .{ .{ .bytes = r * s.n * 4 }, .{ .bytes = 0 } },
        .up_bf16, .entry, .mixer => .{ .{ .bytes = r * s.n * 2 }, .{ .bytes = 0 } },
        .swiglu_act => .{ .{ .bytes = r * s.n * 2 }, .{ .bytes = r * (s.n / 32) * 4, .kept = false } },
        .swiglu_sums => .{ .{ .bytes = r * s.n * 2, .kept = false }, .{ .bytes = r * (s.n / 32) * 4 } },
        .cd, .cd_group, .cd_plain => .{ .{ .bytes = r * s.n * s.k * 2 }, .{ .bytes = 0 } },
    };
}

pub fn count(kind: Kind, s: c.Shape) usize {
    return switch (kind) {
        .rms => s.rows * streams * s.k + s.rows * streams,
        .swiglu_sums => s.rows * (s.n / 32),
        .cd, .cd_group, .cd_plain => s.rows * s.n * s.k,
        else => s.rows * s.n,
    };
}

/// A host buffer a kernel reads: one of the bf16 lists or one of the fp32 lists.
pub const Src = struct { half: bool, i: usize };

/// The kernel's input buffers in argument order (an in-place output's first rows are uploaded by each run instead).
pub fn inputs(kind: Kind) []const Src {
    return switch (kind) {
        .rms, .down_bf16 => &.{ .{ .half = true, .i = 0 }, .{ .half = false, .i = 0 } },
        .down_f32 => &.{ .{ .half = false, .i = 1 }, .{ .half = false, .i = 0 } },
        .up_bf16, .up_add, .up_set => &.{ .{ .half = false, .i = 0 }, .{ .half = false, .i = 1 } },
        .entry => &.{ .{ .half = true, .i = 0 }, .{ .half = false, .i = 0 }, .{ .half = false, .i = 1 }, .{ .half = false, .i = 2 }, .{ .half = false, .i = 3 }, .{ .half = false, .i = 4 } },
        .mixer => &.{ .{ .half = false, .i = 0 }, .{ .half = false, .i = 1 }, .{ .half = false, .i = 2 } },
        .swiglu_act, .swiglu_sums => &.{ .{ .half = true, .i = 0 }, .{ .half = true, .i = 1 } },
        .widen => &.{.{ .half = true, .i = 0 }},
        .cd, .cd_group, .cd_plain => &.{.{ .half = true, .i = 1 }},
    };
}

fn fin(x: f64) f64 {
    return if (std.math.isFinite(x)) @abs(x) else 0;
}

fn bfv(h: u16) f64 {
    return c.fromBf16(h);
}

fn silu(x: f64) f64 {
    return x / (1 + @exp(-x));
}

const nan16: u16 = 0x7fc1;
const pinf16: u16 = 0x7f80;
const ninf16: u16 = 0xff80;

/// Rows 0 to 3 carry NaN, +Inf, -Inf and both infinities at a known column; later rows stay finite.
fn plant16(x: []u16, rows: usize, width: usize) void {
    for (0..@min(rows, 4)) |r| {
        const p = (r * 7 + 3) % width;
        const row = x[r * width ..][0..width];
        row[p] = switch (r) {
            0 => nan16,
            1 => pinf16,
            else => ninf16,
        };
        if (r == 3) row[(p + 1) % width] = pinf16;
    }
}

fn plantF(x: []f32, rows: usize, width: usize) void {
    for (0..@min(rows, 4)) |r| {
        const p = (r * 7 + 3) % width;
        const row = x[r * width ..][0..width];
        row[p] = switch (r) {
            0 => std.math.nan(f32),
            1 => std.math.inf(f32),
            else => -std.math.inf(f32),
        };
        if (r == 3) row[(p + 1) % width] = std.math.inf(f32);
    }
}

/// Gate 4's rows (as the rows family's dot): integers, the second half mirroring the first with 8 nudged by one.
fn stressRows(x: anytype, rows: usize, k: usize, rng: std.Random, weights: bool) void {
    const h = k / 2;
    for (0..rows) |r| {
        const row = x[r * k ..][0..k];
        for (0..h) |i| {
            const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, if (weights) 7 else 64));
            const second: f32 = if (weights) -v else v + @as(f32, if (i < 8) 1 else 0);
            store(row, i, v);
            store(row, h + i, second);
        }
        if (k % 2 == 1) store(row, k - 1, 0);
    }
}

fn store(row: anytype, i: usize, v: f32) void {
    if (@TypeOf(row[0]) == u16) row[i] = c.toBf16(v) else row[i] = v;
}

pub const Host = struct {
    b16: [2]std.ArrayList(u16) = .{ .empty, .empty },
    f: [5]std.ArrayList(f32) = .{ .empty, .empty, .empty, .empty, .empty },
    extra: std.ArrayList(f64) = .empty,
    /// LoopCD's weight: the shipped 0.15, or 0.5 on gate 4's fill, where every product and sum stays exact in fp32.
    omega: f32 = 0.15,
    terms: std.ArrayList(f64) = .empty,

    pub fn deinit(h: *Host, a: std.mem.Allocator) void {
        for (&h.b16) |*x| x.deinit(a);
        for (&h.f) |*x| x.deinit(a);
        h.extra.deinit(a);
        h.terms.deinit(a);
    }

    pub fn bytes(h: *Host, s: Src) []const u8 {
        return if (s.half) std.mem.sliceAsBytes(h.b16[s.i].items) else std.mem.sliceAsBytes(h.f[s.i].items);
    }

    fn half(h: *Host, a: std.mem.Allocator, i: usize, n: usize, rng: std.Random, scale: f32) ![]u16 {
        try h.b16[i].resize(a, n);
        for (h.b16[i].items) |*x| x.* = c.toBf16((rng.float(f32) * 2 - 1) * scale);
        return h.b16[i].items;
    }

    fn full(h: *Host, a: std.mem.Allocator, i: usize, n: usize, rng: std.Random, lo: f32, hi: f32) ![]f32 {
        try h.f[i].resize(a, n);
        for (h.f[i].items) |*x| x.* = lo + rng.float(f32) * (hi - lo);
        return h.f[i].items;
    }

    /// The host inputs of `kind` at `s`, filled for the gate; an in-place kernel's first rows are bf16 0 or fp32 2.
    pub fn build(h: *Host, a: std.mem.Allocator, kind: Kind, s: c.Shape, fill: g.Fill, seed: u64) !void {
        var prng = std.Random.DefaultPrng.init(seed ^ 0x6c6f6f70);
        const rng = prng.random();
        const r = s.rows;
        const stress = fill == .stress;
        switch (kind) {
            .rms => {
                const x = try h.half(a, 0, r * streams * s.k, rng, 1);
                const w = try h.full(a, 0, streams * s.k, rng, 0.5, 1.5);
                if (stress) {
                    for (x) |*v| v.* = c.toBf16(@as(f32, @floatFromInt(rng.uintLessThan(u32, 65))) - 32);
                    for (w) |*v| v.* = @floatFromInt(1 + rng.uintLessThan(u32, 4));
                }
                if (fill == .nonfinite) plant16(x, r, streams * s.k);
            },
            .down_bf16, .down_f32 => {
                const am = try h.full(a, 0, s.n * s.k, rng, -0.05, 0.05);
                if (stress) stressRows(am, s.n, s.k, rng, true);
                if (kind == .down_bf16) {
                    const x = try h.half(a, 0, r * s.k, rng, 1);
                    if (stress) stressRows(x, r, s.k, rng, false);
                    if (fill == .nonfinite) plant16(x, r, s.k);
                } else {
                    const x = try h.full(a, 1, r * s.k, rng, -1, 1);
                    if (stress) stressRows(x, r, s.k, rng, false);
                    if (fill == .nonfinite) plantF(x, r, s.k);
                }
            },
            .up_bf16, .up_add, .up_set => {
                const t = try h.full(a, 0, r * s.k, rng, -1, 1);
                const b = try h.full(a, 1, s.n * s.k, rng, -0.05, 0.05);
                // gate 4: odd integers exact in fp32 in any order (mirrored halves cancel in 32-lane fp16 chains)
                if (stress) {
                    for (t) |*v| v.* = @floatFromInt(1025 + 2 * rng.uintLessThan(u32, 512));
                    for (b) |*v| v.* = @floatFromInt(1 + rng.uintLessThan(u32, 7));
                }
                if (fill == .nonfinite) plantF(t, r, s.k);
                if (kind == .up_bf16) {
                    const y = try h.half(a, 0, r * s.n, rng, 2);
                    if (stress) @memset(y, 0);
                }
                if (kind == .up_add) {
                    const y = try h.full(a, 2, r * s.n, rng, -2, 2);
                    if (stress) @memset(y, 0);
                }
            },
            .entry => {
                const anchor = try h.half(a, 0, r * s.n, rng, 1);
                _ = try h.full(a, 0, r * 2 * s.n, rng, -1, 1);
                _ = try h.full(a, 1, r * streams, rng, 0.5, 1.5);
                _ = try h.full(a, 2, r * s.n, rng, -1, 1);
                _ = try h.full(a, 3, s.n, rng, -0.5, 0.5);
                _ = try h.full(a, 4, s.n, rng, -0.5, 0.5);
                if (fill == .nonfinite) plant16(anchor, r, s.n);
            },
            .mixer => {
                const x = try h.half(a, 0, r * s.n, rng, 1);
                _ = try h.full(a, 0, r * s.n, rng, -1, 1);
                _ = try h.full(a, 1, s.n, rng, -0.5, 0.5);
                _ = try h.full(a, 2, s.n, rng, -0.5, 0.5);
                if (fill == .nonfinite) plant16(x, r, s.n);
            },
            .swiglu_act, .swiglu_sums => {
                const gate = try h.half(a, 0, r * s.n, rng, 4);
                _ = try h.half(a, 1, r * s.n, rng, 1);
                if (fill == .nonfinite) plant16(gate, r, s.n);
            },
            .widen => {
                const x = try h.half(a, 0, r * s.n, rng, 1);
                if (fill == .nonfinite) plant16(x, r, s.n);
            },
            .cd, .cd_group, .cd_plain => {
                const w = s.n * s.k;
                const m = try h.half(a, 0, r * w, rng, 1);
                const rf = try h.half(a, 1, r * w, rng, 2);
                h.omega = if (stress) 0.5 else 0.15;
                // gate 4: integers in [-16, 16]; at omega 0.5 every h is a multiple of 0.5, each sum of squares exact
                if (stress) for ([_][]u16{ m, rf }) |x| for (x) |*v| {
                    v.* = c.toBf16(@as(f32, @floatFromInt(rng.uintLessThan(u32, 33))) - 16);
                };
                if (fill == .nonfinite) {
                    plant16(m, r, w);
                    // a reference alone at +Inf: h is -Inf there, the row's scale 0: that column NaN, the rest 0
                    if (r > 4) rf[4 * w + (4 * 7 + 3) % w] = pinf16;
                }
            },
        }
    }

    /// Float64 outputs, each one's sums' term magnitude, and what the kernel's stated roundings add to its bound.
    pub fn reference(h: *Host, a: std.mem.Allocator, kind: Kind, s: c.Shape, want: []f64, mag: []f64) !void {
        try h.extra.resize(a, want.len);
        @memset(h.extra.items, 0);
        @memset(mag, 0);
        try h.values(a, kind, s, null, want, mag);
    }

    /// The outputs with every sum run in `acc` in `order`, the rest of the arithmetic in float64.
    pub fn simulate(h: *Host, a: std.mem.Allocator, kind: Kind, s: c.Shape, acc: c.Accum, order: g.Order, out: []f64) !void {
        try h.values(a, kind, s, .{ .acc = acc, .order = order }, out, null);
    }

    const Replay = struct { acc: c.Accum, order: g.Order };

    fn sum(h: *Host, how: ?Replay, terms: []const f64) f64 {
        _ = h;
        if (how) |x| return rows_.sumIn(x.acc, x.order, terms);
        var t: f64 = 0;
        for (terms) |v| t += v;
        return t;
    }

    fn values(h: *Host, a: std.mem.Allocator, kind: Kind, s: c.Shape, how: ?Replay, want: []f64, mag: ?[]f64) !void {
        const r = s.rows;
        try h.terms.resize(a, @max(s.k, 32));
        const tm = h.terms.items;
        switch (kind) {
            .rms => {
                const hw = s.k;
                const x = h.b16[0].items;
                const w = h.f[0].items;
                for (0..r) |row| for (0..streams) |st| {
                    const base = row * streams * hw + st * hw;
                    for (0..hw) |d| tm[d] = bfv(x[base + d]) * bfv(x[base + d]);
                    const ms = h.sum(how, tm[0..hw]) / @as(f64, @floatFromInt(hw)) + @as(f64, eps);
                    const inv = 1 / @sqrt(ms);
                    for (0..hw) |d| {
                        want[base + d] = bfv(x[base + d]) * inv * @as(f64, w[st * hw + d]);
                        if (mag) |m| m[base + d] = fin(want[base + d]);
                    }
                    const at = r * streams * hw + row * streams + st;
                    want[at] = @sqrt(ms);
                    if (mag) |m| m[at] = fin(want[at]);
                };
            },
            .down_bf16, .down_f32 => {
                const am = h.f[0].items;
                for (0..r) |row| for (0..s.n) |j| {
                    var total: f64 = 0;
                    for (0..s.k) |i| {
                        const xv: f64 = if (kind == .down_bf16) bfv(h.b16[0].items[row * s.k + i]) else h.f[1].items[row * s.k + i];
                        tm[i] = xv * am[j * s.k + i];
                        total += fin(tm[i]);
                    }
                    want[row * s.n + j] = h.sum(how, tm[0..s.k]);
                    if (mag) |m| m[row * s.n + j] = total;
                };
            },
            .up_bf16, .up_add, .up_set => {
                const t = h.f[0].items;
                const b = h.f[1].items;
                for (0..r) |row| for (0..s.n) |col| {
                    var total: f64 = 0;
                    for (0..s.k) |j| {
                        tm[j] = @as(f64, t[row * s.k + j]) * b[col * s.k + j];
                        total += fin(tm[j]);
                    }
                    const delta = h.sum(how, tm[0..s.k]);
                    const y: f64 = switch (kind) {
                        .up_bf16 => bfv(h.b16[0].items[row * s.n + col]),
                        .up_add => h.f[2].items[row * s.n + col],
                        else => 0,
                    };
                    const at = row * s.n + col;
                    want[at] = y + delta;
                    if (mag) |m| m[at] = total;
                    if (mag != null and kind == .up_bf16) h.extra.items[at] = 0x1p-8 * 1.01 * fin(delta) + 0x1p-133;
                };
            },
            .entry => {
                const hh = s.n / streams;
                for (0..r) |row| for (0..s.n) |i| {
                    const at = row * s.n + i;
                    const an = bfv(h.b16[0].items[at]);
                    const sh = @as(f64, h.f[0].items[row * 2 * s.n + i]) * h.f[1].items[row * streams + i / hh];
                    const gs: f64 = h.f[3].items[i];
                    const gm: f64 = h.f[4].items[i];
                    const d: f64 = h.f[2].items[at];
                    want[at] = an + gs * (sh - an) + gm * d;
                    if (mag != null) h.extra.items[at] = 8 * 0x1p-24 * 1.01 * (fin(an) + fin(sh) + fin(gs) * (fin(sh) + fin(an)) + fin(gm * d));
                };
            },
            .mixer => for (0..r) |row| for (0..s.n) |i| {
                const at = row * s.n + i;
                const x = bfv(h.b16[0].items[at]);
                const dk: f64 = h.f[2].items[i];
                const gg: f64 = h.f[1].items[i];
                const d: f64 = h.f[0].items[at];
                want[at] = x + dk * x + gg * d;
                if (mag != null) h.extra.items[at] = 6 * 0x1p-24 * 1.01 * (fin(x) + fin(dk * x) + fin(gg * d));
            },
            .swiglu_act => for (0..r * s.n) |at| {
                want[at] = silu(bfv(h.b16[0].items[at])) * bfv(h.b16[1].items[at]);
            },
            .swiglu_sums => for (0..r) |row| for (0..s.n / 32) |gi| {
                var total: f64 = 0;
                for (0..32) |k| {
                    const at = row * s.n + gi * 32 + k;
                    tm[k] = silu(bfv(h.b16[0].items[at])) * bfv(h.b16[1].items[at]);
                    total += fin(tm[k]);
                }
                const o = row * (s.n / 32) + gi;
                want[o] = h.sum(how, tm[0..32]);
                if (mag) |m| m[o] = total;
                if (mag != null) h.extra.items[o] = (0x1p-7 + 8 * 0x1p-24) * 1.01 * total + 32 * 0x1p-149;
            },
            .widen => for (0..r * s.n) |at| {
                want[at] = bfv(h.b16[0].items[at]);
            },
            .cd, .cd_group, .cd_plain => {
                const w = s.n * s.k;
                const om: f64 = h.omega;
                const kf: f64 = @floatFromInt(s.k);
                const rms = kind != .cd_plain;
                for (0..r) |row| for (0..s.n) |grp| {
                    const base = row * w + grp * s.k;
                    var scale: f64 = 1;
                    if (rms) {
                        for (0..s.k) |d| tm[d] = bfv(h.b16[0].items[base + d]) * bfv(h.b16[0].items[base + d]);
                        const sm = h.sum(how, tm[0..s.k]);
                        for (0..s.k) |d| {
                            const mv = bfv(h.b16[0].items[base + d]);
                            const hv = mv + om * (mv - bfv(h.b16[1].items[base + d]));
                            tm[d] = hv * hv;
                        }
                        const sh = h.sum(how, tm[0..s.k]);
                        scale = @sqrt(sm / kf + @as(f64, eps)) / @sqrt(sh / kf + @as(f64, eps));
                    }
                    for (0..s.k) |d| {
                        const mv = bfv(h.b16[0].items[base + d]);
                        const dv = om * (mv - bfv(h.b16[1].items[base + d]));
                        want[base + d] = (mv + dv) * scale;
                        if (mag) |m| m[base + d] = if (rms) fin(want[base + d]) else 0;
                        // h's three fp32 roundings are made on its operands, which cancel: the bound follows their size
                        if (mag != null) h.extra.items[base + d] = 4 * 0x1p-24 * 1.01 * fin(scale) * (fin(mv) + fin(dv));
                    }
                };
            },
        }
    }
};
