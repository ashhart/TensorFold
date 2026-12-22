//! GPU bit-exactness gate and L2-cold A-B-B-A microbenchmark for TensorFold Myelin candidates.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../lane_projection.zig");
const exact = @import("exact.zig");
const fg = @import("genome.zig");
const codegen = @import("codegen.zig");
const Allocator = std.mem.Allocator;

pub const WeightSet = struct {
    w: lane.Ref,
    sb: lane.Ref,
};

pub const YieldHook = struct {
    ctx: ?*anyopaque = null,
    check: *const fn (?*anyopaque) bool,
    pub fn shouldYield(self: ?YieldHook) bool {
        const h = self orelse return false;
        return h.check(h.ctx);
    }
};

pub const EvalOutcome = struct {
    passed_exact: bool = false,
    /// The rows it was checked at, each one byte-equal to main's kernel: the most it may serve (exact.zig).
    served_rows: u32 = 0,
    bit_exact: bool = false,
    yielded: bool = false,
    max_abs_err: f32 = 0,
    compile_ms: f64 = 0,
    baseline_us: f64 = 0,
    candidate_us: f64 = 0,
    gain_pct: f64 = 0,
    base_max_threads: u32 = 0,
    base_tgem_bytes: u32 = 0,
    cand_max_threads: u32 = 0,
    cand_tgem_bytes: u32 = 0,
    /// Timed against main's kernel, not against a variant in place: the gain is the whole gain over main.
    vs_main: bool = true,
    projection: ?lane.Projection = null,
};

pub const Compiled = struct {
    projection: lane.Projection,
    source: []u8,
    compile_ms: f64,

    pub fn deinit(c: *Compiled, a: Allocator) void {
        c.projection.deinit();
        a.free(c.source);
    }
};

/// Synthesizes Metal source and compiles the pipeline off-GPU (safe to call on a background thread).
pub fn compileCandidate(a: Allocator, io: std.Io, device: mtl.Device, key: fg.ShapeKey, cand_genome: fg.Genome) !Compiled {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var ranges: [2][2]usize = undefined;
    const layout = layoutFor(key, cand_genome, &ranges);
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    const src = try codegen.emitRegKernel(a, layout, cand_genome);
    errdefer a.free(src);
    var proj = try @import("../lane_projection_myelin.zig").init(a, device, layout, src, .{ .row_mult = cand_genome.rowBlocks(), .tile_mult = cand_genome.tn, .sg_m = cand_genome.sg_m }, null);
    errdefer proj.deinit();
    if (cand_genome.compact_m1) proj.max_rows = 1;
    const compile_ms: f64 = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
    return .{ .projection = proj, .source = src, .compile_ms = compile_ms };
}

pub fn layoutFor(key: fg.ShapeKey, g: fg.Genome, ranges_buf: *[2][2]usize) lane.Layout {
    const half = @as(usize, key.n) / 64;
    ranges_buf.* = .{ .{ key.skip, half -| key.skip }, .{ half + key.skip, half -| key.skip } };
    const sk: usize = g.effectiveSk(key);
    const max_rows: usize = if (g.long_dispatch) lane.max_reg_rows else lane.reg_rows;
    return .{
        .n = key.n,
        .k = key.k,
        .format = .{ .bits = key.bits, .group = key.group },
        .sk = sk,
        .pf = if (g.pf == 0) 1 else g.pf,
        .ranges = if (key.skip > 0) ranges_buf else &.{},
        .groups = if (key.cut[1] > 0) .{ key.cut[0], key.cut[1] } else null,
        .output = if (key.output_f32) .f32 else .bf16,
        .precompute_sums = true,
        .reg = true,
        .rows = max_rows,
        .inline_sums = g.inline_sums,
    };
}

/// What comparing a candidate with main's kernel over a span of row counts found; `differ`: the largest error.
pub const RowCheck = union(enum) { equal, yielded, differ: f32 };

/// `cand` against `exact_ref` at every row count in [first, last], byte for byte; past 16 it may yield every 8.
pub fn checkRows(
    queue: mtl.Queue,
    key: fg.ShapeKey,
    exact_ref: lane.Projection,
    cand: lane.Projection,
    wt: WeightSet,
    x: mtl.Buffer,
    xs: ?lane.Sums,
    y_ref: mtl.Buffer,
    y_cand: mtl.Buffer,
    first: u32,
    last: u32,
    yield_hook: ?YieldHook,
) !RowCheck {
    const elem_bytes: usize = if (key.output_f32) 4 else 2;
    const fill_cand: u8 = if (key.skip > 0) 0x5a else 0xa5;
    var r: usize = @max(first, 1);
    while (r <= last) : (r += 1) {
        if (r > 16 and r % 8 == 1 and YieldHook.shouldYield(yield_hook)) return .yielded;
        const out_bytes = r * @as(usize, key.n) * elem_bytes;
        @memset(y_ref.contents()[0..out_bytes], 0x5a);
        @memset(y_cand.contents()[0..out_bytes], fill_cand);
        try runChunked(queue, exact_ref, x, wt, xs, y_ref, @intCast(r));
        try runChunked(queue, cand, x, wt, xs, y_cand, @intCast(r));
        if (!std.mem.eql(u8, y_ref.contents()[0..out_bytes], y_cand.contents()[0..out_bytes]))
            return .{ .differ = maxDiff(y_ref.contents()[0..out_bytes], y_cand.contents()[0..out_bytes], key.output_f32).max_abs };
    }
    return .equal;
}

/// A-B-B-A medians at one row count; `gain_pct` is above 0 only for `need_wins` of 4 pairs won, steadily.
pub const Timing = struct { yielded: bool = false, base_us: f64 = 0, cand_us: f64 = 0, gain_pct: f64 = 0 };

/// Times `cand` against `base` at `rows` after warming the GPU clock; yields between its two rounds.
pub fn timePair(
    queue: mtl.Queue,
    base: lane.Projection,
    cand: lane.Projection,
    weights: []const WeightSet,
    x: mtl.Buffer,
    xs: ?lane.Sums,
    y_ref: mtl.Buffer,
    y_cand: mtl.Buffer,
    rows: u32,
    need_wins: usize,
    yield_hook: ?YieldHook,
) !Timing {
    // Warm up the GPU clock into boost before A-B-B-A sampling so idle DVFS ramp never rejects real gains.
    const wts = if (rows >= 256 and weights.len > 2) weights[0..2] else weights;
    const warm_a = try timeRotating(queue, base, x, wts, xs, y_ref, rows, 1);
    const total_warm = warm_a * @as(f64, @floatFromInt(wts.len));
    const inner_reps: usize = if (total_warm > 0 and total_warm < 0.008) @min(@as(usize, 64), @max(@as(usize, 1), @as(usize, @intFromFloat(@ceil(0.008 / total_warm))))) else 1;
    _ = try timeRotating(queue, base, x, wts, xs, y_ref, rows, inner_reps);
    _ = try timeRotating(queue, cand, x, wts, xs, y_cand, rows, inner_reps);
    var a_samples: [4]f64 = undefined;
    var b_samples: [4]f64 = undefined;
    for (0..2) |round| {
        if (YieldHook.shouldYield(yield_hook)) return .{ .yielded = true };
        a_samples[round * 2] = try timeRotating(queue, base, x, wts, xs, y_ref, rows, inner_reps);
        b_samples[round * 2] = try timeRotating(queue, cand, x, wts, xs, y_cand, rows, inner_reps);
        b_samples[round * 2 + 1] = try timeRotating(queue, cand, x, wts, xs, y_cand, rows, inner_reps);
        a_samples[round * 2 + 1] = try timeRotating(queue, base, x, wts, xs, y_ref, rows, inner_reps);
    }
    return scorePairs(a_samples, b_samples, need_wins);
}

/// Evaluates 4 paired A-B-B-A samples (seconds): `gain_pct` > 0 only for >= `need_wins` wins passing `stablePairs`.
pub fn scorePairs(a_samples: [4]f64, b_samples: [4]f64, need_wins: usize) Timing {
    var wins: usize = 0;
    var pair_gains: [4]f64 = undefined;
    for (0..4) |idx| {
        if (b_samples[idx] < a_samples[idx]) wins += 1;
        pair_gains[idx] = if (a_samples[idx] > 0) (a_samples[idx] - b_samples[idx]) / a_samples[idx] * 100.0 else 0;
    }
    const base_us = median4(a_samples) * 1e6;
    const cand_us = median4(b_samples) * 1e6;
    const ratio_gain = if (base_us > 0) (base_us - cand_us) / base_us * 100.0 else 0;
    const med_gain = @min(median4(pair_gains), ratio_gain);
    return .{ .base_us = base_us, .cand_us = cand_us, .gain_pct = if (wins >= need_wins and stablePairs(pair_gains)) med_gain else @min(med_gain, 0) };
}

/// Verifies 0-ULP exactness against `exact_ref` and A-B-B-A benchmarks `cand_proj` against `bench_base`.
pub fn verifyAndBench(
    queue: mtl.Queue,
    key: fg.ShapeKey,
    exact_ref: lane.Projection,
    bench_base: lane.Projection,
    cand_genome: fg.Genome,
    cand_proj: lane.Projection,
    compile_ms: f64,
    weights: []const WeightSet,
    x: mtl.Buffer,
    xs: ?lane.Sums,
    y_ref: mtl.Buffer,
    y_cand: mtl.Buffer,
    test_rows: u32,
    bench_rows_asked: u32,
    yield_hook: ?YieldHook,
) !EvalOutcome {
    if (weights.len == 0) return error.NoWeights;
    if (YieldHook.shouldYield(yield_hook)) return .{ .yielded = true, .compile_ms = compile_ms };

    // equal bytes at every row count it may serve, and a schedule that keeps main's split-K; no tolerance
    const checked = exact.checkedRows(test_rows, cand_proj.max_rows);
    if (!cand_genome.bitExact(key)) return .{ .passed_exact = false, .compile_ms = compile_ms };
    switch (try checkRows(queue, key, exact_ref, cand_proj, weights[0], x, xs, y_ref, y_cand, 1, checked, yield_hook)) {
        .equal => {},
        .yielded => return .{ .yielded = true, .compile_ms = compile_ms },
        .differ => |err| return .{ .passed_exact = false, .max_abs_err = err, .compile_ms = compile_ms },
    }
    const bench_rows = @min(bench_rows_asked, checked);
    if (YieldHook.shouldYield(yield_hook)) return .{ .yielded = true, .passed_exact = true, .bit_exact = true, .compile_ms = compile_ms };

    const vs_main = std.meta.eql(bench_base.pipe, exact_ref.pipe);
    const tm = try timePair(queue, bench_base, cand_proj, weights, x, xs, y_ref, y_cand, bench_rows, if (vs_main) 3 else 4, yield_hook);
    if (tm.yielded) return .{ .yielded = true, .passed_exact = true, .bit_exact = true, .compile_ms = compile_ms };
    return .{
        .passed_exact = true,
        .served_rows = checked,
        .bit_exact = true,
        .compile_ms = compile_ms,
        .baseline_us = tm.base_us,
        .candidate_us = tm.cand_us,
        .gain_pct = tm.gain_pct,
        .base_max_threads = @intCast(exact_ref.pipe.maxThreads()),
        .base_tgem_bytes = @intCast(exact_ref.pipe.staticThreadgroupBytes()),
        .cand_max_threads = @intCast(cand_proj.pipe.maxThreads()),
        .cand_tgem_bytes = @intCast(cand_proj.pipe.staticThreadgroupBytes()),
        .vs_main = vs_main,
    };
}

/// Compiles, exactness-gates, and A-B-B-A microbenchmarks `cand` against `base` on real GPU buffers.
pub fn evaluate(
    a: Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    key: fg.ShapeKey,
    base_proj: lane.Projection,
    cand_genome: fg.Genome,
    weights: []const WeightSet,
    x: mtl.Buffer,
    xs: ?lane.Sums,
    y_ref: mtl.Buffer,
    y_cand: mtl.Buffer,
    test_rows: u32,
    bench_rows: u32,
    yield_hook: ?YieldHook,
) !EvalOutcome {
    if (weights.len == 0) return error.NoWeights;
    if (YieldHook.shouldYield(yield_hook)) return .{ .yielded = true };
    var compiled = compileCandidate(a, io, device, key, cand_genome) catch return .{ .passed_exact = false };
    defer a.free(compiled.source);
    errdefer compiled.projection.deinit();
    var out = try verifyAndBench(queue, key, base_proj, base_proj, cand_genome, compiled.projection, compiled.compile_ms, weights, x, xs, y_ref, y_cand, test_rows, bench_rows, yield_hook);
    if (!out.passed_exact or out.yielded) {
        compiled.projection.deinit();
        return out;
    }
    out.projection = compiled.projection;
    out.projection.?.max_rows = @min(out.projection.?.max_rows, out.served_rows);
    return out;
}

pub fn runChunked(queue: mtl.Queue, p: lane.Projection, x: mtl.Buffer, wt: WeightSet, xs: ?lane.Sums, y: mtl.Buffer, rows: u32) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    try encodeChunked(e, p, x, wt, xs, y, rows);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MyelinGpuFailure;
}

fn timeRotating(queue: mtl.Queue, p: lane.Projection, x: mtl.Buffer, weights: []const WeightSet, xs: ?lane.Sums, y: mtl.Buffer, rows: u32, inner_reps: usize) !f64 {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    for (0..inner_reps) |_| {
        for (weights) |wt| {
            try encodeChunked(e, p, x, wt, xs, y, rows);
        }
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MyelinGpuFailure;
    return cb.gpuSeconds() / @as(f64, @floatFromInt(weights.len * inner_reps));
}

fn stablePairs(g: [4]f64) bool {
    var s = g;
    std.mem.sort(f64, &s, {}, std.sort.asc(f64));
    if (s[0] >= 2.0 and (s[2] - s[1]) <= 6.5) return true;
    return s[1] >= 0.8 and (s[2] - s[1]) <= 4.5 and (s[3] - s[0]) <= 10.5;
}

fn encodeChunked(e: mtl.ComputeEncoder, p: lane.Projection, x: mtl.Buffer, wt: WeightSet, xs: ?lane.Sums, y: mtl.Buffer, rows: u32) !void {
    const step = p.max_rows;
    var first: u32 = 0;
    while (first < rows) : (first += step) {
        const take = @min(rows - first, step);
        const xr = lane.Ref{ .buf = x, .off = @as(usize, first) * p.k * 2 };
        const yr = lane.Ref{ .buf = y, .off = @as(usize, first) * p.y_stride * p.output_bytes };
        if (xs) |s| {
            const sr = lane.Sums{ .ref = .{ .buf = s.ref.buf, .off = s.ref.off + @as(usize, first) * 4 }, .stride = s.stride };
            try p.encodeSums(e, xr, wt.w, wt.sb, sr, yr, take);
        } else {
            try p.encode(e, xr, wt.w, wt.sb, yr, take);
        }
    }
}

fn median4(v: [4]f64) f64 {
    var s = v;
    std.mem.sort(f64, &s, {}, std.sort.asc(f64));
    return 0.5 * (s[1] + s[2]);
}

const Diff = struct { finite_match: bool, max_abs: f32 };

fn maxDiff(a_bytes: []const u8, b_bytes: []const u8, is_f32: bool) Diff {
    var worst: f32 = 0;
    if (is_f32) {
        const a: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, a_bytes));
        const b: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, b_bytes));
        for (a, b) |x, y| {
            if (!std.math.isFinite(x) or !std.math.isFinite(y)) {
                if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) return .{ .finite_match = false, .max_abs = std.math.inf(f32) };
                continue;
            }
            worst = @max(worst, @abs(x - y));
        }
    } else {
        const a: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, a_bytes));
        const b: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, b_bytes));
        for (a, b) |xu, yu| {
            const x: f32 = @bitCast(@as(u32, xu) << 16);
            const y: f32 = @bitCast(@as(u32, yu) << 16);
            if (!std.math.isFinite(x) or !std.math.isFinite(y)) {
                if (xu != yu) return .{ .finite_match = false, .max_abs = std.math.inf(f32) };
                continue;
            }
            worst = @max(worst, @abs(x - y));
        }
    }
    return .{ .finite_match = true, .max_abs = worst };
}
