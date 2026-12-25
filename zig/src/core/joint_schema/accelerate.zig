//! Metal and Accelerate share the bounded workspace and BF16 boundaries of the Clef-2 readout.
const std = @import("std");
const bf16 = @import("bf16_round");
const ref = @import("reference.zig");
const tensors = @import("tensors.zig");
const expf = @import("exp.zig").expf;
const Tensor = tensors.Tensor;
const Allocator = std.mem.Allocator;

extern "c" fn @"cblas_sgemm$NEWLAPACK"(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

const block = 256;

// CUDA block_sum_serial sums 256 strided lanes, then the 8 warp totals in order.
const Sum = struct {
    lanes: [256]f32 = @splat(0),

    fn add(s: *Sum, i: usize, x: f32) void {
        @setFloatMode(.strict);
        s.lanes[i % s.lanes.len] += x;
    }

    fn total(s: *Sum) f32 {
        @setFloatMode(.strict);
        var value: f32 = 0;
        for (0..8) |warp| {
            const row = s.lanes[warp * 32 ..][0..32];
            inline for (.{ 16, 8, 4, 2, 1 }) |d| {
                for (0..d) |i| row[i] += row[i + d];
            }
            value += row[0];
        }
        return value;
    }

    fn divisor(s: *Sum, eps: f32) f32 {
        return bf16.round32(@max(bf16.round32(@sqrt(s.total())), eps));
    }
};

inline fn narrow(x: f64) f32 {
    return @floatCast(x);
}

fn layerNorm(x: []const f64, norm: tensors.Norm, out: []f64) void {
    @setFloatMode(.strict);
    const width = norm.weight.dim(0);
    const n: f32 = @floatFromInt(width);
    for (0..x.len / width) |r| {
        const row = x[r * width ..][0..width];
        var sum: Sum = .{};
        for (row, 0..) |v, i| sum.add(i, narrow(v));
        const mean = sum.total() / n;
        var squares: Sum = .{};
        for (row, 0..) |v, i| {
            const d = narrow(v) - mean;
            squares.add(i, d * d);
        }
        const inv = 1 / @sqrt(squares.total() / n + 1e-5);
        for (row, out[r * width ..][0..width], 0..) |v, *dst, i| {
            const normalized = (narrow(v) - mean) * inv;
            dst.* = bf16.round32(normalized * narrow(ref.at(norm.weight, i)) + narrow(ref.at(norm.bias, i)));
        }
    }
}

extern "c" fn erff(x: f32) f32;

fn gelu(x: []f64) void {
    @setFloatMode(.strict);
    for (x) |*v| {
        const a = narrow(v.*);
        v.* = bf16.round32(0.5 * a * (1 + erff(a * 0.70710678118654752)));
    }
}

fn summary(routed: []const f64, field: []const f64, weights: []f64, out: []f64) void {
    @setFloatMode(.strict);
    const width = field.len;
    const root = @sqrt(@as(f32, @floatFromInt(width)));
    var high = -std.math.inf(f32);
    for (weights, 0..) |*w, j| {
        var dot: Sum = .{};
        for (routed[j * width ..][0..width], field, 0..) |x, y, i| dot.add(i, narrow(x) * narrow(y));
        const score = bf16.round32(bf16.round32(dot.total()) / root);
        w.* = score;
        high = @max(high, score);
    }
    var sum: Sum = .{};
    for (weights, 0..) |*w, j| {
        const p = expf(narrow(w.*) - high);
        sum.add(j, p);
        w.* = p;
    }
    const denom = sum.total();
    for (weights) |*w| w.* = bf16.round32(narrow(w.*) / denom);
    for (out, 0..) |*v, i| {
        var acc: f32 = 0;
        for (weights, 0..) |w, j| acc += bf16.round32(narrow(w) * narrow(routed[j * width + i]));
        v.* = bf16.round32(acc);
    }
}

// Only cosine rounds products of normalized BF16 components before accumulation.
fn similarity(x: []const f64, y: []const f64, global: ?[]const f64) f32 {
    @setFloatMode(.strict);
    var sx: Sum = .{};
    var sy: Sum = .{};
    for (x, y, 0..) |vx, vy, i| {
        const a = if (global) |g| bf16.round32(narrow(vx) + narrow(g[i])) else narrow(vx);
        sx.add(i, a * a);
        sy.add(i, narrow(vy) * narrow(vy));
    }
    const eps: f32 = if (global != null) 1e-12 else 1e-8;
    const dx = sx.divisor(eps);
    const dy = sy.divisor(eps);
    var dot: Sum = .{};
    for (x, y, 0..) |vx, vy, i| {
        const a = if (global) |g| bf16.round32(narrow(vx) + narrow(g[i])) else narrow(vx);
        const product = bf16.round32(a / dx) * bf16.round32(narrow(vy) / dy);
        dot.add(i, if (global != null) product else bf16.round32(product));
    }
    return bf16.round32(dot.total());
}

fn prior(q: []const f64, g: []const f64, lex: []const f64, scale: f32) f32 {
    return bf16.round32(scale * similarity(q, lex, g));
}

fn cosine(f: []const f64, o: []const f64) f32 {
    return similarity(f, o, null);
}

fn strictDot(a: []const f64, b: []const f64, stride: usize) f32 {
    @setFloatMode(.strict);
    var acc: f32 = 0;
    for (a, 0..) |x, i| acc = @mulAdd(f32, narrow(x), narrow(b[i * stride]), acc);
    return acc;
}

fn attention(q: []const f64, k: []const f64, v: []const f64, stride: usize, p: []f64, out: []f64) void {
    @setFloatMode(.strict);
    const scale = narrow(1 / @sqrt(@as(f64, @floatFromInt(q.len))));
    var high = -std.math.inf(f32);
    for (p, 0..) |*x, j| {
        const key = k[j * stride ..][0..q.len];
        const s = strictDot(q, key, 1) * scale;
        high = @max(high, s);
        x.* = s;
    }
    var sum: Sum = .{};
    for (p, 0..) |*x, j| {
        const weight = expf(narrow(x.*) - high);
        sum.add(j, weight);
        x.* = weight;
    }
    const denom = sum.total();
    for (p) |*x| x.* = narrow(x.*) / denom;
    for (out, 0..) |*x, d| x.* = bf16.round32(strictDot(p, v[d..], stride));
}

const strict_math = ref.DeviceMath{
    .layer_norm = layerNorm,
    .gelu = gelu,
    .attention = attention,
    .summary = summary,
    .prior = prior,
    .cosine = cosine,
};

test "Clef-2 strict head preserves a cancellation residual and the smallest BF16 subnormal" {
    const ones: [16]f64 = @splat(1);
    var x: [16]f64 = @splat(0);
    @memcpy(x[0..3], &[_]f64{ 1, -1, 0x1p-30 });
    try std.testing.expectEqual(@as(u32, 0x30800000), @as(u32, @bitCast(strictDot(&x, &ones, 1))));
    x = @splat(0);
    x[0] = 0x1p-133;
    try std.testing.expectEqual(@as(u16, 1), bf16.bits(strictDot(&x, &ones, 1)));
    const interleaved = [_]f64{ 1, 5, -1, 5, 0x1p-30, 5 };
    try std.testing.expectEqual(@as(f32, 0x1p-30), strictDot(ones[0..3], &interleaved, 2));
}

test "Clef-2 joint attention preserves the query-key cancellation residual" {
    const q: [64]f64 = @splat(1);
    var keys: [128]f64 = @splat(0);
    @memcpy(keys[0..3], &[_]f64{ 0x1p20, -0x1p20, 0x1p-6 });

    var p: [2]f64 = undefined;
    var out: [1]f64 = undefined;
    var v: [128]f64 = @splat(0);
    v[0] = 1;
    v[64] = -1;
    strict_math.attention(&q, &keys, &v, 64, &p, &out);
    try std.testing.expect(out[0] > 0);
}

test "Clef-2 device sums preserve lane, warp and block cancellation" {
    var sum: Sum = .{};
    sum.add(0, 0x1p26);
    sum.add(1, 2);
    sum.add(16, -0x1p26);
    sum.add(256, 1);
    try std.testing.expectEqual(@as(f32, 2), sum.total());
    sum = .{};
    sum.add(0, 2);
    sum.add(32, 0x1p26);
    sum.add(64, -0x1p26);
    sum.add(96, 1);
    try std.testing.expectEqual(@as(f32, 1), sum.total());
}

test "Clef-2 attention carries nonfinite products through the strict dot product" {
    const q: [64]f64 = @splat(1);
    var key: [64]f64 = @splat(0);
    key[0] = std.math.nan(f64);
    try std.testing.expect(std.math.isNan(strictDot(&q, &key, 1)));
    key[0] = -std.math.inf(f64);
    try std.testing.expectEqual(-std.math.inf(f32), strictDot(&q, &key, 1));
    key[32] = std.math.inf(f64);
    try std.testing.expect(std.math.isNan(strictDot(&q, &key, 1)));
}

/// Reuse the widened weight across blocks. Release the three FP32 arrays in reverse order and keep the result.
fn project(a: Allocator, x: []const f64, n: usize, w: Tensor, bias: ?Tensor, first: usize, out: usize) Allocator.Error![]f64 {
    const k = w.dim(1);
    const y = try a.alloc(f64, n * out);
    const wide = try a.alloc(f32, out * k);
    defer a.free(wide);
    const inputs = try a.alloc(f32, @min(n, block) * k);
    defer a.free(inputs);
    const outputs = try a.alloc(f32, @min(n, block) * out);
    defer a.free(outputs);
    const bytes = w.bytes[first * k * 2 ..];
    for (wide, 0..) |*v, i| v.* = bf16.value(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
    const ki: c_int = @intCast(k);
    const oi: c_int = @intCast(out);
    var start: usize = 0;
    while (start < n) : (start += block) {
        const rows = @min(n - start, block);
        for (inputs[0 .. rows * k], x[start * k ..][0 .. rows * k]) |*v, src| v.* = @floatCast(src);
        // CBLAS row-major, A normal, B transposed.
        @"cblas_sgemm$NEWLAPACK"(101, 111, 112, @intCast(rows), oi, ki, 1, inputs.ptr, ki, wide.ptr, ki, 0, outputs.ptr, oi);
        for (0..rows) |r| {
            const dst = y[(start + r) * out ..][0..out];
            for (dst, outputs[r * out ..][0..out], 0..) |*v, value, i| {
                const b: f32 = if (bias) |t| @floatCast(ref.at(t, first + i)) else 0;
                v.* = bf16.round32(value + b);
            }
        }
    }
    return y;
}

const Space = struct {
    record: usize,
    layer: usize,

    fn plan(h: usize, w: usize, rows: usize, q: usize, t: usize) Space {
        // FP32 weights, input and output. The largest projection is [4W,W] or its transpose.
        const gemm = (4 * w * w + block * 5 * w) * @sizeOf(f32);
        // FP64 record: hidden and normed, memory, pooled rows, queries, summaries, scorer.
        const persistent = (2 * rows + q + 3 * t + 3) * h + (rows + 4 * q + 9 * t + 1) * w + 3 * t;
        // One layer at a time. Softmax stores just one row of scores per attention.
        const evidence = (3 * rows + 10 * t) * w + rows;
        const decoder = (2 * rows + 16 * q) * w + rows + q;
        return .{
            .record = persistent * @sizeOf(f64) + gemm,
            .layer = @max(evidence, decoder) * @sizeOf(f64) + gemm,
        };
    }
};

/// Clef-2 admission, excluding the caller's hidden rows, mapped weights and logits.
pub fn scratchBytes(rows: usize, questions: usize, options: usize) usize {
    const size = Space.plan(2048, 1024, rows, questions, options);
    return size.record + size.layer;
}

/// One validated lane record, with row-major BF16 final-norm activations and lexical table.
pub fn forward(a: Allocator, w: *const tensors.Weights, hidden: []const u16, rec: ref.Record, table: ref.Table, out: []u16) !void {
    return projected(a, w, hidden, rec, table, out, null);
}

pub fn projected(a: Allocator, w: *const tensors.Weights, hidden: []const u16, rec: ref.Record, table: ref.Table, out: []u16, projector: ?ref.Projector) !void {
    const h: usize = w.cfg.hidden_size;
    const width: usize = w.cfg.width;
    const rows = rec.ids.len;
    const q = rec.question_spans.len;
    const t = rec.option_spans.len;
    if (width > 1024 or h > 4 * width or w.cfg.feedforward != 4 * width) return error.UnknownDecisionShape;
    if (rows == 0 or rows > 16384 or q == 0 or q > 64 or t == 0 or t > 1024) return error.ReadoutTooLarge;
    if (hidden.len != rows * h or table.bytes.len / (2 * h) < table.rows or rec.question_types.len != q or rec.option_question.len != t or out.len != t) return error.InvalidReadout;
    var next: usize = 0;
    for (rec.question_spans, rec.question_types, 0..) |span, kind, i| {
        if (span[0] >= span[1] or span[1] > rows or kind > 2) return error.InvalidReadout;
        const begin = next;
        while (next < t and rec.option_question[next] == i) : (next += 1) {
            const s = rec.option_spans[next];
            if (s[0] >= s[1] or s[1] > rows) return error.InvalidReadout;
        }
        if (next == begin) return error.InvalidReadoutGroups;
    }
    if (next != t) return error.InvalidReadoutGroups;

    const size = Space.plan(h, width, rows, q, t);
    const buf = try a.alloc(f64, (size.record + size.layer) / @sizeOf(f64));
    defer a.free(buf);
    const bytes = std.mem.sliceAsBytes(buf);
    var record = std.heap.FixedBufferAllocator.init(bytes[0..size.record]);
    var layer = std.heap.FixedBufferAllocator.init(bytes[size.record..]);
    const c: ref.Ctx = .{ .a = record.allocator(), .mode = .bf16, .projection = project, .projector = projector, .layer_scratch = &layer, .device_math = &strict_math };
    const x = try c.a.alloc(f64, hidden.len);
    for (x, hidden) |*dst, src| dst.* = bf16.value(src);
    const scores = try ref.logits(c, w, x, rec, table);
    for (out, scores) |*dst, src| dst.* = bf16.bits(@floatCast(src));
}
