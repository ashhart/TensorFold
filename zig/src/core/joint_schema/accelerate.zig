//! Clef-2 host readout for Metal's shared BF16 rows. Keep the reference graph and
//! its BF16 boundaries, using Apple Accelerate FP32 projections in a bounded workspace.
const std = @import("std");
const bf16 = @import("bf16_round");
const ref = @import("reference.zig");
const tensors = @import("tensors.zig");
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

/// The result survives the call. Widen one BF16 weight matrix and reuse it for all
/// input blocks, then pop the three FP32 work arrays in reverse allocation order.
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
    const c: ref.Ctx = .{ .a = record.allocator(), .mode = .bf16, .projection = project, .layer_scratch = &layer };
    const x = try c.a.alloc(f64, hidden.len);
    for (x, hidden) |*dst, src| dst.* = bf16.value(src);
    const scores = try ref.logits(c, w, x, rec, table);
    for (out, scores) |*dst, src| dst.* = bf16.bits(@floatCast(src));
}
