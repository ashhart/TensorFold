//! Qwen3.5's projections: the row tiles, the prompt GEMM and the grouped form.
const cuda = @import("cuda");
const engine = @import("cuda_engine.zig");
const int8_prompt = @import("cuda_prompt_int8.zig");
const projection_many = @import("cuda_projection_many.zig");

const explain = @import("cuda_explain.zig");
const Engine = engine.Engine;
const Proj = engine.Proj;

/// out (rows, n) = x (rows, k) through `l`: row tiles with batch-independent bits or a prompt GEMM.
pub fn proj(e: *Engine, l: Proj, x: u64, out: u64, rows: usize, prompt: bool) !void {
    if (@import("cuda_launch_trace.zig").active) |t| return t.note(.o);
    return projSums(e, l, x, e.xs, out, rows, prompt, e.tables.ptr + Engine.params_at);
}

/// `proj` with group sums `xs` and device counts `params` (0: all real); prompts past 16 rows take a prompt GEMM.
pub fn projSums(e: *Engine, l: Proj, x: u64, xs: u64, out: u64, rows: usize, prompt: bool, params: u64) !void {
    return project(e, l, x, xs, out, rows, prompt, params, true);
}

pub fn projAgain(e: *Engine, l: Proj, x: u64, out: u64, rows: usize, prompt: bool) !void {
    if (@import("cuda_launch_trace.zig").active) |t| return t.note(.o);
    return project(e, l, x, e.xs, out, rows, prompt, e.tables.ptr + Engine.params_at, false);
}

/// `projAgain` of each of `ls` into `outs` over one x; on the split form's GPUs one segmented launch a row tile.
pub fn projMany(e: *Engine, ls: []const Proj, x: u64, outs: []const u64, rows: usize, prompt: bool) !void {
    if (@import("cuda_launch_trace.zig").active) |t| return t.note(.kv);
    return projectMany(e, ls, x, e.xs, outs, rows, prompt, e.tables.ptr + Engine.params_at, false, false);
}

/// The landed forward's shared-input projections; on GB10 their prompt CTAs may share one launch.
pub fn projManyPrompt(e: *Engine, ls: []const Proj, x: u64, outs: []const u64, rows: usize, prompt: bool) !void {
    if (@import("cuda_launch_trace.zig").active) |t| return t.note(.kv);
    return projectMany(e, ls, x, e.xs, outs, rows, prompt, e.tables.ptr + Engine.params_at, false, true);
}

/// `projMany` with shared input sums, preserving the caller's prompt or native projection role.
pub fn projManySums(e: *Engine, ls: []const Proj, x: u64, xs: u64, outs: []const u64, rows: usize, prompt: bool, params: u64) !void {
    return projectMany(e, ls, x, xs, outs, rows, prompt, params, true, false);
}

pub const projectMany = projection_many.projectMany;

pub fn project(e: *Engine, l: Proj, x: u64, xs: u64, out: u64, rows: usize, prompt: bool, params: u64, sums: bool) !void {
    const n_out = l.outputs();
    const k = l.inputs();
    if (l == .ql) {
        const path: explain.Projection = if (prompt and rows > 16) .modelopt_prompt else .modelopt_decode;
        explain.reportProjection(path, .modelopt, rows, n_out, k, prompt);
        return @import("cuda_modelopt.zig").project(e, l.ql, x, out, rows, prompt);
    }
    // EXL3, TFQ3 and BF16 matrices use their own row kernels at every width.
    switch (l) {
        .x8 => |q| {
            explain.reportProjection(.exlr8_dense, .exlr8, rows, n_out, k, prompt);
            return e.exlr8.?.project(e.stream, q, x, out, rows);
        },
        .x3 => |q| {
            const path: explain.Projection = if (prompt and rows > 16) .exl3_prompt else .exl3_decode;
            explain.reportProjection(path, .exl3, rows, n_out, k, prompt);
            return if (path == .exl3_prompt) e.kit.?.dense.prompt(e.stream, q, x, .bf16, rows, out, .bf16) else e.kit.?.dense.decode(e.stream, q, x, .bf16, rows, out, .bf16);
        },
        .tfq3 => |q| {
            const path: explain.Projection = if (prompt and rows > 16) .tfq3_prompt else .tfq3_decode;
            explain.reportProjection(path, .tfq3, rows, n_out, k, prompt);
            return if (path == .tfq3_prompt)
                e.tfq3.?.kernels.densePrompt(e.stream, q, x, q.k, out, q.n, rows, false)
            else
                e.tfq3.?.kernels.dense(e.stream, q, x, q.k, out, q.n, rows, false);
        },
        .tfq5 => |q| {
            explain.reportProjection(.tfq5_dense, .tfq5, rows, n_out, k, prompt);
            return e.tfq5.?.kernels.dense(e.stream, q, x, q.k, out, q.n, rows, false, false, e.tfq5.?.prefill_kind);
        },
        .fq => |q| {
            explain.reportProjection(.fitq_dense, .fitq, rows, n_out, k, prompt);
            return e.fitq.?.run(e.stream, q, x, out, rows);
        },
        .bf => |q| {
            explain.reportProjection(.bf16_rows, .bf16, rows, n_out, k, prompt);
            const b16 = if (e.kit) |kit| &kit.b16 else if (e.tfq5) |t5| &t5.b16 else if (e.fitq) |f| &f.b16 else &e.tfq3.?.b16;
            // The small BF16 row kernel accepts at most 128 rows, including during a full prompt pass.
            var at: usize = 0;
            while (at < rows) : (at += 128) {
                try b16.denseRows(e.stream, x + at * q.k * 2, q.w, out + at * q.n * 2, @min(rows - at, 128), q.n, q.k);
            }
            return;
        },
        else => {},
    }
    if (prompt and e.int8.on) switch (l) {
        // every prompt row of an int8 request takes int8; an exceptional chunk returns to the default precision
        .a4 => |q| if (try int8_prompt.projectRows(e, q, x, xs, out, rows, sums, params, k)) {
            explain.reportProjection(.int8_prompt, .affine4, rows, n_out, k, prompt);
            return;
        } else {
            int8_prompt.fellBack(e);
            if (int8_prompt.merged(e, rows)) return projectPieces(e, q, x, out, k, n_out); // TF_QWEN_STARTS_MERGE
        },
        .an, .x3, .x8, .tfq3, .tfq5, .fq, .bf => {},
        .ql => unreachable,
    };
    if (prompt and rows > 16) return switch (l) {
        .a4 => |q| {
            const path: explain.Projection = if (qwen38LargePromptTile(e, q.n, q.k, rows)) .affine_prompt_half else .affine_prompt;
            explain.reportProjection(path, .affine4, rows, n_out, k, prompt);
            return if (path == .affine_prompt_half) e.affine.promptHalf(e.stream, x, q, out, rows) else e.affine.prompt(e.stream, x, q, out, rows);
        },
        .an => |q| {
            explain.reportProjection(.wide_prompt, .affine_n, rows, n_out, k, prompt);
            return e.wide.prompt(e.stream, x, q, out, rows);
        },
        .ql => unreachable,
        .x3, .x8, .tfq3, .tfq5, .fq, .bf => unreachable,
    };
    if (sums) try e.run(e.fns.sums, .{ rows, (k / 64 + 63) / 64, 1 }, .{ 64, 1, 1 }, .{ x, xs, @as(c_int, @intCast(k)), params });
    const tile: usize = switch (l) {
        .a4 => e.affine.verifyRows(),
        .an, .ql => 16,
        .x3, .x8, .tfq3, .tfq5, .fq, .bf => unreachable,
    };
    explain.reportProjection(if (l == .a4) .affine_decode else .wide_decode, if (l == .a4) .affine4 else .affine_n, rows, n_out, k, prompt);
    var at: usize = 0;
    while (at < rows) : (at += tile) {
        const n = @min(tile, rows - at);
        const xa = x + at * k * 2;
        const sa = xs + at * (k / 64) * 4;
        const oa = out + at * n_out * 2;
        switch (l) {
            .a4 => |q| try e.affine.verify(e.stream, xa, sa, q, oa, n),
            .an => |q| try e.wide.decode(e.stream, xa, sa, q, oa, n),
            .ql => unreachable,
            .x3, .x8, .tfq3, .tfq5, .fq, .bf => unreachable,
        }
    }
}

/// A merged forward's exceptional int8 projection, chunk by chunk: int8 where its own groups are ordinary, else bf16.
fn projectPieces(e: *Engine, q: cuda.qlinear.Affine4, x: u64, out: u64, k: usize, n: usize) !void {
    const starts = e.int8.pieces.starts;
    var from: usize = 0;
    for (0..starts.len + 1) |i| {
        const to: usize = if (i < starts.len) starts[i] else e.int8.pieces.rows;
        const xa = x + from * k * 2;
        const oa = out + from * n * 2;
        const int8 = try int8_prompt.project(e, xa, q, oa, to - from);
        explain.reportProjection(if (int8) .int8_prompt else .affine_prompt, .affine4, to - from, n, k, true);
        if (!int8) try e.affine.prompt(e.stream, xa, q, oa, to - from); // merging needs !affine.pdl: the whole prompt tile
        from = to;
    }
}

/// The whole model's shape decides, so a pipeline stage takes the tile one engine takes.
fn qwen38LargePromptTile(e: *const Engine, n: usize, k: usize, rows: usize) bool {
    const big = @import("cuda_geometry.zig").dense27(e.g.model()) and e.g.intermediate == 17408;
    return e.affine.pdl and big and projection_many.qwen38LargePromptShape(n, k, rows);
}
