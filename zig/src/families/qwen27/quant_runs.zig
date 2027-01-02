//! Composite projections preserve each member and write it into the fused row stride.
const mtl = @import("metal");
const quant = @import("quant_gpu.zig");
const quant_bytes = @import("quant_bytes.zig");
const quant_stack = @import("quant_stack.zig");
const projection = @import("projection.zig");
const Ref = projection.Ref;
/// Rows a lane member stages at once, prompt or decoded; an earlier reply's tokens are decoded, up to a frame a pass.
pub const staged_rows = @import("prompt_memory.zig").staged_rows;
/// Whether prompt rows share a lane member's products while TF_Q27_STACK_ROWS is unset.
pub const share_prompt_rows = true;
/// A mixed stack: each member its own product into its columns; row kernels write the fused rows at a stride.
pub fn encode(k: *quant.Kernels, input_encoder: mtl.ComputeEncoder, p: projection.Linear, x: Ref, xs: ?quant.Sums, dims: Ref, y: Ref, rows: u32, skip: u32, cut: [2]u32) !void {
    if (skip > 0 or cut[1] > 0 or rows == 0) return error.BadCoreProjectionRows;
    for (p.runs) |run| {
        if (run.linear.bytes) { // a byte member writes its columns of the fused rows itself
            try quant_bytes.product(k, input_encoder, run.linear, x, .{ .buffer = y.buffer, .offset = y.offset + @as(usize, run.first) * 2 }, rows, p.n);
            continue;
        }
        if (run.linear.raw) |raw| {
            // The raw member takes 128 rows a dispatch, as quantOne does.
            var done: u32 = 0;
            while (done < rows) : (done += 128) {
                const take = @min(rows - done, 128);
                try k.strided(input_encoder, raw, .{
                    .buffer = x.buffer,
                    .offset = x.offset + @as(usize, done) * raw.k * 2,
                }, .{
                    .buffer = y.buffer,
                    .offset = y.offset + (@as(usize, done) * p.n + run.first) * 2,
                }, take, p.n, run.linear.gn);
            }
            continue;
        }
        if (comptime @hasDecl(@import("core"), "exlr8")) if (run.linear.exlr8) |w| {
            const yr = Ref{ .buffer = y.buffer, .offset = y.offset + @as(usize, run.first) * 2 };
            try k.exlr8.?.encode(input_encoder, w, .{ .buf = x.buffer, .off = x.offset }, .{ .buf = yr.buffer, .off = yr.offset }, rows, p.n);
            continue;
        };
        const shared = rows > 2 and (k.stack_rows or !k.prompt); // two rows are faster in two launches
        if (shared) { // rows share a lane product, then placed at the stack's stride
            const width = run.linear.n;
            // The start-up fit reserves this stage: taken whole, at the model's widest member.
            const stage = try quant_stack.staging(k, @as(usize, staged_rows) * @max(width, k.staged) * 2);
            var done: u32 = 0;
            while (done < rows) : (done += staged_rows) {
                const take = @min(rows - done, staged_rows);
                const xr = Ref{ .buffer = x.buffer, .offset = x.offset + @as(usize, done) * p.k * 2 };
                try k.quantOne(input_encoder, run.linear, xr, sumsAt(xs, done), dims, stage, take, 0, .{ 0, 0 });
                const yr = Ref{ .buffer = y.buffer, .offset = y.offset + (@as(usize, done) * p.n + run.first) * 2 };
                try quant_stack.place(k, input_encoder, stage, yr, .{ .rows = take, .width = width, .stride = p.n, .offset = 0 });
            }
            continue;
        }
        for (0..rows) |r| { // one or two rows, and prompt rows under TF_Q27_STACK_ROWS=0: one launch a row
            const xr = Ref{ .buffer = x.buffer, .offset = x.offset + r * p.k * 2 };
            const yr = Ref{ .buffer = y.buffer, .offset = y.offset + (r * p.n + run.first) * 2 };
            try k.quantOne(input_encoder, run.linear, xr, sumsAt(xs, r), dims, yr, 1, 0, .{ 0, 0 });
        }
    }
}

/// Some rows of one projection call: where their input, group sums and output start.
const Part = struct { x: Ref, xs: ?quant.Sums, y: Ref, rows: u32 };
/// The two calls of a prompt whose full dispatches pair and whose shorter tail keeps single blocks; null for one call.
pub fn split(k: *const quant.Kernels, p: projection.Linear, x: Ref, xs: ?quant.Sums, y: Ref, rows: u32, cut: [2]u32) ?[2]Part {
    const whole = @import("quant_schedule.zig").pairedRows(k.long_prompt, k.prompt, p.bits, rows);
    if (whole == 0) return null;
    const xr = Ref{ .buffer = x.buffer, .offset = x.offset + @as(usize, whole) * p.k * 2 };
    const yr = Ref{ .buffer = y.buffer, .offset = y.offset + @as(usize, whole) * p.n * @as(usize, if (cut[1] > 0) 4 else 2) };
    return .{ .{ .x = x, .xs = xs, .y = y, .rows = whole }, .{ .x = xr, .xs = sumsAt(xs, whole), .y = yr, .rows = rows - whole } };
}

/// The group sums from row `at` on.
fn sumsAt(xs: ?quant.Sums, at: usize) ?quant.Sums {
    const s = xs orelse return null;
    return .{ .ref = .{ .buffer = s.ref.buffer, .offset = s.ref.offset + at * 4 }, .stride = s.stride };
}
