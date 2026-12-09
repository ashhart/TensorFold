//! Composite projections preserve each member and write it into the fused row stride.
const mtl = @import("metal");
const quant = @import("quant_gpu.zig");
const quant_bytes = @import("quant_bytes.zig");
const quant_stack = @import("quant_stack.zig");
const projection = @import("projection.zig");
const Ref = projection.Ref;
/// A mixed stack: each member its own product into its columns; row kernels write the fused rows at a stride.
pub fn encode(k: *quant.Kernels, input_encoder: mtl.ComputeEncoder, p: projection.Linear, x: Ref, xs: ?quant.Sums, dims: Ref, y: Ref, rows: u32, skip: u32, cut: [2]u32) !void {
    if (skip > 0 or cut[1] > 0 or rows == 0) return error.BadCoreProjectionRows;
    for (p.runs) |run| {
        const y_run = Ref{ .buffer = y.buffer, .offset = y.offset + @as(usize, run.first) * 2 };
        if (try @import("tfq3_dispatch.zig").dispatchExtra(k, input_encoder, run.linear, x, y_run, p.k, p.n, rows)) continue;
        if (run.linear.bytes) { // a byte member writes its columns of the fused rows itself
            try quant_bytes.product(k, input_encoder, run.linear, x, .{ .buffer = y.buffer, .offset = y.offset + @as(usize, run.first) * 2 }, rows, p.n);
            continue;
        }
        if (run.linear.raw) |raw| {
            // The raw member takes 128 rows a dispatch, as quantOne does; lane siblings below run one row a launch.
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
        if (k.stack_rows and k.prompt and rows > 1) { // all prompt rows in one lane product, then placed at the stack's stride
            const width = run.linear.n;
            const stage = try quant_stack.staging(k, @as(usize, rows) * width * 2);
            try k.quantOne(input_encoder, run.linear, x, xs, dims, stage, rows, 0, .{ 0, 0 });
            try quant_stack.place(k, input_encoder, stage, .{ .buffer = y.buffer, .offset = y.offset + @as(usize, run.first) * 2 }, .{ .rows = rows, .width = width, .stride = p.n, .offset = 0 });
            continue;
        }
        for (0..rows) |r| { // decoded rows: lane kernels take one row a launch until they write at a stride
            const xr = Ref{ .buffer = x.buffer, .offset = x.offset + r * p.k * 2 };
            const sr: ?quant.Sums = if (xs) |s| .{ .ref = .{ .buffer = s.ref.buffer, .offset = s.ref.offset + r * 4 }, .stride = s.stride } else null;
            const yr = Ref{ .buffer = y.buffer, .offset = y.offset + (r * p.n + run.first) * 2 };
            try k.quantOne(input_encoder, run.linear, xr, sr, dims, yr, 1, 0, .{ 0, 0 });
        }
    }
}
