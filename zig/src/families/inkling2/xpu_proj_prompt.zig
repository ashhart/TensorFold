//! Inkling 2's prompt projections on the Intel GPU (ink2_proj_p, nGEN): any number of rows in one launch over a weight.
const glue = @import("xpu_glue.zig");

pub const Ptr = glue.Ptr;
pub const Weight = glue.Weight;
pub const Run = @import("xpu_proj.zig").Run;

/// Input rows a work-group covers, and the 16-row weight tiles it covers.
pub const group_rows = 64;
pub const group_tiles = 16;
/// Most rows a launch takes: the kernel's row offset is row x width in 32 bits, whole for any width under 2^18.
pub const max_rows = 16384;

fn cdiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Dev: Context, Module, Kernel, Stream; load, unload, kernel, deinit, dispatch(kernel, stream, grid, args).
pub fn Prompt(comptime Dev: type) type {
    return struct {
        const Self = @This();

        mod: Dev.Module,
        proj_p: Dev.Kernel,

        pub fn load(ctx: *const Dev.Context, image: []const u8) !Self {
            if (image.len == 0) return error.BuiltWithoutKernels;
            var k: Self = undefined;
            k.mod = try Dev.load(ctx, image);
            errdefer Dev.unload(&k.mod);
            k.proj_p = try Dev.kernel(k.mod, "ink2_proj_p", .{ 128, 1, 1 });
            return k;
        }

        pub fn unload(k: *Self) void {
            Dev.deinit(&k.proj_p);
            Dev.unload(&k.mod);
            k.* = undefined;
        }

        /// One weight for any `rows`: one launch if every input run is even (a sub-group runs two tiles), else per run.
        pub fn project(k: *const Self, s: Dev.Stream, w: Weight, x: [3]Ptr, out: Ptr, cols: u32, rows: u32, runs: []const Run) !void {
            if (rows == 0 or rows > max_rows) return error.Inkling2Rows;
            if (cols % 256 != 0 or w.n_tiles == 0 or runs.len == 0) return error.Inkling2ProjShape;
            var total: u32 = 0;
            var even = true;
            for (runs) |r| {
                if (r.t0 != total or r.nt == 0) return error.Inkling2ProjShape;
                total += r.nt;
                even = even and r.nt % 2 == 0;
            }
            if (total != w.n_tiles) return error.Inkling2ProjShape;
            if (even) return k.launch(s, w, x, out, cols, rows, .{ .t0 = 0, .nt = total });
            for (runs) |r| try k.launch(s, w, x, out, cols, rows, r);
        }

        fn launch(k: *const Self, s: Dev.Stream, w: Weight, x: [3]Ptr, out: Ptr, cols: u32, rows: u32, r: Run) !void {
            const grid: [3]u32 = .{ cdiv(rows, group_rows), cdiv(r.nt, group_tiles), 1 };
            try Dev.dispatch(k.proj_p, s, grid, .{ w.w, w.tiles, x[0], x[1], x[2], out, r.t0, r.nt, cols, rows });
        }
    };
}

test {
    _ = @import("xpu_proj_prompt_test.zig");
}
