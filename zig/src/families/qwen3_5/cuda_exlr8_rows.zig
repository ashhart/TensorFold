//! Stored int4 g32 uses the existing dense operator after an exact BF16-to-FP32 widening.
const cuda = @import("cuda");
const core = @import("core");
pub const Runtime = struct {
    mod: cuda.Module,
    cast_mod: cuda.Module,
    kernels: cuda.exlr8.Dense,
    cast: cuda.Function,
    pub fn init(d: *const cuda.Driver) !Runtime {
        var mod = try cuda.Module.load(d, cuda.kernels.exlr8_dense);
        errdefer mod.unload();
        var cast_mod = try cuda.Module.load(d, cuda.kernels.torch_pointwise);
        errdefer cast_mod.unload();
        return .{ .mod = mod, .cast_mod = cast_mod, .kernels = try cuda.exlr8.Dense.resolve(mod), .cast = try cast_mod.function("tf_bf16_to_f32_kernel") };
    }
    pub fn deinit(r: *Runtime) void {
        r.mod.unload();
        r.cast_mod.unload();
    }
    pub fn project(r: *Runtime, stream: cuda.Stream, w: anytype, x: u64, y: u64, scratch: u64, rows: usize) !void {
        var at: usize = 0;
        while (at < rows) : (at += 16) {
            const take = @min(rows - at, 16);
            const count: u64 = take * w.k;
            var args: cuda.Args = .{};
            args.add(x + at * w.k * 2);
            args.add(scratch);
            args.add(count);
            try cuda.launch.launch(r.cast, .{ .grid = .{ .x = @intCast((count + 255) / 256) }, .block = .{ .x = 256 } }, stream, &args);
            const run: core.exlr8.job.Rows = .{ .rows = @intCast(take), .x_stride = @intCast(w.k), .y_stride = @intCast(w.n), .y_f32 = 0 };
            try r.kernels.project(stream, scratch, w.weights, w.dense_job.?, w.groups, (w.n + 31) / 32, run, y + at * w.n * 2);
        }
    }
};
