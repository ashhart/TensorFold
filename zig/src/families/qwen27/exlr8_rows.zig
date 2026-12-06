//! Stored int4 g32 uses the existing dense operator after an exact BF16-to-FP32 widening.
const mtl = @import("metal");
const core = @import("core");
const dense = core.exlr8_dense_gpu;
pub const Weight = struct { tables: dense.Tables, n: u32, k: u32 };
pub const Runtime = struct {
    pipelines: dense.Pipelines,
    cast: mtl.Pipeline,
    pub fn init(device: mtl.Device) !Runtime {
        var pipelines = try dense.Pipelines.load(device);
        errdefer pipelines.deinit();
        const lib = try mtl.Library.fromSource(device, @import("kernel_sources").glm_glue, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return .{ .pipelines = pipelines, .cast = try mtl.Pipeline.init(device, lib, "glm_cast_f32", false) };
    }
    pub fn deinit(r: *Runtime) void {
        r.pipelines.deinit();
        r.cast.deinit();
    }
    pub fn encode(r: *Runtime, e: mtl.ComputeEncoder, w: Weight, x: dense.Ref, y: dense.Ref, scratch: mtl.Buffer, rows: u32, stride: u32) !void {
        var at: usize = 0;
        while (at < rows) : (at += 16) {
            const take = @min(rows - at, 16);
            const count: u32 = @intCast(take * w.k);
            e.setPipeline(r.cast);
            e.setBuffer(x.buf, x.off + at * w.k * 2, 0);
            e.setBuffer(scratch, 0, 1);
            e.setValue(count, 2);
            e.dispatchGroups(.{ .width = (count + 255) / 256 }, .{ .width = 256 });
            e.barrier();
            try dense.encodeProject(&r.pipelines, e, .{ .buf = scratch }, w.tables, .{ .buf = y.buf, .off = y.off + at * stride * 2 }, take, w.k, stride, false);
            e.barrier();
        }
    }
};
