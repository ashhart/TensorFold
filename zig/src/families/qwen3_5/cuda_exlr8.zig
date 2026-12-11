//! Dense Qwen EXLR8 tables use the core pack and the existing fused CUDA rotation/projection operators.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const schema = @import("qwen_exlr8").plan;
pub const Reader = @import("qwen_exlr8").Reader(core.exlr8);
pub const Weight = struct { n: usize, k: usize, layout: core.exlr8.pack.Trellis, weights: u64, bases: u64, halves: u64, signs: u64, jobs: u64, dense_job: ?u64 = null, groups: u64 = 0 };
pub const Kit = struct {
    mod: cuda.Module,
    kernels: cuda.exlr8.Kernels,
    scratch: cuda.DeviceBuffer,
    reader: *Reader,
    io: std.Io,
    rows: ?@import("cuda_exlr8_rows.zig").Runtime = null,
    pub fn init(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, reader: *Reader) !*Kit {
        const kit = try a.create(Kit);
        errdefer a.destroy(kit);
        kit.mod = try cuda.Module.load(d, cuda.kernels.exlr8);
        errdefer kit.mod.unload();
        kit.kernels = try cuda.exlr8.Kernels.resolve(kit.mod);
        kit.scratch = try cuda.DeviceBuffer.alloc(d, 16 * 17408 * 4);
        errdefer kit.scratch.free();
        kit.rows = null;
        if (reader.plan.dims.text_only) kit.rows = try @import("cuda_exlr8_rows.zig").Runtime.init(d);
        kit.reader = reader;
        kit.io = io;
        return kit;
    }
    pub fn deinit(k: *Kit, a: std.mem.Allocator) void {
        if (k.rows) |*r| r.deinit();
        k.mod.unload();
        k.scratch.free();
        k.reader.deinit(k.io);
        a.destroy(k);
    }
    pub fn project(k: *Kit, stream: cuda.Stream, w: Weight, x: u64, y: u64, rows: usize) !void {
        if (w.dense_job != null) return k.rows.?.project(stream, w, x, y, k.scratch.ptr, rows);
        var at: usize = 0;
        while (at < rows) : (at += 16) {
            const take = @min(rows - at, 16);
            const t = w.layout;
            const rotate: core.exlr8.job.Rotate = .{ .rows = @intCast(take), .x_stride = t.in, .r_stride = t.in, .sign = t.sign, .scale = t.scale };
            try k.kernels.rotate(stream, x + at * w.k * 2, w.signs, w.halves, k.scratch.ptr, 0, rotate, w.k / 128, 1);
            const args: core.exlr8.job.Rows = .{ .rows = @intCast(take), .x_stride = t.in, .y_stride = t.out, .y_f32 = 0 };
            try k.kernels.project(stream, k.scratch.ptr, w.weights, w.bases, w.halves, w.signs, w.jobs, t.jobs.hi - t.jobs.lo, args, y + at * w.n * 2, 0, 1);
        }
    }
};
