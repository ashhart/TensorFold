//! Dense EXLR8 projections and FP32 row lookup use the format core's original served tables.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
pub const Reader = @import("exlr8_reader.zig").Reader(core.exlr8);
pub const Weight = struct { n: usize, k: usize, layout: core.exlr8.pack.Trellis, weights: u64, bases: u64, halves: u64, signs: u64, jobs: u64 };
pub const Bf16 = struct { n: usize, k: usize, w: u64 };
pub const Lookup = struct { weights: u64, job: core.exlr8.job.DenseJob };
pub const Kit = struct {
    mod: cuda.Module,
    trellis: cuda.exlr8.Kernels,
    bf16: cuda.qwen35_bf16_rows.Kernels,
    rotated: cuda.DeviceBuffer,
    lookup_fn: cuda.Function,
    embed_fn: cuda.Function,
    ple_fn: cuda.Function,
    reader: *Reader,
    io: std.Io,
    pub fn init(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ple: cuda.Module, reader: *Reader) !*Kit {
        const k = try a.create(Kit);
        errdefer a.destroy(k);
        k.mod = try cuda.Module.load(d, cuda.kernels.exlr8);
        errdefer k.mod.unload();
        k.trellis = try cuda.exlr8.Kernels.resolve(k.mod);
        k.bf16 = try cuda.qwen35_bf16_rows.Kernels.load(d);
        errdefer k.bf16.unload();
        k.lookup_fn = try ple.function("tf_gemma4_exlr8_lookup");
        k.embed_fn = try ple.function("tf_gemma4_exlr8_embed");
        k.ple_fn = try ple.function("tf_gemma4_ple_exlr8");
        k.rotated = try cuda.DeviceBuffer.alloc(d, 16 * 10752 * 4);
        k.reader = reader;
        k.io = io;
        return k;
    }
    pub fn deinit(k: *Kit, a: std.mem.Allocator) void {
        k.rotated.free();
        k.bf16.unload();
        k.mod.unload();
        k.reader.deinit(k.io);
        a.destroy(k);
    }
    pub fn project(k: *const Kit, s: cuda.Stream, w: Weight, x: u64, y: u64, rows: usize) !void {
        var at: usize = 0;
        while (at < rows) : (at += 16) {
            const take = @min(rows - at, 16);
            const t = w.layout;
            const r: core.exlr8.job.Rotate = .{ .rows = @intCast(take), .x_stride = t.in, .r_stride = t.in, .sign = t.sign, .scale = t.scale };
            try k.trellis.rotate(s, x + at * w.k * 2, w.signs, w.halves, k.rotated.ptr, 0, r, w.k / 128, 1);
            const args: core.exlr8.job.Rows = .{ .rows = @intCast(take), .x_stride = t.in, .y_stride = t.out, .y_f32 = 0 };
            try k.trellis.project(s, k.rotated.ptr, w.weights, w.bases, w.halves, w.signs, w.jobs, t.jobs.hi - t.jobs.lo, args, y + at * w.n * 2, 0, 1);
        }
    }
    pub fn plain(k: *const Kit, s: cuda.Stream, w: Bf16, x: u64, y: u64, rows: usize) !void {
        var at: usize = 0;
        while (at < rows) : (at += 16) try k.bf16.denseRows(s, x + at * w.k * 2, w.w, y + at * w.n * 2, @min(rows - at, 16), w.n, w.k);
    }
    pub fn lookup(k: *const Kit, s: cuda.Stream, w: Lookup, ids: u64, out: u64, rows: usize) !void {
        var a: cuda.Args = .{};
        a.add(ids);
        a.add(w.weights);
        a.add(w.job);
        a.add(out);
        a.add(@as(u32, @intCast(rows)));
        try cuda.launch.launch(k.lookup_fn, .{ .grid = .{ .x = @intCast((rows * w.job.ins + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    }
    pub fn embed(k: *const Kit, s: cuda.Stream, w: u64, ids: u64, out: u64, rows: usize, hidden: usize, scale: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ ids, w, out }) |v| a.add(v);
        a.add(@as(u32, @intCast(hidden)));
        a.add(@as(u32, @intCast(rows)));
        a.add(scale);
        try cuda.launch.launch(k.embed_fn, .{ .grid = .{ .x = @intCast((rows * hidden + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    }
    pub fn inputs(k: *const Kit, s: cuda.Stream, p: u64, t: u64, w: u64, out: u64, rows: usize, parts: usize, c: @import("cuda_ple.zig").Scalars) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ p, t, w, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(parts)));
        for ([_]f32{ c.scale, c.token, c.mix, c.eps }) |v| a.add(v);
        try cuda.launch.launch(k.ple_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(parts) }, .block = .{ .x = 64 } }, s, &a);
    }
};
