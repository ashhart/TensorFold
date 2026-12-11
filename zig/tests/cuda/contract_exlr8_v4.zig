//! Real fused EXLR8 v4 launches registered through the common gates, with guarded buffers and four faulty arms.
const std = @import("std");
const cuda = @import("cuda");
const ex = @import("exlr8");
const contract = @import("core").contract;
const g = contract.gates;
const cases = @import("exlr8_cases").v4;
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const Backend = struct {
    a: std.mem.Allocator,
    rig: Rig,
    k: *const cuda.exlr8.Kernels,
    dense: *const cuda.exlr8.Dense,
    is_dense: bool = false,
    groups: u64 = 0,
    w: u64 = 0,
    bases: u64 = 0,
    scales: u64 = 0,
    jobs: u64 = 0,
    x: u64 = 0,
    y: u64 = 0,
    stride: usize = 0,
    pub fn prepare(b: *Backend, d: cases.Data, rows: usize, control: ?g.Gate) !void {
        b.w = try b.rig.input(d.bytes);
        b.bases = try b.rig.input(std.mem.sliceAsBytes(d.bases));
        b.scales = try b.rig.input(std.mem.sliceAsBytes(d.scales));
        b.is_dense = d.dense_job != null;
        if (d.dense_job) |original| {
            var job = original;
            if (control == .sums) job.s = job.w;
            var jobs: [2]ex.job.DenseJob = .{ job, job };
            jobs[1].y_col = 1;
            b.jobs = try b.rig.input(std.mem.sliceAsBytes(&jobs));
            const groups = [_][2]u32{ .{ 0, 0 }, .{ 0, 1 }, .{ 0, 2 }, .{ 0, 3 } };
            b.groups = try b.rig.input(std.mem.sliceAsBytes(&groups));
            const x = try b.a.dupe(f32, d.x);
            defer b.a.free(x);
            if (control == .nonfinite) {
                for (x) |*v| {
                    if (!std.math.isFinite(v.*)) v.* = 0;
                }
            }
            b.x = try b.rig.input(std.mem.sliceAsBytes(x));
            b.y = try b.rig.output(rows * 128 * 4);
            b.stride = d.blocks * 128;
            return;
        }
        var job = d.job();
        if (control == .nonfinite) job.k = @as(u32, 65536) | d.t.halves | (@as(u32, @backingInt(d.t.book)) << 8) | 131072;
        if (control == .sums) job.k = @as(u32, 65536) | d.t.halves | ((@as(u32, @backingInt(d.t.book)) ^ 1) << 8);
        var jobs: [2]ex.job.Job = .{ job, job };
        jobs[1].y_col = 1;
        b.jobs = try b.rig.input(std.mem.sliceAsBytes(&jobs));
        b.x = try b.rig.input(std.mem.sliceAsBytes(d.x));
        b.y = try b.rig.output(rows * 128 * 4);
        b.stride = d.blocks * 128;
    }
    pub fn run(b: *Backend, rows: usize, control: ?g.Gate, calls: usize) !void {
        const count = if (control == .shapes) @max(1, rows - 1) else rows;
        if (b.is_dense) {
            const jobs = b.jobs + (if (control == .repeat) calls % 2 * @sizeOf(ex.job.DenseJob) else 0);
            try b.dense.project(b.rig.s, b.x, b.w, jobs, b.groups, 4, ex.job.Rows{ .rows = @intCast(count), .x_stride = @intCast(b.stride), .y_stride = 128, .y_f32 = 1 }, b.y);
            try b.rig.s.synchronize();
            return;
        }
        const jobs = b.jobs + (if (control == .repeat) calls % 2 * @sizeOf(ex.job.Job) else 0);
        try b.k.project(b.rig.s, b.x, b.w, b.bases, b.scales, b.scales, jobs, 1, ex.job.Rows{ .rows = @intCast(count), .x_stride = @intCast(b.stride), .y_stride = 128, .y_f32 = 1 }, b.y, 0, 1);
        try b.rig.s.synchronize();
    }
    pub fn reset(b: *Backend) void {
        b.rig.reset();
    }
    pub fn deinit(b: *Backend) void {
        b.rig.deinit();
    }
    pub fn outputBytes(b: *Backend) ![]const u8 {
        return b.rig.outputBytes();
    }
    pub fn inputBytes(b: *Backend) ![]const u8 {
        return b.rig.inputBytes();
    }
    pub fn intact(b: *Backend) !bool {
        return b.rig.intact();
    }
    pub fn overlap(b: *Backend) bool {
        return b.rig.overlap();
    }
};
const Context = cases.Context(contract, Backend);
pub const Suite = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    dense_mod: cuda.Module,
    dp: cuda.exlr8.Dense,
    k: cuda.exlr8.Kernels,
    contexts: []Context,
    made: usize = 0,
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, list: *std.ArrayList(g.Kernel)) !*Suite {
        const suite = try a.create(Suite);
        errdefer a.destroy(suite);
        var mod = try cuda.Module.load(gpu.d, cuda.kernels.exlr8);
        errdefer mod.unload();
        var dense_mod = try cuda.Module.load(gpu.d, cuda.kernels.exlr8_dense);
        errdefer dense_mod.unload();
        const contexts = try a.alloc(Context, 87);
        errdefer a.free(contexts);
        suite.* = .{ .a = a, .mod = mod, .dense_mod = dense_mod, .dp = try cuda.exlr8.Dense.resolve(dense_mod), .k = try cuda.exlr8.Kernels.resolve(mod), .contexts = contexts };
        errdefer for (contexts[0..suite.made]) |*ctx| {
            a.free(ctx.name);
            ctx.deinit();
        };
        inline for (std.meta.tags(ex.codec.Trellis.Book)) |book| for (1..13) |halves| {
            const t = ex.codec.Trellis.init(@intCast(halves), book) catch continue;
            for ([_]?g.Gate{ null, .nonfinite, .repeat, .shapes, .sums }) |control| {
                if (control != null and (book != .mul1 or halves != 8)) continue;
                const ctx = &contexts[suite.made];
                ctx.* = .{ .rig = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .k = &suite.k, .dense = &suite.dp }, .t = t, .name = try std.fmt.allocPrint(a, "cuda EXLR8 v4 {s} h{d} {s}", .{ book.name(), halves, if (control) |gate| @tagName(gate) else "fused" }), .control = control };
                suite.made += 1;
                try list.append(a, ctx.kernel());
            }
        };
        for (ex.qualification.dense_cases, 0..) |kind, index| {
            for ([_]?g.Gate{ null, .nonfinite, .repeat, .shapes, .sums }) |control| {
                if (control != null and index != 1) continue;
                const ctx = &contexts[suite.made];
                ctx.* = .{ .rig = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .k = &suite.k, .dense = &suite.dp }, .t = try ex.codec.Trellis.init(3, .pmul1x_f16), .dense = kind, .name = try std.fmt.allocPrint(a, "cuda EXLR8 dense v4 case{d} {s}", .{ index, if (control) |gate| @tagName(gate) else "fused" }), .control = control };
                suite.made += 1;
                try list.append(a, ctx.kernel());
            }
        }
        return suite;
    }
    pub fn destroy(s: *Suite) void {
        for (s.contexts[0..s.made]) |*ctx| {
            s.a.free(ctx.name);
            ctx.deinit();
        }
        s.a.free(s.contexts);
        s.mod.unload();
        s.dense_mod.unload();
        const a = s.a;
        a.destroy(s);
    }
};
