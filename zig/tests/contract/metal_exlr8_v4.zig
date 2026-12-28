//! Fused EXLR8 v4 in the Metal contract runner; guarded references retain their offsets in every table binding.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const ex = tf.exlr8;
const op = tf.exlr8_projection;
const dense = tf.exlr8_dense_gpu;
const prompt = tf.exlr8_prompt;
const contract = @import("contract");
const g = contract.gates;
const cases = ex.qualification;
const rig_ = @import("rig.zig");
const Backend = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    p: *const op.Pipelines,
    dp: *const dense.Pipelines,
    pp: *const prompt.Pipelines,
    is_prompt: bool = false,
    is_dense: bool = false,
    groups: rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    bases: rig_.Ref = undefined,
    scales: rig_.Ref = undefined,
    jobs: rig_.Ref = undefined,
    x: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    stride: usize = 0,
    pub fn prepare(b: *Backend, d: cases.Data, rows: usize, control: ?g.Gate) !void {
        b.w = try b.rig.input(d.bytes);
        b.is_dense = d.dense_job != null;
        if (d.dense_job) |original| {
            var job = original;
            job.w += b.w.off;
            job.s += b.w.off;
            if (control == .sums) job.s = job.w;
            var jobs: [2]ex.job.DenseJob = .{ job, job };
            jobs[1].y_col = 1;
            b.jobs = try b.rig.input(std.mem.sliceAsBytes(&jobs));
            const first: u32 = @intCast(b.jobs.off / @sizeOf(ex.job.DenseJob));
            const groups = [_][2]u32{ .{ first, 0 }, .{ first, 1 }, .{ first, 2 }, .{ first, 3 }, .{ first + 1, 0 }, .{ first + 1, 1 }, .{ first + 1, 2 }, .{ first + 1, 3 } };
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
        const offsets = try b.a.dupe(u64, d.bases);
        defer b.a.free(offsets);
        for (offsets) |*base| base.* += b.w.off;
        b.bases = try b.rig.input(std.mem.sliceAsBytes(offsets));
        b.scales = try b.rig.input(std.mem.sliceAsBytes(d.scales));
        var job = d.job();
        job.base = @intCast(b.bases.off / 8);
        job.in_scale = @intCast(b.scales.off / 2);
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
            const groups_off = b.groups.off + (if (control == .repeat) calls % 2 * 32 else 0);
            const pass = b.rig.begin();
            if (b.is_prompt) try prompt.encodeDense(b.pp, pass.e, .{ .buf = b.x.buf, .off = b.x.off }, .{ .weights = b.w.buf, .jobs = b.jobs.buf, .groups = b.groups.buf, .groups_off = groups_off, .count = 4 }, .{ .buf = b.y.buf, .off = b.y.off }, count, b.stride, 128, true) else try dense.encodeProject(b.dp, pass.e, .{ .buf = b.x.buf, .off = b.x.off }, .{ .weights = b.w.buf, .jobs = b.jobs.buf, .groups = b.groups.buf, .groups_off = groups_off, .count = 4 }, .{ .buf = b.y.buf, .off = b.y.off }, count, b.stride, 128, true);
            try b.rig.finish(pass);
            return;
        }
        const jobs_off = b.jobs.off + (if (control == .repeat) calls % 2 * @sizeOf(ex.job.Job) else 0);
        const pass = b.rig.begin();
        if (b.is_prompt) try prompt.encode(b.pp, pass.e, .{ .buf = b.x.buf, .off = b.x.off }, .{ .weights = b.w.buf, .bases = b.bases.buf, .halves = b.scales.buf, .signs = b.scales.buf, .jobs = b.jobs.buf, .jobs_off = jobs_off, .count = 1 }, .{ .buf = b.y.buf, .off = b.y.off }, count, b.stride, 128, true, null) else try op.encodeProject(b.p, pass.e, .{ .buf = b.x.buf, .off = b.x.off }, .{ .weights = b.w.buf, .bases = b.bases.buf, .halves = b.scales.buf, .signs = b.scales.buf, .jobs = b.jobs.buf, .jobs_off = jobs_off, .count = 1 }, .{ .buf = b.y.buf, .off = b.y.off }, count, b.stride, 128, true, null);
        try b.rig.finish(pass);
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
const exact = @import("exlr8_split_exact.zig");
pub const exact_name = exact.name;

pub const Suite = struct {
    a: std.mem.Allocator,
    pipelines: op.Pipelines,
    dp: dense.Pipelines,
    pp: prompt.Pipelines,
    contexts: []Context,
    made: usize = 0,
    pub fn checkSplit(suite: *const Suite, device: mtl.Device, queue: mtl.Queue) !void {
        var rig: rig_.Rig = .{ .a = suite.a, .device = device, .queue = queue };
        defer rig.deinit();
        try exact.check(ex, op, &rig, &suite.pipelines);
    }

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, list: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const suite = try a.create(Suite);
        errdefer a.destroy(suite);
        var p = try op.Pipelines.load(device);
        errdefer p.deinit();
        var dp = try dense.Pipelines.load(device);
        errdefer dp.deinit();
        var pp = try prompt.Pipelines.load(a, device);
        errdefer pp.deinit();
        const contexts = try a.alloc(Context, 171);
        errdefer a.free(contexts);
        suite.* = .{ .a = a, .pipelines = p, .dp = dp, .pp = pp, .contexts = contexts };
        errdefer for (contexts[0..suite.made]) |*ctx| {
            a.free(ctx.name);
            ctx.deinit();
        };
        inline for (std.meta.tags(ex.codec.Trellis.Book)) |book| for (1..13) |halves| {
            const t = ex.codec.Trellis.init(@intCast(halves), book) catch continue;
            for ([_]?g.Gate{ null, .nonfinite, .repeat, .shapes, .sums }) |control| {
                if (control != null and (book != .mul1 or halves != 8)) continue;
                const name = try std.fmt.allocPrint(a, "metal EXLR8 v4 {s} h{d} {s}", .{ book.name(), halves, if (control) |gate| @tagName(gate) else "fused" });

                const ctx = &contexts[suite.made];
                ctx.* = .{ .rig = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .p = &suite.pipelines, .dp = &suite.dp, .pp = &suite.pp }, .t = t, .name = name, .control = control };
                suite.made += 1;
                if (only == null or std.mem.indexOf(u8, ctx.name, only.?) != null) try list.append(a, ctx.kernel());
            }
        };
        for (ex.qualification.dense_cases, 0..) |kind, index| {
            for ([_]?g.Gate{ null, .nonfinite, .repeat, .shapes, .sums }) |control| {
                if (control != null and index != 1) continue;
                const name = try std.fmt.allocPrint(a, "metal EXLR8 dense v4 case{d} {s}", .{ index, if (control) |gate| @tagName(gate) else "fused" });

                const ctx = &contexts[suite.made];
                ctx.* = .{ .rig = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .p = &suite.pipelines, .dp = &suite.dp, .pp = &suite.pp }, .t = try ex.codec.Trellis.init(3, .pmul1x_f16), .dense = kind, .name = name, .control = control };
                suite.made += 1;
                if (only == null or std.mem.indexOf(u8, ctx.name, only.?) != null) try list.append(a, ctx.kernel());
            }
        }
        const lane_count = suite.made;
        for (contexts[0..lane_count]) |source| {
            if (source.dense == null and source.t.gpuTag() & 65536 == 0) continue;
            const name = try std.fmt.allocPrint(a, "{s} prompt", .{source.name});

            const ctx = &contexts[suite.made];
            ctx.* = source;
            ctx.name = name;
            ctx.max_rows = 32;
            ctx.rig.is_prompt = true;
            suite.made += 1;
            if (only == null or std.mem.indexOf(u8, ctx.name, only.?) != null) try list.append(a, ctx.kernel());
        }
        return suite;
    }
    pub fn destroy(s: *Suite) void {
        for (s.contexts[0..s.made]) |*ctx| {
            s.a.free(ctx.name);
            ctx.deinit();
        }
        s.a.free(s.contexts);
        s.pipelines.deinit();
        s.dp.deinit();
        s.pp.deinit();
        const a = s.a;
        a.destroy(s);
    }
};
