//! Inkling 2 Mini's EXLR8 routed experts on CUDA: the core's rotate, project and combine over jobs picked on the GPU.
const std = @import("std");
const cuda = @import("cuda");
const ex = @import("core").exlr8;
const jobs = @import("exlr8_jobs.zig");
const bind = @import("exlr8_bind.zig");
const modelopt = @import("modelopt.zig");
const Caps = @import("experts.zig").Caps;

const H = jobs.hidden;
const I = jobs.intermediate;
const U = jobs.units;
const B = jobs.blocks;
const T = jobs.top;
const W = jobs.window;
const N = W * T;
const job_bytes = @sizeOf(jobs.Job);

/// A window's scratch: rotated rows, gate then up, activations, their slot rotation, down sums, jobs, members, offsets.
const Part = enum { rows, gu, act, slots, down, gu_jobs, down_jobs, members, suh, sv, ones };
const sizes = [_]usize{ W * H * 4, 2 * N * I * 2, N * I * 2, N * I * 4, N * H * 4, N * 2 * U * job_bytes, N * B * job_bytes, 2 * N * 4, N * 4, N * 4, N * 4 };

/// One physical layer's packed units on the device (exlr8_jobs.Layer), read by every loop visit of that layer.
pub const Layer = struct { weights: cuda.DeviceBuffer, halves: cuda.DeviceBuffer, signs: cuda.DeviceBuffer, bases: cuda.DeviceBuffer, descriptors: cuda.DeviceBuffer, sign: u32 };

pub const Experts = struct {
    gpa: std.mem.Allocator,
    layers: std.ArrayList(Layer) = .empty,
    scratch: [sizes.len]cuda.DeviceBuffer = undefined,
    made: usize = 0,
    core_mod: ?cuda.Module = null,
    jobs_mod: ?cuda.Module = null,
    core: cuda.exlr8.Kernels = undefined,
    jobs_fn: cuda.Function = undefined,
    experts: u32,
    bytes: usize = 0,

    /// Every physical layer of `b` packed and uploaded; the bound files may close once this returns.
    pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, b: *const bind.Bound, experts: usize) !*Experts {
        const x = try gpa.create(Experts);
        x.* = .{ .gpa = gpa, .experts = @intCast(experts) };
        errdefer x.deinit();
        x.core_mod = try cuda.Module.load(d, cuda.kernels.exlr8);
        x.core = try cuda.exlr8.Kernels.resolve(x.core_mod.?);
        x.jobs_mod = try cuda.Module.load(d, cuda.kernels.inkling2_exlr8);
        x.jobs_fn = try x.jobs_mod.?.function("tf_ink2_exlr8_jobs");
        try x.layers.ensureTotalCapacity(gpa, b.layers.len);
        for (b.layers, 0..) |*layer, li| {
            var p = jobs.Layer.init(gpa, jobs.Bound{ .layer = layer, .document = b.widths.document }, experts) catch |e| {
                std.log.err("inkling2_loop EXLR8 experts/exlr8-layer-{d:0>3}: {s} (one down combine needs an expert's units at one width and block scale)", .{ li, @errorName(e) });
                return e;
            };
            defer p.deinit(gpa);
            var out: Layer = undefined;
            out.sign = p.sign;
            const parts = [_][]const u8{ p.pack.bytes.items, std.mem.sliceAsBytes(p.pack.halves.items), std.mem.sliceAsBytes(p.pack.signs.items), std.mem.sliceAsBytes(p.pack.bases.items), std.mem.sliceAsBytes(p.descriptors) };
            var made: usize = 0;
            errdefer inline for (.{ "weights", "halves", "signs", "bases", "descriptors" }, 0..) |f, i| if (i < made) @field(out, f).free();
            inline for (.{ "weights", "halves", "signs", "bases", "descriptors" }, parts) |f, bytes| {
                @field(out, f) = try upload(d, bytes);
                made += 1;
                x.bytes += bytes.len;
            }
            x.layers.appendAssumeCapacity(out);
        }
        for (sizes, 0..) |n, i| {
            x.scratch[i] = try cuda.DeviceBuffer.alloc(d, n);
            x.made += 1;
            x.bytes += n;
        }
        const ones: [N]f32 = @splat(1);
        try x.scratch[@backingInt(Part.ones)].upload(0, std.mem.asBytes(&ones));
        return x;
    }

    pub fn deinit(x: *Experts) void {
        for (x.layers.items) |*l| inline for (.{ "weights", "halves", "signs", "bases", "descriptors" }) |f| @field(l, f).free();
        x.layers.deinit(x.gpa);
        for (x.scratch[0..x.made]) |*b| b.free();
        if (x.jobs_mod) |*m| m.unload();
        if (x.core_mod) |*m| m.unload();
        x.gpa.destroy(x);
    }

    fn at(x: *const Experts, p: Part) u64 {
        return x.scratch[@backingInt(p)].ptr;
    }

    /// Layer `layer`'s experts on bf16 `input`: each pick's output in modelopt's layout, then modelopt.combine.
    pub fn run(x: *const Experts, moe: *const modelopt.Kernels, s: cuda.Stream, layer: usize, caps: Caps, input: u64, pick: u64, weights: u64, rows: usize, out: u64, scratch: u64) !void {
        if (layer >= x.layers.items.len or rows == 0) return error.Inkling2Exlr8Rows;
        const l = &x.layers.items[layer];
        const per_pick = modelopt.layout(scratch, rows, T, H, I).down;
        var start: usize = 0;
        while (start < rows) {
            const n: usize = @min(W, rows - start);
            const slots = n * T;
            var a: cuda.Args = .{};
            a.add(l.descriptors.ptr);
            a.add(pick + start * T * 4);
            a.add(x.experts);
            for ([_]Part{ .gu_jobs, .down_jobs, .members, .suh, .sv }) |p| a.add(x.at(p));
            a.add(@as(u32, @intCast(slots)));
            try cuda.launch.launch(x.jobs_fn, .{ .grid = .{ .x = @intCast((slots + 31) / 32), .y = 1, .z = 1 }, .block = .{ .x = 32 } }, s, &a);
            try x.core.rotate(s, input + start * H * 2, l.signs.ptr, l.halves.ptr, x.at(.rows), 0, ex.job.Rotate{ .rows = @intCast(n), .x_stride = H, .r_stride = H, .sign = l.sign }, B, 1);
            try x.core.project(s, x.at(.rows), l.weights.ptr, l.bases.ptr, l.halves.ptr, l.signs.ptr, x.at(.gu_jobs), slots * 2 * U, ex.job.Rows{ .rows = 1, .x_stride = H, .y_stride = I, .y_f32 = 0 }, x.at(.gu), x.at(.members), 1);
            var aa: cuda.Args = .{};
            for ([_]u64{ x.at(.gu), x.at(.gu) + slots * I * 2, x.at(.act) }) |v| aa.add(v);
            aa.add(@as(i32, @intCast(slots * I)));
            aa.add(caps.gate);
            aa.add(caps.up);
            try cuda.launch.launch(moe.act, .{ .grid = .{ .x = @intCast((slots * I + 255) / 256), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &aa);
            const slot_rotate: ex.job.Rotate = .{ .rows = @intCast(n), .x_stride = T * I, .r_stride = T * I, .slot_cols = I, .scales = 1, .row_slots = T };
            try x.core.rotate(s, x.at(.act), l.signs.ptr, l.halves.ptr, x.at(.slots), x.at(.suh), slot_rotate, U, T);
            try x.core.project(s, x.at(.slots), l.weights.ptr, l.bases.ptr, l.halves.ptr, l.signs.ptr, x.at(.down_jobs), slots * B, ex.job.Rows{ .rows = 1, .x_stride = I, .y_stride = H, .y_f32 = 1 }, x.at(.down), x.at(.members), 1);
            const fan: ex.job.Combine = .{ .rows = @intCast(slots), .slots = 1, .z_stride = H, .y_stride = H, .z_slot = H, .sign = l.sign + H, .per_row = 1 };
            try x.core.combine(s, x.at(.down), x.at(.ones), x.at(.sv), l.halves.ptr, l.signs.ptr, fan, B, per_pick + start * T * H * 2);
            start += n;
        }
        try modelopt.combine(moe, s, pick, weights, per_pick, out, rows, H, T, x.experts);
    }
};

fn upload(d: *const cuda.Driver, bytes: []const u8) !cuda.DeviceBuffer {
    var b = try cuda.DeviceBuffer.alloc(d, @max(bytes.len, 256));
    errdefer b.free();
    try b.upload(0, bytes);
    return b;
}

test "Inkling 2 EXLR8 CUDA: a window's scratch holds 16 rows' 128 picks, and every part fits the core's arguments" {
    try std.testing.expectEqual(@as(usize, 128), N);
    try std.testing.expectEqual(@as(usize, 16), ex.job.max_rows);
    try std.testing.expect(2 * N * I <= std.math.maxInt(u32) and N * H <= std.math.maxInt(u32));
    try std.testing.expectEqual(@as(usize, N * 2 * U * 48), sizes[@backingInt(Part.gu_jobs)]);
    try std.testing.expectEqual(@as(usize, N * 18 * 48), sizes[@backingInt(Part.down_jobs)]);
}
