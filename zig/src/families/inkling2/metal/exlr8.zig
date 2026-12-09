//! Inkling 2 Mini's EXLR8 routed experts on Metal: the core's rotate, project and combine over jobs picked on the GPU.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_metal");
const ks = @import("kernel_sources");
const ex = @import("core").exlr8;
const jobs = @import("../exlr8_jobs.zig");
const bind = @import("../exlr8_bind.zig");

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
const fields = .{ "weights", "halves", "signs", "bases", "descriptors" };

/// One physical layer's packed units (exlr8_jobs.Layer), read by every loop visit of that layer.
pub const Layer = struct { weights: mtl.Buffer, halves: mtl.Buffer, signs: mtl.Buffer, bases: mtl.Buffer, descriptors: mtl.Buffer, sign: u32 };

pub const Experts = struct {
    gpa: std.mem.Allocator,
    layers: std.ArrayList(Layer) = .empty,
    scratch: [sizes.len]mtl.Buffer = undefined,
    made: usize = 0,
    /// The core's tf_exlr8_rotate, tf_exlr8_project_1 and tf_exlr8_combine, bound as #6625's Metal experts bind them.
    core: [3]?mtl.Pipeline = @splat(null),
    jobs_fn: ?mtl.Pipeline = null,
    act_fn: ?mtl.Pipeline = null,
    experts: u32,
    bytes: usize = 0,

    /// Every physical layer of `b` packed and copied to shared buffers; the bound files may close once this returns.
    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, b: *const bind.Bound, experts: usize) !*Experts {
        const x = try gpa.create(Experts);
        x.* = .{ .gpa = gpa, .experts = @intCast(experts) };
        errdefer x.deinit();
        {
            const lib = try mtl.Library.fromSource(device, ks.core_exlr8_projection, mtl.CompileOptions.mlx());
            defer lib.deinit();
            for (&x.core, [_][]const u8{ "tf_exlr8_rotate", "tf_exlr8_project_1", "tf_exlr8_combine" }) |*p, name| {
                p.* = try mtl.Pipeline.init(device, lib, name, false);
                if (p.*.?.simdWidth() != 32) return error.UnsupportedExlr8Pipeline;
            }
            if (x.core[1].?.maxThreads() < 256) return error.UnsupportedExlr8Pipeline;
        }
        {
            const lib = try mtl.Library.fromSource(device, src.exlr8, mtl.CompileOptions.mlx());
            defer lib.deinit();
            x.jobs_fn = try mtl.Pipeline.init(device, lib, "tf_ink2_exlr8_jobs", false);
            x.act_fn = try mtl.Pipeline.init(device, lib, "tf_ink2_exlr8_act", false);
            if (x.jobs_fn.?.maxThreads() < 32 or x.act_fn.?.maxThreads() < 256) return error.Inkling2Threads;
        }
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
            errdefer inline for (fields, 0..) |f, i| if (i < made) @field(out, f).deinit();
            inline for (fields, parts) |f, bytes| {
                @field(out, f) = try copy(device, bytes);
                made += 1;
                x.bytes += bytes.len;
            }
            x.layers.appendAssumeCapacity(out);
        }
        for (sizes, 0..) |n, i| {
            x.scratch[i] = try device.buffer(n, mtl.ResourceOptions.shared);
            x.made += 1;
            x.bytes += n;
        }
        @memset(std.mem.bytesAsSlice(f32, x.scratch[@backingInt(Part.ones)].contents()[0 .. N * 4]), 1);
        return x;
    }

    pub fn deinit(x: *Experts) void {
        for (x.layers.items) |*l| inline for (fields) |f| @field(l, f).deinit();
        x.layers.deinit(x.gpa);
        for (x.scratch[0..x.made]) |b| b.deinit();
        if (x.act_fn) |p| p.deinit();
        if (x.jobs_fn) |p| p.deinit();
        for (x.core) |c| if (c) |p| p.deinit();
        x.gpa.destroy(x);
    }

    fn buf(x: *const Experts, p: Part) mtl.Buffer {
        return x.scratch[@backingInt(p)];
    }

    /// Layer `layer`'s experts on bf16 `input`: each pick's bf16 row at `down` (row * 8 + slot), for experts.combine.
    pub fn run(x: *const Experts, e: mtl.ComputeEncoder, layer: usize, input: mtl.Buffer, picks: mtl.Buffer, rows: usize, down: mtl.Buffer) !void {
        if (layer >= x.layers.items.len or rows == 0) return error.Inkling2Exlr8Rows;
        const l = &x.layers.items[layer];
        var start: usize = 0;
        while (start < rows) {
            const n: usize = @min(W, rows - start);
            const slots: u32 = @intCast(n * T);
            e.setPipeline(x.jobs_fn.?);
            e.setBuffer(l.descriptors, 0, 0);
            e.setBuffer(picks, start * T * 4, 1);
            e.setValue(x.experts, 2);
            inline for (.{ Part.gu_jobs, Part.down_jobs, Part.members, Part.suh, Part.sv }, 3..) |p, i| e.setBuffer(x.buf(p), 0, i);
            e.setValue(slots, 8);
            e.dispatchThreads(.{ .width = slots }, .{ .width = 32 });
            x.rotate(e, l, input, start * H * 2, x.buf(.rows), .{ .rows = @intCast(n), .x_stride = H, .r_stride = H, .sign = l.sign }, B, 1, null);
            e.barrier();
            x.project(e, l, x.buf(.rows), x.buf(.gu_jobs), slots * 2 * U, .{ .rows = 1, .x_stride = H, .y_stride = I, .y_f32 = 0 }, x.buf(.gu));
            e.barrier();
            e.setPipeline(x.act_fn.?);
            e.setBuffer(x.buf(.gu), 0, 0);
            e.setBuffer(x.buf(.gu), @as(usize, slots) * I * 2, 1);
            e.setBuffer(x.buf(.act), 0, 2);
            e.setValue(@as(u32, slots * I), 3);
            e.dispatchThreads(.{ .width = @as(usize, slots) * I }, .{ .width = 256 });
            e.barrier();
            const slot_rotate: ex.job.Rotate = .{ .rows = @intCast(n), .x_stride = T * I, .r_stride = T * I, .slot_cols = I, .scales = 1, .row_slots = T };
            x.rotate(e, l, x.buf(.act), 0, x.buf(.slots), slot_rotate, U, T, x.buf(.suh));
            e.barrier();
            x.project(e, l, x.buf(.slots), x.buf(.down_jobs), slots * B, .{ .rows = 1, .x_stride = I, .y_stride = H, .y_f32 = 1 }, x.buf(.down));
            e.barrier();
            const fan: ex.job.Combine = .{ .rows = slots, .slots = 1, .z_stride = H, .y_stride = H, .z_slot = H, .sign = l.sign + H, .per_row = 1 };
            e.setPipeline(x.core[2].?);
            inline for (.{ x.buf(.down), x.buf(.ones), x.buf(.sv), l.halves, l.signs }, 0..) |v, i| e.setBuffer(v, 0, i);
            e.setValue(fan, 5);
            e.setBuffer(down, start * T * H * 2, 6);
            e.dispatchGroups(.{ .width = B, .height = slots }, .{ .width = 32 });
            start += n;
            if (start < rows) e.barrier();
        }
    }

    /// The core's rotate: one simdgroup per (row, 128-block, slot), each slot's scale offset in `scales` when set.
    fn rotate(x: *const Experts, e: mtl.ComputeEncoder, l: *const Layer, in: mtl.Buffer, off: usize, r: mtl.Buffer, a: ex.job.Rotate, blocks: usize, slots: usize, scales: ?mtl.Buffer) void {
        e.setPipeline(x.core[0].?);
        e.setBuffer(in, off, 0);
        e.setBuffer(l.signs, 0, 1);
        e.setBuffer(l.halves, 0, 2);
        e.setValue(a, 3);
        e.setBuffer(r, 0, 4);
        e.setBuffer(scales orelse r, 0, 5);
        e.dispatchGroups(.{ .width = blocks, .height = a.rows, .depth = slots }, .{ .width = 32 });
    }

    /// The core's one-row projection: a threadgroup a job, each job's row from `members`.
    fn project(x: *const Experts, e: mtl.ComputeEncoder, l: *const Layer, in: mtl.Buffer, list: mtl.Buffer, count: usize, rows: ex.job.Rows, y: mtl.Buffer) void {
        e.setPipeline(x.core[1].?);
        e.setBuffer(in, 0, 0);
        inline for (.{ l.weights, l.bases, l.halves, l.signs, list }, 1..) |v, i| e.setBuffer(v, 0, i);
        e.setValue(rows, 6);
        e.setBuffer(y, 0, 7);
        e.setBuffer(x.buf(.members), 0, 8);
        e.dispatchGroups(.{ .width = count }, .{ .width = 256 });
    }
};

fn copy(device: mtl.Device, bytes: []const u8) !mtl.Buffer {
    const b = try device.buffer(@max(bytes.len, 256), mtl.ResourceOptions.shared);
    @memcpy(b.contents()[0..bytes.len], bytes);
    return b;
}
