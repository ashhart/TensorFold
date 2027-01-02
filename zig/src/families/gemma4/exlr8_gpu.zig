//! EXLR8 trellis, original BF16 projections and FP32 row-table inputs for Gemma's existing Metal graph.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const xp = core.exlr8_projection;
const bf = core.sensenova_loop.linear_gpu;
const state = @import("state.zig");
pub const Weight = @import("exlr8_types.zig").Weight;
pub const Lookup = @import("exlr8_types.zig").Lookup;
pub const Runtime = struct {
    xp: xp.Pipelines,
    plain: bf.LinearGpu,
    pipes: [3]mtl.Pipeline,
    buffers: [7]mtl.Buffer,
    prompt: ?*state.Scratch = null,
    follow: ?mtl.ResidencySet.Follow = null,
    pub fn init(a: std.mem.Allocator, device: mtl.Device) !*Runtime {
        const r = try a.create(Runtime);
        errdefer a.destroy(r);
        var p = try xp.Pipelines.load(device);
        errdefer p.deinit();
        const lib = try mtl.Library.fromSource(device, @import("kernel_sources").gemma4_exlr8, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [3]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (&pipes, [_][]const u8{ "tf_gemma4_exlr8_lookup", "tf_gemma4_ple_exlr8", "tf_gemma4_exlr8_geglu" }) |*pipe, name| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        var buffers: [7]mtl.Buffer = undefined;
        var held: usize = 0;
        errdefer for (buffers[0..held]) |buf| buf.deinit();
        for (&buffers, [_]usize{ 512 * 10752 * 4, 128 * 10752 * 2, 128 * 10752 * 2, 128 * 10752 * 4, 128 * 256 * 2, 128 * 256 * 2, 4 }) |*buf, bytes| {
            buf.* = try device.buffer(bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            held += 1;
        }
        @memset(buffers[6].slice(u16, 2), 0x3f80);
        r.* = .{ .xp = p, .plain = bf.LinearGpu.init(a, device), .pipes = pipes, .buffers = buffers };
        return r;
    }
    pub fn setResident(r: *Runtime, next: ?mtl.ResidencySet.Follow) void {
        for (r.buffers) |buf| {
            if (r.follow) |f| mtl.resident.fields.one(buf, f, false);
            if (next) |f| mtl.resident.fields.one(buf, f, true);
        }
        if (r.prompt) |p| {
            if (r.follow) |f| mtl.resident.fields.apply(p, f, false);
            if (next) |f| mtl.resident.fields.apply(p, f, true);
        }
        r.follow = next;
    }
    pub fn deinit(r: *Runtime, a: std.mem.Allocator) void {
        r.setResident(null);
        if (r.prompt) |p| {
            p.deinit();
            a.destroy(p);
        }
        for (r.buffers) |buf| buf.deinit();
        for (r.pipes) |p| p.deinit();
        r.xp.deinit();
        r.plain.deinit();
        a.destroy(r);
    }
    pub fn promptScratch(r: *Runtime, a: std.mem.Allocator, device: mtl.Device, geo: @import("config.zig").Geometry, capacity: usize) !*state.Scratch {
        if (r.prompt == null) {
            const p = try a.create(state.Scratch);
            errdefer a.destroy(p);
            p.* = try state.Scratch.init(device, geo, capacity);
            if (r.follow) |f| mtl.resident.fields.apply(p, f, true);
            r.prompt = p;
        }
        return r.prompt.?;
    }
    pub fn encode(r: *Runtime, e: mtl.ComputeEncoder, w: Weight, x: xp.Ref, y: xp.Ref, rows: usize, stride: usize) !void {
        const chunk: usize = switch (w) {
            .bf16 => 16,
            .trellis => |m| blk: {
                const fit = @max(@as(usize, 1), r.buffers[0].length() / (@as(usize, m.layout.in) * 4));
                break :blk if (fit >= 16) fit & ~@as(usize, 15) else fit;
            },
        };
        var at: usize = 0;
        while (at < rows) : (at += chunk) {
            const take = @min(rows - at, chunk);
            switch (w) {
                .bf16 => |m| try r.plain.encodeBf16(e, .{ .buf = m.buf, .off = m.off, .n = m.n, .k = m.k }, .{ .buf = x.buf, .off = x.off + at * m.k * 2 }, .{ .buf = y.buf, .off = y.off + at * stride * 2 }, @intCast(take), @intCast(stride), false, 1),
                .trellis => |m| {
                    const t = m.layout;
                    try xp.encodeRotate(&r.xp, e, .{ .buf = x.buf, .off = x.off + at * t.in * 2 }, m.tables.signs, m.tables.halves, .{ .buf = r.buffers[0] }, .{ .rows = @intCast(take), .x_stride = t.in, .r_stride = t.in, .sign = t.sign, .scale = t.scale }, t.in / 128, 1, null);
                    e.barrier();
                    try xp.encodeProject(&r.xp, e, .{ .buf = r.buffers[0] }, m.tables, .{ .buf = y.buf, .off = y.off + at * stride * 2 }, take, t.in, stride, false, null);
                    e.barrier();
                },
            }
        }
    }
    pub fn inputs(r: *Runtime, e: mtl.ComputeEncoder, w: @import("weights.zig").ModelInput, ids: mtl.Buffer, h: mtl.Buffer, rows: usize) !void {
        const table = w.table orelse return error.BadGemmaWeight;
        try r.encode(e, try w.project.exlr8(), .{ .buf = h }, .{ .buf = r.buffers[2] }, rows, 10752);
        e.setPipeline(r.pipes[0]);
        e.setBuffer(ids, 0, 0);
        e.setBuffer(table.weights, 0, 1);
        e.setValue(table.job, 2);
        e.setBuffer(r.buffers[3], 0, 3);
        e.setValue(@as(u32, @intCast(rows)), 4);
        e.dispatchThreads(.{ .width = rows * 10752 }, .{ .width = 256 });
        e.barrier();
        e.setPipeline(r.pipes[1]);
        e.setBuffer(r.buffers[2], 0, 0);
        e.setBuffer(r.buffers[3], 0, 1);
        e.setBuffer(w.norm.buf, w.norm.off, 2);
        e.setBuffer(r.buffers[1], 0, 3);
        e.setValue(@as(u32, 42), 4);
        const li = @import("layer_input.zig");
        e.setValue([4]f32{ li.scalar(1.0 / @sqrt(@as(f64, 2560))), li.scalar(16), li.scalar(std.math.sqrt1_2), @import("config.zig").eps }, 5);
        e.dispatchGroups(.{ .width = rows, .height = 42 }, .{ .width = 64 });
        e.barrier();
    }
    pub fn block(r: *Runtime, e: mtl.ComputeEncoder, w: @import("weights.zig").LayerInput, layer: usize, h: mtl.Buffer, y: mtl.Buffer, rows: usize) !void {
        try r.encode(e, try w.gate.exlr8(), .{ .buf = h }, .{ .buf = r.buffers[4] }, rows, 256);
        e.setPipeline(r.pipes[2]);
        e.setBuffer(r.buffers[4], 0, 0);
        e.setBuffer(r.buffers[1], 0, 1);
        e.setBuffer(r.buffers[5], 0, 2);
        e.setValue(@as(u32, @intCast(layer)), 3);
        e.dispatchThreads(.{ .width = 256, .height = rows }, .{ .width = 256 });
        e.barrier();
        try r.encode(e, try w.project.exlr8(), .{ .buf = r.buffers[5] }, .{ .buf = y }, rows, 2560);
    }
};
