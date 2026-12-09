//! Metal adapter: serial production encoding and the forward's existing family weighted reducer.
const std = @import("std");
const mtl = @import("metal");
const fam = @import("family").exlr8_contract;
const ex = @import("core").exlr8;
const common = @import("inkling2_exlr8.zig");
const H = common.H;
const I = common.I;
pub const Backend = struct {
    pub const Buffer = mtl.Buffer;
    pub const prefix = "metal";
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: [6]mtl.Pipeline,
    pool: mtl.objc.Pool = undefined,
    cb: mtl.CommandBuffer = undefined,
    e: mtl.ComputeEncoder = undefined,
    pub fn init(a: std.mem.Allocator, args: anytype) !Backend {
        var pipes: [6]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |p| p.deinit();
        const core = @import("kernel_sources").core_exlr8_projection;
        const src = @import("inkling2_metal");
        const texts = [_][]const u8{ core, core, core, src.exlr8, src.exlr8, src.experts };
        const names = [_][]const u8{ "tf_exlr8_rotate", "tf_exlr8_project_1", "tf_exlr8_combine", "tf_ink2_exlr8_jobs", "tf_ink2_exlr8_act", "tf_ink2_combine" };
        for (&pipes, texts, names) |*p, text, name| {
            const lib = try mtl.Library.fromSource(args.device, text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            p.* = try mtl.Pipeline.init(args.device, lib, name, false);
            made += 1;
        }
        return .{ .a = a, .device = args.device, .queue = args.queue, .pipes = pipes };
    }
    pub fn deinit(b: *Backend) void {
        for (b.pipes) |p| p.deinit();
    }
    pub fn alloc(b: *Backend, bytes: []const u8) !Buffer {
        const buf = try b.device.buffer(bytes.len, mtl.ResourceOptions.shared);
        @memcpy(buf.contents()[0..bytes.len], bytes);
        return buf;
    }
    pub fn free(_: *Backend, buf: Buffer) void {
        buf.deinit();
    }
    pub fn read(_: *Backend, buf: Buffer, off: usize, out: []u8) !void {
        @memcpy(out, buf.contents()[off..][0..out.len]);
    }
    pub fn write(_: *Backend, buf: Buffer, bytes: []const u8) !void {
        @memcpy(buf.contents()[0..bytes.len], bytes);
    }
    pub fn perBytes(rows: usize) usize {
        return rows * 8 * H * 2;
    }
    pub fn perPick(buf: Buffer, _: usize) Buffer {
        return buf;
    }
    pub fn begin(b: *Backend) !void {
        b.pool = mtl.objc.Pool.push();
        b.cb = b.queue.commandBuffer();
        b.e = b.cb.compute(.serial);
    }
    pub fn end(b: *Backend) !void {
        defer b.pool.pop();
        b.e.end();
        b.cb.commit();
        b.cb.wait();
        if (b.cb.failure() != null) return error.GpuFailed;
    }
    pub fn family(b: *Backend, p: anytype) !void {
        var layers = [_]fam.metal.Layer{.{ .weights = p.tables[0], .halves = p.tables[1], .signs = p.tables[2], .bases = p.tables[3], .descriptors = p.tables[4], .sign = 0 }};
        const x: fam.metal.Experts = .{ .gpa = b.a, .experts = 128, .layers = .{ .items = &layers, .capacity = 1, .pointer_stability = .{} }, .scratch = p.parts[0], .core = .{ b.pipes[0], b.pipes[1], b.pipes[2] }, .jobs_fn = b.pipes[3], .act_fn = b.pipes[4] };
        try b.begin();
        try x.run(b.e, 0, p.x, p.ids, p.rows, p.per[0]);
        try b.finish(p.per[0], p.ids, p.weights, p.out[0], p.rows);
        try b.end();
    }
    pub fn rotate(b: *Backend, in: Buffer, off: usize, out: Buffer, args: ex.job.Rotate, blocks: usize, slots: usize, scales: ?Buffer, t: [5]Buffer) !void {
        b.e.setPipeline(b.pipes[0]);
        b.e.setBuffer(in, off, 0);
        b.e.setBuffer(t[2], 0, 1);
        b.e.setBuffer(t[1], 0, 2);
        b.e.setValue(args, 3);
        b.e.setBuffer(out, 0, 4);
        b.e.setBuffer(scales orelse out, 0, 5);
        b.e.dispatchGroups(.{ .width = blocks, .height = args.rows, .depth = slots }, .{ .width = 32 });
    }
    pub fn project(b: *Backend, in: Buffer, out: Buffer, list: Buffer, count: usize, rows: ex.job.Rows, members: Buffer, t: [5]Buffer) !void {
        b.e.setPipeline(b.pipes[1]);
        for ([_]Buffer{ in, t[0], t[3], t[1], t[2], list }, 0..) |buf, i| b.e.setBuffer(buf, 0, i);
        b.e.setValue(rows, 6);
        b.e.setBuffer(out, 0, 7);
        b.e.setBuffer(members, 0, 8);
        b.e.dispatchGroups(.{ .width = count }, .{ .width = 256 });
    }
    pub fn activate(b: *Backend, gu: Buffer, act: Buffer, slots: usize) !void {
        b.e.setPipeline(b.pipes[4]);
        b.e.setBuffer(gu, 0, 0);
        b.e.setBuffer(gu, slots * I * 2, 1);
        b.e.setBuffer(act, 0, 2);
        b.e.setValue(@as(u32, @intCast(slots * I)), 3);
        b.e.dispatchThreads(.{ .width = slots * I }, .{ .width = 256 });
    }
    pub fn fan(b: *Backend, z: Buffer, w: Buffer, sv: Buffer, halves: Buffer, signs: Buffer, out: Buffer, off: usize, args: ex.job.Combine) !void {
        b.e.setPipeline(b.pipes[2]);
        for ([_]Buffer{ z, w, sv, halves, signs }, 0..) |buf, i| b.e.setBuffer(buf, 0, i);
        b.e.setValue(args, 5);
        b.e.setBuffer(out, off, 6);
        b.e.dispatchGroups(.{ .width = 18, .height = args.rows }, .{ .width = 32 });
    }
    pub fn finish(b: *Backend, per: Buffer, ids: Buffer, weights: Buffer, out: Buffer, rows: usize) !void {
        var pipes: fam.experts.Pipelines = .{ .entries = undefined };
        pipes.entries[@backingInt(fam.experts.Operation.combine)] = b.pipes[5];
        try fam.experts.combine(&pipes, b.e, .{ .buf = per }, .{ .buf = ids }, .{ .buf = weights }, .{ .buf = out }, .{ .rows = @intCast(rows), .k = I, .n = H, .format = .nvfp4 });
    }
};
pub const Suite = common.Suite(Backend);
