//! CUDA adapter: exercise the actual family call; references launch core kernels directly on host-selected jobs.
const std = @import("std");
const cuda = @import("cuda");
const fam = @import("family").exlr8_contract;
const ex = @import("core").exlr8;
const common = @import("inkling2_exlr8.zig");
const H = common.H;
const I = common.I;
pub const Backend = struct {
    pub const Buffer = cuda.DeviceBuffer;
    pub const prefix = "cuda";
    a: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    core_mod: cuda.Module,
    jobs_mod: cuda.Module,
    core: cuda.exlr8.Kernels,
    jobs_fn: cuda.Function,
    moe: fam.modelopt.Kernels,
    pub fn init(a: std.mem.Allocator, args: anytype) !Backend {
        var cm = try cuda.Module.load(args.d, cuda.kernels.exlr8);
        errdefer cm.unload();
        var jm = try cuda.Module.load(args.d, cuda.kernels.inkling2_exlr8);
        errdefer jm.unload();
        var moe = try fam.modelopt.Kernels.load(args.d, 1);
        errdefer moe.unload();
        return .{ .a = a, .d = args.d, .s = args.s, .core_mod = cm, .jobs_mod = jm, .core = try cuda.exlr8.Kernels.resolve(cm), .jobs_fn = try jm.function("tf_ink2_exlr8_jobs"), .moe = moe };
    }
    pub fn deinit(b: *Backend) void {
        b.moe.unload();
        b.jobs_mod.unload();
        b.core_mod.unload();
    }
    pub fn alloc(b: *Backend, bytes: []const u8) !Buffer {
        return Buffer.fromHost(b.d, bytes);
    }
    pub fn free(_: *Backend, buf: Buffer) void {
        var v = buf;
        v.free();
    }
    pub fn read(_: *Backend, buf: Buffer, off: usize, out: []u8) !void {
        try buf.download(off, out);
    }
    pub fn write(_: *Backend, buf: Buffer, bytes: []const u8) !void {
        try buf.upload(0, bytes);
    }
    pub fn perBytes(rows: usize) usize {
        return fam.modelopt.layout(0, rows, 8, H, I).bytes;
    }
    pub fn perPick(buf: Buffer, rows: usize) Buffer {
        var v = buf;
        v.ptr = fam.modelopt.layout(buf.ptr, rows, 8, H, I).down;
        v.len = rows * 8 * H * 2;
        v.borrowed = true;
        return v;
    }
    pub fn begin(_: *Backend) !void {}
    pub fn end(b: *Backend) !void {
        try b.s.synchronize();
    }
    pub fn family(b: *Backend, p: anytype) !void {
        var layers = [_]fam.cuda.Layer{.{ .weights = p.tables[0], .halves = p.tables[1], .signs = p.tables[2], .bases = p.tables[3], .descriptors = p.tables[4], .sign = 0 }};
        const x: fam.cuda.Experts = .{ .gpa = b.a, .experts = 128, .layers = .{ .items = &layers, .capacity = 1, .pointer_stability = .{} }, .scratch = p.parts[0], .core = b.core, .jobs_fn = b.jobs_fn };
        try x.run(&b.moe, b.s, 0, .{ .gate = 4, .up = 25 }, p.x.ptr, p.ids.ptr, p.weights.ptr, p.rows, p.out[0].ptr, p.per[0].ptr);
        try b.end();
    }
    pub fn rotate(b: *Backend, in: Buffer, off: usize, out: Buffer, args: ex.job.Rotate, blocks: usize, slots: usize, scales: ?Buffer, t: [5]Buffer) !void {
        try b.core.rotate(b.s, in.ptr + off, t[2].ptr, t[1].ptr, out.ptr, if (scales) |s| s.ptr else 0, args, blocks, slots);
    }
    pub fn project(b: *Backend, in: Buffer, out: Buffer, list: Buffer, count: usize, rows: ex.job.Rows, members: Buffer, t: [5]Buffer) !void {
        try b.core.project(b.s, in.ptr, t[0].ptr, t[3].ptr, t[1].ptr, t[2].ptr, list.ptr, count, rows, out.ptr, members.ptr, 1);
    }
    pub fn activate(b: *Backend, gu: Buffer, act: Buffer, slots: usize) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ gu.ptr, gu.ptr + slots * I * 2, act.ptr }) |v| args.add(v);
        args.add(@as(i32, @intCast(slots * I)));
        args.add(@as(f32, 4));
        args.add(@as(f32, 25));
        try cuda.launch.launch(b.moe.act, .{ .grid = .{ .x = @intCast((slots * I + 255) / 256), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, b.s, &args);
    }
    pub fn fan(b: *Backend, z: Buffer, w: Buffer, sv: Buffer, halves: Buffer, signs: Buffer, out: Buffer, off: usize, args: ex.job.Combine) !void {
        try b.core.combine(b.s, z.ptr, w.ptr, sv.ptr, halves.ptr, signs.ptr, args, 18, out.ptr + off);
    }
    pub fn finish(b: *Backend, per: Buffer, ids: Buffer, weights: Buffer, out: Buffer, rows: usize) !void {
        try fam.modelopt.combine(&b.moe, b.s, ids.ptr, weights.ptr, per.ptr, out.ptr, rows, H, 8, 128);
    }
};
pub const Suite = common.Suite(Backend);
