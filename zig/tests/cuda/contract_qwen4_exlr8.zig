//! The real CUDA selector image, with guarded whole-batch outputs and the serving sixteen-row windows.
const std = @import("std");
const cuda = @import("cuda");
const ct = @import("core").contract;
const common = @import("qwen4").family.exlr8_jobs_contract;
const check = @import("check.zig");
const Backend = struct {
    pub const name = "cuda";
    pub const Rig = @import("contract_rig.zig").Rig;
    function: cuda.Function,
    buffers: [7]u64 = undefined,
    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture) !void {
        b.buffers[0] = try r.input(std.mem.sliceAsBytes(f.descriptors));
        b.buffers[1] = try r.input(std.mem.sliceAsBytes(f.picks));
        for (f.lengths, 2..) |n, i| b.buffers[i] = try r.output(n);
    }
    pub fn launch(b: *@This(), r: *Rig, f: common.Fixture, control: common.Control) !void {
        var start: usize = 0;
        while (start < f.rows) : (start += @min(16, f.rows - start)) {
            const at = start * 8;
            const n: usize = @min(16, f.rows - start);
            const slots = n * 8;
            var args: cuda.Args = .{};
            args.add(b.buffers[0]);
            args.add(b.buffers[1] + (at + @intFromBool(control == .wrong_selector)) * 4);
            const stride = @sizeOf(common.Job);
            args.add(b.buffers[2] + at * 8 * stride);
            args.add(b.buffers[3] + at * 16 * stride);
            args.add(b.buffers[4] + at * 2 * 4);
            args.add(b.buffers[5] + at * 4);
            args.add(b.buffers[6] + at * 4);
            args.add(@as(u32, @intCast(slots)));
            try cuda.launch.launch(b.function, .{ .grid = .{ .x = @intCast((slots + 31) / 32) }, .block = .{ .x = 32 } }, r.s, &args);
        }
        try r.s.synchronize();
    }
};
const Case = common.Case(ct, Backend);
pub const Suite = struct {
    module: cuda.Module,
    stream: cuda.Stream,
    cases: [2]Case = undefined,
    made: usize = 0,
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(ct.gates.Kernel)) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        s.* = .{ .module = try cuda.Module.load(gpu.d, cuda.kernels.qwen4_hc), .stream = stream };
        errdefer s.module.unload();
        errdefer for (s.cases[0..s.made]) |*c| c.deinit();
        const function = try s.module.function("q4_exlr8_jobs");
        for (std.enums.values(common.Control)) |control| {
            const c = &s.cases[s.made];
            c.* = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{ .function = function }, .control = control };
            s.made += 1;
            try out.append(a, c.kernel());
        }
        return s;
    }
    pub fn destroy(s: *Suite, a: std.mem.Allocator) void {
        s.stream.synchronize() catch return;
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.module.unload();
        a.destroy(s);
    }
};
