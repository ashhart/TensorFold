//! The runtime Metal selector source participates in the ordinary integer-copy contract gates.
const std = @import("std");
const metal = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const common = family.exlr8_jobs_contract;
const rig = @import("rig.zig");
const Backend = struct {
    pub const name = "metal";
    pub const Rig = rig.Rig;
    pipe: metal.Pipeline,
    buffers: [7]rig.Ref = undefined,
    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture) !void {
        b.buffers[0] = try r.input(std.mem.sliceAsBytes(f.descriptors));
        b.buffers[1] = try r.input(std.mem.sliceAsBytes(f.picks));
        for (f.lengths, 2..) |n, i| b.buffers[i] = try r.output(n);
    }
    pub fn launch(b: *@This(), r: *Rig, f: common.Fixture, control: common.Control) !void {
        const pass = r.begin();
        const e = pass.e;
        e.setPipeline(b.pipe);
        var start: usize = 0;
        while (start < f.rows) : (start += @min(16, f.rows - start)) {
            const at = start * 8;
            const n: usize = @min(16, f.rows - start);
            const slots = n * 8;
            const stride = @sizeOf(common.Job);
            const offsets = [_]usize{ 0, (at + @intFromBool(control == .wrong_selector)) * 4, at * 8 * stride, at * 16 * stride, at * 2 * 4, at * 4, at * 4 };
            for (b.buffers, offsets, 0..) |ref, off, i| e.setBuffer(ref.buf, ref.off + off, i);
            e.setValue(@as(u32, @intCast(slots)), 7);
            e.dispatchThreads(.{ .width = slots }, .{ .width = 32 });
            e.barrier();
        }
        try r.finish(pass);
    }
};
const Case = common.Case(ct, Backend);
pub const Suite = struct {
    a: std.mem.Allocator,
    pipe: metal.Pipeline,
    cases: [2]Case = undefined,
    made: usize = 0,
    pub fn create(a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, out: *std.ArrayList(ct.gates.Kernel), only: ?[]const u8) !*Suite {
        const lib = try metal.Library.fromSource(device, family.metal_exlr8.jobs_source, metal.CompileOptions.mlx());
        defer lib.deinit();
        const p = try metal.Pipeline.init(device, lib, "q4_exlr8_jobs", false);
        errdefer p.deinit();
        if (p.maxThreads() < 32) return error.Qwen4RouteThreadLimit;
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        s.* = .{ .a = a, .pipe = p };
        errdefer for (s.cases[0..s.made]) |*c| c.deinit();
        for (std.enums.values(common.Control)) |control| {
            const c = &s.cases[s.made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .pipe = p }, .control = control };
            s.made += 1;
            const k = c.kernel();
            if (only == null or std.mem.indexOf(u8, k.spec.name, only.?) != null) try out.append(a, k);
        }
        return s;
    }
    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.pipe.deinit();
        s.a.destroy(s);
    }
};
