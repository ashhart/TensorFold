//! Production draft tap gather versus independent row copies, including a wrong-position launch control.
const std = @import("std");
const M = @import("metal");
const contract = @import("contract");
const g = contract.gates;
const c = contract.spec;
const family = @import("qwen4").family;
const gather = family.metal_dflash2_kernels.source.gather;
const rig_ = @import("rig.zig");
const shapes = [_]c.Shape{ .{ .rows = 8, .n = 2048, .k = 137 }, .{ .rows = 16, .n = 4096, .k = 2175 }, .{ .rows = 128, .n = 2048, .k = 2175 } };
fn depth(_: c.Shape) usize {
    return 0;
}
pub const Probe = struct {
    rig: rig_.Rig,
    pipe: M.Pipeline,
    scatter: bool,
    bad: bool,
    p: gather.Params = undefined,
    src: rig_.Ref = undefined,
    dst: rig_.Ref = undefined,
    want: rig_.Ref = undefined,
    pub fn init(a: std.mem.Allocator, device: M.Device, queue: M.Queue, scatter: bool, bad: bool) !Probe {
        return .{ .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try rig_.pipeline(device, family.metal_dflash2_kernels.source.text, "tf_q4d2_gather_taps"), .scatter = scatter, .bad = bad };
    }
    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
        p.pipe.deinit();
    }
    const vt = g.hooks(Probe);
    pub fn name(scatter: bool, bad: bool) []const u8 {
        return if (scatter) (if (bad) "qwen4-dflash2 gather scattered wrong-position control" else "qwen4-dflash2 gather scattered") else (if (bad) "qwen4-dflash2 gather contiguous wrong-position control" else "qwen4-dflash2 gather contiguous");
    }
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .ctx = p, .vt = &vt, .control = if (p.bad) .shapes else null, .spec = .{
            .name = name(p.scatter, p.bad),
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .replaces = "copyTaps row blits",
            .nan = .{ .stated = "all BF16 payload bits, including NaN payloads, are copied unchanged" },
            .served = if (p.scatter) shapes[0..2] else &shapes,
            .tiles = .{ .{ .size = 16 }, .{ .size = 2048, .step = 8, .min = 8 }, .{} },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = "byte copies have no sums" },
        } };
    }
    pub fn prepare(p: *Probe, s: c.Shape, _: g.Fill, seed: u64) !bool {
        p.rig.reset();
        var rows: [16]u32 = undefined;
        for (&rows, 0..) |*r, i| r.* = @intCast((i * 7 + 5) % 16);
        p.p = try gather.plan(s.k * 3 - 2, s.rows, if (p.scatter) rows[0..s.rows] else null, 3, s.k, s.n);
        const input = try p.rig.a.alloc(u8, try p.p.sourceBytes());
        defer p.rig.a.free(input);
        for (0..input.len / 2) |i| std.mem.writeInt(u16, input[i * 2 ..][0..2], @truncate(i *% 4051 +% seed), .little);
        p.src = try p.rig.input(input);
        p.dst = try p.rig.output(try p.p.outputBytes());
        p.want = try p.rig.scratch(try p.p.outputBytes());
        const width = s.n * 2;
        for (0..s.rows) |i| for (0..3) |k| {
            const rel = if (p.scatter) rows[i] else i;
            const from = (k * s.k + (s.k * 3 - 2 + rel) % s.k) * width;
            const to = (i * 3 + k) * width;
            @memcpy(p.rig.bytes(p.want, try p.p.outputBytes())[to..][0..width], input[from..][0..width]);
        };
        return true;
    }
    pub fn count(p: *Probe) usize {
        return p.p.outputBytes() catch unreachable;
    }
    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        pass.e.setPipeline(p.pipe);
        pass.e.setBuffer(p.src.buf, p.src.off, 0);
        pass.e.setBuffer(p.dst.buf, p.dst.off, 1);
        var args = p.p;
        if (p.bad) args.start = (args.start + 1) % args.ring;
        pass.e.setValue(args, 2);
        pass.e.dispatchGroups(M.Size.of(args.tap_count, args.count, 1), M.Size.of(256, 1, 1));
        pass.e.barrier();
        try p.rig.finish(pass);
    }
    pub fn replaced(p: *Probe) ![]const u8 {
        return p.rig.bytes(p.want, p.count());
    }
    pub fn check(p: *Probe, _: c.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, try p.replaced(), try p.rig.outputBytes())) null else "tap row copy differs";
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        for (want, mag, try p.replaced()) |*w, *m, byte| {
            w.* = @floatFromInt(byte);
            m.* = @floatFromInt(byte);
        }
    }
};
