//! Actual listed EXL3 blocks against full linear bytes and the existing independent float64/sum reference.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const dense = @import("contract_exl3.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
const exl3 = hip.launches.exl3;

const shapes = [_]c.Shape{
    .{ .rows = 1, .n = 256, .k = 128 },
    .{ .rows = 3, .n = 640, .k = 512 },
    .{ .rows = 8, .n = 128, .k = 6144 },
    .{ .rows = 17, .n = 384, .k = 256 },
    .{ .rows = 32, .n = 256, .k = 512 },
};
pub const Case = struct {
    base: dense.Case,
    rig: *Rig = undefined,
    list: u64 = 0,
    baseline: u64 = 0,
    omitted: bool = false,
    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, halves: u32, bf16: bool, omitted: bool) Case {
        return .{ .base = .init(a, rt, s, l, .{ .halves = halves, .bf16_out = bf16 }), .omitted = omitted };
    }
    pub fn deinit(self: *Case) void {
        self.base.deinit();
    }
    pub fn kernel(self: *Case) g.Kernel {
        self.rig = &self.base.rig;
        var spec = dense.spec(self.base.reg);
        spec.served = &shapes;
        spec.replaces = "full tf_exl3_linear on the same trellis, strides and input rows";
        spec.name = if (self.omitted) "control: EXL3 list omits the final column block" else names(self.base.reg);
        return .{ .spec = spec, .ctx = self, .vt = &vt, .control = if (self.omitted) .shapes else null };
    }
    fn names(reg: dense.Reg) []const u8 {
        inline for (exl3.widths) |h| if (reg.halves == h) return if (reg.bf16_out)
            std.fmt.comptimePrint("hip EXL3 list k{d} bf16", .{h})
        else
            std.fmt.comptimePrint("hip EXL3 list k{d} fp32", .{h});
        unreachable;
    }
    const vt = g.hooks(Case);
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!try self.base.prepare(shape, fill, seed)) return false;
        const nb = shape.n / 128;
        const list = try self.rig.a.alloc(i32, nb + 2);
        defer self.rig.a.free(list);
        for (list[0..nb], 0..) |*v, i| v.* = if (self.omitted and i == 0) -1 else @intCast(nb - i - 1);
        list[nb] = -1;
        list[nb + 1] = @intCast(nb);
        self.list = try self.rig.input(std.mem.sliceAsBytes(list));
        self.baseline = try self.rig.scratch(self.count() * self.size());
        return true;
    }
    fn size(self: *Case) usize {
        return if (self.base.reg.bf16_out) 2 else 4;
    }
    fn trellis(self: *Case) exl3.Trellis {
        return exl3.stored(self.base.dt, self.base.reg.halves, self.base.shape.n);
    }
    pub fn run(self: *Case) !void {
        const b = &self.base;
        try exl3.linearList(b.l, b.dx, self.trellis(), b.dscale, b.out, if (b.reg.bf16_out) 2 else 0, b.shape.rows, b.shape.k, b.shape.n, self.list, b.shape.n / 128 + 2, self.rig.s.handle);
        try self.rig.s.synchronize();
    }
    pub fn replaced(self: *Case) ![]const u8 {
        const b = &self.base;
        try exl3.linear(b.l, b.dx, self.trellis(), b.dscale, self.baseline, if (b.reg.bf16_out) 2 else 0, b.shape.rows, b.shape.k, b.shape.n, self.rig.s.handle);
        return self.rig.bytes(self.baseline, self.count() * self.size());
    }
    pub fn count(self: *Case) usize {
        return self.base.count();
    }
    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        try self.base.reference(want, mag);
    }
    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.base.simulate(acc, order, out);
    }
};
