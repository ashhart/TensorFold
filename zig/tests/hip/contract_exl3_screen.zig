//! The served 4b+4b screen chain: real launches, full-linear survivor bytes, certified bounds and exact decisions.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const dense = @import("contract_exl3.zig");
const Rig = @import("contract_rig.zig").Rig;
const audit = @import("contract_exl3_screen_check.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const exl3 = hip.launches.exl3;
const sl = exl3.screen;
pub const Fault = enum { none, prune, bound, nonfinite };
const shapes = [_]c.Shape{
    .{ .rows = 1, .n = 640, .k = 256 },   .{ .rows = 3, .n = 1024, .k = 512 },
    .{ .rows = 4, .n = 640, .k = 256 },   .{ .rows = 5, .n = 640, .k = 256 },
    .{ .rows = 8, .n = 1024, .k = 512 },  .{ .rows = 16, .n = 640, .k = 256 },
    .{ .rows = 17, .n = 1024, .k = 512 }, .{ .rows = 32, .n = 640, .k = 256 },
};
fn depth(_: c.Shape) usize {
    return 0;
}
pub const Case = struct {
    base: dense.Case,
    rig: *Rig = undefined,
    arena: std.heap.ArenaAllocator,
    fault: Fault,
    hot: usize,
    edges: bool = false,
    planes: sl.Planes = undefined,
    exact: u64 = 0,
    yf: u64 = 0,
    bmax: u64 = 0,
    upper: u64 = 0,
    stats: u64 = 0,
    list: u64 = 0,
    best: u64 = 0,
    need: u64 = 0,
    surv: u64 = 0,
    arg: u64 = 0,
    flags: u64 = 0,
    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, hot: usize, fault: Fault) Case {
        return .{ .base = .init(a, rt, s, l, .{ .halves = 16, .bf16_out = true }), .arena = .init(a), .hot = hot, .fault = fault };
    }
    pub fn initEdges(a: std.mem.Allocator, rt: *const hip.Runtime, stream: hip.Stream, l: *const hip.Launcher) Case {
        var item = init(a, rt, stream, l, 1, .none);
        item.edges = true;
        return item;
    }
    pub fn deinit(self: *Case) void {
        self.base.deinit();
        self.arena.deinit();
    }
    pub fn kernel(self: *Case) g.Kernel {
        self.rig = &self.base.rig;
        const name = switch (self.fault) {
            .none => if (self.edges) "hip EXL3 screen zero rows and equal-logit ties" else if (self.hot == 1) "hip EXL3 screen exact chain hot=1" else "hip EXL3 screen exact chain hot=4",
            .prune => "control: EXL3 screen discards all exact candidates",
            .bound => "control: EXL3 screen replaces conservative bounds with negative infinity",
            .nonfinite => "control: EXL3 screen drops the non-finite full-head fallback",
        };
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depth, .out = .raw, .served = &shapes, .tiles = .{ .{ .size = 16, .min = 1 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 256, .step = 256, .min = 256 } }, .nan = .{ .stated = "non-finite columns stay exact; NaN wins, ties and signed zero choose the lowest id" } },
            .ctx = self,
            .vt = &vt,
            .control = switch (self.fault) {
                .none => null,
                .nonfinite => .nonfinite,
                else => .shapes,
            },
        };
    }
    const vt = g.hooks(Case);
    fn scratch(self: *Case, n: usize) !u64 {
        return self.rig.scratch(n);
    }
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!self.base.l.dense.wmma12 or !sl.takes(shape.rows, shape.k, shape.n)) return false;
        if (!try self.base.prepare(shape, fill, seed)) return false;
        if (self.edges and fill != .nonfinite) {
            for (0..@min(shape.rows, 2)) |row| @memset(self.base.x[row * shape.k ..][0..shape.k], if (row == 0) 0 else 0x8000);
            try self.rig.put(self.base.dx, std.mem.sliceAsBytes(self.base.x));
        }
        _ = self.arena.reset(.retain_capacity);
        const k = shape.k;
        const n = shape.n;
        const rows = shape.rows;
        self.planes = .{ .codes4 = try self.scratch(sl.code4Bytes(k, n)), .scales4 = try self.scratch(sl.scaleBytes(k, n)), .codes2 = try self.scratch(sl.code4Bytes(k, n)), .scales2 = try self.scratch(sl.scaleBytes(k, n)), .enorm4 = try self.scratch(sl.enormBytes(n)), .enorm6 = try self.scratch(sl.enormBytes(n)) };
        const eye = try self.arena.allocator().alloc(u16, k * k);
        @memset(eye, 0);
        for (0..k) |i| eye[i * k + i] = 0x3c00;
        const deye = try self.rig.input(std.mem.sliceAsBytes(eye));
        const ones = try self.arena.allocator().alloc(u16, n);
        @memset(ones, 0x3c00);
        const dones = try self.rig.input(std.mem.sliceAsBytes(ones));
        try sl.build(self.base.l, deye, try self.scratch(128 * n * 4), try self.scratch(sl.wsqBytes(n)), dones, self.head(0), self.planes, k, self.rig.s.handle);
        self.exact = try self.scratch(rows * n * 2);
        self.yf = try self.scratch(rows * n * 4);
        self.bmax = try self.scratch(rows * (n / 128) * 4);
        self.upper = try self.scratch(sl.bub4Bytes(rows, n));
        self.stats = try self.scratch(sl.xstatsBytes(rows, k));
        self.list = try self.scratch(rows * self.hot * 4);
        self.best = try self.scratch(rows * 4);
        self.need = try self.scratch(n / 128);
        self.surv = try self.scratch(n / 128 * 4);
        self.flags = try self.scratch(8);
        self.arg = try self.rig.output(rows * 4);
        return true;
    }
    fn head(self: *Case, out: u64) sl.Head {
        return .{ .t = exl3.stored(self.base.dt, 16, self.base.shape.n), .svh = self.base.dscale, .y = out, .n = self.base.shape.n };
    }
    pub fn run(self: *Case) !void {
        const b = &self.base;
        const s = b.shape;
        const n = s.n;
        const rows = s.rows;
        const stream = self.rig.s.handle;
        const l = b.l;
        const h = self.head(b.out);
        try exl3.linear(l, b.dx, h.t, h.svh, self.exact, 2, rows, s.k, n, stream);
        try sl.screen(l, .{ .xh = b.dx, .codes = self.planes.codes4, .scales = self.planes.scales4, .enorm = self.planes.enorm4, .y = b.out, .y_f32 = self.yf, .bmax = self.bmax, .bub = self.upper, .xstats = self.stats, .y_kind = 2, .m = @intCast(rows), .k = @intCast(s.k), .n = @intCast(n) }, stream);
        if (self.fault == .bound) {
            const upper = try self.arena.allocator().alloc(f32, rows * (n / 128) * 4);
            @memset(upper, -std.math.inf(f32));
            try self.rig.put(self.upper, std.mem.sliceAsBytes(upper));
        }
        try sl.pick(l, self.bmax, self.list, rows, n / 128, self.hot, stream);
        try sl.project(l, b.dx, h, 2, rows, s.k, self.list, rows * self.hot, stream);
        try sl.mark(l, .{ .y = b.out, .list0 = self.list, .bub4 = self.upper, .best_val = self.best, .need_s2 = self.need, .flags = self.flags, .y_kind = 2, .m = @intCast(rows), .n = @intCast(n), .hot = @intCast(self.hot) }, stream);
        try sl.refine(l, .{ .xh = b.dx, .codes2 = self.planes.codes2, .scales2 = self.planes.scales2, .enorm6 = self.planes.enorm6, .enorm4 = self.planes.enorm4, .xstats = self.stats, .y_f32 = self.yf, .need_s2 = self.need, .best_val = self.best, .y = b.out, .surv_list = self.surv, .y_kind = 2, .m = @intCast(rows), .k = @intCast(s.k), .n = @intCast(n) }, stream);
        if (self.fault == .prune or self.fault == .nonfinite) {
            const list = try self.arena.allocator().alloc(i32, rows * self.hot);
            @memset(list, if (self.fault == .prune) -1 else 0);
            try self.rig.put(self.list, std.mem.sliceAsBytes(list));
            const surv = try self.arena.allocator().alloc(i32, n / 128);
            @memset(surv, -1);
            try self.rig.put(self.surv, std.mem.sliceAsBytes(surv));
        }
        try sl.project(l, b.dx, h, 2, rows, s.k, self.surv, n / 128, stream);
        try sl.argmax(l, b.out, self.list, self.surv, 2, rows, n, self.hot, self.arg, stream);
        try self.rig.s.synchronize();
    }
    fn snapshot(self: *Case, ptr: u64, len: usize) ![]u8 {
        return self.arena.allocator().dupe(u8, try self.rig.bytes(ptr, len));
    }
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const s = self.base.shape;
        const exact = try self.snapshot(self.exact, s.rows * s.n * 2);
        const got = try self.snapshot(self.base.out, exact.len);
        const selected = try self.arena.allocator().alloc(bool, s.n / 128);
        @memset(selected, false);
        for ([_][2]usize{ .{ self.list, s.rows * self.hot }, .{ self.surv, s.n / 128 } }) |p| {
            const bytes = try self.snapshot(p[0], p[1] * 4);
            for (0..p[1]) |i| {
                const block = std.mem.readInt(i32, bytes[4 * i ..][0..4], .little);
                if (block >= 0 and @as(usize, @intCast(block)) < selected.len) selected[@intCast(block)] = true;
            }
        }
        const raw_upper = try self.snapshot(self.upper, sl.bub4Bytes(s.rows, s.n));
        const upper = try self.arena.allocator().alloc(f32, raw_upper.len / 4);
        for (upper, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, raw_upper[4 * i ..][0..4], .little));
        const raw_arg = try self.snapshot(self.arg, s.rows * 4);
        const arg = try self.arena.allocator().alloc(i32, s.rows);
        for (arg, 0..) |*v, i| v.* = std.mem.readInt(i32, raw_arg[4 * i ..][0..4], .little);
        return audit.validate(exact, got, selected, upper, arg, s.rows, s.n);
    }
    pub fn count(self: *Case) usize {
        return self.base.count() * 2 + self.base.shape.rows * 4;
    }
    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.RawDecisionHasOwnCheck;
    }
};
