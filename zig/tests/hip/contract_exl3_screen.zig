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
const tp2_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 512, .k = 256 },  .{ .rows = 4, .n = 512, .k = 256 },
    .{ .rows = 8, .n = 1024, .k = 512 }, .{ .rows = 16, .n = 512, .k = 256 },
};
const Shard = struct {
    planes: sl.Planes = undefined,
    y: u64 = 0,
    yf: u64 = 0,
    bmax: u64 = 0,
    upper: u64 = 0,
    stats: u64 = 0,
    list: u64 = 0,
    best: u64 = 0,
    need: u64 = 0,
    surv: u64 = 0,
    flags: u64 = 0,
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
    tp2: bool = false,
    planes: sl.Planes = undefined,
    shards: [2]Shard = .{ .{}, .{} },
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
    tp_best: u64 = 0,
    tp_pairs: u64 = 0,
    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, hot: usize, fault: Fault) Case {
        return .{ .base = .init(a, rt, s, l, .{ .halves = 16, .bf16_out = true }), .arena = .init(a), .hot = hot, .fault = fault };
    }
    pub fn initEdges(a: std.mem.Allocator, rt: *const hip.Runtime, stream: hip.Stream, l: *const hip.Launcher) Case {
        var item = init(a, rt, stream, l, 1, .none);
        item.edges = true;
        return item;
    }
    pub fn initTp2(a: std.mem.Allocator, rt: *const hip.Runtime, stream: hip.Stream, l: *const hip.Launcher) Case {
        var item = init(a, rt, stream, l, 2, .none);
        item.tp2 = true;
        return item;
    }
    pub fn deinit(self: *Case) void {
        self.base.deinit();
        self.arena.deinit();
    }
    pub fn kernel(self: *Case) g.Kernel {
        self.rig = &self.base.rig;
        const name = switch (self.fault) {
            .none => if (self.tp2) "hip EXL3 screen TP=2 exact tighten and argmax merge" else if (self.edges) "hip EXL3 screen zero rows and equal-logit ties" else if (self.hot == 1) "hip EXL3 screen exact chain hot=1" else "hip EXL3 screen exact chain hot=4",
            .prune => "control: EXL3 screen discards all exact candidates",
            .bound => "control: EXL3 screen replaces conservative bounds with negative infinity",
            .nonfinite => "control: EXL3 screen drops the non-finite full-head fallback",
        };
        const n_tile: c.Tile = if (self.tp2) .{ .size = 256, .step = 256, .min = 256 } else .{ .size = 128, .step = 128, .min = 128 };
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depth, .out = .raw, .served = if (self.tp2) &tp2_shapes else &shapes, .tiles = .{ .{ .size = 16, .min = 1 }, n_tile, .{ .size = 256, .step = 256, .min = 256 } }, .nan = .{ .stated = "non-finite columns stay exact; NaN wins, ties and signed zero choose the lowest id" } },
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
        if (self.tp2 and (shape.n % 256 != 0 or !sl.takes(shape.rows, shape.k, shape.n / 2))) return false;
        if (!try self.base.prepare(shape, fill, seed)) return false;
        if (self.edges and fill != .nonfinite) {
            for (0..@min(shape.rows, 2)) |row| @memset(self.base.x[row * shape.k ..][0..shape.k], if (row == 0) 0 else 0x8000);
            try self.rig.put(self.base.dx, std.mem.sliceAsBytes(self.base.x));
        }
        _ = self.arena.reset(.retain_capacity);
        const k = shape.k;
        const n = shape.n;
        const rows = shape.rows;
        self.exact = try self.scratch(rows * n * 2);
        self.arg = try self.rig.output(rows * 4);
        if (self.tp2) {
            const nh = n / 2;
            const w = try self.scratch(128 * nh * 4);
            const wsq = try self.scratch(sl.wsqBytes(nh));
            for (&self.shards, 0..) |*sh, rk| {
                sh.planes = .{ .codes4 = try self.scratch(sl.code4Bytes(k, nh)), .scales4 = try self.scratch(sl.scaleBytes(k, nh)), .codes2 = try self.scratch(sl.code4Bytes(k, nh)), .scales2 = try self.scratch(sl.scaleBytes(k, nh)), .enorm4 = try self.scratch(sl.enormBytes(nh)), .enorm6 = try self.scratch(sl.enormBytes(nh)) };
                try sl.buildDirect(self.base.l, w, wsq, self.shardHead(rk, 0), sh.planes, k, self.rig.s.handle);
                sh.y = try self.scratch(rows * nh * 2);
                sh.yf = try self.scratch(rows * nh * 4);
                sh.bmax = try self.scratch(rows * (nh / 128) * 4);
                sh.upper = try self.scratch(sl.bub4Bytes(rows, nh));
                sh.stats = try self.scratch(sl.xstatsBytes(rows, k));
                sh.list = try self.scratch(rows * self.hot * 4);
                sh.best = try self.scratch(rows * 4);
                sh.need = try self.scratch(nh / 128);
                sh.surv = try self.scratch(nh / 128 * 4);
                sh.flags = try self.scratch(8);
            }
            self.tp_best = try self.scratch(2 * rows * 4);
            self.tp_pairs = try self.scratch(2 * rows * 8);
            return true;
        }
        self.planes = .{ .codes4 = try self.scratch(sl.code4Bytes(k, n)), .scales4 = try self.scratch(sl.scaleBytes(k, n)), .codes2 = try self.scratch(sl.code4Bytes(k, n)), .scales2 = try self.scratch(sl.scaleBytes(k, n)), .enorm4 = try self.scratch(sl.enormBytes(n)), .enorm6 = try self.scratch(sl.enormBytes(n)) };
        try sl.buildDirect(self.base.l, try self.scratch(128 * n * 4), try self.scratch(sl.wsqBytes(n)), self.head(0), self.planes, k, self.rig.s.handle);
        self.yf = try self.scratch(rows * n * 4);
        self.bmax = try self.scratch(rows * (n / 128) * 4);
        self.upper = try self.scratch(sl.bub4Bytes(rows, n));
        self.stats = try self.scratch(sl.xstatsBytes(rows, k));
        self.list = try self.scratch(rows * self.hot * 4);
        self.best = try self.scratch(rows * 4);
        self.need = try self.scratch(n / 128);
        self.surv = try self.scratch(n / 128 * 4);
        self.flags = try self.scratch(8);
        return true;
    }
    fn head(self: *Case, out: u64) sl.Head {
        return .{ .t = exl3.stored(self.base.dt, 16, self.base.shape.n), .svh = self.base.dscale, .y = out, .n = self.base.shape.n };
    }
    fn shardHead(self: *Case, rk: usize, out: u64) sl.Head {
        const full = exl3.stored(self.base.dt, 16, self.base.shape.n);
        const nh = self.base.shape.n / 2;
        const nb_off = rk * (nh / 128);
        return .{
            .t = .{ .words = full.words + nb_off * full.stride_nb * 4, .halves = full.halves, .stride_k = full.stride_k, .stride_nb = full.stride_nb },
            .svh = self.base.dscale + rk * nh * 2,
            .y = out,
            .n = nh,
        };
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
        if (self.tp2) {
            const nh = n / 2;
            const nbh = nh / 128;
            for (&self.shards, 0..) |*sh, rk| {
                const shh = self.shardHead(rk, sh.y);
                try sl.screen(l, .{ .xh = b.dx, .codes = sh.planes.codes4, .scales = sh.planes.scales4, .enorm = sh.planes.enorm4, .y = sh.y, .y_f32 = sh.yf, .bmax = sh.bmax, .bub = sh.upper, .xstats = sh.stats, .y_kind = 2, .m = @intCast(rows), .k = @intCast(s.k), .n = @intCast(nh) }, stream);
                try sl.pick(l, sh.bmax, sh.list, rows, nbh, self.hot, stream);
                try sl.project(l, b.dx, shh, 2, rows, s.k, sh.list, rows * self.hot, stream);
                try sl.mark(l, .{ .y = sh.y, .list0 = sh.list, .bub4 = sh.upper, .best_val = self.tp_best + rk * rows * 4, .need_s2 = sh.need, .flags = sh.flags, .y_kind = 2, .m = @intCast(rows), .n = @intCast(nh), .hot = @intCast(self.hot) }, stream);
            }
            for (&self.shards, 0..) |*sh, rk| {
                const shh = self.shardHead(rk, sh.y);
                try sl.tpTighten(l, self.tp_best, sh.upper, sh.list, sh.best, sh.need, rows, nbh, self.hot, 2, stream);
                try sl.refine(l, .{ .xh = b.dx, .codes2 = sh.planes.codes2, .scales2 = sh.planes.scales2, .enorm6 = sh.planes.enorm6, .enorm4 = sh.planes.enorm4, .xstats = sh.stats, .y_f32 = sh.yf, .need_s2 = sh.need, .best_val = sh.best, .y = sh.y, .surv_list = sh.surv, .y_kind = 2, .m = @intCast(rows), .k = @intCast(s.k), .n = @intCast(nh) }, stream);
                try sl.project(l, b.dx, shh, 2, rows, s.k, sh.surv, nbh, stream);
                try sl.argmaxPair(l, sh.y, sh.list, sh.surv, 2, rows, nh, self.hot, rk * nh, self.tp_pairs + rk * rows * 8, stream);
            }
            try sl.tpArgmaxMerge(l, self.tp_pairs, rows, 2, self.arg, stream);
            try self.rig.s.synchronize();
            return;
        }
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
        const raw_arg = try self.snapshot(self.arg, s.rows * 4);
        const arg = try self.arena.allocator().alloc(i32, s.rows);
        for (arg, 0..) |*v, i| v.* = std.mem.readInt(i32, raw_arg[4 * i ..][0..4], .little);
        if (self.tp2) {
            const nh = s.n / 2;
            const nbh = nh / 128;
            const got = try self.arena.allocator().alloc(u8, exact.len);
            const selected = try self.arena.allocator().alloc(bool, s.n / 128);
            @memset(selected, false);
            const upper = try self.arena.allocator().alloc(f32, s.rows * (s.n / 128) * 4);
            for (self.shards, 0..) |sh, rk| {
                const sy = try self.snapshot(sh.y, s.rows * nh * 2);
                for (0..s.rows) |r| @memcpy(got[(r * s.n + rk * nh) * 2 ..][0 .. nh * 2], sy[r * nh * 2 ..][0 .. nh * 2]);
                for ([_][2]usize{ .{ sh.list, s.rows * self.hot }, .{ sh.surv, nbh } }) |p| {
                    const bytes = try self.snapshot(p[0], p[1] * 4);
                    for (0..p[1]) |i| {
                        const block = std.mem.readInt(i32, bytes[4 * i ..][0..4], .little);
                        if (block >= 0 and @as(usize, @intCast(block)) < nbh) selected[rk * nbh + @as(usize, @intCast(block))] = true;
                    }
                }
                const su = try self.snapshot(sh.upper, sl.bub4Bytes(s.rows, nh));
                for (0..s.rows) |r| for (0..nbh * 4) |j| {
                    const off = (r * nbh * 4 + j) * 4;
                    upper[(r * (s.n / 128) + rk * nbh) * 4 + j] = @bitCast(std.mem.readInt(u32, su[off..][0..4], .little));
                };
            }
            return audit.validate(exact, got, selected, upper, arg, s.rows, s.n);
        }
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
        return audit.validate(exact, got, selected, upper, arg, s.rows, s.n);
    }
    pub fn count(self: *Case) usize {
        return self.base.count() * 2 + self.base.shape.rows * 4;
    }
    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.RawDecisionHasOwnCheck;
    }
};
