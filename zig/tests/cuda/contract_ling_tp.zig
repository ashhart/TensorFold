//! Ling multi-rank TP/EP glue kernels (tf_ling_reduce, tf_ling_reduce_add, tf_ling_ep_filter) under gates 1-4.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const options = @import("contract_options");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

fn bf(h: u16) f64 {
    return c.fromBf16(h);
}

fn depthReduce(s: c.Shape) usize {
    return s.k;
}

fn depthReduceAdd(s: c.Shape) usize {
    return s.k + 1;
}

fn depthNone(_: c.Shape) usize {
    return 0;
}

const reduce_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 4096, .k = 4 },
    .{ .rows = 16, .n = 4096, .k = 8 },
    .{ .rows = 3, .n = 2560, .k = 2 },
};

const ep_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 9, .k = 128 },
    .{ .rows = 64, .n = 9, .k = 64 },
};

pub const Reduce = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    is_add: bool = false,
    control: bool = false,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    xg: []u16 = &.{},
    x0: []u16 = &.{},
    extra: []f64 = &.{},
    in: [2]u64 = @splat(0),
    out: u64 = 0,

    const vt = g.hooks(Reduce);

    pub fn deinit(self: *Reduce) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Reduce) void {
        const a = self.rig.gpu.gpa;
        a.free(self.xg);
        a.free(self.x0);
        a.free(self.extra);
        self.xg = &.{};
        self.x0 = &.{};
        self.extra = &.{};
    }

    pub fn kernel(self: *Reduce) g.Kernel {
        const name = if (self.control)
            (if (self.is_add)
                "control: cuda ling glue tf_ling_reduce_add bf16 sum"
            else
                "control: cuda ling glue tf_ling_reduce bf16 sum")
        else if (self.is_add)
            "cuda ling glue tf_ling_reduce_add"
        else
            "cuda ling glue tf_ling_reduce";
        const no: c.Tile = .{};
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = if (self.is_add) depthReduceAdd else depthReduce,
                .out = .bf16,
                .in_place = self.is_add,
                .tiles = .{ no, .{ .size = 256 }, .{ .size = 4, .min = 1 } },
                .served = &reduce_shapes,
                .sums = .{ .f16 = 100, .bf16 = 100, .why = "cross-rank cancellation requires FP32 accumulation" },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .sums else null,
        };
    }

    pub fn count(self: *const Reduce) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn prepare(self: *Reduce, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k > 8) return false;
        if (fill == .stress and shape.k != 8) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        const a = self.rig.gpu.gpa;
        const n_el = shape.rows * shape.n;
        const world = shape.k;
        self.xg = try a.alloc(u16, world * n_el);
        if (self.is_add) self.x0 = try a.alloc(u16, n_el);
        if (fill == .stress) {
            const vals = [_]u16{
                c.toBf16(16384.0), c.toBf16(16384.0), c.toBf16(0.5),      c.toBf16(0.5),
                c.toBf16(0.5),     c.toBf16(0.5),     c.toBf16(-16384.0), c.toBf16(-16384.0),
            };
            for (0..world) |r| @memset(self.xg[r * n_el ..][0..n_el], vals[r]);
            if (self.is_add) @memset(self.x0, 0);
        } else {
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (self.xg) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 4);
            for (self.x0) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 4);
            if (fill == .nonfinite and n_el > 2 * shape.n and world >= 2) {
                self.xg[1] = c.toBf16(std.math.nan(f32));
                self.xg[n_el + shape.n + 2] = c.toBf16(std.math.inf(f32));
                self.xg[2 * shape.n] = c.toBf16(std.math.inf(f32));
                self.xg[n_el + 2 * shape.n] = c.toBf16(-std.math.inf(f32));
            }
        }
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(self.xg));
        if (self.is_add) self.in[1] = try self.rig.input(std.mem.sliceAsBytes(self.x0));
        self.out = try self.rig.output(n_el * 2);
        return true;
    }

    pub fn run(self: *Reduce) !void {
        const n_el = self.count();
        const st = self.rig.s;
        if (self.is_add) {
            try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(self.out, self.in[1], n_el * 2, st.handle), "cuMemcpyDtoDAsync");
        }
        var a: cuda.Args = .{};
        inline for (.{ self.in[0], self.out, @as(i64, @intCast(n_el)), @as(c_int, @intCast(self.shape.k)) }) |v| a.add(v);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = cdiv(n_el, 256) }, .block = .{ .x = 256 } }, st, &a);
        try st.synchronize();
    }

    pub fn reference(self: *Reduce, want: []f64, mag: []f64) !void {
        const n_el = self.count();
        const world = self.shape.k;
        const a = self.rig.gpu.gpa;
        a.free(self.extra);
        self.extra = try a.alloc(f64, want.len);
        @memset(self.extra, 0);
        for (want, mag, self.extra, 0..) |*w, *m, *ex, o| {
            var sum: f64 = 0;
            var abs: f64 = 0;
            for (0..world) |r| {
                const v = bf(self.xg[r * n_el + o]);
                sum += v;
                abs += @abs(v);
            }
            if (self.is_add) {
                const x = bf(self.x0[o]);
                w.* = sum + x;
                m.* = abs + @abs(x);
                ex.* = if (self.fill == .stress) 0 else 0x1p-8 * (@abs(sum) + 0x1p-20 * abs);
            } else {
                w.* = sum;
                m.* = abs;
            }
        }
    }

    pub fn bounds(self: *Reduce, _: []const f64, _: []const f64, allow: []f64) !void {
        for (allow, self.extra) |*l, x| l.* += x * (1 + 0x1p-7);
    }

    pub fn simulate(self: *Reduce, acc: c.Accum, order: g.Order, out: []f64) !void {
        const n_el = self.count();
        const world = self.shape.k;
        var t: [8]f64 = undefined;
        for (out, 0..) |*v, o| {
            for (0..world) |r| t[r] = bf(self.xg[r * n_el + o]);
            const s = contract.rows.sumIn(acc, order, t[0..world]);
            v.* = if (self.is_add) s + bf(self.x0[o]) else s;
        }
    }
};

pub const EpFilter = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    control: bool = false,
    shape: c.Shape = undefined,
    e_lo: i32 = 0,
    pick: []i32 = &.{},
    want: []i32 = &.{},
    in0: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(EpFilter);

    pub fn deinit(self: *EpFilter) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *EpFilter) void {
        const a = self.rig.gpu.gpa;
        a.free(self.pick);
        a.free(self.want);
        self.pick = &.{};
        self.want = &.{};
    }

    pub fn kernel(self: *EpFilter) g.Kernel {
        const name = if (self.control)
            "control: cuda ling glue tf_ling_ep_filter drops local expert 0"
        else
            "cuda ling glue tf_ling_ep_filter";
        const no: c.Tile = .{};
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthNone,
                .out = .raw,
                .nan = .{ .stated = "integer expert indices map [e_lo, e_lo + local_e) to [0, local_e) and all other ids to local_e" },
                .tiles = .{ no, .{ .size = 256 }, no },
                .served = &ep_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn count(self: *const EpFilter) usize {
        return self.shape.rows * self.shape.n * 4;
    }

    pub fn prepare(self: *EpFilter, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const local_e: i32 = @intCast(shape.k);
        self.e_lo = local_e;
        const n_el = shape.rows * shape.n;
        const a = self.rig.gpu.gpa;
        self.pick = try a.alloc(i32, n_el);
        self.want = try a.alloc(i32, n_el);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const span: u32 = @intCast(shape.k * 4);
        for (self.pick) |*p| p.* = @intCast(rng.uintLessThan(u32, span));
        // Always include boundary values: e_lo (local 0), e_lo - 1, e_lo + local_e - 1, e_lo + local_e.
        self.pick[0] = self.e_lo;
        if (n_el > 1) self.pick[1] = self.e_lo - 1;
        if (n_el > 2) self.pick[2] = self.e_lo + local_e - 1;
        if (n_el > 3) self.pick[3] = self.e_lo + local_e;
        for (self.pick, self.want) |p, *w| {
            const ep = p - self.e_lo;
            w.* = if (ep >= 0 and ep < local_e) ep else local_e;
        }
        self.in0 = try self.rig.input(std.mem.sliceAsBytes(self.pick));
        self.out = try self.rig.output(n_el * 4);
        return true;
    }

    pub fn run(self: *EpFilter) !void {
        const n_el = self.shape.rows * self.shape.n;
        var a: cuda.Args = .{};
        inline for (.{ self.in0, self.out, @as(c_int, @intCast(n_el)), self.e_lo, @as(c_int, @intCast(self.shape.k)) }) |v| a.add(v);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = cdiv(n_el, 256) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn reference(_: *EpFilter, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *EpFilter, _: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        if (!std.mem.eql(u8, out, std.mem.sliceAsBytes(self.want))) return "ep_filter output differs from expected local expert index";
        return null;
    }
};

pub const Set = struct {
    ctl: cuda.Module,
    red: [4]Reduce = undefined,
    ep: [2]EpFilter = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, lg: cuda.Module) !Set {
        if (!options.controls) return error.BuiltWithoutControls;
        var ctl = try cuda.Module.load(gpu.d, &@import("contract_control_image.zig").controls);
        errdefer ctl.unload();
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        var out: Set = .{ .ctl = ctl };
        out.red[0] = .{ .rig = rig, .f = try lg.function("tf_ling_reduce") };
        out.red[1] = .{ .rig = rig, .f = try ctl.function("tf_ctl_ling_reduce_bf16_sum"), .control = true };
        out.red[2] = .{ .rig = rig, .f = try lg.function("tf_ling_reduce_add"), .is_add = true };
        out.red[3] = .{ .rig = rig, .f = try ctl.function("tf_ctl_ling_reduce_add_bf16_sum"), .is_add = true, .control = true };
        out.ep[0] = .{ .rig = rig, .f = try lg.function("tf_ling_ep_filter") };
        out.ep[1] = .{ .rig = rig, .f = try ctl.function("tf_ctl_ling_ep_filter_drop_lo"), .control = true };
        return out;
    }

    pub fn append(self: *Set, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !void {
        for (&self.red) |*x| try list.append(a, x.kernel());
        for (&self.ep) |*x| try list.append(a, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        for (&self.red) |*x| x.deinit();
        for (&self.ep) |*x| x.deinit();
        self.ctl.unload();
    }
};
