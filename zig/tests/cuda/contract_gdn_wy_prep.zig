//! Shared GDN WY contract fixtures and direct fn_gdn_wy_prep CUDA contract with planted control.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const api = flash.gdn_wy_contract;
const rig_ = @import("contract_rig.zig");
const check_ = @import("check.zig");
const stress = @import("gdn_wy_stress.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const wy = api.layout;

pub const state_n = wy.nv * wy.dv * wy.dk;
pub const value_n = wy.nv * wy.dv;
pub const key_n = wy.nk * wy.dk;
pub const slab_rows = api.kernels.GdnWy.slab_rows;

pub const prep_served = [_]c.Shape{
    .{ .rows = 1, .n = value_n, .k = wy.dk },  .{ .rows = 17, .n = value_n, .k = wy.dk },
    .{ .rows = 31, .n = value_n, .k = wy.dk }, .{ .rows = 32, .n = value_n, .k = wy.dk },
    .{ .rows = 33, .n = value_n, .k = wy.dk }, .{ .rows = 64, .n = value_n, .k = wy.dk },
    .{ .rows = 65, .n = value_n, .k = wy.dk }, .{ .rows = 129, .n = value_n, .k = wy.dk },
};

pub fn depth(_: c.Shape) usize {
    return wy.dk;
}

pub fn allocNormalized(a: std.mem.Allocator, rows: usize, seed: u64, strong: bool) !struct {
    q: []f32,
    k: []f32,
    v: []f32,
    gb: []f32,
    st: []f32,
} {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const q = try a.alloc(f32, rows * key_n);
    const k = try a.alloc(f32, rows * key_n);
    const v = try a.alloc(f32, rows * value_n);
    const gb = try a.alloc(f32, rows * wy.nv * 2);
    const st = try a.alloc(f32, state_n);
    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(wy.dk)));
    for (0..rows * wy.nk) |ri| {
        const qs = q[ri * wy.dk ..][0..wy.dk];
        const ks = k[ri * wy.dk ..][0..wy.dk];
        var qn: f32 = 0;
        var kn: f32 = 0;
        for (0..wy.dk) |cc| {
            qs[cc] = rng.float(f32) * 2 - 1;
            ks[cc] = rng.float(f32) * 2 - 1;
            qn += qs[cc] * qs[cc];
            kn += ks[cc] * ks[cc];
        }
        const qi = q_scale / @sqrt(qn + 1e-12);
        const ki = 1.0 / @sqrt(kn + 1e-12);
        for (0..wy.dk) |cc| {
            qs[cc] *= qi;
            ks[cc] *= ki;
        }
    }
    for (v) |*x| x.* = (rng.float(f32) * 2 - 1) * 0.5;
    for (st) |*x| x.* = (rng.float(f32) * 2 - 1) * 0.25;
    for (0..rows) |r| {
        for (0..wy.nv) |hv| {
            const gv: f32 = if (strong and (r % 8 == 0))
                @exp(-rng.float(f32) * 5.0 - 5.0)
            else
                0.85 + rng.float(f32) * 0.149;
            gb[(r * wy.nv + hv) * 2] = gv;
            gb[(r * wy.nv + hv) * 2 + 1] = rng.float(f32) * 0.5;
        }
    }
    return .{ .q = q, .k = k, .v = v, .gb = gb, .st = st };
}

pub fn fillRecurStress(q: []f32, k: []f32, v: []f32, gb: []f32, st: []f32, rows: usize) void {
    @memset(q, 0);
    @memset(k, 0);
    @memset(v, 0);
    for (0..rows) |r| {
        for (0..wy.nk) |hk| q[(r * wy.nk + hk) * wy.dk] = 1;
        for (0..wy.nv) |hv| {
            gb[(r * wy.nv + hv) * 2] = 1;
            gb[(r * wy.nv + hv) * 2 + 1] = if (r == 0) 1 else 0;
        }
    }
    for (0..wy.nk) |hk| @memset(k[hk * wy.dk ..][0..wy.dk], 1);
    for (0..wy.nv) |hv| @memset(v[hv * wy.dv ..][0..wy.dv], 66048);
    for (0..wy.nv * wy.dv) |row| {
        st[row * wy.dk] = 65536;
        @memset(st[row * wy.dk + 1 ..][0 .. wy.dk - 1], 1);
    }
}

pub fn fillStressOut(rows: usize, acc: c.Accum, order: g.Order, out: []f64) void {
    const y_count = rows * value_n;
    @memset(out[0..y_count], stress.recurReadout(acc, order));
    const first = stress.recurState(acc, order, 0);
    const rest = stress.recurState(acc, order, 1);
    for (out[y_count..], 0..) |*x, i| x.* = if (i % wy.dk == 0) first else rest;
}

pub const PrepFault = enum { none, swapped_keys };

pub const PrepCase = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    prep_fn: cuda.Function,
    fault: PrepFault = .none,
    rows: usize = 0,
    nc: u32 = 0,
    stress_fill: bool = false,
    ins: [4]u64 = @splat(0),
    outs: [5]u64 = @splat(0),
    lens: [5]usize = @splat(0),
    q_h: []f32 = &.{},
    k_h: []f32 = &.{},
    v_h: []f32 = &.{},
    gb_h: []f32 = &.{},

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, prep_fn: cuda.Function, fault: PrepFault) PrepCase {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .prep_fn = prep_fn, .fault = fault };
    }
    pub fn deinit(self: *PrepCase) void {
        self.arena.deinit();
        self.rig.deinit();
    }
    pub fn kernel(self: *PrepCase) g.Kernel {
        return .{ .spec = .{
            .name = if (self.fault == .swapped_keys) "control: CUDA fn_gdn_wy_prep swaps q and k" else "cuda fn_gdn_wy_prep",
            .accum = .f32,
            .depth = depth,
            .ops = 8,
            .out = .f32,
            .served = &prep_served,
            .tiles = .{ .{ .size = wy.chunk, .min = 1 }, .{ .size = value_n, .min = value_n, .step = value_n }, .{ .size = wy.dk, .min = wy.dk, .step = wy.dk } },
        }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }
    const vt = g.hooks(PrepCase);

    pub fn prepare(self: *PrepCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows < 1 or shape.rows > slab_rows or shape.n != value_n or shape.k != wy.dk) return false;
        self.rows = shape.rows;
        self.nc = wy.nChunks(shape.rows);
        self.stress_fill = fill == .stress;
        const data = try allocNormalized(self.arena.allocator(), shape.rows, seed, shape.rows >= 64);
        self.q_h = data.q;
        self.k_h = data.k;
        self.v_h = data.v;
        self.gb_h = data.gb;
        if (fill == .nonfinite) {
            for (0..shape.rows) |r| {
                @memset(self.k_h[(r * wy.nk + 0) * wy.dk ..][0..wy.dk], 1);
                self.gb_h[(r * wy.nv + 2) * 2 + 1] = if (r == 0) 1 else 0;
                self.gb_h[(r * wy.nv + 3) * 2 + 1] = if (r == 0) 1 else 0;
            }
            self.q_h[(1 * wy.nk + 0) * wy.dk] = std.math.nan(f32);
            self.v_h[(2 * wy.nv + 1) * wy.dv] = std.math.nan(f32);
            self.gb_h[(2 * wy.nv + 1) * 2 + 1] = 1;
            self.v_h[(0 * wy.nv + 2) * wy.dv] = std.math.inf(f32);
            self.v_h[(0 * wy.nv + 3) * wy.dv] = -std.math.inf(f32);
        }
        if (fill == .stress) {
            @memset(self.q_h, 1);
            @memset(self.v_h, 0);
            for (0..shape.rows) |r| {
                for (0..wy.nk) |hk| {
                    self.k_h[(r * wy.nk + hk) * wy.dk] = 65536;
                    @memset(self.k_h[(r * wy.nk + hk) * wy.dk + 1 ..][0 .. wy.dk - 1], 1);
                }
                for (0..wy.nv) |hv| {
                    self.gb_h[(r * wy.nv + hv) * 2] = 1;
                    self.gb_h[(r * wy.nv + hv) * 2 + 1] = 0;
                }
            }
        }
        self.ins[0] = try self.rig.input(std.mem.sliceAsBytes(self.q_h));
        self.ins[1] = try self.rig.input(std.mem.sliceAsBytes(self.k_h));
        self.ins[2] = try self.rig.input(std.mem.sliceAsBytes(self.v_h));
        self.ins[3] = try self.rig.input(std.mem.sliceAsBytes(self.gb_h));
        const hdr: usize = @as(usize, self.nc) * wy.nv;
        self.lens = .{ hdr * wy.chunk * wy.dk, hdr * wy.chunk * wy.dv, hdr * wy.chunk * wy.chunk, hdr * wy.chunk, hdr };
        for (self.lens, &self.outs) |elems, *ptr| ptr.* = try self.rig.output(elems * 4);
        return true;
    }

    pub fn run(self: *PrepCase) !void {
        const swapped = self.fault == .swapped_keys;
        var p: cuda.Args = .{};
        p.add(self.ins[@intFromBool(swapped)]);
        p.add(self.ins[@intFromBool(!swapped)]);
        p.add(self.ins[2]);
        p.add(self.ins[3]);
        for (self.outs) |ptr| p.add(ptr);
        p.add(@as(c_int, @intCast(self.nc)));
        p.add(@as(c_int, @intCast(self.rows)));
        try cuda.launch.launch(self.prep_fn, .{ .grid = .{ .x = self.nc, .y = wy.nv }, .block = .{ .x = 256 } }, self.rig.s, &p);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *PrepCase) usize {
        var n: usize = 0;
        for (self.lens) |l| n += l;
        return n;
    }

    fn prepStress(self: *PrepCase, acc: c.Accum, order: g.Order, out: []f64) void {
        @memset(out, 0);
        const m_off = self.lens[0] + self.lens[1];
        const m_sl = out[m_off .. m_off + self.lens[2]];
        const dot = stress.prepDot(acc, order);
        for (0..self.nc) |ci| {
            const L = @min(wy.chunk, self.rows - ci * wy.chunk);
            for (0..wy.nv) |hv| {
                const chv = ci * wy.nv + hv;
                for (0..L) |t| for (0..t + 1) |s| {
                    m_sl[(chv * wy.chunk + t) * wy.chunk + s] = dot;
                };
            }
        }
    }

    pub fn reference(self: *PrepCase, want: []f64, mag: []f64) !void {
        if (self.stress_fill) {
            self.prepStress(.none, .sequential, want);
            for (mag, want) |*m, w| m.* = @abs(w);
            return;
        }
        const a = self.arena.allocator();
        const q64 = try a.alloc(f64, self.q_h.len);
        const k64 = try a.alloc(f64, self.k_h.len);
        const v64 = try a.alloc(f64, self.v_h.len);
        const gb64 = try a.alloc(f64, self.gb_h.len);
        for (q64, self.q_h) |*d, s| d.* = s;
        for (k64, self.k_h) |*d, s| d.* = s;
        for (v64, self.v_h) |*d, s| d.* = s;
        for (gb64, self.gb_h) |*d, s| d.* = s;
        const o1 = self.lens[0];
        const o2 = o1 + self.lens[1];
        const o3 = o2 + self.lens[2];
        const o4 = o3 + self.lens[3];
        wy.prepRef(f64, q64, k64, v64, gb64, self.rows, want[0..o1], want[o1..o2], want[o2..o3], want[o3..o4], want[o4..]);
        for (mag, want) |*m, w| m.* = @abs(w) + 1.0;
    }

    pub fn bounds(self: *PrepCase, want: []const f64, mag: []const f64, allow: []f64) !void {
        if (self.stress_fill) return;
        for (allow, want, mag) |*l, w, m| l.* = @max(l.*, 2e-4 * (@abs(w) + m));
        const last_c = self.nc - 1;
        const tail_l = self.rows - last_c * wy.chunk;
        if (tail_l < wy.chunk) {
            const o1 = self.lens[0];
            const o2 = o1 + self.lens[1];
            for (0..wy.nv) |hv| {
                const chv = last_c * wy.nv + hv;
                for (tail_l..wy.chunk) |s| {
                    for (0..wy.dk) |cc| {
                        allow[(chv * wy.chunk + s) * wy.dk + cc] = 1e-30;
                        allow[o1 + (chv * wy.chunk + s) * wy.dv + cc] = 1e-30;
                    }
                    for (0..wy.chunk) |col| allow[o2 + (chv * wy.chunk + s) * wy.chunk + col] = 1e-30;
                }
            }
        }
    }

    pub fn simulate(self: *PrepCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (!self.stress_fill) return error.InvalidWitness;
        self.prepStress(acc, order, out);
    }
};
