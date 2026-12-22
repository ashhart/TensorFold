//! CUDA contract cases for NemoChonk vision bidirectional FlashAttention across admitted patch grids.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows_mod = core.contract.rows;

const AttnArgs = extern struct { N: u32, H: u32, scale: f32 };
const head_dim: usize = 128;
const vec_lanes: usize = 4;
const vec_chunks: usize = head_dim / vec_lanes;
const Vec4 = @Vector(vec_lanes, f64);
const RowVec = [vec_chunks]Vec4;

pub const Fault = enum { none, omit_block, drop_nan, fp16_sum };

pub const Desc = struct {
    fault: Fault = .none,
};

pub const descs = [_]Desc{
    .{},
    .{ .fault = .omit_block },
    .{ .fault = .drop_nan },
    .{ .fault = .fp16_sum },
};

fn attnDepth(sh: c.Shape) usize {
    return head_dim + sh.rows + 12;
}

pub const Case = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    func: cuda.Function,
    desc: Desc,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    scale: f32 = 1.0 / @sqrt(@as(f32, 128.0)),
    qh: []u16 = &.{},
    kh: []u16 = &.{},
    vh: []u16 = &.{},
    p_q: u64 = 0,
    p_k: u64 = 0,
    p_v: u64 = 0,
    p_o: u64 = 0,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, mod: cuda.Module, ctl: cuda.Module, desc: Desc) !Case {
        const sym: [:0]const u8 = switch (desc.fault) {
            .drop_nan => "tf_ctl_nc_vis_attn_fmax_nan",
            .fp16_sum => "tf_ctl_nc_vis_attn_fp16_dot",
            else => "nc_vis_attn",
        };
        const m = if (desc.fault == .drop_nan or desc.fault == .fp16_sum) ctl else mod;
        return .{
            .rig = .{ .gpu = gpu, .s = s },
            .arena = .init(gpu.gpa),
            .func = try m.function(sym),
            .desc = desc,
        };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.desc.fault) {
            .none => "nc_vision nc_vis_attn",
            .omit_block => "control nc_vision nc_vis_attn omits final head block",
            .drop_nan => "control nc_vision nc_vis_attn drops NaN via fmaxf",
            .fp16_sum => "control nc_vision nc_vis_attn sums scores in fp16",
        };
        return .{
            .name = name,
            .accum = .f32,
            .depth = attnDepth,
            .ops = 16,
            .out = .bf16,
            .tiles = .{ .{}, .{ .size = 4, .step = 1, .min = 1 }, .{} },
            .served = &.{
                .{ .rows = 16, .n = 16, .k = 128 },
                .{ .rows = 1, .n = 16, .k = 128 },
                .{ .rows = 3, .n = 16, .k = 128 },
                .{ .rows = 4, .n = 16, .k = 128 },
                .{ .rows = 5, .n = 16, .k = 128 },
                .{ .rows = 220, .n = 16, .k = 128 },
                .{ .rows = 64, .n = 64, .k = 128 },
                .{ .rows = 1024, .n = 16, .k = 128 },
                .{ .rows = 5724, .n = 2, .k = 128 },
                .{ .rows = 12100, .n = 2, .k = 128 },
            },
        };
    }

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        const ctl_gate: ?g.Gate = switch (self.desc.fault) {
            .none => null,
            .omit_block => .shapes,
            .drop_nan => .nonfinite,
            .fp16_sum => .sums,
        };
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = ctl_gate };
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n * head_dim;
    }

    pub fn prepare(self: *Case, sh: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (sh.rows == 0 or sh.n == 0 or sh.k != head_dim) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        self.shape = sh;
        self.fill = fill;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = sh.rows;
        const h = sh.n;
        const tot = h * n * head_dim;
        self.qh = try a.alloc(u16, tot);
        self.kh = try a.alloc(u16, tot);
        self.vh = try a.alloc(u16, tot);
        self.scale = if (fill == .stress) 0.0625 else 1.0 / @sqrt(@as(f32, 128.0));
        if (fill == .stress) {
            @memset(self.kh, 0);
            for (0..h) |hi| {
                for (0..n) |r| {
                    const qb = (hi * n + r) * head_dim;
                    for (0..head_dim) |d| self.qh[qb + d] = c.toBf16(if (d == 63) 16.0 else 1024.0);
                    const vb = (hi * n + r) * head_dim;
                    @memset(self.vh[vb..][0..head_dim], c.toBf16(if (r == 0) 1.0 else -1.0));
                }
                const k0 = (hi * n) * head_dim;
                for (0..32) |d| self.kh[k0 + d] = c.toBf16(256.0);
                self.kh[k0 + 63] = c.toBf16(8.0);
                for (64..96) |d| self.kh[k0 + d] = c.toBf16(-256.0);
            }
        } else {
            for (self.qh) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
            for (self.kh) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
            for (self.vh) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
            if (fill == .nonfinite) {
                self.qh[0] = c.toBf16(std.math.nan(f32));
                if (h > 1) {
                    for (0..n) |r| self.qh[(1 * n + r) * head_dim] = c.toBf16(1.0);
                    self.kh[(1 * n + 0) * head_dim] = c.toBf16(std.math.inf(f32));
                }
                if (h > 2 and n > 1) {
                    for (0..n) |r| self.qh[(2 * n + r) * head_dim] = c.toBf16(1.0);
                    self.kh[(2 * n + 0) * head_dim] = c.toBf16(-std.math.inf(f32));
                }
                if (h > 3) {
                    for (0..n) |r| {
                        self.qh[(3 * n + r) * head_dim] = c.toBf16(1.0);
                        self.kh[(3 * n + r) * head_dim] = c.toBf16(-std.math.inf(f32));
                    }
                }
                if (h > 4 and n > 1) {
                    const vb = (4 * n + 1) * head_dim;
                    self.vh[vb + 0] = c.toBf16(std.math.inf(f32));
                    self.vh[vb + 1] = c.toBf16(-std.math.inf(f32));
                    self.vh[vb + 2] = c.toBf16(std.math.nan(f32));
                }
            }
        }
        self.p_q = try self.rig.input(std.mem.sliceAsBytes(self.qh));
        self.p_k = try self.rig.input(std.mem.sliceAsBytes(self.kh));
        self.p_v = try self.rig.input(std.mem.sliceAsBytes(self.vh));
        self.p_o = try self.rig.output(tot * 2);
        return true;
    }

    pub fn run(self: *Case) !void {
        const omit = (self.desc.fault == .omit_block);
        const n_u: u32 = @intCast(self.shape.rows);
        const h_u: u32 = @intCast(self.shape.n);
        var gx: u32 = (h_u + 3) / 4;
        var gy: u32 = n_u;
        if (omit) {
            if (gx > 1) gx -= 1 else gy -= 1;
        }
        var args = cuda.Args{};
        args.add(self.p_q);
        args.add(self.p_k);
        args.add(self.p_v);
        args.add(self.p_o);
        args.add(AttnArgs{ .N = n_u, .H = h_u, .scale = self.scale });
        try cuda.launch.launch(self.func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 128 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    fn evalScalar(self: *Case, out: []f64, mag: ?[]f64, acc: c.Accum, order: g.Order) !void {
        const n = self.shape.rows;
        const h = self.shape.n;
        const sc_buf = try self.rig.gpu.gpa.alloc(f64, n);
        defer self.rig.gpu.gpa.free(sc_buf);
        const w_buf = try self.rig.gpu.gpa.alloc(f64, n);
        defer self.rig.gpu.gpa.free(w_buf);
        var terms: [head_dim]f64 = undefined;
        for (0..h) |hi| {
            const hbase = hi * n * head_dim;
            for (0..n) |r| {
                const qbase = hbase + r * head_dim;
                var max_sc: f64 = -std.math.inf(f64);
                var max_dot_abs: f64 = 0;
                for (0..n) |j| {
                    const kbase = hbase + j * head_dim;
                    var dot: f64 = 0;
                    var dabs: f64 = 0;
                    for (0..head_dim) |d| {
                        const qv: f64 = @as(f64, c.fromBf16(self.qh[qbase + d])) * self.scale;
                        const kv: f64 = c.fromBf16(self.kh[kbase + d]);
                        const p = qv * kv;
                        terms[d] = p;
                        dot += p;
                        dabs += @abs(p);
                    }
                    const sc = if (acc == .none) dot else rows_mod.sumIn(acc, order, &terms);
                    sc_buf[j] = sc;
                    if (std.math.isNan(sc) or std.math.isNan(max_sc)) max_sc = std.math.nan(f64) else max_sc = @max(max_sc, sc);
                    if (std.math.isFinite(dabs)) max_dot_abs = @max(max_dot_abs, dabs);
                }
                var sum_w: f64 = 0;
                for (0..n) |j| {
                    const w = if (sc_buf[j] == -std.math.inf(f64) and max_sc == -std.math.inf(f64)) 0.0 else @exp(sc_buf[j] - max_sc);
                    w_buf[j] = w;
                    sum_w += w;
                }
                const inv = 1.0 / sum_w;
                const obase = (r * h + hi) * head_dim;
                for (0..head_dim) |d| {
                    var acc_v: f64 = 0;
                    var abs_v: f64 = 0;
                    var max_v: f64 = 0;
                    for (0..n) |j| {
                        const vv: f64 = c.fromBf16(self.vh[hbase + j * head_dim + d]);
                        acc_v += w_buf[j] * vv;
                        if (std.math.isFinite(w_buf[j]) and std.math.isFinite(vv)) {
                            abs_v += w_buf[j] * @abs(vv);
                            max_v = @max(max_v, @abs(vv));
                        }
                    }
                    out[obase + d] = acc_v * inv;
                    if (mag) |m| m[obase + d] = (if (std.math.isFinite(inv)) abs_v * inv else 0) + max_v * max_dot_abs;
                }
            }
        }
    }

    const FiniteJob = struct {
        gpa: std.mem.Allocator,
        n: usize,
        h: usize,
        hi: usize,
        first: usize,
        stride: usize,
        qf: []const RowVec,
        kf: []const RowVec,
        vf: []const RowVec,
        v_max: *const RowVec,
        out: []f64,
        mag: ?[]f64,
        err: ?anyerror = null,

        pub fn run(j: *FiniteJob) void {
            j.work() catch |e| {
                j.err = e;
            };
        }

        fn work(j: *FiniteJob) !void {
            const n = j.n;
            const sc_buf = try j.gpa.alloc(f64, n);
            defer j.gpa.free(sc_buf);
            const w_buf = try j.gpa.alloc(f64, n);
            defer j.gpa.free(w_buf);
            var r = j.first;
            while (r < n) : (r += j.stride) {
                const qrow = j.qf[r];
                var max_sc: f64 = -std.math.inf(f64);
                var max_dot_abs: f64 = 0;
                for (0..n) |k_idx| {
                    const krow = j.kf[k_idx];
                    var d4: Vec4 = @splat(0);
                    var a4: Vec4 = @splat(0);
                    inline for (0..vec_chunks) |ci| {
                        const p = qrow[ci] * krow[ci];
                        d4 += p;
                        a4 += @abs(p);
                    }
                    const sc = @reduce(.Add, d4);
                    const dabs = @reduce(.Add, a4);
                    sc_buf[k_idx] = sc;
                    max_sc = @max(max_sc, sc);
                    max_dot_abs = @max(max_dot_abs, dabs);
                }
                var sum_w: f64 = 0;
                for (0..n) |k_idx| {
                    const w = @exp(sc_buf[k_idx] - max_sc);
                    w_buf[k_idx] = w;
                    sum_w += w;
                }
                const inv = 1.0 / sum_w;
                var acc_v: RowVec = @splat(@splat(0));
                var abs_v: RowVec = @splat(@splat(0));
                for (0..n) |k_idx| {
                    const w4: Vec4 = @splat(w_buf[k_idx]);
                    const vrow = j.vf[k_idx];
                    inline for (0..vec_chunks) |ci| {
                        acc_v[ci] += w4 * vrow[ci];
                        abs_v[ci] += w4 * @abs(vrow[ci]);
                    }
                }
                const obase = (r * j.h + j.hi) * head_dim;
                const inv4: Vec4 = @splat(inv);
                const mda4: Vec4 = @splat(max_dot_abs);
                inline for (0..vec_chunks) |ci| {
                    const o4: [vec_lanes]f64 = acc_v[ci] * inv4;
                    inline for (0..vec_lanes) |li| j.out[obase + ci * vec_lanes + li] = o4[li];
                    if (j.mag) |m| {
                        const m4: [vec_lanes]f64 = abs_v[ci] * inv4 + j.v_max[ci] * mda4;
                        inline for (0..vec_lanes) |li| m[obase + ci * vec_lanes + li] = m4[li];
                    }
                }
            }
        }
    };

    fn loadRows(src: []const u16, dst: []RowVec, scale: f64) void {
        for (dst, 0..) |*row, r| {
            const base = r * head_dim;
            inline for (0..vec_chunks) |ci| {
                var arr: [vec_lanes]f64 = undefined;
                inline for (0..vec_lanes) |li| arr[li] = @as(f64, c.fromBf16(src[base + ci * vec_lanes + li])) * scale;
                row[ci] = arr;
            }
        }
    }

    fn evalFiniteFast(self: *Case, out: []f64, mag: ?[]f64) !void {
        const gpa = self.rig.gpu.gpa;
        const n = self.shape.rows;
        const h = self.shape.n;
        const qf = try gpa.alloc(RowVec, n);
        defer gpa.free(qf);
        const kf = try gpa.alloc(RowVec, n);
        defer gpa.free(kf);
        const vf = try gpa.alloc(RowVec, n);
        defer gpa.free(vf);
        const rt = core.contract.reference_threads;
        const n_workers = if (n < 64) 1 else rt.count(rt.maximum, n);
        var jobs: [rt.maximum]FiniteJob = undefined;
        for (0..h) |hi| {
            const hbase = hi * n * head_dim;
            loadRows(self.qh[hbase..][0 .. n * head_dim], qf, self.scale);
            loadRows(self.kh[hbase..][0 .. n * head_dim], kf, 1.0);
            loadRows(self.vh[hbase..][0 .. n * head_dim], vf, 1.0);
            var v_max: RowVec = @splat(@splat(0));
            for (vf) |vrow| {
                inline for (0..vec_chunks) |ci| v_max[ci] = @max(v_max[ci], @abs(vrow[ci]));
            }
            for (jobs[0..n_workers], 0..) |*job, wi| {
                job.* = .{
                    .gpa = gpa,
                    .n = n,
                    .h = h,
                    .hi = hi,
                    .first = wi,
                    .stride = n_workers,
                    .qf = qf,
                    .kf = kf,
                    .vf = vf,
                    .v_max = &v_max,
                    .out = out,
                    .mag = mag,
                };
            }
            rt.run(FiniteJob, jobs[0..n_workers], .normal);
            for (jobs[0..n_workers]) |job| if (job.err) |e| return e;
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.fill == .nonfinite) {
            try self.evalScalar(want, mag, .none, .sequential);
        } else {
            try self.evalFiniteFast(want, mag);
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.evalScalar(out, null, acc, order);
    }
};
