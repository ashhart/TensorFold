//! FITQ 2.0 on the EXL3 kernels under the contract on CUDA: dense layers of 4, 6 and 8 bits, and their groups.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_fitq2_ref.zig");
const experts = @import("contract_fitq2_experts.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const exl3 = cuda.exl3;

const sh = ref.sh;
/// 4 warps with and without a K split, 8 warps, more rows than one pass takes; 2 rows pin the 2-warp kernels.
const served = [_]c.Shape{ sh(3, 256, 512), sh(1, 1024, 2048), sh(2, 256, 512), sh(16, 1024, 512), sh(17, 256, 1024), sh(1, 8192, 1024), sh(40, 512, 256) };
const group_served = [_]c.Shape{ sh(3, 256, 512), sh(1, 1024, 2048), sh(16, 8192, 1024) };

fn depth(s: c.Shape) usize {
    return s.k + 64;
}
fn noSums(_: c.Shape) usize {
    return 0;
}

const Fault = enum { none, unpaired, unsigned, swapped, unbiased, folded };

pub const Dense = struct {
    rig: rig_.Rig,
    lin: *exl3.Linear,
    halves: u32,
    group: bool = false,
    readback: bool = false, // rows of a few inputs whose sums are exact: every output's bits are known
    fault: Fault = .none,
    shape: c.Shape = undefined,
    mats: [2]ref.Matrix = @splat(.{}),
    rows: []f32 = &.{}, // [members][n], the reader's s_row
    svh: []f32 = &.{}, // [members][n], what the kernel takes: s_row with the output's sign
    bias: []u16 = &.{}, // fp16 [members][n]
    suh: []u16 = &.{},
    xs: []u16 = &.{},
    ws: [2]exl3.Weight = undefined,
    x: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    xh: u64 = 0,
    z: u64 = 0,
    counters: u64 = 0,
    msg: [120]u8 = undefined,

    const vt = g.hooks(Dense);

    fn members(self: *const Dense) usize {
        return if (self.group) 2 else 1;
    }

    pub fn kernel(self: *Dense) g.Kernel {
        const name = switch (self.fault) {
            .unpaired => "control: FITQ 2.0 dense tiles left in their stored word order",
            .unsigned => "control: FITQ 2.0 dense outputs without their signs",
            .swapped => "control: FITQ 2.0 group with a member's scales swapped",
            .unbiased => "control: FITQ 2.0 dense outputs without their bias",
            .folded => "control: FITQ 2.0 weights read back under one folded scale",
            .none => if (self.readback) switch (self.halves - ref.fitq) {
                8 => "cuda FITQ 2.0 weights read back from raw inputs, 4 bits",
                12 => "cuda FITQ 2.0 weights read back from raw inputs, 6 bits",
                else => "cuda FITQ 2.0 weights read back from raw inputs, plain8",
            } else if (self.group) "cuda FITQ 2.0 projection groups tf_exl3_group_72_2_4 / _8" else switch (self.halves - ref.fitq) {
                8 => "cuda FITQ 2.0 dense tf_exl3_linear_72_2 (4 bits)",
                12 => "cuda FITQ 2.0 dense tf_exl3_linear_76_2 (6 bits)",
                else => "cuda FITQ 2.0 plain8 tf_exl3_linear_80_2",
            },
        };
        const rows = [3]c.Tile{ .{ .size = 16 }, .{}, .{} };
        const spec: c.Spec = if (self.group) .{
            .name = name,
            .accum = .none,
            .depth = noSums,
            .out = .f32,
            .replaces = "each member's tf_exl3_linear_72_2",
            .nan = .{ .stated = "the members' own bytes: a NaN and both infinities in x reach the outputs as theirs do" },
            .served = &group_served,
        } else if (self.readback) .{
            .name = name,
            .accum = .none,
            .depth = noSums,
            .out = .f32,
            .nan = .{ .stated = "a row with a NaN is all NaN; every other row keeps the format's bits" },
            .served = &served,
        } else .{
            .name = name,
            .accum = .f32,
            .depth = depth,
            .ops = 4,
            .out = .f32,
            .tiles = rows,
            .served = &served,
            .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "K sums of rotated fp16 rows: gate 4 proves fp16's overflow alone" },
        };
        return .{ .spec = spec, .ctx = self, .vt = if (self.group) &group_vt else if (self.readback) &read_vt else &vt, .control = if (self.fault == .none) null else .shapes };
    }

    const read_vt = blk: {
        var v = g.hooks(Dense);
        v.check = struct {
            fn f(ctx: *anyopaque, _: g.Gate) anyerror!?[]const u8 {
                return @as(*Dense, @ptrCast(@alignCast(ctx))).reads();
            }
        }.f;
        break :blk v;
    };

    const group_vt = blk: {
        var v = g.hooks(Dense);
        v.check = struct {
            fn f(ctx: *anyopaque, _: g.Gate) anyerror!?[]const u8 {
                return @as(*Dense, @ptrCast(@alignCast(ctx))).same();
            }
        }.f;
        break :blk v;
    };

    fn drop(self: *Dense) void {
        const a = self.rig.gpu.gpa;
        for (&self.mats) |*m| m.deinit(a);
        a.free(self.rows);
        a.free(self.svh);
        a.free(self.bias);
        a.free(self.suh);
        a.free(self.xs);
        self.rows = &.{};
        self.svh = &.{};
        self.bias = &.{};
        self.suh = &.{};
        self.xs = &.{};
    }

    pub fn deinit(self: *Dense) void {
        self.drop();
        self.rig.deinit();
    }

    /// x bf16 in [-1, 1); stress: one input a block, rotated to 4,096, so every K sum passes fp16's range.
    pub fn prepare(self: *Dense, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.k % 128 != 0 or s.n % 128 != 0) return false;
        const a = self.rig.gpu.gpa;
        self.drop();
        self.rig.reset();
        self.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const plain = self.halves == ref.fitq + 16;
        self.rows = try a.alloc(f32, self.members() * s.n);
        self.svh = try a.alloc(f32, self.rows.len);
        ref.scales(rng, self.svh);
        for (self.rows, self.svh) |*r, *v| {
            r.* = @abs(v.*);
            if (plain) v.* = r.*;
        }
        self.bias = try a.alloc(u16, self.rows.len);
        for (self.bias) |*v| v.* = if (s.rows == 1) 0 else ref.bitsOf(rng.float(f32) * 8 - 4); // one row: no bias at all
        const bias = try self.rig.input(std.mem.sliceAsBytes(self.bias));
        const sent = try a.dupe(f32, self.svh);
        defer a.free(sent);
        if (self.fault == .unsigned) for (sent) |*v| {
            v.* = @abs(v.*);
        };
        self.suh = try a.alloc(u16, s.k);
        const suh = self.suh;
        ref.signs(rng, suh);
        if (fill == .stress) @memset(suh, 0x3c00);
        var zb: usize = 16;
        var cb: usize = 16;
        for (self.mats[0..self.members()], 0..) |*m, i| {
            m.* = try ref.Matrix.random(a, rng, self.halves, s.k, s.n, self.fault != .unpaired);
            const from = if (self.fault == .swapped) 0 else i;
            self.ws[i] = try exl3.fitq2_tiles.weight(&ref.record(self.halves, s.k, s.n), .{ .trellis = .{ .ptr = try self.rig.input(std.mem.sliceAsBytes(m.words)), .bytes = m.words.len * 4 }, .suh = .{ .ptr = try self.rig.input(std.mem.sliceAsBytes(suh)), .bytes = s.k * 2 }, .svh = .{ .ptr = try self.rig.input(std.mem.sliceAsBytes(sent[from * s.n ..][0..s.n])), .bytes = s.n * 4 }, .bias = if (s.rows == 1 or self.fault == .unbiased) .{} else .{ .ptr = bias + i * s.n * 2, .bytes = s.n * 2 }, .k = s.k, .n = s.n });
            if (s.rows == 2 and !self.group) {
                self.ws[i].sk = 1;
                self.ws[i].wk = 2;
            }
            zb += exl3.Linear.zBytes(self.ws[i], 128);
            cb += exl3.Linear.counterBytes(self.ws[i]);
        }
        self.xs = try a.alloc(u16, s.rows * s.k);
        const x = self.xs;
        for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        if (fill == .nonfinite and s.rows > 2) {
            x[s.k + 3] = 0x7fc0;
            x[2 * s.k + 5] = 0x7f80;
            x[2 * s.k + 200] = 0xff80;
        }
        if (fill == .stress) for (x, 0..) |*v, i| {
            v.* = if (i % 128 == 0) c.toBf16(46336) else 0;
        };
        if (self.readback) for (0..s.rows) |r| { // Walsh rows less the input signs: 0x3db5 rotates to 1, 0x3d80 to 0.707
            const row = x[r * s.k ..][0..s.k];
            const on = 1 + r % @min(4, s.k / 128); // inputs probed, each in its own block
            const first = rng.uintLessThan(usize, s.k / 128);
            @memset(row, 0);
            for (0..on) |q| {
                const b = 128 * ((first + q) % (s.k / 128));
                const p = rng.uintLessThan(usize, 128);
                const value: u16 = if (q % 2 == 0) 0x3db5 else 0x3d80;
                for (row[b..][0..128], suh[b..][0..128], 0..) |*v, sign, i| v.* = value | (sign & 0x8000) ^ @as(u16, @intCast(@popCount(p & i) & 1)) << 15;
            }
            if (fill == .nonfinite and r == 1) row[3] = 0x7fc0;
        };
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.out = try self.rig.output(self.count() * 4);
        self.base = try self.rig.scratch(self.count() * 4);
        self.xh = try self.rig.scratch(self.members() * s.rows * s.k * 2);
        self.z = try self.rig.scratch(zb);
        self.counters = try self.rig.scratch(cb);
        return true;
    }

    fn alone(self: *Dense, y: u64) !void {
        const s = self.shape;
        for (self.ws[0..self.members()], 0..) |w, i| {
            var own = w;
            if (self.fault == .swapped) {
                own.svh = try self.rig.input(std.mem.sliceAsBytes(self.svh[i * s.n ..][0..s.n]));
                own.fitq.?.svh.ptr = own.svh;
            }
            try self.lin.matmul(self.rig.s, own, self.x, .bf16, s.rows, y + i * s.rows * s.n * 4, .f32, self.xh, self.z, self.counters);
        }
    }

    pub fn run(self: *Dense) !void {
        const s = self.shape;
        if (self.group) {
            if (!exl3.groupable(&self.ws, s.rows)) return error.NotGroupable;
            try self.lin.matmulGroup(self.rig.s, &self.ws, self.x, .bf16, s.rows, &.{ self.out, self.out + s.rows * s.n * 4 }, .f32, self.xh, self.z, self.counters);
        } else try self.alone(self.out);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Dense) ![]const u8 {
        try self.alone(self.base);
        return self.rig.bytes(self.base, self.count() * 4);
    }

    fn same(self: *Dense) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (std.mem.indexOfDiff(u8, got, try self.replaced())) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from the members' own", .{ at, got.len });
        for (0..self.count()) |i| if (!std.math.isFinite(c.read(.f32, got, i))) return null;
        return "no output is non-finite: the planted values prove nothing";
    }

    pub fn count(self: *Dense) usize {
        return self.members() * self.shape.rows * self.shape.n;
    }

    /// Every output, bit for bit: FITQ's `s_row * unit * sum` over a row's inputs; for one input, the reader's weight.
    fn reads(self: *Dense) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const s = self.shape;
        const plain = self.halves == ref.fitq + 16;
        const x = try a.alloc(f64, s.k);
        defer a.free(x);
        const got = try self.rig.outputBytes();
        for (0..s.rows) |r| {
            ref.rotated(self.xs[r * s.k ..][0..s.k], self.suh, x);
            const nan = for (x) |v| {
                if (std.math.isNan(v)) break true;
            } else false;
            if (nan) {
                for (0..s.n) |j| if (!std.math.isNan(c.read(.f32, got, r * s.n + j))) return try std.fmt.bufPrint(&self.msg, "row {d} has a NaN and output {d} is a number", .{ r, j });
                continue;
            }
            for (0..s.n / 128) |b| {
                var v: [128]f32 = undefined;
                for (&v, b * 128..) |*o, j| {
                    var sum: f64 = 0;
                    var on: usize = 0;
                    var one: ?usize = null;
                    for (x, 0..) |in, i| if (in != 0) {
                        sum += in * self.mats[0].w[i * s.n + j];
                        on += 1;
                        one = if (in == 1) i else null;
                    };
                    const exact: f32 = @floatCast(sum);
                    if (exact != sum or on == 0) return "a row's sum is not exact";
                    const unit = ref.unit(self.halves);
                    o.* = if (self.fault == .folded) exact * (unit * self.rows[j]) else (exact * unit) * self.rows[j];
                    if (self.fault == .none and on == 1 and one != null) {
                        const w = ref.weight(self.halves, self.mats[0].q[one.? * s.n + j], self.rows[j]);
                        if (@as(u32, @bitCast(w)) != @as(u32, @bitCast(o.*))) return "one input does not give the reader's weight";
                    }
                }
                if (!plain) ref.walsh(&v);
                for (v, b * 128..) |w, j| {
                    var want = if (plain) w else std.math.copysign(ref.had, self.svh[j]) * w;
                    if (s.rows > 1) want += @floatCast(ref.f16Of(self.bias[j]));
                    const bits = std.mem.readInt(u32, got[(r * s.n + j) * 4 ..][0..4], .little);
                    if (bits != @as(u32, @bitCast(want))) return try std.fmt.bufPrint(&self.msg, "row {d}, output {d}: 0x{x:0>8} where the format gives 0x{x:0>8}", .{ r, j, bits, @as(u32, @bitCast(want)) });
                }
            }
        }
        return null;
    }

    /// The layer from x and the reader's own weights, in float64; with `acc`, the kernel's K sums in that accumulator.
    fn outputs(self: *Dense, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const s = self.shape;
        const both = try a.alloc(f64, 2 * s.k);
        defer a.free(both);
        const x, const t = .{ both[0..s.k], both[s.k..] };
        const plain = self.halves == ref.fitq + 16;
        for (0..s.rows) |r| {
            const row = want[r * s.n ..][0..s.n];
            ref.rotated(self.xs[r * s.k ..][0..s.k], self.suh, x);
            for (row, 0..) |*o, j| {
                var sum: f64 = 0;
                var abs: f64 = 0;
                for (t, x, 0..) |*v, in, i| {
                    const m = &self.mats[0];
                    v.* = in * if (acc == null) ref.weight(self.halves, m.q[i * s.n + j], self.rows[j]) else m.w[i * s.n + j];
                    sum += v.*;
                    abs += @abs(v.*);
                }
                o.* = if (acc) |ac| contract.rows.sumIn(ac, order, t) else sum;
                if (mag) |m| m[r * s.n + j] = abs;
            }
            const sizes = if (mag) |m| m[r * s.n ..][0..s.n] else null;
            if (acc != null) for (row, self.rows) |*o, v| {
                o.* *= @as(f64, ref.unit(self.halves)) * v;
            };
            if (!plain) ref.finish(row, sizes, self.svh);
            for (row, self.bias[0..s.n], 0..) |*o, b, j| {
                o.* += ref.f16Of(b);
                if (sizes) |m| m[j] += @abs(ref.f16Of(b));
            }
        }
    }

    pub fn reference(self: *Dense, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(self: *Dense, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    lin: exl3.Linear,
    dense: [12]Dense,
    experts: *experts.Set,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.lin = try exl3.Linear.load(gpu.d);
        errdefer self.lin.unload();
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        const h = ref.fitq;
        self.dense = .{
            .{ .rig = rig, .lin = &self.lin, .halves = h + 8 },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 12 },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 16 },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 8, .group = true },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 8, .fault = .unpaired },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 12, .fault = .unsigned },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 8, .group = true, .fault = .swapped },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 16, .fault = .unbiased },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 8, .readback = true },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 12, .readback = true },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 16, .readback = true },
            .{ .rig = rig, .lin = &self.lin, .halves = h + 8, .readback = true, .fault = .folded },
        };
        for (&self.dense) |*k| try kernels.append(a, k.kernel());
        self.experts = try experts.Set.init(gpu, s, a, kernels);
        return self;
    }

    pub fn deinit(self: *Set) void {
        self.experts.deinit();
        for (&self.dense) |*k| k.deinit();
        self.lin.unload();
        self.a.destroy(self);
    }
};
