//! CUDA contract for fn_head_xs_norm (group-64 sums and row L2 norm) through Gates 1-4.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;

fn xsDepth(s: c.Shape) usize {
    return s.k;
}

const xs_served = [_]c.Shape{
    .{ .rows = 1, .n = 32, .k = 2048 },
    .{ .rows = 17, .n = 40, .k = 2560 },
    .{ .rows = 65, .n = 40, .k = 2560 },
    .{ .rows = 128, .n = 32, .k = 2048 },
};

pub const XsNorm = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    rows: usize = 0,
    k: usize = 0,
    x_host: []u16 = &.{},
    x_dev: u64 = 0,
    xs_dev: u64 = 0,
    xn_dev: u64 = 0,

    pub fn deinit(self: *XsNorm) void {
        self.rig.gpu.gpa.free(self.x_host);
        self.rig.deinit();
    }

    const vt = g.hooks(XsNorm);

    pub fn kernel(self: *XsNorm) g.Kernel {
        return .{ .spec = .{
            .name = "cuda flashnext fn_head_xs_norm (group-64 sums and row L2 norm)",
            .accum = .f32,
            .depth = xsDepth,
            .ops = 2,
            .out = .f32,
            .nan = .propagate,
            .tiles = .{ .{ .size = 16, .min = 1 }, .{}, .{ .size = 64, .min = 64, .step = 64 } },
            .served = &xs_served,
        }, .ctx = self, .vt = &vt };
    }

    pub fn prepare(self: *XsNorm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        a.free(self.x_host);
        self.x_host = &.{};
        if (shape.rows == 0 or shape.rows > 128 or shape.k == 0 or shape.k % 64 != 0 or shape.n != shape.k / 64) return false;
        self.rows = shape.rows;
        self.k = shape.k;
        self.x_host = try a.alloc(u16, self.rows * self.k);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x78736e6d);
        const rng = prng.random();
        for (0..self.rows) |r| {
            const row = self.x_host[r * self.k ..][0..self.k];
            if (fill == .stress) {
                @memset(row, c.toBf16(1.0));
                row[0] = c.toBf16(2048.0);
            } else {
                for (row) |*v| v.* = c.toBf16(rng.float(f32) * 4.0 - 2.0);
            }
        }
        if (fill == .nonfinite) {
            self.x_host[0 * self.k + 3] = 0x7fc1;
            if (self.rows > 1) self.x_host[1 * self.k + 67] = 0x7f80;
            if (self.rows > 2) self.x_host[2 * self.k + 129] = 0xff80;
        }
        self.x_dev = try self.rig.input(std.mem.sliceAsBytes(self.x_host));
        self.xs_dev = try self.rig.output(self.rows * (self.k / 64) * 4);
        self.xn_dev = try self.rig.output(self.rows * 4);
        return true;
    }

    pub fn run(self: *XsNorm) !void {
        var a: cuda.Args = .{};
        a.add(self.x_dev);
        a.add(self.xs_dev);
        a.add(self.xn_dev);
        a.add(@as(c_int, @intCast(self.k)));
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.rows) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const XsNorm) usize {
        return self.rows * (self.k / 64 + 1);
    }

    pub fn reference(self: *XsNorm, want: []f64, mag: []f64) !void {
        const kg = self.k / 64;
        const xn_base = self.rows * kg;
        for (0..self.rows) |r| {
            var sq: f64 = 0;
            for (0..kg) |grp| {
                var s: f64 = 0;
                var m: f64 = 0;
                for (0..64) |i| {
                    const x: f64 = c.fromBf16(self.x_host[r * self.k + grp * 64 + i]);
                    s += x;
                    m += @abs(x);
                    sq += x * x;
                }
                want[r * kg + grp] = s;
                mag[r * kg + grp] = m;
            }
            want[xn_base + r] = @sqrt(sq);
            mag[xn_base + r] = @sqrt(sq);
        }
    }

    pub fn simulate(self: *XsNorm, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.gpu.gpa;
        const kg = self.k / 64;
        const xn_base = self.rows * kg;
        const terms = try a.alloc(f64, self.k);
        defer a.free(terms);
        for (0..self.rows) |r| {
            for (0..kg) |grp| {
                for (0..64) |i| terms[i] = c.fromBf16(self.x_host[r * self.k + grp * 64 + i]);
                out[r * kg + grp] = core.contract.rows.sumIn(acc, order, terms[0..64]);
            }
            for (0..self.k) |i| {
                const x: f64 = c.fromBf16(self.x_host[r * self.k + i]);
                terms[i] = switch (acc) {
                    .f32 => @as(f32, @floatCast(x * x)),
                    .f16 => @as(f16, @floatCast(x * x)),
                    .bf16 => c.fromBf16(c.toBf16(@floatCast(x * x))),
                    .none => x * x,
                };
            }
            out[xn_base + r] = @sqrt(core.contract.rows.sumIn(acc, order, terms[0..self.k]));
        }
    }
};
