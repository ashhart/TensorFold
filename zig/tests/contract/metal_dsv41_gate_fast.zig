//! DeepSeek-V4.1 vectorized multi-row router gate (`dsv41_gate_fast_r{1,2,4}`) under Gates 1-4 + planted controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const rows_mod = contract.rows;
const gf = tf.dsv41_metal.gate_fast;
const base = "dsv41 gate fast ";

pub const Variant = struct { bf16_w: bool = true, ctl: u8 = 0 };

fn depth(s: c.Shape) usize {
    return (s.k + 31) / 32 + 8;
}

const served = [_]c.Shape{
    .{ .rows = 16, .n = 384, .k = 5120 },
    .{ .rows = 1, .n = 384, .k = 5120 },
    .{ .rows = 2, .n = 384, .k = 5120 },
    .{ .rows = 3, .n = 384, .k = 5120 },
    .{ .rows = 4, .n = 384, .k = 5120 },
    .{ .rows = 5, .n = 384, .k = 5120 },
    .{ .rows = 18, .n = 384, .k = 5120 },
    .{ .rows = 4, .n = 384, .k = 1088 },
    .{ .rows = 3, .n = 13, .k = 131 },
    .{ .rows = 2, .n = 7, .k = 97 },
};

pub fn spec(name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .out = .f32,
        .tiles = .{ .{ .size = 4 }, .{ .size = 4 }, .{ .size = 128 } },
        .served = &served,
    };
}

pub const Proj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: gf.Pipelines,
    shape: c.Shape = undefined,
    xh: []u16 = &.{},
    wh: []u16 = &.{},
    x: rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    y: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        var p: Proj = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = undefined };
        if (v.ctl == 0) {
            p.pipes = try gf.Pipelines.load(device);
        } else {
            const text = try std.fmt.allocPrint(a, "#define TF_GATE_CTL {d}\n{s}", .{ v.ctl, sources.dsv41.gate_fast });
            defer a.free(text);
            p.pipes = try gf.Pipelines.loadSource(device, text);
        }
        return p;
    }

    pub fn deinit(p: *Proj) void {
        p.drop();
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Proj) void {
        p.a.free(p.xh);
        p.a.free(p.wh);
        p.xh = &.{};
        p.wh = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *Proj) g.Kernel {
        const control: ?g.Gate = switch (p.v.ctl) {
            1, 3 => .shapes,
            2 => .sums,
            4 => .repeat,
            else => null,
        };
        return .{ .spec = spec(p.name), .ctx = p, .vt = &vt, .control = control };
    }

    const vt = g.hooks(Proj);

    fn encodeW(p: *const Proj, v: f32) u16 {
        return if (p.v.bf16_w) c.toBf16(v) else @bitCast(@as(f16, @floatCast(v)));
    }

    fn decodeW(p: *const Proj, u: u16) f32 {
        return if (p.v.bf16_w) c.fromBf16(u) else @floatCast(@as(f16, @bitCast(u)));
    }

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        p.shape = shape;
        p.xh = try p.a.alloc(u16, shape.rows * shape.k);
        p.wh = try p.a.alloc(u16, shape.n * shape.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        switch (fill) {
            .random, .nonfinite => {
                for (p.wh) |*w| w.* = p.encodeW((rng.float(f32) - 0.5) * 2.0);
                for (p.xh, 0..) |*v, i| v.* = if (i % 29 == 0) 0 else c.toBf16(rng.float(f32) * 4.0 - 2.0);
                if (fill == .nonfinite) {
                    const k = shape.k;
                    const pts = [_][2]usize{ .{ 0, k / 3 }, .{ 1, k / 2 }, .{ 2, k - 1 }, .{ 3, 0 }, .{ 3, k - 1 } };
                    const vals = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), std.math.inf(f32), -std.math.inf(f32) };
                    for (pts, vals) |pt, val| if (pt[0] < shape.rows) {
                        p.xh[pt[0] * k + pt[1]] = c.toBf16(val);
                    };
                }
            },
            .stress => {
                const k = shape.k;
                const h = k / 2;
                const xmax: u32 = @min(255, ((1 << 24) - 1) / (8 * @as(u32, @intCast(@max(k, 1)))));
                for (0..shape.n) |j| {
                    for (0..h) |i| {
                        const q: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 8));
                        p.wh[j * k + i] = p.encodeW(q);
                        p.wh[j * k + h + i] = p.encodeW(-q);
                    }
                    if (k % 2 == 1) p.wh[j * k + k - 1] = 0;
                }
                for (0..shape.rows) |r| {
                    for (0..h) |i| {
                        const v = 1 + rng.uintLessThan(u32, @max(xmax, 1));
                        p.xh[r * k + i] = c.toBf16(@floatFromInt(v));
                        p.xh[r * k + h + i] = c.toBf16(@floatFromInt(v + @intFromBool(i < 8)));
                    }
                    if (k % 2 == 1) p.xh[r * k + k - 1] = 0;
                }
            },
        }
        p.x = try p.rig.input(std.mem.sliceAsBytes(p.xh));
        p.w = try p.rig.input(std.mem.sliceAsBytes(p.wh));
        p.y = try p.rig.output(shape.rows * shape.n * 4);
        return true;
    }

    pub fn run(p: *Proj) !void {
        const pass = p.rig.begin();
        gf.encode(&p.pipes, pass.e, .{ .buf = p.x.buf, .off = p.x.off }, .{ .buf = p.w.buf, .off = p.w.off }, .{ .buf = p.y.buf, .off = p.y.off }, .{
            .rows = @intCast(p.shape.rows),
            .k = @intCast(p.shape.k),
            .n = @intCast(p.shape.n),
            .x_stride = @intCast(p.shape.k),
            .bf16_w = @intFromBool(p.v.bf16_w),
        });
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        const s = p.shape;
        for (0..s.rows) |r| for (0..s.n) |j| {
            var exact: f64 = 0;
            var m: f64 = 0;
            for (0..s.k) |i| {
                const prod = @as(f64, c.fromBf16(p.xh[r * s.k + i])) * @as(f64, p.decodeW(p.wh[j * s.k + i]));
                exact += prod;
                m += @abs(prod);
            }
            want[r * s.n + j] = exact;
            mag[r * s.n + j] = m;
        };
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        const s = p.shape;
        const t = try p.a.alloc(f64, s.k);
        defer p.a.free(t);
        for (0..s.rows) |r| for (0..s.n) |j| {
            var exact: f64 = 0;
            for (0..s.k) |i| {
                t[i] = @as(f64, c.fromBf16(p.xh[r * s.k + i])) * @as(f64, p.decodeW(p.wh[j * s.k + i]));
                exact += t[i];
            }
            const whole = rows_mod.sumIn(acc, order, t);
            const strided = rows_mod.sumIn(acc, .strided, t);
            out[r * s.n + j] = if (!std.math.isFinite(whole) or @abs(strided - exact) < @abs(whole - exact)) strided else whole;
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .bf16_w = true }, .name = base ++ "dsv41_gate_fast bf16" },
        .{ .v = .{ .bf16_w = false }, .name = base ++ "dsv41_gate_fast f16" },
        .{ .v = .{ .bf16_w = true, .ctl = 1 }, .name = base ++ "control: dropped K block and tail" },
        .{ .v = .{ .bf16_w = true, .ctl = 2 }, .name = base ++ "control: fp16 accumulator" },
        .{ .v = .{ .bf16_w = false, .ctl = 3 }, .name = base ++ "control: wrong weight dtype decode" },
        .{ .v = .{ .bf16_w = true, .ctl = 4 }, .name = base ++ "control: OOB write past rows*n" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Proj);
            errdefer a.destroy(p);
            p.* = try Proj.init(a, device, queue, entry.v, entry.name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
