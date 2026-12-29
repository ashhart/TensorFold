//! Hy4-flash lossless BF16 routed expert cases (`bf16_ops.metal`) for metal_hy4_bf16.zig.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const h = @import("metal_hy4.zig");
const bf16 = @import("metal_hy4_bf16.zig");

const c = contract.spec;
const g = contract.gates;

const ExpertArgs = extern struct {
    width: u32,
    inner: u32,
    experts: u32,
    pairs: u32,
    count: u32,
    picks: u32,
    swiglu_limit: f32,
    pad: u32 = 0,
};

fn depthK(s: c.Shape) usize {
    return s.k + 32;
}

pub const ExpKind = enum { up, down, nax_up, nax_down };
const exp_shapes = [_]c.Shape{ .{ .rows = 4, .n = 128, .k = 1024 }, .{ .rows = 1, .n = 64, .k = 128 } };
const exp_nax_shapes = [_]c.Shape{ .{ .rows = 18, .n = 64, .k = 1024 }, .{ .rows = 36, .n = 128, .k = 256 } };

pub const ExpertCase = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    kind: ExpKind,
    fault: ?bf16.Fault,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    w: []u16 = &.{},
    offsets: []i32 = &.{},
    order: []i32 = &.{},
    ids: []i32 = &.{},
    in: [5]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    const experts_n: usize = 2;
    const picks_n: usize = 2;
    const limit_v: f32 = 10.0;

    fn funOf(k: ExpKind) []const u8 {
        return switch (k) {
            .up => "tf_hy4_bf16_experts_up",
            .down => "tf_hy4_bf16_experts_down",
            .nax_up => "tf_hy4_bf16_nax_experts_up",
            .nax_down => "tf_hy4_bf16_nax_experts_down",
        };
    }
    pub fn base(k: ExpKind) []const u8 {
        return switch (k) {
            .up => "metal hy4 bf16 tf_hy4_bf16_experts_up",
            .down => "metal hy4 bf16 tf_hy4_bf16_experts_down",
            .nax_up => "metal hy4 units bf16 tf_hy4_bf16_nax_experts_up",
            .nax_down => "metal hy4 units bf16 tf_hy4_bf16_nax_experts_down",
        };
    }
    fn isUp(k: ExpKind) bool {
        return k == .up or k == .nax_up;
    }
    fn isNax(k: ExpKind) bool {
        return k == .nax_up or k == .nax_down;
    }
    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: ExpKind, fault: ?bf16.Fault) !ExpertCase {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try bf16.pipeOf(device, a, fault, funOf(kind)), .kind = kind, .fault = fault };
    }
    pub fn deinit(t: *ExpertCase) void {
        t.free();
        t.rig.deinit();
        t.pipe.deinit();
    }
    fn free(t: *ExpertCase) void {
        t.a.free(t.x);
        t.a.free(t.w);
        t.a.free(t.offsets);
        t.a.free(t.order);
        t.a.free(t.ids);
        t.x = &.{};
        t.w = &.{};
        t.offsets = &.{};
        t.order = &.{};
        t.ids = &.{};
    }
    pub fn kernel(t: *ExpertCase) g.Kernel {
        t.name = h.fl.named(base(t.kind), if (t.fault) |f| f.drops else null, &t.label);
        const s: c.Spec = if (isUp(t.kind))
            .{ .name = t.name, .accum = .f32, .depth = depthK, .ops = 5, .mids = 3, .out = .bf16, .served = if (isNax(t.kind)) &exp_nax_shapes else &exp_shapes, .sums = .{ .bf16 = 30, .why = "three bf16 roundings in clamped SwiGLU bound distinguishable error" } }
        else
            .{ .name = t.name, .accum = .f32, .depth = depthK, .out = .f32, .served = if (isNax(t.kind)) &exp_nax_shapes else &exp_shapes };
        return .{ .spec = s, .ctx = t, .vt = &vt, .control = if (t.fault) |f| f.gate else null };
    }
    const vt = g.hooks(ExpertCase);
    pub fn prepare(t: *ExpertCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 64 != 0 or shape.n % 64 != 0) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed ^ 0xbf16e);
        const rng = prng.random();
        const pairs = shape.rows * picks_n;
        const x_rows = if (isUp(t.kind)) shape.rows else pairs;
        const mat_rows = if (isUp(t.kind)) 2 * shape.n else shape.n;
        t.x = try t.a.alloc(u16, x_rows * shape.k);
        t.w = try t.a.alloc(u16, experts_n * mat_rows * shape.k);
        const w_scale: f32 = if (isUp(t.kind)) 2.5 else 0.5;
        for (t.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        for (t.w) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * w_scale);
        if (fill == .stress) {
            const half = shape.k / 2;
            for (0..experts_n * mat_rows) |r| {
                t.w[r * shape.k] = c.toBf16(1.0);
                t.w[r * shape.k + half] = c.toBf16(1.0);
                for (1..half) |i| {
                    const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 2));
                    t.w[r * shape.k + i] = c.toBf16(v);
                    t.w[r * shape.k + half + i] = c.toBf16(v);
                }
            }
            for (0..x_rows) |r| {
                t.x[r * shape.k] = c.toBf16(4.0);
                t.x[r * shape.k + half] = c.toBf16(0.0);
                for (1..half) |i| {
                    const v: f32 = @floatFromInt(128 * (1 + 2 * rng.uintLessThan(u32, 32)));
                    t.x[r * shape.k + i] = c.toBf16(v);
                    t.x[r * shape.k + half + i] = c.toBf16(-v);
                }
            }
        } else if (fill == .nonfinite) {
            t.x[0 * shape.k + 3] = c.toBf16(h.fl.planted[0]);
            if (x_rows >= 2) t.x[1 * shape.k + 5] = c.toBf16(h.fl.planted[1]);
            if (x_rows >= 3) {
                t.x[2 * shape.k + 1] = c.toBf16(h.fl.planted[1]);
                t.x[2 * shape.k + shape.k - 1] = c.toBf16(h.fl.planted[2]);
            }
        }
        t.offsets = try t.a.alloc(i32, experts_n);
        t.ids = try t.a.alloc(i32, experts_n);
        t.order = try t.a.alloc(i32, pairs);
        const half_p = pairs / 2;
        t.offsets[0] = 0;
        t.offsets[1] = @intCast(half_p);
        t.ids[0] = 0;
        t.ids[1] = 1;
        for (0..half_p) |i| t.order[i] = @intCast(2 * i);
        for (0..pairs - half_p) |i| t.order[half_p + i] = @intCast(2 * i + 1);
        t.in[0] = try t.rig.input(std.mem.sliceAsBytes(t.x));
        t.in[1] = try t.rig.input(std.mem.sliceAsBytes(t.w));
        t.in[2] = try t.rig.input(std.mem.sliceAsBytes(t.offsets));
        t.in[3] = try t.rig.input(std.mem.sliceAsBytes(t.order));
        t.in[4] = try t.rig.input(std.mem.sliceAsBytes(t.ids));
        const elem_sz: usize = if (isUp(t.kind)) 2 else 4;
        t.out = try t.rig.output(pairs * shape.n * elem_sz);
        return true;
    }
    pub fn run(t: *ExpertCase) !void {
        const pairs: u32 = @intCast(t.shape.rows * picks_n);
        const args: ExpertArgs = .{
            .width = @intCast(if (isUp(t.kind)) t.shape.k else t.shape.n),
            .inner = @intCast(if (isUp(t.kind)) t.shape.n else t.shape.k),
            .experts = experts_n,
            .pairs = pairs,
            .count = experts_n,
            .picks = picks_n,
            .swiglu_limit = limit_v,
        };
        const gx: usize = if (isNax(t.kind)) (t.shape.n + 63) / 64 else (t.shape.n + 3) / 4;
        const p = t.rig.begin();
        p.e.setPipeline(t.pipe);
        for (t.in, 0..) |r, i| p.e.setBuffer(r.buf, r.off, i);
        p.e.setBuffer(t.out.buf, t.out.off, 5);
        p.e.setValue(args, 6);
        p.e.dispatchGroups(mtl.Size.of(gx, experts_n, 1), mtl.Size.of(128, 1, 1));
        try t.rig.finish(p);
    }
    pub fn count(t: *ExpertCase) usize {
        return t.shape.rows * picks_n * t.shape.n;
    }
    fn dotOf(t: *const ExpertCase, pr: usize, col: usize, plane: usize, terms: []f64) void {
        const k = t.shape.k;
        const eid: usize = pr & 1;
        const xr = (if (isUp(t.kind)) pr / picks_n else pr) * k;
        const mat_rows = if (isUp(t.kind)) 2 * t.shape.n else t.shape.n;
        const wr = (eid * mat_rows + plane * t.shape.n + col) * k;
        for (terms, 0..) |*o, i| o.* = c.fromBf16(t.x[xr + i]) * c.fromBf16(t.w[wr + i]);
    }
    fn actOf(g_in: f64, u_in: f64) f64 {
        const lim: f64 = limit_v;
        const gv = if (std.math.isNan(g_in)) g_in else @min(g_in, lim);
        const uv = if (std.math.isNan(u_in)) u_in else std.math.clamp(u_in, -lim, lim);
        return (gv / (1 + @exp(-gv))) * uv;
    }
    pub fn reference(t: *ExpertCase, want: []f64, mag: []f64) !void {
        const pairs = t.shape.rows * picks_n;
        const terms = try t.a.alloc(f64, t.shape.k);
        defer t.a.free(terms);
        for (0..pairs) |pr| for (0..t.shape.n) |j| {
            t.dotOf(pr, j, 0, terms);
            var s0: f64 = 0;
            var a0: f64 = 0;
            for (terms) |v| {
                s0 += v;
                a0 += @abs(v);
            }
            const o = pr * t.shape.n + j;
            if (!isUp(t.kind)) {
                want[o] = s0;
                mag[o] = a0;
                continue;
            }
            t.dotOf(pr, j, 1, terms);
            var s1: f64 = 0;
            var a1: f64 = 0;
            for (terms) |v| {
                s1 += v;
                a1 += @abs(v);
            }
            const lim: f64 = limit_v;
            const gv = if (std.math.isNan(s0)) s0 else @min(s0, lim);
            const uv = if (std.math.isNan(s1)) s1 else std.math.clamp(s1, -lim, lim);
            const silu = gv / (1 + @exp(-gv));
            want[o] = silu * uv;
            mag[o] = 2 * @abs(uv) * a0 + @abs(silu) * a1;
        };
    }
    pub fn simulate(t: *ExpertCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        const pairs = t.shape.rows * picks_n;
        const terms = try t.a.alloc(f64, t.shape.k);
        defer t.a.free(terms);
        for (0..pairs) |pr| for (0..t.shape.n) |j| {
            t.dotOf(pr, j, 0, terms);
            const s0 = contract.rows.sumIn(acc, order, terms);
            const o = pr * t.shape.n + j;
            if (!isUp(t.kind)) {
                out[o] = s0;
            } else {
                t.dotOf(pr, j, 1, terms);
                const s1 = contract.rows.sumIn(acc, order, terms);
                out[o] = actOf(s0, s1);
            }
        };
    }
};
