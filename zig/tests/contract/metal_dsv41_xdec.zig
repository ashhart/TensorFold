//! DeepSeek V4.1 native MXFP4 decode xdec r1/r2/r6 tiers under the contract on Metal (Gates 1-4, controls).
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("dsv41_experts_ref.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.dsv41_metal.experts;
const xdec = tf.dsv41_metal.xdec;
const fused = tf.dsv41_metal.fused;
const glue = tf.dsv41_metal.glue_tmp;
const topk = ref.topk;
const backing_experts = 12;
const base = "dsv41 xdec ";

pub const Which = enum { up, down };
pub const Variant = struct { which: Which, ctl: u8 = 0, routing: ref.Routing = .random };

fn servedOf(comptime which: Which) [18]c.Shape {
    const n: usize = if (which == .up) 128 else 192;
    const k: usize = if (which == .up) 5120 else 2304;
    var out: [18]c.Shape = undefined;
    for (1..17) |r| out[r - 1] = .{ .rows = r, .n = n, .k = k };
    out[16] = if (which == .up) .{ .rows = 1, .n = 2304, .k = 5120 } else .{ .rows = 1, .n = 5120, .k = 2304 };
    out[17] = if (which == .up) .{ .rows = 6, .n = 2304, .k = 5120 } else .{ .rows = 6, .n = 5120, .k = 2304 };
    return out;
}
const served_up = servedOf(.up);
const served_down = servedOf(.down);

fn depthOf(s: c.Shape) usize {
    return ref.depth(s.k);
}

pub fn spec(v: Variant, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depthOf,
        .out = .bf16,
        .nan = if (v.which == .up) .{ .stated = "a non-finite value in a row's activation makes all of the row's outputs NaN" } else .propagate,
        .tiles = .{ .{ .size = 16 }, .{ .size = 64, .step = 64, .min = 64 }, .{ .size = 256, .step = 64, .min = 64 } },
        .served = if (v.which == .up) &served_up else &served_down,
    };
}

const Refs = struct { ids: rig_.Ref, weights: rig_.Ref, slots: rig_.Ref, nslots: rig_.Ref, pairs: rig_.Ref, where: rig_.Ref };

pub const Proj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: xdec.Pipelines,
    fpipes: fused.Pipelines,
    shape: c.Shape = undefined,
    plan: ?ref.Plan = null,
    m1: ?ref.Mats = null,
    m3: ?ref.Mats = null,
    x: []u16 = &.{},
    nom: []f32 = &.{},
    spread: []f64 = &.{},
    mag: []f64 = &.{},
    backing: [4]mtl.Buffer = undefined,
    xr: rig_.Ref = undefined,
    hq: rig_.Ref = undefined,
    table: rig_.Ref = undefined,
    rt: Refs = undefined,
    out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        var fpipes = try fused.Pipelines.load(device);
        errdefer fpipes.deinit();
        const pipes = if (v.ctl == 0)
            (try xdec.Pipelines.load(device)).?
        else blk: {
            const text = try std.fmt.allocPrint(a, "#define TF_CTL {d}\n{s}", .{ v.ctl, sources.dsv41.xdec });
            defer a.free(text);
            break :blk try xdec.Pipelines.loadSource(device, text);
        };
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = pipes, .fpipes = fpipes };
    }

    pub fn deinit(p: *Proj) void {
        p.drop();
        p.pipes.deinit();
        p.fpipes.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Proj) void {
        if (p.plan) |q| q.deinit();
        if (p.m1) |m| m.deinit();
        if (p.m3) |m| m.deinit();
        for ([_][]const u8{ std.mem.sliceAsBytes(p.x), std.mem.sliceAsBytes(p.nom), std.mem.sliceAsBytes(p.spread), std.mem.sliceAsBytes(p.mag) }) |s| if (s.len > 0) p.a.free(s);
        p.plan = null;
        p.m1 = null;
        p.m3 = null;
        p.x = &.{};
        p.nom = &.{};
        p.spread = &.{};
        p.mag = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *Proj) g.Kernel {
        const control: ?g.Gate = switch (p.v.ctl) {
            1 => .nonfinite,
            2 => .shapes,
            3 => .sums,
            4 => .repeat,
            else => null,
        };
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = control };
    }

    const vt = g.hooks(Proj);

    fn pairs(p: *const Proj) usize {
        return p.shape.rows * topk;
    }

    fn call(p: *const Proj) ex.Call {
        return if (p.v.which == .up)
            .{ .rows = @intCast(p.shape.rows), .k = @intCast(p.shape.k), .n = @intCast(p.shape.n), .experts = backing_experts, .topk = topk }
        else
            .{ .rows = @intCast(p.shape.rows), .k = @intCast(p.shape.n), .n = @intCast(p.shape.k), .experts = backing_experts, .topk = topk };
    }

    fn address(r: rig_.Ref) u64 {
        return r.buf.gpuAddress() + r.off;
    }

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        const up = p.v.which == .up;
        if (shape.rows == 0 or shape.rows > 16 or shape.k == 0 or shape.n == 0 or shape.k % 64 != 0 or shape.n % 64 != 0) return false;
        if (shape.k > (if (up) @as(usize, 5120) else 3072)) return false;
        if (!xdec.eligible(if (up)
            .{ .rows = @intCast(shape.rows), .k = @intCast(shape.k), .n = @intCast(shape.n), .experts = backing_experts, .topk = topk }
        else
            .{ .rows = @intCast(shape.rows), .k = @intCast(shape.n), .n = @intCast(shape.k), .experts = backing_experts, .topk = topk })) return false;
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const a = p.a;
        p.plan = try ref.Plan.routed(a, shape.rows, backing_experts, rng, p.v.routing);
        const np = p.pairs();
        p.x = try a.alloc(u16, (if (up) shape.rows else np) * shape.k);
        p.m1 = try ref.Mats.init(a, backing_experts, shape.n, shape.k);
        if (up) p.m3 = try ref.Mats.init(a, backing_experts, shape.n, shape.k);
        if (fill == .stress) {
            for ([_]?ref.Mats{ p.m1, p.m3 }) |m| if (m) |mm| mm.stress(rng);
            ref.stressX(p.x, if (up) shape.rows else np, shape.k, up, rng);
        } else {
            for ([_]?ref.Mats{ p.m1, p.m3 }) |m| if (m) |mm| mm.fill(rng, false);
            ref.fillX(p.x, rng);
            if (fill == .nonfinite) ref.plantNonfinite(p.x, if (up) shape.rows else np, shape.k);
        }
        const pl = p.plan.?;
        const m1 = p.m1.?;
        const w1p = try p.rig.input(m1.codes);
        const w1s = try p.rig.input(m1.scales);
        var refs = [4]rig_.Ref{ w1p, w1s, w1p, w1s };
        if (up) {
            refs[2] = try p.rig.input(p.m3.?.codes);
            refs[3] = try p.rig.input(p.m3.?.scales);
        }
        for (refs, 0..) |r, i| p.backing[i] = r.buf;
        var table: [backing_experts]ex.ExpertPtrs = undefined;
        const per = m1.n * m1.k / 2;
        for (&table, 0..) |*t, e| t.* = .{
            .w1p = address(refs[0]) + e * per,
            .w1s = address(refs[1]) + e * per / 16,
            .w3p = address(refs[2]) + e * per,
            .w3s = address(refs[3]) + e * per / 16,
            .w2p = address(refs[0]) + e * per,
            .w2s = address(refs[1]) + e * per / 16,
        };
        p.table = try p.rig.input(std.mem.sliceAsBytes(&table));
        p.xr = try p.rig.input(std.mem.sliceAsBytes(p.x));
        if (up) p.hq = try p.rig.scratch(shape.rows * shape.k * 2);
        p.rt = .{
            .ids = try p.rig.input(std.mem.sliceAsBytes(pl.ids)),
            .weights = try p.rig.input(std.mem.sliceAsBytes(pl.weights)),
            .slots = try p.rig.input(std.mem.sliceAsBytes(pl.slots)),
            .nslots = try p.rig.input(std.mem.sliceAsBytes(&pl.nslots)),
            .pairs = try p.rig.input(std.mem.sliceAsBytes(pl.pairs)),
            .where = try p.rig.input(std.mem.sliceAsBytes(pl.where)),
        };
        p.out = try p.rig.output(p.count() * 2);
        return true;
    }

    fn at(r: rig_.Ref) ex.Ref {
        return .{ .buf = r.buf, .off = r.off };
    }

    fn route(p: *const Proj) ex.Route {
        const r = p.rt;
        return .{ .ids = at(r.ids), .weights = at(r.weights), .slots = at(r.slots), .nslots = at(r.nslots), .pairs = at(r.pairs), .where = at(r.where) };
    }

    pub fn run(p: *Proj) !void {
        const pass = p.rig.begin();
        ex.use(pass.e, p.backing[0..4]);
        if (p.v.which == .up) {
            const rows_u32: u32 = @intCast(p.shape.rows);
            const k_u32: u32 = @intCast(p.shape.k);
            try fused.actq(&p.fpipes, pass.e, .{ .buf = p.xr.buf, .off = p.xr.off }, .{ .buf = p.hq.buf, .off = p.hq.off }, glue.Strides{ .k = k_u32, .nb = rows_u32, .na = 1, .sa = 0, .sb = k_u32, .ta = 0, .tb = k_u32 });
            pass.e.barrier();
            xdec.encodeUp(&p.pipes, pass.e, at(p.hq), at(p.table), p.route(), at(p.out), p.call(), ref.limit);
        } else {
            xdec.encodeDown(&p.pipes, pass.e, at(p.xr), at(p.table), p.route(), at(p.out), p.call());
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return p.pairs() * p.shape.n;
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        const a = p.a;
        const n = p.count();
        p.nom = try a.alloc(f32, n);
        p.spread = try a.alloc(f64, n);
        p.mag = try a.alloc(f64, n);
        const all = try a.alloc(usize, p.shape.n / 32);
        defer a.free(all);
        for (all, 0..) |*b, i| b.* = i;
        if (p.v.which == .up) {
            @memset(p.spread, 0);
            try ref.upAct(a, p.x, p.plan.?, p.m1.?, p.m3.?, all, .{ .act = p.nom, .spread = p.spread });
            for (want, mag, p.nom, 0..) |*w, *m, v, i| {
                w.* = v;
                m.* = @abs(v);
                p.mag[i] = m.*;
            }
            return;
        }
        const ex_f = try a.alloc(f64, n);
        defer a.free(ex_f);
        const act = try a.alloc(f32, p.x.len);
        defer a.free(act);
        for (act, p.x) |*y, h| y.* = c.fromBf16(h);
        const cols = try a.alloc(usize, p.shape.n);
        defer a.free(cols);
        for (cols, 0..) |*col, i| col.* = i;
        try ref.downOut(act, p.plan.?, p.m1.?, cols, p.nom, ex_f, p.mag);
        @memcpy(mag, p.mag);
        for (want, p.nom) |*w, v| w.* = v;
    }

    pub fn bounds(p: *Proj, _: []const f64, _: []const f64, allow: []f64) !void {
        if (p.v.which == .up) @memcpy(allow, p.spread) else @memset(allow, 0);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = p.a;
        const m1 = p.m1.?;
        const k = p.shape.k;
        const t = try a.alloc(f64, 2 * k);
        defer a.free(t);
        if (p.v.which == .down) {
            const xv = try a.alloc(f32, k);
            defer a.free(xv);
            for (0..p.pairs()) |pos| {
                for (xv, p.x[pos * k ..][0..k]) |*y, h| y.* = c.fromBf16(h);
                const ex_i = p.plan.?.expertAt(pos);
                for (0..p.shape.n) |j| {
                    ref.terms(m1.row(ex_i, j), m1.srow(ex_i, j), xv, null, k, t);
                    out[pos * p.shape.n + j] = ref.bf(@floatCast(contract.rows.sumIn(acc, order, t[0..k])));
                }
            }
            return;
        }
        const qv = try a.alloc(f32, k);
        defer a.free(qv);
        const qs = try a.alloc(f32, k / 32);
        defer a.free(qs);
        for (0..p.pairs()) |pos| {
            const pr = p.plan.?.pairs[pos];
            const ex_i = p.plan.?.ids[pr];
            ref.quantRow(p.x[pr / topk * k ..][0..k], qv, qs);
            for (0..p.shape.n / 32) |b| {
                var v: [32]f32 = undefined;
                for (&v, 0..) |*y, j| {
                    const col = 32 * b + j;
                    ref.terms(m1.row(ex_i, col), m1.srow(ex_i, col), qv, qs, k, t[0..k]);
                    ref.terms(p.m3.?.row(ex_i, col), p.m3.?.srow(ex_i, col), qv, qs, k, t[k..]);
                    const gs: f32 = @floatCast(contract.rows.sumIn(acc, order, t[0..k]));
                    const us: f32 = @floatCast(contract.rows.sumIn(acc, order, t[k..]));
                    y.* = ref.swiglu(gs, us, p.plan.?.weights[pr], 1);
                }
                var q: [32]f32 = undefined;
                ref.quantBlock(&v, &q);
                for (q, 0..) |y, j| out[pos * p.shape.n + 32 * b + j] = y;
            }
        }
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .which = .up }, .name = base ++ "up r1/r2/r6 fused-X gate/up" },
        .{ .v = .{ .which = .up, .routing = .same }, .name = base ++ "up r6 every row on same six experts" },
        .{ .v = .{ .which = .up, .ctl = 1 }, .name = base ++ "control: up non-finite inputs flushed" },
        .{ .v = .{ .which = .up, .ctl = 2 }, .name = base ++ "control: up last K group dropped" },
        .{ .v = .{ .which = .up, .ctl = 3 }, .name = base ++ "control: up sums rounded to fp16" },
        .{ .v = .{ .which = .up, .ctl = 4 }, .name = base ++ "control: up writes past its output" },
        .{ .v = .{ .which = .down }, .name = base ++ "down r1/r2/r6 MXFP4" },
        .{ .v = .{ .which = .down, .routing = .same }, .name = base ++ "down r6 every row on same six experts" },
        .{ .v = .{ .which = .down, .ctl = 1 }, .name = base ++ "control: down non-finite inputs flushed" },
        .{ .v = .{ .which = .down, .ctl = 2 }, .name = base ++ "control: down last K group dropped" },
        .{ .v = .{ .which = .down, .ctl = 3 }, .name = base ++ "control: down sums rounded to fp16" },
        .{ .v = .{ .which = .down, .ctl = 4 }, .name = base ++ "control: down writes past its output" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue };
        if (!xdec.available(device)) return s;
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Proj);
            errdefer a.destroy(p);
            p.* = try Proj.init(a, device, queue, entry.v, entry.name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, &kernels, p, p.kernel());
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
