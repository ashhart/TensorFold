//! 35B q4_attn_parts: per (head, row, key part) online softmax over dense or sparse keys.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("metal_flashnext_35b_source.zig");
const P = @import("metal_flashnext_35b_probe.zig");
const er = @import("metal_flashnext_35b_err.zig");
const at = @import("metal_flashnext_35b_attn.zig");
const c = contract.spec;
const g = contract.gates;
const E = er.E;

const H = at.NQ;
const KVH = at.KVH;
const D = at.HD;
const NPART = at.NPART;
const CAP = 256;
const NIDS = 256;
const MAXLEN = CAP / NPART;
const SCALE: f32 = 0.0625;
const lengths = [_]i32{ 200, 90, 5, 0, 129, 256, 17, 160 };
const served = [_]c.Shape{ .{ .rows = 1, .n = CAP, .k = D }, .{ .rows = 4, .n = CAP, .k = D }, .{ .rows = 16, .n = CAP, .k = D } };

fn depth40(_: c.Shape) usize {
    return 40;
}

/// Keys [p*n/16, (p+1)*n/16) of row r: scores, part max, exp sum, and weighted value sum.
pub const Parts = struct {
    const Self = @This();
    const file = "q4_attn_parts_f6b4ffe8e2609998.metal";
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    q: []u16 = &.{},
    kc: []u16 = &.{},
    vc: []u16 = &.{},
    ids: []i32 = &.{},
    nk: []i32 = &.{},
    sparse: []i32 = &.{},
    err: []f64 = &.{},
    kshape: [4]i32 = .{ 1, KVH, CAP, D },
    ishape: [2]i32 = .{ 0, NIDS },
    scale: [1]f32 = .{SCALE},
    refs: [11]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b q4_attn_parts, 16 heads over 16 key parts, dense and sparse rows";
        return .{ .name = if (control) "control: " ++ base ++ ", the last key of each part dropped" else base, .accum = .f32, .depth = depth40, .out = .f32, .served = &served, .sums = at.fp32_sums };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.role(a, file);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "hi = int((long(part + 1) * n) / P);", .to = "hi = int((long(part + 1) * n) / P) - 1;" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
    }

    fn free(p: *Self) void {
        for ([_]*[]u16{ &p.q, &p.kc, &p.vc }) |x| {
            p.a.free(x.*);
            x.* = &.{};
        }
        for ([_]*[]i32{ &p.ids, &p.nk, &p.sparse }) |x| {
            p.a.free(x.*);
            x.* = &.{};
        }
        p.a.free(p.err);
        p.err = &.{};
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.k != D) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.ishape[0] = @intCast(p.rows);
        var prng = P.rngOf(seed);
        const rng = prng.random();
        p.q = try p.a.alloc(u16, p.rows * H * D);
        p.kc = try p.a.alloc(u16, KVH * CAP * D);
        p.vc = try p.a.alloc(u16, KVH * CAP * D);
        p.ids = try p.a.alloc(i32, p.rows * NIDS);
        p.nk = try p.a.alloc(i32, p.rows);
        p.sparse = try p.a.alloc(i32, p.rows);
        p.err = try p.a.alloc(f64, p.count());
        for ([_][]u16{ p.q, p.kc, p.vc }) |x| P.fillBf16(rng, x, 2);
        for (p.ids) |*x| x.* = rng.intRangeLessThan(i32, 0, CAP);
        for (p.nk, p.sparse, 0..) |*n, *s, r| {
            n.* = lengths[r % lengths.len];
            s.* = @intCast(r % 2);
        }
        // a NaN value on a key two parts of row 0 read; keys and queries stay finite (max would drop a NaN score)
        if (fill == .nonfinite) {
            p.vc[(0 * CAP + 7) * D + 11] = P.nan16;
            p.vc[(1 * CAP + 100) * D + 30] = P.nan16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.q));
        p.refs[1] = try p.rig.input(P.bytesOf(p.kc));
        p.refs[3] = try p.rig.input(P.bytesOf(p.vc));
        p.refs[4] = try p.rig.input(P.bytesOf(p.ids));
        p.refs[6] = try p.rig.input(P.bytesOf(p.nk));
        p.refs[7] = try p.rig.input(P.bytesOf(p.sparse));
        p.refs[9] = try p.rig.output(p.rows * H * NPART * D * 4);
        p.refs[10] = try p.rig.output(p.rows * H * NPART * 2 * 4);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        const geo = src.grid(file, false, p.rows);
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.val(&p.kshape), P.buf(r[3]), P.buf(r[4]), P.val(&p.ishape), P.buf(r[6]), P.buf(r[7]), P.val(&p.scale), P.buf(r[9]), P.buf(r[10]) }, geo[0], geo[1]);
    }

    pub fn count(p: *const Self) usize {
        return p.rows * H * NPART * (D + 2);
    }

    /// Part `k` of (row r, head h): its output row and its (maximum, sum), with the kernel's roundings bounded.
    fn part(p: *const Self, m: er.Mode, r: usize, h: usize, k: usize, po: *[D]E, pm: *[2]E) void {
        const n: usize = @intCast(p.nk[r]);
        const lo = k * n / NPART;
        const len = (k + 1) * n / NPART - lo;
        if (len == 0) {
            po.* = @splat(E.of(0));
            pm.* = .{ .{ .v = -std.math.inf(f64) }, E.of(0) };
            return;
        }
        const kvh = h / (H / KVH);
        const sparse = p.sparse[r] != 0;
        var scores: [MAXLEN]E = undefined;
        var keys: [MAXLEN]usize = undefined;
        var terms: [D]E = undefined;
        var sc: [D]f64 = undefined;
        var top: f64 = -std.math.inf(f64);
        var low: f64 = std.math.inf(f64);
        var worst: f64 = 0;
        for (0..len) |a| {
            keys[a] = if (sparse) @intCast(p.ids[r * NIDS + lo + a]) else lo + a;
            for (&terms, 0..) |*t, i| t.* = er.at(p.q, (r * H + h) * D + i).scale(SCALE).mul(er.at(p.kc, (kvh * CAP + keys[a]) * D + i));
            scores[a] = er.sum(m, &terms, 40, &sc);
            top = @max(top, scores[a].v);
            low = @min(low, scores[a].v);
            worst = @max(worst, scores[a].e);
        }
        // each weight meets one rescale per later entry of its simdgroup and the merge's: a fast exp each
        const chain: usize = (len + 7) / 8 + 1;
        const eta = (40 + 2 * (top - low + 2 * worst + 1)) * 0x1p-23;
        var ws: [MAXLEN]E = undefined;
        for (0..len) |a| {
            var w = scores[a].sub(.{ .v = top, .e = worst }).r32(1).exp();
            w.e += w.v * @as(f64, @floatFromInt(chain)) * (eta + 2 * er.uf);
            ws[a] = w;
        }
        for (0..D) |i| {
            for (0..len) |a| terms[a] = ws[a].mul(er.at(p.vc, (kvh * CAP + keys[a]) * D + i));
            po[i] = er.sum(m, terms[0..len], 2 * chain + 8, &sc);
        }
        pm.* = .{ .{ .v = top, .e = worst }, er.sum(m, ws[0..len], 2 * chain + 8, &sc) };
    }

    fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
        const np = p.rows * H * NPART;
        var po: [D]E = undefined;
        var pm: [2]E = undefined;
        for (0..p.rows) |r| for (0..H) |h| for (0..NPART) |k| {
            p.part(m, r, h, k, &po, &pm);
            const cell = (r * H + h) * NPART + k;
            for (po, 0..) |x, i| {
                out[cell * D + i] = x.v;
                if (errs) |e| e[cell * D + i] = x.e;
            }
            for (pm, 0..) |x, i| {
                out[np * D + cell * 2 + i] = x.v;
                if (errs) |e| e[np * D + cell * 2 + i] = x.e;
            }
        };
    }

    pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
        p.compute(.{}, want, p.err);
        @memset(mag, 0);
    }

    pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
        @memcpy(allow, p.err);
    }

    pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
        p.compute(.{ .acc = acc, .order = order }, out, null);
    }
};
