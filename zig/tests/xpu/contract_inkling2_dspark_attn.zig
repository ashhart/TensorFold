//! Inkling 2's XPU DSpark kernels under the contract: prep (norms, rope, cache stores) and the block's attention.
const std = @import("std");
const k_ = @import("contract_inkling2_dspark_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const D = k_.D;
const c = k_.c;
const Xd = @import("inkling2_xpu").dspark;
const model = @import("contract_inkling2_dspark_model.zig");

const hd = 128;

fn shp(rows: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = 2304, .k = k };
}

const Variant = struct { nq: u32, ring: u32, pos0: u32, keep_from: u32 };
const variants = [_]Variant{
    .{ .nq = 24, .ring = 1088, .pos0 = 1070, .keep_from = 0 }, // the stores wrap the ring
    .{ .nq = 0, .ring = 1088, .pos0 = 0, .keep_from = 0 }, // a context pass: K and V only
    .{ .nq = 0, .ring = 256, .pos0 = 250, .keep_from = 253 }, // the first rows are older than a local ring keeps
    .{ .nq = 24, .ring = 512, .pos0 = 70000, .keep_from = 0 }, // far positions: the rope's largest angles
    .{ .nq = 24, .ring = 1088, .pos0 = 0, .keep_from = k_.geometry.keepFrom(0, 1060) }, // the plan's keep rule
};

pub const prep = struct {
    const shapes = [_]c.Shape{ shp(1, 0), shp(8, 0), shp(32, 1), shp(5, 2), shp(8, 2), shp(8, 3), shp(32, 3), shp(8, 4), shp(1, 4) };

    pub fn served() []const c.Shape {
        return &shapes;
    }

    fn v(s: *const Case) Variant {
        return variants[s.shape.k];
    }

    // slots: 0 q [R][nq * 128], 1 k, 2 v [R][1024], 3 qw, 4 kw [128]; outputs: 0 q rows, 1 kc, 2 vc (in place)
    pub fn prepare(s: *Case) !bool {
        if (s.shape.k >= variants.len) return false;
        const R = s.shape.rows;
        const w = v(s);
        const rng = s.rand();
        const stress = s.fill == .stress;
        const q = try s.keep(u16, @max(R * w.nq * hd, 1));
        const k = try s.keep(u16, R * 1024);
        const val = try s.keep(u16, R * 1024);
        const qw = try s.keep(u16, hd);
        const kw = try s.keep(u16, hd);
        const kc0 = try s.rig.a.alloc(u16, 8 * w.ring * hd);
        defer s.rig.a.free(kc0);
        const vc0 = try s.rig.a.alloc(u16, 8 * w.ring * hd);
        defer s.rig.a.free(vc0);
        k_.fillBf(rng, q, 1, stress);
        k_.fillBf(rng, k, 1, stress);
        k_.fillBf(rng, val, 1, stress);
        k_.fillBf(rng, qw, 1, stress);
        k_.fillBf(rng, kw, 1, stress);
        k_.fillBf(rng, kc0, 1, false);
        k_.fillBf(rng, vc0, 1, false);
        if (s.fill == .nonfinite) {
            q[3] = Case.toBf(std.math.nan(f32));
            k[1030 % (R * 1024)] = Case.toBf(std.math.inf(f32));
            val[5] = Case.toBf(-std.math.inf(f32));
        }
        try s.upload(0, q);
        try s.upload(1, k);
        try s.upload(2, val);
        try s.upload(3, qw);
        try s.upload(4, kw);
        const q_init = try s.rig.a.alloc(u16, @max(R * w.nq * hd, 1));
        defer s.rig.a.free(q_init);
        @memset(q_init, 0); // a context pass leaves it as it was
        try s.inplace(u16, q_init);
        try s.inplace(u16, kc0);
        try s.inplace(u16, vc0);
        return true;
    }

    fn call(s: *Case, k: *const D.Kernels, rows: u32, off: usize, pos0: u32, dst: [5]Ptr) !void {
        const w = v(s);
        try D.prep(k, s.stream(), .{
            .rows = rows,
            .nq = w.nq,
            .q = Xd.at(s.in[0], off * w.nq * hd * 2),
            .k = Xd.at(s.in[1], off * 1024 * 2),
            .v = Xd.at(s.in[2], off * 1024 * 2),
            .qw = s.in[3],
            .kw = s.in[4],
            .q_out = Xd.at(dst[0], off * w.nq * hd * 2),
            .kc = dst[1],
            .vc = dst[2],
            .pos0 = pos0,
            .ring = w.ring,
            .keep_from = w.keep_from,
        });
    }

    pub fn launch(s: *Case, k: *const D.Kernels, dst: [5]Ptr) !void {
        try call(s, k, @intCast(s.shape.rows), 0, v(s).pos0, dst);
    }

    pub fn apart(s: *Case) !void {
        const w = v(s);
        const R = s.shape.rows;
        s.cat.clearRetainingCapacity();
        const q1 = try s.rig.scratch(@max(R * w.nq * hd, 1) * 2);
        const kc1 = try s.rig.scratch(s.len[1]);
        const vc1 = try s.rig.scratch(s.len[2]);
        try s.rig.put(q1, s.init_bytes[0]);
        try s.rig.put(kc1, s.init_bytes[1]);
        try s.rig.put(vc1, s.init_bytes[2]);
        for (0..R) |r| {
            try s.parasite(&s.kern);
            try call(s, &s.kern, 1, r, w.pos0 + @as(u32, @intCast(r)), .{ q1, kc1, vc1, null, null });
        }
        try s.rig.dev.s.synchronize();
        try s.cat.appendSlice(s.rig.a, try s.rig.bytes(q1, s.len[0]));
        try s.cat.appendSlice(s.rig.a, try s.rig.bytes(kc1, s.len[1]));
        try s.cat.appendSlice(s.rig.a, try s.rig.bytes(vc1, s.len[2]));
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const w = v(s);
        const R = s.shape.rows;
        const a = s.rig.a;
        const wq = try a.alloc(f64, R * w.nq * hd);
        defer a.free(wq);
        @memset(wq, 0);
        const wk = try a.alloc(f64, 8 * w.ring * hd);
        defer a.free(wk);
        const wv = try a.alloc(f64, 8 * w.ring * hd);
        defer a.free(wv);
        for (wk, wv, 0..) |*o, *p, i| {
            o.* = Case.bf(std.mem.readInt(u16, s.init_bytes[1][2 * i ..][0..2], .little));
            p.* = Case.bf(std.mem.readInt(u16, s.init_bytes[2][2 * i ..][0..2], .little));
        }
        try model.prep(s, .{ .nq = w.nq, .ring = w.ring, .pos0 = w.pos0, .keep_from = w.keep_from }, R, wq, wk, wv);
        const out = try s.rig.outputBytes();
        return s.exact(out, 0, wq, "q rows") orelse s.exact(out, 1, wk, "k cache") orelse s.exact(out, 2, wv, "v cache");
    }
};

pub const attn = struct {
    const Span = model.Span;
    const G = k_.geometry;
    const spans = [_]Span{
        .{ .ring = 1088, .lo = 0, .hi = 300 },
        .{ .ring = 1088, .lo = 76, .hi = 1100 }, // a full local window over a ring that wraps
        .{ .ring = 8192, .lo = 0, .hi = 2500 },
        .{ .ring = 1088, .lo = 0, .hi = 9 }, // a block over almost no context
        .{ .ring = 4096, .lo = 3000, .hi = 3300 },
        .{ .ring = 1088, .lo = 0, .hi = 1032 }, // keys to the ring's edge: five chunks, the last nearly empty
        // a local block at p = 1023..1026: the plan's window (1024 context keys, 8 block keys) around its edge
        .{ .ring = 1088, .lo = G.lowKey(0, 1023), .hi = 1023 + 8 },
        .{ .ring = 1088, .lo = G.lowKey(0, 1024), .hi = 1024 + 8 },
        .{ .ring = 1088, .lo = G.lowKey(0, 1025), .hi = 1025 + 8 },
        .{ .ring = 1088, .lo = G.lowKey(0, 1026), .hi = 1026 + 8 },
    };
    const shapes = [_]c.Shape{ shp(8, 0), shp(8, 1), shp(8, 2), shp(8, 3), shp(8, 4), shp(8, 5), shp(8, 6), shp(8, 7), shp(8, 8), shp(8, 9) };

    pub fn served() []const c.Shape {
        return &shapes;
    }

    fn sp(s: *const Case) Span {
        return spans[s.shape.k];
    }

    fn splits(s: *const Case) u32 {
        return (sp(s).hi - sp(s).lo + Xd.key_chunk - 1) / Xd.key_chunk;
    }

    // slots: 0 q bf16 [8][24][128], 1 kc [8][ring][128], 2 vc; output 0 bf16 [8][24][128]; scratch: partials
    pub fn prepare(s: *Case) !bool {
        if (s.shape.k >= spans.len) return false;
        const w = sp(s);
        const rng = s.rand();
        const stress = s.fill == .stress;
        const q = try s.keep(u16, 8 * 24 * hd);
        const kc = try s.keep(u16, 8 * w.ring * hd);
        const vc = try s.keep(u16, 8 * w.ring * hd);
        k_.fillBf(rng, q, 0.5, stress);
        k_.fillBf(rng, kc, 1, stress);
        k_.fillBf(rng, vc, 1, stress);
        if (s.fill == .nonfinite) {
            q[7] = Case.toBf(std.math.nan(f32));
            kc[hd * 3 + 2] = Case.toBf(std.math.inf(f32));
            vc[hd + 9] = Case.toBf(std.math.inf(f32));
        }
        try s.upload(0, q);
        try s.upload(1, kc);
        try s.upload(2, vc);
        const ns: usize = splits(s);
        s.tmp[0] = try s.rig.scratch(8 * ns * 8 * 3 * hd * 4);
        s.tmp[1] = try s.rig.scratch(8 * ns * 8 * 3 * 2 * 4);
        try s.output(.bf16, 8 * 24 * hd);
        return true;
    }

    pub fn launch(s: *Case, k: *const D.Kernels, dst: [5]Ptr) !void {
        const w = sp(s);
        try D.attn(k, s.stream(), .{ .q = s.in[0], .kc = s.in[1], .vc = s.in[2], .ring = w.ring, .lo = w.lo, .hi = w.hi, .po = s.tmp[0], .pml = s.tmp[1] });
        try D.merge(k, s.stream(), s.tmp[0], s.tmp[1], splits(s), dst[0]);
    }

    pub fn apart(_: *Case) !void {
        return error.NotServed;
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const want = try s.rig.a.alloc(f64, 8 * 24 * hd);
        defer s.rig.a.free(want);
        try model.attn(s, sp(s), want);
        return s.exact(try s.rig.outputBytes(), 0, want, "attention");
    }
};
