//! The 35B decode attention's prep with rotary, the merge of its key parts, the cache write and the stream add.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("metal_flashnext_35b_source.zig");
const P = @import("metal_flashnext_35b_probe.zig");
const er = @import("metal_flashnext_35b_err.zig");
const c = contract.spec;
const g = contract.gates;
const E = er.E;

pub const NQ = 16;
pub const KVH = 2;
pub const HD = 256;
pub const RD = 64;
pub const NI = 4;
pub const IHD = 128;
pub const PW = 9856;
pub const NPART = 16;
const HEADS = NQ + KVH + NI;
const VALUE_AT = 8704;
const INDEX_AT = 9728;

fn none(_: c.Shape) usize {
    return 0;
}

fn depth40(_: c.Shape) usize {
    return 40;
}

pub const fp32_sums: c.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "bf16-rounded steps follow the sums: they stay inside the derived bound, margins are not proved" };

pub const Rope = enum { yarn, plain };

/// q4_attn_prep: the RMS norm of each (row, head) block of the projection, then rotary on its first 64 dims.
pub fn Prep(comptime rope: Rope) type {
    const out_row = (NQ + KVH) * HD + NI * IHD;
    const served = [_]c.Shape{ .{ .rows = 1, .n = out_row, .k = HD }, .{ .rows = 4, .n = out_row, .k = HD }, .{ .rows = 16, .n = out_row, .k = HD } };
    return struct {
        const Self = @This();
        const file = "q4_attn_prep_63a42a6cd8e0434a.metal";
        pub const parts = [_]u8{0};
        pub const gate: g.Gate = .shapes;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        rows: usize = 0,
        proj: []u16 = &.{},
        pos: []i32 = &.{},
        w: [3][]f32 = .{ &.{}, &.{}, &.{} },
        err: []f64 = &.{},
        eps: [1]f32 = .{1e-6},
        table: [35]f32 = @splat(0),
        refs: [10]P.Ref = undefined,

        pub fn spec(_: u8, control: bool) c.Spec {
            const base = if (rope == .yarn) "metal flashnext 35b q4_attn_prep, 22 heads, YaRN rotary table" else "metal flashnext 35b q4_attn_prep, 22 heads, plain rotary";
            return .{ .name = if (control) "control: " ++ base ++ ", 32 rotary dims" else base, .accum = .f32, .depth = depth40, .out = .bf16, .served = &served, .sums = fp32_sums };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
            const text = try src.role(a, file);
            defer a.free(text);
            const edit: ?P.Edit = if (control) .{ .from = "constexpr int RD = 64;", .to = "constexpr int RD = 32;" } else null;
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
        }

        fn free(p: *Self) void {
            p.a.free(p.proj);
            p.a.free(p.pos);
            for (p.w) |x| p.a.free(x);
            p.a.free(p.err);
            p.proj = &.{};
            p.pos = &.{};
            p.w = .{ &.{}, &.{}, &.{} };
            p.err = &.{};
        }

        pub fn deinit(p: *Self) void {
            p.free();
            p.rig.deinit();
            p.pipe.deinit();
        }

        pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 16 or shape.k != HD) return false;
            p.rig.reset();
            p.free();
            p.rows = shape.rows;
            var prng = P.rngOf(seed);
            const rng = prng.random();
            p.proj = try p.a.alloc(u16, p.rows * PW);
            p.pos = try p.a.alloc(i32, p.rows);
            for (&p.w) |*x| x.* = try p.a.alloc(f32, HD);
            p.err = try p.a.alloc(f64, p.count());
            P.fillBf16(rng, p.proj, 2);
            for (p.pos, 0..) |*x, r| x.* = @intCast(3 + 5 * r);
            for (p.w) |x| for (x) |*v| {
                v.* = 0.5 + rng.float(f32);
            };
            p.table = @splat(0);
            p.table[0] = 23.253496;
            p.table[2] = 1;
            if (rope == .yarn) {
                p.table[1] = 1;
                p.table[2] = 1.1386294;
                for (0..32) |i| p.table[3 + i] = @floatCast(std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(i)) / 32));
            }
            if (fill == .nonfinite) {
                p.proj[2 * PW + 40] = P.nan16;
                p.proj[3 * PW + NQ * 2 * HD + 77] = P.inf16;
                p.proj[4 * PW + NQ * 2 * HD + 2 * KVH * HD + IHD + 9] = P.ninf16;
            }
            p.refs[0] = try p.rig.input(P.bytesOf(p.proj));
            p.refs[1] = try p.rig.input(P.bytesOf(p.pos));
            for (0..3) |i| p.refs[2 + i] = try p.rig.input(P.bytesOf(p.w[i]));
            p.refs[7] = try p.rig.output(p.rows * NQ * HD * 2);
            p.refs[8] = try p.rig.output(p.rows * KVH * HD * 2);
            p.refs[9] = try p.rig.output(p.rows * NI * IHD * 2);
            return true;
        }

        pub fn run(p: *Self) !void {
            const r = p.refs;
            const geo = src.grid(file, false, p.rows);
            try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]), P.val(&p.eps), P.val(&p.table), P.buf(r[7]), P.buf(r[8]), P.buf(r[9]) }, geo[0], geo[1]);
        }

        pub fn count(p: *const Self) usize {
            return p.rows * ((NQ + KVH) * HD + NI * IHD);
        }

        /// cos and sin of row position `pos` at frequency `i`, scaled as the kernel's rotary scalar does.
        fn rotary(p: *const Self, i: usize, pos: i32) [2]E {
            const freq: E = if (rope == .yarn) E.of(p.table[3 + i]) else blk: {
                const x = E.of(-(@as(f64, @floatFromInt(i)) / 32)).mul(E.of(p.table[0])).r32(1);
                const v = std.math.exp2(x.v);
                break :blk .{ .v = v, .e = v * (std.math.ln2 * x.e + 4 * er.uf) };
            };
            const angle = E.of(@floatFromInt(pos)).mul(freq).r32(1);
            const ys = E.of(if (rope == .yarn) p.table[2] else 1);
            const co: E = .{ .v = @cos(angle.v), .e = angle.e + 2 * 0x1p-23 };
            const si: E = .{ .v = @sin(angle.v), .e = angle.e + 2 * 0x1p-23 };
            return .{ co.mul(ys).r32(1), si.mul(ys).r32(1) };
        }

        fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
            var x: [HD]E = undefined;
            var nrm: [HD]E = undefined;
            var t: [HD]E = undefined;
            var sc: [HD]f64 = undefined;
            for (0..p.rows) |r| for (0..HEADS) |head| {
                const isq = head < NQ;
                const isi = head >= NQ + KVH;
                const width: usize = if (isi) IHD else HD;
                const base = r * PW + if (isq) head * 2 * HD else if (!isi) NQ * 2 * HD + (head - NQ) * HD else NQ * 2 * HD + 2 * KVH * HD + (head - NQ - KVH) * IHD;
                for (0..width) |d| {
                    x[d] = er.at(p.proj, base + d);
                    t[d] = x[d].mul(x[d]);
                }
                const inv = er.sum(m, t[0..width], 40, &sc).scale(1.0 / @as(f64, @floatFromInt(width))).add(E.of(p.eps[0])).r32(1).rsqrtFrom(p.eps[0]);
                const nw = if (isq) p.w[0] else if (isi) p.w[2] else p.w[1];
                for (0..width) |d| nrm[d] = x[d].mul(inv).r32(1).mul(E.of(nw[d])).r32(1).bf();
                const at = if (isq) (r * NQ + head) * HD else if (!isi) p.rows * NQ * HD + (r * KVH + head - NQ) * HD else p.rows * (NQ + KVH) * HD + (r * NI + head - NQ - KVH) * IHD;
                for (0..width) |d| {
                    var o = nrm[d];
                    if (d < RD) {
                        const half = RD / 2;
                        const cs = p.rotary(d % half, p.pos[r]);
                        o = if (d < half)
                            nrm[d].mul(cs[0]).r32(1).sub(nrm[d + half].mul(cs[1]).r32(1)).r32(1).bf()
                        else
                            nrm[d - half].mul(cs[1]).r32(1).add(nrm[d].mul(cs[0]).r32(1)).r32(1).bf();
                    }
                    out[at + d] = o.v;
                    if (errs) |e| e[at + d] = o.e;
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
}

/// q4_attn_merge_gate: a (row, head)'s 16 key parts combined by their maxima, then times the sigmoid of the gate half.
pub const Merge = struct {
    const Self = @This();
    const file = "q4_attn_merge_gate_7070840cd3c22e98.metal";
    const served = [_]c.Shape{ .{ .rows = 1, .n = NQ * HD, .k = NPART }, .{ .rows = 4, .n = NQ * HD, .k = NPART }, .{ .rows = 16, .n = NQ * HD, .k = NPART } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    po: []f32 = &.{},
    pm: []f32 = &.{},
    gp: []u16 = &.{},
    err: []f64 = &.{},
    refs: [4]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b q4_attn_merge_gate, 16 heads over 16 key parts";
        return .{ .name = if (control) "control: " ++ base ++ ", gate read from the query half" else base, .accum = .f32, .depth = depth16, .out = .bf16, .served = &served, .sums = fp32_sums };
    }

    fn depth16(_: c.Shape) usize {
        return 16;
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.role(a, file);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "h * 2 * D + D + d]", .to = "h * 2 * D + d]" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
    }

    fn free(p: *Self) void {
        p.a.free(p.po);
        p.a.free(p.pm);
        p.a.free(p.gp);
        p.a.free(p.err);
        p.po = &.{};
        p.pm = &.{};
        p.gp = &.{};
        p.err = &.{};
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.k != NPART) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        const parts_n = p.rows * NQ * NPART;
        p.po = try p.a.alloc(f32, parts_n * HD);
        p.pm = try p.a.alloc(f32, parts_n * 2);
        p.gp = try p.a.alloc(u16, p.rows * PW);
        p.err = try p.a.alloc(f64, p.count());
        var prng = P.rngOf(seed);
        const rng = prng.random();
        P.fillF32(rng, p.po, 2);
        P.fillBf16(rng, p.gp, 3);
        for (0..parts_n) |i| {
            // every fifth part is empty (as a key list too short to reach it leaves it), but the first never is
            const empty = i % NPART != 0 and i % 5 == 3;
            p.pm[2 * i] = if (empty) -std.math.inf(f32) else (rng.float(f32) * 2 - 1) * 3;
            p.pm[2 * i + 1] = if (empty) 0 else 0.5 + 3.5 * rng.float(f32);
            if (empty) @memset(p.po[i * HD ..][0..HD], 0);
        }
        if (fill == .nonfinite) {
            p.po[(1 * NQ * NPART + 4) * HD + 17] = std.math.nan(f32);
            p.po[(2 * NQ * NPART + 3 * NPART + 1) * HD + 200] = std.math.inf(f32);
            p.gp[3 * PW + 2 * HD + HD + 5] = P.nan16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.po));
        p.refs[1] = try p.rig.input(P.bytesOf(p.pm));
        p.refs[2] = try p.rig.input(P.bytesOf(p.gp));
        p.refs[3] = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        const geo = src.grid(file, false, p.rows);
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]) }, geo[0], geo[1]);
    }

    pub fn count(p: *const Self) usize {
        return p.rows * NQ * HD;
    }

    fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
        var w: [NPART]E = undefined;
        var t: [NPART]E = undefined;
        var sc: [NPART]f64 = undefined;
        for (0..p.rows) |r| for (0..NQ) |h| {
            const at = (r * NQ + h) * NPART;
            var top: f64 = -std.math.inf(f64);
            for (0..NPART) |k| top = @max(top, p.pm[(at + k) * 2]);
            for (&w, 0..) |*x, k| {
                const mk = p.pm[(at + k) * 2];
                x.* = if (mk == -std.math.inf(f32)) E.of(0) else E.of(mk).sub(E.of(top)).r32(1).exp();
            }
            for (&t, 0..) |*x, k| x.* = E.of(p.pm[(at + k) * 2 + 1]).mul(w[k]);
            const total = er.sum(m, &t, NPART, &sc);
            for (0..HD) |d| {
                for (&t, 0..) |*x, k| x.* = E.of(p.po[(at + k) * HD + d]).mul(w[k]);
                const acc = er.sum(m, &t, NPART, &sc);
                const ratio = acc.div(total).r32(3).bf();
                const gate_v = er.at(p.gp, r * PW + h * 2 * HD + HD + d).sig().bf();
                const o = ratio.mul(gate_v).r32(1).bf();
                out[(r * NQ + h) * HD + d] = o.v;
                if (errs) |e| e[(r * NQ + h) * HD + d] = o.e;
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

/// fz_kv_write: copies each row's keys, values, and indexer key into its cache position.
pub const KvWrite = struct {
    const Self = @This();
    const CAP = 64;
    const POS = 21;
    const served = [_]c.Shape{ .{ .rows = 1, .n = KVH * HD, .k = CAP }, .{ .rows = 4, .n = KVH * HD, .k = CAP }, .{ .rows = 16, .n = KVH * HD, .k = CAP } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    kout: []u16 = &.{},
    proj: []u16 = &.{},
    before: [3][]u16 = .{ &.{}, &.{}, &.{} },
    meta: [3]u32 = .{ POS, CAP, 0 },
    refs: [5]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b fz_kv_write, 2 key heads of 256 and the indexer row";
        return .{ .name = if (control) "control: " ++ base ++ ", every row onto one position" else base, .accum = .none, .depth = none, .out = .bf16, .served = &served };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.glue(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "cap + pos + r) * 256", .to = "cap + pos) * 256" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "fz_kv_write", edit) };
    }

    fn free(p: *Self) void {
        p.a.free(p.kout);
        p.a.free(p.proj);
        for (p.before) |x| p.a.free(x);
        p.kout = &.{};
        p.proj = &.{};
        p.before = .{ &.{}, &.{}, &.{} };
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    fn lens(rows: usize) [3]usize {
        return .{ KVH * CAP * HD, KVH * CAP * HD, (POS + rows) * 128 };
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.k != CAP) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.meta[2] = @intCast(p.rows);
        var prng = P.rngOf(seed);
        const rng = prng.random();
        p.kout = try p.a.alloc(u16, p.rows * KVH * HD);
        p.proj = try p.a.alloc(u16, p.rows * PW);
        P.fillBf16(rng, p.kout, 2);
        P.fillBf16(rng, p.proj, 2);
        for (&p.before, lens(p.rows)) |*x, n| {
            x.* = try p.a.alloc(u16, n);
            P.fillBf16(rng, x.*, 2);
        }
        if (fill == .nonfinite) {
            p.kout[5] = P.nan16;
            p.proj[1 * PW + VALUE_AT + 3] = P.inf16;
            p.proj[2 * PW + INDEX_AT + 100] = P.ninf16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.kout));
        p.refs[1] = try p.rig.input(P.bytesOf(p.proj));
        for (0..3, lens(p.rows)) |i, n| p.refs[2 + i] = try p.rig.output(n * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        for (0..3) |i| @memcpy(p.rig.bytes(r[2 + i], p.before[i].len * 2), P.bytesOf(p.before[i]));
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]), P.val(&p.meta) }, .{ p.rows * 512, 1, 1 }, .{ 256, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        const l = lens(p.rows);
        return l[0] + l[1] + l[2];
    }

    pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
        const l = lens(p.rows);
        var at: usize = 0;
        for (p.before) |x| for (x) |v| {
            want[at] = c.fromBf16(v);
            at += 1;
        };
        for (0..p.rows) |r| for (0..KVH * HD) |j| {
            const cell = ((j >> 8) * CAP + POS + r) * HD + (j & 255);
            want[cell] = c.fromBf16(p.kout[r * KVH * HD + j]);
            want[l[0] + cell] = c.fromBf16(p.proj[r * PW + VALUE_AT + j]);
            if (j < 128) want[l[0] + l[1] + (POS + r) * 128 + j] = c.fromBf16(p.proj[r * PW + INDEX_AT + j]);
        };
        @memset(mag, 0);
    }

    pub fn bounds(_: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }
};

/// fz_bcast_add: a row's embedding added to each of its 4 streams, one bf16 rounding.
pub const BcastAdd = struct {
    const Self = @This();
    const D = 2048;
    const W = 4 * D;
    const served = [_]c.Shape{ .{ .rows = 1, .n = W, .k = 2 }, .{ .rows = 4, .n = W, .k = 2 }, .{ .rows = 16, .n = W, .k = 2 } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    e: []u16 = &.{},
    hs: []u16 = &.{},
    err: []f64 = &.{},
    n: [1]u32 = .{0},
    refs: [3]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b fz_bcast_add, an embedding over 4 streams of 2048";
        return .{ .name = if (control) "control: " ++ base ++ ", the embedding read 1024 wide" else base, .accum = .none, .depth = none, .out = .bf16, .served = &served };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.glue(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "+ i % 2048]", .to = "+ i % 1024]" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "fz_bcast_add", edit) };
    }

    fn free(p: *Self) void {
        p.a.free(p.e);
        p.a.free(p.hs);
        p.a.free(p.err);
        p.e = &.{};
        p.hs = &.{};
        p.err = &.{};
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != W) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.n[0] = @intCast(p.rows * W);
        var prng = P.rngOf(seed);
        const rng = prng.random();
        p.e = try p.a.alloc(u16, p.rows * D);
        p.hs = try p.a.alloc(u16, p.rows * W);
        p.err = try p.a.alloc(f64, p.count());
        P.fillBf16(rng, p.e, 4);
        P.fillBf16(rng, p.hs, 4);
        if (fill == .nonfinite) {
            p.e[3] = P.nan16;
            p.hs[2 * W + 9] = P.inf16;
            p.hs[W + 4000] = P.ninf16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.e));
        p.refs[1] = try p.rig.input(P.bytesOf(p.hs));
        p.refs[2] = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.val(&p.n) }, .{ p.rows * W, 1, 1 }, .{ 256, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        return p.rows * W;
    }

    pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
        for (want, p.err, 0..) |*w, *e, i| {
            const v = er.at(p.e, (i / W) * D + i % D).add(er.at(p.hs, i)).r32(1).bf();
            w.* = v.v;
            e.* = v.e;
        }
        @memset(mag, 0);
    }

    pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
        @memcpy(allow, p.err);
    }
};
