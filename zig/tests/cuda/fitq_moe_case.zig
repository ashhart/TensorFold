//! Seeded FITQ expert layer on the card: routing, grouped call and each expert alone (fitq-contract).
const std = @import("std");
const cuda = @import("cuda");
const ref = @import("fitq_ref.zig");
const fq = cuda.fitq;
const moe = fq.moe;
const Buf = cuda.DeviceBuffer;

/// A layer's geometry and codes: experts, hidden H, intermediate I, picks a row (skip id fills other slots).
pub const Geo = struct {
    name: []const u8,
    experts: u32,
    dims: u32,
    width: u32,
    topk: u32,
    slots: u32,
    gu: fq.Code,
    dn: fq.Code,
    gu_in: u32,
    dn_in: u32,
    gu_out: u32,
    dn_out: u32,
    /// Mixed codes: expert e's gate_up is gu_mix[e % len], down is dn_mix[(e / 2 + e % 3) % len].
    gu_mix: []const fq.Code = &.{},
    dn_mix: []const fq.Code = &.{},
    ranks: u32 = 1,
};

/// The seven packed codes of FITQ's flagship routed-expert allocation.
pub const fq10_mix7 = [_]fq.Code{ .t4, .t5, .t2p5, .t3p5, .t2, .t3, .t6 };

/// Matrix j of a layer: gate_up [2I, H] of expert j (j < E), down [H, I] of expert j - E.
pub const Shape = struct { code: fq.Code, n: u32, k: u32, rot_in: u32, rot_out: u32 };

pub fn shapeOf(g: Geo, j: usize) Shape {
    if (j < g.experts) {
        const code = if (g.gu_mix.len > 0) g.gu_mix[j % g.gu_mix.len] else g.gu;
        return .{ .code = code, .n = 2 * g.width, .k = g.dims, .rot_in = g.gu_in, .rot_out = g.gu_out };
    }
    const e = j - g.experts;
    const code = if (g.dn_mix.len > 0) g.dn_mix[(e / 2 + e % 3) % g.dn_mix.len] else g.dn;
    return .{ .code = code, .n = g.dims, .k = g.width, .rot_in = g.dn_in, .rot_out = g.dn_out };
}

fn unitOf(code: fq.Code) f64 {
    return switch (code) {
        .t2 => 0.01878814958035946,
        .t2p5 => 0.020539404824376106,
        .t3 => 0.022412287071347237,
        .t3p5 => 0.14546477794647217,
        .t4 => 0.12019883841276169,
        .t5 => 0.033017490059137344,
        .t6 => 0.036778420209884644,
        .plain8 => 1.0 / 127.0,
    };
}

fn signWords(a: std.mem.Allocator, n: usize, seed: u64) ![]u32 {
    const w = try a.alloc(u32, (n + 31) / 32);
    for (w, 0..) |*v, i| v.* = ref.rndWord(seed, i);
    if (n % 32 != 0) w[w.len - 1] &= (@as(u32, 1) << @intCast(n % 32)) - 1;
    return w;
}

/// The kernels a layer call takes: the A8 kernels, the experts' and the router plan's (experts.cu).
pub const Kit = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const fq.Kernels,
    e: moe.Experts,
    mod: cuda.Module,
    router: cuda.grouped.Router,

    pub fn init(d: *const cuda.Driver, s: cuda.Stream, k: *const fq.Kernels) !Kit {
        var e = try moe.Experts.load(d);
        errdefer e.unload();
        var mod = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer mod.unload();
        return .{ .d = d, .s = s, .k = k, .e = e, .mod = mod, .router = try cuda.grouped.Router.resolve(mod) };
    }

    pub fn deinit(kit: *Kit) void {
        kit.mod.unload();
        kit.e.unload();
    }
};

fn rnd(seed: u64, j: usize, tag: u64) u64 {
    return seed *% 1000003 +% @as(u64, j) *% 64 +% tag;
}

/// A seeded layer: every expert's record repacked on the card (one buffer), its moe tables, the CPU's planes.
pub const Layer = struct {
    geo: Geo,
    buf: Buf,
    owned: moe.Owned,
    /// [2E]: gate_up of expert e at e, down at E + e; their input sign words on the card and the host.
    ms: []fq.Matrix,
    signs: []u64,
    sg: [][]const u32,
    q: [][]u8,
    srow: [][]u16,
    osign: []?[]u32,

    pub fn deinit(l: *Layer) void {
        l.owned.free();
        l.buf.free();
    }

    /// Records from random stream words, finite fp16 row scales; planes = the CPU's decode.
    pub fn init(a: std.mem.Allocator, gpa: std.mem.Allocator, kit: *const Kit, g: Geo, seed: u64) !Layer {
        const e2: usize = 2 * g.experts;
        var l: Layer = .{
            .geo = g,
            .buf = undefined,
            .owned = undefined,
            .ms = try a.alloc(fq.Matrix, e2),
            .signs = try a.alloc(u64, e2),
            .sg = try a.alloc([]const u32, e2),
            .q = try a.alloc([]u8, e2),
            .srow = try a.alloc([]u16, e2),
            .osign = try a.alloc(?[]u32, e2),
        };
        const offs = try gpa.alloc([4]usize, e2);
        defer gpa.free(offs);
        var pos: usize = 0;
        var most: [2]usize = .{ 0, 0 };
        for (offs, 0..) |*o, j| {
            const sh = shapeOf(g, j);
            const sign_len = if (j == 0 or j >= g.experts) (sh.k + 31) / 32 * 4 else 0;
            const lens = [4]usize{ try fq.layout(sh.code, sh.n, sh.k), sh.n * 2, (sh.n + 31) / 32 * 4, sign_len };
            for (lens, 0..) |len, i| {
                o[i] = pos;
                pos = std.mem.alignForward(usize, pos + len, 256);
            }
            most = .{ @max(most[0], fq.fileBytes(sh.code, sh.n, sh.k)), @max(most[1], @as(usize, sh.n) * sh.k) };
        }
        l.buf = try Buf.alloc(kit.d, pos);
        errdefer l.buf.free();
        var stage = try Buf.alloc(kit.d, most[0]);
        defer stage.free();
        var plane = try Buf.alloc(kit.d, most[1]);
        defer plane.free();
        const gsg = try signWords(a, g.dims, rnd(seed, 0, 7));
        for (0..e2) |j| {
            const sh = shapeOf(g, j);
            const words = try gpa.alloc(u32, fq.fileBytes(sh.code, sh.n, sh.k) / 4);
            defer gpa.free(words);
            for (words, 0..) |*w, i| w.* = std.mem.nativeToLittle(u32, ref.rndWord(rnd(seed, j, 1), i));
            try stage.upload(0, std.mem.sliceAsBytes(words));
            const w = l.buf.ptr + offs[j][0];
            try kit.k.repack(kit.s, sh.code, stage.ptr, sh.n, sh.k, w);
            try kit.k.qplane(kit.s, sh.code, w, sh.n, sh.k, plane.ptr);
            try kit.s.synchronize();
            l.q[j] = try a.alloc(u8, @as(usize, sh.n) * sh.k);
            try plane.download(0, l.q[j]);
            if (j == 0 or j == e2 - 1) {
                const cq = try ref.qplane(gpa, sh.code, std.mem.sliceAsBytes(words), sh.n, sh.k);
                defer gpa.free(cq);
                if (!std.mem.eql(u8, cq, l.q[j])) return error.FitqPlaneDiffers;
            }
            l.srow[j] = try a.alloc(u16, sh.n);
            for (l.srow[j], 0..) |*s, i| {
                const u = ref.rndWord(rnd(seed, j, 2), i);
                s.* = @truncate((u & 0x8000) | ((9 + (u >> 16) % 7) << 10) | (u & 0x3FF));
            }
            try l.buf.upload(offs[j][1], std.mem.sliceAsBytes(l.srow[j]));
            l.osign[j] = if (sh.rot_out <= 1) null else try signWords(a, sh.n, rnd(seed, j, 3));
            if (l.osign[j]) |o| try l.buf.upload(offs[j][2], std.mem.sliceAsBytes(o));
            l.sg[j] = if (j < g.experts) gsg else try signWords(a, sh.k, rnd(seed, j, 4));
            const at = if (j < g.experts) offs[0][3] else offs[j][3];
            if (j == 0 or j >= g.experts) try l.buf.upload(at, std.mem.sliceAsBytes(l.sg[j]));
            l.signs[j] = l.buf.ptr + at;
            l.ms[j] = .{
                .code = sh.code,
                .w = w,
                .n = sh.n,
                .k = sh.k,
                .srow = l.buf.ptr + offs[j][1],
                .osign = if (sh.rot_out > 1) l.buf.ptr + offs[j][2] else 0,
                .rot_in = sh.rot_in,
                .rot_out = sh.rot_out,
                .unit = unitOf(sh.code),
            };
        }
        const e = g.experts;
        l.owned = try moe.Owned.init(kit.d, kit.s, gpa, l.ms[0..e], l.signs[0..e], l.ms[e..], l.signs[e..]);
        l.owned.layer.ranks = g.ranks;
        return l;
    }
};

/// Each row's picks: `topk` distinct experts (row r's first is hot expert r % 3), skip id in other slots.
pub fn picks(a: std.mem.Allocator, g: Geo, rows: usize, seed: u64) ![]i32 {
    const p = try a.alloc(i32, rows * g.slots);
    for (0..rows) |r| {
        const row = p[r * g.slots ..][0..g.slots];
        var n: usize = 0;
        var i: u64 = 0;
        while (n < g.topk) : (i += 1) {
            const e: i32 = @intCast(if (n == 0) r % 3 else ref.rndWord(seed, r * 4096 + i) % g.experts);
            if (std.mem.indexOfScalar(i32, row[0..n], e) == null) {
                row[n] = e;
                n += 1;
            }
        }
        @memset(row[g.topk..], @intCast(g.experts));
    }
    return p;
}

/// bf16 token rows [rows][H] (fitq_ref.inVal: identical values across plans).
pub fn rowsIn(a: std.mem.Allocator, g: Geo, rows: usize, seed: u64) ![]u16 {
    const x = try a.alloc(u16, rows * g.dims);
    for (x, 0..) |*v, i| v.* = ref.inVal(seed, i / g.dims, i % g.dims);
    return x;
}

/// Each expert alone through the dense kernels: every routed pair's fp32 row into out [rows * slots][H].
pub fn alone(gpa: std.mem.Allocator, kit: *const Kit, l: *const Layer, x: u64, ph: []const i32, rows: usize, out: []u32) !void {
    const g = l.geo;
    const k = kit.k;
    const s = kit.s;
    const ldh = fq.rowPitch(g.dims);
    const ldi = fq.rowPitch(g.width);
    const top = @max(2 * g.width, g.dims);
    const lens = [_]usize{
        rows * ldh,           rows * 4,         rows * 4,         16 * 4,
        16 * 2 * g.width * 2, 16 * g.width * 2, 16 * ldi,         16 * 4,
        16 * 4,               16 * g.dims * 2,  fq.accBytes(top), fq.countBytes(top),
    };
    var off: [lens.len]usize = undefined;
    var pos: usize = 0;
    for (lens, &off) |len, *o| {
        o.* = pos;
        pos = std.mem.alignForward(usize, pos + len, 256);
    }
    var b = try Buf.alloc(kit.d, pos);
    defer b.free();
    try b.fill8(0, s.handle);
    const xin: fq.Rows = .{ .xq = b.ptr + off[0], .ldx = ldh, .amax = b.ptr + off[1], .sum = b.ptr + off[2] };
    try k.produce(s, x, g.dims, g.dims, g.gu_in, l.signs[0], 0, 0, xin, @intCast(rows), 0);
    const host = try gpa.alloc(u16, 16 * g.dims);
    defer gpa.free(host);
    var tok: [16]i32 = undefined;
    var pair: [16]usize = undefined;
    for (0..g.experts) |e| {
        var n: usize = 0;
        for (0..rows * g.slots) |pi| {
            if (ph[pi] != @as(i32, @intCast(e))) continue;
            tok[n] = @intCast(pi / g.slots);
            pair[n] = pi;
            n += 1;
            if (n < 16) continue;
            try aloneChunk(kit, l, e, b, &off, xin, tok[0..n], pair[0..n], host, out);
            n = 0;
        }
        if (n > 0) try aloneChunk(kit, l, e, b, &off, xin, tok[0..n], pair[0..n], host, out);
    }
}

fn aloneChunk(kit: *const Kit, l: *const Layer, e: usize, b: Buf, off: []const usize, xin: fq.Rows, tok: []const i32, pair: []const usize, host: []u16, out: []u32) !void {
    const g = l.geo;
    const k = kit.k;
    const s = kit.s;
    const n: u32 = @intCast(tok.len);
    const ldi = fq.rowPitch(g.width);
    const xd: fq.Rows = .{ .xq = b.ptr + off[6], .ldx = ldi, .amax = b.ptr + off[7], .sum = b.ptr + off[8] };
    try s.synchronize();
    try b.upload(off[3], std.mem.sliceAsBytes(tok));
    var x = xin;
    x.tok_in = b.ptr + off[3];
    var t = [1]fq.Seg{try fq.segment(l.ms[e], x, .{ .y = b.ptr + off[4], .ldo = 2 * g.width, .acc = b.ptr + off[10], .cnt = b.ptr + off[11] })};
    _ = fq.plan(&t, k.sms, 0);
    try k.decode(s, l.ms[e].code, &t, n);
    for (0..n) |j| {
        const gate = b.ptr + off[4] + j * 2 * g.width * 2;
        const feed: fq.fuse.Feed = .{
            .rot_in = g.dn_in,
            .signs = l.signs[g.experts + e],
            .x = .{ .xq = xd.xq + j * ldi, .ldx = ldi, .amax = xd.amax + 4 * j, .sum = xd.sum + 4 * j },
        };
        try k.fused.act(s, .{ .gate = gate, .up = gate + g.width * 2, .out = b.ptr + off[5] + j * g.width * 2, .d = g.width, .params = 0, .xs = 0 }, 1, feed);
    }
    t[0] = try fq.segment(l.ms[g.experts + e], xd, .{ .y = b.ptr + off[9], .ldo = g.dims, .acc = b.ptr + off[10], .cnt = b.ptr + off[11] });
    _ = fq.plan(&t, k.sms, 0);
    try k.decode(s, l.ms[g.experts + e].code, &t, n);
    try s.synchronize();
    try b.download(off[9], std.mem.sliceAsBytes(host[0 .. n * g.dims]));
    for (pair, 0..) |pi, j| for (0..g.dims) |c| {
        out[pi * g.dims + c] = @as(u32, host[j * g.dims + c]) << 16;
    };
}
