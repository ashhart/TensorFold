//! Five-gate Metal contract suite for NemoChonk fast wide-residual kernels and Flash-422B tail coverage.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const nc_lib = @import("nemochonk_metallib");
const wide_sources = @import("nemochonk_wide_sources");

const c = contract.spec;
const g = contract.gates;

const base = "nemochonk wide ";
const max_hidden: usize = 4 * 256 * 8;
const rms_why = "a bf16 output follows the sum of squares as ss^-1/2: a bf16 sum's error is a few output ulps";

pub const Kind = enum { read_norm, write_read };

const WideFastArgs = extern struct {
    D: u32,
    rows: u32,
    eps: f32,
    flags: u32,
    ww: [3]f32,
    rt: [3]f32,
    f1: [3]f32,
    f2: [3]f32,
};

const served_shapes = [_]c.Shape{
    .{ .rows = 6, .n = 1, .k = 5632 },
    .{ .rows = 1, .n = 1, .k = 5632 },
    .{ .rows = 2, .n = 1, .k = 5632 },
    .{ .rows = 3, .n = 1, .k = 5632 },
    .{ .rows = 5, .n = 1, .k = 5632 },
    .{ .rows = 8, .n = 1, .k = 5632 },
    .{ .rows = 9, .n = 1, .k = 5632 },
    .{ .rows = 12, .n = 1, .k = 5632 },
    .{ .rows = 16, .n = 1, .k = 5632 },
    .{ .rows = 17, .n = 1, .k = 5632 },
    .{ .rows = 32, .n = 1, .k = 5632 },
    .{ .rows = 6, .n = 1, .k = 3072 },
    .{ .rows = 2, .n = 1, .k = 4096 },
    .{ .rows = 8, .n = 1, .k = 8192 },
};

fn wideDepth(s: c.Shape) usize {
    return s.k / 256 + 16;
}

pub fn spec(kind: Kind, name: []const u8) c.Spec {
    const tiles = [_]c.Tile{ .{ .size = 16, .step = 1, .min = 1 }, .{}, .{ .size = 4096, .step = 256, .min = 256 } };
    return .{
        .name = name,
        .accum = .f32,
        .depth = wideDepth,
        .ops = 8,
        .mids = 1,
        .out = .bf16,
        .in_place = kind == .write_read,
        .tiles = tiles,
        .served = &served_shapes,
        .sums = .{ .bf16 = 0, .why = rms_why },
    };
}

pub fn wideAuxFlags(rows: u32, has_extra: bool, has_read2: bool, want_aux1: bool, want_aux2: bool) u32 {
    var f: u32 = 0;
    if (has_extra) f |= 1;
    if (has_read2) f |= 2;
    if (want_aux1 and rows <= 2) f |= 8 else if (want_aux1 and rows >= 6 and rows <= 16) f |= 4;
    if (want_aux2 and has_read2 and rows <= 2) f |= 32 else if (want_aux2 and has_read2 and rows >= 6 and rows <= 16) f |= 16;
    return f;
}

fn bfRound(x: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(x)));
}

fn castAcc(acc: c.Accum, x: f64) f64 {
    return switch (acc) {
        .none => x,
        .f32 => @as(f32, @floatCast(x)),
        .f16 => @as(f16, @floatCast(x)),
        .bf16 => bfRound(x),
    };
}

fn reduceSum(a: std.mem.Allocator, acc: c.Accum, order: g.Order, terms: []const f64) !f64 {
    if (acc == .none) {
        var total: f64 = 0;
        for (terms) |v| total += v;
        return total;
    }
    switch (order) {
        .sequential => {
            var total: f64 = 0;
            for (terms) |v| total = castAcc(acc, total + castAcc(acc, v));
            return total;
        },
        .pairwise => {
            var cur = try a.alloc(f64, terms.len);
            defer a.free(cur);
            for (terms, 0..) |v, i| cur[i] = castAcc(acc, v);
            var n = cur.len;
            while (n > 1) {
                var out_i: usize = 0;
                var i: usize = 0;
                while (i + 1 < n) : (i += 2) {
                    cur[out_i] = castAcc(acc, cur[i] + cur[i + 1]);
                    out_i += 1;
                }
                if (i < n) {
                    cur[out_i] = cur[i];
                    out_i += 1;
                }
                n = out_i;
            }
            return cur[0];
        },
        .strided => {
            var lanes: [256]f64 = @splat(0);
            const d8_len = terms.len / 8;
            for (0..256) |tid| {
                var d8 = tid;
                while (d8 < d8_len) : (d8 += 256) {
                    var vec: f64 = 0;
                    for (0..8) |j| vec = castAcc(acc, vec + castAcc(acc, terms[d8 * 8 + j]));
                    lanes[tid] = castAcc(acc, lanes[tid] + vec);
                }
            }
            var sg: [8]f64 = @splat(0);
            for (0..8) |s| {
                var sum: f64 = 0;
                for (0..32) |l| sum = castAcc(acc, sum + lanes[s * 32 + l]);
                sg[s] = sum;
            }
            const lo = castAcc(acc, castAcc(acc, sg[0] + sg[1]) + castAcc(acc, sg[2] + sg[3]));
            const hi = castAcc(acc, castAcc(acc, sg[4] + sg[5]) + castAcc(acc, sg[6] + sg[7]));
            return castAcc(acc, lo + hi);
        },
    }
}

fn wavePackIndex(rows: usize, r: usize, d: usize) usize {
    const d8 = d >> 3;
    return (((d8 >> 5) * rows + r) * 32 + (d8 & 31)) * 8 + (d & 7);
}

fn controlSource(a: std.mem.Allocator, kind: Kind) ![]u8 {
    const base_src = try wide_sources.standalone(a);
    defer a.free(base_src);
    const fn_marker = switch (kind) {
        .read_norm => "void nc_wide_read_norm_fast(",
        .write_read => "void nc_wide_write_read_fast(",
    };
    const fn_start = std.mem.indexOf(u8, base_src, fn_marker) orelse return error.ControlNotPlanted;
    const needle = "const uint4 p1 = uint4(nc_wf_pack_bf4(m1a[cnt] * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u)),";
    const hit = std.mem.indexOfPos(u8, base_src, fn_start, needle) orelse return error.ControlNotPlanted;
    const repl = "const float4 ctl1a = (cnt >= 2u) ? float4(9.0f) : m1a[cnt];\n" ++
        "    const uint4 p1 = uint4(nc_wf_pack_bf4(ctl1a * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u)),";
    return std.mem.concat(a, u8, &.{ base_src[0..hit], repl, base_src[hit + needle.len ..] });
}

fn loadPipeline(a: std.mem.Allocator, device: mtl.Device, lib: mtl.Library, kind: Kind, control: bool) !mtl.Pipeline {
    const sym = switch (kind) {
        .read_norm => "nc_wide_read_norm_fast",
        .write_read => "nc_wide_write_read_fast",
    };
    const pipe = if (!control) try mtl.Pipeline.init(device, lib, sym, false) else blk: {
        const src = try controlSource(a, kind);
        defer a.free(src);
        break :blk try rig_.pipeline(device, src, sym);
    };
    errdefer pipe.deinit();
    if (rig_.tgMemory(pipe) != 64) return error.ThreadgroupMemoryMismatch;
    return pipe;
}

const vt = g.hooks(Proj);

pub const Proj = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: rig_.Rig,
    kind: Kind,
    control: bool,
    name: []const u8,
    pipe: mtl.Pipeline,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    args: WideFastArgs = undefined,
    streams_h: []u16 = &.{},
    update_h: []u16 = &.{},
    extra_h: []u16 = &.{},
    nw1_h: []u16 = &.{},
    nw2_h: []u16 = &.{},
    streams_in: rig_.Ref = undefined,
    streams_out: rig_.Ref = undefined,
    update_ref: rig_.Ref = undefined,
    extra_ref: rig_.Ref = undefined,
    nw1_ref: rig_.Ref = undefined,
    nw2_ref: rig_.Ref = undefined,
    out1_ref: rig_.Ref = undefined,
    out2_ref: rig_.Ref = undefined,
    aux1_ref: rig_.Ref = undefined,
    aux2_ref: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library, kind: Kind, control: bool, name: []const u8) !Proj {
        return .{
            .a = a,
            .arena = std.heap.ArenaAllocator.init(a),
            .rig = .{ .a = a, .device = device, .queue = queue },
            .kind = kind,
            .control = control,
            .name = name,
            .pipe = try loadPipeline(a, device, lib, kind, control),
        };
    }

    pub fn deinit(p: *Proj) void {
        p.pipe.deinit();
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.kind, p.name), .ctx = p, .vt = &vt, .control = if (p.control) .shapes else null };
    }

    pub fn count(p: *Proj) usize {
        const rd = p.shape.rows * p.shape.k;
        var total: usize = if (p.kind == .write_read) 3 * rd else 0;
        total += rd;
        if ((p.args.flags & 2) != 0) total += rd;
        if ((p.args.flags & 4) != 0) total += rd;
        if ((p.args.flags & 16) != 0) total += rd;
        return total;
    }

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 64 or shape.k == 0 or shape.k > max_hidden or shape.k % 256 != 0) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        const rows = shape.rows;
        const d = shape.k;
        const aa = p.arena.allocator();
        p.streams_h = try aa.alloc(u16, rows * 3 * d);
        p.update_h = if (p.kind == .write_read) try aa.alloc(u16, rows * d) else &.{};
        p.extra_h = if (p.kind == .write_read) try aa.alloc(u16, rows * d) else &.{};
        p.nw1_h = try aa.alloc(u16, d);
        p.nw2_h = try aa.alloc(u16, d);
        p.args = .{
            .D = @intCast(d),
            .rows = @intCast(rows),
            .eps = 1e-6,
            .flags = wideAuxFlags(@intCast(rows), p.kind == .write_read, true, true, true),
            .ww = .{ 0.5, 0.25, 0.75 },
            .rt = .{ 0.5, 0.75, 0.25 },
            .f1 = .{ 0.75, 0.5, 0.25 },
            .f2 = .{ 0.25, 0.75, 0.5 },
        };
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        switch (fill) {
            .random => {
                p.args.ww = .{ c.fromBf16(c.toBf16(0.625)), c.fromBf16(c.toBf16(1.125)), c.fromBf16(c.toBf16(0.875)) };
                p.args.rt = .{ c.fromBf16(c.toBf16(0.9375)), c.fromBf16(c.toBf16(0.96875)), c.fromBf16(c.toBf16(0.90625)) };
                p.args.f1 = .{ c.fromBf16(c.toBf16(0.6875)), c.fromBf16(c.toBf16(0.3125)), c.fromBf16(c.toBf16(0.5625)) };
                p.args.f2 = .{ c.fromBf16(c.toBf16(0.28125)), c.fromBf16(c.toBf16(0.65625)), c.fromBf16(c.toBf16(0.4375)) };
                for (p.streams_h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 3.0);
                for (p.update_h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 2.0);
                for (p.extra_h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 1.5);
                for (p.nw1_h) |*v| v.* = c.toBf16(0.25 + rng.float(f32) * 1.5);
                for (p.nw2_h) |*v| v.* = c.toBf16(-1.25 + rng.float(f32) * 2.5);
            },
            .nonfinite => {
                for (p.streams_h, 0..) |*v, i| v.* = c.toBf16(0.5 + @as(f32, @floatFromInt(i % 7)) * 0.25);
                for (p.update_h) |*v| v.* = c.toBf16(0.5);
                for (p.extra_h) |*v| v.* = c.toBf16(0.25);
                for (p.nw1_h) |*v| v.* = c.toBf16(1.0);
                for (p.nw2_h) |*v| v.* = c.toBf16(0.75);
                const tail_col = if (d > 4096) 4096 else d / 2;
                p.streams_h[0] = c.toBf16(std.math.nan(f32));
                if (rows > 1) p.streams_h[(1 * 3 + 1) * d + (d - 1)] = c.toBf16(std.math.inf(f32));
                if (rows > 2) p.streams_h[(2 * 3 + 2) * d + tail_col] = c.toBf16(-std.math.inf(f32));
            },
            .stress => {
                p.args.f1 = .{ 1.0, 0.5, 0.5 };
                p.args.f2 = .{ 0.5, 1.0, 0.5 };
                @memset(p.streams_h, c.toBf16(4.0));
                @memset(p.update_h, c.toBf16(4.0));
                @memset(p.extra_h, c.toBf16(0.0));
                @memset(p.nw1_h, c.toBf16(1.0));
                @memset(p.nw2_h, c.toBf16(1.0));
            },
        }
        p.streams_in = try p.rig.input(std.mem.sliceAsBytes(p.streams_h));
        p.update_ref = if (p.kind == .write_read) try p.rig.input(std.mem.sliceAsBytes(p.update_h)) else p.streams_in;
        p.extra_ref = if (p.kind == .write_read) try p.rig.input(std.mem.sliceAsBytes(p.extra_h)) else p.streams_in;
        p.nw1_ref = try p.rig.input(std.mem.sliceAsBytes(p.nw1_h));
        p.nw2_ref = try p.rig.input(std.mem.sliceAsBytes(p.nw2_h));
        if (p.kind == .write_read) p.streams_out = try p.rig.output(rows * 3 * d * 2);
        p.out1_ref = try p.rig.output(rows * d * 2);
        p.out2_ref = try p.rig.output(rows * d * 2);
        p.aux1_ref = if ((p.args.flags & 4) != 0)
            try p.rig.output(rows * d * 2)
        else if ((p.args.flags & 8) != 0)
            try p.rig.scratch(rows * d * 4)
        else
            p.out1_ref;
        p.aux2_ref = if ((p.args.flags & 16) != 0)
            try p.rig.output(rows * d * 2)
        else if ((p.args.flags & 32) != 0)
            try p.rig.scratch(rows * d * 4)
        else
            p.out2_ref;
        return true;
    }

    pub fn run(p: *Proj) !void {
        if (p.kind == .write_read) {
            const bytes = p.shape.rows * 3 * p.shape.k * 2;
            @memcpy(p.rig.bytes(p.streams_out, bytes), p.rig.bytes(p.streams_in, bytes));
        }
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        if (p.kind == .read_norm) {
            e.setBuffer(p.streams_in.buf, p.streams_in.off, 0);
            e.setBuffer(p.nw1_ref.buf, p.nw1_ref.off, 1);
            e.setBuffer(p.out1_ref.buf, p.out1_ref.off, 2);
            e.setBuffer(p.nw2_ref.buf, p.nw2_ref.off, 3);
            e.setBuffer(p.out2_ref.buf, p.out2_ref.off, 4);
            e.setBuffer(p.aux1_ref.buf, p.aux1_ref.off, 5);
            e.setBuffer(p.aux2_ref.buf, p.aux2_ref.off, 6);
            e.setValue(p.args, 7);
        } else {
            e.setBuffer(p.streams_out.buf, p.streams_out.off, 0);
            e.setBuffer(p.update_ref.buf, p.update_ref.off, 1);
            e.setBuffer(p.extra_ref.buf, p.extra_ref.off, 2);
            e.setBuffer(p.nw1_ref.buf, p.nw1_ref.off, 3);
            e.setBuffer(p.out1_ref.buf, p.out1_ref.off, 4);
            e.setBuffer(p.nw2_ref.buf, p.nw2_ref.off, 5);
            e.setBuffer(p.out2_ref.buf, p.out2_ref.off, 6);
            e.setBuffer(p.aux1_ref.buf, p.aux1_ref.off, 7);
            e.setBuffer(p.aux2_ref.buf, p.aux2_ref.off, 8);
            e.setValue(p.args, 9);
        }
        e.dispatchGroups(mtl.Size.of(p.args.rows, 1, 1), mtl.Size.of(256, 1, 1));
        try p.rig.finish(pass);
    }

    fn computeModel(p: *Proj, acc: c.Accum, order: g.Order, want: []f64, mag: []f64) !void {
        const rows = p.shape.rows;
        const d = p.shape.k;
        const rd = rows * d;
        const aa = p.arena.allocator();
        const m1 = try aa.alloc(f64, d);
        const m2 = try aa.alloc(f64, d);
        const sq1 = try aa.alloc(f64, d);
        const sq2 = try aa.alloc(f64, d);
        const has_streams = p.kind == .write_read;
        const has_extra = (p.args.flags & 1) != 0;
        const has_read2 = (p.args.flags & 2) != 0;
        const has_wv1 = (p.args.flags & 4) != 0;
        const has_wv2 = (p.args.flags & 16) != 0;
        var off: usize = 0;
        const streams_off = off;
        if (has_streams) off += 3 * rd;
        const out1_off = off;
        off += rd;
        const out2_off = off;
        if (has_read2) off += rd;
        const wv1_off = off;
        if (has_wv1) off += rd;
        const wv2_off = off;
        for (0..rows) |r| {
            for (0..d) |col| {
                var s: [3]f64 = undefined;
                if (has_streams) {
                    var u: f64 = c.fromBf16(p.update_h[r * d + col]);
                    if (has_extra) u = bfRound(u + c.fromBf16(p.extra_h[r * d + col]));
                    for (0..3) |si| {
                        const prev: f64 = c.fromBf16(p.streams_h[(r * 3 + si) * d + col]);
                        const ww: f64 = p.args.ww[si];
                        const rt: f64 = p.args.rt[si];
                        s[si] = bfRound(u * ww + prev * rt);
                        const dst = streams_off + (r * 3 + si) * d + col;
                        want[dst] = s[si];
                        mag[dst] = @abs(u * ww) + @abs(prev * rt);
                    }
                } else {
                    for (0..3) |si| s[si] = c.fromBf16(p.streams_h[(r * 3 + si) * d + col]);
                }
                m1[col] = bfRound(p.args.f1[2] * s[2] + (p.args.f1[1] * s[1] + p.args.f1[0] * s[0]));
                sq1[col] = m1[col] * m1[col];
                if (has_read2) {
                    m2[col] = bfRound(p.args.f2[2] * s[2] + (p.args.f2[1] * s[1] + p.args.f2[0] * s[0]));
                    sq2[col] = m2[col] * m2[col];
                }
            }
            const tot1 = try reduceSum(aa, acc, order, sq1);
            const rstd1 = 1.0 / @sqrt(tot1 / @as(f64, @floatFromInt(d)) + @as(f64, p.args.eps));
            const tot2 = if (has_read2) try reduceSum(aa, acc, order, sq2) else 0.0;
            const rstd2 = if (has_read2) 1.0 / @sqrt(tot2 / @as(f64, @floatFromInt(d)) + @as(f64, p.args.eps)) else 0.0;
            for (0..d) |col| {
                const y1 = m1[col] * rstd1 * c.fromBf16(p.nw1_h[col]);
                want[out1_off + r * d + col] = y1;
                mag[out1_off + r * d + col] = @abs(y1);
                if (has_wv1) {
                    const idx = wv1_off + wavePackIndex(rows, r, col);
                    want[idx] = y1;
                    mag[idx] = @abs(y1);
                }
                if (has_read2) {
                    const y2 = m2[col] * rstd2 * c.fromBf16(p.nw2_h[col]);
                    want[out2_off + r * d + col] = y2;
                    mag[out2_off + r * d + col] = @abs(y2);
                    if (has_wv2) {
                        const idx = wv2_off + wavePackIndex(rows, r, col);
                        want[idx] = y2;
                        mag[idx] = @abs(y2);
                    }
                }
            }
        }
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        try p.computeModel(.none, .sequential, want, mag);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        const mag = try p.arena.allocator().alloc(f64, p.count());
        try p.computeModel(acc, order, out, mag);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Proj) = .empty,

    const Entry = struct { kind: Kind, control: bool, name: []const u8 };
    const list = [_]Entry{
        .{ .kind = .read_norm, .control = false, .name = base ++ "read_norm nc_wide_read_norm_fast" },
        .{ .kind = .write_read, .control = false, .name = base ++ "write_read nc_wide_write_read_fast" },
        .{ .kind = .read_norm, .control = true, .name = base ++ "control: read_norm tail sentinel" },
        .{ .kind = .write_read, .control = true, .name = base ++ "control: write_read tail sentinel" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue };
        errdefer s.destroy();
        var any = false;
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            any = true;
            break;
        }
        if (!any) return s;
        const lib = try mtl.Library.fromBytes(device, nc_lib.bytes);
        defer lib.deinit();
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Proj);
            errdefer a.destroy(p);
            p.* = try Proj.init(a, device, queue, lib, entry.kind, entry.control, entry.name);
            errdefer p.deinit();
            try @import("contract").register(a, &s.probes, kernels, p, p.kernel());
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

    /// Check FP32 aux layouts, tail-only Flash perturbation, flag variants, and generic-kernel parity.
    pub fn checkLayouts(s: *Suite, seed: u64) !usize {
        var has_real = false;
        for (s.probes.items) |p| if (!p.control) {
            has_real = true;
            break;
        };
        if (!has_real) return 0;
        var bad: usize = 0;
        const lib = try mtl.Library.fromBytes(s.device, nc_lib.bytes);
        defer lib.deinit();
        for (s.probes.items) |p| {
            if (p.control) continue;
            bad += try @import("metal_nemochonk_wide_layouts.zig").run(s.a, s.device, s.queue, lib, p, seed);
        }
        std.debug.print("{s} nemochonk wide layouts: aux fp32, tail perturbation, single-readout and generic parity ({d} problems)\n", .{ if (bad == 0) "PASS" else "FAIL", bad });
        return bad;
    }
};
