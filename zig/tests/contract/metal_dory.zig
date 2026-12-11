//! Dory 1.0 Metal glue kernels and planted negative controls under gates 1-4 of the kernel contract.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const ks = @import("kernel_sources");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const rows_in = contract.rows;

const Args = extern struct { rows: u32 = 0, width: u32 = 0, extra: u32 = 0, stride: u32 = 0, scale: f32 = 1.0, eps: f32 = 1e-6 };
const dory_eps: f32 = 1e-6;
const no_sums: c.Sums = .{ .f16 = 0, .bf16 = 0, .why = "no sums: elementwise, gather, or argmax" };
const l2_why = "a bf16 output follows sum(x^2)^-1/2: a bf16 sum's error is a few output ulps";
const l2_sums: c.Sums = .{ .f16 = 50, .bf16 = 0, .why = l2_why };
const argmax_rule = "a NaN logit wins (the lowest NaN id); else the largest logit, ties to the lower id";

fn bf(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}

fn none(_: c.Shape) usize {
    return 0;
}

fn l2Depth(s: c.Shape) usize {
    return (s.k + 255) / 256 + 16;
}

fn chunkThreads(width: usize, max_width: usize) usize {
    if (width >= 128 and width % 128 == 0 and width <= max_width) {
        const chunks: usize = width / 128;
        return if (chunks >= 32) 1024 else chunks * 32;
    }
    return 256;
}

fn wanted(only: ?[]const u8, name: []const u8) bool {
    const text = only orelse return true;
    return std.mem.indexOf(u8, name, text) != null;
}

fn plantBf16(v: []u16, w: usize, rows: usize) void {
    const at = [_][2]usize{ .{ 0, w / 3 }, .{ 1, w / 2 }, .{ 2, w - 1 } };
    const put = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (at, put) |x, f| if (x[0] < rows) {
        v[x[0] * w + x[1]] = c.toBf16(f);
    };
}

fn randBf16(rng: std.Random, out: []u16, lo: f32, hi: f32) void {
    for (out) |*v| v.* = c.toBf16(lo + rng.float(f32) * (hi - lo));
}

pub const Mutation = enum {
    none,
    embed_own_row,
    l2_negated,
    scale_negated,
    argmax_nan_loses,

    fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => "",
            .embed_own_row => "control: metal dory embed_bf16, reads row r instead of ids[r]",
            .l2_negated => "control: metal dory l2_rows, negates normalized output",
            .scale_negated => "control: metal dory scale_logits, negates scaled logits",
            .argmax_nan_loses => "control: metal dory scale_argmax, a NaN logit never wins",
        };
    }

    fn gate(m: Mutation) ?g.Gate {
        return switch (m) {
            .none => null,
            .argmax_nan_loses => .nonfinite,
            else => .shapes,
        };
    }

    fn edit(m: Mutation) struct { from: []const u8, to: []const u8 } {
        return switch (m) {
            .none => unreachable,
            .embed_own_row => .{ .from = "E[(size_t)ids[p.y] * a.width + p.x]", .to = "E[(size_t)p.y * a.width + p.x]" },
            .l2_negated => .{ .from = "y[base + i] = bfloat(xv * inv);", .to = "y[base + i] = bfloat(-xv * inv);" },
            .scale_negated => .{ .from = "logits[at] = float(raw[at]) * logit_eff[p.x];", .to = "logits[at] = -float(raw[at]) * logit_eff[p.x];" },
            .argmax_nan_loses => .{ .from = "if (isnan(a)) return !isnan(b) || ia < ib;", .to = "if (isnan(a)) return false;" },
        };
    }
};

fn buildGlueLib(a: std.mem.Allocator, device: mtl.Device, m: Mutation) !mtl.Library {
    const base = try std.fmt.allocPrint(a, "#define DORY_DH 256\n{s}", .{ks.dory_glue});
    defer a.free(base);
    const src = if (m == .none) try a.dupe(u8, base) else blk: {
        const e = m.edit();
        if (std.mem.count(u8, base, e.from) != 1) return error.ControlEditMissing;
        break :blk try std.mem.replaceOwned(u8, a, base, e.from, e.to);
    };
    defer a.free(src);
    return mtl.Library.fromSource(device, src, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
}

fn mark(k: g.Kernel, m: Mutation) g.Kernel {
    var out = k;
    if (m != .none) {
        out.spec.name = m.name();
        out.control = m.gate();
    }
    return out;
}

pub const Which = enum { embed_bf16, l2_rows, swiglu_l2, scale_logits };

fn fnName(w: Which) [:0]const u8 {
    return switch (w) {
        .embed_bf16 => "tf_dory_embed_bf16",
        .l2_rows => "tf_dory_l2_rows",
        .swiglu_l2 => "tf_dory_swiglu_l2",
        .scale_logits => "tf_dory_scale_logits",
    };
}

fn glueSpec(w: Which) c.Spec {
    const widths = &[_]c.Shape{ .{ .rows = 1, .n = 2560, .k = 2560 }, .{ .rows = 16, .n = 2560, .k = 2560 } };
    const ffn_widths = &[_]c.Shape{ .{ .rows = 1, .n = 5120, .k = 5120 }, .{ .rows = 16, .n = 5120, .k = 5120 } };
    const vocab_widths = &[_]c.Shape{ .{ .rows = 1, .n = 4096, .k = 4096 }, .{ .rows = 8, .n = 4096, .k = 4096 } };
    const anyk: [3]c.Tile = .{ .{}, .{}, .{ .size = 256, .step = 1, .min = 1 } };
    return switch (w) {
        .embed_bf16 => .{ .name = "metal dory glue tf_dory_embed_bf16", .accum = .none, .depth = none, .out = .bf16, .served = widths, .sums = no_sums },
        .l2_rows => .{ .name = "metal dory glue tf_dory_l2_rows", .accum = .f32, .depth = l2Depth, .ops = 4, .mids = 3, .out = .bf16, .tiles = anyk, .served = widths, .sums = l2_sums },
        .swiglu_l2 => .{ .name = "metal dory glue tf_dory_swiglu_l2", .accum = .f32, .depth = l2Depth, .ops = 10, .mids = 4, .out = .bf16, .tiles = anyk, .served = ffn_widths, .sums = l2_sums },
        .scale_logits => .{ .name = "metal dory glue tf_dory_scale_logits", .accum = .none, .depth = none, .ops = 2, .out = .f32, .served = vocab_widths, .sums = no_sums },
    };
}

pub const GlueProbe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    which: Which,
    mutation: Mutation,
    lib: mtl.Library,
    pipe: mtl.Pipeline,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    r: ?rows_in.Rows = null,
    x: []u16 = &.{},
    y: []u16 = &.{},
    su_g: []f32 = &.{},
    su_u: []f32 = &.{},
    ids: []u32 = &.{},
    in: [4]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, which: Which, m: Mutation) !GlueProbe {
        const lib = try buildGlueLib(a, device, m);
        errdefer lib.deinit();
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .which = which, .mutation = m, .lib = lib, .pipe = try mtl.Pipeline.init(device, lib, fnName(which), false) };
    }

    fn drop(p: *GlueProbe) void {
        if (p.r) |r| r.deinit();
        p.r = null;
        for ([_]*[]u16{ &p.x, &p.y }) |s| {
            p.a.free(s.*);
            s.* = &.{};
        }
        for ([_]*[]f32{ &p.su_g, &p.su_u }) |s| {
            p.a.free(s.*);
            s.* = &.{};
        }
        p.a.free(p.ids);
        p.ids = &.{};
        p.rig.reset();
    }

    pub fn deinit(p: *GlueProbe) void {
        p.drop();
        p.rig.deinit();
        p.pipe.deinit();
        p.lib.deinit();
    }

    const vt = g.hooks(GlueProbe);

    pub fn kernel(p: *GlueProbe) g.Kernel {
        return mark(.{ .spec = glueSpec(p.which), .ctx = p, .vt = &vt }, p.mutation);
    }

    pub fn prepare(p: *GlueProbe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.k == 0) return false;
        p.drop();
        p.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const w = s.k;
        const n = s.rows * w;
        switch (p.which) {
            .embed_bf16 => {
                p.x = try p.a.alloc(u16, 8 * w);
                randBf16(rng, p.x, -2, 2);
                if (fill == .nonfinite) plantBf16(p.x, w, 8);
                p.ids = try p.a.alloc(u32, s.rows);
                for (p.ids, 0..) |*id, i| id.* = @intCast((i ^ 1) % 8);
                p.in[0] = try p.rig.input(std.mem.sliceAsBytes(p.ids));
                p.in[1] = try p.rig.input(std.mem.sliceAsBytes(p.x));
                p.out = try p.rig.output(n * 2);
            },
            .l2_rows => {
                const r = try rows_in.Rows.init(p.a, .rms, .{ .rows = s.rows, .n = w, .k = w });
                p.r = r;
                r.fill(fill, seed);
                p.in[0] = try p.rig.input(std.mem.sliceAsBytes(r.x));
                p.out = try p.rig.output(n * 2);
            },
            .swiglu_l2 => {
                const r = try rows_in.Rows.init(p.a, .rms, .{ .rows = s.rows, .n = w, .k = w });
                p.r = r;
                r.fill(fill, seed);
                p.x = try p.a.alloc(u16, n);
                p.y = try p.a.alloc(u16, n);
                p.su_g = try p.a.alloc(f32, w);
                p.su_u = try p.a.alloc(f32, w);
                if (fill == .stress) {
                    for (p.x, r.x) |*dst, src| dst.* = c.toBf16(@abs(@as(f32, @floatCast(c.fromBf16(src)))));
                    @memset(p.y, c.toBf16(1.0));
                    @memset(p.su_g, 1.0);
                    @memset(p.su_u, 1.0);
                } else {
                    @memcpy(p.x, r.x);
                    randBf16(rng, p.y, -2.0, 2.0);
                    for (p.su_g) |*v| v.* = 0.5 + rng.float(f32);
                    for (p.su_u) |*v| v.* = 0.5 + rng.float(f32);
                }
                p.in[0] = try p.rig.input(std.mem.sliceAsBytes(p.x));
                p.in[1] = try p.rig.input(std.mem.sliceAsBytes(p.y));
                p.in[2] = try p.rig.input(std.mem.sliceAsBytes(p.su_g));
                p.in[3] = try p.rig.input(std.mem.sliceAsBytes(p.su_u));
                p.out = try p.rig.output(n * 2);
            },
            .scale_logits => {
                p.x = try p.a.alloc(u16, n);
                p.su_g = try p.a.alloc(f32, w);
                randBf16(rng, p.x, -4.0, 4.0);
                if (fill == .nonfinite) plantBf16(p.x, w, s.rows);
                for (p.su_g) |*v| v.* = 0.25 + rng.float(f32) * 1.5;
                p.in[0] = try p.rig.input(std.mem.sliceAsBytes(p.x));
                p.in[1] = try p.rig.input(std.mem.sliceAsBytes(p.su_g));
                p.out = try p.rig.output(n * 4);
            },
        }
        return true;
    }

    pub fn run(p: *GlueProbe) !void {
        const s = p.shape;
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        switch (p.which) {
            .embed_bf16 => {
                e.setBuffer(p.in[0].buf, p.in[0].off, 0);
                e.setBuffer(p.in[1].buf, p.in[1].off, 1);
                e.setValue(Args{ .rows = @intCast(s.rows), .width = @intCast(s.k) }, 2);
                e.setBuffer(p.out.buf, p.out.off, 3);
                e.dispatchThreads(mtl.Size.of(s.k, s.rows, 1), mtl.Size.of(@min(s.k, 256), 1, 1));
            },
            .l2_rows => {
                e.setBuffer(p.in[0].buf, p.in[0].off, 0);
                e.setBuffer(p.in[0].buf, p.in[0].off, 1);
                e.setValue(Args{ .rows = @intCast(s.rows), .width = @intCast(s.k), .eps = dory_eps }, 2);
                e.setBuffer(p.out.buf, p.out.off, 3);
                e.dispatchGroups(mtl.Size.of(s.rows, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .swiglu_l2 => {
                for (0..4) |bi| e.setBuffer(p.in[bi].buf, p.in[bi].off, @intCast(bi));
                e.setValue(Args{ .rows = @intCast(s.rows), .width = @intCast(s.k), .extra = @intCast(s.k), .stride = @intCast(s.k), .eps = dory_eps }, 4);
                e.setBuffer(p.out.buf, p.out.off, 5);
                e.dispatchGroups(mtl.Size.of(s.rows, 1, 1), mtl.Size.of(chunkThreads(s.k, 8192), 1, 1));
            },
            .scale_logits => {
                e.setBuffer(p.in[0].buf, p.in[0].off, 0);
                e.setBuffer(p.in[1].buf, p.in[1].off, 1);
                e.setValue(Args{ .rows = @intCast(s.rows), .width = @intCast(s.k) }, 2);
                e.setBuffer(p.out.buf, p.out.off, 3);
                e.dispatchThreads(mtl.Size.of(s.k, s.rows, 1), mtl.Size.of(@min(s.k, 256), 1, 1));
            },
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *GlueProbe) usize {
        return p.shape.rows * p.shape.k;
    }

    pub fn reference(p: *GlueProbe, want: []f64, mag: []f64) !void {
        const s = p.shape;
        const w = s.k;
        switch (p.which) {
            .embed_bf16 => for (0..s.rows) |row| for (0..w) |i| {
                const v = c.fromBf16(p.x[p.ids[row] * w + i]);
                want[row * w + i] = v;
                mag[row * w + i] = @abs(v);
            },
            .l2_rows => {
                const r = p.r.?;
                for (0..s.rows) |row| {
                    var ss: f64 = 0;
                    for (0..w) |i| {
                        const x = c.fromBf16(r.x[row * w + i]);
                        ss += x * x;
                    }
                    const inv = 1.0 / @sqrt(ss + @as(f64, dory_eps));
                    for (0..w) |i| {
                        const x = c.fromBf16(r.x[row * w + i]);
                        want[row * w + i] = bf(x * inv);
                        mag[row * w + i] = @abs(x * inv);
                    }
                }
            },
            .swiglu_l2 => {
                const mv = try p.a.alloc(f64, w);
                defer p.a.free(mv);
                for (0..s.rows) |row| {
                    var ss: f64 = 0;
                    for (0..w) |i| {
                        const gs = bf(c.fromBf16(p.x[row * w + i]) * @as(f64, p.su_g[i]));
                        const us = bf(c.fromBf16(p.y[row * w + i]) * @as(f64, p.su_u[i]));
                        mv[i] = bf((gs / (1.0 + @exp(-gs))) * us);
                        ss += mv[i] * mv[i];
                    }
                    const inv = 1.0 / @sqrt(ss + @as(f64, dory_eps));
                    for (0..w) |i| {
                        want[row * w + i] = bf(mv[i] * inv);
                        mag[row * w + i] = @abs(mv[i] * inv);
                    }
                }
            },
            .scale_logits => for (0..s.rows) |row| for (0..w) |i| {
                const v = c.fromBf16(p.x[row * w + i]) * @as(f64, p.su_g[i]);
                want[row * w + i] = v;
                mag[row * w + i] = @abs(v);
            },
        }
    }

    pub fn simulate(p: *GlueProbe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const s = p.shape;
        const w = s.k;
        const t = try p.a.alloc(f64, w);
        defer p.a.free(t);
        switch (p.which) {
            .l2_rows => {
                const r = p.r.?;
                for (0..s.rows) |row| {
                    for (t, 0..) |*v, i| {
                        const x = c.fromBf16(r.x[row * w + i]);
                        v.* = x * x;
                    }
                    const inv = 1.0 / @sqrt(rows_in.sumIn(acc, order, t) + @as(f64, dory_eps));
                    for (0..w) |i| out[row * w + i] = bf(c.fromBf16(r.x[row * w + i]) * inv);
                }
            },
            .swiglu_l2 => {
                const mv = try p.a.alloc(f64, w);
                defer p.a.free(mv);
                for (0..s.rows) |row| {
                    for (t, 0..) |*v, i| {
                        const gs = bf(c.fromBf16(p.x[row * w + i]) * @as(f64, p.su_g[i]));
                        const us = bf(c.fromBf16(p.y[row * w + i]) * @as(f64, p.su_u[i]));
                        mv[i] = bf((gs / (1.0 + @exp(-gs))) * us);
                        v.* = mv[i] * mv[i];
                    }
                    const inv = 1.0 / @sqrt(rows_in.sumIn(acc, order, t) + @as(f64, dory_eps));
                    for (0..w) |i| out[row * w + i] = bf(mv[i] * inv);
                }
            },
            .embed_bf16, .scale_logits => unreachable,
        }
    }
};

pub const ScaleArgmaxProbe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    mutation: Mutation,
    lib: mtl.Library,
    pipe: mtl.Pipeline,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    x: []u16 = &.{},
    eff: []f32 = &.{},
    in_raw: rig_.Ref = undefined,
    in_eff: rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, m: Mutation) !ScaleArgmaxProbe {
        const lib = try buildGlueLib(a, device, m);
        errdefer lib.deinit();
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .mutation = m, .lib = lib, .pipe = try mtl.Pipeline.init(device, lib, "tf_dory_scale_argmax", false) };
    }

    pub fn deinit(p: *ScaleArgmaxProbe) void {
        p.a.free(p.x);
        p.a.free(p.eff);
        p.rig.deinit();
        p.pipe.deinit();
        p.lib.deinit();
    }

    const vt = g.hooks(ScaleArgmaxProbe);

    pub fn kernel(p: *ScaleArgmaxProbe) g.Kernel {
        const served = &[_]c.Shape{ .{ .rows = 1, .n = 1, .k = 4096 }, .{ .rows = 8, .n = 1, .k = 4096 } };
        return mark(.{ .spec = .{ .name = "metal dory glue tf_dory_scale_argmax", .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = argmax_rule }, .tiles = .{ .{}, .{}, .{ .size = 1024, .step = 1, .min = 1 } }, .served = served, .sums = no_sums }, .ctx = p, .vt = &vt }, p.mutation);
    }

    pub fn prepare(p: *ScaleArgmaxProbe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.k == 0) return false;
        p.a.free(p.x);
        p.a.free(p.eff);
        p.x = &.{};
        p.eff = &.{};
        p.rig.reset();
        p.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const w = s.k;
        p.x = try p.a.alloc(u16, s.rows * w);
        p.eff = try p.a.alloc(f32, w);
        randBf16(rng, p.x, -8.0, 8.0);
        @memset(p.eff, 1.0);
        if (fill == .nonfinite) {
            plantBf16(p.x, w, s.rows);
            if (s.rows > 3 and w > 7) {
                p.x[3 * w + 7] = c.toBf16(std.math.nan(f32));
                p.x[3 * w + 5] = c.toBf16(std.math.nan(f32));
            }
        }
        if (s.rows > 4 and w > 2) {
            p.x[4 * w + 2] = c.toBf16(9.0);
            p.x[4 * w + w - 1] = c.toBf16(9.0);
        }
        p.in_raw = try p.rig.input(std.mem.sliceAsBytes(p.x));
        p.in_eff = try p.rig.input(std.mem.sliceAsBytes(p.eff));
        p.out = try p.rig.output(s.rows * 4);
        return true;
    }

    pub fn count(p: *ScaleArgmaxProbe) usize {
        return p.shape.rows * 4;
    }

    pub fn run(p: *ScaleArgmaxProbe) !void {
        const s = p.shape;
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        e.setBuffer(p.in_raw.buf, p.in_raw.off, 0);
        e.setBuffer(p.in_eff.buf, p.in_eff.off, 1);
        e.setValue(Args{ .rows = @intCast(s.rows), .width = @intCast(s.k) }, 2);
        e.setBuffer(p.out.buf, p.out.off, 3);
        e.dispatchGroups(mtl.Size.of(s.rows, 1, 1), mtl.Size.of(1024, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn reference(_: *ScaleArgmaxProbe, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(p: *ScaleArgmaxProbe, _: g.Gate) !?[]const u8 {
        const w = p.shape.k;
        const ids = std.mem.bytesAsSlice(u32, p.rig.bytes(p.out, p.shape.rows * 4));
        for (0..p.shape.rows) |r| {
            var best: f64 = -std.math.inf(f64);
            var at: usize = 0;
            var nan: ?usize = null;
            for (0..w) |i| {
                const v = c.fromBf16(p.x[r * w + i]) * @as(f64, p.eff[i]);
                if (std.math.isNan(v)) {
                    if (nan == null) nan = i;
                } else if (v > best) {
                    best = v;
                    at = i;
                }
            }
            const want = nan orelse at;
            if (ids[r] != want) return try std.fmt.bufPrint(&p.msg, "row {d}: drew {d}, expected {d}", .{ r, ids[r], want });
        }
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    glue: std.ArrayList(*GlueProbe) = .empty,
    argmax: std.ArrayList(*ScaleArgmaxProbe) = .empty,

    pub fn deinit(s: *Suite) void {
        for (s.glue.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        for (s.argmax.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.glue.deinit(s.a);
        s.argmax.deinit(s.a);
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        const glue_cases = [_]struct { w: Which, m: Mutation }{
            .{ .w = .embed_bf16, .m = .none },
            .{ .w = .embed_bf16, .m = .embed_own_row },
            .{ .w = .l2_rows, .m = .none },
            .{ .w = .l2_rows, .m = .l2_negated },
            .{ .w = .swiglu_l2, .m = .none },
            .{ .w = .scale_logits, .m = .none },
            .{ .w = .scale_logits, .m = .scale_negated },
        };
        for (glue_cases) |case| {
            const nm = if (case.m == .none) glueSpec(case.w).name else case.m.name();
            if (!wanted(only, nm)) continue;
            const p = try s.a.create(GlueProbe);
            errdefer s.a.destroy(p);
            p.* = try GlueProbe.init(s.a, s.device, s.queue, case.w, case.m);
            errdefer p.deinit();
            try contract.register(s.a, &s.glue, &s.kernels, p, p.kernel());
        }
        for ([_]Mutation{ .none, .argmax_nan_loses }) |m| {
            const nm = if (m == .none) "metal dory glue tf_dory_scale_argmax" else m.name();
            if (!wanted(only, nm)) continue;
            const p = try s.a.create(ScaleArgmaxProbe);
            errdefer s.a.destroy(p);
            p.* = try ScaleArgmaxProbe.init(s.a, s.device, s.queue, m);
            errdefer p.deinit();
            try contract.register(s.a, &s.argmax, &s.kernels, p, p.kernel());
        }
    }
};
