//! GLM-5.3-Flash opt-in float32 activation kernel contract suite: shared probe harness, limits and group dispatch.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const bits = @import("metal_glm_bits.zig");
const rig_ = @import("rig.zig");
const c = contract.spec;
const g = contract.gates;

pub const prefix = "glm launch act32 ";

pub fn limitsText(_: std.mem.Allocator, _: mtl.Device, name: []const u8) !bits.Texts {
    const rest = name[prefix.len..];
    const src = if (std.mem.startsWith(u8, rest, "linear "))
        sources.glm32_linear
    else if (std.mem.startsWith(u8, rest, "hc "))
        sources.glm32_hc
    else if (std.mem.startsWith(u8, rest, "kda "))
        sources.glm32_kda
    else if (std.mem.startsWith(u8, rest, "mla "))
        sources.glm32_mla
    else if (std.mem.startsWith(u8, rest, "draw "))
        sources.glm32_draw
    else
        return error.UnknownLaunch;
    return .{ .here = src, .pre_m5 = src };
}

pub fn pipePrecise(device: mtl.Device, text: []const u8, name: []const u8) !mtl.Pipeline {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const lib = try mtl.Library.fromSource(device, text, tf.glm.pipes32.compileOptions());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, name, false);
}

pub fn requireSource(s: *bits.Suite, src: []const u8) ![]const u8 {
    const loader = try s.production();
    return loader.require(src);
}

pub fn f32Round(v: f64) f64 {
    return @as(f32, @floatCast(v));
}

pub fn roundAcc(acc: c.Accum, v: f64) f64 {
    return switch (acc) {
        .f32 => @as(f32, @floatCast(v)),
        .f16 => @as(f16, @floatCast(v)),
        .bf16 => c.fromBf16(c.toBf16(@floatCast(v))),
        .none => v,
    };
}

/// Replay a dot/sum over `terms` in `acc` and `order` for Gate 4 verification.
pub fn sumOrder(acc: c.Accum, order: g.Order, terms: []const f64) f64 {
    const n = terms.len;
    if (n == 0) return 0;
    return switch (order) {
        .sequential => blk: {
            var s: f64 = 0;
            for (terms) |t| s = roundAcc(acc, s + roundAcc(acc, t));
            break :blk s;
        },
        .pairwise => blk: {
            const half = n / 2;
            var lo: f64 = 0;
            var hi: f64 = 0;
            for (terms[0..half]) |t| lo = roundAcc(acc, lo + roundAcc(acc, t));
            for (terms[half..]) |t| hi = roundAcc(acc, hi + roundAcc(acc, t));
            break :blk roundAcc(acc, lo + hi);
        },
        .strided => blk: {
            var lanes: [32]f64 = @splat(0);
            for (terms, 0..) |t, i| lanes[i % 32] = roundAcc(acc, lanes[i % 32] + roundAcc(acc, t));
            var s: f64 = 0;
            for (lanes) |l| s = roundAcc(acc, s + l);
            break :blk s;
        },
    };
}

pub fn fillRandF32(vals: []align(1) f32, seed: u64, mag: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (vals) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0 * mag;
}

pub fn plantF32(vals: []align(1) f32, rows: usize, cols: usize) void {
    if (rows > 0) vals[0] = std.math.nan(f32);
    if (rows > 1) vals[cols] = std.math.inf(f32);
    if (rows > 2) vals[2 * cols] = -std.math.inf(f32);
    if (rows > 3) {
        vals[3 * cols] = std.math.inf(f32);
        vals[3 * cols + 1] = -std.math.inf(f32);
    }
}

pub fn fillAffine(wb: []u8, sb: []u8, bb: []u8, seed: u64, unit_w: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const ws = std.mem.bytesAsSlice(u32, wb);
    const ss = std.mem.bytesAsSlice(u16, sb);
    const bs = std.mem.bytesAsSlice(u16, bb);
    if (unit_w) {
        @memset(ws, 0x1111_1111);
        @memset(ss, bits.bf(1.0));
        @memset(bs, 0);
        return;
    }
    for (ws) |*v| v.* = rnd.int(u32);
    for (ss, bs) |*sv, *bv| {
        sv.* = bits.bf(0.05 + rnd.float(f32) * 0.1);
        bv.* = bits.bf((rnd.float(f32) - 0.5) * 0.2);
    }
}

pub fn sigF64(x: f64) f64 {
    const e = @exp(@abs(x));
    const y = 1.0 / (1.0 + e);
    return if (x < 0) y else 1.0 - y;
}

/// Exact integer cancelling stress values reaching ~2^19: exact in fp32, overflows fp16, loses thousands in bf16.
pub fn fillStressPair(vals: []align(1) f32, seed: u64) void {
    const half = vals.len / 2;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const base_mag: f32 = if (half >= 128) 4096.0 else if (half >= 32) 16384.0 else 32768.0;
    for (0..half) |i| {
        const big = base_mag + @as(f32, @floatFromInt(rnd.intRangeAtMost(u32, 0, 127)));
        vals[i] = big;
        vals[half + i] = -big;
    }
    if (half > 0) vals[half] += @as(f32, @floatFromInt(rnd.intRangeAtMost(u32, 1, 7)));
}

pub fn dequantCode(words: []align(1) const u32, row_words: usize, row: usize, col: usize, bits_w: u8) f64 {
    const bit = col * bits_w;
    const at = row * row_words + (bit >> 5);
    const sh: u6 = @intCast(bit & 31);
    const lo: u64 = words[at];
    const hi: u64 = if (@as(usize, sh) + bits_w > 32) words[at + 1] else 0;
    const mask: u64 = (@as(u64, 1) << @intCast(bits_w)) - 1;
    return @floatFromInt(((lo | (hi << 32)) >> sh) & mask);
}

pub fn depthK(s: c.Shape) usize {
    return @max(s.k, 1);
}

pub fn depthOne(_: c.Shape) usize {
    return 1;
}

pub fn depthFixed(comptime d: usize) *const fn (c.Shape) usize {
    return struct {
        fn f(_: c.Shape) usize {
            return d;
        }
    }.f;
}

pub const BufKind = enum { input, output, scratch };
pub const BufDecl = struct { kind: BufKind, len: usize };
pub const max_bufs = 14;

pub const Plan = struct {
    bufs: [max_bufs]BufDecl = undefined,
    n: usize = 0,
    out_count: usize = 0,

    pub fn add(p: *Plan, kind: BufKind, len: usize) usize {
        p.bufs[p.n] = .{ .kind = kind, .len = len };
        p.n += 1;
        return p.n - 1;
    }
};

/// Generic GPU contract probe for float32 kernels using independent float64 references and optional Gate 4/check hooks.
pub fn Probe(comptime C: type) type {
    return struct {
        const P = @This();
        a: std.mem.Allocator,
        rig: rig_.Rig,
        case: C,
        shape: c.Shape = undefined,
        plan: Plan = .{},
        data: [max_bufs][]u8 = @splat(&.{}),
        refs: [max_bufs]rig_.Ref = undefined,
        fill: g.Fill = .random,

        fn free(p: *P) void {
            for (&p.data) |*d| {
                p.a.free(d.*);
                d.* = &.{};
            }
            p.rig.reset();
        }

        pub fn deinit(p: *P) void {
            p.free();
            p.rig.deinit();
            p.case.deinit();
        }

        const vt = blk: {
            var v = g.hooks(P);
            if (!@hasDecl(C, "simulate")) v.simulate = null;
            if (!@hasDecl(C, "check")) v.check = null;
            v.release = release;
            break :blk v;
        };

        fn release(ctx: *anyopaque) void {
            const p: *P = @ptrCast(@alignCast(ctx));
            p.free();
        }

        pub fn kernel(p: *P) g.Kernel {
            return .{ .spec = p.case.spec(), .ctx = p, .vt = &vt, .control = p.case.controlGate() };
        }

        pub fn prepare(p: *P, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
            p.free();
            p.plan = p.case.plan(shape) orelse return false;
            p.shape = shape;
            p.fill = fill;
            const bufs = p.plan.bufs[0..p.plan.n];
            for (bufs, 0..) |b, i| if (b.kind == .input) {
                p.data[i] = try p.a.alloc(u8, b.len);
            };
            try p.case.fill(shape, fill, seed, p.data[0..p.plan.n]);
            for (bufs, 0..) |b, i| p.refs[i] = switch (b.kind) {
                .input => try p.rig.input(p.data[i]),
                .output => try p.rig.output(b.len),
                .scratch => try p.rig.scratch(b.len),
            };
            return true;
        }

        pub fn run(p: *P) !void {
            for (p.plan.bufs[0..p.plan.n], 0..) |b, i| {
                if (b.kind == .output) @memset(p.rig.bytes(p.refs[i], b.len), 0xff);
                if (b.kind == .scratch) @memset(p.rig.bytes(p.refs[i], b.len), 0);
            }
            const pass = p.rig.begin();
            p.case.encode(pass.e, p.refs[0..p.plan.n], p.shape);
            try p.rig.finish(pass);
        }

        pub fn count(p: *P) usize {
            return p.plan.out_count;
        }

        pub fn bounds(p: *P, want: []const f64, mag: []const f64, allow: []f64) !void {
            const s = p.case.spec();
            if (s.accum == .f32) return;
            const g_d = c.gamma(@floatFromInt(s.depth(p.shape)), 0x1p-24);
            for (want, mag, allow) |w, m, *a| {
                if (!std.math.isFinite(w)) {
                    a.* = 0;
                    continue;
                }
                const work = g_d * m + (s.ops * 0x1p-24) * @abs(w);
                a.* = work + 0x1p-24 * (@abs(w) + work) + 0x1p-149;
            }
        }

        pub fn reference(p: *P, want: []f64, mag: []f64) !void {
            try p.case.reference(p.shape, p.data[0..p.plan.n], want, mag);
        }

        pub fn simulate(p: *P, acc: c.Accum, order: g.Order, out: []f64) !void {
            if (comptime @hasDecl(C, "simulate")) return p.case.simulate(p.shape, p.data[0..p.plan.n], acc, order, out);
        }

        pub fn check(p: *P, gate: g.Gate) !?[]const u8 {
            if (comptime @hasDecl(C, "check")) return p.case.check(gate, p.shape, p.data[0..p.plan.n], try p.rig.outputBytes());
            return null;
        }
    };
}

pub fn addCase(s: *bits.Suite, comptime C: type, case: C) !void {
    var x = case;
    errdefer x.deinit();
    const p = try s.a.create(Probe(C));
    p.* = .{ .a = s.a, .rig = .{ .a = s.a, .device = s.device, .queue = s.queue }, .case = x };
    try s.own(Probe(C), p);
}

pub fn collect(s: *bits.Suite, only: ?[]const u8) !void {
    try @import("metal_glm32_math.zig").collect(s, only);
    try @import("metal_glm32_hc.zig").collect(s, only);
    try @import("metal_glm32_state.zig").collect(s, only);
    try @import("metal_glm32_mla.zig").collect(s, only);
    try @import("metal_glm32_select.zig").collect(s, only);
}
