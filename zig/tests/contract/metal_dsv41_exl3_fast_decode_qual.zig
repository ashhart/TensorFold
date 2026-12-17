//! Fast-decode qualification: admitted-domain rows/widths/shapes and CPU FP64 references.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const dec = @import("metal_dsv41_exl3_fast_decode.zig");

const c = contract.spec;
const ex = tf.exl3_projection;
const fd = tf.exl3_fast_decode;
const fmt = ex.format;

const Dist = enum { gaussian, heavy, cancel1e3, cancel1e6, hdr };
const dists = [_]Dist{ .gaussian, .heavy, .cancel1e3, .cancel1e6, .hdr };

const ShapeSpec = struct { k: usize, n: usize, branch: usize };
const shapes = [_]ShapeSpec{
    .{ .k = 128, .n = 128, .branch = 0 },
    .{ .k = 512, .n = 256, .branch = 0 },
    .{ .k = 1536, .n = 1536, .branch = 1 },
    .{ .k = 5120, .n = 5120, .branch = 1 },
    .{ .k = 5120, .n = 128, .branch = 0 },
    .{ .k = 128, .n = 5120, .branch = 1 },
};
const widths = [_]u16{ 4, 6, 8, 10, 12 };

const Cmp = struct { abs: f64 = 0, ulp: u64 = 0, diff: usize = 0 };
const Agg = struct {
    fve_abs: f64 = 0,
    fve_ulp: u64 = 0,
    fve_max: usize = 0,
    fve_total: usize = 0,
    fvf_abs: f64 = 0,
    fvf_ulp: u64 = 0,
    fvf_total: usize = 0,
    evf_abs: f64 = 0,
    evf_ulp: u64 = 0,
    evf_total: usize = 0,
    cells: usize = 0,
};

fn update(a: *Agg, fve: Cmp, fvf: Cmp, evf: Cmp) void {
    a.fve_abs = @max(a.fve_abs, fve.abs);
    a.fve_ulp = @max(a.fve_ulp, fve.ulp);
    a.fve_max = @max(a.fve_max, fve.diff);
    a.fve_total += fve.diff;
    a.fvf_abs = @max(a.fvf_abs, fvf.abs);
    a.fvf_ulp = @max(a.fvf_ulp, fvf.ulp);
    a.fvf_total += fvf.diff;
    a.evf_abs = @max(a.evf_abs, evf.abs);
    a.evf_ulp = @max(a.evf_ulp, evf.ulp);
    a.evf_total += evf.diff;
    a.cells += 1;
}

fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn f32At(b: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, b[4 * i ..][0..4], .little));
}

fn bf16At(b: []const u8, i: usize) u16 {
    return std.mem.readInt(u16, b[2 * i ..][0..2], .little);
}

fn orderedF32(x: f32) i64 {
    const u: u32 = @bitCast(x);
    return if ((u & 0x80000000) != 0) -@as(i64, @intCast(u & 0x7fffffff)) else @as(i64, @intCast(u));
}

fn orderedBf16(x: u16) i64 {
    return if ((x & 0x8000) != 0) -@as(i64, @intCast(x & 0x7fff)) else @as(i64, @intCast(x));
}

fn ulp64(a: i64, b: i64) u64 {
    return @intCast(if (a >= b) a - b else b - a);
}

fn cmpF32(got: []const u8, want: []const u8, n: usize) Cmp {
    var out: Cmp = .{};
    for (0..n) |i| {
        const g = f32At(got, i);
        const w = f32At(want, i);
        out.abs = @max(out.abs, @abs(@as(f64, g) - @as(f64, w)));
        out.ulp = @max(out.ulp, ulp64(orderedF32(g), orderedF32(w)));
        if (!std.mem.eql(u8, got[4 * i ..][0..4], want[4 * i ..][0..4])) out.diff += 1;
    }
    return out;
}

fn cmpBf16(got: []const u8, want: []const u8, n: usize) Cmp {
    var out: Cmp = .{};
    for (0..n) |i| {
        const g = bf16At(got, i);
        const w = bf16At(want, i);
        out.abs = @max(out.abs, @abs(@as(f64, c.fromBf16(g)) - @as(f64, c.fromBf16(w))));
        out.ulp = @max(out.ulp, ulp64(orderedBf16(g), orderedBf16(w)));
        if (!std.mem.eql(u8, got[2 * i ..][0..2], want[2 * i ..][0..2])) out.diff += 1;
    }
    return out;
}

fn cmpF32ToF64(got: []const u8, ref: []const f64) Cmp {
    var out: Cmp = .{};
    for (ref, 0..) |r, i| {
        const g = f32At(got, i);
        out.abs = @max(out.abs, @abs(@as(f64, g) - r));
        out.ulp = @max(out.ulp, ulp64(orderedF32(g), orderedF32(@floatCast(r))));
        if (std.mem.readInt(u32, got[4 * i ..][0..4], .little) != @as(u32, @bitCast(@as(f32, @floatCast(r))))) out.diff += 1;
    }
    return out;
}

fn cmpBf16ToF64(got: []const u8, ref: []const f64) Cmp {
    var out: Cmp = .{};
    for (ref, 0..) |r, i| {
        const g = bf16At(got, i);
        const rb = c.toBf16(@floatCast(r));
        out.abs = @max(out.abs, @abs(@as(f64, c.fromBf16(g)) - r));
        out.ulp = @max(out.ulp, ulp64(orderedBf16(g), orderedBf16(rb)));
        if (g != rb) out.diff += 1;
    }
    return out;
}

fn cmpBf16Ref(got: []const u8, ref: []const u16) Cmp {
    var out: Cmp = .{};
    for (ref, 0..) |r, i| {
        const g = bf16At(got, i);
        out.abs = @max(out.abs, @abs(@as(f64, c.fromBf16(g)) - @as(f64, c.fromBf16(r))));
        out.ulp = @max(out.ulp, ulp64(orderedBf16(g), orderedBf16(r)));
        if (g != r) out.diff += 1;
    }
    return out;
}

/// CPU mirror of tf_exl3_actq (E4M3 blocks; ties-to-even; bf16 final).
fn actQuantBlock32(block: *[32]f32) void {
    var amax: f32 = 0;
    var bad = false;
    for (block) |v| {
        if (!std.math.isFinite(v)) bad = true else amax = @max(amax, @abs(v));
    }
    if (bad) {
        for (block) |*v| v.* = std.math.nan(f32);
        return;
    }
    const scaled: f32 = @max(amax, 1e-4) * (1.0 / 448.0);
    const sb: u32 = @bitCast(scaled);
    const e: i32 = @as(i32, @intCast((sb >> 23) & 0xFF)) - 127 + @as(i32, if ((sb & 0x7FFFFF) != 0) 1 else 0);
    const inv_s: f32 = @bitCast(@as(u32, @intCast(-e + 127)) << 23);
    const fwd_s: f32 = @bitCast(@as(u32, @intCast(e + 127)) << 23);
    for (block) |*v| {
        const neg = std.math.signbit(v.*);
        const a = @min(@abs(v.*) * inv_s, 448.0);
        var b: u32 = @bitCast(a);
        b +%= 0x7FFFF + ((b >> 20) & 1);
        const mag_c: u32 = if (a < 0.015625)
            @intFromFloat(@as(f32, @floatFromInt(@as(u32, @intFromFloat(@floor(a * 512.0 + 0.5))))) - @as(f32, if (a * 512.0 - @floor(a * 512.0) == 0.5 and (@as(u32, @intFromFloat(@floor(a * 512.0))) & 1) == 0) 1.0 else 0.0))
        else
            (((b >> 23) - 120) << 3) | ((b >> 20) & 7);
        const code: u32 = if (neg) (mag_c | 0x80) else mag_c;
        const hbits: u16 = @truncate(((code & 0x7F) << 7) | ((code & 0x80) << 8));
        const hv: f16 = @bitCast(hbits);
        const q: f32 = @as(f32, @floatCast(hv)) * 256.0 * fwd_s;
        v.* = c.fromBf16(c.toBf16(q));
    }
}

fn randomWords(a: std.mem.Allocator, sh: ShapeSpec, halves: u16, seed: u64) ![]i16 {
    const w = fmt.Width{ .halves = halves };
    const total = (sh.k / 16) * (sh.n / 16) * w.tileWords();
    const out = try a.alloc(i16, total);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (out) |*v| v.* = rng.int(i16);
    return out;
}

fn periodicWords(a: std.mem.Allocator, base: []const i16, sh: ShapeSpec, halves: u16) ![]i16 {
    const w = fmt.Width{ .halves = halves };
    const wp = w.tileWords();
    const tk = sh.k / 16;
    const tn = sh.n / 16;
    const out = try a.dupe(i16, base);
    for (0..tk / 2) |t| for (0..tn) |n| {
        const src = (t * tn + n) * wp;
        const dst = ((t + tk / 2) * tn + n) * wp;
        @memcpy(out[dst..][0..wp], out[src..][0..wp]);
    };
    return out;
}

fn normal(rng: std.Random, u: f32, v: f32) f32 {
    _ = rng;
    return @sqrt(-2.0 * @log(@max(u, 1e-7))) * @cos(2.0 * @as(f32, @floatCast(std.math.pi)) * v);
}

const Inputs = struct { x: []u16, su: []u16, sv: []u16, bias: []u16 };

fn makeInputs(a: std.mem.Allocator, sh: ShapeSpec, dist: Dist, seed: u64) !Inputs {
    const rows: usize = 8;
    const x = try a.alloc(u16, rows * sh.k);
    errdefer a.free(x);
    const su = try a.alloc(u16, sh.k);
    errdefer a.free(su);
    const sv = try a.alloc(u16, sh.n);
    errdefer a.free(sv);
    const bias = try a.alloc(u16, sh.n);
    errdefer a.free(bias);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const hdr = dist == .hdr;
    for (su, 0..) |*v, i| {
        if (hdr) v.* = @bitCast(@as(f16, @floatCast(0.5 + @as(f32, @floatFromInt(i % 9)) * 0.25))) else v.* = 0x3c00;
    }
    for (sv, 0..) |*v, i| {
        if (hdr) v.* = @bitCast(@as(f16, @floatCast(0.75 + @as(f32, @floatFromInt(i % 7)) * 0.25))) else v.* = 0x3c00;
    }
    for (bias, 0..) |*v, i| {
        if (hdr) v.* = @bitCast(@as(f16, @floatCast(0.125 + @as(f32, @floatFromInt(i % 5)) * 0.25))) else v.* = 0;
    }
    const half = sh.k / 2;
    const eps: f32 = if (dist == .cancel1e3) 1e-3 else 1e-6;
    for (0..rows) |r| {
        for (0..sh.k) |i| {
            const idx = r * sh.k + i;
            const val: f32 = switch (dist) {
                .gaussian => normal(rng, 1.0 - rng.float(f32), rng.float(f32)),
                .heavy => if (rng.float(f32) < 0.01) (if (rng.float(f32) < 0.5) 100.0 else -100.0) else normal(rng, 1.0 - rng.float(f32), rng.float(f32)) * 0.1,
                .cancel1e3, .cancel1e6 => blk: {
                    if (i < half) {
                        const part = i / (half / 8);
                        if (i % (half / 8) == 0) break :blk eps;
                        break :blk if ((part & 1) == 0) 1.0 else -1.0;
                    } else {
                        const j = i - half;
                        const part = j / (half / 8);
                        if (j % (half / 8) == 0) break :blk eps;
                        break :blk if ((part & 1) == 0) -1.0 else 1.0;
                    }
                },
                .hdr => blk: {
                    const exp: i32 = -10 + @as(i32, @intCast(i % 19));
                    const mant = 1.0 + rng.float(f32) * 0.5;
                    const sign: f32 = if (rng.float(f32) < 0.5) -1.0 else 1.0;
                    break :blk sign * mant * @exp2(@as(f32, @floatFromInt(exp)));
                },
            };
            x[idx] = c.toBf16(@floatCast(val));
        }
    }
    return .{ .x = x, .su = su, .sv = sv, .bias = bias };
}

fn pathName(i: usize) []const u8 {
    return switch (i) {
        0 => "sums",
        1 => "fused",
        else => "gateUp",
    };
}

fn outName(i: usize) []const u8 {
    return switch (i) {
        0 => "f32",
        1 => "bf16",
        2 => "gate_y",
        else => "gate_yq",
    };
}

fn setupCustom(p: *dec.FastDecodeProj, sh: ShapeSpec, halves: u16, inp: Inputs, words: []const i16) !void {
    const shape = c.Shape{ .rows = 8, .n = sh.n, .k = sh.k };
    p.drop();
    p.shape = shape;
    p.v.halves = halves;
    p.v.signs = false;
    p.with_bias = true;
    p.x_src = null;
    p.words = try p.a.dupe(i16, words);
    p.suh = try p.a.dupe(u16, inp.su);
    p.svh = try p.a.dupe(u16, inp.sv);
    p.bias_h = try p.a.dupe(u16, inp.bias);
    p.xh = try p.a.dupe(u16, inp.x);
    const tr = try p.rig.input(std.mem.sliceAsBytes(p.words));
    const su = try p.rig.input(std.mem.sliceAsBytes(p.suh));
    const sv = try p.rig.input(std.mem.sliceAsBytes(p.svh));
    const bi = try p.rig.input(std.mem.sliceAsBytes(p.bias_h));
    const xr = try p.rig.input(std.mem.sliceAsBytes(p.xh));
    p.m = .{
        .trellis = view(tr),
        .suh = view(su),
        .svh = view(sv),
        .bias = view(bi),
        .k = shape.k,
        .n = shape.n,
        .width = fmt.Width{ .halves = halves },
        .codebook = .mul1,
        .suh_format = .f16,
        .svh_format = .f16,
    };
    p.x = xr;
    p.y = xr;
    p.scratch = xr;
    p.wq = &.{};
}

fn cpuSums(p: *dec.FastDecodeProj, out: []f64) !void {
    const s = p.shape;
    if (p.wq.len == 0) {
        p.wq = try p.a.alloc(f16, s.k * s.n);
        fmt.unpack(p.m.width, .mul1, p.words, s.k / 16, s.n / 16, p.wq);
    }
    const rot = try p.a.alloc(f16, s.k);
    defer p.a.free(rot);
    for (0..s.rows) |r| {
        var b: usize = 0;
        while (b < s.k) : (b += 128) {
            var blk: [128]f32 = undefined;
            for (0..128) |i| blk[i] = c.fromBf16(p.xh[r * s.k + b + i]) * p.scale(b + i);
            ex.decoder.hadamard(&blk);
            for (0..128) |i| rot[b + i] = @floatCast(blk[i]);
        }
        for (0..s.n) |j| {
            var total: f64 = 0;
            for (0..s.k) |k| {
                const prod: f64 = @as(f64, @floatCast(rot[k])) * @as(f64, @floatCast(p.wq[k * s.n + j]));
                total += prod;
            }
            out[r * s.n + j] = total;
        }
    }
}

test "dsv41 exl3 qual: fast decode admitted-domain sweep" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try dec.FastDecodeProj.init(a, device, queue, .{ .r = .r4 }, "exl3 fast decode qual");
    defer p.deinit();
    var gu = try ex.gate_up.Pipelines.load(device);
    defer gu.deinit();

    var aggs: [5][3][2][4]Agg = std.mem.zeroes([5][3][2][4]Agg);
    var sums_aggs: [5][2]Agg = std.mem.zeroes([5][2]Agg);
    var cells: usize = 0;
    var seed: u64 = 0x51a7_0000;

    for (shapes) |sh| {
        for (widths) |halves| {
            seed += 1;
            const base_words = try randomWords(a, sh, halves, seed);
            defer a.free(base_words);
            const per_words = try periodicWords(a, base_words, sh, halves);
            defer a.free(per_words);
            for (dists, 0..) |dist, di| {
                const inp = try makeInputs(a, sh, dist, seed +% (di + 1) * 0x9e37);
                defer a.free(inp.x);
                defer a.free(inp.su);
                defer a.free(inp.sv);
                defer a.free(inp.bias);
                const words = if (dist == .cancel1e3 or dist == .cancel1e6) per_words else base_words;
                try setupCustom(&p, sh, halves, inp, words);

                const rowN = 8 * sh.n;
                const want = try a.alloc(f64, rowN);
                defer a.free(want);
                const mag = try a.alloc(f64, rowN);
                defer a.free(mag);
                const sums_ref = try a.alloc(f64, rowN);
                defer a.free(sums_ref);
                try cpuSums(&p, sums_ref);
                try p.reference(want, mag);

                const y_ref64 = try a.alloc(f64, rowN);
                defer a.free(y_ref64);
                const y_ref_bf16 = try a.alloc(u16, rowN);
                defer a.free(y_ref_bf16);
                const yq_ref_bf16 = try a.alloc(u16, rowN);
                defer a.free(yq_ref_bf16);
                const limit: f64 = 10.0;
                for (0..8) |r| for (0..sh.n / 32) |b| {
                    var block: [32]f32 = undefined;
                    for (0..32) |j| {
                        const idx = r * sh.n + b * 32 + j;
                        const g = c.fromBf16(c.toBf16(@floatCast(want[idx])));
                        const gc = @min(g, limit);
                        const uc = std.math.clamp(g, -limit, limit);
                        const e = @exp(-gc);
                        const y64 = if (gc < -700.0) 0.0 else gc / (1.0 + e) * uc;
                        const yb = c.toBf16(@floatCast(y64));
                        y_ref64[idx] = y64;
                        y_ref_bf16[idx] = yb;
                        block[j] = c.fromBf16(yb);
                    }
                    actQuantBlock32(&block);
                    for (0..32) |j| yq_ref_bf16[r * sh.n + b * 32 + j] = c.toBf16(block[j]);
                };

                const fast_sums = try p.rig.scratch(8 * sh.n * 4);
                const exact_scratch = try p.rig.scratch(try ex.scratchBytes(sh.k, sh.n, 8));
                const gate_scratch = try p.rig.scratch(@max(try ex.gate_up.scratchBytes(sh.k, sh.n, 8), 2 * 8 * sh.n * 4));
                const fast_f32 = try p.rig.output(8 * sh.n * 4);
                const fast_bf16 = try p.rig.output(8 * sh.n * 2);
                const fused_f32 = try p.rig.output(8 * sh.n * 4);
                const fused_bf16 = try p.rig.output(8 * sh.n * 2);
                const exact_f32 = try p.rig.output(8 * sh.n * 4);
                const exact_bf16 = try p.rig.output(8 * sh.n * 2);
                const gy = try p.rig.output(8 * sh.n * 2);
                const gyq = try p.rig.output(8 * sh.n * 2);
                const ey = try p.rig.output(8 * sh.n * 2);
                const eyq = try p.rig.output(8 * sh.n * 2);

                for (1..9) |rows| {
                    const ex_rows = ex.Rows{ .count = rows, .x_stride = sh.k, .y_stride = sh.n, .output = .f32 };
                    const ex_args = try ex.matrixArgs(p.m, view(p.x), view(exact_f32), view(exact_scratch), ex_rows);
                    const pass = p.rig.begin();
                    const g = fd.group(@intCast(rows));
                    try fd.encodeSumsAs(&p.pipes, pass.e, p.m, view(p.x), view(fast_sums), @intCast(rows), g);
                    pass.e.barrier();
                    try fd.rotateOut(&p.exact, pass.e, p.m, view(fast_sums), view(fast_f32), @intCast(rows), true);
                    try fd.rotateOut(&p.exact, pass.e, p.m, view(fast_sums), view(fast_bf16), @intCast(rows), false);
                    try fd.encodeOutAs(&p.pipes, pass.e, p.m, view(p.x), view(fused_f32), @intCast(rows), true, g, true);
                    try fd.encodeOutAs(&p.pipes, pass.e, p.m, view(p.x), view(fused_bf16), @intCast(rows), false, g, true);
                    try ex.encode(&p.exact, pass.e, p.m, view(p.x), view(exact_f32), view(exact_scratch), ex_rows);
                    const ex_rows_bf = ex.Rows{ .count = rows, .x_stride = sh.k, .y_stride = sh.n, .output = .bf16 };
                    try ex.encode(&p.exact, pass.e, p.m, view(p.x), view(exact_bf16), view(exact_scratch), ex_rows_bf);
                    try fd.encodeGateUp(&p.pipes, &gu, pass.e, p.m, p.m, view(p.x), view(gy), view(gyq), @intCast(rows), 10.0, view(gate_scratch));
                    const gu_rows = ex.Rows{ .count = rows, .x_stride = sh.k, .y_stride = sh.n };
                    try ex.gate_up.encode(&p.exact, &gu, pass.e, p.m, p.m, view(p.x), view(ey), view(eyq), view(gate_scratch), gu_rows, 10.0);
                    try p.rig.finish(pass);

                    const ne = rows * sh.n;
                    const fast_sums_b = p.rig.bytes(fast_sums, ne * 4);
                    const sv = ex.sumsView(view(exact_scratch), ex_args);
                    const exact_sums_b = p.rig.bytes(.{ .buf = sv.buffer, .off = sv.offset }, ne * 4);
                    const sfve = cmpF32(fast_sums_b, exact_sums_b, ne);
                    const sfvf = cmpF32ToF64(fast_sums_b, sums_ref[0..ne]);
                    const sevf = cmpF32ToF64(exact_sums_b, sums_ref[0..ne]);
                    update(&sums_aggs[di][sh.branch], sfve, sfvf, sevf);

                    const ff32_b = p.rig.bytes(fast_f32, ne * 4);
                    const ef32_b = p.rig.bytes(exact_f32, ne * 4);
                    const ff32_fve = cmpF32(ff32_b, ef32_b, ne);
                    const ff32_fvf = cmpF32ToF64(ff32_b, want[0..ne]);
                    const ff32_evf = cmpF32ToF64(ef32_b, want[0..ne]);
                    update(&aggs[di][0][sh.branch][0], ff32_fve, ff32_fvf, ff32_evf);

                    const fbf_b = p.rig.bytes(fast_bf16, ne * 2);
                    const ebf_b = p.rig.bytes(exact_bf16, ne * 2);
                    const fbf_fve = cmpBf16(fbf_b, ebf_b, ne);
                    const fbf_fvf = cmpBf16ToF64(fbf_b, want[0..ne]);
                    const fbf_evf = cmpBf16ToF64(ebf_b, want[0..ne]);
                    update(&aggs[di][0][sh.branch][1], fbf_fve, fbf_fvf, fbf_evf);

                    const fuf32_b = p.rig.bytes(fused_f32, ne * 4);
                    const fuf32_fve = cmpF32(fuf32_b, ef32_b, ne);
                    const fuf32_fvf = cmpF32ToF64(fuf32_b, want[0..ne]);
                    update(&aggs[di][1][sh.branch][0], fuf32_fve, fuf32_fvf, ff32_evf);

                    const fufbf_b = p.rig.bytes(fused_bf16, ne * 2);
                    const fufbf_fve = cmpBf16(fufbf_b, ebf_b, ne);
                    const fufbf_fvf = cmpBf16ToF64(fufbf_b, want[0..ne]);
                    update(&aggs[di][1][sh.branch][1], fufbf_fve, fufbf_fvf, fbf_evf);

                    const gy_b = p.rig.bytes(gy, ne * 2);
                    const ey_b = p.rig.bytes(ey, ne * 2);
                    const gy_fve = cmpBf16(gy_b, ey_b, ne);
                    const gy_fvf = cmpBf16ToF64(gy_b, y_ref64[0..ne]);
                    const gy_evf = cmpBf16ToF64(ey_b, y_ref64[0..ne]);
                    update(&aggs[di][2][sh.branch][2], gy_fve, gy_fvf, gy_evf);

                    const gyq_b = p.rig.bytes(gyq, ne * 2);
                    const eyq_b = p.rig.bytes(eyq, ne * 2);
                    const gyq_fve = cmpBf16(gyq_b, eyq_b, ne);
                    const gyq_fvf = cmpBf16Ref(gyq_b, yq_ref_bf16[0..ne]);
                    const gyq_evf = cmpBf16Ref(eyq_b, yq_ref_bf16[0..ne]);
                    update(&aggs[di][2][sh.branch][3], gyq_fve, gyq_fvf, gyq_evf);

                    cells += 1;
                }
            }
        }
    }

    // The 960 normal/HDR/narrow-cancellation cells must be bit-equal to the exact lane and 0 ULP sums vs FP64.
    for ([_]usize{ 0, 1, 4 }) |di| {
        for (0..2) |b| {
            try std.testing.expectEqual(@as(usize, 0), sums_aggs[di][b].fve_total);
            try std.testing.expectEqual(@as(u64, 0), sums_aggs[di][b].fvf_ulp);
            for ([_]usize{ 0, 1 }) |path| {
                for ([_]usize{ 0, 1 }) |out| {
                    try std.testing.expectEqual(@as(usize, 0), aggs[di][path][b][out].fve_total);
                }
            }
            for ([_]usize{ 2, 3 }) |out| try std.testing.expectEqual(@as(usize, 0), aggs[di][2][b][out].fve_total);
        }
    }
    for ([_]usize{ 2, 3 }) |di| {
        try std.testing.expectEqual(@as(usize, 0), sums_aggs[di][0].fve_total);
        try std.testing.expectEqual(@as(u64, 0), sums_aggs[di][0].fvf_ulp);
        for ([_]usize{ 0, 1 }) |path| {
            for ([_]usize{ 0, 1 }) |out| {
                try std.testing.expectEqual(@as(usize, 0), aggs[di][path][0][out].fve_total);
            }
        }
        for ([_]usize{ 2, 3 }) |out| try std.testing.expectEqual(@as(usize, 0), aggs[di][2][0][out].fve_total);
    }
    // Wide cancellation 1e3: fast sums hit FP64 exactly; bf16/gateUp agree with the exact lane.
    try std.testing.expectEqual(@as(u64, 0), sums_aggs[2][1].fvf_ulp);
    try std.testing.expectEqual(@as(usize, 0), sums_aggs[2][1].fvf_total);
    try std.testing.expectEqual(@as(usize, 0), aggs[2][0][1][1].fve_total);
    try std.testing.expectEqual(@as(usize, 0), aggs[2][1][1][1].fve_total);
    try std.testing.expectEqual(@as(usize, 0), aggs[2][2][1][2].fve_total);
    try std.testing.expectEqual(@as(usize, 0), aggs[2][2][1][3].fve_total);
    // Wide cancellation 1e6: fast sums <=2 ULP vs FP64 and never worse than the exact lane on the listed outputs.
    try std.testing.expect(sums_aggs[3][1].fvf_ulp <= 2);
    try std.testing.expect(sums_aggs[3][1].fvf_total <= sums_aggs[3][1].evf_total);
    for ([_]usize{ 0, 1 }) |path| {
        for ([_]usize{ 0, 1 }) |out| {
            try std.testing.expect(aggs[3][path][1][out].fvf_total <= aggs[3][path][1][out].evf_total);
        }
    }
    try std.testing.expect(aggs[3][2][1][2].fvf_total <= aggs[3][2][1][2].evf_total);
    try std.testing.expectEqual(@as(usize, 0), aggs[3][2][1][3].fve_total);

    for (dists, 0..) |dist, di| {
        for ([_]usize{ 0, 1 }) |branch| {
            const sa = sums_aggs[di][branch];
            std.debug.print("QUALSUMS dist={s} branch={s} cells={d} fast_exact(abs={e:.3} ulp={d} diff={d}/{d}) fast_fp64(abs={e:.3} ulp={d} diff={d}) exact_fp64(abs={e:.3} ulp={d} diff={d})\n", .{
                @tagName(dist), if (branch == 0) "narrow" else "wide", sa.cells,
                sa.fve_abs,     sa.fve_ulp,                            sa.fve_total,
                sa.fve_max,     sa.fvf_abs,                            sa.fvf_ulp,
                sa.fvf_total,   sa.evf_abs,                            sa.evf_ulp,
                sa.evf_total,
            });
            for ([_]usize{ 0, 1 }) |out| {
                const x = aggs[di][0][branch][out];
                std.debug.print("QUAL dist={s} path=sums branch={s} out={s} cells={d} fast_exact(abs={e:.3} ulp={d} diff={d}/{d}) fast_fp64(abs={e:.3} ulp={d} diff={d}) exact_fp64(abs={e:.3} ulp={d} diff={d})\n", .{ @tagName(dist), if (branch == 0) "narrow" else "wide", outName(out), x.cells, x.fve_abs, x.fve_ulp, x.fve_total, x.fve_max, x.fvf_abs, x.fvf_ulp, x.fvf_total, x.evf_abs, x.evf_ulp, x.evf_total });
            }
            for ([_]usize{ 0, 1 }) |out| {
                const x = aggs[di][1][branch][out];
                std.debug.print("QUAL dist={s} path=fused branch={s} out={s} cells={d} fast_exact(abs={e:.3} ulp={d} diff={d}/{d}) fast_fp64(abs={e:.3} ulp={d} diff={d}) exact_fp64(abs={e:.3} ulp={d} diff={d})\n", .{ @tagName(dist), if (branch == 0) "narrow" else "wide", outName(out), x.cells, x.fve_abs, x.fve_ulp, x.fve_total, x.fve_max, x.fvf_abs, x.fvf_ulp, x.fvf_total, x.evf_abs, x.evf_ulp, x.evf_total });
            }
            for ([_]usize{ 2, 3 }) |out| {
                const x = aggs[di][2][branch][out];
                std.debug.print("QUAL dist={s} path=gateUp branch={s} out={s} cells={d} fast_exact(abs={e:.3} ulp={d} diff={d}/{d}) fast_fp64(abs={e:.3} ulp={d} diff={d}) exact_fp64(abs={e:.3} ulp={d} diff={d})\n", .{ @tagName(dist), if (branch == 0) "narrow" else "wide", outName(out), x.cells, x.fve_abs, x.fve_ulp, x.fve_total, x.fve_max, x.fvf_abs, x.fvf_ulp, x.fvf_total, x.evf_abs, x.evf_ulp, x.evf_total });
            }
        }
    }
    std.debug.print("QUAL_DONE cells={d} shapes={d} widths={d} dists={d}\n", .{ cells, shapes.len, widths.len, dists.len });
}
