//! Opt-in plain-FP32 or compensated-TwoSum mul1 SWAR decode: gates 1-4, isolation, row-invariance and controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const c = contract.spec;
const g = contract.gates;
const rows_mod = contract.rows;
const ex = tf.exl3_projection;
const fd = tf.exl3_fast_decode;
const fmt = ex.format;
const base = "dsv41 exl3 fast decode ";
pub const Variant = struct {
    r: fd.Group,
    halves: u16 = 6,
    ctl: u8 = 0,
    signs: bool = false,
    /// The fused 128-column kernel (rotate_in, walk and rotate_out in one launch, no scratch).
    fused: bool = false,
    /// Opt-in single-FMA accumulation mode (TF_FAST_DECODE_PLAIN_FP32=1).
    plain_fp32: bool = false,
};
fn depth(s: c.Shape) usize {
    return s.k + 32;
}
fn served(comptime r: u32) []const c.Shape {
    const list = [_]c.Shape{
        .{ .rows = r, .n = 256, .k = 512 },
        .{ .rows = r, .n = 512, .k = 1280 },
    };
    return &list;
}

const exact_sums: c.Sums = .{ .exact = true, .why = "compensated TwoSum on every product and reduction: bit-equal to the exact lane" };
const plain_sums: c.Sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "the K sums of decoded fp16 weights: plain FP32 FMA accumulation is in the derived bound, which fp16 sums leave" };

fn spec(v: Variant, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = .f32,
        .tiles = .{ .{}, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } },
        .served = switch (v.r) {
            .r1 => served(1),
            .r2 => served(2),
            .r4 => served(4),
            .r8 => served(8),
        },
        .sums = if (v.plain_fp32) plain_sums else exact_sums,
    };
}

fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

pub const FastDecodeProj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: fd.Pipelines,
    exact: ex.Pipelines,
    shape: c.Shape = undefined,
    words: []i16 = &.{},
    suh: []u16 = &.{},
    svh: []u16 = &.{},
    wq: []f16 = &.{},
    xh: []u16 = &.{},
    bias_h: []u16 = &.{},
    m: ex.Matrix = undefined,
    x: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    scratch: rig_.Ref = undefined,
    x_src: ?[]const u16 = null,
    with_bias: bool = false,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !FastDecodeProj {
        var pipes = if (v.ctl == 0)
            try fd.Pipelines.loadWith(device, .{ .plain_fp32 = v.plain_fp32 })
        else blk: {
            const prefix = if (v.plain_fp32) "#define TF_FAST_DECODE_PLAIN_FP32 1\n" else "";
            const text = try std.fmt.allocPrint(a, "#define TF_FAST_DECODE_CTL {d}\n{s}{s}", .{ v.ctl, prefix, sources.core_exl3_fast_decode });
            defer a.free(text);
            break :blk try fd.Pipelines.loadSource(device, text, .{ .plain_fp32 = v.plain_fp32 });
        };
        errdefer pipes.deinit();
        const exact = try ex.Pipelines.load(device);
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = pipes, .exact = exact };
    }

    pub fn deinit(p: *FastDecodeProj) void {
        p.drop();
        p.exact.deinit();
        p.pipes.deinit();
        p.rig.deinit();
    }

    pub fn drop(p: *FastDecodeProj) void {
        p.a.free(p.words);
        p.a.free(p.suh);
        p.a.free(p.svh);
        p.a.free(p.wq);
        p.a.free(p.xh);
        p.a.free(p.bias_h);
        p.words = &.{};
        p.suh = &.{};
        p.svh = &.{};
        p.wq = &.{};
        p.xh = &.{};
        p.bias_h = &.{};
        p.rig.reset();
    }

    pub fn scale(p: *FastDecodeProj, i: usize) f32 {
        if (!p.v.signs) return @floatCast(@as(f16, @bitCast(p.suh[i])));
        return if (((p.suh[i >> 4] >> @intCast(i & 15)) & 1) != 0) -1.0 else 1.0;
    }

    pub fn prepare(p: *FastDecodeProj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k % 128 != 0 or shape.n % 128 != 0 or shape.rows == 0 or shape.rows > 8) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = fmt.Width{ .halves = p.v.halves };
        p.words = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
        p.suh = try p.a.alloc(u16, shape.k);
        p.svh = try p.a.alloc(u16, shape.n);
        p.xh = try p.a.alloc(u16, shape.rows * shape.k);
        if (fill == .stress) {
            @memset(p.words, -1);
            @memset(p.suh, 0x3c00);
            @memset(p.svh, 0x3c00);
        } else {
            for (p.words) |*w| w.* = rng.int(i16);
            for (p.suh) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
            for (p.svh) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
        }
        if (p.x_src) |src| {
            @memcpy(p.xh, src);
        } else if (fill == .stress) {
            @memset(p.xh, 0);
            for (0..shape.rows) |r| for (0..shape.k / 128) |b| {
                p.xh[r * shape.k + b * 128] = c.toBf16(46336);
            };
        } else {
            for (p.xh) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
            if (fill == .nonfinite and shape.rows > 3) {
                p.xh[shape.k + 3] = 0x7fc0; // NaN in row 1
                @memset(p.xh[2 * shape.k .. 3 * shape.k], 0);
                p.xh[2 * shape.k] = 0x7f80; // +Inf in row 2
                @memset(p.xh[3 * shape.k .. 4 * shape.k], 0);
                p.xh[3 * shape.k] = 0xff80; // -Inf in row 3
            }
        }
        const tr = try p.rig.input(std.mem.sliceAsBytes(p.words));
        const su = try p.rig.input(std.mem.sliceAsBytes(p.suh));
        const sv = try p.rig.input(std.mem.sliceAsBytes(p.svh));
        p.bias_h = try p.a.alloc(u16, shape.n);
        for (p.bias_h) |*b| b.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
        const bi = if (p.with_bias) try p.rig.input(std.mem.sliceAsBytes(p.bias_h)) else sv;
        p.m = .{
            .trellis = view(tr),
            .suh = view(su),
            .svh = view(sv),
            .bias = if (p.with_bias) view(bi) else null,
            .k = shape.k,
            .n = shape.n,
            .width = width,
            .codebook = .mul1,
            .suh_format = if (p.v.signs) .packed_signs else .f16,
        };
        p.x = try p.rig.input(std.mem.sliceAsBytes(p.xh));
        p.y = try p.rig.output(shape.rows * shape.n * 4);
        p.scratch = try p.rig.scratch(shape.rows * shape.n * 4);
        return true;
    }

    pub fn run(p: *FastDecodeProj) !void {
        const pass = p.rig.begin();
        if (p.v.fused) {
            try fd.encodeOutAs(&p.pipes, pass.e, p.m, view(p.x), view(p.y), @intCast(p.shape.rows), true, p.v.r, true);
        } else {
            try fd.encodeAs(&p.pipes, &p.exact, pass.e, p.m, view(p.x), view(p.y), view(p.scratch), @intCast(p.shape.rows), true, p.v.r);
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *FastDecodeProj) usize {
        return p.shape.rows * p.shape.n;
    }

    fn outputs(p: *FastDecodeProj, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const s = p.shape;
        if (p.wq.len == 0) {
            p.wq = try p.a.alloc(f16, s.k * s.n);
            fmt.unpack(p.m.width, .mul1, p.words, s.k / 16, s.n / 16, p.wq);
        }
        const rot = try p.a.alloc(f16, s.k);
        defer p.a.free(rot);
        const t = try p.a.alloc(f64, s.k);
        defer p.a.free(t);
        const abs = try p.a.alloc(f64, s.n);
        defer p.a.free(abs);
        const sums = try p.a.alloc(f64, s.n);
        defer p.a.free(sums);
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
                var m: f64 = 0;
                for (0..s.k) |k| {
                    const prod: f64 = @as(f64, @floatCast(rot[k])) * @as(f64, @floatCast(p.wq[k * s.n + j]));
                    t[k] = prod;
                    total += prod;
                    m += @abs(prod);
                }
                sums[j] = if (acc) |ac| rows_mod.sumIn(ac, order, t) else total;
                abs[j] = m;
            }
            var nb: usize = 0;
            while (nb < s.n) : (nb += 128) {
                var h: [128]f64 = sums[nb..][0..128].*;
                var step: usize = 1;
                while (step < 128) : (step *= 2) {
                    var base_i: usize = 0;
                    while (base_i < 128) : (base_i += 2 * step) {
                        for (0..step) |i| {
                            const u = h[base_i + i];
                            const v = h[base_i + i + step];
                            h[base_i + i] = u + v;
                            h[base_i + i + step] = u - v;
                        }
                    }
                }
                var blk_abs: f64 = 0;
                for (0..128) |i| blk_abs += abs[nb + i];
                for (0..128) |i| {
                    const sv: f64 = @floatCast(@as(f16, @bitCast(p.svh[nb + i])));
                    want[r * s.n + nb + i] = (h[i] * 0.08838834764831845) * sv;
                    if (p.with_bias) want[r * s.n + nb + i] += @as(f64, @floatCast(@as(f16, @bitCast(p.bias_h[nb + i]))));
                    if (mag) |mg| mg[r * s.n + nb + i] = @abs(sv) * blk_abs * 0.08838834764831845;
                }
            }
        }
    }

    pub fn reference(p: *FastDecodeProj, want: []f64, mag: []f64) !void {
        return p.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(p: *FastDecodeProj, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.outputs(out, null, acc, order);
    }

    pub fn kernel(p: *FastDecodeProj) g.Kernel {
        const control: ?g.Gate = if (p.v.ctl != 0) .shapes else null;
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = control };
    }

    const vt = g.hooks(FastDecodeProj);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*FastDecodeProj) = .empty,

    const list = blk: {
        var out: [28]struct { v: Variant, name: []const u8 } = undefined;
        var i: usize = 0;
        for ([_]bool{ false, true }) |plain| {
            for ([_]bool{ false, true }) |ctl| {
                for ([_]bool{ false, true }) |fused| {
                    for ([_]fd.Group{ .r1, .r2, .r4, .r8 }) |r| {
                        if (!plain and r == .r8) continue;
                        const tag = @tagName(r);
                        const name = if (ctl)
                            base ++ "control: " ++ (if (fused) "out_" else "") ++ tag ++ (if (plain) " plain" else "") ++ " bad mul1 constant"
                        else
                            base ++ (if (fused) "tf_exl3_fast_decode_out_" else "tf_exl3_fast_decode_") ++ tag ++ (if (plain) " plain fp32" else "");
                        out[i] = .{ .v = .{ .r = r, .fused = fused, .ctl = @intFromBool(ctl), .plain_fp32 = plain }, .name = name };
                        i += 1;
                    }
                }
            }
        }
        break :blk out;
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(FastDecodeProj);
            errdefer a.destroy(p);
            p.* = try FastDecodeProj.init(a, device, queue, entry.v, entry.name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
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

const probe = "\n[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dec_swar_probe(device half* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) { out[tid] = tf_dec_mul1_pair(ushort(tid), ushort(tid)).x; }\n";

/// One fused launch of the row group `v.r` over `x` (a full row set), its output bytes on the host.
pub fn runFused(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, shape: c.Shape, seed: u64, x: []const u16, f32_out: bool, bias: bool) ![]u8 {
    var p = try FastDecodeProj.init(a, device, queue, v, "fused");
    defer p.deinit();
    p.x_src = x;
    p.with_bias = bias;
    try std.testing.expect(try p.prepare(shape, .random, seed));
    const es: usize = if (f32_out) 4 else 2;
    const y2 = try p.rig.output(shape.rows * shape.n * es);
    const pass = p.rig.begin();
    try fd.encodeOutAs(&p.pipes, pass.e, p.m, view(p.x), view(y2), @intCast(shape.rows), f32_out, v.r, true);
    try p.rig.finish(pass);
    return a.dupe(u8, p.rig.bytes(y2, shape.rows * shape.n * es));
}

/// The fused kernel over the same trellis placed at a 2 mod 4 buffer offset (`skew`) or 4-aligned.
pub fn runFusedUnaligned(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, skew: bool) ![]u8 {
    const shape: c.Shape = .{ .rows = 4, .n = 256, .k = 512 };
    var p = try FastDecodeProj.init(a, device, queue, .{ .r = .r4, .fused = true }, "fused unaligned");
    defer p.deinit();
    try std.testing.expect(try p.prepare(shape, .random, 0x4226));
    const pad: usize = if (skew) 2 else 0;
    const bytes = try a.alloc(u8, pad + p.words.len * 2);
    defer a.free(bytes);
    @memset(bytes[0..pad], 0);
    @memcpy(bytes[pad..], std.mem.sliceAsBytes(p.words));
    const tr2 = try p.rig.input(bytes);
    var m2 = p.m;
    m2.trellis = .{ .buffer = tr2.buf, .offset = tr2.off + pad };
    if (skew) try std.testing.expectEqual(@as(usize, 2), m2.trellis.offset % 4);
    const out = shape.rows * shape.n * 4;
    const y2 = try p.rig.output(out);
    const pass = p.rig.begin();
    try fd.encodeOutAs(&p.pipes, pass.e, m2, view(p.x), view(y2), 4, true, .r4, true);
    try p.rig.finish(pass);
    return a.dupe(u8, p.rig.bytes(y2, out));
}

/// The fused output against the exact lane's: the worst |diff| over the exact output's peak.
pub fn fusedAccuracy(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, halves: u16, shape: c.Shape, seed: u64) !f64 {
    var p = try FastDecodeProj.init(a, device, queue, .{ .r = .r4, .halves = halves, .fused = true }, "fused accuracy");
    defer p.deinit();
    try std.testing.expect(try p.prepare(shape, .random, seed));
    const out = shape.rows * shape.n * 4;
    const y2 = try p.rig.output(out);
    {
        const pass = p.rig.begin();
        try fd.encodeOutAs(&p.pipes, pass.e, p.m, view(p.x), view(y2), @intCast(shape.rows), true, .r4, true);
        try p.rig.finish(pass);
    }
    const scratch_bytes = try ex.scratchBytes(shape.k, shape.n, shape.rows);
    const y_ref = try p.rig.output(out);
    const scratch_ref = try p.rig.scratch(scratch_bytes);
    {
        const pass = p.rig.begin();
        const rs: ex.Rows = .{ .count = shape.rows, .x_stride = shape.k, .y_stride = shape.n, .output = .f32 };
        try ex.encode(&p.exact, pass.e, p.m, view(p.x), view(y_ref), view(scratch_ref), rs);
        try p.rig.finish(pass);
    }
    const got = p.rig.bytes(y2, out);
    const ref = p.rig.bytes(y_ref, out);
    var max_abs: f64 = 0;
    var peak: f64 = 0;
    for (0..shape.rows * shape.n) |i| {
        const gv: f64 = @as([*]const f32, @ptrCast(@alignCast(got.ptr)))[i];
        const rv: f64 = @as([*]const f32, @ptrCast(@alignCast(ref.ptr)))[i];
        max_abs = @max(max_abs, @abs(gv - rv));
        peak = @max(peak, @abs(rv));
    }
    return max_abs / @max(peak, 1e-30);
}

test "dsv41 exl3 suite: fast decode SWAR half2 pair is bit-exact for all 65,536 states on the GPU" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var r: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    const pipe = try rig_.pipeline(device, sources.core_exl3_fast_decode ++ probe, "tf_dec_swar_probe");
    defer pipe.deinit();
    const out = try r.output(65536 * 2);
    const pass = r.begin();
    pass.e.setPipeline(pipe);
    pass.e.setBuffer(out.buf, out.off, 0);
    pass.e.dispatchGroups(.{ .width = 2048 }, .{ .width = 32 });
    try r.finish(pass);
    const got = r.bytes(out, 65536 * 2);
    var bad: usize = 0;
    for (0..65536) |s| {
        const state: u16 = @intCast(s);
        const want: u16 = @bitCast(fmt.codebookValue(.mul1, state));
        const have = std.mem.readInt(u16, got[2 * s ..][0..2], .little);
        if (want != have) bad += 1;
    }
    std.debug.print("FAST_DECODE_SWAR states=65536 mismatches={d}\n", .{bad});
    try std.testing.expectEqual(@as(usize, 0), bad);
}

fn swarHost(state: u16) u16 {
    const x = @as(u32, state) *% 0x83DCD12D;
    const bs = (x & 0x00FF00FF) + ((x >> 8) & 0x00FF00FF);
    const h = (bs *% 0x00010001 +% 0x64000000) >> 16;
    const hs: f16 = @bitCast(@as(u16, @truncate(h)));
    const scale: f16 = @bitCast(@as(u16, 0x1EEE));
    const bias: f16 = @bitCast(@as(u16, 0xC931));
    return @bitCast(@mulAdd(f16, hs, scale, bias));
}

test "dsv41 exl3 suite: fast decode SWAR pair matches mul1 for all 65,536 states" {
    for (0..65536) |s| {
        const state: u16 = @intCast(s);
        try std.testing.expectEqual(@as(u16, @bitCast(fmt.codebookValue(.mul1, state))), swarHost(state));
    }
}

fn runProj(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, shape: c.Shape, seed: u64, x_src: ?[]const u16) ![]u8 {
    var p = try FastDecodeProj.init(a, device, queue, v, "test");
    defer p.deinit();
    p.x_src = x_src;
    try std.testing.expect(try p.prepare(shape, .random, seed));
    const pass = p.rig.begin();
    try fd.encodeAs(&p.pipes, &p.exact, pass.e, p.m, .{ .buffer = p.x.buf, .offset = p.x.off }, .{ .buffer = p.y.buf, .offset = p.y.off }, .{ .buffer = p.scratch.buf, .offset = p.scratch.off }, @intCast(shape.rows), true, v.r);
    try p.rig.finish(pass);
    return a.dupe(u8, p.rig.bytes(p.y, shape.rows * shape.n * 4));
}

test "dsv41 exl3 suite: fast decode row-invariant 1..8 is bit-identical" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const shape: c.Shape = .{ .rows = 8, .n = 256, .k = 512 };
    const seed: u64 = 0xdec0de;
    const x = try a.alloc(u16, shape.rows * shape.k);
    defer a.free(x);
    var prng = std.Random.DefaultPrng.init(seed ^ 0x1234);
    for (x) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
    const batch = try runProj(a, device, queue, .{ .r = .r4 }, shape, seed, x);
    defer a.free(batch);
    for (0..shape.rows) |r| {
        const one = try runProj(a, device, queue, .{ .r = .r1 }, .{ .rows = 1, .n = shape.n, .k = shape.k }, seed, x[r * shape.k ..][0..shape.k]);
        defer a.free(one);
        try std.testing.expectEqualSlices(u8, one, batch[r * shape.n * 4 ..][0 .. shape.n * 4]);
    }
    std.debug.print("FAST_DECODE_ROW_INVARIANT rows=1..8 bytes=identical\n", .{});
}

test "dsv41 exl3 suite: fast decode reads a trellis based at 2 mod 4 identically to the aligned copy" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const shape: c.Shape = .{ .rows = 4, .n = 256, .k = 512 };
    var p = try FastDecodeProj.init(a, device, queue, .{ .r = .r4 }, "unaligned");
    defer p.deinit();
    try std.testing.expect(try p.prepare(shape, .random, 0x4116));
    // the same trellis two bytes into its buffer: a base the uint loads may not take
    const padded = try a.alloc(u8, p.words.len * 2 + 2);
    defer a.free(padded);
    @memset(padded, 0);
    @memcpy(padded[2..], std.mem.sliceAsBytes(p.words));
    const tr2 = try p.rig.input(padded);
    var m2 = p.m;
    m2.trellis = .{ .buffer = tr2.buf, .offset = tr2.off + 2 };
    try std.testing.expectEqual(@as(usize, 2), m2.trellis.offset % 4);
    {
        const pass = p.rig.begin();
        try fd.encodeAs(&p.pipes, &p.exact, pass.e, m2, view(p.x), view(p.y), view(p.scratch), 4, true, .r4);
        try p.rig.finish(pass);
    }
    const got = try a.dupe(u8, p.rig.bytes(p.y, shape.rows * shape.n * 4));
    defer a.free(got);
    {
        const pass = p.rig.begin();
        try fd.encodeAs(&p.pipes, &p.exact, pass.e, p.m, view(p.x), view(p.y), view(p.scratch), 4, true, .r4);
        try p.rig.finish(pass);
    }
    try std.testing.expectEqualSlices(u8, got, p.rig.bytes(p.y, shape.rows * shape.n * 4));
    std.debug.print("FAST_DECODE_UNALIGNED base=2mod4 bytes=identical\n", .{});
}

test "dsv41 exl3 suite: fast decode accuracy vs the exact TwoSum lane across widths, signs, outputs and DSV41 shapes" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const shapes = [_]c.Shape{
        .{ .rows = 8, .n = 32768, .k = 1280 },
        .{ .rows = 8, .n = 5120, .k = 8192 },
        .{ .rows = 8, .n = 2304, .k = 5120 },
        .{ .rows = 8, .n = 25600, .k = 6144 },
    };
    var worst_abs: f64 = 0;
    var worst_rel: f64 = 0;
    for ([_]u16{ 4, 6, 8, 10, 12 }) |halves| {
        for ([_]bool{ false, true }) |signs| {
            for (shapes) |shape| {
                for ([_]bool{ false, true }) |f32_out| {
                    var p = try FastDecodeProj.init(a, device, queue, .{ .r = .r4, .halves = halves, .signs = signs }, "accuracy");
                    defer p.deinit();
                    try std.testing.expect(try p.prepare(shape, .random, 0xabc0 + halves));
                    const es: usize = if (f32_out) 4 else 2;
                    const out_bytes = shape.rows * shape.n * es;
                    const scratch_bytes = @max(try ex.scratchBytes(shape.k, shape.n, shape.rows), shape.rows * shape.n * 4);
                    const y_ref = try p.rig.output(out_bytes);
                    const scratch_ref = try p.rig.scratch(scratch_bytes);
                    {
                        const pass = p.rig.begin();
                        try fd.encode(&p.pipes, &p.exact, pass.e, p.m, view(p.x), view(p.y), view(p.scratch), @intCast(shape.rows), f32_out);
                        try p.rig.finish(pass);
                    }
                    {
                        const pass = p.rig.begin();
                        const rs: ex.Rows = .{ .count = shape.rows, .x_stride = shape.k, .y_stride = shape.n, .output = if (f32_out) .f32 else .bf16 };
                        try ex.encode(&p.exact, pass.e, p.m, view(p.x), view(y_ref), view(scratch_ref), rs);
                        try p.rig.finish(pass);
                    }
                    const got = p.rig.bytes(p.y, out_bytes);
                    const ref = p.rig.bytes(y_ref, out_bytes);
                    var max_abs: f64 = 0;
                    var peak: f64 = 0;
                    for (0..shape.rows * shape.n) |i| {
                        const gv: f64 = if (f32_out) @as([*]const f32, @ptrCast(@alignCast(got.ptr)))[i] else c.fromBf16(@as([*]const u16, @ptrCast(@alignCast(got.ptr)))[i]);
                        const rv: f64 = if (f32_out) @as([*]const f32, @ptrCast(@alignCast(ref.ptr)))[i] else c.fromBf16(@as([*]const u16, @ptrCast(@alignCast(ref.ptr)))[i]);
                        max_abs = @max(max_abs, @abs(gv - rv));
                        peak = @max(peak, @abs(rv));
                    }
                    const rel = max_abs / @max(peak, 1e-30);
                    worst_abs = @max(worst_abs, max_abs);
                    worst_rel = @max(worst_rel, rel);
                    std.debug.print("FAST_DECODE_ACC halves={d} signs={} out={s} n={d} k={d} max_abs={e:.3} rel_peak={e:.3}\n", .{ halves, signs, if (f32_out) "f32" else "bf16", shape.n, shape.k, max_abs, rel });
                    try std.testing.expectEqual(@as(f64, 0.0), max_abs);
                }
            }
        }
    }
    std.debug.print("FAST_DECODE_ACC worst_abs={e:.3} worst_rel_peak={e:.3}\n", .{ worst_abs, worst_rel });
}

test "dsv41 exl3 suite: fast decode planted controls are red" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const shape: c.Shape = .{ .rows = 4, .n = 256, .k = 512 };
    const seed: u64 = 0xc011;
    const x = try a.alloc(u16, shape.rows * shape.k);
    defer a.free(x);
    var prng = std.Random.DefaultPrng.init(seed);
    for (x) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
    for ([_]fd.Group{ .r1, .r2, .r4 }) |grp| {
        const good = try runProj(a, device, queue, .{ .r = grp }, shape, seed, x);
        defer a.free(good);
        const bad = try runProj(a, device, queue, .{ .r = grp, .ctl = 1 }, shape, seed, x);
        defer a.free(bad);
        try std.testing.expect(!std.mem.eql(u8, good, bad));
    }
}

test "dsv41 exl3 suite: fast decode explicit 0 leaves the exact lane untouched" {
    const device = try mtl.Device.init();
    defer device.deinit();
    var p = try tf.dsv41_metal.exl3_lane.Pipes.loadWith(device, .{ .fast_decode = false });
    defer p.deinit();
    try std.testing.expect(p.fast == null);
    try std.testing.expect(p.fast_decode == null);
}
