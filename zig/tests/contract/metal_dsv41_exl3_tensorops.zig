//! DeepSeek-V4.1's opt-in Metal 4 TensorOps dense EXL3 prefill: float64 gates, the hoisted kernel's derived bounds.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const row = @import("metal_dsv41_exl3_row.zig");
const d = @import("exl3_derived_bounds.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const to = tf.exl3_tensorops;
const fmt = ex.format;
const base = "dsv41 exl3 tensorops tf_exl3_to_dense";
const control_name = "dsv41 exl3 tensorops control: the mul1 multiplier's last hex digit";
const kept = "0x83DCD12Du";
const planted = "0x83DCD12Eu";

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const served = [_]c.Shape{ sh(16, 128, 256), sh(32, 256, 512), sh(33, 384, 1024) };

fn depth(s: c.Shape) usize {
    return s.k + 16;
}

const why = "a plain fp32 tensor accumulation of fp16 terms: within any order's rounding bound, which fp16 sums leave";

/// A registration: the matrix's width and codebook, the output, and whether the mul1 multiplier is the planted control.
pub const Variant = struct { halves: u16, book: fmt.Codebook = .mul1, out: ex.Output = .bf16, ctl: bool = false };

pub fn spec(v: Variant, name: []const u8) c.Spec {
    return specOut(if (v.out == .f32) .f32 else .bf16, name);
}

/// A registration by its output type alone: gate 3 holds every output to float64 over the rotated rows, within bound.
pub fn specOut(out: c.Elem, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = out,
        .tiles = .{ .{ .size = 32, .step = 16, .min = 16 }, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } },
        .served = &served,
        .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = why },
    };
}

fn view(r: rig_.Ref, extra: usize) ex.View {
    return .{ .buffer = r.buf, .offset = r.off + extra };
}

pub const Proj = struct {
    inner: *row.Proj,
    rig: *rig_.Rig,
    to: to.Pipelines,
    v: Variant,
    name: []const u8,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        const inner = try a.create(row.Proj);
        errdefer a.destroy(inner);
        inner.* = try row.Proj.init(a, device, queue, .{ .halves = v.halves, .book = v.book, .out = v.out }, name);
        errdefer inner.deinit();
        var text: ?[]u8 = null;
        defer if (text) |t| a.free(t);
        const src: []const u8 = if (v.ctl) mutated: {
            const at = std.mem.indexOf(u8, sources.core_exl3_tensorops_dense, kept) orelse return error.ControlNotPlanted;
            text = try a.dupe(u8, sources.core_exl3_tensorops_dense);
            @memcpy(text.?[at..][0..planted.len], planted);
            break :mutated text.?;
        } else sources.core_exl3_tensorops_dense;
        return .{ .inner = inner, .rig = &inner.rig, .to = try to.Pipelines.loadSource(device, src), .v = v, .name = name };
    }

    pub fn deinit(p: *Proj) void {
        p.to.deinit();
        const a = p.inner.a;
        p.inner.deinit();
        a.destroy(p.inner);
    }

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        return p.inner.prepare(shape, fill, seed);
    }

    /// One launch as a prompt chunk takes it; the gates' 4 to 8 rows run padded, as a launch's tail block does.
    pub fn run(p: *Proj) !void {
        const s = p.inner.shape;
        const pass = p.rig.begin();
        try to.encodeLaunch(&p.to, pass.e, p.inner.m, view(p.inner.x, 0), view(p.inner.y, 0), @intCast(s.rows), .{
            .count = s.rows,
            .x_stride = s.k,
            .y_stride = s.n,
            .output = p.v.out,
        });
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return p.inner.count();
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        return p.inner.reference(want, mag);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.inner.simulate(acc, order, out);
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.ctl) .shapes else null };
    }

    const vt = g.hooks(Proj);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .halves = 6, .book = .mul1 }, .name = base ++ " mul1 3-bit" },
        .{ .v = .{ .halves = 8, .book = .mul1, .out = .f32 }, .name = base ++ " mul1 4-bit fp32" },
        .{ .v = .{ .halves = 6, .book = .mcg }, .name = base ++ " mcg 3-bit" },
        .{ .v = .{ .halves = 6, .book = .mul1, .ctl = true }, .name = control_name },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Proj);
            errdefer a.destroy(p);
            p.* = try Proj.init(a, device, queue, entry.v, entry.name);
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

fn es(out: ex.Output) usize {
    return if (out == .f32) 4 else 2;
}

fn rowsOf(s: c.Shape, count: usize, out: ex.Output) ex.Rows {
    return .{ .count = count, .x_stride = s.k, .y_stride = s.n, .output = out };
}

/// One random projection and both kernels' outputs: the stored trellis, fp16 or packed-sign scales, a bias, bf16 x.
const Case = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipes: ex.Pipelines,
    to: to.Pipelines,
    shape: c.Shape = undefined,
    out: ex.Output = .bf16,
    m: ex.Matrix = undefined,
    x: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    yb: rig_.Ref = undefined,
    scratch: rig_.Ref = undefined,
    signs: bool = false,
    has_bias: bool = false,
    words: []i16 = &.{},
    sv: []u16 = &.{},
    bias: []u16 = &.{},
    wq: []f16 = &.{},

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue) !Case {
        var pipes = try ex.Pipelines.load(device);
        errdefer pipes.deinit();
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipes = pipes, .to = try to.Pipelines.load(device) };
    }

    fn deinit(p: *Case) void {
        p.clear();
        p.to.deinit();
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn clear(p: *Case) void {
        p.a.free(p.words);
        p.a.free(p.sv);
        p.a.free(p.bias);
        p.a.free(p.wq);
        p.words = &.{};
        p.sv = &.{};
        p.bias = &.{};
        p.wq = &.{};
    }

    fn elem(p: *const Case) c.Elem {
        return if (p.out == .f32) .f32 else .bf16;
    }

    fn scale(p: *const Case, j: usize) f64 {
        if (!p.signs) return @as(f16, @bitCast(p.sv[j]));
        return if ((p.sv[j / 16] >> @intCast(j % 16)) & 1 != 0) -1.0 else 1.0;
    }

    fn prepare(p: *Case, shape: c.Shape, halves: u16, book: fmt.Codebook, signs: bool, bias: bool, out: ex.Output, seed: u64) !void {
        p.clear();
        p.rig.reset();
        p.shape = shape;
        p.out = out;
        p.signs = signs;
        p.has_bias = bias;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = fmt.Width{ .halves = halves };
        p.words = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
        const su = try p.a.alloc(u16, if (signs) shape.k / 16 else shape.k);
        defer p.a.free(su);
        p.sv = try p.a.alloc(u16, if (signs) shape.n / 16 else shape.n);
        p.bias = try p.a.alloc(u16, shape.n);
        const x = try p.a.alloc(u16, shape.rows * shape.k);
        defer p.a.free(x);
        for (p.words) |*w| w.* = rng.int(i16);
        for (su) |*s| s.* = if (signs) rng.int(u16) else @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
        for (p.sv) |*s| s.* = if (signs) rng.int(u16) else @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
        for (p.bias) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
        for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));
        const t = try p.rig.input(std.mem.sliceAsBytes(p.words));
        const suv = try p.rig.input(std.mem.sliceAsBytes(su));
        const svv = try p.rig.input(std.mem.sliceAsBytes(p.sv));
        const bv: ?rig_.Ref = if (bias) try p.rig.input(std.mem.sliceAsBytes(p.bias)) else null;
        const sf: ex.ScaleFormat = if (signs) .packed_signs else .f16;
        p.m = .{
            .trellis = view(t, 0),
            .suh = view(suv, 0),
            .svh = view(svv, 0),
            .bias = if (bv) |bb| view(bb, 0) else null,
            .k = shape.k,
            .n = shape.n,
            .width = width,
            .codebook = book,
            .suh_format = sf,
            .svh_format = sf,
        };
        p.y = try p.rig.output(shape.rows * shape.n * es(out));
        p.yb = try p.rig.scratch(shape.rows * shape.n * es(out));
        p.scratch = try p.rig.scratch(try ex.scratchBytes(shape.k, shape.n, shape.rows));
    }

    /// tf_exl3_matmul_hoisted over every row into yb, then the tensor path into y.
    fn run(p: *Case) !void {
        var main = p.pipes;
        main.prefill = null;
        main.row = null;
        main.rows = null;
        main.split_k = 0;
        const r = rowsOf(p.shape, p.shape.rows, p.out);
        const exact = p.rig.begin();
        try ex.encode(&main, exact.e, p.m, view(p.x, 0), view(p.yb, 0), view(p.scratch, 0), r);
        try p.rig.finish(exact);
        const tensor = p.rig.begin();
        try std.testing.expect(try to.encodeDense(&p.to, tensor.e, p.m, view(p.x, 0), view(p.y, 0), r));
        try p.rig.finish(tensor);
    }

    /// Float64 outputs over the hoisted kernel's rotated fp16 rows (the prepass gives the same bits) and magnitudes.
    fn reference(p: *Case, want: []f64, mag: []f64) !void {
        const s = p.shape;
        const xs: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, p.rig.bytes(p.scratch, s.rows * s.k * 2)));
        if (p.wq.len == 0) {
            p.wq = try p.a.alloc(f16, s.k * s.n);
            fmt.unpack(p.m.width, p.m.codebook, p.words, s.k / 16, s.n / 16, p.wq);
        }
        const terms = try p.a.alloc(f64, s.n);
        defer p.a.free(terms);
        for (0..s.rows) |r| {
            d.sums(p.wq, xs[r * s.k ..][0..s.k], s.n, want[r * s.n ..][0..s.n], terms);
            for (0..s.n) |j| mag[r * s.n + j] = @abs(p.scale(j)) * d.blockMag(terms, j);
        }
        fmt.rotate(want, s.rows, s.n, 1);
        for (0..s.rows) |r| for (0..s.n) |j| {
            want[r * s.n + j] = want[r * s.n + j] * p.scale(j) + (if (p.has_bias) @as(f64, @as(f16, @bitCast(p.bias[j]))) else 0);
        };
    }

    fn outside(p: *Case, what: []const u8, m: d.Miss, err: anyerror) anyerror {
        std.debug.print("tensorops {d}x{d}x{d} {t} vs {s}: output {d} is {e} where it gives {e}: {d:.2} of its bound\n", .{ p.shape.rows, p.shape.n, p.shape.k, p.out, what, m.at, m.got, m.want, m.ratio });
        return err;
    }

    /// The tensor path within its float64 bound, plus the hoisted kernel's exact-sum bound of its bytes beyond it.
    fn requireBound(p: *Case, registration: c.Spec, bound: *d.Worst, exact: *d.Worst, plant: bool) !void {
        const s = p.shape;
        const n = s.rows * s.n;
        const kind = p.elem();
        const got = p.rig.bytes(p.y, n * es(p.out));
        const hoisted = p.rig.bytes(p.yb, n * es(p.out));
        const want = try p.a.alloc(f64, n);
        defer p.a.free(want);
        const mag = try p.a.alloc(f64, n);
        defer p.a.free(mag);
        const allow = try p.a.alloc(f64, n);
        defer p.a.free(allow);
        try p.reference(want, mag);
        var here: d.Worst = .{};
        for (allow, want, mag) |*al, wv, m| al.* = c.bound(registration, s, wv, m);
        if (d.check(got, kind, want, allow, &here)) |m| return p.outside("float64", m, error.TensoropsOutsideFloat64Bound);
        d.merge(exact, here);
        here = .{};
        for (allow, want, mag, 0..) |*al, *wv, m, i| {
            const h = c.read(kind, hoisted, i);
            al.* = c.bound(registration, s, h, m) + c.boundExact(registration, h);
            wv.* = h;
        }
        if (d.check(got, kind, want, allow, &here)) |m| return p.outside("tf_exl3_matmul_hoisted", m, error.TensoropsOutsideDerivedBound);
        d.merge(bound, here);
        // with plant, one real element stepped past the second allowance must be refused
        if (plant) try d.planted(p.a, got, kind, want, allow, here.at);
    }
};

test "dsv41 exl3 suite: tensorops stays within the hoisted projection's derived bound across widths, scales, bias and outputs" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var p = try Case.init(std.testing.allocator, device, queue);
    defer p.deinit();
    var seed: u64 = 0x70;
    var cases: usize = 0;
    var bound: d.Worst = .{};
    var exact: d.Worst = .{};
    for ([_]u16{ 4, 6, 8, 10, 12 }) |halves| {
        for ([_]fmt.Codebook{ .mul1, .mcg }) |book| {
            for ([_]bool{ false, true }) |signs| {
                for ([_]bool{ false, true }) |bias| {
                    for ([_]ex.Output{ .bf16, .f32 }) |out| {
                        seed += 1;
                        try p.prepare(sh(17, 128, 256), halves, book, signs, bias, out, seed);
                        try p.run();
                        // the first case of each output type also plants one element past its allowance
                        try p.requireBound(specOut(p.elem(), "case"), &bound, &exact, cases < 2);
                        cases += 1;
                    }
                }
            }
        }
    }
    const shapes = [_]c.Shape{ sh(33, 256, 512), sh(65, 384, 1024), sh(192, 5120, 128), sh(256, 1280, 5120) };
    for (shapes, [_]u32{ 16, 16, 32, 16 }) |shape, bm| {
        for ([_]fmt.Codebook{ .mul1, .mcg }) |book| {
            seed += 1;
            try p.prepare(shape, 6, book, true, true, .bf16, seed);
            try std.testing.expectEqual(bm, to.chooseBm(shape.n, shape.rows));
            try p.run();
            try p.requireBound(specOut(p.elem(), "case"), &bound, &exact, false);
            cases += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 88), cases);
    std.debug.print("tensorops vs float64: worst {d:.3} of the bound; vs tf_exl3_matmul_hoisted: max_abs {e:.3} rel {e:.3}, {d} bf16 ulps, worst {d:.3} of the derived bound\n", .{ exact.ratio, bound.max_abs, bound.max_abs / @max(bound.max_ref, 1e-30), bound.ulps, bound.ratio });
}

test "dsv41 exl3 suite: tensorops counts its launches and the calls that stay on the exact kernels" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var p = try Case.init(std.testing.allocator, device, queue);
    defer p.deinit();
    to.resetStats();
    try p.prepare(sh(4096, 128, 128), 6, .mul1, false, false, .bf16, 5);
    const r = rowsOf(p.shape, 4096, .bf16);
    {
        const pass = p.rig.begin();
        try std.testing.expect(try to.encodeDense(&p.to, pass.e, p.m, view(p.x, 0), view(p.y, 0), r));
        try p.rig.finish(pass);
    }
    try std.testing.expectEqual(to.Stats{ .tensorops = 2, .fallback = 0 }, to.stats());
    const pass = p.rig.begin();
    var short = r;
    short.count = 8;
    try std.testing.expect(!try to.encodeDense(&p.to, pass.e, p.m, view(p.x, 0), view(p.y, 0), short));
    var wide = p.m;
    wide.width.halves = 16;
    try std.testing.expect(!try to.encodeDense(&p.to, pass.e, wide, view(p.x, 0), view(p.y, 0), r));
    var routed = r;
    routed.routes = .{ .ids = view(p.x, 0) };
    try std.testing.expect(!try to.encodeDense(&p.to, pass.e, p.m, view(p.x, 0), view(p.y, 0), routed));
    try p.rig.finish(pass);
    try std.testing.expectEqual(to.Stats{ .tensorops = 2, .fallback = 3 }, to.stats());
}

test "dsv41 exl3 suite: the switch off loads no tensor pipelines and takes the bytes a default load takes" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const lane = tf.dsv41_metal.exl3_lane;
    try std.testing.expectEqual(false, (lane.LoadOptions{}).prefill_tensorops);
    const base_bytes = device.allocated();
    var off = try lane.Pipes.loadWith(device, .{});
    const took = device.allocated() - base_bytes;
    try std.testing.expect(off.tensorops == null);
    off.deinit();
    var again = try lane.Pipes.loadWith(device, .{});
    const retook = device.allocated() - base_bytes;
    try std.testing.expect(again.tensorops == null);
    again.deinit();
    try std.testing.expectEqual(took, retook);
    if (!device.tensorUnits()) return error.SkipZigTest;
    var on = try lane.Pipes.loadWith(device, .{ .prefill_tensorops = true });
    defer on.deinit();
    try std.testing.expect(on.tensorops != null);
    try std.testing.expect(device.allocated() - base_bytes >= took + to.rot_lane_bytes);
}

test "dsv41 exl3 suite: the planted mul1 multiplier fails the shapes gate where the clean source passes it" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var s = try Suite.create(a, device, queue, &kernels, null);
    defer s.destroy();
    try std.testing.expectEqual(@as(usize, 4), kernels.items.len);
    for (kernels.items) |k| {
        const verdict = try g.one(a, .shapes, k, 0x7561);
        if (k.control != null) try std.testing.expectEqual(g.Verdict.fail, verdict) else try std.testing.expectEqual(g.Verdict.pass, verdict);
    }
}
