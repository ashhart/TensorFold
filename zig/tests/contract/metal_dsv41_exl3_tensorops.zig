//! DeepSeek-V4.1's opt-in Metal 4 TensorOps dense EXL3 prefill: gates against float64, the exact kernels, its counters.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const row = @import("metal_dsv41_exl3_row.zig");
const exact_bytes = @import("exl3_exact_bytes.zig");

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

/// A registration by its output type alone: a variant's width and codebook change no part of it.
pub fn specOut(out: c.Elem, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = out,
        .replaces = "tf_exl3_matmul_hoisted (the default path on the same rows)",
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
        return initMode(a, device, queue, v, name, .turbo);
    }

    pub fn initMode(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8, mode: to.Mode) !Proj {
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
        return .{ .inner = inner, .rig = &inner.rig, .to = try to.Pipelines.loadSourceWith(device, src, mode), .v = v, .name = name };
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
        to.encodeLaunch(&p.to, pass.e, p.inner.m, view(p.inner.x, 0), view(p.inner.y, 0), @intCast(s.rows), .{
            .count = s.rows,
            .x_stride = s.k,
            .y_stride = s.n,
            .output = p.v.out,
        }) catch |err| return p.rig.cancel(pass, err);
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return p.inner.count();
    }

    pub fn replaced(p: *Proj) ![]const u8 {
        return p.inner.replaced();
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

const Diff = struct { max_abs: f64, rel: f64, ulp: u32, scaled: f64 };

fn es(out: ex.Output) usize {
    return if (out == .f32) 4 else 2;
}

/// bf16 bits as a signed-magnitude integer: neighbours differ by one, whichever side of zero they sit on.
fn bf16Signed(bits: u16) i32 {
    const mag: i32 = @intCast(bits & 0x7fff);
    return if (bits & 0x8000 != 0) -mag else mag;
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

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue) !Case {
        var pipes = try ex.Pipelines.load(device);
        errdefer pipes.deinit();
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipes = pipes, .to = try to.Pipelines.load(device) };
    }

    fn deinit(p: *Case) void {
        p.to.deinit();
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn prepare(p: *Case, shape: c.Shape, halves: u16, book: fmt.Codebook, signs: bool, bias: bool, out: ex.Output, seed: u64) !void {
        p.rig.reset();
        p.shape = shape;
        p.out = out;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = fmt.Width{ .halves = halves };
        const words = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
        defer p.a.free(words);
        const su = try p.a.alloc(u16, if (signs) shape.k / 16 else shape.k);
        defer p.a.free(su);
        const sv = try p.a.alloc(u16, if (signs) shape.n / 16 else shape.n);
        defer p.a.free(sv);
        const b = try p.a.alloc(u16, shape.n);
        defer p.a.free(b);
        const x = try p.a.alloc(u16, shape.rows * shape.k);
        defer p.a.free(x);
        for (words) |*w| w.* = rng.int(i16);
        for (su) |*s| s.* = if (signs) rng.int(u16) else @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
        for (sv) |*s| s.* = if (signs) rng.int(u16) else @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
        for (b) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
        for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));
        const t = try p.rig.input(std.mem.sliceAsBytes(words));
        const suv = try p.rig.input(std.mem.sliceAsBytes(su));
        const svv = try p.rig.input(std.mem.sliceAsBytes(sv));
        const bv: ?rig_.Ref = if (bias) try p.rig.input(std.mem.sliceAsBytes(b)) else null;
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

    /// Every word of the tensor path's output against the hoisted kernel's, with the planted one-word control.
    fn requireExact(p: *Case) !void {
        const bytes = p.shape.rows * p.shape.n * es(p.out);
        exact_bytes.require(p.a, p.rig.bytes(p.y, bytes), p.rig.bytes(p.yb, bytes)) catch |err| {
            const d = try p.measure();
            std.debug.print("tensorops {d}x{d}x{d} {t} vs hoisted: max_abs {e:.3} rel {e:.3}, {d} element ulps\n", .{ p.shape.rows, p.shape.n, p.shape.k, p.out, d.max_abs, d.rel, d.ulp });
            return err;
        };
    }

    /// The worst |tensor - hoisted| by the largest exact output; for bf16, also its share of the row's largest ulp.
    fn measure(p: *Case) !Diff {
        const s = p.shape;
        const n = s.rows * s.n;
        const bytes = n * es(p.out);
        const got = p.rig.bytes(p.y, bytes);
        const want = p.rig.bytes(p.yb, bytes);
        const elem: c.Elem = if (p.out == .f32) .f32 else .bf16;
        var d: Diff = .{ .max_abs = 0, .rel = 0, .ulp = 0, .scaled = 0 };
        var max_ref: f64 = 0;
        for (0..s.rows) |r| {
            var row_max: f64 = 0;
            for (0..s.n) |j| row_max = @max(row_max, @abs(c.read(elem, want, r * s.n + j)));
            const row_ulp: f64 = if (row_max > 0) std.math.ldexp(@as(f64, 1.0), @as(i32, @intFromFloat(@floor(std.math.log2(row_max)))) - 7) else 1.0;
            for (0..s.n) |j| {
                const i = r * s.n + j;
                const gv = c.read(elem, got, i);
                const wv = c.read(elem, want, i);
                try std.testing.expect(std.math.isFinite(gv) and std.math.isFinite(wv));
                d.max_abs = @max(d.max_abs, @abs(gv - wv));
                max_ref = @max(max_ref, @abs(wv));
                if (p.out == .bf16) {
                    const g16 = std.mem.readInt(u16, got[i * 2 ..][0..2], .little);
                    const w16 = std.mem.readInt(u16, want[i * 2 ..][0..2], .little);
                    d.ulp = @max(d.ulp, @as(u32, @intCast(@abs(bf16Signed(g16) - bf16Signed(w16)))));
                    d.scaled = @max(d.scaled, @abs(gv - wv) / row_ulp);
                }
            }
        }
        d.rel = d.max_abs / max_ref;
        return d;
    }
};

fn rmsDiff(p: *const Case) !f64 {
    const bytes = p.shape.rows * p.shape.n * es(p.out);
    const got = p.rig.bytes(p.y, bytes);
    const want = p.rig.bytes(p.yb, bytes);
    const elem: c.Elem = if (p.out == .f32) .f32 else .bf16;
    const n = p.shape.rows * p.shape.n;
    var sum: f64 = 0;
    var ref: f64 = 0;
    for (0..n) |i| {
        const gv = c.read(elem, got, i);
        const wv = c.read(elem, want, i);
        sum += (gv - wv) * (gv - wv);
        ref += wv * wv;
    }
    const fn_ = @as(f64, @floatFromInt(n));
    return @sqrt(sum / fn_) / @max(@sqrt(ref / fn_), 1e-30);
}

test "dsv41 exl3 suite: the dense bm64 m_half matches the hoisted projection" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var p = try Case.init(std.testing.allocator, device, queue);
    defer p.deinit();
    var seed: u64 = 0x6400;
    for ([_]u16{ 6, 8, 10 }) |halves| {
        for ([_]fmt.Codebook{ .mul1, .mcg }) |book| {
            seed += 1;
            try p.prepare(sh(512, 5120, 5120), halves, book, true, true, .bf16, seed);
            try std.testing.expectEqual(@as(u32, 64), to.chooseBm(p.shape.n, p.shape.rows));
            try p.run();
            try std.testing.expect((try rmsDiff(&p)) < 1e-4);
        }
    }
}

test "dsv41 exl3 suite: tensorops gives the hoisted projection's bytes across widths, scales, bias and outputs" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var p = try Case.init(std.testing.allocator, device, queue);
    defer p.deinit();
    var seed: u64 = 0x70;
    var cases: usize = 0;
    for ([_]u16{ 4, 6, 8, 10, 12 }) |halves| {
        for ([_]fmt.Codebook{ .mul1, .mcg }) |book| {
            for ([_]bool{ false, true }) |signs| {
                for ([_]bool{ false, true }) |bias| {
                    for ([_]ex.Output{ .bf16, .f32 }) |out| {
                        seed += 1;
                        try p.prepare(sh(17, 128, 256), halves, book, signs, bias, out, seed);
                        try p.run();
                        try p.requireExact();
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
            try p.requireExact();
            cases += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 88), cases);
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
    try std.testing.expectEqual(to.Mode.off, (lane.LoadOptions{}).prefill_tensorops);
    const base_bytes = device.allocated();
    var off = try lane.Pipes.loadWith(device, .{ .fast_decode = false });
    const took = device.allocated() - base_bytes;
    try std.testing.expect(off.tensorops == null);
    off.deinit();
    var again = try lane.Pipes.loadWith(device, .{ .fast_decode = false });
    const retook = device.allocated() - base_bytes;
    try std.testing.expect(again.tensorops == null);
    again.deinit();
    try std.testing.expectEqual(took, retook);
    if (!device.tensorUnits()) return error.SkipZigTest;
    var on = try lane.Pipes.loadWith(device, .{ .prefill_tensorops = .turbo, .fast_decode = false });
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

fn rmsFp64(p: *Proj, want: []const f64) !f64 {
    const s = p.inner.shape;
    const n = s.rows * s.n;
    const got = p.rig.bytes(p.inner.y, n * 4);
    var sum: f64 = 0;
    var ref: f64 = 0;
    for (0..n) |i| {
        const gv = c.read(.f32, got, i);
        const wv = want[i];
        try std.testing.expect(std.math.isFinite(gv) and std.math.isFinite(wv));
        const d = gv - wv;
        sum += d * d;
        ref += wv * wv;
    }
    const fn_: f64 = @floatFromInt(n);
    return @sqrt(sum / fn_) / @max(@sqrt(ref / fn_), 1e-30);
}

test "dsv41 exl3 suite: twosum dense matches FP64 and turbo bm64 matches hoisted" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    for ([_]u16{ 10, 12 }) |halves| {
        var p = try Proj.initMode(a, device, queue, .{ .halves = halves, .out = .f32 }, "twosum", .twosum);
        defer p.deinit();
        if (!try p.prepare(sh(64, 5120, 5120), .random, 0x7200 + halves)) return error.UnsupportedShape;
        try p.run();
        const s = p.inner.shape;
        const n = s.rows * s.n;
        const want = try a.alloc(f64, n);
        defer a.free(want);
        const mag = try a.alloc(f64, n);
        defer a.free(mag);
        try p.reference(want, mag);
        const err = try rmsFp64(&p, want);
        std.debug.print("TWOSUM h{d} fp64={e:.3}\n", .{ halves, err });
        try std.testing.expect(err < 1e-7);
    }
    var ccase = try Case.init(a, device, queue);
    defer ccase.deinit();
    var seed: u64 = 0x7300;
    for ([_]u16{ 10, 12 }) |halves| {
        seed += 1;
        try ccase.prepare(sh(512, 5120, 5120), halves, .mul1, true, true, .bf16, seed);
        try std.testing.expectEqual(@as(u32, 64), to.chooseBm(ccase.shape.n, ccase.shape.rows));
        try ccase.run();
        const err = try rmsDiff(&ccase);
        std.debug.print("TURBO bm64 h{d} rel_rms={e:.3}\n", .{ halves, err });
        try std.testing.expect(err < 1e-4);
    }
}

test "dsv41 exl3 suite: a tensorops launch that fails ends its encoder, so the error returns instead of aborting" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    // the pool encloses the pass: draining it releases any encoder left open, which Metal asserts on
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var p = try Proj.init(a, device, queue, .{ .halves = 6 }, "dense refused");
    defer p.deinit();
    try std.testing.expect(try p.prepare(sh(16, 128, 256), .random, 0x7400));
    const width = p.inner.m.width;
    defer p.inner.m.width = width;
    p.inner.m.width.halves = 16;
    try std.testing.expectError(error.UnsupportedExl3Width, p.run());
}
