//! Inkling 2 Mini EXL3 route32 contract: tf_exl3_matmul_route32 vs tf_exl3_matmul_hoisted and serial reference.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const fmt = ex.format;
const base = "inkling2 exl3 route32 tf_exl3_matmul_route32 ";
const num_experts: usize = 4;

/// A registration: the matrix's width and codebook, the output type, and whether it is the planted control.
pub const Variant = struct { halves: u16, book: fmt.Codebook, out: ex.Output = .bf16, ctl: bool = false };

const why = "the K sums of decoded fp16 weights: no input makes them exact in fp32, so gate 4 proves fp16's miss (an overflow) alone";
const rule = "tf_exl3_matmul_hoisted's bytes on the same routed inputs: a NaN and both infinities in x reach the outputs as its do";
const kept = "low += (high - (next - borrowed)) + (product - borrowed);";

/// The K chain of compensated adds, then the output rotation's seven adds and its scales.
fn depth(s: c.Shape) usize {
    return s.k + 16;
}

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

// Inkling 2 Mini routed expert shapes: gate/up (k=2304, n=1152) and down (k=1152, n=2304) across 1, 8, 16, 64 rows.
const served = [_]c.Shape{
    sh(8, 1152, 2304),
    sh(1, 1152, 2304),
    sh(16, 1152, 2304),
    sh(64, 1152, 2304),
    sh(1, 2304, 1152),
    sh(8, 2304, 1152),
    sh(16, 2304, 1152),
    sh(64, 2304, 1152),
};

pub fn spec(v: Variant, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = if (v.out == .f32) .f32 else .bf16,
        .replaces = "tf_exl3_matmul_hoisted (routed indexed experts)",
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } },
        .served = &served,
        .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = why },
    };
}

/// Compile tf_exl3_matmul_route32 with its TwoSum error-compensation line stripped for the planted control.
fn plantRoute32(a: std.mem.Allocator, device: mtl.Device) !mtl.Pipeline {
    const at = std.mem.indexOf(u8, sources.core_exl3_projection, kept) orelse return error.ControlNotPlanted;
    const text = try std.mem.concat(a, u8, &.{ sources.core_exl3_projection[0..at], sources.core_exl3_projection[at + kept.len ..] });
    defer a.free(text);
    return rig_.pipeline(device, text, "tf_exl3_matmul_route32");
}

pub const Proj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: ex.Pipelines,
    shape: c.Shape = undefined,
    words: [num_experts][]i16 = @splat(&.{}),
    svh: [num_experts][]u16 = @splat(&.{}),
    wq: [num_experts][]f16 = @splat(&.{}),
    route_ids: []u32 = &.{},
    matrices: [num_experts]ex.Matrix = undefined,
    experts: ex.Experts = undefined,
    routes_ref: rig_.Ref = undefined,
    x: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    scratch: rig_.Ref = undefined,
    yb: rig_.Ref = undefined,
    scratch_b: rig_.Ref = undefined,
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        var p: Proj = .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .name = name,
            .pipes = try ex.Pipelines.load(device),
        };
        errdefer p.pipes.deinit();
        if (p.pipes.route32 == null) return error.Route32Unavailable;
        if (v.ctl) {
            const planted = try plantRoute32(a, device);
            p.pipes.route32.?.deinit();
            p.pipes.route32 = planted;
        }
        return p;
    }

    pub fn deinit(p: *Proj) void {
        p.drop();
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Proj) void {
        for (&p.words) |*w| {
            p.a.free(w.*);
            w.* = &.{};
        }
        for (&p.svh) |*s| {
            p.a.free(s.*);
            s.* = &.{};
        }
        for (&p.wq) |*q| {
            p.a.free(q.*);
            q.* = &.{};
        }
        p.a.free(p.route_ids);
        p.route_ids = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.ctl) .shapes else null };
    }

    const vt = g.hooks(Proj);

    fn es(p: *const Proj) usize {
        return if (p.v.out == .f32) 4 else 2;
    }

    fn view(r: rig_.Ref, extra: usize) ex.View {
        return .{ .buffer = r.buf, .offset = r.off + extra };
    }

    /// Random words, fp16 scales and bf16 x in [-1, 1) across four experts (NaN at [1][3], +/-Inf at [2][5,9]).
    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k % 128 != 0 or shape.n % 128 != 0) return false;
        p.drop();
        errdefer p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = fmt.Width{ .halves = p.v.halves };
        const word_count = (shape.k / 16) * (shape.n / 16) * width.tileWords();
        const suh = try p.a.alloc(u16, shape.k);
        defer p.a.free(suh);
        var descs: [num_experts]ex.ExpertDescriptor = undefined;
        for (0..num_experts) |e| {
            p.words[e] = try p.a.alloc(i16, word_count);
            p.svh[e] = try p.a.alloc(u16, shape.n);
            if (fill == .stress) {
                @memset(p.words[e], -1);
                @memset(suh, 0x3c00);
                @memset(p.svh[e], 0x3c00);
            } else {
                for (p.words[e]) |*w| w.* = rng.int(i16);
                for (suh) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
                for (p.svh[e]) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
            }
            const t_ref = try p.rig.input(std.mem.sliceAsBytes(p.words[e]));
            const su_ref = try p.rig.input(std.mem.sliceAsBytes(suh));
            const sv_ref = try p.rig.input(std.mem.sliceAsBytes(p.svh[e]));
            p.matrices[e] = .{
                .trellis = view(t_ref, 0),
                .suh = view(su_ref, 0),
                .svh = view(sv_ref, 0),
                .k = shape.k,
                .n = shape.n,
                .width = width,
                .codebook = p.v.book,
            };
            descs[e] = try ex.descriptor(p.matrices[e]);
        }
        const descs_ref = try p.rig.input(std.mem.sliceAsBytes(&descs));
        p.experts = .{ .descriptors = view(descs_ref, 0), .count = num_experts, .k = shape.k, .n = shape.n };
        if (!ex.descriptorsAligned4(p.experts)) return error.UnalignedDescriptors;
        p.route_ids = try p.a.alloc(u32, shape.rows);
        for (p.route_ids, 0..) |*rid, r| rid.* = @intCast((r * 3 + 1) % num_experts);
        p.routes_ref = try p.rig.input(std.mem.sliceAsBytes(p.route_ids));
        const x = try p.a.alloc(u16, shape.rows * shape.k);
        defer p.a.free(x);
        // stress: all-ones states, scales 1, one input a block that rotates to 4096 in every lane
        if (fill == .stress) {
            @memset(x, 0);
            for (0..shape.rows) |r| for (0..shape.k / 128) |b| {
                x[r * shape.k + b * 128] = c.toBf16(46336);
            };
        } else {
            for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            if (fill == .nonfinite and shape.rows > 2) {
                x[shape.k + 3] = 0x7fc0;
                x[2 * shape.k + 5] = 0x7f80;
                x[2 * shape.k + 9] = 0xff80;
            }
        }
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));
        const out = shape.rows * shape.n * p.es();
        p.y = try p.rig.output(out);
        const sb = try ex.scratchBytes(shape.k, shape.n, shape.rows);
        p.scratch = try p.rig.scratch(sb);
        p.yb = try p.rig.scratch(out);
        p.scratch_b = try p.rig.scratch(sb);
        return true;
    }

    /// Routed indexed dispatch through tf_exl3_matmul_route32 via encodeIndexedRoute32.
    pub fn run(p: *Proj) !void {
        const s = p.shape;
        const pass = p.rig.begin();
        for (p.matrices) |m| ex.useMatrix(pass.e, m);
        try ex.encodeIndexedRoute32(&p.pipes, pass.e, p.experts, view(p.x, 0), view(p.y, 0), view(p.scratch, 0), .{
            .count = s.rows,
            .x_stride = s.k,
            .y_stride = s.n,
            .output = p.v.out,
            .routes = .{ .ids = view(p.routes_ref, 0), .repeat = 1 },
        });
        try p.rig.finish(pass);
    }

    /// Baseline tf_exl3_matmul_hoisted via encodeIndexed with the same Pipelines (proves no divert to route32).
    pub fn replaced(p: *Proj) ![]const u8 {
        const s = p.shape;
        const pass = p.rig.begin();
        for (p.matrices) |m| ex.useMatrix(pass.e, m);
        try ex.encodeIndexed(&p.pipes, pass.e, p.experts, view(p.x, 0), view(p.yb, 0), view(p.scratch_b, 0), .{
            .count = s.rows,
            .x_stride = s.k,
            .y_stride = s.n,
            .output = p.v.out,
            .routes = .{ .ids = view(p.routes_ref, 0), .repeat = 1 },
        });
        try p.rig.finish(pass);
        return p.rig.bytes(p.yb, s.rows * s.n * p.es());
    }

    /// Gate 1: matches tf_exl3_matmul_hoisted's bytes, with at least one non-finite output proving propagation.
    pub fn check(p: *Proj, _: g.Gate) !?[]const u8 {
        const got = try p.a.dupe(u8, try p.rig.outputBytes());
        defer p.a.free(got);
        const want = try p.replaced();
        const out = spec(p.v, p.name).out;
        if (std.mem.indexOfDiff(u8, got, want)) |at|
            return try std.fmt.bufPrint(&p.msg, "byte {d} of {d} differs from tf_exl3_matmul_hoisted's", .{ at, got.len });
        for (0..p.count()) |i| if (c.classOf(c.read(out, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&p.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn count(p: *Proj) usize {
        return p.shape.rows * p.shape.n;
    }

    /// Float64 outputs over the kernels' rotated fp16 rows; with `acc`, the K sums in that accumulator and order.
    fn outputs(p: *Proj, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const s = p.shape;
        _ = try p.replaced();
        const xs = std.mem.bytesAsSlice(f16, p.rig.bytes(p.scratch_b, s.rows * s.k * 2));
        for (&p.wq, p.words, p.matrices) |*wq, words, mat| {
            if (wq.len == 0) {
                wq.* = try p.a.alloc(f16, s.k * s.n);
                fmt.unpack(mat.width, p.v.book, words, s.k / 16, s.n / 16, wq.*);
            }
        }
        const t = try p.a.alloc(f64, s.k);
        defer p.a.free(t);
        const abs = try p.a.alloc(f64, s.rows * s.n);
        defer p.a.free(abs);
        for (0..s.rows) |r| {
            const wq = p.wq[p.route_ids[r]];
            for (0..s.n) |j| {
                var total: f64 = 0;
                for (t, 0..) |*e, q| {
                    e.* = @as(f64, xs[r * s.k + q]) * @as(f64, wq[q * s.n + j]);
                    total += @abs(e.*);
                }
                var sum: f64 = 0;
                if (acc) |ac| {
                    sum = contract.rows.sumIn(ac, order, t);
                } else {
                    for (t) |e| sum += e;
                }
                want[r * s.n + j] = sum;
                abs[r * s.n + j] = total;
            }
        }
        fmt.rotate(want, s.rows, s.n, 1);
        for (0..s.rows) |r| {
            const svh = p.svh[p.route_ids[r]];
            for (0..s.n) |j| {
                const sc: f64 = @as(f16, @bitCast(svh[j]));
                want[r * s.n + j] *= sc;
                if (mag) |mg| {
                    var block: f64 = 0;
                    for (j / 128 * 128..j / 128 * 128 + 128) |q| block += abs[r * s.n + q];
                    mg[r * s.n + j] = @abs(sc) * block / @sqrt(128.0);
                }
            }
        }
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        return p.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.outputs(out, null, acc, order);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .halves = 4, .book = .inst3 }, .name = base ++ "3inst 2-bit" },
        .{ .v = .{ .halves = 6, .book = .mul1 }, .name = base ++ "mul1 3-bit" },
        .{ .v = .{ .halves = 8, .book = .mcg, .out = .f32 }, .name = base ++ "mcg 4-bit fp32 out" },
        .{ .v = .{ .halves = 6, .book = .mul1, .out = .f32, .ctl = true }, .name = "inkling2 exl3 route32 control: the TwoSum error term dropped, posing as tf_exl3_matmul_hoisted" },
    };

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try s.a.create(Proj);
            errdefer s.a.destroy(p);
            p.* = try Proj.init(s.a, s.device, s.queue, entry.v, entry.name);
            errdefer p.deinit();
            try contract.register(s.a, &s.probes, s.kernels, p, p.kernel());
        }
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};

fn checkSerialRowRef(
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const ex.Pipelines,
    halves: u16,
    book: fmt.Codebook,
    out_kind: ex.Output,
    k: usize,
    n: usize,
    rows: usize,
    repeat: usize,
    seed: u64,
) !void {
    const t = std.testing;
    var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const width = fmt.Width{ .halves = halves };
    const word_count = (k / 16) * (n / 16) * width.tileWords();
    var words: [num_experts][]i16 = @splat(&.{});
    defer for (words) |w| a.free(w);
    const suh = try a.alloc(u16, k);
    defer a.free(suh);
    const svh = try a.alloc(u16, n);
    defer a.free(svh);
    var matrices: [num_experts]ex.Matrix = undefined;
    var descs: [num_experts]ex.ExpertDescriptor = undefined;
    for (0..num_experts) |e| {
        words[e] = try a.alloc(i16, word_count);
        for (words[e]) |*w| w.* = rng.int(i16);
        for (suh) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
        for (svh) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
        const t_ref = try rig.input(std.mem.sliceAsBytes(words[e]));
        const su_ref = try rig.input(std.mem.sliceAsBytes(suh));
        const sv_ref = try rig.input(std.mem.sliceAsBytes(svh));
        matrices[e] = .{
            .trellis = .{ .buffer = t_ref.buf, .offset = t_ref.off },
            .suh = .{ .buffer = su_ref.buf, .offset = su_ref.off },
            .svh = .{ .buffer = sv_ref.buf, .offset = sv_ref.off },
            .k = k,
            .n = n,
            .width = width,
            .codebook = book,
        };
        descs[e] = try ex.descriptor(matrices[e]);
    }
    const descs_ref = try rig.input(std.mem.sliceAsBytes(&descs));
    const experts: ex.Experts = .{ .descriptors = .{ .buffer = descs_ref.buf, .offset = descs_ref.off }, .count = num_experts, .k = k, .n = n };
    try t.expect(ex.descriptorsAligned4(experts));
    const route_ids = try a.alloc(u32, rows);
    defer a.free(route_ids);
    for (route_ids, 0..) |*rid, r| rid.* = @intCast((r * 3 + 1) % num_experts);
    const routes_ref = try rig.input(std.mem.sliceAsBytes(route_ids));
    const x_rows = rows / repeat;
    const x = try a.alloc(u16, x_rows * k);
    defer a.free(x);
    for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
    const x_ref = try rig.input(std.mem.sliceAsBytes(x));
    const elem_bytes: usize = if (out_kind == .f32) 4 else 2;
    const y_bytes = rows * n * elem_bytes;
    const y_r32 = try rig.output(y_bytes);
    const y_mat = try rig.scratch(y_bytes);
    const sb = try ex.scratchBytes(k, n, rows);
    const sc_r32 = try rig.scratch(sb);
    const sc_mat = try rig.scratch(sb);
    const r_cfg: ex.Rows = .{
        .count = rows,
        .x_stride = k,
        .y_stride = n,
        .output = out_kind,
        .routes = .{ .ids = .{ .buffer = routes_ref.buf, .offset = routes_ref.off }, .repeat = repeat },
    };
    {
        const pass = rig.begin();
        for (matrices) |m| ex.useMatrix(pass.e, m);
        try ex.encodeIndexedRoute32(pipes, pass.e, experts, .{ .buffer = x_ref.buf, .offset = x_ref.off }, .{ .buffer = y_r32.buf, .offset = y_r32.off }, .{ .buffer = sc_r32.buf, .offset = sc_r32.off }, r_cfg);
        try ex.encodeIndexed(pipes, pass.e, experts, .{ .buffer = x_ref.buf, .offset = x_ref.off }, .{ .buffer = y_mat.buf, .offset = y_mat.off }, .{ .buffer = sc_mat.buf, .offset = sc_mat.off }, r_cfg);
        try rig.finish(pass);
    }
    // route32 final outputs match tf_exl3_matmul_hoisted byte-for-byte.
    try t.expectEqualSlices(u8, rig.bytes(y_mat, y_bytes), rig.bytes(y_r32, y_bytes));

    // Check raw FP32 sums bit-exact against CPU serial row reference across rows spanning every expert.
    const sums_off = try ex.rotatedBytes(k, rows);
    const xs_bytes = rig.bytes(sc_r32, rows * k * 2);
    const sums_bytes = rig.bytes(.{ .buf = sc_r32.buf, .off = sc_r32.off + sums_off }, rows * n * 4);
    const x_row = try a.alloc(f16, k);
    defer a.free(x_row);
    const sums_want = try a.alloc(f32, n);
    defer a.free(sums_want);
    const check_rows = [_]usize{ 0, 1 % rows, rows / 2, rows - 1 };
    for (check_rows) |r| {
        const eid = route_ids[r];
        @memcpy(std.mem.sliceAsBytes(x_row), xs_bytes[r * k * 2 ..][0 .. k * 2]);
        ex.row_ref.dot(width, book, words[eid], n / 16, x_row, 0, sums_want);
        const row_off = r * n * 4;
        for (sums_want, 0..) |w, j| {
            const got_bits = std.mem.readInt(u32, sums_bytes[row_off + j * 4 ..][0..4], .little);
            try t.expectEqual(@as(u32, @bitCast(w)), got_bits);
        }
    }
}

test "inkling2 exl3 route32 contract: gates 1-4, serial row reference and TwoSum planted control" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    // 1. Gates 1-4 across halves {4, 6, 8}, codebooks {inst3, mul1, mcg}, bf16/f32, plus TwoSum planted control.
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var suite = Suite{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer suite.deinit();
    try suite.collect(null);
    var tally: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6b63, &tally);
    try std.testing.expectEqual(@as(usize, 0), tally.failed);
    try std.testing.expectEqual(@as(usize, 0), tally.missed);
    try std.testing.expectEqual(@as(usize, 3), tally.passed);
    try std.testing.expectEqual(@as(usize, 1), tally.caught);

    // 2. Direct bit-exact CPU serial row reference proof across Mini shapes, halves, codebooks, and top-k routing.
    var pipes = try ex.Pipelines.load(device);
    defer pipes.deinit();
    try std.testing.expect(pipes.route32 != null);
    const cases = [_]struct { halves: u16, book: fmt.Codebook, out: ex.Output, k: usize, n: usize, rows: usize, repeat: usize }{
        .{ .halves = 4, .book = .inst3, .out = .bf16, .k = 2304, .n = 1152, .rows = 1, .repeat = 1 },
        .{ .halves = 6, .book = .mul1, .out = .f32, .k = 2304, .n = 1152, .rows = 8, .repeat = 8 },
        .{ .halves = 8, .book = .mcg, .out = .bf16, .k = 1152, .n = 2304, .rows = 16, .repeat = 8 },
        .{ .halves = 6, .book = .mul1, .out = .bf16, .k = 1152, .n = 2304, .rows = 64, .repeat = 8 },
    };
    for (cases, 0..) |tc, idx| {
        try checkSerialRowRef(a, device, queue, &pipes, tc.halves, tc.book, tc.out, tc.k, tc.n, tc.rows, tc.repeat, 0x52333200 + idx);
    }
}
