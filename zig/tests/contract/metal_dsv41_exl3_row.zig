//! DeepSeek V4.1's one-row EXL3 projection under the contract: tf_exl3_matmul_hoisted's bits at the decode shapes.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const split_checks = @import("exl3_split_checks.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const fmt = ex.format;
const base = "dsv41 exl3 row tf_exl3_matmul_row ";

/// A registration: the matrix's width and codebook, the output, and whether it is the planted control.
pub const Variant = struct {
    halves: u16,
    book: fmt.Codebook,
    out: ex.Output = .bf16,
    ctl: bool = false,
    split: u32 = 0,
    cancel: bool = false,
    walk_ctl: bool = false,
    signs: bool = false,
    /// The replaced bytes are each row's own split-K launch, which a multi-row walk launch must equal.
    walk_rows: bool = false,
};

const why = "the K sums of decoded fp16 weights: no input makes them exact in fp32, so gate 4 proves fp16's miss (an overflow) alone";
const rule = "tf_exl3_matmul_hoisted's bytes on the same inputs: a NaN and both infinities in x reach the outputs as its do";
const kept = "low += (high - (next - part)) + (product - part);";

/// The K chain of compensated adds, then the output rotation's seven adds and its scales.
fn depth(s: c.Shape) usize {
    return s.k + 16;
}

fn sh(n: usize, k: usize) c.Shape {
    return .{ .rows = 1, .n = n, .k = k };
}

// wq_a, wkv, wq_b, a wo_a group, wo_b, the shared expert's w1/w3 and w2, ix_wq_b: one decode row each
const served = [_]c.Shape{ sh(1280, 5120), sh(512, 5120), sh(32768, 1280), sh(1024, 4096), sh(5120, 8192), sh(2304, 5120), sh(5120, 2304), sh(4096, 1280) };

pub fn spec(v: Variant, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = if (v.out == .f32) .f32 else .bf16,
        .replaces = if (v.split > 1) "tf_exl3_matmul_row (split disabled on identical inputs)" else "tf_exl3_matmul_hoisted (the same rows in one launch)",
        .nan = .{ .stated = rule },
        .tiles = .{ .{}, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } },
        .served = &served,
        .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = why },
    };
}

pub const Proj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: ex.Pipelines,
    shape: c.Shape = undefined,
    words: []i16 = &.{},
    svh: []u16 = &.{},
    wq: []f16 = &.{},
    m: ex.Matrix = undefined,
    x: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    scratch: rig_.Ref = undefined,
    yb: rig_.Ref = undefined,
    scratch_b: rig_.Ref = undefined,
    walk_saved: ?mtl.Pipeline = null,
    walk_mul1_saved: ?mtl.Pipeline = null,
    walk_rot_saved: ?mtl.Pipeline = null,
    walk_rot_mul1_saved: ?mtl.Pipeline = null,
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        var p: Proj = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = try ex.Pipelines.loadWith(device, .{ .split_k = if (v.split > 1) v.split else 0 }) };
        errdefer p.pipes.deinit();
        if (v.split > 1) try p.requireSplit();
        if (v.walk_ctl) {
            const kept_walk = "sums[nb + lane] = high + low;";
            if (std.mem.indexOf(u8, sources.core_exl3_walk, kept_walk) == null) return error.ControlNotPlanted;
            const text = try std.mem.replaceOwned(u8, a, sources.core_exl3_walk, kept_walk, "sums[nb + lane] = 0.0f;");
            defer a.free(text);
            {
                const planted_walk = try rig_.pipeline(device, text, "tf_exl3_matmul_row_walk");
                errdefer planted_walk.deinit();
                const planted_mul1 = try rig_.pipeline(device, text, "tf_exl3_matmul_row_walk_mul1");
                errdefer planted_mul1.deinit();
                const planted_rot = try rig_.pipeline(device, text, "tf_exl3_matmul_row_walk_rot");
                errdefer planted_rot.deinit();
                const planted_rot_mul1 = try rig_.pipeline(device, text, "tf_exl3_matmul_row_walk_rot_mul1");
                p.pipes.row_walk.?.deinit();
                p.pipes.row_walk = planted_walk;
                p.pipes.row_walk_mul1.?.deinit();
                p.pipes.row_walk_mul1 = planted_mul1;
                p.pipes.row_walk_rot.?.deinit();
                p.pipes.row_walk_rot = planted_rot;
                p.pipes.row_walk_rot_mul1.?.deinit();
                p.pipes.row_walk_rot_mul1 = planted_rot_mul1;
            }
        } else if (v.ctl and v.split > 1) {
            const start = std.mem.indexOf(u8, sources.core_exl3_projection, "void tf_exl3_matmul_row_reduce(") orelse return error.ControlNotPlanted;
            const assignment = "sums[nb + col] = high + low;";
            const at = std.mem.indexOfPos(u8, sources.core_exl3_projection, start, assignment) orelse return error.ControlNotPlanted;
            const text = try std.mem.concat(a, u8, &.{ sources.core_exl3_projection[0..at], "sums[nb + col] = 0.0f;", sources.core_exl3_projection[at + assignment.len ..] });
            defer a.free(text);
            const planted = try rig_.pipeline(device, text, "tf_exl3_matmul_row_reduce");
            p.pipes.row_reduce.?.deinit();
            p.pipes.row_reduce = planted;
            p.walk_saved = p.pipes.row_walk;
            p.walk_mul1_saved = p.pipes.row_walk_mul1;
            p.walk_rot_saved = p.pipes.row_walk_rot;
            p.walk_rot_mul1_saved = p.pipes.row_walk_rot_mul1;
            p.pipes.row_walk = null;
            p.pipes.row_walk_mul1 = null;
            p.pipes.row_walk_rot = null;
            p.pipes.row_walk_rot_mul1 = null;
        } else if (v.ctl) {
            const at = std.mem.indexOf(u8, sources.core_exl3_projection, kept) orelse return error.ControlNotPlanted;
            const text = try std.mem.concat(a, u8, &.{ sources.core_exl3_projection[0..at], sources.core_exl3_projection[at + kept.len ..] });
            defer a.free(text);
            const planted = try rig_.pipeline(device, text, "tf_exl3_matmul_row");
            p.pipes.row.?.deinit();
            p.pipes.row = planted;
        }
        return p;
    }

    fn requireSplit(p: *const Proj) !void {
        if (p.pipes.row == null or p.pipes.row_split == null or p.pipes.row_reduce == null or
            p.pipes.row_walk == null or p.pipes.row_walk_mul1 == null or
            p.pipes.row_walk_rot == null or p.pipes.row_walk_rot_mul1 == null or
            (p.v.book == .mul1 and p.pipes.row_split_mul1 == null)) return error.SplitPipelinesUnavailable;
    }

    pub fn deinit(p: *Proj) void {
        p.drop();
        if (p.walk_saved) |w| p.pipes.row_walk = w;
        if (p.walk_mul1_saved) |w| p.pipes.row_walk_mul1 = w;
        if (p.walk_rot_saved) |w| p.pipes.row_walk_rot = w;
        if (p.walk_rot_mul1_saved) |w| p.pipes.row_walk_rot_mul1 = w;
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Proj) void {
        if (p.v.split > 1) {
            if (p.pipes.split_partials) |part| part.deinit();
            p.pipes.split_partials = null;
            p.pipes.split_k = 0;
            p.pipes.split_n = 0;
        }
        p.a.free(p.words);
        p.a.free(p.svh);
        p.a.free(p.wq);
        p.words = &.{};
        p.svh = &.{};
        p.wq = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.ctl or p.v.walk_ctl) .shapes else null };
    }

    const vt = g.hooks(Proj);

    fn es(p: *const Proj) usize {
        return if (p.v.out == .f32) 4 else 2;
    }

    fn view(r: rig_.Ref, extra: usize) ex.View {
        return .{ .buffer = r.buf, .offset = r.off + extra };
    }

    /// Random words, fp16 scales and bf16 x in [-1, 1); non-finite: x[1][3] NaN, x[2][5] +Inf, x[2][9] -Inf.
    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k % 128 != 0 or shape.n % 128 != 0) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = fmt.Width{ .halves = p.v.halves };
        p.words = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
        const suh = try p.a.alloc(u16, shape.k);
        defer p.a.free(suh);
        p.svh = try p.a.alloc(u16, shape.n);
        const x = try p.a.alloc(u16, shape.rows * shape.k);
        defer p.a.free(x);
        // stress: all-ones states (one weight), scales 1, one input a block that rotates to 4096 in every lane
        if (fill == .stress) {
            @memset(p.words, -1);
            @memset(suh, 0x3c00);
            @memset(p.svh, 0x3c00);
            @memset(x, 0);
            for (0..shape.rows) |r| for (0..shape.k / 128) |b| {
                x[r * shape.k + b * 128] = c.toBf16(46336);
            };
        } else {
            for (p.words) |*w| w.* = rng.int(i16);
            for (suh) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
            for (p.svh) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
            for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            if (fill == .nonfinite and shape.rows > 2) {
                x[shape.k + 3] = 0x7fc0;
                x[2 * shape.k + 5] = 0x7f80;
                x[2 * shape.k + 9] = 0xff80;
            }
        }
        if (p.v.cancel and fill == .random) {
            @memset(p.words, -1);
            @memset(suh, 0x3c00);
            @memset(p.svh, 0x3c00);
            @memset(x, 0);
            for (0..shape.rows) |r| for (0..shape.k / 128) |b| {
                x[r * shape.k + b * 128] = c.toBf16(if (b % 2 == 0) 46336 else -46336);
            };
        }
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));
        const t = try p.rig.input(std.mem.sliceAsBytes(p.words));
        const su = try p.rig.input(std.mem.sliceAsBytes(suh));
        const sv = try p.rig.input(std.mem.sliceAsBytes(p.svh));
        p.m = .{ .trellis = view(t, 0), .suh = view(su, 0), .svh = view(sv, 0), .k = shape.k, .n = shape.n, .width = width, .codebook = p.v.book };
        p.m.suh_format = if (p.v.signs) .packed_signs else .f16;
        const out = shape.rows * shape.n * p.es();
        p.y = try p.rig.output(out);
        p.scratch = try p.rig.scratch(shape.rows * try ex.scratchBytes(shape.k, shape.n, 1));
        p.yb = try p.rig.scratch(out);
        p.scratch_b = try p.rig.scratch(try ex.scratchBytes(shape.k, shape.n, shape.rows));
        if (p.v.split > 1) {
            const bytes = try std.math.mul(usize, try std.math.mul(usize, p.v.split, shape.n), 8);
            p.pipes.split_partials = try p.rig.device.buffer(bytes, mtl.ResourceOptions.shared);
            p.pipes.split_n = @intCast(shape.n);
            p.pipes.split_k = p.v.split;
        }
        return true;
    }

    /// Each row its own one-row launch, as decode calls it.
    pub fn run(p: *Proj) !void {
        return p.oneRows(p.y);
    }

    /// Each row's own launch into `out`, its scratch a row's share of `scratch`.
    pub fn oneRows(p: *Proj, out: rig_.Ref) !void {
        const s = p.shape;
        const sb = try ex.scratchBytes(s.k, s.n, 1);
        const pass = p.rig.begin();
        for (0..s.rows) |r| try ex.encode(&p.pipes, pass.e, p.m, view(p.x, r * s.k * 2), view(out, r * s.n * p.es()), view(p.scratch, r * sb), .{ .count = 1, .x_stride = s.k, .y_stride = s.n, .output = p.v.out });
        try p.rig.finish(pass);
    }

    /// tf_exl3_matmul_hoisted (or its shared prefill at 32 rows and more) over every row in one launch.
    pub fn replaced(p: *Proj) ![]const u8 {
        const s = p.shape;
        var main = p.pipes;
        main.split_k = 0;
        const pass = p.rig.begin();
        if (p.v.split > 1) {
            for (0..s.rows) |r| try ex.encode(&main, pass.e, p.m, view(p.x, r * s.k * 2), view(p.yb, r * s.n * p.es()), view(p.scratch_b, r * s.k * 2), .{ .count = 1, .x_stride = s.k, .y_stride = s.n, .output = p.v.out });
        } else {
            main.row = null;
            main.rows = null;
            try ex.encode(&main, pass.e, p.m, view(p.x, 0), view(p.yb, 0), view(p.scratch_b, 0), .{ .count = s.rows, .x_stride = s.k, .y_stride = s.n, .output = p.v.out });
        }
        try p.rig.finish(pass);
        if (p.v.walk_rows) try p.oneRows(p.yb);
        return p.rig.bytes(p.yb, s.rows * s.n * p.es());
    }

    /// Gate 1: the replaced kernel's bytes, with some output non-finite to prove the planted values reach it.
    pub fn check(p: *Proj, _: g.Gate) !?[]const u8 {
        const got = try p.a.dupe(u8, try p.rig.outputBytes());
        defer p.a.free(got);
        const want = try p.replaced();
        const out = spec(p.v, p.name).out;
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&p.msg, "byte {d} of {d} differs from the default projection", .{ at, got.len });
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
        if (p.wq.len == 0) {
            p.wq = try p.a.alloc(f16, s.k * s.n);
            fmt.unpack(p.m.width, p.v.book, p.words, s.k / 16, s.n / 16, p.wq);
        }
        const t = try p.a.alloc(f64, s.k);
        defer p.a.free(t);
        const abs = try p.a.alloc(f64, s.rows * s.n);
        defer p.a.free(abs);
        for (0..s.rows) |r| for (0..s.n) |j| {
            var total: f64 = 0;
            for (t, 0..) |*e, q| {
                e.* = @as(f64, xs[r * s.k + q]) * @as(f64, p.wq[q * s.n + j]);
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
        };
        fmt.rotate(want, s.rows, s.n, 1);
        for (0..s.rows) |r| for (0..s.n) |j| {
            const sc: f64 = @as(f16, @bitCast(p.svh[j]));
            want[r * s.n + j] *= sc;
            if (mag) |mg| {
                var block: f64 = 0;
                for (j / 128 * 128..j / 128 * 128 + 128) |q| block += abs[r * s.n + q];
                mg[r * s.n + j] = @abs(sc) * block / @sqrt(128.0);
            }
        };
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
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .halves = 4, .book = .mcg }, .name = base ++ "mcg 2-bit" },
        .{ .v = .{ .halves = 5, .book = .mul1 }, .name = base ++ "mul1 2.5-bit" },
        .{ .v = .{ .halves = 8, .book = .mul1, .out = .f32 }, .name = base ++ "mul1 4-bit fp32 out" },
        .{ .v = .{ .halves = 12, .book = .inst3 }, .name = base ++ "3inst 6-bit" },
        .{ .v = .{ .halves = 16, .book = .mcg }, .name = base ++ "mcg 8-bit" },
        .{ .v = .{ .halves = 6, .book = .mul1, .ctl = true }, .name = "dsv41 exl3 row control: the TwoSum error term dropped, posing as tf_exl3_matmul_hoisted" },
        .{ .v = .{ .halves = 6, .book = .mcg, .out = .f32, .split = 2 }, .name = base ++ "split 2 mcg fp32" },
        .{ .v = .{ .halves = 6, .book = .mcg, .out = .f32, .split = 3 }, .name = base ++ "split 3 mcg fp32" },
        .{ .v = .{ .halves = 6, .book = .mcg, .out = .f32, .split = 16 }, .name = base ++ "split 16 mcg fp32" },
        .{ .v = .{ .halves = 6, .book = .mcg, .out = .f32, .split = 32 }, .name = base ++ "split 32 mcg fp32" },
        .{ .v = .{ .halves = 6, .book = .mul1, .out = .f32, .split = 2 }, .name = base ++ "split 2 mul1 fp32" },
        .{ .v = .{ .halves = 6, .book = .mul1, .out = .f32, .split = 3 }, .name = base ++ "split 3 mul1 fp32" },
        .{ .v = .{ .halves = 6, .book = .mul1, .out = .f32, .split = 16 }, .name = base ++ "split 16 mul1 fp32" },
        .{ .v = .{ .halves = 6, .book = .mul1, .out = .f32, .split = 32 }, .name = base ++ "split 32 mul1 fp32" },
        .{ .v = .{ .halves = 6, .book = .mul1, .out = .f32, .split = 24 }, .name = base ++ "split 24 mul1 fp32" },
        .{ .v = .{ .halves = 6, .book = .mcg, .split = 7 }, .name = base ++ "split 7 mcg uneven bf16" },
        .{ .v = .{ .halves = 3, .book = .mul1, .split = 3 }, .name = base ++ "split 3 mul1 h3 bf16" },
        .{ .v = .{ .halves = 4, .book = .mcg, .split = 3 }, .name = base ++ "split 3 mcg h4 bf16" },
        .{ .v = .{ .halves = 5, .book = .mul1, .split = 3 }, .name = base ++ "split 3 mul1 h5 bf16" },
        .{ .v = .{ .halves = 8, .book = .mcg, .split = 3 }, .name = base ++ "split 3 mcg h8 bf16" },
        .{ .v = .{ .halves = 8, .book = .mul1, .split = 3 }, .name = base ++ "split 3 mul1 h8 bf16" },
        .{ .v = .{ .halves = 10, .book = .mcg, .split = 3 }, .name = base ++ "split 3 mcg h10 bf16" },
        .{ .v = .{ .halves = 10, .book = .mul1, .split = 3 }, .name = base ++ "split 3 mul1 h10 bf16" },
        .{ .v = .{ .halves = 12, .book = .mcg, .split = 3 }, .name = base ++ "split 3 mcg h12 bf16" },
        .{ .v = .{ .halves = 12, .book = .mul1, .split = 3 }, .name = base ++ "split 3 mul1 h12 bf16" },
        .{ .v = .{ .halves = 12, .book = .inst3, .split = 3 }, .name = base ++ "split 3 inst3 h12 bf16" },
        .{ .v = .{ .halves = 16, .book = .mcg, .split = 3 }, .name = base ++ "split 3 mcg h16 bf16" },
        .{ .v = .{ .halves = 16, .book = .mul1, .split = 3 }, .name = base ++ "split 3 mul1 h16 bf16" },
        .{ .v = .{ .halves = 6, .book = .mul1, .out = .f32, .split = 3, .cancel = true }, .name = base ++ "split 3 cancellation" },
        .{ .v = .{ .halves = 6, .book = .mcg, .out = .f32, .split = 3, .ctl = true }, .name = base ++ "split control: reducer writes zero" },
        .{ .v = .{ .halves = 6, .book = .mcg, .out = .f32, .split = 3, .walk_ctl = true }, .name = base ++ "split control: general walk reducer writes zero" },
        .{ .v = .{ .halves = 6, .book = .mul1, .out = .f32, .split = 3, .walk_ctl = true }, .name = base ++ "split control: mul1 walk reducer writes zero" },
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

test "dsv41 exl3 suite: a failed allocation at each step of create, both lists' growth included, frees all it took" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        const a = failing.allocator();
        var kernels: std.ArrayList(g.Kernel) = .empty;
        defer kernels.deinit(a);
        // two probes, so the second's failures unwind a registered first
        const s = Suite.create(a, device, queue, &kernels, base ++ "mcg") catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer s.destroy();
        try std.testing.expectEqual(@as(usize, 2), s.probes.items.len);
        // the suite, the first probe and both lists' growth failed once before this run
        try std.testing.expect(fail_index >= 4);
        break;
    }
}

// Split counts include empty slices and uneven K-block partitions at the served shapes.
test "dsv41 exl3 suite: split-K output bits equal the default at every served shape and boundary" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    var worst_split: f64 = 0;
    var worst_default: f64 = 0;
    var ran: usize = 0;
    const counts = [_]u32{ 0, 1, 2, 3, 7, 16, 24, 32 };
    for ([_]fmt.Codebook{ .mcg, .mul1 }) |book| {
        var p = try Proj.init(a, device, queue, .{ .halves = 6, .book = book, .out = .f32, .split = 16 }, base ++ "exact split");
        defer p.deinit();
        try p.requireSplit();
        for (served) |shape| {
            try std.testing.expect(try p.prepare(shape, .random, 0x5eed));
            const len = shape.rows * shape.n;
            const want = try a.alloc(f64, len);
            defer a.free(want);
            const mag = try a.alloc(f64, len);
            defer a.free(mag);
            try p.reference(want, mag);
            const default = try a.dupe(u8, try p.replaced());
            defer a.free(default);
            for (counts) |count| {
                const part = try device.buffer(@as(usize, count) * shape.n * 8 + 8, mtl.ResourceOptions.shared);
                defer part.deinit();
                const attached = split_checks.Attachment(ex.Pipelines).init(&p.pipes, part, @intCast(shape.n), count);
                defer attached.deinit();
                try p.run();
                const got = p.rig.bytes(p.y, len * p.es());
                try split_checks.requireExact(default, got);
                for (0..len) |i| {
                    const actual: f32 = @bitCast(std.mem.readInt(u32, got[4 * i ..][0..4], .little));
                    const ref: f32 = @bitCast(std.mem.readInt(u32, default[4 * i ..][0..4], .little));
                    try std.testing.expect(std.math.isFinite(actual));
                    try std.testing.expect(std.math.isFinite(ref));
                    worst_split = @max(worst_split, @abs(@as(f64, actual) - want[i]));
                    worst_default = @max(worst_default, @abs(@as(f64, ref) - want[i]));
                }
                ran += 1;
            }
        }
    }
    try std.testing.expectEqual(served.len * 2 * counts.len, ran);
    std.debug.print("EXL3 split: {d} runs, zero differing output bits; FP64 worst split={e}, default={e}\n", .{ ran, worst_split, worst_default });
}

fn forceEarlyError(p: *Proj) !void {
    const part = try p.rig.device.buffer(3 * p.shape.n * 8, mtl.ResourceOptions.shared);
    defer part.deinit();
    const attached = split_checks.Attachment(ex.Pipelines).init(&p.pipes, part, @intCast(p.shape.n), 3);
    defer attached.deinit();
    try p.run();
    return error.ForcedEarlyError;
}

test "dsv41 exl3 suite: an early error restores borrowed split scratch before projection cleanup" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try Proj.init(std.testing.allocator, device, queue, .{ .halves = 6, .book = .mul1, .split = 16 }, base ++ "early error");
    defer p.deinit();
    try p.requireSplit();
    try std.testing.expect(try p.prepare(sh(128, 384), .random, 7));
    const saved_k = p.pipes.split_k;
    const saved_n = p.pipes.split_n;
    const saved_part = p.pipes.split_partials;
    try std.testing.expectError(error.ForcedEarlyError, forceEarlyError(&p));
    try std.testing.expectEqual(saved_k, p.pipes.split_k);
    try std.testing.expect(saved_part != null and p.pipes.split_partials != null);
    try std.testing.expectEqual(saved_part.?.id, p.pipes.split_partials.?.id);
    try std.testing.expectEqual(saved_n, p.pipes.split_n);
    try p.run();
}

test "dsv41 exl3 suite: pipelines loaded without a split count keep the row path untouched" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const a = std.testing.allocator;
    const q = try device.queue();
    defer q.deinit();
    var p = try Proj.init(a, device, q, .{ .halves = 6, .book = .mul1 }, base ++ "dflt");
    defer p.deinit();
    // Pipelines.load never reads the environment; the switch is applied by the caller.
    try std.testing.expectEqual(@as(u32, 0), p.pipes.split_k);
    try std.testing.expect(p.pipes.split_partials == null);
    try std.testing.expectEqual(@as(u32, 0), p.pipes.split_n);
    try std.testing.expect(p.pipes.row_walk == null and p.pipes.row_walk_mul1 == null and
        p.pipes.row_walk_rot == null and p.pipes.row_walk_rot_mul1 == null);
}

test "dsv41 exl3 suite: no walk pipelines are created unless split-K is above 1" {
    const device = try mtl.Device.init();
    defer device.deinit();
    for ([_]u32{ 0, 1 }) |k| {
        var p = try ex.Pipelines.loadWith(device, .{ .split_k = k });
        defer p.deinit();
        try std.testing.expectEqual(@as(u32, 0), p.split_k);
        try std.testing.expect(p.row_walk == null and p.row_walk_mul1 == null and
            p.row_walk_rot == null and p.row_walk_rot_mul1 == null);
        try std.testing.expect(p.split_partials == null);
    }
    var on = try ex.Pipelines.loadWith(device, .{ .split_k = 16 });
    defer on.deinit();
    try std.testing.expectEqual(@as(u32, 16), on.split_k);
    try std.testing.expect(on.row_walk != null and on.row_walk_mul1 != null and
        on.row_walk_rot != null and on.row_walk_rot_mul1 != null);
    var off = try ex.Pipelines.load(device);
    defer off.deinit();
    try std.testing.expect(off.row_walk == null and off.row_walk_mul1 == null and
        off.row_walk_rot == null and off.row_walk_rot_mul1 == null);
}

test "dsv41 exl3 suite: observed walk and two-pass pairs cover both kernels slice counts and outputs" {
    try @import("exl3_walk_pairs.zig").paired(Proj);
}

test "dsv41 exl3 suite: a walk launch of 2 to 16 rows gives each row its own launch's bytes" {
    try @import("exl3_walk_rows_pairs.zig").paired(Proj);
}

test "dsv41 exl3 suite: the vocab head runs one-pass without split partials" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    var p = try Proj.init(a, device, queue, .{ .halves = 6, .book = .mul1, .out = .f32, .split = 16 }, base ++ "wide head");
    defer p.deinit();
    try p.requireSplit();
    const shape = sh(129280, 5120);
    try std.testing.expect(try p.prepare(shape, .random, 0xead));
    if (p.pipes.split_partials) |part| {
        part.deinit();
        p.pipes.split_partials = null;
    }
    p.pipes.split_n = 0;
    // A sentinel partials buffer: the one-pass walk must not write it, the two-pass arm would.
    const bytes = 16 * shape.n * 8;
    const part = try device.buffer(bytes, mtl.ResourceOptions.shared);
    defer part.deinit();
    @memset(part.contents()[0..bytes], 0xa5);
    const attached = split_checks.Attachment(ex.Pipelines).init(&p.pipes, part, @intCast(shape.n), 16);
    defer attached.deinit();
    const want = try p.replaced();
    try p.run();
    try split_checks.requireExact(want, p.rig.bytes(p.y, shape.rows * shape.n * p.es()));
    for (part.contents()[0..bytes]) |v| try std.testing.expectEqual(@as(u8, 0xa5), v);
    // Planting the walk reducer's store must change the output, proving the fused walk arm ran.
    const kept_walk = "sums[nb + lane] = high + low;";
    if (std.mem.indexOf(u8, sources.core_exl3_walk, kept_walk) == null) return error.ControlNotPlanted;
    const text = try std.mem.replaceOwned(u8, a, sources.core_exl3_walk, kept_walk, "sums[nb + lane] = 0.0f;");
    defer a.free(text);
    const planted = try rig_.pipeline(device, text, "tf_exl3_matmul_row_walk_rot_mul1");
    const orig = p.pipes.row_walk_rot_mul1;
    p.pipes.row_walk_rot_mul1 = planted;
    defer {
        p.pipes.row_walk_rot_mul1 = orig;
        planted.deinit();
    }
    try p.run();
    try std.testing.expect(std.mem.indexOfDiff(u8, p.rig.bytes(p.y, shape.rows * shape.n * p.es()), want) != null);
}
