//! GLM's wide-expert fact down on host arrays: its spec, stress inputs, float64 reference and the kernel's fp32 fold.
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;

/// The 64-pair tile's down at GLM-5.3-Flash's 4,096 dims, 512 and 1,024 wide, at 16 to 32 token rows.
pub const served = blk: {
    var out: [8]c.Shape = undefined;
    var at: usize = 0;
    for (.{ 512, 1024 }) |k| for (.{ 16, 17, 24, 32 }) |r| {
        out[at] = .{ .rows = r, .n = 4096, .k = k };
        at += 1;
    };
    break :blk out;
};

fn depth(shape: c.Shape) usize {
    return shape.k / 16 + 1;
}

pub fn spec(name: []const u8, shapes: []const c.Shape) c.Spec {
    return .{ .name = name, .accum = .f32, .depth = depth, .ops = 1, .out = .f32, .replaces = "GLM factored down waves", .nan = .{ .stated = "Exact original GLM down bytes including NaN/Inf payloads and untouched skipped slots" }, .served = shapes };
}

/// The rows a stress call runs: 17, the fewest GLM's dispatch sends to the wide tile (more than 16).
pub fn stressRows(asked: usize) usize {
    return @max(asked, 17);
}

/// One expert's down matrix and its routed pairs' inputs as the kernel reads them; pair p reads x row p / 2.
pub const Fold = struct {
    x: []const u16, // bf16, k wide
    codes: []const u8, // [n][k/2] e2m1, low nibble first
    scales: []const u8, // [n][k/16] e4m3
    global: f32,
    n: usize,
    k: usize,
    pairs: usize,
    reversed: ?usize = null, // a control: this 64-input tile's four partials folded last first

    fn term(f: Fold, p: usize, j: usize, i: usize) f64 {
        const b = f.codes[j * f.k / 2 + i / 2];
        return @as(f64, c.fromBf16(f.x[(p / 2) * f.k + i])) * core.quant.nvfp4.e2m1(if (i % 2 == 0) b & 0xf else b >> 4);
    }

    fn scale(f: Fold, j: usize, block: usize) f64 {
        return core.quant.fp8.e4m3(f.scales[j * f.k / 16 + block]);
    }

    /// Exact sums: the global scale times each 16-input block's scale times its products' sum.
    pub fn reference(f: Fold, want: []f64, mag: []f64) void {
        for (0..f.pairs) |p| for (0..f.n) |j| {
            var sum: f64 = 0;
            var abs: f64 = 0;
            for (0..f.k / 16) |b| {
                var s: f64 = 0;
                var m: f64 = 0;
                for (b * 16..b * 16 + 16) |i| {
                    s += f.term(p, j, i);
                    m += @abs(f.term(p, j, i));
                }
                sum += s * f.scale(j, b);
                abs += m * @abs(f.scale(j, b));
            }
            want[p * f.n + j] = sum * f.global;
            mag[p * f.n + j] = abs * @abs(f.global);
        };
    }

    /// The kernel's fold: each 16-input block summed from zero in `order`, fma by its scale in K order, then * global.
    pub fn simulate(f: Fold, acc: c.Accum, order: g.Order, out: []f64) void {
        for (0..f.pairs) |p| for (0..f.n) |j| {
            var a: f64 = 0;
            for (0..f.k / 64) |tile| for (0..4) |q| {
                const b = tile * 4 + (if (f.reversed == tile) 3 - q else q);
                var terms: [16]f64 = undefined;
                for (&terms, 0..) |*v, i| v.* = f.term(p, j, b * 16 + i);
                a = fma(acc, rows.sumIn(acc, order, &terms), f.scale(j, b), a);
            };
            out[p * f.n + j] = round(acc, a * f.global);
        };
    }
};

/// a * b + s rounded once to `acc`, as fmaf does in fp32.
fn fma(acc: c.Accum, a: f64, b: f64, s: f64) f64 {
    return switch (acc) {
        .f32 => @mulAdd(f32, @floatCast(a), @floatCast(b), @floatCast(s)),
        .f16 => @mulAdd(f16, @floatCast(a), @floatCast(b), @floatCast(s)),
        else => round(acc, a * b + s),
    };
}

fn round(acc: c.Accum, v: f64) f64 {
    return switch (acc) {
        .f32 => @as(f32, @floatCast(v)),
        .f16 => @as(f16, @floatCast(v)),
        .bf16 => c.fromBf16(c.toBf16(@floatCast(v))),
        .f64, .none => v,
    };
}

fn put(codes: []u8, i: usize, v: u8) void {
    const b = &codes[i / 2];
    b.* = if (i % 2 == 0) (b.* & 0xf0) | v else (b.* & 0x0f) | v << 4;
}

/// Stress inputs: tile 0's partials -2^24, 2^24, 1, 0 (exact only folded in order), then mirrored integer halves.
pub fn stress(x: []u16, codes: []u8, scales: []u8, n: usize, k: usize, rng: std.Random) void {
    std.debug.assert(k % 64 == 0 and k > 64 and x.len % k == 0 and codes.len == n * k / 2 and scales.len == n * k / 16);
    @memset(scales, 0x38);
    @memset(codes, 0);
    // mirrored halves: exact in fp32 in any order, past fp16's range and bf16's precision; outputs 1 + 4 or 6
    const h = (k - 64) / 2;
    for (0..x.len / k) |r| {
        const row = x[r * k ..][0..k];
        @memset(row[0..64], c.toBf16(1));
        row[0] = c.toBf16(0x1p22);
        row[16] = c.toBf16(0x1p22);
        for (0..h) |i| {
            const v: f32 = @floatFromInt(128 + rng.uintLessThan(u32, 128));
            row[64 + i] = c.toBf16(v);
            row[64 + h + i] = c.toBf16(if (i == 0) v - 1 else v);
        }
    }
    for (0..n) |j| {
        const col = codes[j * k / 2 ..][0 .. k / 2];
        put(col, 0, 0xe); // -4: x 2^22 times -4 is -2^24
        put(col, 16, 0x6); // 4
        put(col, 32, 0x2); // 1, on x 1
        for (0..h) |i| {
            const v: u8 = if (rng.boolean()) 6 else 7; // e2m1 4 and 6
            put(col, 64 + i, v);
            put(col, 64 + h + i, v | 8);
        }
    }
}

const t = std.testing;

/// Host copies for a stress call at `shape`, every pair routed.
const Inputs = struct {
    x: []u16,
    codes: []u8,
    scales: []u8,
    fn init(a: std.mem.Allocator, shape: c.Shape, seed: u64) !Inputs {
        var prng = std.Random.DefaultPrng.init(seed);
        const in: Inputs = .{ .x = try a.alloc(u16, stressRows(shape.rows) * shape.k), .codes = try a.alloc(u8, shape.n * shape.k / 2), .scales = try a.alloc(u8, shape.n * shape.k / 16) };
        stress(in.x, in.codes, in.scales, shape.n, shape.k, prng.random());
        return in;
    }
    fn deinit(in: Inputs, a: std.mem.Allocator) void {
        a.free(in.x);
        a.free(in.codes);
        a.free(in.scales);
    }
    fn fold(in: Inputs, shape: c.Shape) Fold {
        return .{ .x = in.x, .codes = in.codes, .scales = in.scales, .global = 1, .n = shape.n, .k = shape.k, .pairs = 2 * stressRows(shape.rows) };
    }
};

/// A stand-in device for gate 4: its run folds as the kernel does, or with `device_reversed`'s tile last first.
const Stand = struct {
    rig: Rig = .{},
    a: std.mem.Allocator,
    shape: c.Shape = undefined,
    in: ?Inputs = null,
    sim_reversed: ?usize = null,
    device_reversed: ?usize = null,
    const vt = g.hooks(Stand);
    const Rig = struct {
        out: []u8 = &.{},
        pub fn outputBytes(r: *Rig) ![]const u8 {
            return r.out;
        }
        pub fn inputBytes(_: *Rig) ![]const u8 {
            return &.{};
        }
        pub fn intact(_: *Rig) !bool {
            return true;
        }
        pub fn overlap(_: *Rig) bool {
            return false;
        }
    };
    fn deinit(s: *Stand) void {
        s.free();
    }
    fn free(s: *Stand) void {
        if (s.in) |in| in.deinit(s.a);
        s.in = null;
        s.a.free(s.rig.out);
        s.rig.out = &.{};
    }
    pub fn prepare(s: *Stand, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        s.free();
        s.shape = shape;
        s.in = try Inputs.init(s.a, shape, seed);
        s.rig.out = try s.a.alloc(u8, s.count() * 4);
        return true;
    }
    pub fn count(s: *Stand) usize {
        return 2 * stressRows(s.shape.rows) * s.shape.n;
    }
    pub fn run(s: *Stand) !void {
        var f = s.in.?.fold(s.shape);
        f.reversed = s.device_reversed;
        for (0..f.pairs) |p| for (0..f.n) |j| {
            var acc: f32 = 0;
            for (0..f.k / 64) |tile| for (0..4) |q| {
                const b = tile * 4 + (if (f.reversed == tile) 3 - q else q);
                var block: f32 = 0;
                for (b * 16..b * 16 + 16) |i| block += @floatCast(f.term(p, j, i));
                acc = @mulAdd(f32, block, @floatCast(f.scale(j, b)), acc);
            };
            std.mem.writeInt(u32, s.rig.out[(p * f.n + j) * 4 ..][0..4], @bitCast(acc * f.global), .little);
        };
    }
    pub fn reference(s: *Stand, want: []f64, mag: []f64) !void {
        s.in.?.fold(s.shape).reference(want, mag);
    }
    pub fn simulate(s: *Stand, acc: c.Accum, order: g.Order, out: []f64) !void {
        var f = s.in.?.fold(s.shape);
        f.reversed = s.sim_reversed;
        f.simulate(acc, order, out);
    }
};

fn gate4(sim_reversed: ?usize, device_reversed: ?usize) !g.Verdict {
    const small = [_]c.Shape{.{ .rows = 16, .n = 32, .k = 512 }};
    var s: Stand = .{ .a = t.allocator, .sim_reversed = sim_reversed, .device_reversed = device_reversed };
    defer s.deinit();
    const quiet = g.quiet;
    g.quiet = true;
    defer g.quiet = quiet;
    return g.sums(t.allocator, .{ .spec = spec("glm wide sums stand-in", &small), .ctx = &s, .vt = &Stand.vt }, 0x5eed);
}

test "GLM wide sums: stress outputs are 1 plus 4 or 6, exact in fp32 in every order, past fp16 and bf16" {
    for ([_]usize{ 512, 1024 }) |k| {
        const shape: c.Shape = .{ .rows = 4, .n = 32, .k = k };
        const in = try Inputs.init(t.allocator, shape, k);
        defer in.deinit(t.allocator);
        const f = in.fold(shape);
        const n = f.pairs * f.n;
        const buf = try t.allocator.alloc(f64, 3 * n);
        defer t.allocator.free(buf);
        f.reference(buf[0..n], buf[n .. 2 * n]);
        for (buf[0..n]) |w| try t.expect(w == 5 or w == 7);
        for ([_]g.Order{ .sequential, .pairwise, .strided }) |o| {
            f.simulate(.f32, o, buf[2 * n ..]);
            try t.expectEqualSlices(f64, buf[0..n], buf[2 * n ..]);
            for ([_]c.Accum{ .f16, .bf16 }) |acc| {
                f.simulate(acc, o, buf[2 * n ..]);
                var worst: f64 = 0;
                for (buf[2 * n ..], buf[0..n]) |got, w| worst = @max(worst, if (std.math.isFinite(got)) @abs(got - w) else std.math.inf(f64));
                try t.expect(worst >= 1);
            }
        }
    }
}

test "GLM wide sums: gate 4 passes the kernel's fold and is red for a tile's partials reversed, simulated or run" {
    try t.expectEqual(g.Verdict.pass, try gate4(null, null));
    try t.expectEqual(g.Verdict.fail, try gate4(0, null)); // the control: the simulation folds tile 0 last first
    try t.expectEqual(g.Verdict.fail, try gate4(null, 0)); // a kernel folding out of K order fails at its output
}
