//! The megakernel's shader text on 32 host lanes against its 0-ULP contract, and its pipeline bank on a recorder.
const std = @import("std");
const bf = @import("bf16_round");
const contract = @import("contract.zig");
const faults = @import("faults.zig");
const pipeline = @import("pipeline.zig");
const plan = @import("variant.zig");
const Variant = plan.Variant;
const Shape = plan.Shape;
const t = std.testing;

const bindings = std.enums.values(plan.Binding);
const Buffers = [bindings.len]?*const anyopaque;

/// The shader as C++, from the build module: version 0 as written, version i + 1 with fault i planted.
extern fn tf_fluid_mega_run(v: c_uint, c: *const [8]u32, b: *const Buffers, columns: c_uint, tiles: c_uint) c_int;
extern fn tf_fluid_mega_swiglu(version: c_uint, gate_sum: c_uint, up_sum: c_uint) c_uint;
extern fn tf_fluid_mega_silu(gate: c_uint) c_uint;
/// The bf16 bits a store of this fp32 sum writes.
extern fn tf_fluid_mega_round(sum: c_uint) c_uint;
/// Bit i is set when the shader's own function-constant gate keeps buffer i for these constants.
extern fn tf_fluid_mega_bound(c: *const [8]u32) c_uint;

const guard: u16 = 0xa5a5;
/// One and a quarter 512-element blocks, two column tiles, and a row more than the largest row tile.
const shape: Shape = .{ .k = 640, .n = 8, .rows = 5 };

fn shapeOf(v: Variant) Shape {
    var s = shape;
    if (v.moe == .mixture) s.slots = 2;
    return s;
}

/// One dispatch on the host lanes, with a tile of guard rows after `y`. A buffer the variant leaves out is null.
fn run(version: usize, v: Variant, s: Shape, in: contract.Inputs) ![]u16 {
    const y = try t.allocator.alloc(u16, @as(usize, s.rows + 4) * s.n);
    errdefer t.allocator.free(y);
    @memset(y, guard);
    var buffers: Buffers = @splat(null);
    for (bindings) |b| if (v.binds(b)) {
        const data: ?*const anyopaque = switch (b) {
            .x => in.x.ptr,
            .y => y.ptr,
            .shape => &s,
            .gate_words => in.gate.words.ptr,
            .gate_scales => in.gate.scales.ptr,
            .gate_biases => in.gate.biases.ptr,
            .up_words => in.up.words.ptr,
            .up_scales => in.up.scales.ptr,
            .up_biases => in.up.biases.ptr,
            .gain => in.gain.ptr,
            .residual => in.residual.ptr,
            .routes => in.routes.ptr,
            .taps => in.taps.ptr,
            .previous => in.previous.ptr,
        };
        buffers[@backingInt(b)] = data;
    };
    const grid = s.grid(v);
    const words = v.constants();
    try t.expectEqual(@as(c_int, 0), tf_fluid_mega_run(@intCast(version), &words, &buffers, grid[0], grid[1]));
    return y;
}

/// Whether a run holds exactly `want` and left its guard rows alone.
fn same(want: []const u16, got: []const u16) bool {
    return std.mem.eql(u16, want, got[0..want.len]) and std.mem.allEqual(u16, got[want.len..], guard);
}

fn expectContract(v: Variant, want: []const u16, got: []const u16, n: usize) !void {
    var buf: [128]u8 = undefined;
    if (contract.firstMismatch(want, got[0..want.len], n)) |m| {
        const text = "{s} row {d} column {d}: want {x}, got {x}\n";
        std.debug.print(text, .{ v.label(&buf), m.row, m.col, m.want, m.got });
        return error.NotBitExact;
    }
    try t.expect(same(want, got));
}

test "megakernel: the shader's constants, buffers and gates are the bank's" {
    for (plan.constant_names, 0..) |name, index| {
        var buf: [96]u8 = undefined;
        const text = "\nconstant uint {s} [[function_constant({d})]];\n";
        const line = try std.fmt.bufPrint(&buf, text, .{ name, index });
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, pipeline.source, line));
    }
    try t.expectEqual(plan.constant_names.len, std.mem.count(u8, pipeline.source, "[[function_constant("));
    try t.expectEqual(bindings.len, std.mem.count(u8, pipeline.source, "[[buffer("));
    const head = "[[kernel]] void " ++ pipeline.entry ++ "(";
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, pipeline.source, head));
    const all = try plan.all(t.allocator);
    defer t.allocator.free(all);
    for (all) |v| {
        const words = v.constants();
        var want: c_uint = 0;
        for (bindings) |b| {
            if (v.binds(b)) want |= @as(c_uint, 1) << @intCast(@backingInt(b));
        }
        try t.expectEqual(want, tf_fluid_mega_bound(&words));
    }
}

test "megakernel: every variant equals the unfused graph bit for bit, whatever its row tile" {
    const all = try plan.all(t.allocator);
    defer t.allocator.free(all);
    var ran: usize = 0;
    for (all) |base| {
        if (base.rows != 1) continue;
        const s = shapeOf(base);
        var fixture = try contract.Fixture.init(t.allocator, ran, base, s);
        defer fixture.deinit();
        const want = try contract.unfused(t.allocator, base, s, fixture.in);
        defer t.allocator.free(want.y);
        // with no subnormal step, a GPU that flushes them has nothing to round differently
        try t.expectEqual(@as(usize, 0), want.subnormals);
        for ([_]u32{ 1, 2, 4 }) |rows| {
            var v = base;
            v.rows = rows;
            v.check() catch continue;
            const got = try run(0, v, s, fixture.in);
            defer t.allocator.free(got);
            try expectContract(v, want.y, got, s.n);
            ran += 1;
        }
    }
    try t.expectEqual(all.len, ran);
}

/// Where a row of zeros holds 2^24, 1, -2^24 and 1, and the sum only the contract's order makes of them.
const orders = [_]struct { [4]usize, u16 }{
    .{ .{ 0, 16, 32, 48 }, 0x3f80 }, // lanes 1 apart meet before lanes 2 apart, and so on up the tree
    .{ .{ 0, 32, 64, 96 }, 0x3f80 },
    .{ .{ 0, 64, 128, 192 }, 0x3f80 },
    .{ .{ 0, 128, 256, 384 }, 0x3f80 },
    .{ .{ 0, 5, 15, 10 }, 0 }, // a lane adds its 16 elements in turn
    .{ .{ 0, 15, 17, 16 }, 0x3f80 }, // element 16 is the next lane's
    .{ .{ 0, 512, 514, 513 }, 0 }, // element 512 is the first lane's again
};

/// Whether the contract and a version of the shader both sum the rows of `orders` in that order.
fn ordered(version: usize, rows: u32) !bool {
    const v: Variant = .{ .quant = .bf16, .group = 0, .rows = rows };
    const s: Shape = .{ .k = 1024, .n = 4, .rows = orders.len };
    var x: [orders.len * s.k]u16 = @splat(0);
    var sums: [orders.len * s.n]u16 = undefined;
    for (orders, 0..) |order, r| {
        for (order[0], [_]u16{ 0x4b80, 0x3f80, 0xcb80, 0x3f80 }) |at, h| x[r * s.k + at] = h;
        @memset(sums[r * s.n ..][0..s.n], order[1]);
    }
    const ones: [s.n * s.k / 2]u32 = @splat(0x3f803f80);
    const in: contract.Inputs = .{
        .x = &x,
        .gate = .{ .words = &ones },
        .up = .{ .words = &.{} },
        .gain = &.{},
        .residual = &.{},
        .routes = &.{},
        .taps = &.{},
        .previous = &.{},
    };
    const want = try contract.unfused(t.allocator, v, s, in);
    defer t.allocator.free(want.y);
    const got = try run(version, v, s, in);
    defer t.allocator.free(got);
    return std.mem.eql(u16, &sums, want.y) and same(&sums, got);
}

test "megakernel: sums keep the strict order that bf16 outputs would otherwise hide" {
    for ([_]u32{ 1, 2, 4 }) |rows| try t.expect(try ordered(0, rows));
}

test "megakernel: a row's bytes do not depend on its batch, its place in it or the row tile" {
    const v: Variant = .{ .quant = .affine4, .group = 64, .norm = .rms, .act = .swiglu, .residual = true };
    var fixture = try contract.Fixture.init(t.allocator, 7, v, shape);
    defer fixture.deinit();
    const whole = try run(0, v, shape, fixture.in);
    defer t.allocator.free(whole);
    for (0..shape.rows) |first| for (1..shape.rows - first + 1) |count| for ([_]u32{ 1, 2, 4 }) |rows| {
        var tiled = v;
        tiled.rows = rows;
        var part = shape;
        part.rows = @intCast(count);
        var in = fixture.in;
        in.x = in.x[first * shape.k ..];
        in.residual = in.residual[first * shape.n ..];
        const got = try run(0, tiled, part, in);
        defer t.allocator.free(got);
        try expectContract(tiled, whole[first * shape.n ..][0 .. count * shape.n], got, shape.n);
    };
}

test "megakernel: two variants of the one source make a whole MoE layer, and equal its unfused graph" {
    const picks = 2;
    const up: Variant = .{ .quant = .affine4, .group = 32, .norm = .rms, .act = .swiglu, .moe = .routed };
    const down: Variant = .{ .quant = .affine8, .group = 64, .moe = .mixture, .residual = true };
    const wide: Shape = .{ .k = 64, .n = 128, .rows = 3 * picks };
    const narrow: Shape = .{ .k = 128, .n = 64, .rows = 3, .slots = picks };
    var fixtures: [2]contract.Fixture = undefined;
    fixtures[0] = try contract.Fixture.init(t.allocator, 21, up, wide);
    defer fixtures[0].deinit();
    fixtures[1] = try contract.Fixture.init(t.allocator, 22, down, narrow);
    defer fixtures[1].deinit();
    // token p's pick j: the up stage writes act row 2p + j, which the down stage reads and adds into row p
    var ups: [3 * picks]plan.Route = undefined;
    var downs: [3 * picks]plan.Route = undefined;
    for (&ups, &downs, 0..) |*u, *d, i| {
        const expert: u32 = @intCast((i * 2 + i / picks) % contract.Fixture.experts);
        u.* = .{ .expert = expert, .source = @intCast(i / picks), .weight = 1 };
        d.* = .{ .expert = expert, .source = @intCast(i), .weight = if (i % picks == 0) 0.625 else 0.375 };
    }
    var in = fixtures[0].in;
    in.routes = &ups;
    const acts = try contract.unfused(t.allocator, up, wide, in);
    defer t.allocator.free(acts.y);
    const got_acts = try run(0, up, wide, in);
    defer t.allocator.free(got_acts);
    try expectContract(up, acts.y, got_acts, wide.n);
    in = fixtures[1].in;
    in.routes = &downs;
    in.x = acts.y;
    const want = try contract.unfused(t.allocator, down, narrow, in);
    defer t.allocator.free(want.y);
    in.x = got_acts[0..acts.y.len];
    const got = try run(0, down, narrow, in);
    defer t.allocator.free(got);
    try expectContract(down, want.y, got, narrow.n);
}

test "megakernel: a NaN or infinite input row changes no other row" {
    const v: Variant = .{ .quant = .bf16, .group = 0, .norm = .rms, .act = .swiglu, .residual = true, .rows = 4 };
    for ([_]plan.Norm{ .none, .rms }) |norm| {
        var tiled = v;
        tiled.norm = norm;
        var fixture = try contract.Fixture.init(t.allocator, 31, tiled, shape);
        defer fixture.deinit();
        const clean = try run(0, tiled, shape, fixture.in);
        defer t.allocator.free(clean);
        const x = try t.allocator.dupe(u16, fixture.in.x);
        defer t.allocator.free(x);
        x[1 * shape.k + 17] = 0xffc1;
        x[2 * shape.k + 600] = 0x7f80;
        x[3 * shape.k + 5] = 0xff80;
        var in = fixture.in;
        in.x = x;
        const want = try contract.unfused(t.allocator, tiled, shape, in);
        defer t.allocator.free(want.y);
        const got = try run(0, tiled, shape, in);
        defer t.allocator.free(got);
        try expectContract(tiled, want.y, got, shape.n);
        for ([_]usize{ 0, 4 }) |row|
            try t.expectEqualSlices(u16, clean[row * shape.n ..][0..shape.n], got[row * shape.n ..][0..shape.n]);
        for (got[shape.n..][0..shape.n]) |h| try t.expectEqual(contract.canonical_nan, h);
    }
}

test "megakernel: the SiLU rounds correctly on every bf16 gate" {
    for (0..1 << 16) |bits| {
        const gate: u16 = @intCast(bits);
        if (gate & 0x7fff > 0x7f80) continue; // a NaN never reaches it
        try t.expectEqual(@as(c_uint, contract.silu(gate)), tf_fluid_mega_silu(gate));
    }
}

/// bf16_round's bits for an fp32 sum, through its float64 rounding: what a store must write.
fn canonical(sum: u32) u16 {
    const v: f32 = @bitCast(sum);
    return if (std.math.isNan(v)) contract.canonical_nan else bf.bits(@floatCast(bf.bf16(v)));
}

test "megakernel: a bf16 store keeps subnormals and rounds as bf16_round does, on all 65,536 bf16 values" {
    const lows = [_]u32{ 0x0000, 0x0001, 0x7fff, 0x8000, 0x8001, 0xffff };
    for (0..1 << 16) |high| for (lows) |low| {
        const sum = @as(u32, @intCast(high)) << 16 | low;
        try t.expectEqual(@as(c_uint, canonical(sum)), tf_fluid_mega_round(sum));
    };
    // every fp32 subnormal of either sign, ties to even on bf16's subnormal grid included
    for (0..1 << 24) |i| {
        const sum: u32 = @intCast((i >> 23) << 31 | (i & 0x7fffff));
        try t.expectEqual(@as(c_uint, canonical(sum)), tf_fluid_mega_round(sum));
    }
    // each of the 254 nonzero bf16 subnormals is stored as itself, never as a signed zero
    var kept: usize = 0;
    for (0..1 << 16) |h| if (h & 0x7fff != 0 and h & 0x7f80 == 0) {
        try t.expectEqual(@as(c_uint, @intCast(h)), tf_fluid_mega_round(@intCast(h << 16)));
        kept += 1;
    };
    try t.expectEqual(@as(usize, 254), kept);
}

/// bf16_round's one rounding of the exact SiLU; below -700 it is under 2^-1000, a negative zero.
fn exactSilu(gate: u16) u16 {
    const g: f64 = bf.value(gate);
    return if (g < -700) 0x8000 else bf.bits(@floatCast(bf.bf16(g / (1 + @exp(-g)))));
}

test "megakernel: the 517 gates whose SiLU is a bf16 subnormal keep it, and SwiGLU carries it to a normal output" {
    var band: usize = 0;
    for (0..1 << 16) |bits| {
        const gate: u16 = @intCast(bits);
        if (gate & 0x7fff > 0x7f80) continue;
        const want = exactSilu(gate);
        try t.expectEqual(@as(c_uint, want), tf_fluid_mega_silu(gate));
        try t.expectEqual(want, contract.silu(gate));
        if (want & 0x7fff != 0 and want & 0x7f80 == 0) band += 1;
    }
    try t.expectEqual(@as(usize, 517), band);
    // gate -92 has SiLU -1.0194e-38, a subnormal; times an up of 9984 it is -1.0177e-34, normal
    const silu = exactSilu(0xc2b8);
    try t.expectEqual(@as(u16, 0x806f), silu);
    const want = bf.bits(@floatCast(bf.bf16(@as(f64, bf.value(silu)) * bf.value(0x461c))));
    try t.expectEqual(@as(u16, 0x8707), want);
    try t.expectEqual(@as(c_uint, want), tf_fluid_mega_swiglu(0, 0xc2b80000, 0x461c0000));
    try t.expectEqual(want, contract.swiglu(0xc2b8, 0x461c));
}

test "megakernel: subnormal sums reach the output buffer as bf16_round stores them, whatever the row tile" {
    const v: Variant = .{ .quant = .bf16, .group = 0 };
    const s: Shape = .{ .k = 16, .n = 4, .rows = 255 };
    const weights = [s.n]u16{ 0x3f80, 0x3f00, 0xbf40, 0x3e80 }; // 1, 0.5, -0.75 and 0.25: exact fp32 products
    var x: [s.rows * s.k]u16 = @splat(0);
    // rows 0 to 253: one nonzero bf16 subnormal each; row 254: 2^-120 less 255/256 of it, 2^-128 in fp32
    var row: usize = 0;
    for (0..1 << 16) |h| if (h & 0x7fff != 0 and h & 0x7f80 == 0) {
        x[row * s.k] = @intCast(h);
        row += 1;
    };
    x[row * s.k ..][0..2].* = .{ 0x0380, 0x837f };
    var words: [s.n * s.k / 2]u32 = undefined;
    for (&words, 0..) |*w, i| w.* = @as(u32, weights[i / (s.k / 2)]) * 0x10001;
    const in: contract.Inputs = .{
        .x = &x,
        .gate = .{ .words = &words },
        .up = .{ .words = &.{} },
        .gain = &.{},
        .residual = &.{},
        .routes = &.{},
        .taps = &.{},
        .previous = &.{},
    };
    const want = try contract.unfused(t.allocator, v, s, in);
    defer t.allocator.free(want.y);
    try t.expect(want.subnormals > 0);
    for (0..s.rows) |r| for (weights, 0..) |w, c| {
        const sum = @as(f64, bf.value(x[r * s.k])) + bf.value(x[r * s.k + 1]);
        const exact = bf.bits(@floatCast(bf.bf16(bf.value(w) * sum)));
        try t.expectEqual(exact, want.y[r * s.n + c]);
        if (c == 0 and r < s.rows - 1) try t.expectEqual(x[r * s.k], exact);
    };
    try t.expectEqual(@as(u16, 0x0020), want.y[(s.rows - 1) * s.n]);
    for ([_]u32{ 1, 2, 4 }) |tile| {
        var tiled = v;
        tiled.rows = tile;
        const got = try run(0, tiled, s, in);
        defer t.allocator.free(got);
        try expectContract(tiled, want.y, got, s.n);
    }
}

/// Raw fp32 sums at SwiGLU's edges: NaN, infinity, zero, subnormal, the least normal, ties, shut and open gates.
const edges = [_]u32{
    0x7fc00000, 0xffc00001, 0x7f800001, 0x7f800000, 0xff800000, 0x00000000, 0x80000000,
    0x00000001, 0x80018000, 0x007fffff, 0x00800000, 0x80800000, 0x3f800000, 0xbf800000,
    0x3f808000, 0x3f818000, 0x7f7fffff, 0xff7fffff, 0xc2b80000, 0xc3000000, 0x42c80000,
};

fn swigluHolds(version: usize, gate: u32, up: u32) bool {
    const want = contract.swiglu(contract.stored(@bitCast(gate)), contract.stored(@bitCast(up)));
    return tf_fluid_mega_swiglu(@intCast(version), gate, up) == want;
}

test "megakernel: SwiGLU's NaNs come only from NaNs, at its edges and on random sums" {
    for (edges) |gate| for (edges) |up| {
        try t.expect(swigluHolds(0, gate, up));
        const nan = std.math.isNan(@as(f32, @bitCast(gate))) or std.math.isNan(@as(f32, @bitCast(up)));
        try t.expectEqual(nan, tf_fluid_mega_swiglu(0, gate, up) == contract.canonical_nan);
    };
    var prng = std.Random.DefaultPrng.init(41);
    const r = prng.random();
    for (0..200_000) |_| try t.expect(swigluHolds(0, r.int(u32), r.int(u32)));
}

/// Whether some byte gives a version away, over SwiGLU's edges, `orders`, and three variants that use every mode.
fn caught(version: usize) !bool {
    for (edges) |gate| for (edges) |up| if (!swigluHolds(version, gate, up)) return true;
    if (!try ordered(version, 4)) return true;
    const cover = [_]Variant{
        .{ .quant = .affine4, .group = 64, .norm = .rms, .act = .swiglu, .mixer = .token_shift, .rows = 4 },
        .{ .quant = .affine8, .group = 32, .norm = .rms, .act = .swiglu, .moe = .routed },
        .{ .quant = .bf16, .group = 0, .moe = .mixture, .residual = true },
    };
    for (cover) |v| {
        const s = shapeOf(v);
        var fixture = try contract.Fixture.init(t.allocator, 51, v, s);
        defer fixture.deinit();
        const want = try contract.unfused(t.allocator, v, s, fixture.in);
        defer t.allocator.free(want.y);
        const got = try run(version, v, s, fixture.in);
        defer t.allocator.free(got);
        if (!same(want.y, got)) return true;
    }
    return false;
}

test "megakernel: every planted fault is caught, and the shader as written is not" {
    try t.expect(!try caught(0));
    for (faults.list, 1..) |fault, version| {
        if (try caught(version)) continue;
        std.debug.print("not caught: {s}\n", .{fault.name});
        return error.FaultMissed;
    }
    try t.expectEqual(@as(c_int, -1), tf_fluid_mega_run(faults.versions, undefined, undefined, 0, 0));
}

test "megakernel: choices the kernel cannot run are refused by name" {
    const base: Variant = .{ .quant = .affine4, .group = 64 };
    const bad = [_]struct { Variant, Shape, plan.Refusal }{
        .{ .{ .quant = .affine4, .group = 0 }, shape, error.UnsupportedGroup },
        .{ .{ .quant = .bf16, .group = 64 }, shape, error.UnsupportedGroup },
        .{ .{ .quant = .affine8, .group = 48 }, shape, error.UnsupportedGroup },
        .{ .{ .quant = .affine4, .group = 64, .rows = 3 }, shape, error.UnsupportedRowTile },
        .{ .{ .quant = .affine4, .group = 64, .rows = 2, .moe = .routed }, shape, error.UnsupportedRowTile },
        .{ base, .{ .k = 0, .n = 8, .rows = 1 }, error.UnsupportedShape },
        .{ base, .{ .k = 96, .n = 8, .rows = 1 }, error.UnsupportedShape },
        .{ .{ .quant = .bf16, .group = 0 }, .{ .k = 40, .n = 8, .rows = 1 }, error.UnsupportedShape },
        .{ base, .{ .k = 64, .n = 6, .rows = 1 }, error.UnsupportedShape },
        .{ base, .{ .k = 64, .n = 8, .rows = 0 }, error.UnsupportedShape },
        .{ base, .{ .k = 64, .n = 8, .rows = 1, .slots = 2 }, error.UnsupportedShape },
    };
    for (bad) |case| try t.expectError(case[2], case[1].check(case[0]));
    try shape.check(base);
    try t.expectEqual([2]u32{ 2, 5 }, shape.grid(base));
    try t.expectEqual([2]u32{ 2, 2 }, shape.grid(.{ .quant = .affine4, .group = 64, .rows = 4 }));
}

test {
    _ = @import("bank_test.zig");
}
