//! A row alone against the same row in a batch, bit for bit, and how far a NaN spreads.
const std = @import("std");
const cm = @import("channel_mixer.zig");

const expect = std.testing.expect;
const equal = std.testing.expectEqual;
const slices = std.testing.expectEqualSlices;
const fails = std.testing.expectError;
const nan = std.math.nan(f32);
const inf = std.math.inf(f32);
const nan_bits: u32 = 0x7fc00000;

const Mixer = cm.ChannelMixer;
const Batch = Mixer.Batch;

const d_model = 8;
const d_ff = 12;
const n_experts = 12;
const n_rows = 64;

const routes = [_]?cm.Route{
    null,
    .{ .experts = n_experts, .topk = 3, .shared = .gated, .steps = .bf16 },
    .{
        .experts = n_experts,
        .topk = 4,
        .weigh = .{ .sigmoid = .{ .normalize = true, .eps = 1e-20 } },
        .score = true,
        .mirror = true,
        .scale = 2.5,
        .shared = .unit,
    },
    .{ .experts = n_experts, .topk = 3, .weigh = .{ .sigmoid = .{} }, .groups = 4, .keep = 2 },
};
const acts = [_]cm.Act{ .{ .swiglu = .{} }, .{ .swiglu = .{ .limit = 0.5 } }, .geglu };

/// Every route under every activation, in fp32 and then in bf16.
const layers = blk: {
    var all: [routes.len * acts.len * 2]Mixer = undefined;
    for (&all, 0..) |*c, i| c.* = .{
        .width = d_model,
        .hidden = d_ff,
        .route = routes[i % routes.len],
        .act = acts[i / routes.len % acts.len],
        .steps = if (i < all.len / 2) .fp32 else .bf16,
    };
    break :blk all;
};

fn bits(v: f32) u32 {
    return @bitCast(v);
}

fn normal(arena: std.mem.Allocator, random: std.Random, n: usize) ![]f32 {
    const out = try arena.alloc(f32, n);
    for (out) |*v| v.* = random.floatNorm(f32);
    return out;
}

/// Seeded experts with the shared one last, a router with a row for the shared gate, and 64 rows of x.
const Fixture = struct {
    arena: std.mem.Allocator,
    ops: cm.Reference,
    router: []const f32,
    bias: []const f32,
    x: []const f32,

    fn init(arena: std.mem.Allocator, seed: u64) !Fixture {
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        const n = (n_experts + 1) * d_ff * d_model;
        const bias = try normal(arena, random, n_experts);
        for (bias) |*b| b.* *= 0.1;
        return .{
            .arena = arena,
            .ops = .{
                .width = d_model,
                .hidden = d_ff,
                .gate = try normal(arena, random, n),
                .up = try normal(arena, random, n),
                .out = try normal(arena, random, n),
            },
            .router = try normal(arena, random, (n_experts + 1) * d_model),
            .bias = bias,
            .x = try normal(arena, random, n_rows * d_model),
        };
    }

    /// Rows x with the logits the router gives each of them.
    fn batch(f: Fixture, c: Mixer, x: []const f32) !Batch {
        const r = c.route orelse return .{ .x = x };
        const each = r.logitsPerRow();
        const logits = try f.arena.alloc(f32, x.len / d_model * each);
        for (logits, 0..) |*l, i| {
            l.* = cm.dot(f.router[i % each * d_model ..][0..d_model], x[i / each * d_model ..][0..d_model]);
        }
        return .{ .x = x, .logits = logits, .bias = if (r.score) f.bias else null };
    }

    fn run(f: Fixture, c: Mixer, ops: anytype, in: Batch) ![]f32 {
        const out = try f.arena.alloc(f32, in.x.len);
        try c.mix(std.testing.allocator, ops, in, out);
        return out;
    }

    /// The first row that differs from `full` when the batch runs again n rows at a time, or null.
    fn changedRow(f: Fixture, c: Mixer, ops: anytype, in: Batch, full: []const f32, n: usize) !?usize {
        const each = if (c.route) |r| r.logitsPerRow() else 0;
        const rows = in.x.len / d_model;
        var first: usize = 0;
        while (first < rows) : (first += n) {
            const count = @min(n, rows - first);
            const out = try f.run(c, ops, .{
                .x = in.x[first * d_model ..][0 .. count * d_model],
                .logits = in.logits[first * each ..][0 .. count * each],
                .bias = in.bias,
            });
            for (out, full[first * d_model ..][0..out.len], 0..) |a, b, i| {
                if (bits(a) != bits(b)) return first + i / d_model;
            }
        }
        return null;
    }
};

fn sameRow(a: []const f32, i: usize, b: []const f32, j: usize) !void {
    for (a[i * d_model ..][0..d_model], b[j * d_model ..][0..d_model]) |p, q| try equal(bits(p), bits(q));
}

/// Every value of `row` is the canonical NaN, and every other row has its clean bits.
fn onlyRow(clean: []const f32, got: []const f32, row: usize) !void {
    for (clean, got, 0..) |a, b, i| try equal(if (i / d_model == row) nan_bits else bits(a), bits(b));
}

test "64 rows keep their bits alone, in smaller batches and in another order" {
    var scratch = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer scratch.deinit();
    const f = try Fixture.init(scratch.allocator(), 7);
    var prng = std.Random.DefaultPrng.init(8);
    var order: [n_rows]u32 = undefined;
    for (&order, 0..) |*o, i| o.* = @intCast(i);
    prng.random().shuffle(u32, &order);
    const moved = try f.arena.alloc(f32, f.x.len);
    for (order, 0..) |from, to| @memcpy(moved[to * d_model ..][0..d_model], f.x[from * d_model ..][0..d_model]);
    for (layers) |c| {
        const in = try f.batch(c, f.x);
        const full = try f.run(c, f.ops, in);
        for (full) |v| try expect(std.math.isFinite(v));
        for ([_]usize{ 1, 3, 16, 63 }) |n| try equal(@as(?usize, null), try f.changedRow(c, f.ops, in, full, n));
        const other = try f.run(c, f.ops, try f.batch(c, moved));
        for (order, 0..) |from, to| try sameRow(full, from, other, to);
    }
}

/// An operator that counts its rows itself: a group's first row sums in one chain, the later ones in two.
const TwoChains = struct {
    rows: *usize,

    pub fn open(o: TwoChains, _: u32) !TwoChains {
        o.rows.* = 0;
        return o;
    }

    pub fn gateUp(o: TwoChains, x: []const f32, gate: []f32, up: []f32) void {
        var sums = [2]f32{ 0, 0 };
        for (x, 0..) |v, k| sums[if (o.rows.* == 0) 0 else k % 2] += v;
        o.rows.* += 1;
        @memset(gate, sums[0] + sums[1]);
        @memset(up, 1);
    }

    pub fn down(_: TwoChains, a: []const f32, y: []f32) void {
        @memset(y, a[0]);
    }
};

test "the parity check catches an operator that sums by a row's place in its group" {
    var scratch = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer scratch.deinit();
    const f = try Fixture.init(scratch.allocator(), 9);
    const c: Mixer = .{ .width = d_model, .hidden = d_ff, .steps = .fp32, .route = .{ .experts = 1, .topk = 1 } };
    var x: [2 * d_model]f32 = @splat(0);
    // One chain loses the 1 beside 1e8 and gives 0; two chains keep it and give 1.
    for ([_]usize{ 0, d_model }) |at| x[at..][0..3].* = .{ 1e8, 1, -1e8 };
    const in: Batch = .{ .x = &x, .logits = &.{ 0, 0 } };
    var rows: usize = 0;
    const faulty: TwoChains = .{ .rows = &rows };
    try equal(@as(?usize, 1), try f.changedRow(c, faulty, in, try f.run(c, faulty, in), 1));
    try equal(@as(?usize, null), try f.changedRow(c, f.ops, in, try f.run(c, f.ops, in), 1));
}

test "a NaN in x or in any logit fills its own row and leaves every other row's bits alone" {
    var scratch = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer scratch.deinit();
    const f = try Fixture.init(scratch.allocator(), 11);
    const row = 5;
    for (layers) |c| {
        const in = try f.batch(c, f.x);
        const clean = try f.run(c, f.ops, in);
        const x = try f.arena.dupe(f32, in.x);
        x[row * d_model + 2] = nan;
        // The clean logits stay, so this NaN can only arrive through the gate and up products.
        try onlyRow(clean, try f.run(c, f.ops, .{ .x = x, .logits = in.logits, .bias = in.bias }), row);
        const r = c.route orelse continue;
        const each = r.logitsPerRow();
        for (0..each) |e| {
            const logits = try f.arena.dupe(f32, in.logits);
            logits[row * each + e] = nan;
            try onlyRow(clean, try f.run(c, f.ops, .{ .x = in.x, .logits = logits, .bias = in.bias }), row);
        }
        const bias = try f.arena.dupe(f32, in.bias orelse continue);
        bias[3] = nan;
        const lost = try f.run(c, f.ops, .{ .x = in.x, .logits = in.logits, .bias = bias });
        for (lost) |v| try equal(nan_bits, bits(v));
    }
}

test "a NaN weight reaches the rows that picked its expert and no others" {
    var scratch = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer scratch.deinit();
    const f = try Fixture.init(scratch.allocator(), 13);
    for (layers) |c| {
        const r = c.route orelse continue;
        const each = r.logitsPerRow();
        const in = try f.batch(c, f.x);
        const clean = try f.run(c, f.ops, in);
        var picks: [n_experts + 1]u32 = undefined;
        var weights: [n_experts + 1]f32 = undefined;
        r.row(c.math, in.logits[0..each], in.bias, &picks, &weights);
        const broken = picks[0];
        const gate = try f.arena.dupe(f32, f.ops.gate);
        gate[broken * d_ff * d_model + 3] = nan;
        var ops = f.ops;
        ops.gate = gate;
        const got = try f.run(c, ops, in);
        var hit: usize = 0;
        for (0..n_rows) |i| {
            r.row(c.math, in.logits[i * each ..][0..each], in.bias, &picks, &weights);
            if (std.mem.indexOfScalar(u32, picks[0..r.topk], broken) == null) {
                try sameRow(clean, i, got, i);
                continue;
            }
            hit += 1;
            for (got[i * d_model ..][0..d_model]) |v| try equal(nan_bits, bits(v));
        }
        try expect(hit > 0 and hit < n_rows);
    }
}

/// The reference experts, keeping the order they open in.
const Logged = struct {
    ops: cm.Reference,
    arena: std.mem.Allocator,
    opened: *std.ArrayList(u32),

    pub fn open(o: Logged, id: u32) !cm.Reference {
        try o.opened.append(o.arena, id);
        return o.ops.open(id);
    }
};

test "the plan groups pairs by expert, and a batch opens each picked expert once" {
    var scratch = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer scratch.deinit();
    const f = try Fixture.init(scratch.allocator(), 17);
    const plan = try cm.Plan.init(f.arena, &.{ 2, 0, 1, 2, 0, 2 }, 4);
    try slices(u32, &.{ 1, 4, 2, 0, 3, 5 }, plan.pairs);
    try slices(cm.Plan.Group, &.{
        .{ .expert = 0, .start = 0, .count = 2 },
        .{ .expert = 1, .start = 2, .count = 1 },
        .{ .expert = 2, .start = 3, .count = 3 },
    }, plan.groups);
    for (layers) |c| {
        var opened: std.ArrayList(u32) = .empty;
        _ = try f.run(c, Logged{ .ops = f.ops, .arena = f.arena, .opened = &opened }, try f.batch(c, f.x));
        const ids = opened.items;
        for (ids[0 .. ids.len - 1], ids[1..]) |a, b| try expect(a < b);
        if (c.route == null) try slices(u32, &.{0}, ids);
    }
}

/// Experts that each write one constant, whatever the row holds.
const Constants = struct {
    of: []const f32,

    pub fn open(o: Constants, id: u32) !Constants {
        return .{ .of = o.of[id..] };
    }

    pub fn gateUp(_: Constants, _: []const f32, gate: []f32, up: []f32) void {
        @memset(gate, 0);
        @memset(up, 0);
    }

    pub fn down(o: Constants, _: []const f32, y: []f32) void {
        @memset(y, o.of[0]);
    }
};

test "a row's terms add in slot order with the shared expert last, and a dense layer keeps a -0" {
    const route: cm.Route = .{ .experts = 3, .topk = 3, .weigh = .{ .sigmoid = .{} }, .shared = .unit };
    const c: Mixer = .{ .width = 1, .hidden = 1, .steps = .fp32, .route = route };
    var out: [1]f32 = undefined;
    // The bias picks 1, 2, 0 at 0.5 each: 5e7 - 5e7 + 0.5 + 1. In expert order the 0.5 is lost beside 5e7.
    const in: Batch = .{ .x = &.{0}, .logits = &.{ 0, 0, 0 }, .bias = @as([]const f32, &.{ 0, 2, 1 }) };
    try c.mix(std.testing.allocator, Constants{ .of = &.{ 1, 1e8, -1e8, 1 } }, in, &out);
    try equal(@as(f32, 1.5), out[0]);
    const dense: Mixer = .{ .width = 1, .hidden = 1 };
    try dense.mix(std.testing.allocator, Constants{ .of = &.{-0.0} }, .{ .x = &.{0} }, &out);
    try equal(@as(u32, 0x80000000), bits(out[0]));
}

/// The clamp `Act` replaces: fmin and fmax answer with the bound when the other operand is a NaN.
fn swallowed(gate: f32, up: f32, limit: f32) f32 {
    // Branch on isNan first: AArch64 FMINNM propagates sNaN when lowering ordered float selects.
    const g = if (std.math.isNan(gate)) limit else if (gate < limit) gate else limit;
    const u = if (std.math.isNan(up)) -limit else if (!(up > -limit)) -limit else if (up < limit) up else limit;
    const plain: cm.Act = .{ .swiglu = .{} };
    return plain.apply(.bf16, cm.host, g, u);
}

test "clamped SwiGLU keeps every bf16 NaN, and the fmin and fmax clamp's bits for every number" {
    const act: cm.Act = .{ .swiglu = .{ .limit = 10 } };
    for (0..1 << 16) |h| {
        const v: f32 = @bitCast(@as(u32, @intCast(h)) << 16);
        for ([_]f32{ -20, -0.0, 3 }) |w| {
            for ([_][2]f32{ .{ v, w }, .{ w, v } }) |t| {
                const got = act.apply(.bf16, cm.host, t[0], t[1]);
                const old = swallowed(t[0], t[1], 10);
                if (std.math.isNan(v)) {
                    try equal(nan_bits, bits(got));
                    try expect(!std.math.isNan(old));
                } else try equal(bits(old), bits(got));
            }
        }
    }
}

test "every activation is NaN for a NaN gate or up, and exact where no step rounds" {
    for (acts) |act| {
        for ([_]cm.Steps{ .fp32, .bf16 }) |s| {
            for ([_][2]f32{ .{ nan, 1 }, .{ 1, nan }, .{ -nan, 0 }, .{ 0, -nan } }) |t| {
                try equal(nan_bits, bits(act.apply(s, cm.host, t[0], t[1])));
            }
            const geglu: cm.Act = .geglu;
            try equal(@as(f32, 4), geglu.apply(s, cm.host, 8, 0.5));
            try equal(@as(u32, 0x80000000), bits(geglu.apply(s, cm.host, -8, 0.5)));
            const swiglu: cm.Act = .{ .swiglu = .{} };
            try equal(@as(f32, 210), swiglu.apply(s, cm.host, 105, 2));
        }
    }
    const clamped: cm.Act = .{ .swiglu = .{ .limit = 10 } };
    try equal(@as(f32, 100), clamped.apply(.bf16, cm.host, 105, 50));
}

test "ties go to the lower expert, -0 equals +0, and NaNs rank below -inf" {
    const r: cm.Route = .{ .experts = 6, .topk = 3 };
    for ([_]struct { [6]f32, [3]u32 }{
        .{ .{ 1, 3, 3, 0, 3, -1 }, .{ 1, 2, 4 } },
        .{ .{ -0.0, 0, -1, 0, -2, -3 }, .{ 0, 1, 3 } },
        .{ .{ 5, 4, nan, 3, 2, 1 }, .{ 0, 1, 3 } },
        .{ .{ nan, -inf, nan, -inf, nan, nan }, .{ 1, 3, 0 } },
        .{ .{ nan, nan, nan, nan, nan, nan }, .{ 0, 1, 2 } },
    }) |t| {
        var picks: [3]u32 = undefined;
        var weights: [3]f32 = undefined;
        r.row(cm.host, &t[0], null, &picks, &weights);
        try equal(t[1], picks);
        const lost = for (t[0]) |l| {
            if (std.math.isNan(l)) break true;
        } else false;
        for (weights) |w| try equal(lost, std.math.isNan(w));
    }
}

test "only the best groups are picked from, equal sums going to the lower group" {
    var r: cm.Route = .{ .experts = 8, .topk = 3, .groups = 4, .keep = 2 };
    const logits = [_]f32{ 1, 1, 5, -4, 2, 0, 0, 0 };
    var picks: [3]u32 = undefined;
    var weights: [3]f32 = undefined;
    // Groups sum to 2, 1, 2 and 0, so expert 2 is out although its 5 is the best logit.
    r.row(cm.host, &logits, null, &picks, &weights);
    try equal([3]u32{ 4, 0, 1 }, picks);
    r.topk = 2;
    r.keep = 1;
    r.row(cm.host, &logits, null, &picks, &weights);
    try slices(u32, &.{ 0, 1 }, picks[0..2]);
}

test "weights where every step is exact" {
    const zeros: [3]f32 = @splat(0);
    const share: cm.Route.Weigh = .{ .sigmoid = .{ .normalize = true, .eps = 1 } };
    for ([_]struct { cm.Route, [3]f32 }{
        .{ .{ .experts = 2, .topk = 2, .shared = .unit }, .{ 0.5, 0.5, 1 } },
        .{ .{ .experts = 2, .topk = 2, .shared = .gated, .steps = .bf16 }, .{ 0.5, 0.5, 0.5 } },
        .{ .{ .experts = 2, .topk = 2, .shared = .unit, .scale = 3, .weigh = .{ .sigmoid = .{} } }, .{ 1.5, 1.5, 1 } },
        .{ .{ .experts = 2, .topk = 2, .shared = .gated, .scale = 3, .mirror = true, .weigh = share }, .{ 0.75, 0.75, 0.5 } },
    }) |t| {
        var picks: [3]u32 = undefined;
        var weights: [3]f32 = undefined;
        t[0].row(cm.host, zeros[0..t[0].logitsPerRow()], null, &picks, &weights);
        try equal([3]u32{ 0, 1, 2 }, picks);
        try equal(t[1], weights);
    }
}

test "every rounding the kernels make shows in these values, worked out in exact arithmetic" {
    // Without any one of its roundings, SwiGLU's four or GeGLU's twelve, an activation misses a value here.
    for ([_]struct { cm.Act, f32, f32, f32 }{
        .{ .{ .swiglu = .{} }, 1.0419497, -1.2844695, -0.98046875 },
        .{ .geglu, -1.2311963, 1.0668129, -0.142578125 },
        .{ .geglu, 1.9139007, 0.22176763, 0.41015625 },
        .{ .geglu, -1.6503254, -0.21619175, 0.01806640625 },
    }) |t| try equal(t[3], t[0].apply(.bf16, cm.host, t[1], t[2]));

    const logits = [_]f32{ -2.716923, 2.0699525, -0.56226826, -2.3339934 };
    const bias = [_]f32{ -0.117497414, 0.16871142, -0.49526832 };
    const soft: cm.Route = .{ .experts = 3, .topk = 3, .shared = .gated };
    var stored = soft;
    stored.steps = .bf16;
    // Ranked by sigmoid plus bias, the first logit passes the larger third. Mirroring moves two last bits.
    var plain: cm.Route = .{ .experts = 3, .topk = 3, .shared = .unit, .score = true, .scale = 2.5 };
    plain.weigh = .{ .sigmoid = .{ .normalize = true, .eps = 1e-20 } };
    var mirrored = plain;
    mirrored.mirror = true;
    for ([_]struct { cm.Route, [4]u32, [4]f32 }{
        .{ soft, .{ 1, 2, 0, 3 }, .{ 0.9257056, 0.06657542, 0.007718967, 0.088346496 } },
        .{ stored, .{ 1, 2, 0, 3 }, .{ 0.92578125, 0.06640625, 0.007720947265625, 0.0888671875 } },
        .{ plain, .{ 1, 0, 2, 3 }, .{ 1.6907463, 0.11802044, 0.6912333, 1 } },
        .{ mirrored, .{ 1, 0, 2, 3 }, .{ 1.6907463, 0.118020445, 0.69123334, 1 } },
    }) |t| {
        var picks: [4]u32 = undefined;
        var weights: [4]f32 = undefined;
        t[0].row(cm.host, logits[0..t[0].logitsPerRow()], if (t[0].score) &bias else null, &picks, &weights);
        try equal(t[1], picks);
        try equal(t[2], weights);
    }

    const y: Constants = .{ .of = &.{ -0.49345264, 0.26943713, -0.16902539, -3.0650938 } };
    for ([_]struct { ?cm.Route, cm.Steps, f32 }{
        .{ soft, .fp32, -0.036432713 },
        .{ soft, .bf16, -0.036376953125 },
        .{ null, .bf16, -0.494140625 },
    }) |t| {
        const c: Mixer = .{ .width = 1, .hidden = 1, .route = t[0], .steps = t[1] };
        var out: [1]f32 = undefined;
        try c.mix(std.testing.allocator, y, .{ .x = &.{0}, .logits = if (t[0] == null) &.{} else &logits }, &out);
        try equal(t[2], out[0]);
    }
}

test "the portable exponential is within two ulps of e^x, and exact at 0 and past its ends" {
    var x: f32 = -87;
    while (x < 88) : (x += 0.0137) {
        const want: f32 = @floatCast(@exp(@as(f64, x)));
        const apart = @as(i64, bits(cm.portableExp(x))) - @as(i64, bits(want));
        try expect(@abs(apart) <= 2);
    }
    try equal(@as(f32, 1), cm.portableExp(0));
    try equal(inf, cm.portableExp(104.5));
    try equal(@as(f32, 0), cm.portableExp(-104.5));
    try expect(std.math.isNan(cm.portableExp(nan)));
}

/// The ids a hint was given, and how many experts had opened by then.
const Hint = struct {
    opened: *const std.ArrayList(u32),
    ids: [8]u32 = undefined,
    len: usize = 0,
    calls: usize = 0,
    late: usize = 0,

    fn take(context: *anyopaque, ids: []const u32) void {
        const h: *Hint = @ptrCast(@alignCast(context));
        @memcpy(h.ids[0..ids.len], ids);
        h.len = ids.len;
        h.calls += 1;
        h.late += h.opened.items.len;
    }
};

test "a hint lists the next layer's picks before an expert opens and changes no bit" {
    var scratch = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer scratch.deinit();
    const f = try Fixture.init(scratch.allocator(), 19);
    for (layers) |c| {
        var opened: std.ArrayList(u32) = .empty;
        const ops: Logged = .{ .ops = f.ops, .arena = f.arena, .opened = &opened };
        var in = try f.batch(c, f.x[0 .. 4 * d_model]);
        const quiet = try f.run(c, f.ops, in);
        var h: Hint = .{ .opened = &opened };
        in.next = .{
            .route = .{ .experts = 5, .topk = 2, .shared = .unit },
            // Rows of five pick 1 2, then 2 4, then 3 4; the last row's NaN hides its picks.
            .logits = &.{ 0, 3, 2, 0, 0, 0, 0, 3, 0, 2, 0, 0, 0, 3, 2, nan, 9, 9, 9, 9 },
            .context = &h,
            .hint = Hint.take,
        };
        const told = try f.run(c, ops, in);
        for (0..4) |i| try sameRow(quiet, i, told, i);
        try slices(u32, &.{ 2, 4, 1, 3 }, h.ids[0..h.len]);
        try equal(@as(usize, 0), h.late);
        const lost: [20]f32 = @splat(nan);
        in.next.?.logits = &lost;
        _ = try f.run(c, ops, in);
        try equal(@as(usize, 1), h.calls);
    }
}

test "routes, limits and shapes that do not fit are refused" {
    for ([_]cm.Route{
        .{ .experts = 0, .topk = 1 },
        .{ .experts = cm.max_experts + 1, .topk = 1 },
        .{ .experts = 4, .topk = 0 },
        .{ .experts = 4, .topk = 5 },
        .{ .experts = 8, .topk = 1, .groups = 0 },
        .{ .experts = 8, .topk = 1, .groups = 3 },
        .{ .experts = 4, .topk = 1, .groups = 4 },
        .{ .experts = 2 * (cm.max_groups + 1), .topk = 1, .groups = cm.max_groups + 1 },
        .{ .experts = 8, .topk = 1, .groups = 4, .keep = 0 },
        .{ .experts = 8, .topk = 1, .groups = 4, .keep = 5 },
        .{ .experts = 8, .topk = 5, .groups = 4, .keep = 2 },
        .{ .experts = 4, .topk = 1, .scale = inf },
        .{ .experts = 4, .topk = 1, .weigh = .{ .sigmoid = .{ .normalize = true, .eps = -1 } } },
    }) |r| try fails(error.UnsupportedRoute, r.check());
    for ([_]f32{ -1, inf, nan, 0.1 }) |limit| {
        const act: cm.Act = .{ .swiglu = .{ .limit = limit } };
        try fails(error.UnsupportedActivation, act.check(.bf16));
    }
    const fine: cm.Act = .{ .swiglu = .{ .limit = 0.1 } };
    try fine.check(.fp32);

    var scratch = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer scratch.deinit();
    const f = try Fixture.init(scratch.allocator(), 23);
    const c = layers[1];
    const in = try f.batch(c, f.x);
    var out: [n_rows * d_model]f32 = undefined;
    const misfit: cm.Prefetch = .{
        .route = .{ .experts = 5, .topk = 2 },
        .logits = f.bias,
        .context = &out,
        .hint = Hint.take,
    };
    for ([_]Batch{
        .{ .x = &.{}, .logits = in.logits },
        .{ .x = in.x[1..], .logits = in.logits },
        .{ .x = in.x },
        .{ .x = in.x, .logits = in.logits[1..] },
        .{ .x = in.x, .logits = in.logits, .bias = f.bias[1..] },
        .{ .x = in.x, .logits = in.logits, .next = misfit },
    }) |bad| try fails(error.BadShape, c.mix(std.testing.allocator, f.ops, bad, out[0..bad.x.len]));
    try fails(error.BadShape, c.mix(std.testing.allocator, f.ops, in, out[1..]));
    try fails(error.BadShape, layers[0].mix(std.testing.allocator, f.ops, in, &out));
    var short = f.ops;
    short.gate = short.gate[0 .. d_ff * d_model];
    try fails(error.BadShape, c.mix(std.testing.allocator, short, in, &out));
}
