//! Alternating expert ids exercise routing, partial WMMA tiles and the inverse map at both ends of the table.
const std = @import("std");
const t = @import("trial.zig");
const c = t.c;
const Scene = t.Scene;
const abi = t.abi;
const Grid = t.Grid;
const bits = t.bits;
const bf = t.rounded;

pub fn cases(s: *t.Suite) !void {
    try @import("differential.zig").run(s, "experts 2..16 rows", @import("contract_decode.zig").experts);
    try s.add(Experts{ .tiled = false });
    try s.add(Experts{ .tiled = true });
    try s.add(Swi{});
    try s.control(Swi{}, "nc_xp_w1_swiglu output aliases gate");
}

const K = 4096;
const L = 768;
const picks = 10;
const shapes = [_]c.Shape{
    .{ .rows = 1, .n = L, .k = K },
    .{ .rows = 4, .n = L, .k = K },
    .{ .rows = 8, .n = L, .k = K },
    .{ .rows = 17, .n = L, .k = K },
    .{ .rows = 33, .n = L, .k = K },
    .{ .rows = 65, .n = L, .k = K },
};

const Experts = struct {
    tiled: bool,
    route: abi.RouteArgs = .{},
    logits: u64 = 0,
    bias: u64 = 0,
    table: u64 = 0,
    weights: u64 = 0,
    ids: u64 = 0,
    expected: []u32 = &.{},
    offsets: u64 = 0,
    tiles: u64 = 0,
    ntiles: u64 = 0,
    sorted: u64 = 0,
    where: u64 = 0,
    x: u64 = 0,
    act: u64 = 0,
    mid: u64 = 0,
    norm: u64 = 0,
    y: u64 = 0,

    pub fn spec(d: Experts, full: bool) c.Spec {
        return .{
            .name = if (d.tiled) "nc_router_topk, plan, gather, MXFP4 WMMA and combine" else "nc_router_topk, MXFP4 GEMV and combine",
            .accum = .f32,
            .out = .bf16,
            .depth = t.reductionDepth,
            .ops = 8,
            .tiles = .{ .{ .size = 16 }, .{}, .{} },
            .served = if (full) &shapes else shapes[0..4],
        };
    }

    fn tables(s: *Scene) !u64 {
        // W1 selects alternating input columns. Each W2 quartet is [1,1,-1,1], negated on odd experts.
        const first = try s.array(u8, K * L / 2, 0);
        for (0..K) |j| first[j * (L / 2)] = if (j % 2 == 0) 0x02 else 0x20;
        const w1p = try s.input(first);
        const w1s = try s.input(try s.array(u8, K * L / 32, 127));
        const second = try s.a.alloc(u8, L * K / 2);
        const scale = try s.a.alloc(u8, L * K / 32);
        for (scale, 0..) |*x, i| x.* = if (s.fill == .stress) 143 else @intCast(127 + (i / (K / 32)) % 3);
        const w2s = try s.input(scale);
        var w2p: [2]u64 = undefined;
        for (&w2p, 0..) |*p, sign| {
            const flip: u8 = if (sign != 0 and s.fill != .stress) 0x88 else 0;
            for (second, 0..) |*v, i| v.* = @as(u8, if (i % 2 == 0) 0x22 else 0x2a) ^ flip;
            p.* = try s.input(second);
        }
        var entries: [512]abi.ExpertPtrs = undefined;
        for (&entries, 0..) |*e, i| e.* = .{ .w1p = w1p, .w1s = w1s, .w2p = w2p[i % 2], .w2s = w2s };
        return s.input(&entries);
    }

    pub fn prepare(d: *Experts, s: *Scene, rng: std.Random) !bool {
        const rows: u32 = @intCast(s.shape.rows);
        const n = rows * picks;
        const stress = s.fill == .stress;
        const x = try s.array(u16, rows * L, 0);
        const logits = try s.array(f32, rows * 512, -64);
        d.expected = try s.a.alloc(u32, n);
        d.y = try s.output(rows * L, .bf16);
        d.route = .{ .routed_scale = if (stress) 1 else 3.16 };
        for (0..rows) |r| {
            const first: u32 = if (r % 2 == 0) 0 else 493;
            for (0..picks) |rank| {
                const id = first + 2 * rank;
                logits[r * 512 + id] = 0;
                d.expected[r * picks + rank] = @intCast(id);
            }
            // The first projection squares these after bf16(16 * tanh(x / 16)).
            x[r * L] = bits(1);
            x[r * L + 1] = bits(if (stress) 0x1p-6 else @as(f32, @floatFromInt(rng.intRangeAtMost(u8, 1, 4))) / 64);
            const z: f64 = t.val(x[r * L + 1]);
            const small = bf(16 * std.math.tanh(z / 16));
            const dot = bf(small * small) * (K / 2);
            const sign: f64 = if (first == 0 or stress) 1 else -1;
            const y = s.want[r * L ..][0..L];
            var ss: f64 = 0;
            for (y, 0..) |*v, j| {
                const scale: f64 = if (stress) 65536 else t.float(@as(usize, 1) << @intCast(j % 3));
                v.* = bf(bf(dot * sign * scale) * d.route.routed_scale);
                ss += v.* * v.*;
            }
            if (!stress) for (y) |*v| {
                v.* /= @sqrt(ss / L + 1e-5);
            };
        }
        if (s.fill == .nonfinite) {
            logits[0] = std.math.nan(f32);
            logits[512 + 493] = std.math.inf(f32);
            logits[2 * 512 + 511] = -std.math.inf(f32);
            // The NaN wins the first tie; the unmodified sigmoid poisons the corresponding weighted sum.
            @memset(s.want[0..L], std.math.nan(f64));
        }
        d.x = try s.input(x);
        d.logits = try s.input(logits);
        d.bias = try s.input(try s.array(f32, 512, 0));
        d.table = try tables(s);
        d.ids = try s.rig.scratch(n * 4);
        d.weights = try s.rig.scratch(n * 4);
        d.act = try s.rig.scratch(n * K * 2);
        d.mid = try s.rig.scratch(n * L * 2);
        d.norm = if (stress) 0 else try s.input(try s.array(u16, L, bits(1)));
        if (d.tiled) {
            d.sorted = try s.rig.scratch(n * L * 2);
            d.where = try s.rig.scratch(n * 4);
            d.offsets = try s.rig.scratch(513 * 4);
            d.ntiles = try s.rig.scratch(4);
            d.tiles = try s.rig.scratch(abi.tileCapacity(rows) * @sizeOf(abi.XpTile));
        }
        return true;
    }

    pub fn simulate(_: Experts, _: *Scene, acc: c.Accum, order: t.g.Order, out: []f64) !void {
        // Activation [1,2^-12] times scale 2^16. The exact dot is 32768 in all three orders.
        var terms: [K]f64 = undefined;
        for (&terms, 0..) |*x, i| x.* = switch (i % 4) {
            0 => 65536,
            2 => -65536,
            else => 16,
        };
        const value = bf(t.sumIn(acc, order, &terms));
        const weighted: [picks]f64 = @splat(value / picks);
        @memset(out, bf(t.sumIn(acc, order, &weighted)));
    }

    pub fn run(d: Experts, s: *Scene) !void {
        const rows: u32 = @intCast(s.shape.rows);
        const a = abi.XpArgs.w1(rows);
        const b = abi.XpArgs.w2(rows);
        const stream = s.rig.s;
        const o = s.ops;
        try o.run(.nc_router_topk, stream, Grid.router(rows), .{ d.logits, d.bias, d.ids, d.weights, d.route });
        const ids = try s.rig.bytes(d.ids, d.expected.len * 4);
        if (!std.mem.eql(u8, t.bytes(d.expected), ids)) return error.NemochonkRoutingMismatch;
        if (d.tiled) {
            try o.run(.nc_route_plan, stream, Grid.route_plan, .{ d.ids, d.offsets, d.tiles, d.ntiles, a });
            try o.run(.nc_xp_gather_x, stream, Grid.gather_x, .{ d.x, d.ids, d.offsets, d.where, d.sorted, a });
            try o.run(.nc_xp_w1_wmma, stream, Grid.xp(.w1, rows, true), .{ d.sorted, d.table, d.tiles, d.ntiles, d.act, a });
            try o.run(.nc_xp_w2_wmma, stream, Grid.xp(.w2, rows, true), .{ d.act, d.table, d.tiles, d.ntiles, d.mid, b });
        } else {
            try o.run(.nc_xp_w1, stream, Grid.xp(.w1, rows, false), .{ d.x, d.table, d.ids, d.act, a });
            try o.run(.nc_xp_w2, stream, Grid.xp(.w2, rows, false), .{ d.act, d.table, d.ids, d.mid, b });
        }
        try o.run(.nc_xp_w2_combine, stream, Grid.row(rows), .{ d.mid, d.where, d.weights, d.norm, d.y, b, 1e-5 });
    }
};

const Swi = struct {
    gate: u64 = 0,
    up: u64 = 0,
    out: u64 = 0,

    pub fn spec(_: Swi, _: bool) c.Spec {
        return .{
            .name = "nc_xp_w1_swiglu paired projection",
            .accum = .none,
            .out = .bf16,
            .depth = t.dotDepth,
            .ops = 4,
            .served = &.{.{ .rows = 1, .n = 4096, .k = 1 }},
        };
    }

    pub fn prepare(d: *Swi, s: *Scene, rng: std.Random) !bool {
        const n = s.shape.rows * K;
        const gate = try s.a.alloc(u16, n);
        const up = try s.a.alloc(u16, n);
        for (gate, up) |*x, *y| {
            x.* = bits(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -8, 8))) / 2);
            y.* = bits(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -16, 16))) / 8);
        }
        if (s.fill == .nonfinite) t.plant(gate, K);
        d.gate = try s.input(gate);
        d.up = try s.input(up);
        d.out = try s.output(n, .bf16);
        if (s.alias) d.out = s.writable(d.gate);
        for (s.want, gate, up) |*v, gx, y| {
            const x: f64 = t.val(gx);
            v.* = bf(x / (1 + @exp(-x))) * t.val(y);
        }
        return true;
    }

    pub fn run(d: Swi, s: *Scene) !void {
        const count = s.want.len;
        try s.ops.run(.nc_xp_w1_swiglu, s.rig.s, Grid.row(@intCast(count / 256)), .{ d.gate, d.up, d.out, count });
    }
};
