//! Dense dots use a float64 reference. Wide reads model the intermediate BF16 round separately.
const std = @import("std");
const t = @import("trial.zig");
const c = t.c;
const Scene = t.Scene;
const Grid = t.Grid;
const abi = t.abi;
const val = t.val;
const bits = t.bits;
const bf = t.rounded;

pub fn cases(s: *t.Suite) !void {
    try @import("differential.zig").run(s, "dense 2..16 rows", @import("contract_decode.zig").dense);
    for (std.enums.values(Dot.Kind)) |kind| try s.add(Dot{ .kind = kind });
    for (std.enums.values(Norm.Kind)) |kind| try s.add(Norm{ .kind = kind });
    try s.control(Norm{ .kind = .rms }, "nc_rms_norm output aliases X");
}

fn dyadic(rng: std.Random) u16 {
    return bits(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -8, 8))) / 8.0);
}

const narrow = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 768 },
    .{ .rows = 7, .n = 64, .k = 3072 },
};
const dots = narrow ++ [_]c.Shape{
    .{ .rows = 33, .n = 80, .k = 3072 },
    .{ .rows = 8, .n = 64, .k = 4096 },
    .{ .rows = 4, .n = 64, .k = 1536 },
};
const panels = dots ++ [_]c.Shape{
    .{ .rows = 128, .n = 128, .k = 768 },
    .{ .rows = 144, .n = 144, .k = 256 },
    .{ .rows = 129, .n = 144, .k = 256 },
    .{ .rows = 144, .n = 144, .k = 96 },
    .{ .rows = 176, .n = 128, .k = 192 },
    .{ .rows = 48, .n = 24, .k = 3072 },
    .{ .rows = 32, .n = 72, .k = 3072 },
};
const Dot = struct {
    const Kind = enum { bf16, f32, bf16_wmma, f32_wmma, head, head_lut };
    kind: Kind,
    x: u64 = 0,
    w: u64 = 0,
    lut: u64 = 0,
    y: u64 = 0,
    d: abi.DenseArgs = undefined,

    fn matrix(d: Dot) bool {
        return d.kind == .bf16_wmma or d.kind == .f32_wmma;
    }
    fn elem(d: Dot) c.Elem {
        return if (d.kind == .bf16 or d.kind == .bf16_wmma) .bf16 else .f32;
    }

    pub fn spec(d: Dot, full: bool) c.Spec {
        return .{
            .name = switch (d.kind) {
                .bf16 => "nc_dense_bf16",
                .f32 => "nc_dense_f32",
                .bf16_wmma => "nc_dense_bf16_wmma",
                .f32_wmma => "nc_dense_f32_wmma",
                .head => "nc_lm_head",
                .head_lut => "nc_lm_head remapped",
            },
            .accum = .f32,
            .out = d.elem(),
            .depth = t.dotDepth,
            .tiles = .{ .{ .size = if (d.matrix()) 16 else 8 }, .{ .size = 64, .step = 16, .min = 16 }, .{} },
            .served = if (!full) &narrow else if (d.matrix()) &panels else &dots,
        };
    }

    pub fn prepare(d: *Dot, s: *Scene, rng: std.Random) !bool {
        const sh = s.shape;
        const x = try s.a.alloc(u16, sh.rows * sh.k);
        const w = try s.a.alloc(u16, sh.n * sh.k);
        const ids = try s.a.alloc(u32, sh.n);
        for (ids, 0..) |*id, n| id.* = @intCast(if (d.kind == .head_lut) sh.n - n - 1 else n);
        for (x, 0..) |*v, i| v.* = if (s.fill != .stress) dyadic(rng) else bits(if (i % 2 == 0) 256 else 1);
        for (w, 0..) |*v, i| v.* = if (s.fill != .stress) dyadic(rng) else bits(switch (i % 4) {
            0 => 256,
            2 => -256,
            else => 1,
        });
        if (s.fill == .nonfinite) t.plant(x, sh.k);
        d.x = try s.input(x);
        d.w = try s.input(w);
        d.lut = if (d.kind == .head_lut) try s.input(ids) else 0;
        d.y = try s.output(sh.rows * sh.n, d.elem());
        d.d = .{
            .K = @intCast(sh.k),
            .N = @intCast(sh.n),
            .rows = @intCast(sh.rows),
            .x_stride = @intCast(sh.k),
            .y_stride = @intCast(sh.n),
        };
        // WMMA can leave a rounding residual after cancellation. Gate 3 needs sum(abs(x*w)), not abs(sum(x*w)).
        if (d.matrix()) s.mag = try s.a.alloc(f64, s.want.len);
        for (s.want, 0..) |*out, i| {
            const row = i / sh.n;
            const col = ids[i % sh.n];
            var total: f64 = 0;
            var magnitude: f64 = 0;
            for (x[row * sh.k ..][0..sh.k], w[col * sh.k ..][0..sh.k]) |u, v| {
                const term = @as(f64, val(u)) * val(v);
                total += term;
                magnitude += @abs(term);
            }
            out.* = total;
            if (s.mag) |mag| mag[i] = magnitude;
        }
        return true;
    }

    pub fn simulate(_: Dot, s: *Scene, acc: c.Accum, order: t.g.Order, out: []f64) !void {
        const terms = try s.a.alloc(f64, s.shape.k);
        for (terms, 0..) |*v, i| v.* = switch (i % 4) {
            0 => 65536,
            2 => -65536,
            else => 1,
        };
        @memset(out, t.sumIn(acc, order, terms));
    }

    pub fn run(d: Dot, s: *Scene) !void {
        const grid = Grid.dense(d.d, d.matrix());
        const stream = s.rig.s;
        switch (d.kind) {
            .bf16 => try s.ops.run(.nc_dense_bf16, stream, grid, .{ d.x, d.w, d.y, d.d }),
            .f32 => try s.ops.run(.nc_dense_f32, stream, grid, .{ d.x, d.w, d.y, d.d }),
            .bf16_wmma => try s.ops.run(.nc_dense_bf16_wmma, stream, grid, .{ d.x, d.w, d.y, d.d }),
            .f32_wmma => try s.ops.run(.nc_dense_f32_wmma, stream, grid, .{ d.x, d.w, d.y, d.d }),
            .head, .head_lut => try s.ops.run(.nc_lm_head, stream, grid, .{ d.x, d.w, d.lut, d.y, d.d }),
        }
    }
};

test "NemoChonk gate: cancelling WMMA dots retain the magnitude of their terms" {
    const nc = @import("nemochonk_ops");
    const r = nc.testing.runtime();
    var rig: t.Rig = .{ .a = std.testing.allocator, .r = &r, .s = .{ .r = &r, .handle = null } };
    defer rig.deinit();
    const unused: nc.Ops = undefined;
    for ([_]Dot.Kind{ .bf16_wmma, .f32_wmma }, [_]usize{ 853, 1864 }, [_]f64{ 229, 852.34375 }) |kind, index, l1| {
        var d: Dot = .{ .kind = kind };
        const spec = d.spec(true);
        // Preserve the original cancellation inputs independently of the order of new panel cases.
        const i: usize = if (kind == .bf16_wmma) 6 else 2;
        const shape: c.Shape = if (kind == .bf16_wmma) .{ .rows = 33, .n = 64, .k = 768 } else dots[2];
        var prng = std.Random.DefaultPrng.init(t.g.inputSeed(0x6e616e6f, spec.name, null) + i);
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        var scene: Scene = .{
            .a = arena.allocator(),
            .rig = &rig,
            .ops = &unused,
            .shape = shape,
            .fill = .random,
            .alias = false,
        };
        try std.testing.expect(try d.prepare(&scene, prng.random()));
        try std.testing.expectEqual(0, scene.want[index]);
        const mag = scene.mag orelse return error.MissingDotMagnitude;
        try std.testing.expectEqual(l1, mag[index]);
        rig.reset();
    }
}

const norms = [_]c.Shape{
    .{ .rows = 1, .n = 3072, .k = 3072 },
    .{ .rows = 17, .n = 3072, .k = 3072 },
};
const Norm = struct {
    const Kind = enum { rms, wide, mtp };
    kind: Kind,
    x: u64 = 0,
    w: u64 = 0,
    ids: u64 = 0,
    u: u64 = 0,
    extra: u64 = 0,
    stream: u64 = 0,
    y: u64 = 0,
    table: []u16 = &.{},
    mixed: []f64 = &.{},
    args: abi.WideFastArgs = undefined,

    pub fn spec(d: Norm, full: bool) c.Spec {
        return .{
            .name = switch (d.kind) {
                .rms => "nc_rms_norm",
                .wide => "nc_embed_wide, write, dual read and write-read",
                .mtp => "nc_wide_write_read MTP add and add-extra",
            },
            .accum = .f32,
            .depth = t.reductionDepth,
            .out = .bf16,
            .ops = 5,
            .served = if (full) &norms else norms[0..1],
            .sums = .{ .bf16 = 0, .why = "uniform squares can hide bf16 sums behind the final bf16 rounding" },
        };
    }

    fn columns(d: Norm) usize {
        return switch (d.kind) {
            .rms => 1,
            .mtp => 2,
            .wide => 4,
        };
    }

    pub fn prepare(d: *Norm, s: *Scene, rng: std.Random) !bool {
        const n = s.shape.n;
        const count = n * s.shape.rows;
        const table = try s.a.alloc(u16, count);
        const u = try s.a.alloc(u16, count);
        const ex = try s.a.alloc(u16, count);
        const ids = try s.a.alloc(u32, s.shape.rows);
        const stress = s.fill == .stress;
        for (ids, 0..) |*id, i| id.* = @intCast(if (d.kind == .wide) ids.len - 1 - i else i);
        for (table, u, ex) |*x, *v, *e| {
            x.* = if (stress) bits(512) else dyadic(rng);
            v.* = if (stress) 0 else dyadic(rng);
            e.* = if (stress) 0 else dyadic(rng);
        }
        if (s.fill == .nonfinite) t.plant(table, n);
        d.table = table;
        d.w = try s.input(try s.array(u16, n, bits(1)));
        d.x = try s.input(table);
        d.ids = try s.input(ids);
        d.u = try s.input(u);
        d.extra = try s.input(ex);
        d.stream = try s.rig.scratch(3 * count * 2);
        d.y = try s.output(count * d.columns(), .bf16);
        if (s.alias) d.y = s.writable(d.x);
        d.args = .{
            .rows = @intCast(s.shape.rows),
            .flags = 3,
            .ww = .{ 1, 0.5, 0.75 },
            .rt = .{ 0.5, 1, 0.25 },
            .f1 = .{ 0.5, 0.25, 0.25 },
            .f2 = .{ 0.125, 0.25, 0.625 },
        };
        d.mixed = try s.a.alloc(f64, s.want.len);
        for (0..count) |i| {
            const a = d.args;
            const x: f64 = val(table[ids[i / n] * n + i % n]);
            const update: f64 = val(u[i]);
            const both = bf(update + val(ex[i]));
            switch (d.kind) {
                .rms => d.mixed[i] = x,
                .mtp => {
                    d.mixed[i] = bf(x + update);
                    d.mixed[i + count] = bf(d.mixed[i] + both);
                },
                .wide => {
                    var v: [3]f64 = @splat(x);
                    for (0..2) |stage| {
                        for (&v, a.ww, a.rt) |*z, ww, rt| z.* = bf(z.* * rt + both * ww);
                        for ([_][3]f32{ a.f1, a.f2 }, 0..) |f, j| {
                            d.mixed[(stage * 2 + j) * count + i] = bf(v[0] * f[0] + v[1] * f[1] + v[2] * f[2]);
                        }
                    }
                },
            }
        }
        try d.simulate(s, .none, .sequential, s.want);
        return true;
    }

    pub fn simulate(d: Norm, s: *Scene, acc: c.Accum, order: t.g.Order, out: []f64) !void {
        const n = s.shape.n;
        const terms = try s.a.alloc(f64, n);
        for (0..out.len / n) |r| {
            const src = d.mixed[r * n ..][0..n];
            for (terms, src) |*v, x| v.* = x * x;
            const inv = 1 / @sqrt(t.sumIn(acc, order, terms) / t.float(n) + d.args.eps);
            for (out[r * n ..][0..n], src) |*y, x| y.* = x * inv;
        }
    }

    pub fn run(d: Norm, s: *Scene) !void {
        const rows = d.args.rows;
        const grid = Grid.row(rows);
        const stride = 2 * s.shape.n * rows;
        const stream = s.rig.s;
        switch (d.kind) {
            .rms => try s.ops.run(.nc_rms_norm, stream, grid, .{ d.x, d.w, d.y, .{} }),
            .mtp => {
                try s.rig.put(d.stream, t.bytes(d.table));
                try s.ops.run(.nc_wide_write_read, stream, grid, .{ d.stream, d.u, 0, d.w, d.y, 0, 0, .{ .rows = rows, .flags = 4 } });
                try s.ops.run(.nc_wide_write_read, stream, grid, .{ d.stream, d.u, d.extra, d.w, d.y + stride, 0, 0, .{ .rows = rows, .flags = 5 } });
            },
            .wide => {
                try s.ops.run(.nc_embed_wide, stream, grid, .{ d.ids, d.x, d.stream, d.args.D, rows });
                try s.ops.run(.nc_wide_write, stream, grid, .{ d.stream, d.u, d.extra, d.args });
                try s.ops.run(.nc_wide_read_norm, stream, grid, .{ d.stream, d.w, d.y, d.w, d.y + stride, d.args });
                try s.ops.run(.nc_wide_write_read, stream, grid, .{
                    d.stream, d.u, d.extra, d.w, d.y + 2 * stride, d.w, d.y + 3 * stride, d.args,
                });
            },
        }
    }
};
