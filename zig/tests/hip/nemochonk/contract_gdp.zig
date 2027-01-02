const std = @import("std");
const t = @import("trial.zig");
const c = t.c;
const Scene = t.Scene;
const nc = @import("nemochonk_ops");
const abi = t.abi;
const Grid = t.Grid;
const bits = t.bits;

pub fn cases(s: *t.Suite) !void {
    try @import("differential.zig").run(s, "gdp tree and commit", @import("contract_tree.zig").gdp);
    for (std.enums.values(Gdp.Kind)) |kind| try s.add(Gdp{ .kind = kind });
    try s.control(Gdp{ .kind = .tree }, "tf_nc_gdp_dec S aliases a read-only state");
}

const heads = 24;
const dk = 128;
const dv = 64;
const cols = 704;
const width = heads * dv;
const qcols = heads * dk;
const kcols = qcols * 3;
const vcols = width * 3;
const gate_start = qcols + kcols + vcols;
const history_bytes = heads * 3 * cols * 2;
const state_bytes = width * dk * 4;
const panels = [_]c.Shape{
    .{ .rows = 32, .n = width, .k = dv },
    .{ .rows = 41, .n = width, .k = dv },
    .{ .rows = 42, .n = width, .k = dv },
};
const verify = [_]c.Shape{
    .{ .rows = 5, .n = width, .k = dv },
    .{ .rows = 16, .n = width, .k = dv },
};

/// Disjoint K columns isolate all three updates: each accepted value contributes exactly half on its own coordinate.
const Gdp = struct {
    const Kind = enum { tree, wy };
    kind: Kind,
    rows: u32 = 0,
    x: u64 = 0,
    y: u64 = 0,
    g: abi.GdpState = undefined,
    w: abi.GdpWeights = undefined,
    seg: u64 = 0,
    replay: u64 = 0,
    chunk: abi.GdpChunkArgs = undefined,
    tmp: u64 = 0,
    u: u64 = 0,
    zero: []const u8 = &.{},
    raw: []u16 = &.{},
    gated: []f64 = &.{},

    pub fn spec(d: Gdp, full: bool) c.Spec {
        return .{
            .name = if (d.kind == .wy) "tf_nc_gdp_chunk_qkv, wy, recur and onorm" else "tf_nc_gdp_dec tree and accepted-row replay",
            .accum = .f32,
            .out = .bf16,
            .depth = t.reductionDepth,
            .ops = 6,
            .served = switch (d.kind) {
                .tree => if (full) &verify else verify[0..1],
                .wy => if (full) &panels else panels[0..1],
            },
            .sums = .{ .bf16 = 0, .why = "bf16 may hide a rounded variance under its final normalization" },
        };
    }

    fn taps(s: *Scene, n: usize) !u64 {
        const data = try s.array(u16, 4 * n, 0);
        for (0..n) |i| data[4 * i + 3] = bits(1);
        return s.input(data);
    }

    fn setup(d: *Gdp, s: *Scene) !void {
        const log = abi.log_rows * heads;
        d.zero = try s.array(u8, state_bytes, 0);
        d.g = .{
            .S = if (s.alias) s.writable(try s.input(d.zero)) else try s.rig.scratch(state_bytes),
            .conv = try s.rig.scratch(history_bytes),
            .log_g = try s.rig.scratch(log * 4),
            .log_k = try s.rig.scratch(log * 3 * dk * 4),
            .log_u = try s.rig.scratch(log * 3 * dv * 4),
            .log_x = try s.rig.scratch(log * cols * 2),
        };
        d.w = .{
            .conv_q = try taps(s, qcols),
            .conv_k = try taps(s, kcols),
            .conv_v = try taps(s, vcols),
            .A_log = try s.input(try s.array(u16, heads, 0)),
            .dt_bias = try s.input(try s.array(u16, heads, 0)),
            .o_norm = try s.input(try s.array(u16, width, bits(1))),
        };
        if (d.kind == .wy) {
            const panel = try nc.plan.gdpChunkArgs(d.rows, 0);
            d.chunk = panel.args;
            d.tmp = try s.rig.scratch(panel.total_bytes);
            d.u = try s.rig.scratch(d.rows * width * 4);
        } else {
            d.g.tree_S = try s.rig.scratch(15 * state_bytes);
            d.g.tree_conv = try s.rig.scratch(15 * history_bytes);
            var parents: [abi.log_rows]i32 = @splat(-1);
            var mr: [abi.log_rows]abi.DsaRow = undefined;
            var seg: abi.GdpSeg = undefined;
            var path: u64 = 0;
            for (1..d.rows) |i| {
                parents[i] = @intCast(i -| 2);
                if (i % 2 == 0) path |= @as(u64, i) << @intCast(i * 2);
            }
            _ = try nc.plan.treeRound(&.{.{}}, abi.log_rows, 0, parents[0..d.rows], &seg, &mr);
            d.seg = try s.input(&[_]abi.GdpSeg{seg});
            d.replay = try s.input(&[_]abi.GdpSeg{.{
                .slot = 0,
                .first = 0,
                .rows = 0,
                .flags = abi.seg_commit,
                .kept = (d.rows + 1) / 2,
                .keep_path = path,
            }});
        }
    }

    pub fn prepare(d: *Gdp, s: *Scene, rng: std.Random) !bool {
        // Keep the WY path above the production crossover even on the gates' short stress rows.
        d.rows = @intCast(if (d.kind == .wy) @max(32, s.shape.rows) else s.shape.rows);
        try d.setup(s);
        d.raw = try s.array(u16, d.rows * abi.gdp_stride, 0);
        d.gated = try s.a.alloc(f64, d.rows * width);
        for (0..d.rows) |r| {
            const raw = d.raw[r * abi.gdp_stride ..][0..abi.gdp_stride];
            for (0..heads) |h| {
                const match = (h + r) % 3;
                raw[h * dk + 3 * r + match] = bits(32);
                // exp(-128) is too small to perturb 1 + exp(d). The decay is exactly one.
                raw[gate_start + width + h] = bits(-128);
                for (0..3) |m| {
                    raw[qcols + (3 * h + m) * dk + 3 * r + m] = bits(32);
                    for (0..dv) |v| {
                        const high = if (s.fill == .stress) v % 2 == 0 else rng.boolean();
                        const i = qcols + kcols + (3 * h + m) * dv + v;
                        raw[i] = bits(if (high) 64 else 32);
                    }
                }
                for (0..dv) |v| {
                    const j = h * dv + v;
                    var gate: f64 = if (s.fill == .stress) 512 else 32;
                    if (s.fill == .nonfinite and h == 0 and v == 0) gate = switch (r) {
                        0 => std.math.nan(f64),
                        1 => std.math.inf(f64),
                        2 => -std.math.inf(f64),
                        else => gate,
                    };
                    raw[gate_start + j] = bits(@floatCast(gate));
                    const value: f64 = t.val(raw[qcols + kcols + (3 * h + match) * dv + v]);
                    const query = 1.0 / @sqrt(@as(f64, dk));
                    d.gated[r * width + j] = t.rounded(value * 0.5 * query) * (gate / (1 + @exp(-gate)));
                }
            }
        }
        d.x = try s.input(d.raw);
        d.y = try s.output(d.gated.len, .bf16);
        try d.simulate(s, .none, .sequential, s.want);
        return true;
    }

    pub fn simulate(d: Gdp, _: *Scene, acc: c.Accum, order: t.g.Order, out: []f64) !void {
        var squares: [dv]f64 = undefined;
        for (0..d.rows * heads) |r| {
            const row = d.gated[r * dv ..][0..dv];
            for (&squares, row) |*x, u| x.* = u * u;
            const inv = 1 / @sqrt(t.sumIn(acc, order, &squares) / dv + 1e-5);
            for (out[r * dv ..][0..dv], row) |*x, u| x.* = u * inv;
        }
    }

    fn check(d: Gdp, s: *Scene) !void {
        const state = try s.rig.bytes(d.g.S, state_bytes);
        for (0..heads) |h| for (0..dv) |v| {
            for (0..dk) |k| {
                const r = k / 3;
                const kept = r < d.rows and (d.kind == .wy or r % 2 == 0);
                const col = qcols + kcols + (h * 3 + k % 3) * dv + v;
                const want: f64 = if (kept) 0.5 * t.val(d.raw[r * abi.gdp_stride + col]) else 0;
                const got = c.read(.f32, state, (h * dv + v) * dk + k);
                if (!(@abs(got - want) <= @abs(want) * 0x1p-20)) return error.NemochonkRecurrentState;
            }
        };
        const conv = try s.rig.bytes(d.g.conv, history_bytes);
        const accepted = if (d.kind == .wy) d.rows else (d.rows + 1) / 2;
        for (0..heads) |h| for (0..3) |i| {
            const r = (accepted + i -| 3) * @as(usize, if (d.kind == .wy) 1 else 2);
            for (0..cols) |j| {
                const col = if (j < dk) h * dk + j else if (j < 4 * dk)
                    qcols + h * 3 * dk + j - dk
                else
                    qcols + kcols + h * 3 * dv + j - 4 * dk;
                const want = if (accepted + i < 3) 0 else d.raw[r * abi.gdp_stride + col];
                const at = ((h * 3 + i) * cols + j) * 2;
                if (std.mem.readInt(u16, conv[at..][0..2], .little) != want) return error.NemochonkConvolutionHistory;
            }
        };
    }

    pub fn run(d: Gdp, s: *Scene) !void {
        const stream = s.rig.s;
        const o = s.ops;
        try s.rig.put(d.g.S, d.zero);
        try s.rig.put(d.g.conv, d.zero[0..history_bytes]);
        if (d.kind == .wy) {
            const a = d.chunk;
            const grid = Grid.gdpChunk(a.nc);
            try o.run(.tf_nc_gdp_chunk_qkv, stream, grid, .{ d.x, d.tmp, d.g, d.w, a });
            try o.run(.tf_nc_gdp_chunk_wy, stream, grid, .{ d.tmp, a });
            try o.run(.tf_nc_gdp_chunk_recur, stream, Grid.gdp_recur, .{ d.x, d.tmp, d.u, d.g, a });
            try o.run(.tf_nc_gdp_onorm, stream, Grid.gdpNorm(d.rows), .{ d.u, d.w.o_norm, d.y, a.eps, a.h_num });
        } else {
            for ([_]u64{ d.seg, d.replay }) |seg|
                try o.run(.tf_nc_gdp_dec, stream, Grid.gdpDecode(1), .{ d.x, d.y, seg, d.g, d.w, .{} });
        }
        try d.check(s);
    }
};
