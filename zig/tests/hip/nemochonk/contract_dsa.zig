const std = @import("std");
const t = @import("trial.zig");
const c = t.c;
const Scene = t.Scene;
const nc = @import("nemochonk_ops");
const abi = t.abi;
const Grid = t.Grid;
const bits = t.bits;

pub fn cases(s: *t.Suite) !void {
    try @import("differential.zig").run(s, "dsa tree and commit", @import("contract_tree.zig").dsa);
    for (std.enums.values(Dsa.Kind)) |kind| try s.add(Dsa{ .kind = kind });
    try s.control(Dsa{ .kind = .dense }, "tf_nc_dsa_kv_ix_write KV aliases a read-only prefix");
}

const heads = 16;
const width = 256;
const qcols = heads * width;
const topk = 2048;
const ix_width = 128;
const ix_bytes = @sizeOf(abi.IndexKey);
const kv_bytes = width * 4;
const dense = [_]c.Shape{
    .{ .rows = 1, .n = qcols, .k = 128 },
    .{ .rows = 7, .n = qcols, .k = 128 },
};
const sparse = [_]c.Shape{
    .{ .rows = 1, .n = qcols, .k = topk },
    .{ .rows = 16, .n = qcols, .k = topk },
};
const prompt = [_]c.Shape{
    .{ .rows = 17, .n = qcols, .k = topk },
    .{ .rows = 33, .n = qcols, .k = topk },
    .{ .rows = 65, .n = qcols, .k = topk },
};

/// The oracle averages V over a tied prefix and higher-scoring appended keys, checking both cutoff and output.
const Dsa = struct {
    const Kind = enum { dense, direct, prefill, split };
    kind: Kind,
    rows: u32 = 0,
    prefix: u32 = 0,
    args: abi.DsaArgs = undefined,
    desc: abi.DsaState = undefined,
    refs: abi.Index.Refs = undefined,
    qkv: u64 = 0,
    raw: []u16 = &.{},
    scale: u64 = 0,
    bias: u64 = 0,
    cache: []u16 = &.{},
    partial: u64 = 0,
    y: u64 = 0,

    pub fn spec(d: Dsa, full: bool) c.Spec {
        const shapes: []const c.Shape = switch (d.kind) {
            .dense => &dense,
            .direct, .split => &sparse,
            .prefill => &prompt,
        };
        return .{
            .name = switch (d.kind) {
                .dense => "tf_nc_dsa_kv_ix_write, dense MQA and overlapping compaction",
                .direct => "tf_nc_dsa_ix_scores, topk and sparse MQA direct",
                .prefill => "tf_nc_dsa_ix_topk and sparse MQA prefill",
                .split => "tf_nc_dsa_ix_topk striped selection, split MQA and merge",
            },
            .accum = .f32,
            .out = .bf16,
            .depth = t.dotDepth,
            .ops = 4,
            .served = if (full) shapes else shapes[0..1],
        };
    }

    fn keyValue(i: usize, rng: std.Random, stress: bool) u16 {
        return bits(if (stress) switch (i % 4) {
            0 => 65536,
            2 => -65536,
            else => 1,
        } else @floatFromInt(rng.intRangeAtMost(i32, -4, 4)));
    }

    fn ixValue(r: usize, j: usize) bool {
        // Flip up to 30 pairs. Each key has zero mean and a distinct positive dot within a burst.
        return (j % 2 == 0) != (j / 2 < r % 31);
    }

    pub fn prepare(d: *Dsa, s: *Scene, rng: std.Random) !bool {
        d.rows = @intCast(if (d.kind == .prefill) @max(17, s.shape.rows) else s.shape.rows);
        d.prefix = switch (d.kind) {
            .dense => 127,
            .split => 8192,
            else => topk,
        };
        const stride = d.prefix + d.rows;
        d.args = .{
            .rows = d.rows,
            .slot_keys = stride,
            .use_sparse = @intFromBool(d.kind != .dense),
            .splits = if (d.kind == .split) abi.max_splits else 1,
        };
        const stress = s.fill == .stress;
        d.cache = try s.array(u16, stride * 2 * width, 0);
        for (0..d.prefix) |k| {
            const v = keyValue(k, rng, stress);
            @memset(d.cache[k * 2 * width + width ..][0..width], v);
        }
        d.raw = try s.array(u16, d.rows * abi.dsa_stride, 0);
        const query = try s.a.alloc(u16, d.rows * 4 * ix_width);
        const mr = try s.a.alloc(abi.DsaRow, d.rows);
        for (query, 0..) |*x, j| {
            const gain: f32 = @floatFromInt(1 + j / (4 * ix_width) % 8);
            x.* = bits(if (j % 2 == 0) gain else -gain);
        }
        for (mr, 0..) |*row, i| {
            row.* = .{ .slot = 0, .pos = @intCast(d.prefix + i) };
            const kv = d.raw[i * abi.dsa_stride + qcols ..][0 .. 2 * width + ix_width];
            const v = if (stress) keyValue(s.shape.k - 1 - i, rng, true) else bits(@floatFromInt((i + 1) * 32));
            @memset(kv[width .. 2 * width], v);
            if (s.fill == .nonfinite and i < 3) kv[width + i] = bits(switch (i) {
                0 => std.math.nan(f32),
                1 => std.math.inf(f32),
                else => -std.math.inf(f32),
            });
            for (kv[2 * width ..], 0..) |*x, j| x.* = bits(if (ixValue(i, j)) 1 else -1);
        }
        d.qkv = try s.input(d.raw);
        d.scale = try s.input(try s.array(u16, ix_width, bits(1.0078125)));
        d.bias = try s.input(try s.array(u16, ix_width, 0));
        d.desc = .{
            .slot_keys = stride,
            .kv = if (s.alias) s.writable(try s.input(d.cache)) else try s.rig.scratch(stride * kv_bytes),
            .ix = try s.rig.scratch(stride * ix_bytes),
        };
        d.refs = .{
            .q_ix = try s.input(query),
            .w_ix = try s.input(try s.array(u16, d.rows * 4, bits(1))),
            .ix = d.desc.ix,
            .mrows = try s.input(mr),
            .scores = try s.rig.scratch(d.rows * stride * 4),
            .idx = try s.rig.scratch(d.rows * topk * 4),
            .scratch = try s.rig.scratch(d.rows * abi.topk_scratch),
        };
        d.partial = try s.rig.scratch(d.rows * heads * d.args.splits * (width + 2) * 4);
        d.y = try s.output(d.rows * qcols, .bf16);
        try d.simulate(s, .none, .sequential, s.want);
        return true;
    }

    pub fn simulate(d: Dsa, s: *Scene, acc: c.Accum, order: t.g.Order, out: []f64) !void {
        var terms: [topk]f64 = undefined;
        for (0..d.rows) |r| {
            const n = @min(topk, d.prefix + r + 1);
            const first = n - r - 1;
            for (terms[0..first], 0..) |*v, k| v.* = t.val(d.cache[k * 2 * width + width]);
            for (terms[first..n], 0..) |*v, k| v.* = t.val(d.raw[k * abi.dsa_stride + qcols + width + 3]);
            const mean = t.sumIn(acc, order, terms[0..n]) / t.float(n);
            const row = out[r * qcols ..][0..qcols];
            @memset(row, mean);
            if (s.fill == .nonfinite) {
                for (0..heads) |h| for (0..@min(r + 1, 3)) |j| {
                    row[h * width + j] = t.val(d.raw[j * abi.dsa_stride + qcols + width + j]);
                };
            }
        }
    }

    fn checkIndex(d: Dsa, s: *Scene) !void {
        // Check the FP32 scores before the next download reuses the rig's readback buffer.
        const scores = try s.rig.bytes(d.refs.scores, d.rows * d.args.slot_keys * 4);
        for (0..d.rows) |r| {
            const gain: f32 = @floatFromInt(1 + r % 8);
            for (0..r + 1) |k| {
                const terms: f32 = @floatFromInt(ix_width - 4 * (k % 31));
                const dot = terms * 1.0078125 * gain;
                var score: f32 = 0;
                for (0..4) |_| score = @mulAdd(f32, 0.04419417382415922, dot, score);
                const at = (r * d.args.slot_keys + d.prefix + k) * 4;
                if (std.mem.readInt(u32, scores[at..][0..4], .little) != @as(u32, @bitCast(score)))
                    return error.NemochonkIndexScore;
            }
        }
        const idx = try s.rig.bytes(d.refs.idx, d.rows * topk * 4);
        for (0..d.rows) |r| {
            const first = topk - r - 1;
            for (0..topk) |j| {
                const expected = if (j < first) j else d.prefix + j - first;
                const at = (r * topk + j) * 4;
                if (std.mem.readInt(u32, idx[at..][0..4], .little) != expected) return error.NemochonkTopkOrder;
            }
        }
    }

    fn checkCompact(d: Dsa, s: *Scene) !void {
        if (d.rows < 3) return;
        try s.ops.compact(s.rig.s, d.desc, .{
            .slot = 0,
            .slot_keys = d.desc.slot_keys,
            .base = d.prefix,
            .kept = 2,
            .keep_path = 0x20,
        });
        const after = d.prefix + 1;
        const kv = try s.rig.bytes(d.desc.kv + after * kv_bytes, kv_bytes);
        const src = d.raw[2 * abi.dsa_stride + qcols ..][0 .. 2 * width];
        if (!std.mem.eql(u8, kv, t.bytes(src))) return error.NemochonkKvCompaction;
        const ix = try s.rig.bytes(d.desc.ix + after * ix_bytes, ix_bytes);
        for (0..ix_width) |j| {
            const v = std.mem.readInt(u16, ix[2 * j ..][0..2], .little);
            if (v != @as(u16, if (ixValue(2, j)) 0x3f81 else 0xbf81)) return error.NemochonkIxCompaction;
        }
    }

    pub fn run(d: Dsa, s: *Scene) !void {
        const stream = s.rig.s;
        const grid = Grid.row(d.rows);
        const o = s.ops;
        const kv = d.desc.kv;
        const mr = d.refs.mrows;
        try s.rig.put(kv, t.bytes(d.cache));
        try o.run(.tf_nc_dsa_kv_ix_write, stream, grid, .{ d.qkv, kv, d.scale, d.bias, d.desc.ix, mr, d.args });
        if (d.kind != .dense) {
            const index = try abi.Index.init(d.args, d.desc.slot_keys);
            if (index.striped != (d.kind == .split)) return error.BadIndexFixture;
            try o.select(stream, index, d.refs);
            try d.checkIndex(s);
        }
        switch (d.kind) {
            .direct, .dense => try o.run(.tf_nc_dsa_mqa_direct, stream, grid, .{ d.qkv, kv, mr, d.refs.idx, d.y, d.args }),
            .prefill => try o.run(.tf_nc_dsa_mqa_prefill, stream, grid, .{ d.qkv, kv, mr, d.refs.idx, d.y, d.args }),
            .split => {
                try o.run(.tf_nc_dsa_mqa_attend, stream, Grid.attend(d.rows, d.args.splits), .{
                    d.qkv, kv, mr, d.refs.idx, d.partial, d.args,
                });
                try o.run(.tf_nc_dsa_mqa_merge, stream, Grid.merge(d.rows), .{ d.partial, d.y, d.args });
            },
        }
        try d.checkCompact(s);
    }
};
