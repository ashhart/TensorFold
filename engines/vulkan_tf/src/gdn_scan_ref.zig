//! Host model of the Gated DeltaNet prefill scan: the single-row kernel's 32-lane arithmetic and the chunked schedule.
const std = @import("std");

pub const chunk_rows: usize = @import("kernels_gdn_chunk.zig").chunk_rows;

/// Geometry with strides already resolved (the kernels read 0 as the packed default).
pub const Shape = struct {
    nk: usize,
    nv: usize,
    dk: usize,
    dv: usize,
    seq_len: usize,
    qkv_stride: usize,
    a_stride: usize,
    b_stride: usize,
    l2: bool,

    pub fn packedQkvStride(self: Shape) usize {
        return 2 * self.nk * self.dk + self.nv * self.dv;
    }
};

/// Row-major qkv [seq][stride], gates a and b [seq][stride], per-head a_log and dt_bias.
pub const Inputs = struct {
    qkv: []const f32,
    a: []const f32,
    b: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
};

const Lanes = [32]f32;

/// The 32-lane sum as a fixed pairwise tree whose result every lane receives.
pub fn laneSum(v: Lanes) f32 {
    var x = v;
    var width: usize = 16;
    while (width > 0) : (width /= 2) {
        for (0..width) |i| x[i] = x[i] + x[i + width];
    }
    return x[0];
}

/// One row as the scan consumes it: each lane's four q and k slots, the gates and the group's four value columns.
pub const RowIn = struct { q: [4]Lanes, k: [4]Lanes, a: f32, b: f32, v: [4]f32 };

const Head = struct { dk_f: f32, inv_dk: f32, rsqrt_dk: f32, exp_a_log: f32, dt_bias: f32 };

fn normalize(x: *[4]Lanes, dk_f: f32, post: f32) void {
    var part: Lanes = undefined;
    for (0..32) |l| part[l] = @mulAdd(f32, x[0][l], x[0][l], @mulAdd(f32, x[1][l], x[1][l], @mulAdd(f32, x[2][l], x[2][l], x[3][l] * x[3][l])));
    const scale = (1.0 / @sqrt(laneSum(part) / dk_f + 1e-6)) * post;
    for (x) |*slot| {
        for (slot) |*v| v.* = v.* * scale;
    }
}

fn dot4(a: [4]Lanes, b: [4]Lanes) f32 {
    var part: Lanes = undefined;
    for (0..32) |l| part[l] = @mulAdd(f32, a[0][l], b[0][l], @mulAdd(f32, a[1][l], b[1][l], @mulAdd(f32, a[2][l], b[2][l], a[3][l] * b[3][l])));
    return laneSum(part);
}

/// One recurrence row for a four-column group in the emitQkNormalize, emitGates, emitColumnUpdate order.
fn rowStep(h: Head, l2: bool, s: *[4][4]Lanes, row: RowIn, ncols: usize, out: *[4]f32) void {
    var q = row.q;
    var k = row.k;
    if (l2) {
        normalize(&q, h.dk_f, h.inv_dk);
        normalize(&k, h.dk_f, h.rsqrt_dk);
    }
    const shifted = row.a + h.dt_bias;
    const sp = @max(shifted, 0.0) + @log(1.0 + @exp(-@abs(shifted)));
    const forget = @exp(-(h.exp_a_log * sp));
    const mix = 1.0 / (1.0 + @exp(-row.b));
    for (0..ncols) |ci| {
        var t: [4]Lanes = undefined;
        for (0..4) |pi| {
            for (0..32) |l| t[pi][l] = s[ci][pi][l] * forget;
        }
        const corr = (row.v[ci] - dot4(t, k)) * mix;
        for (0..4) |pi| {
            for (0..32) |l| s[ci][pi][l] = @mulAdd(f32, k[pi][l], corr, t[pi][l]);
        }
        out[ci] = dot4(s[ci], q);
    }
}

/// Deliberate schedule mistakes the parity comparison has to catch.
pub const Fault = enum { none, prefetch_next_row, state_reset_per_chunk, lane_swap, gate_previous_row, short_last_chunk };

const Group = struct { vhead: usize, first_v: usize, ncols: usize, khead: usize, head: Head };

fn group(shape: Shape, in: Inputs, vhead: usize, gx: usize) Group {
    const ratio = @max(shape.nv / shape.nk, 1);
    const dk_f: f32 = @floatFromInt(shape.dk);
    return .{
        .vhead = vhead,
        .first_v = gx * 4,
        .ncols = @min(4, shape.dv - gx * 4),
        .khead = vhead / ratio,
        .head = .{ .dk_f = dk_f, .inv_dk = 1.0 / dk_f, .rsqrt_dk = 1.0 / @sqrt(dk_f), .exp_a_log = @exp(in.a_log[vhead]), .dt_bias = in.dt_bias[vhead] },
    };
}

fn loadRow(shape: Shape, in: Inputs, g: Group, r: usize, lane_xor: usize) RowIn {
    var row: RowIn = undefined;
    const base = r * shape.qkv_stride;
    for (0..4) |pi| {
        for (0..32) |l| {
            const d = (l ^ lane_xor) + 32 * pi;
            row.q[pi][l] = if (d < shape.dk) in.qkv[base + g.khead * shape.dk + d] else 0.0;
            row.k[pi][l] = if (d < shape.dk) in.qkv[base + shape.nk * shape.dk + g.khead * shape.dk + d] else 0.0;
        }
    }
    row.a = in.a[r * shape.a_stride + g.vhead];
    row.b = in.b[r * shape.b_stride + g.vhead];
    for (0..4) |ci| {
        row.v[ci] = if (ci < g.ncols) in.qkv[base + 2 * shape.nk * shape.dk + g.vhead * shape.dv + g.first_v + ci] else 0.0;
    }
    return row;
}

fn loadState(shape: Shape, state: []const f32, g: Group, s: *[4][4]Lanes) void {
    s.* = @splat(@splat(@splat(0.0)));
    for (0..g.ncols) |ci| {
        const at = (g.vhead * shape.dv + g.first_v + ci) * shape.dk;
        for (0..4) |pi| {
            for (0..32) |l| {
                if (l + 32 * pi < shape.dk) s[ci][pi][l] = state[at + l + 32 * pi];
            }
        }
    }
}

fn storeState(shape: Shape, state: []f32, g: Group, s: *const [4][4]Lanes) void {
    for (0..g.ncols) |ci| {
        const at = (g.vhead * shape.dv + g.first_v + ci) * shape.dk;
        for (0..4) |pi| {
            for (0..32) |l| {
                if (l + 32 * pi < shape.dk) state[at + l + 32 * pi] = s[ci][pi][l];
            }
        }
    }
}

fn storeOut(shape: Shape, out: []f32, g: Group, r: usize, vals: [4]f32) void {
    for (0..g.ncols) |ci| out[(r * shape.nv + g.vhead) * shape.dv + g.first_v + ci] = vals[ci];
}

/// buildGdnRecurrence on the host: every row read straight from its inputs, state [nv][dv][dk], out [seq][nv][dv].
pub fn scanSingleRow(shape: Shape, in: Inputs, state: []f32, out: []f32) void {
    for (0..shape.nv) |vhead| {
        for (0..(shape.dv + 3) / 4) |gx| {
            const g = group(shape, in, vhead, gx);
            var s: [4][4]Lanes = undefined;
            loadState(shape, state, g, &s);
            for (0..shape.seq_len) |r| {
                var vals: [4]f32 = undefined;
                rowStep(g.head, shape.l2, &s, loadRow(shape, in, g, r, 0), g.ncols, &vals);
                storeOut(shape, out, g, r, vals);
            }
            storeState(shape, state, g, &s);
        }
    }
}

/// buildGdnRecurrenceChunked on the host: a clamped 16-row prefetch into the stash, then the same rows from the stash.
pub fn scanChunked(shape: Shape, in: Inputs, state: []f32, out: []f32, fault: Fault) void {
    if (shape.seq_len == 0) return;
    for (0..shape.nv) |vhead| {
        for (0..(shape.dv + 3) / 4) |gx| {
            const g = group(shape, in, vhead, gx);
            var s: [4][4]Lanes = undefined;
            loadState(shape, state, g, &s);
            var c0: usize = 0;
            while (c0 < shape.seq_len) : (c0 += chunk_rows) {
                if (fault == .state_reset_per_chunk and c0 > 0) s = @splat(@splat(@splat(0.0)));
                var stash: [chunk_rows]RowIn = undefined;
                for (0..chunk_rows) |rr| {
                    const ahead: usize = if (fault == .prefetch_next_row) 1 else 0;
                    const r = @min(c0 + rr + ahead, shape.seq_len - 1);
                    stash[rr] = loadRow(shape, in, g, r, if (fault == .lane_swap) 1 else 0);
                }
                var rows_here = @min(shape.seq_len - c0, chunk_rows);
                if (fault == .short_last_chunk and c0 + chunk_rows >= shape.seq_len) rows_here -= 1;
                for (0..rows_here) |rr| {
                    var row = stash[rr];
                    if (fault == .gate_previous_row and rr > 0) row.a = stash[rr - 1].a;
                    var vals: [4]f32 = undefined;
                    rowStep(g.head, shape.l2, &s, row, g.ncols, &vals);
                    storeOut(shape, out, g, c0 + rr, vals);
                }
            }
            storeState(shape, state, g, &s);
        }
    }
}

/// The recurrence in f64 with plain loops and no lane structure, to show the lane model computes Gated DeltaNet.
pub fn scanF64(a: std.mem.Allocator, shape: Shape, in: Inputs, state: []f64, out: []f64) !void {
    const q = try a.alloc(f64, shape.dk);
    defer a.free(q);
    const k = try a.alloc(f64, shape.dk);
    defer a.free(k);
    const ratio = @max(shape.nv / shape.nk, 1);
    const dk_f: f64 = @floatFromInt(shape.dk);
    for (0..shape.nv) |vh| {
        const kh = vh / ratio;
        for (0..shape.seq_len) |r| {
            const base = r * shape.qkv_stride;
            for (0..shape.dk) |d| {
                q[d] = in.qkv[base + kh * shape.dk + d];
                k[d] = in.qkv[base + shape.nk * shape.dk + kh * shape.dk + d];
            }
            if (shape.l2) {
                inline for (.{ .{ q, 1.0 / dk_f }, .{ k, 1.0 / @sqrt(dk_f) } }) |pair| {
                    var sq: f64 = 0.0;
                    for (pair[0]) |v| sq += v * v;
                    const scale = pair[1] / @sqrt(sq / dk_f + 1e-6);
                    for (pair[0]) |*v| v.* *= scale;
                }
            }
            const shifted = @as(f64, in.a[r * shape.a_stride + vh]) + in.dt_bias[vh];
            const sp = @max(shifted, 0.0) + @log(1.0 + @exp(-@abs(shifted)));
            const forget = @exp(-@exp(@as(f64, in.a_log[vh])) * sp);
            const mix = 1.0 / (1.0 + @exp(-@as(f64, in.b[r * shape.b_stride + vh])));
            for (0..shape.dv) |col| {
                const srow = state[(vh * shape.dv + col) * shape.dk ..][0..shape.dk];
                var rem: f64 = 0.0;
                for (srow, k) |*sv, kv| {
                    sv.* *= forget;
                    rem += sv.* * kv;
                }
                const corr = (in.qkv[base + 2 * shape.nk * shape.dk + vh * shape.dv + col] - rem) * mix;
                var o: f64 = 0.0;
                for (srow, k, q) |*sv, kv, qv| {
                    sv.* += kv * corr;
                    o += sv.* * qv;
                }
                out[(r * shape.nv + vh) * shape.dv + col] = o;
            }
        }
    }
}
