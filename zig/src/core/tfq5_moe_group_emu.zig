//! Lane-by-lane host replay of tfq5_moe.metal's per-pair MoE kernels and tfq5_moe_grouped.metal's grouped ones.
const std = @import("std");
const plan = @import("tfq5_moe_group_plan.zig");

pub const Meta = struct {
    word: [3]u64,
    sc: [3]u32,
    su: [3]u32,
    sv: [3]u32,
    rate: [3]u32,
    flags: u32,
};

pub const Model = struct {
    words: []const u32,
    scales: []const f16,
    su_sv: []const f16,
    metas: []const Meta,
    lut: *const [2048]f16,
    dims: u32,
    inter: u32,
};

pub const Call = struct { rows: u32, top_k: u32, pick_stride: u32, x_stride: u32, out_slot_stride: u32, p0: f32 = 0 };

/// Weight block reads: one a threadgroup's 128x128 block of one projection.
pub const Count = struct { blocks: usize = 0 };

const Lanes = [8][32]f32;
const Quad = [32][4]f32;

fn vw(tile: []const u32, rate: u32, idx: u32) u32 {
    if (idx == 0) return 0x5A5A;
    return if (idx <= 4 * rate) tile[idx - 1] else 0;
}

/// tfq5m_block_accum's eight decoded weights of one lane for one tile.
fn decode(tile: []const u32, rate: u32, lane: u32, lut: *const [2048]f16) [8]f32 {
    const k_even = rate >> 1;
    const k_odd = (rate + 1) >> 1;
    const b0 = 16 + 4 * lane * rate + k_even;
    const widx = b0 >> 5;
    const off: u6 = @intCast(b0 & 31);
    const hi = (@as(u64, vw(tile, rate, widx)) << 32) | vw(tile, rate, widx + 1);
    const bits = if (off != 0) (hi << off) | (@as(u64, vw(tile, rate, widx + 2)) >> @intCast(32 - @as(u32, off))) else hi;
    var w: [8]f32 = undefined;
    for (0..4) |pair| {
        const p: u32 = @intCast(pair);
        const s_e: u32 = @truncate((bits >> @intCast(48 - p * rate)) & 0xFFFF);
        const s_o: u32 = @truncate((bits >> @intCast(48 - p * rate - k_odd)) & 0xFFFF);
        w[2 * pair] = lut[(s_e *% 0x61C88647) >> 21];
        w[2 * pair + 1] = lut[(s_o *% 0x61C88647) >> 21];
    }
    return w;
}

fn fwht(v: *Quad) void {
    var d: u32 = 1;
    while (d <= 16) : (d <<= 1) {
        const old = v.*;
        for (0..32) |l| for (0..4) |c| {
            const o = old[l ^ d][c];
            v[l][c] = if ((l & d) == 0) old[l][c] + o else o - old[l][c];
        };
    }
    const inv: f32 = 0.08838834764831845;
    for (v) |*q| {
        const a0 = q[0] + q[1];
        const b0 = q[0] - q[1];
        const a1 = q[2] + q[3];
        const b1 = q[2] - q[3];
        q.* = .{ (a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv };
    }
}

fn mulSu(v: *Quad, m: Model, off: u32, col: u32, on: bool) void {
    if (!on) return;
    for (v, 0..) |*q, l| for (q, 0..) |*x, c| {
        x.* *= @floatCast(m.su_sv[off + col + 4 * l + c]);
    };
}

/// su * x then the FWHT of one 128-input block, as a lane's float4 lands in s_x.
fn rotate(m: Model, src: []const f32, at: usize, su: u32, col: u32, on: bool) [128]f32 {
    var v: Quad = undefined;
    for (&v, 0..) |*q, l| for (q, 0..) |*x, c| {
        x.* = src[at + 4 * l + c];
    };
    mulSu(&v, m, su, col, on);
    fwht(&v);
    return @bitCast(v);
}

/// The per-pair kernels' scalar chain: blo, bhi over the eight tiles, then one fma by the block scale.
fn blockOne(m: Model, blk: []const u32, rate: u32, fsc: f32, x: *const [128]f32, lo: *Lanes, hi: *Lanes) void {
    for (0..8) |sg| for (0..32) |lane| {
        const t = lane & 3;
        var blo: f32 = 0;
        var bhi: f32 = 0;
        for (0..8) |tc8| {
            const w = decode(blk[(8 * tc8 + sg) * 4 * rate ..], rate, @intCast(lane), m.lut);
            const b = tc8 * 16 + 2 * t;
            blo = @mulAdd(f32, w[3], x[b + 9], @mulAdd(f32, w[2], x[b + 8], @mulAdd(f32, w[1], x[b + 1], @mulAdd(f32, w[0], x[b], blo))));
            bhi = @mulAdd(f32, w[7], x[b + 9], @mulAdd(f32, w[6], x[b + 8], @mulAdd(f32, w[5], x[b + 1], @mulAdd(f32, w[4], x[b], bhi))));
        }
        lo[sg][lane] = @mulAdd(f32, blo, fsc, lo[sg][lane]);
        hi[sg][lane] = @mulAdd(f32, bhi, fsc, hi[sg][lane]);
    };
}

/// The grouped kernels' chain: each tile decoded once, then every row's blo, bhi from it.
fn blockRows(m: Model, blk: []const u32, rate: u32, fsc: f32, xs: []const [128]f32, lo: []Lanes, hi: []Lanes) void {
    var blo: [plan.rows_per_item]f32 = undefined;
    var bhi: [plan.rows_per_item]f32 = undefined;
    for (0..8) |sg| for (0..32) |lane| {
        const t = lane & 3;
        @memset(&blo, 0);
        @memset(&bhi, 0);
        for (0..8) |tc8| {
            const w = decode(blk[(8 * tc8 + sg) * 4 * rate ..], rate, @intCast(lane), m.lut);
            const b = tc8 * 16 + 2 * t;
            for (xs, 0..) |*x, r| {
                blo[r] = @mulAdd(f32, w[3], x[b + 9], @mulAdd(f32, w[2], x[b + 8], @mulAdd(f32, w[1], x[b + 1], @mulAdd(f32, w[0], x[b], blo[r]))));
                bhi[r] = @mulAdd(f32, w[7], x[b + 9], @mulAdd(f32, w[6], x[b + 8], @mulAdd(f32, w[5], x[b + 1], @mulAdd(f32, w[4], x[b], bhi[r]))));
            }
        }
        for (0..xs.len) |r| {
            lo[r][sg][lane] = @mulAdd(f32, blo[r], fsc, lo[r][sg][lane]);
            hi[r][sg][lane] = @mulAdd(f32, bhi[r], fsc, hi[r][sg][lane]);
        }
    };
}

/// The two quad shuffles, then quad lane 0's sums parked where the output FWHT reads them.
fn park(lo: *Lanes, hi: *Lanes) Quad {
    for ([_]*Lanes{ lo, hi }) |a| for ([_]u32{ 1, 2 }) |d| for (a) |*row| {
        const old = row.*;
        for (row, 0..) |*v, l| v.* += old[l ^ d];
    };
    var y: [128]f32 = undefined;
    for (0..8) |sg| for (0..8) |g| {
        y[sg * 16 + g] = lo[sg][4 * g];
        y[sg * 16 + g + 8] = hi[sg][4 * g];
    };
    return @bitCast(y);
}

fn swiglu(g: f32, u: f32, p0: f32) f32 {
    var gv = g;
    var uv = u;
    if (p0 > 0) {
        gv = @min(gv, p0);
        uv = std.math.clamp(uv, -p0, p0);
    }
    return gv / (1.0 + @exp(-gv)) * uv;
}

const Proj = struct { m: Model, em: Meta, k: u32, br: u32 };

fn rowWords(p: Proj, which: usize) []const u32 {
    const rate = p.em.rate[which];
    return p.m.words[p.em.word[which] + @as(u64, p.br) * (p.k >> 7) * 256 * rate ..];
}

fn scale(p: Proj, which: usize, bc: u32) f32 {
    return @floatCast(p.m.scales[p.em.sc[which] + p.br * (p.k >> 7) + bc]);
}

/// One expert projection `which` (0 gate, 1 up, 2 down) for the output block p.br over `rows` inputs at once.
fn project(p: Proj, which: usize, src: []const f32, at: []const usize, shared: bool, c: *Count, lo: []Lanes, hi: []Lanes) void {
    const rate = p.em.rate[which];
    const has_su = p.em.flags & (@as(u32, 1) << @intCast(2 * which)) != 0;
    for (lo, hi) |*l, *h| {
        l.* = @splat(@splat(0));
        h.* = @splat(@splat(0));
    }
    var xs: [plan.rows_per_item][128]f32 = undefined;
    for (0..p.k >> 7) |bc_usize| {
        const bc: u32 = @intCast(bc_usize);
        for (at, 0..) |a, r| xs[r] = rotate(p.m, src, a + bc * 128, p.em.su[which], bc * 128, has_su);
        const blk = rowWords(p, which)[@as(u64, bc) * 256 * rate ..];
        if (shared) {
            blockRows(p.m, blk, rate, scale(p, which, bc), xs[0..at.len], lo, hi);
            c.blocks += 1;
        } else for (0..at.len) |r| {
            blockOne(p.m, blk, rate, scale(p, which, bc), &xs[r], &lo[r], &hi[r]);
            c.blocks += 1;
        }
    }
}

fn finish(p: Proj, which: usize, lo: *Lanes, hi: *Lanes) Quad {
    var y = park(lo, hi);
    fwht(&y);
    mulSu(&y, p.m, p.em.sv[which], p.br * 128, p.em.flags & (@as(u32, 2) << @intCast(2 * which)) != 0);
    return y;
}

fn valid(m: Model, e: i32) bool {
    return e >= 0 and @as(usize, @intCast(e)) < m.metas.len;
}

/// Gate/up then down of every pair in `slots` sharing expert `eid` (one slot: the per-pair kernels).
fn pairs(m: Model, call: Call, eid: i32, slots: []const u32, x: []const f32, act: []f32, ey: []f32, shared: bool, c: *Count) void {
    var lo: [plan.rows_per_item]Lanes = undefined;
    var hi: [plan.rows_per_item]Lanes = undefined;
    var lo2: [plan.rows_per_item]Lanes = undefined;
    var hi2: [plan.rows_per_item]Lanes = undefined;
    var at: [plan.rows_per_item]usize = undefined;
    const n = slots.len;
    if (!valid(m, eid)) {
        for (slots) |slot| {
            const row = slot / call.top_k;
            const base = (@as(usize, row) * call.out_slot_stride + slot - row * call.top_k) * m.dims;
            @memset(ey[base..][0..m.dims], 0);
        }
        return;
    }
    const em = m.metas[@intCast(eid)];
    for (0..m.inter >> 7) |br| {
        const p: Proj = .{ .m = m, .em = em, .k = m.dims, .br = @intCast(br) };
        for (slots, 0..) |slot, r| at[r] = @as(usize, slot / call.top_k) * call.x_stride;
        project(p, 0, x, at[0..n], shared, c, lo[0..n], hi[0..n]);
        project(p, 1, x, at[0..n], shared, c, lo2[0..n], hi2[0..n]);
        for (slots, 0..) |slot, r| {
            const vg = finish(p, 0, &lo[r], &hi[r]);
            const vu = finish(p, 1, &lo2[r], &hi2[r]);
            for (0..32) |l| for (0..4) |q| {
                act[@as(usize, slot) * m.inter + br * 128 + 4 * l + q] = swiglu(vg[l][q], vu[l][q], call.p0);
            };
        }
    }
    for (0..m.dims >> 7) |br| {
        const p: Proj = .{ .m = m, .em = em, .k = m.inter, .br = @intCast(br) };
        for (slots, 0..) |slot, r| at[r] = @as(usize, slot) * m.inter;
        project(p, 2, act, at[0..n], shared, c, lo[0..n], hi[0..n]);
        for (slots, 0..) |slot, r| {
            const vy = finish(p, 2, &lo[r], &hi[r]);
            const row = slot / call.top_k;
            const base = (@as(usize, row) * call.out_slot_stride + slot - row * call.top_k) * m.dims + br * 128;
            ey[base..][0..128].* = @bitCast(vy);
        }
    }
}

/// encodeMoePairs on the host: every route pair alone, each reading its expert's weights.
pub fn perPair(m: Model, call: Call, picks: []const i32, x: []const f32, act: []f32, ey: []f32, c: *Count) void {
    for (0..call.rows * call.top_k) |q| {
        const row = q / call.top_k;
        const slot: u32 = @intCast(q);
        pairs(m, call, picks[row * call.pick_stride + q - row * call.top_k], &.{slot}, x, act, ey, false, c);
    }
}

/// Grouped.encode on the host: the planner's items, each expert's weights read once for up to eight pairs.
pub fn grouped(m: Model, call: Call, picks: []const i32, x: []const f32, act: []f32, ey: []f32, c: *Count, words: []u32) void {
    _ = plan.plan(picks, call.rows, call.top_k, call.pick_stride, @intCast(m.metas.len), words);
    items(m, call, words, x, act, ey, c);
}

/// The grouped kernels over a plan's items as given (a planted control can hand them a wrong plan).
pub fn items(m: Model, call: Call, words: []const u32, x: []const f32, act: []f32, ey: []f32, c: *Count) void {
    const experts: u32 = @intCast(m.metas.len);
    const slots = words[1 + call.rows * call.top_k ..];
    for (words[1..][0..words[0]]) |w| {
        const it = plan.unpack(w);
        const eid: i32 = if (it.expert >= experts) -1 else @intCast(it.expert);
        pairs(m, call, eid, slots[it.first..][0..it.len], x, act, ey, true, c);
    }
}
