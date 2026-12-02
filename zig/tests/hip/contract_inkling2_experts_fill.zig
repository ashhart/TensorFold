//! The HIP experts contract's inputs: random rows, non-finites, gate 4's stress rows, decode pairs, order rows.
const std = @import("std");
const core = @import("core");
const lm = @import("inkling2_loop_model");
const ref = @import("contract_inkling2_experts_ref.zig");
const order_rows = @import("contract_inkling2_experts_order.zig");
const bf = @import("bf16_round");

const c = core.contract.spec;
const Order = core.contract.rows.Order;

/// Experts a plain gate/up or down cell holds; its tokens route to topk of them.
pub const held_plain = 8;
/// The most experts a cell's routes draw from.
const max_pool = 128;

fn bits(v: f32) u16 {
    return bf.bits(v);
}

/// NVFP4 scales are E4M3 codes 0x20-0x48 here (2^-3 to 2^2), amax 16-64: weights near a checkpoint's.
fn randomMatrix(m: anytype, r: std.Random) void {
    r.bytes(m.codes);
    const mx = m.kind == .mx_gu or m.kind == .mx_down;
    for (m.codes) |*v| if (mx and v.* & 0x7f == 0x7f) {
        v.* -= 1; // no NaN code in random rows: gate 1 plants its own
    };
    for (m.scales) |*v| v.* = if (mx) r.intRangeAtMost(u8, 110, 120) else r.intRangeAtMost(u8, 0x20, 0x48);
    for (m.amax) |*v| v.* = 16 + 48 * r.float(f32);
}

fn randomRows(x: []u16, r: std.Random, scale: f32) void {
    for (x, 0..) |*v, i| v.* = bits((r.float(f32) * 2 - 1) * scale * (if (i % 7 == 0) @as(f32, 3) else 1));
}

/// Each token's topk routes: distinct held experts in a random slot order (combine: distinct ids of all experts).
fn routeIds(ids: []i32, r: std.Random, topk: usize, first: usize, held: usize) void {
    std.debug.assert(held >= topk and held <= max_pool);
    for (0..ids.len / topk) |t| {
        var pool: [max_pool]i32 = undefined;
        for (pool[0..held], 0..) |*p, i| p.* = @intCast(first + i);
        r.shuffle(i32, pool[0..held]);
        @memcpy(ids[t * topk ..][0..topk], pool[0..topk]);
    }
}

/// Every route its own held expert, in a random order across the call's routes (more routes than experts repeat).
fn distinctIds(ids: []i32, r: std.Random, first: usize, held: usize) void {
    for (ids, 0..) |*v, i| v.* = @intCast(first + i % held);
    r.shuffle(i32, ids);
}

/// The combine's stress weights by ascending id: the large pair cancels, so fp32 sums the small ones exactly.
fn combineTerms(topk: usize) ![]const f32 {
    return switch (topk) {
        8 => &.{ 0x1p20, 3, 5, 7, 9, 11, -0x1p20, 1 }, // exact sum 37
        4 => &.{ 0x1p20, 35, -0x1p20, 1 }, // exact sum 36
        else => error.NoStressTerms,
    };
}

/// Fills m's inputs for its kind, shape and fill; decode and distinct cells hold one expert a route, no two alike.
pub fn make(m: anytype, r: std.Random) !void {
    const a = m.rig.a;
    const s = m.shape;
    const geo = m.geo.of();
    const topk: usize = geo.topk;
    const experts: usize = geo.experts;
    const routes = s.rows * topk;
    const held: usize = if (m.cover == .decode or m.cover == .distinct) @min(routes, experts) else held_plain;
    if (m.kind != .combine) m.first = if (m.kind == .mx_gu or m.kind == .mx_down) experts - held else 0;
    m.ids = try a.alloc(i32, routes);
    if (m.kind == .combine) routeIds(m.ids, r, topk, 0, experts) else if (m.cover == .distinct) distinctIds(m.ids, r, m.first, held) else routeIds(m.ids, r, topk, m.first, held);
    if (m.kind == .combine) {
        m.x = try a.alloc(u16, routes * s.n);
        m.cw = try a.alloc(f32, routes);
        randomRows(m.x, r, 2);
        for (m.cw) |*v| v.* = 8 * r.float(f32);
        switch (m.fill) {
            .random => {},
            .nonfinite => {
                m.x[0] = bits(std.math.nan(f32)); // token 0, column 0
                m.x[(topk + 1) * s.n + 1] = bits(std.math.inf(f32)); // token 1, slot 1, column 1
                m.cw[2 * topk + 2] = std.math.inf(f32);
                m.ids[3 * topk + 3] = 200; // skipped
                m.ids[4 * topk + @min(4, topk - 1)] = -1; // skipped
            },
            .stress => {
                @memset(m.x, bits(1));
                const terms = try combineTerms(topk); // in ascending id
                for (0..s.rows) |t| for (0..topk) |slot| {
                    var rank: usize = 0;
                    for (0..topk) |o| rank += @intFromBool(m.ids[t * topk + o] < m.ids[t * topk + slot]);
                    m.cw[t * topk + slot] = terms[rank];
                };
            },
        }
        return;
    }
    const gu = m.kind == .nv_gu or m.kind == .mx_gu;
    const nv = m.kind == .nv_gu or m.kind == .nv_down;
    const rows = (if (gu) @as(usize, 2) else 1) * s.n;
    const per: usize = if (nv) 16 else 32;
    m.codes = try a.alloc(u8, held * rows * (if (nv) s.k / 2 else s.k));
    m.scales = try a.alloc(u8, held * rows * (s.k / per));
    m.amax = try a.alloc(f32, if (nv) held else 0);
    m.x = try a.alloc(u16, (if (gu) s.rows else routes) * s.k);
    randomMatrix(m, r);
    randomRows(m.x, r, if (gu) 1 else 2);
    switch (m.fill) {
        .random => if (m.cover == .decode) decodePairs(m, nv) else if (m.cover == .order) orderRows(m, nv, held),
        .nonfinite => {
            m.x[0] = bits(std.math.nan(f32));
            m.x[s.k + 3] = bits(std.math.inf(f32));
            m.x[2 * s.k + 7] = bits(-std.math.inf(f32));
            m.ids[3 * topk + 2] = @intCast(experts); // past the experts: a NaN row
            if (nv) m.amax[1] = std.math.inf(f32) else m.codes[0] = 0x7f;
        },
        .stress => stressRows(m, nv),
    }
}

/// One route an expert, each route's x one-hot at column 37 r: row j of route r's expert holds pair r * n + j.
fn decodePairs(m: anytype, nv: bool) void {
    const s = m.shape;
    const routes = s.rows * m.geo.of().topk;
    const per: usize = if (nv) 16 else 32;
    const rb = if (nv) s.k / 2 else s.k;
    const rs = s.k / per;
    @memset(m.codes, 0);
    @memset(m.scales, if (nv) 0x38 else 127); // code 0 is a zero weight at a finite scale
    @memset(m.x, 0);
    const amax = [_]f32{ 2688, 1, 448, 0x1p-20, 3.0e38, 16, 1.0e-30, 2695.75 }; // phi 1, tiny, huge, ...
    for (m.amax, 0..) |*v, e| v.* = amax[e % amax.len];
    for (0..routes) |route| {
        m.ids[route] = @intCast(m.first + route);
        const col = (route * 37) % s.k;
        m.x[route * s.k + col] = bits(1);
        for (0..s.n) |j| {
            const p = route * s.n + j;
            const row = route * s.n + j; // expert `route`, row j
            const code: u8 = if (nv) @intCast(p & 15) else @intCast(p & 255);
            const scale: u8 = if (nv) @intCast((p >> 4) & 255) else @intCast((p >> 8) & 255);
            if (nv) {
                const at = row * rb + col / 2;
                m.codes[at] = if (col % 2 == 0) code else code << 4;
            } else m.codes[row * rb + col] = code;
            m.scales[row * rs + col / per] = scale;
        }
    }
}

/// HIP-DOT-Q4's order rows: route r reads expert r mod held, each row its patternOf, every x row the order x row.
fn orderRows(m: anytype, nv: bool, held: usize) void {
    const s = m.shape;
    const f: ref.Format = if (nv) .nvfp4 else .mxfp8;
    const per: usize = if (m.kind == .nv_gu or m.kind == .mx_gu) 2 else 1;
    const rb = if (nv) s.k / 2 else s.k;
    const rs = s.k / ref.group(f);
    for (m.ids, 0..) |*id, r| id.* = @intCast(m.first + r % held);
    for (0..held) |i| {
        if (nv) m.amax[i] = order_rows.amax(i);
        for (0..per * s.n) |row| {
            const at = i * per * s.n + row;
            order_rows.row(f, order_rows.patternOf(i, row / per), s.k, m.codes[at * rb ..][0..rb], m.scales[at * rs ..][0..rs]);
        }
    }
    for (0..m.x.len / s.k) |t| order_rows.xRow(s.k, m.x[t * s.k ..][0..s.k]);
}

/// Every row the same: 2^p terms of w(1 + 2^-p), 2^p + 1 of -w, one +1 alone in the last group (ref.stressColumns).
fn stressRows(m: anytype, nv: bool) void {
    const s = m.shape;
    var cols: [ref.max_k]ref.Stress = undefined;
    ref.stressColumns(s.k, cols[0..s.k]);
    const per: usize = if (nv) 16 else 32;
    const rb = if (nv) s.k / 2 else s.k;
    const rs = s.k / per;
    // NVFP4: 1.5 (E2M1 3) * 256 (E4M3 0x78) * phi 256, and the one 0.5 * 2^-7 (0x04) * 256; MXFP8: 1.5 * 2^16, 1 * 2^0
    for (m.amax) |*v| v.* = 256 * 2688; // bf16(2695.75) is 2688
    for (0..m.codes.len / rb) |row| {
        for (0..s.k) |col| {
            const code: u8 = switch (cols[col]) {
                .zero => 0,
                .plus, .minus => if (nv) 3 else 0x3c,
                .one => if (nv) 1 else 0x38,
            };
            if (nv) {
                const at = row * rb + col / 2;
                if (col % 2 == 0) m.codes[at] = code else m.codes[at] |= code << 4;
            } else m.codes[row * rb + col] = code;
        }
        for (0..rs) |gi| m.scales[row * rs + gi] = if (gi == rs - 1) (if (nv) 0x04 else 127) else (if (nv) 0x78 else 143);
    }
    for (0..m.x.len / s.k) |t| for (0..s.k) |col| {
        m.x[t * s.k + col] = switch (cols[col]) {
            .zero => 0,
            .plus => bits(ref.stressPlus(s.k)),
            .minus => bits(-1),
            .one => bits(1),
        };
    };
}

/// Gate 4: one stress output as a simulated accumulator gives it (every row and token are the same).
pub fn simulate(m: anytype, acc: c.Accum, order: Order) f64 {
    const s = m.shape;
    if (m.kind == .combine) {
        const topk = m.geo.of().topk;
        var terms: [ref.max_slots]f64 = undefined;
        for (0..topk) |slot| {
            var rank: usize = 0;
            for (0..topk) |o| rank += @intFromBool(m.ids[o] < m.ids[slot]);
            terms[rank] = m.cw[slot] * bf.value(m.x[slot * s.n]);
        }
        return lm.bf16(core.contract.rows.sumIn(acc, order, terms[0..topk]));
    }
    var w: [ref.max_k]f64 = undefined;
    var x: [ref.max_k]f64 = undefined;
    var terms: [ref.max_k]f64 = undefined;
    const mat = m.mat();
    mat.decode(@intCast(m.ids[0]), 0, w[0..s.k]) catch unreachable;
    for (x[0..s.k], m.x[0..s.k]) |*v, h| v.* = bf.value(h);
    const sum = lm.bf16(ref.simDot(acc, order, w[0..s.k], x[0..s.k], terms[0..s.k]));
    return if (m.kind == .nv_gu or m.kind == .mx_gu) lm.expertActivation(sum, sum) else sum;
}
