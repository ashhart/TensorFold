//! Host-runnable whole-operation contract and negative controls for opt-in union4 attention (no GPU required).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const check_ = @import("check.zig");
const attn = @import("contract_attn.zig");
const un4 = @import("contract_flashnext_attn_union.zig");
const late_k = @import("contract_flashnext_late.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const sums = core.contract.rows;
const t = std.testing;

fn rbf(x: f32) f32 {
    return c.fromBf16(c.toBf16(x));
}

/// CPU mirror of fn_attn_fused_g8_union4[_paged]: 4-row CTA union bitmap, BF16 P, online softmax, fused gate+XS.
fn emulateUnion4(
    a: std.mem.Allocator,
    q: []const u16,
    kc: []const u16,
    vc: []const u16,
    pos0: usize,
    rows: usize,
    ids: []const i32,
    nkr: []const i32,
    spr: []const i32,
    proj: ?[]const u16,
    table: ?[]const u32,
    page_elems: usize,
    out: []u16,
    xs_out: ?[]f32,
) !void {
    const scale_log2e: f32 = @as(f32, @floatCast(un4.scale)) * 1.4426950408889634074;
    const max_end = pos0 + rows;
    const max_blk = (max_end + 3) / 4;
    const bmap = try a.alloc(u4, max_blk);
    defer a.free(bmap);
    const ulist = try a.alloc(u32, max_blk);
    defer a.free(ulist);

    var rb: usize = 0;
    while (rb < rows) : (rb += 4) {
        const last_valid = @min(rows - 1, rb + 3);
        const cta_end = pos0 + last_valid + 1;
        const cta_blks = (cta_end + 3) / 4;
        @memset(bmap[0..cta_blks], 0);
        for (0..4) |u| {
            const rr = rb + u;
            if (rr >= rows) continue;
            const end_u = pos0 + rr + 1;
            const bit: u4 = @as(u4, 1) << @intCast(u);
            if (spr[rr] != 0) {
                const n_comp: usize = @intCast(@max(0, nkr[rr]) >> 2);
                const r_ids = ids[rr * un4.idw ..][0..un4.idw];
                for (0..n_comp) |j| {
                    const b: usize = @intCast(r_ids[j * 4] >> 2);
                    if (b < cta_blks) bmap[b] |= bit;
                }
                if ((nkr[rr] & 3) != 0) {
                    const b = (end_u - 1) >> 2;
                    if (b < cta_blks) bmap[b] |= bit;
                }
            } else {
                const n_all = (end_u + 3) / 4;
                for (0..@min(n_all, cta_blks)) |b| bmap[b] |= bit;
            }
        }
        var ucnt: usize = 0;
        for (0..cta_blks) |b| if (bmap[b] != 0) {
            ulist[ucnt] = (@as(u32, @intCast(b)) << 4) | bmap[b];
            ucnt += 1;
        };

        for (0..4) |u| {
            const rr = rb + u;
            if (rr >= rows) continue;
            const end_u = pos0 + rr + 1;
            const bit: u32 = @as(u32, 1) << @intCast(u);
            for (0..un4.qh) |hh| {
                const kh = hh / un4.group;
                const q_row = q[(rr * un4.qh + hh) * un4.hd ..][0..un4.hd];
                var m: f32 = -std.math.inf(f32);
                var l: f32 = 0;
                var o: [un4.hd]f32 = @splat(0);

                var tile0: usize = 0;
                while (tile0 < ucnt) : (tile0 += 8) {
                    const tile_end = @min(ucnt, tile0 + 8);
                    var tile_live = false;
                    for (tile0..tile_end) |bi| if ((ulist[bi] & bit) != 0) {
                        tile_live = true;
                    };
                    if (!tile_live) continue;

                    var s_tile: [32]f32 = @splat(-std.math.inf(f32));
                    var tm: f32 = -std.math.inf(f32);
                    for (tile0..tile_end) |bi| {
                        const ue = ulist[bi];
                        if ((ue & bit) == 0) continue;
                        const blk: usize = @intCast(ue >> 4);
                        for (0..4) |ko| {
                            const key = blk * 4 + ko;
                            if (key >= end_u) continue;
                            const k_off = kvOffset(table, page_elems, key, kh, false);
                            var dot: f32 = 0;
                            for (0..un4.hd) |d| dot += c.fromBf16(q_row[d]) * c.fromBf16(kc[k_off + d]);
                            const sc = dot * scale_log2e;
                            s_tile[(bi - tile0) * 4 + ko] = sc;
                            tm = @max(tm, sc);
                        }
                    }
                    var next_m = m;
                    var alpha: f32 = 1.0;
                    if (tm > m) {
                        next_m = tm;
                        alpha = if (m == -std.math.inf(f32)) 0.0 else @exp2(m - tm);
                    }
                    if (alpha != 1.0) for (&o) |*v| {
                        v.* *= alpha;
                    };
                    var p_bf: [32]f32 = @splat(0);
                    var rsum: f32 = 0;
                    for (0..32) |ki| {
                        const p = if (s_tile[ki] == -std.math.inf(f32)) 0.0 else @exp2(s_tile[ki] - next_m);
                        rsum += p;
                        p_bf[ki] = rbf(p);
                    }
                    l = l * alpha + rsum;
                    m = next_m;
                    for (tile0..tile_end) |bi| {
                        const ue = ulist[bi];
                        if ((ue & bit) == 0) continue;
                        const blk: usize = @intCast(ue >> 4);
                        for (0..4) |ko| {
                            const key = blk * 4 + ko;
                            if (key >= end_u) continue;
                            const pv = p_bf[(bi - tile0) * 4 + ko];
                            const v_off = kvOffset(table, page_elems, key, kh, true);
                            for (0..un4.hd) |d| o[d] += pv * c.fromBf16(vc[v_off + d]);
                        }
                    }
                }
                const out_row = out[(rr * un4.qh + hh) * un4.hd ..][0..un4.hd];
                if (proj) |p_all| {
                    const g_row = p_all[rr * un4.proj_w + hh * 2 * un4.hd + un4.hd ..][0..un4.hd];
                    for (0..un4.xs_groups) |grp| {
                        var vals: [32]u16 = undefined;
                        for (0..32) |j| {
                            const d = grp * 32 + j;
                            const ov = rbf(o[d] / l);
                            const gv = c.fromBf16(g_row[d]);
                            vals[j] = c.toBf16(ov / (1.0 + @exp(-gv)));
                            out_row[d] = vals[j];
                        }
                        xs_out.?[(rr * un4.qh + hh) * un4.xs_groups + grp] = un4.butterflySum32(vals);
                    }
                } else {
                    for (0..un4.hd) |d| out_row[d] = c.toBf16(o[d] / l);
                }
            }
        }
    }
}

fn kvOffset(table: ?[]const u32, page_elems: usize, key: usize, kh: usize, is_val: bool) usize {
    if (table) |tb| {
        const p = tb[key / un4.ptok];
        const slot = key % un4.ptok;
        const part: usize = if (is_val) un4.ptok * un4.hk * un4.hd else 0;
        return p * page_elems + part + (slot * un4.hk + kh) * un4.hd;
    }
    return (key * un4.hk + kh) * un4.hd;
}

const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    rows: usize,
    pos0: usize,
    kv_len: usize,
    paged: bool,
    gated: bool,
    q: []u16,
    kc: []u16,
    vc: []u16,
    arena_kv: []u16,
    table: ?[]u32,
    page_elems: usize,
    proj: ?[]u16,
    ids: []i32,
    nkr: []i32,
    spr: []i32,
    out: []u16,
    xs: ?[]f32,

    fn init(rows: usize, kv_len: usize, paged: bool, gated: bool, fill: g.Fill, seed: u64) !Fixture {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed ^ 0x756e3434);
        const rng = prng.random();
        const pos0 = kv_len - rows;
        const pool = kv_len + 4;
        const q = try a.alloc(u16, rows * un4.qh * un4.hd);
        const kc = try a.alloc(u16, pool * un4.hk * un4.hd);
        const vc = try a.alloc(u16, pool * un4.hk * un4.hd);
        const ids = try a.alloc(i32, rows * un4.idw);
        const nkr = try a.alloc(i32, rows);
        const spr = try a.alloc(i32, rows);
        @memset(ids, 0);
        for ([_][]u16{ q, kc, vc }) |buf| for (buf) |*e| {
            e.* = attn.normal(rng);
        };
        const nan16 = c.toBf16(std.math.nan(f32));
        for (kv_len..pool) |k| {
            @memset(kc[k * un4.hk * un4.hd ..][0 .. un4.hk * un4.hd], nan16);
            @memset(vc[k * un4.hk * un4.hd ..][0 .. un4.hk * un4.hd], nan16);
        }
        for (0..rows) |r| {
            const end_r = pos0 + r + 1;
            const n_full = end_r / 4;
            const use_sparse = fill != .stress and n_full >= 8 and r % 2 == 1;
            spr[r] = if (use_sparse) 1 else 0;
            if (!use_sparse) {
                nkr[r] = @intCast(end_r);
                continue;
            }
            const pick = @min(n_full, @max(@as(usize, 4), n_full / 2));
            const row_ids = ids[r * un4.idw ..][0..un4.idw];
            for (0..pick) |j| {
                const blk = (j * n_full) / pick;
                for (0..4) |o| row_ids[j * 4 + o] = @intCast(blk * 4 + o);
            }
            nkr[r] = @intCast(pick * 4 + (end_r & 3));
        }
        if (fill == .nonfinite) {
            q[3] = nan16;
            vc[0 * un4.hk * un4.hd + 1 * un4.hd + 7] = c.toBf16(std.math.inf(f32));
            vc[1 * un4.hk * un4.hd + 1 * un4.hd + 9] = c.toBf16(-std.math.inf(f32));
        } else if (fill == .stress) {
            const key = try a.alloc(u16, un4.hd);
            for (key) |*e| e.* = attn.normal(rng);
            for (0..kv_len) |k| for (0..un4.hk) |h| @memcpy(kc[(k * un4.hk + h) * un4.hd ..][0..un4.hd], key);
            const col = try a.alloc(f32, kv_len);
            for (0..un4.hk) |h| for (0..un4.hd) |d| {
                attn.mirrored(rng, col);
                for (col, 0..) |v, k| vc[(k * un4.hk + h) * un4.hd + d] = c.toBf16(v);
            };
        }
        var proj: ?[]u16 = null;
        if (gated) {
            const p = try a.alloc(u16, rows * un4.proj_w);
            @memset(p, 0);
            for (0..rows) |r| for (0..un4.qh) |h| for (p[r * un4.proj_w + h * 2 * un4.hd + un4.hd ..][0..un4.hd]) |*e| {
                e.* = attn.normal(rng);
            };
            if (fill == .nonfinite and rows > 1) p[1 * un4.proj_w + un4.hd + 5] = nan16;
            proj = p;
        }
        var table: ?[]u32 = null;
        var arena_kv: []u16 = &.{};
        const page_elems = un4.ptok * 2 * un4.hk * un4.hd;
        if (paged) {
            const np = (pool + un4.ptok - 1) / un4.ptok;
            const tb = try a.alloc(u32, np);
            for (tb, 0..) |*id, i| id.* = @intCast(np - 1 - i);
            arena_kv = try a.alloc(u16, np * page_elems);
            @memset(arena_kv, nan16);
            for (0..pool) |k| {
                const p = tb[k / un4.ptok];
                const slot = k % un4.ptok;
                @memcpy(arena_kv[p * page_elems + slot * un4.hk * un4.hd ..][0 .. un4.hk * un4.hd], kc[k * un4.hk * un4.hd ..][0 .. un4.hk * un4.hd]);
                @memcpy(arena_kv[p * page_elems + un4.ptok * un4.hk * un4.hd + slot * un4.hk * un4.hd ..][0 .. un4.hk * un4.hd], vc[k * un4.hk * un4.hd ..][0 .. un4.hk * un4.hd]);
            }
            table = tb;
        }
        const out = try a.alloc(u16, rows * un4.qh * un4.hd);
        const xs = if (gated) try a.alloc(f32, rows * un4.qh * un4.xs_groups) else null;
        return .{ .arena = arena, .rows = rows, .pos0 = pos0, .kv_len = kv_len, .paged = paged, .gated = gated, .q = q, .kc = kc, .vc = vc, .arena_kv = arena_kv, .table = table, .page_elems = page_elems, .proj = proj, .ids = ids, .nkr = nkr, .spr = spr, .out = out, .xs = xs };
    }

    fn deinit(f: *Fixture) void {
        f.arena.deinit();
    }

    fn runWith(f: *Fixture, fault: un4.Fault) !void {
        const a = f.arena.allocator();
        const nkr_use = try a.dupe(i32, f.nkr);
        if (fault == .drop_last_block) for (0..f.rows) |r| if (f.spr[r] != 0 and nkr_use[r] >= 8) {
            nkr_use[r] -= 4;
        };
        var tbl_use = f.table;
        if (fault == .wrong_page) {
            const tb = try a.dupe(u32, f.table.?);
            std.mem.swap(u32, &tb[0], &tb[1]);
            tbl_use = tb;
        }
        var proj_use = f.proj;
        if (fault == .corrupt_gate) {
            const p = try a.dupe(u16, f.proj.?);
            for (p) |*e| e.* = c.toBf16(-c.fromBf16(e.*) - 2.0);
            proj_use = p;
        }
        try emulateUnion4(a, f.q, if (f.paged) f.arena_kv else f.kc, if (f.paged) f.arena_kv else f.vc, f.pos0, f.rows, f.ids, nkr_use, f.spr, proj_use, tbl_use, f.page_elems, f.out, f.xs);
    }

    /// Whole-operation check against float64 attention_ref (+ sigmoid gate + XS); returns null on pass.
    fn checkWholeOp(f: *const Fixture, at: g.Gate) !?[]const u8 {
        const a = t.allocator;
        var ref_h = try attn.Ref.init(a, un4.hd, f.kv_len);
        defer ref_h.deinit();
        const keys = try a.alloc(usize, f.kv_len);
        defer a.free(keys);
        var planted: usize = 0;
        const total = f.rows * un4.qh * un4.hd;
        for (0..f.rows) |r| {
            const n = un4.rowKeys(keys, f.pos0, r, f.spr[r], f.nkr[r], f.ids[r * un4.idw ..][0..un4.idw]);
            for (0..un4.qh) |hh| {
                const kh = hh / un4.group;
                const i = r * un4.qh + hh;
                for (ref_h.head.q, f.q[i * un4.hd ..][0..un4.hd]) |*y, x| y.* = c.fromBf16(x);
                for (keys[0..n], 0..) |k, j| for (0..un4.hd) |d| {
                    ref_h.head.k[j * un4.hd + d] = c.fromBf16(f.kc[(k * un4.hk + kh) * un4.hd + d]);
                    ref_h.head.v[j * un4.hd + d] = c.fromBf16(f.vc[(k * un4.hk + kh) * un4.hd + d]);
                };
                core.attention_ref.head(ref_h.head.q, ref_h.head.k, ref_h.head.v, ref_h.keys[0..n], un4.hd, un4.scale, ref_h.want, ref_h.tol);
                if (!f.gated) {
                    for (0..un4.hd) |d| {
                        const got = c.fromBf16(f.out[i * un4.hd + d]);
                        const w = ref_h.want[d];
                        if (c.classOf(w) != .finite) planted += 1;
                        if (c.classOf(got) != c.classOf(w)) return "ungated class mismatch";
                        if (at != .nonfinite and std.math.isFinite(w) and !(@abs(got - w) <= ref_h.tol[d])) return "ungated bound exceeded";
                    }
                    continue;
                }
                const g_row = f.proj.?[r * un4.proj_w + hh * 2 * un4.hd + un4.hd ..][0..un4.hd];
                for (0..un4.xs_groups) |grp| {
                    var vals: [32]u16 = undefined;
                    var want_xs: f64 = 0;
                    var tol_xs: f64 = 0;
                    for (0..32) |j| {
                        const d = grp * 32 + j;
                        const gv = c.fromBf16(g_row[d]);
                        const sig = 1.0 / (1.0 + @exp(-gv));
                        const w = un4.gateRef(ref_h.want[d], gv);
                        const tl = ref_h.tol[d] * @abs(sig) + @abs(w) * std.math.pow(f64, 2, -7) + 1e-5;
                        vals[j] = f.out[i * un4.hd + d];
                        const got = c.fromBf16(vals[j]);
                        if (c.classOf(w) != .finite) planted += 1;
                        if (c.classOf(got) != c.classOf(w)) return "gated class mismatch";
                        if (at != .nonfinite and std.math.isFinite(w) and !(@abs(got - w) <= tl)) return "gated bound exceeded";
                        want_xs += w;
                        tol_xs += tl;
                    }
                    const got_xs = f.xs.?[i * un4.xs_groups + grp];
                    const exact_xs = un4.butterflySum32(vals);
                    if (c.classOf(want_xs) != c.classOf(got_xs)) return "XS class mismatch";
                    if (std.math.isFinite(exact_xs) and @as(u32, @bitCast(got_xs)) != @as(u32, @bitCast(exact_xs))) return "XS butterfly mismatch";
                    if (at != .nonfinite and std.math.isFinite(want_xs) and !(@abs(@as(f64, got_xs) - want_xs) <= tol_xs)) return "XS bound exceeded";
                }
            }
        }
        if (at == .nonfinite and (planted == 0 or planted == total)) return "vacuous nonfinite fixture";
        return null;
    }
};

test "union4 whole-op contract: ungated and fused-gate+XS pass float64 reference across contiguous, paged, CTA seams and nonfinite" {
    for ([_]bool{ false, true }) |paged| for ([_]bool{ false, true }) |gated| {
        for ([_][2]usize{ .{ 1, 64 }, .{ 3, 64 }, .{ 4, 96 }, .{ 5, 100 } }, 0..) |dims, si| {
            var fx = try Fixture.init(dims[0], dims[1], paged, gated, .random, 100 + si);
            defer fx.deinit();
            try fx.runWith(.none);
            try t.expectEqual(@as(?[]const u8, null), try fx.checkWholeOp(.shapes));
        }
        var nf = try Fixture.init(5, 80, paged, gated, .nonfinite, 77);
        defer nf.deinit();
        try nf.runWith(.none);
        try t.expectEqual(@as(?[]const u8, null), try nf.checkWholeOp(.nonfinite));
    };
}

test "union4 whole-op contract: planted negative controls go red (drop_last_block, wrong_page, corrupt_gate, and perturbed attention with exact gate)" {
    var f_blk = try Fixture.init(4, 96, false, false, .random, 21);
    defer f_blk.deinit();
    try f_blk.runWith(.drop_last_block);
    try t.expect(try f_blk.checkWholeOp(.shapes) != null);

    var f_pg = try Fixture.init(4, 96, true, false, .random, 22);
    defer f_pg.deinit();
    try f_pg.runWith(.wrong_page);
    try t.expect(try f_pg.checkWholeOp(.shapes) != null);

    var f_gate = try Fixture.init(4, 96, false, true, .random, 23);
    defer f_gate.deinit();
    try f_gate.runWith(.corrupt_gate);
    try t.expect(try f_gate.checkWholeOp(.shapes) != null);

    // Control: zero-bit gate epilogue applied to perturbed attention output STILL fails whole-op check.
    var f_att = try Fixture.init(4, 96, false, true, .random, 24);
    defer f_att.deinit();
    try f_att.runWith(.none);
    const g_row = f_att.proj.?[0 * un4.proj_w + un4.hd ..][0..un4.hd];
    var vals: [32]u16 = undefined;
    for (0..32) |j| {
        const bad_o = rbf(c.fromBf16(f_att.out[j]) + 0.5);
        vals[j] = c.toBf16(bad_o / (1.0 + @exp(-c.fromBf16(g_row[j]))));
        f_att.out[j] = vals[j];
    }
    f_att.xs.?[0] = un4.butterflySum32(vals);
    try t.expectEqual(@as(u32, @bitCast(f_att.xs.?[0])), @as(u32, @bitCast(un4.butterflySum32(vals))));
    try t.expect(try f_att.checkWholeOp(.shapes) != null);
}

test "union4 whole-op contract: gate 4 stress proves FP32 accumulation and rejects FP16/BF16 accumulators" {
    const keys: usize = 516;
    var prng = std.Random.DefaultPrng.init(0x517a);
    var col: [keys]f32 = undefined;
    attn.mirrored(prng.random(), &col);
    var terms: [keys]f64 = undefined;
    const ones: [keys]f64 = @splat(1);
    var total: f64 = 0;
    for (col, &terms) |v, *dst| {
        dst.* = c.fromBf16(c.toBf16(v));
        total += dst.*;
    }
    const want = total / keys;
    const bound = c.boundExact(un4.spec(.{ .mode = .plain }), want);
    for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
        const good = sums.sumIn(.f32, order, &terms) / sums.sumIn(.f32, order, &ones);
        try t.expect(@abs(good - want) <= bound);
        for ([_]c.Accum{ .f16, .bf16 }) |acc| {
            const bad = sums.sumIn(acc, order, &terms) / sums.sumIn(acc, order, &ones);
            try t.expect(!std.math.isFinite(bad) or @abs(bad - want) > 100 * bound);
        }
    }
}

test "union4 CUDA contract separates default-off bit-exact regressions from opt-in approximate modes and controls" {
    const Fake = struct {
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuStreamSynchronize = Fake.sync;
    var glue: flash.Glue = undefined;
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(t.allocator);
    const set = try un4.Set.init(.{ .d = &d, .gpa = t.allocator, .ctx = undefined, .io = undefined }, .{ .d = &d, .handle = null }, t.allocator, &glue, &kernels);
    defer set.deinit();
    try t.expectEqual(@as(usize, 10), kernels.items.len);
    var controls: usize = 0;
    var default_off_exact: usize = 0;
    var opt_in_approx: usize = 0;
    for (kernels.items, 0..) |k, i| {
        for (kernels.items[0..i]) |earlier| try t.expect(!std.mem.eql(u8, earlier.spec.name, k.spec.name));
        const list = try c.shapes(t.allocator, k.spec);
        defer t.allocator.free(list);
        try t.expect(list.len >= 4);
        if (k.control) |at| {
            try t.expectEqual(g.Gate.shapes, at);
            controls += 1;
        } else if (k.spec.replaces != null) {
            default_off_exact += 1;
        } else {
            opt_in_approx += 1;
        }
    }
    try t.expectEqual(@as(usize, 4), controls);
    try t.expectEqual(@as(usize, 2), default_off_exact);
    try t.expectEqual(@as(usize, 4), opt_in_approx);
    const default_forms: @FieldType(flash.batch_state.Kernels, "forms") = .{};
    try t.expect(!default_forms.attn_union4);
    try t.expect(!flash.Glue.union_ops.dispatch(default_forms.attn_union4, 17, 16, un4.heads_g8, 4, 0, false, true));
    try t.expect(flash.Glue.union_ops.dispatch(true, 17, 16, un4.heads_g8, 4, 0, false, true));
}

export fn tf_compile_union4_contract(gpu: *const check_.Gpu, stream: *const cuda.Stream, glue: *const flash.Glue) c_int {
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const set = un4.Set.init(gpu.*, stream.*, gpu.gpa, glue, &list) catch return 1;
    set.deinit();
    return 0;
}

test "ReplaySSM CUDA contract late kinds cover front, folded keep, legacy chains, and null state_out chains" {
    const kinds = std.enums.values(late_k.Kind);
    try t.expectEqual(@as(usize, 6), kinds.len);
    for (kinds, 0..) |k, i| {
        const s = late_k.spec(k);
        try t.expect(s.replaces != null);
        try t.expectEqual(@as(usize, 4), s.served.len);
        for (kinds[0..i]) |earlier| try t.expect(!std.mem.eql(u8, late_k.spec(earlier).name, s.name));
    }
}
