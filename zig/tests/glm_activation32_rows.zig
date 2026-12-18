//! Full-row width 1..16 invariance, irregular splits, Engine.cut, poison guards, f64 oracle and capacity boundaries.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const cfg = tf.glm.config;
const st = tf.glm.state;
const fwd = tf.glm.forward;
const eng_mod = tf.glm.engine;
const slots_mod = tf.glm.slots;
const pool_mod = tf.glm.pool;
const fix = @import("glm_activation32_fixture.zig");
const ref = @import("glm_activation32_ref.zig");
const eng_h = @import("glm_activation32_engine.zig");
const check = eng_h.check;

const RowSnap = struct {
    a: std.mem.Allocator,
    picks: []u32,
    logits: []f32,
    hidden: []f32,
    kda_st: []u8,
    kda_cs: []u8,
    mla_keys: []u8,
    mla_ik: []u8,
    mla_ig: []u8,
    mla_pool: []u8,

    fn deinit(r: *RowSnap) void {
        r.a.free(r.picks);
        r.a.free(r.logits);
        r.a.free(r.hidden);
        r.a.free(r.kda_st);
        r.a.free(r.kda_cs);
        r.a.free(r.mla_keys);
        r.a.free(r.mla_ik);
        r.a.free(r.mla_ig);
        r.a.free(r.mla_pool);
    }

    fn expectBitwiseEqual(a: *const RowSnap, b: *const RowSnap, label: []const u8) !void {
        try check(std.mem.eql(u32, a.picks, b.picks), "{s}: picks mismatch", .{label});
        try check(std.mem.eql(u8, std.mem.sliceAsBytes(a.logits), std.mem.sliceAsBytes(b.logits)), "{s}: logits mismatch", .{label});
        try check(std.mem.eql(u8, std.mem.sliceAsBytes(a.hidden), std.mem.sliceAsBytes(b.hidden)), "{s}: hidden mismatch", .{label});
        try check(std.mem.eql(u8, a.kda_st, b.kda_st), "{s}: kda_st mismatch", .{label});
        try check(std.mem.eql(u8, a.kda_cs, b.kda_cs), "{s}: kda_cs mismatch", .{label});
        try check(std.mem.eql(u8, a.mla_keys, b.mla_keys), "{s}: mla_keys mismatch", .{label});
        try check(std.mem.eql(u8, a.mla_ik, b.mla_ik), "{s}: mla_ik mismatch", .{label});
        try check(std.mem.eql(u8, a.mla_ig, b.mla_ig), "{s}: mla_ig mismatch", .{label});
        try check(std.mem.eql(u8, a.mla_pool, b.mla_pool), "{s}: mla_pool mismatch", .{label});
    }
};

/// Poison every future cache slot past `valid` with NaN and huge finite sentinels after GPU completion.
fn poisonFuture(c: *const cfg.Config, s: *st.State, valid: u32) void {
    const cap: usize = s.cap;
    const v: usize = valid;
    const n_mla = c.countKind(.mla) + @as(usize, if (c.mtp > 0) 1 else 0);
    for (s.mla[0..n_mla]) |m| {
        if (v < cap) {
            const ks = @as([*]f32, @ptrCast(@alignCast(m.keys.addr())))[v * c.kv_lora .. cap * c.kv_lora];
            const ik = @as([*]f32, @ptrCast(@alignCast(m.ik.addr())))[v * c.i_dim .. cap * c.i_dim];
            const ig = @as([*]f32, @ptrCast(@alignCast(m.ig.addr())))[v * c.i_dim .. cap * c.i_dim];
            for (ks, 0..) |*x, i| x.* = if (i % 2 == 0) std.math.nan(f32) else 1.0e20;
            for (ik, 0..) |*x, i| x.* = if (i % 2 == 0) -1.0e20 else std.math.nan(f32);
            for (ig, 0..) |*x, i| x.* = if (i % 2 == 0) std.math.nan(f32) else 1.0e18;
        }
        const done_p: usize = v / c.kpool;
        const tot_p: usize = cap / c.kpool + 1;
        if (done_p < tot_p) {
            const pl = @as([*]f32, @ptrCast(@alignCast(m.pool.addr())))[done_p * c.i_dim .. tot_p * c.i_dim];
            for (pl, 0..) |*x, i| x.* = if (i % 2 == 0) std.math.nan(f32) else -1.0e19;
        }
    }
}

/// Run `toks` in windows sized by `widths` (cycling last width), capturing EVERY row's picks, logits and hidden.
fn runAllRows(a: std.mem.Allocator, e: *eng_mod.Engine, toks: []const u32, widths: []const u32, poison: bool) !RowSnap {
    const c = &e.c;
    const L = toks.len;
    const picks = try a.alloc(u32, L);
    errdefer a.free(picks);
    const logits = try a.alloc(f32, L * c.vocab);
    errdefer a.free(logits);
    const hidden = try a.alloc(f32, L * c.hidden);
    errdefer a.free(hidden);
    try e.sync();
    e.s.reset();
    if (poison) poisonFuture(c, &e.s, 0);
    @memcpy(eng_mod.Engine.u32s(e.prompt_ids, L), toks);
    var x = e.ctx();
    var at: u32 = 0;
    var wi: usize = 0;
    while (at < L) {
        const w = widths[@min(wi, widths.len - 1)];
        const n: u32 = @intCast(@min(@as(usize, w), L - at));
        try check(n >= 1 and n <= st.max_rows, "illegal raw forward width {d}", .{n});
        if (poison) poisonFuture(c, &e.s, at);
        var b = e.begin();
        fwd.backbone(&x, &b, e.prompt_ids.at(@as(usize, at) * 4), n, at);
        fwd.flipKda(&x);
        fwd.head(&x, &b, e.sc.hidden, e.sc.logits, e.sc.picks, n);
        try e.finish(b.cb, b.enc);
        @memcpy(picks[at..][0..n], eng_mod.Engine.u32s(e.sc.picks, n));
        @memcpy(logits[@as(usize, at) * c.vocab ..][0 .. @as(usize, n) * c.vocab], @as([*]const f32, @ptrCast(@alignCast(e.sc.logits.addr())))[0 .. @as(usize, n) * c.vocab]);
        @memcpy(hidden[@as(usize, at) * c.hidden ..][0 .. @as(usize, n) * c.hidden], @as([*]const f32, @ptrCast(@alignCast(e.sc.hidden.addr())))[0 .. @as(usize, n) * c.hidden]);
        at += n;
        wi += 1;
    }
    const kda_st_b = @as(usize, c.kda_heads) * c.kda_dim * c.kda_dim * 4;
    const kda_cs_b = @as(usize, c.conv - 1) * 3 * c.kdaWidth() * 4;
    const m = e.s.mla[0];
    return .{
        .a = a,
        .picks = picks,
        .logits = logits,
        .hidden = hidden,
        .kda_st = try a.dupe(u8, e.s.kda[0].st[e.s.kda[0].cur].addr()[0..kda_st_b]),
        .kda_cs = try a.dupe(u8, e.s.kda[0].cs[e.s.kda[0].cur].addr()[0..kda_cs_b]),
        .mla_keys = try a.dupe(u8, m.keys.addr()[0 .. L * c.kv_lora * 4]),
        .mla_ik = try a.dupe(u8, m.ik.addr()[0 .. L * c.i_dim * 4]),
        .mla_ig = try a.dupe(u8, m.ig.addr()[0 .. L * c.i_dim * 4]),
        .mla_pool = try a.dupe(u8, m.pool.addr()[0 .. (L / c.kpool) * c.i_dim * 4]),
    };
}

fn testWidthsAndOracle(rc: *eng_h.RunCtx, absorbed: bool) !void {
    const c = fix.synthConfig(.f32);
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 96, rc.seed + if (absorbed) @as(u64, 101) else 100, .{ .absorbed = absorbed, .mixed = true });
    defer se.deinit();
    var toks40: [40]u32 = undefined;
    for (&toks40, 0..) |*t, i| t.* = @intCast((i * 23 + 11) % c.vocab);
    var ref1 = try runAllRows(rc.a, &se.e, &toks40, &.{1}, true);
    defer ref1.deinit();
    for (1..17) |w| {
        const wa = [_]u32{@intCast(w)};
        var got = try runAllRows(rc.a, &se.e, &toks40, &wa, true);
        defer got.deinit();
        try ref1.expectBitwiseEqual(&got, "width-sweep");
        rc.stats.cases += 1;
    }
    const splits = [_][]const u32{
        &.{ 7, 9, 1, 16, 7 },
        &.{ 16, 15, 2, 7 },
        &.{ 1, 16, 16, 7 },
        &.{ 15, 2, 16, 7 },
    };
    for (splits) |sp| {
        var got = try runAllRows(rc.a, &se.e, &toks40, sp, true);
        defer got.deinit();
        try ref1.expectBitwiseEqual(&got, "irregular-split");
        rc.stats.cases += 1;
    }
    for ([_]usize{ 3, 4, 5, 15, 16, 17, 31, 32, 33 }) |len| {
        var s1 = try runAllRows(rc.a, &se.e, toks40[0..len], &.{1}, true);
        defer s1.deinit();
        var s16 = try runAllRows(rc.a, &se.e, toks40[0..len], &.{16}, true);
        defer s16.deinit();
        try s1.expectBitwiseEqual(&s16, "length-boundary");
        rc.stats.cases += 1;
    }
    var rs = try ref.RefState.init(rc.a, &c, 96);
    defer rs.deinit();
    var hid64: [256]f64 = undefined;
    var log64: [256]f64 = undefined;
    var worst: f64 = 0;
    for (toks40, 0..) |tok, r| {
        ref.stepBackboneAndHead(&c, se.e.w, &rs, tok, &hid64, &log64, false);
        for (0..c.vocab) |j| worst = @max(worst, @abs(@as(f64, ref1.logits[r * c.vocab + j]) - log64[j]));
    }
    rc.stats.max_f32_err = @max(rc.stats.max_f32_err, worst);
    try check(worst < 1e-3, "rows f32 vs f64 oracle worst={e}", .{worst});
    var base_col = eng_h.Collect{ .a = rc.a };
    defer base_col.deinit();
    se.e.cut = 0;
    _ = try se.e.generate(toks40[0..33], 4, &.{}, 0, base_col.out());
    for ([_]u32{ 5, 15, 16, 17, 31 }) |cut_at| {
        var cut_col = eng_h.Collect{ .a = rc.a };
        defer cut_col.deinit();
        se.e.cut = cut_at;
        _ = try se.e.generate(toks40[0..33], 4, &.{}, 0, cut_col.out());
        try check(std.mem.eql(u32, base_col.toks.items, cut_col.toks.items), "Engine.cut={d} changed reply", .{cut_at});
    }
    se.e.cut = 0;
    rc.stats.cases += 5;
}

fn testStaleChunkAndBoundaries(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 512, rc.seed + 102, .{});
    defer se.deinit();
    se.e.chunk_rows = 64;
    var sl = try slots_mod.Slots.init(rc.a, &se.e, 1);
    defer sl.deinit(rc.a);
    const cap = pool_mod.capacity(&sl);
    if (sl.pool != null) {
        const blocks = se.e.s.cap / pool_mod.Pool.block;
        try check(cap == blocks * pool_mod.Pool.block - c.kpool, "pool capacity mismatch: {d}", .{cap});
    } else {
        try check(cap == se.e.s.cap, "unpooled capacity mismatch: {d}", .{cap});
    }
    try check(sl.chunkRows(0, 33) == st.max_rows and sl.chunkRows(16, 33) == st.max_rows and sl.chunkRows(32, 33) == 1, "chunkRows f32 cap wrong", .{});
    var p17: [17]u32 = undefined;
    for (&p17, 0..) |*t, i| t.* = @intCast((i * 13 + 3) % c.vocab);
    try sl.begin(0, &p17, true);
    try check(sl.chunk(0, 0, 17, null) == error.ChunkOutOfStep, "direct 17-row chunk with stale chunk_rows=64 must fail", .{});
    try check(sl.slots[0].s.pos == 0 and sl.slots[0].s.mtp_pos == 0, "failed chunk must not mutate slot state", .{});
    try check(sl.chunk(0, 0, 0, null) == error.ChunkOutOfStep, "zero chunk must fail", .{});
    try check(sl.chunk(0, 1, 1, null) == error.ChunkOutOfStep, "out-of-step at must fail", .{});
    try sl.chunk(0, 0, 16, null);
    try sl.chunk(0, 16, 1, null);
    try check(sl.slots[0].s.pos == 17, "legal 16+1 chunk must advance pos to 17", .{});
    sl.release(0);
    const max_p = cap - st.max_rows - 1;
    const big = try rc.a.alloc(u32, max_p + 2);
    defer rc.a.free(big);
    for (big, 0..) |*t, i| t.* = @intCast(i % c.vocab);
    try check(sl.begin(0, big[0 .. max_p + 1], false) == error.ContextFull, "begin at cap-16 must fail ContextFull", .{});
    try sl.begin(0, big[0..max_p], false);
    sl.release(0);
    var se_b = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 32, rc.seed + 103, .{});
    defer se_b.deinit();
    var col = eng_h.Collect{ .a = rc.a };
    defer col.deinit();
    try check(se_b.e.generate(big[0..29], 2, &.{}, 1, col.out()) == error.ContextFull, "generate past cap must fail ContextFull", .{});
    const ok_res = try se_b.e.generate(big[0..28], 2, &.{}, 1, col.out());
    try check(ok_res.generated == 2, "generate exact cap boundary must pass", .{});
    if (!rc.pool_env) {
        var se_u = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 24, rc.seed + 104, .{});
        defer se_u.deinit();
        var sl_u = try slots_mod.Slots.init(rc.a, &se_u.e, 1);
        defer sl_u.deinit(rc.a);
        try sl_u.begin(0, big[0..7], false);
        try sl_u.chunk(0, 0, 7, null);
        sl_u.slots[0].s.pos = 22;
        try check(sl_u.window(&.{.{ .slot = 0, .pending = 1, .held = 0, .tokens = &.{2} }}, null) == error.WindowOutOfStep, "window past pos+rows+1 must fail WindowOutOfStep", .{});
        try sl_u.window(&.{.{ .slot = 0, .pending = 1, .held = 0, .tokens = &.{} }}, null);
        try sl_u.keep(0, 1);
        try sl_u.flush();
        try check(sl_u.slots[0].s.pos == 23, "exact window boundary pos=23", .{});
        const h0 = sl_u.ringPut(3);
        try check(sl_u.queueRound(0, h0, null) == error.ContextFull, "queueRound at pos+2>cap must fail ContextFull", .{});
        sl_u.slots[0].s.pos = 22;
        const h1 = try sl_u.queueRound(0, h0, null);
        _ = try sl_u.ringGet(h1);
        sl_u.release(0);
    }
    var se_g = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 20, rc.seed + 105, .{});
    defer se_g.deinit();
    var guard_snap = try runAllRows(rc.a, &se_g.e, big[0..19], &.{ 16, 3 }, true);
    defer guard_snap.deinit();
    var guard_full = try runAllRows(rc.a, &se_g.e, big[0..20], &.{ 16, 4 }, true);
    defer guard_full.deinit();
    try check(std.mem.eql(u8, guard_snap.mla_keys, guard_full.mla_keys[0 .. 19 * c.kv_lora * 4]), "cap-1 vs cap prefix keys mismatch", .{});
    rc.stats.cases += 10;
}

pub fn run(rc: *eng_h.RunCtx) !void {
    try testWidthsAndOracle(rc, false);
    try testWidthsAndOracle(rc, true);
    try testStaleChunkAndBoundaries(rc);
    std.debug.print("PASS rows/widths/poison/boundaries (worst_f32_err={e:.3})\n", .{rc.stats.max_f32_err});
}
