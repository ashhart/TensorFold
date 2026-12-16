//! Kept snapshots (save/restore/copyOut/spill), MTP lookahead, pooled relocation and pool_move.prefix verification.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const cfg = tf.glm.config;
const st = tf.glm.state;
const eng_mod = tf.glm.engine;
const slots_mod = tf.glm.slots;
const snapshot = tf.glm.snapshot;
const pool_mod = tf.glm.pool;
const pool_move = tf.glm.pool_move;
const fix = @import("glm_activation32_fixture.zig");
const eng_h = @import("glm_activation32_engine.zig");
const check = eng_h.check;

fn runChunks(sl: *slots_mod.Slots, slot_i: u32, start: u32, end: u32) !void {
    var at = start;
    while (at < end) {
        const n = sl.chunkRows(at, end);
        try sl.chunk(slot_i, at, n, null);
        at += n;
    }
}

fn checkResumeMatchesFresh(rc: *eng_h.RunCtx, se: *eng_h.SynthEngine, sl: *slots_mod.Slots, slot_i: u32, snap_id: u32, prompt: []const u32, at: u32, seed: u64) !void {
    try sl.begin(slot_i, prompt, true);
    try sl.restore(slot_i, snap_id);
    try check(sl.slots[slot_i].s.pos == at and sl.slots[slot_i].s.mtp_pos == at, "restore must set pos and mtp_pos to {d}", .{at});
    try runChunks(sl, slot_i, at, @intCast(prompt.len));
    const got_pick = eng_mod.Engine.u32s(se.e.sc.picks, 1)[0];
    const got_logits = try rc.a.dupe(u8, se.e.sc.logits.addr()[0 .. se.e.c.vocab * 4]);
    defer rc.a.free(got_logits);
    const st_b = @as(usize, se.e.c.kda_heads) * se.e.c.kda_dim * se.e.c.kda_dim * 4;
    const got_kda = try rc.a.dupe(u8, sl.slots[slot_i].s.kda[0].st[sl.slots[slot_i].s.kda[0].cur].addr()[0..st_b]);
    defer rc.a.free(got_kda);
    const got_keys = try rc.a.dupe(u8, sl.slots[slot_i].s.mla[0].keys.addr()[0 .. prompt.len * se.e.c.kv_lora * 4]);
    defer rc.a.free(got_keys);
    var se_f = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, se.e.c, se.e.s.cap, seed, .{ .eh_bf16 = true });
    defer se_f.deinit();
    var sl_f = try slots_mod.Slots.init(rc.a, &se_f.e, 1);
    defer sl_f.deinit(rc.a);
    try sl_f.begin(0, prompt, true);
    try runChunks(&sl_f, 0, 0, @intCast(prompt.len));
    const want_pick = eng_mod.Engine.u32s(se_f.e.sc.picks, 1)[0];
    const want_logits = se_f.e.sc.logits.addr()[0 .. se.e.c.vocab * 4];
    const want_kda = sl_f.slots[0].s.kda[0].st[sl_f.slots[0].s.kda[0].cur].addr()[0..st_b];
    const want_keys = sl_f.slots[0].s.mla[0].keys.addr()[0 .. prompt.len * se.e.c.kv_lora * 4];
    try check(got_pick == want_pick and std.mem.eql(u8, got_logits, want_logits), "resumed logits/pick mismatch at={d}", .{at});
    try check(std.mem.eql(u8, got_kda, want_kda) and std.mem.eql(u8, got_keys, want_keys), "resumed KDA/MLA state mismatch at={d}", .{at});
    sl.release(slot_i);
    sl_f.release(0);
}

fn testSaveRestoreAndCopyOut(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    const seed = rc.seed + 600;
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 1024, seed, .{ .eh_bf16 = true });
    defer se.deinit();
    var sl = try slots_mod.Slots.init(rc.a, &se.e, 2);
    defer sl.deinit(rc.a);
    var base: [280]u32 = undefined;
    for (&base, 0..) |*t, i| t.* = @intCast((i * 19 + 5) % c.vocab);
    for ([_]u32{ 3, 4, 5, 15, 16, 17, 31, 32, 33, 260 }) |at| {
        const plen = at + 6;
        try sl.begin(0, base[0..plen], true);
        try runChunks(&sl, 0, 0, at);
        const snap_r = try sl.save(0, at, 0, true);
        const snap_w = try sl.save(0, at, 0, false);
        sl.release(0);
        var edited = try rc.a.dupe(u32, base[0..plen]);
        defer rc.a.free(edited);
        edited[at + 1] = (edited[at + 1] + 17) % c.vocab;
        try checkResumeMatchesFresh(rc, &se, &sl, 0, snap_r.id, edited, at, seed);
        try checkResumeMatchesFresh(rc, &se, &sl, 1, snap_w.id, edited, at, seed);
        sl.drop(snap_r.id);
        sl.drop(snap_w.id);
        rc.stats.cases += 1;
    }
    try sl.begin(0, base[0..24], true);
    try runChunks(&sl, 0, 0, 16);
    try se.e.sync();
    const stamp_val: u32 = 0x5a5a_c3c3;
    const n_mla = c.countKind(.mla) + 1;
    for (sl.slots[0].s.mla[0..n_mla]) |m| {
        const tail_pool = @as([*]u32, @ptrCast(@alignCast(m.pool.addr() + (16 / c.kpool) * c.i_dim * 4)))[0..c.i_dim];
        @memset(tail_pool, stamp_val);
    }
    const whole_ref = try sl.save(0, 16, 0, false);
    const res_snap = try sl.save(0, 16, 0, true);
    try check(res_snap.home != null and res_snap.home.? == 0, "resident save must record home=0", .{});
    const GrowCtx = struct {
        allow: bool,
        asked: u64 = 0,
        fn cb(ctx: *anyopaque, _: *anyopaque, extra: u64) bool {
            const g: *@This() = @ptrCast(@alignCast(ctx));
            g.asked = extra;
            return g.allow;
        }
    };
    var g_ok = GrowCtx{ .allow = true };
    sl.grow = .{ .ctx = &g_ok, .f = GrowCtx.cb };
    var out_ids: std.ArrayList(u32) = .empty;
    defer out_ids.deinit(rc.a);
    try sl.copyOut(0, 8, &out_ids, rc.a);
    try check(out_ids.items.len == 1 and out_ids.items[0] == res_snap.id, "copyOut must return spilled snap id", .{});
    try check(res_snap.home == null and res_snap.bytes == whole_ref.bytes and g_ok.asked > 0, "copyOut must promote snap to whole", .{});
    try check(std.mem.eql(u8, res_snap.buf.contents()[0..res_snap.bytes], whole_ref.buf.contents()[0..whole_ref.bytes]), "copyOut spill bytes must match simultaneous whole save including stamped partial pool row", .{});
    sl.release(0);
    try checkResumeMatchesFresh(rc, &se, &sl, 1, res_snap.id, base[0..24], 16, seed);
    sl.drop(whole_ref.id);
    sl.drop(res_snap.id);
    try sl.begin(0, base[0..24], true);
    try runChunks(&sl, 0, 0, 16);
    const deny_snap = try sl.save(0, 16, 0, true);
    var g_no = GrowCtx{ .allow = false };
    sl.grow = .{ .ctx = &g_no, .f = GrowCtx.cb };
    out_ids.clearRetainingCapacity();
    try sl.copyOut(0, 8, &out_ids, rc.a);
    try check(g_no.asked > 0 and out_ids.items.len == 0 and deny_snap.home.? == 0 and sl.usable(deny_snap), "denied grow must keep snap resident and usable", .{});
    sl.grow = null;
    try sl.chunk(0, 16, 4, null);
    try check(sl.usable(deny_snap), "writing at the mark must preserve the snapshot", .{});
    try se.e.sync();
    sl.slots[0].s.reset();
    try sl.chunk(0, 0, 8, null);
    try check(deny_snap.stale and !sl.usable(deny_snap), "overwrite must stale the resident snapshot", .{});
    sl.release(0);
    sl.drop(deny_snap.id);
    rc.stats.cases += 4;
}

fn testPoolRelocationAndMove(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    const seed = rc.seed + 620;
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 3 * pool_mod.Pool.block, seed, .{ .eh_bf16 = true });
    defer se.deinit();
    var sl = try slots_mod.Slots.init(rc.a, &se.e, 2);
    defer sl.deinit(rc.a);
    if (sl.pool != null) {
        var p310: [310]u32 = undefined;
        for (&p310, 0..) |*t, i| t.* = @intCast((i * 13 + 9) % c.vocab);
        try sl.begin(0, p310[0..20], true);
        try check(sl.slots[0].region.?.start == 0 and sl.slots[0].region.?.blocks == 1, "temp occupant must take block 0", .{});
        try sl.begin(1, &p310, true);
        try check(sl.slots[1].region.?.start == 1 and sl.slots[1].region.?.blocks == 2, "2-block prefix must take blocks [1,2]", .{});
        try runChunks(&sl, 1, 0, 301);
        const held_snap = try sl.save(1, 301, 0, true);
        sl.release(0);
        sl.release(1);
        try check(held_snap.held != null and held_snap.held.?[0] == 1 and held_snap.held.?[1] == 2, "released 2-block snap must hold [1,2]", .{});
        try pool_mod.reserve(&sl, 0, 520, held_snap);
        try check(held_snap.held.?[0] == 0 and sl.slots[0].region.?.start == 0 and sl.slots[0].region.?.blocks == 3, "3-block request must relocate held prefix from 1 to 0", .{});
        var p520: [520]u32 = undefined;
        @memcpy(p520[0..310], &p310);
        for (310..520) |i| p520[i] = @intCast((i * 7 + 3) % c.vocab);
        try checkResumeMatchesFresh(rc, &se, &sl, 0, held_snap.id, p520[0..310], 301, seed);
        sl.drop(held_snap.id);
        try pool_mod.reserve(&sl, 0, 520, null);
        try check(pool_mod.reserve(&sl, 1, 100, null) == error.PoolFull, "full 3-block pool must return PoolFull", .{});
        sl.slots[0].region = null;
        rc.stats.cases += 2;
    }
    var se_m = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 3 * pool_mod.Pool.block, seed + 1, .{});
    defer se_m.deinit();
    const n_mla = c.countKind(.mla) + 1;
    const base = se_m.e.s.mla[0..n_mla];
    const A: usize = c.actBytes();
    const guard_byte: u8 = 0xee;
    for ([_]u32{ 301, 304 }) |at| {
        for ([_][2]u32{ .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 } }) |dir| {
            const from = dir[0];
            const to = dir[1];
            var saved: [2][4][]u8 = undefined;
            for (base, 0..) |m, mi| {
                const refs = .{ m.keys, m.ik, m.ig, m.pool };
                const strides = [_]usize{ c.kv_lora * A, c.i_dim * A, c.i_dim * A, c.i_dim * A };
                inline for (refs, strides, 0..) |r, stride, k| {
                    const div: usize = if (k == 3) c.kpool else 1;
                    const tot = 3 * 256 / div * stride;
                    @memset(r.addr()[0..tot], guard_byte);
                    const src = @as(usize, from) * 256 / div * stride;
                    const n = (@as(usize, at) / div + @intFromBool(k == 3)) * stride;
                    for (0..n) |bi| r.addr()[src + bi] = @truncate((mi * 37 + k * 13 + bi * 7 + at) & 0xff);
                    saved[mi][k] = try rc.a.dupe(u8, r.addr()[src..][0..n]);
                }
            }
            defer for (0..n_mla) |mi| for (0..4) |k| rc.a.free(saved[mi][k]);
            pool_move.prefix(&c, base, from, to, at);
            for (base, 0..) |m, mi| {
                const refs = .{ m.keys, m.ik, m.ig, m.pool };
                const strides = [_]usize{ c.kv_lora * A, c.i_dim * A, c.i_dim * A, c.i_dim * A };
                inline for (refs, strides, 0..) |r, stride, k| {
                    const div: usize = if (k == 3) c.kpool else 1;
                    const dst = @as(usize, to) * 256 / div * stride;
                    const n = (@as(usize, at) / div + @intFromBool(k == 3)) * stride;
                    try check(std.mem.eql(u8, r.addr()[dst..][0..n], saved[mi][k]), "pool_move {d}->{d} at={d} mi={d} k={d} mismatch", .{ from, to, at, mi, k });
                    if (from == 0 and to == 1) {
                        try check(r.addr()[0] == saved[mi][k][0], "pool_move 0->1 corrupted untouched prefix before dst", .{});
                    }
                    const tot = 3 * 256 / div * stride;
                    if (dst + n < tot) try check(r.addr()[tot - 1] == guard_byte, "pool_move overwrote tail guard byte", .{});
                }
            }
            rc.stats.cases += 1;
        }
    }
}

pub fn run(rc: *eng_h.RunCtx) !void {
    try testSaveRestoreAndCopyOut(rc);
    try testPoolRelocationAndMove(rc);
    std.debug.print("PASS cache save/restore/copyOut/spill/relocate/pool_move\n", .{});
}
