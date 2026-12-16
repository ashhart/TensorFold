//! Multi-stream Slots interleaving, window permutations, queued ring wrapping, cancellation and warmServedMtp.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lanes = @import("lanes");
const cfg = tf.glm.config;
const st = tf.glm.state;
const fwd = tf.glm.forward;
const eng_mod = tf.glm.engine;
const slots_mod = tf.glm.slots;
const fix = @import("glm_activation32_fixture.zig");
const eng_h = @import("glm_activation32_engine.zig");
const check = eng_h.check;

const SoloResult = struct {
    a: std.mem.Allocator,
    picks: []u32,
    logits: []f32,
    next_pick: u32,
    kda_st: []u8,
    kda_cs: []u8,
    mla_keys: []u8,

    fn deinit(r: *SoloResult) void {
        r.a.free(r.picks);
        r.a.free(r.logits);
        r.a.free(r.kda_st);
        r.a.free(r.kda_cs);
        r.a.free(r.mla_keys);
    }
};

fn runSoloStream(rc: *eng_h.RunCtx, c: cfg.Config, seed: u64, prompt: []const u32, pending: u32, extra: []const u32, keep_n: u32, next_tok: u32) !SoloResult {
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 2048, seed, .{ .eh_bf16 = true });
    defer se.deinit();
    var sl = try slots_mod.Slots.init(rc.a, &se.e, 1);
    defer sl.deinit(rc.a);
    try sl.begin(0, prompt, true);
    var at: u32 = 0;
    const P: u32 = @intCast(prompt.len);
    while (at < P) {
        const n = sl.chunkRows(at, P);
        try sl.chunk(0, at, n, null);
        at += n;
    }
    const rows: u32 = 1 + @as(u32, @intCast(extra.len));
    try sl.window(&.{.{ .slot = 0, .pending = pending, .held = 0, .tokens = extra }}, null);
    const picks = try rc.a.dupe(u32, eng_mod.Engine.u32s(se.e.sc.picks, rows));
    errdefer rc.a.free(picks);
    const logits = try rc.a.dupe(f32, @as([*]const f32, @ptrCast(@alignCast(se.e.sc.logits.addr())))[0 .. @as(usize, rows) * c.vocab]);
    errdefer rc.a.free(logits);
    try sl.keep(0, keep_n);
    try sl.window(&.{.{ .slot = 0, .pending = next_tok, .held = 0, .tokens = &.{} }}, null);
    const next_pick = eng_mod.Engine.u32s(se.e.sc.picks, 1)[0];
    try sl.keep(0, 1);
    try sl.flush();
    const s = &sl.slots[0].s;
    const st_b = @as(usize, c.kda_heads) * c.kda_dim * c.kda_dim * 4;
    const cs_b = @as(usize, c.conv - 1) * 3 * c.kdaWidth() * 4;
    const k_b = @as(usize, s.pos) * c.kv_lora * 4;
    return .{
        .a = rc.a,
        .picks = picks,
        .logits = logits,
        .next_pick = next_pick,
        .kda_st = try rc.a.dupe(u8, s.kda[0].st[s.kda[0].cur].addr()[0..st_b]),
        .kda_cs = try rc.a.dupe(u8, s.kda[0].cs[s.kda[0].cur].addr()[0..cs_b]),
        .mla_keys = try rc.a.dupe(u8, s.mla[0].keys.addr()[0..k_b]),
    };
}

fn testMultiStreamOrder(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    const seed = rc.seed + 400;
    var pa: [9]u32 = undefined;
    var pb: [17]u32 = undefined;
    var pc: [33]u32 = undefined;
    for (&pa, 0..) |*t, i| t.* = @intCast((i * 11 + 2) % c.vocab);
    for (&pb, 0..) |*t, i| t.* = @intCast((i * 17 + 7) % c.vocab);
    for (&pc, 0..) |*t, i| t.* = @intCast((i * 29 + 13) % c.vocab);
    const prompts = [3][]const u32{ &pa, &pb, &pc };
    const pendings = [3]u32{ 21, 43, 65 };
    const extras = [3][]const u32{ &.{31}, &.{ 51, 52, 53, 54 }, &.{ 71, 72 } };
    const keeps = [3]u32{ 1, 3, 2 };
    const nexts = [3]u32{ 81, 82, 83 };
    var solos: [3]SoloResult = undefined;
    for (0..3) |i| solos[i] = try runSoloStream(rc, c, seed, prompts[i], pendings[i], extras[i], keeps[i], nexts[i]);
    defer for (&solos) |*s| s.deinit();
    const perms = [_][3]u32{ .{ 0, 1, 2 }, .{ 2, 0, 1 }, .{ 2, 1, 0 } };
    for (perms) |perm| {
        var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 2048, seed, .{ .eh_bf16 = true });
        defer se.deinit();
        var sl = try slots_mod.Slots.init(rc.a, &se.e, 3);
        defer sl.deinit(rc.a);
        try check((sl.pool != null) == rc.pool_env, "sl.pool mismatch vs GLM_POOL env ({any})", .{rc.pool_env});
        try check(sl.slots[1].s.kda[0].proj.addr() == sl.slots[0].s.kda[0].proj.addr(), "shared KDA proj ref missing", .{});
        try check(sl.slots[2].s.kda[0].proj.addr() == sl.slots[0].s.kda[0].proj.addr(), "slot 2 shared KDA proj ref missing", .{});
        try check(sl.slots[1].s.kda[0].st[0].addr() != sl.slots[0].s.kda[0].st[0].addr(), "KDA st must be disjoint", .{});
        try check(sl.slots[1].s.kda[0].cs[0].addr() != sl.slots[0].s.kda[0].cs[0].addr(), "KDA cs must be disjoint", .{});
        try sl.begin(0, prompts[0], true);
        try sl.begin(1, prompts[1], true);
        try sl.chunk(1, 0, 16, null);
        try sl.begin(2, prompts[2], true);
        try sl.chunk(2, 0, 16, null);
        try sl.chunk(0, 0, 9, null);
        try sl.chunk(2, 16, 16, null);
        try sl.chunk(1, 16, 1, null);
        try sl.chunk(2, 32, 1, null);
        var wins: [3]slots_mod.Win = undefined;
        for (perm, 0..) |si, wi| wins[wi] = .{ .slot = si, .pending = pendings[si], .held = 0, .tokens = extras[si] };
        try sl.window(&wins, null);
        const total: usize = 2 + 5 + 3;
        const picks_all = try rc.a.dupe(u32, eng_mod.Engine.u32s(se.e.sc.picks, total));
        defer rc.a.free(picks_all);
        const logits_all = try rc.a.dupe(f32, @as([*]const f32, @ptrCast(@alignCast(se.e.sc.logits.addr())))[0 .. total * c.vocab]);
        defer rc.a.free(logits_all);
        var row: usize = 0;
        for (perm) |si| {
            const w: usize = 1 + extras[si].len;
            try check(sl.slots[si].row0 == row, "slot {d} row0 mismatch", .{si});
            try check(std.mem.eql(u32, picks_all[row..][0..w], solos[si].picks), "perm picks mismatch slot {d}", .{si});
            try check(std.mem.eql(u8, std.mem.sliceAsBytes(logits_all[row * c.vocab ..][0 .. w * c.vocab]), std.mem.sliceAsBytes(solos[si].logits)), "perm logits mismatch slot {d}", .{si});
            row += w;
        }
        for (perm) |si| try sl.keep(si, keeps[si]);
        var next_wins: [3]slots_mod.Win = undefined;
        for (perm, 0..) |si, wi| next_wins[wi] = .{ .slot = si, .pending = nexts[si], .held = 0, .tokens = &.{} };
        try sl.window(&next_wins, null);
        const next_picks = try rc.a.dupe(u32, eng_mod.Engine.u32s(se.e.sc.picks, 3));
        defer rc.a.free(next_picks);
        for (perm, 0..) |si, wi| {
            try check(next_picks[wi] == solos[si].next_pick, "perm next decode pick mismatch slot {d}", .{si});
            try sl.keep(si, 1);
        }
        try sl.flush();
        const st_b = @as(usize, c.kda_heads) * c.kda_dim * c.kda_dim * 4;
        const cs_b = @as(usize, c.conv - 1) * 3 * c.kdaWidth() * 4;
        for (0..3) |si| {
            const s = &sl.slots[si].s;
            try check(std.mem.eql(u8, s.kda[0].st[s.kda[0].cur].addr()[0..st_b], solos[si].kda_st), "perm kda_st mismatch slot {d}", .{si});
            try check(std.mem.eql(u8, s.kda[0].cs[s.kda[0].cur].addr()[0..cs_b], solos[si].kda_cs), "perm kda_cs mismatch slot {d}", .{si});
            const k_b = @as(usize, s.pos) * c.kv_lora * 4;
            try check(std.mem.eql(u8, s.mla[0].keys.addr()[0..k_b], solos[si].mla_keys), "perm mla_keys mismatch slot {d}", .{si});
        }
        for (0..3) |si| sl.release(@intCast(si));
        rc.stats.cases += 1;
    }
}

fn testRingWrapCancelAndWarmup(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    const seed = rc.seed + 410;
    const prompt = [_]u32{ 5, 13, 29, 41, 59, 73, 89, 101, 113 };
    const modes = [_]?lanes.Sampling{ null, .{ .seed = 0x8402_99, .temperature = 0.85, .top_k = 16, .top_p = 0.95 } };
    for (modes) |samp| {
        const steps: usize = 68;
        var se_gen = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 2048, seed, .{});
        defer se_gen.deinit();
        se_gen.e.sampling = samp;
        var col = eng_h.Collect{ .a = rc.a };
        defer col.deinit();
        _ = try se_gen.e.generate(&prompt, steps, &.{}, 0, col.out());
        try check(col.toks.items.len == steps, "plain generate count mismatch", .{});
        var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 2048, seed, .{});
        defer se.deinit();
        var sl = try slots_mod.Slots.init(rc.a, &se.e, 2);
        defer sl.deinit(rc.a);
        const w_before = sl.windows;
        const d_before = sl.digest;
        try sl.warmServedMtp(&.{ 3, 7 });
        try check(!sl.slots[0].used and sl.slots[0].held_n == 0 and sl.windows == w_before and sl.digest == d_before, "warmServedMtp leaked visible state", .{});
        try sl.begin(0, &prompt, false);
        const pd = tf.glm.draw_rule.promptDraws(samp, @intCast(prompt.len), c.vocab);
        try sl.chunk(0, 0, @intCast(prompt.len), if (pd.n > 0) &pd else null);
        const t0 = eng_mod.Engine.u32s(se.e.sc.picks, 1)[0];
        try check(t0 == col.toks.items[0], "first token mismatch vs Engine.generate", .{});
        var got: [steps]u32 = undefined;
        got[0] = t0;
        const h_prev = sl.ringPut(t0);
        const h1 = try sl.queueRound(0, h_prev, samp);
        var h2 = try sl.queueRound(0, h1, samp);
        got[1] = try sl.ringGet(h1);
        var step: usize = 2;
        while (step + 1 < steps) : (step += 1) {
            const h_next = try sl.queueRound(0, h2, samp);
            got[step] = try sl.ringGet(h2);
            h2 = h_next;
        }
        got[steps - 1] = try sl.ringGet(h2);
        try check(std.mem.eql(u32, &got, col.toks.items), "ring queueRound wrap(68) mismatch vs Engine.generate", .{});
        const h_drop = try sl.queueRound(0, h2, samp);
        _ = h_drop;
        sl.release(0);
        try sl.begin(0, &prompt, false);
        try sl.chunk(0, 0, @intCast(prompt.len), if (pd.n > 0) &pd else null);
        try check(eng_mod.Engine.u32s(se.e.sc.picks, 1)[0] == t0, "fresh begin after outstanding queue cancel mismatch", .{});
        var w_got: [4]u32 = undefined;
        w_got[0] = t0;
        for (1..4) |k| {
            var wd: fwd.Draws = .{};
            if (samp) |s| if (s.temperature > 0) {
                wd = fwd.rulesFor(s, sl.slots[0].s.pos + 1, c.vocab, 1);
            };
            try sl.window(&.{.{ .slot = 0, .pending = w_got[k - 1], .held = 0, .tokens = &.{} }}, if (wd.n > 0) &wd else null);
            w_got[k] = eng_mod.Engine.u32s(se.e.sc.picks, 1)[0];
            try sl.keep(0, 1);
        }
        try check(std.mem.eql(u32, &w_got, col.toks.items[0..4]), "window decode mismatch vs ring/plain", .{});
        sl.release(0);
        rc.stats.cases += 2;
    }
}

pub fn run(rc: *eng_h.RunCtx) !void {
    try testMultiStreamOrder(rc);
    try testRingWrapCancelAndWarmup(rc);
    std.debug.print("PASS slots multi-stream/ring-wrap/cancel/warmup (pool={any})\n", .{rc.pool_env});
}
