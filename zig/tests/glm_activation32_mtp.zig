//! MTP variants, draftAll/finishDraft branches, real acceptance/rejection, zero replay, cancel and grammar masking.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lanes = @import("lanes");
const cfg = tf.glm.config;
const st = tf.glm.state;
const fwd = tf.glm.forward;
const mtp = tf.glm.mtp;
const eng_mod = tf.glm.engine;
const slots_mod = tf.glm.slots;
const draw_rule = tf.glm.draw_rule;
const fix = @import("glm_activation32_fixture.zig");
const ref = @import("glm_activation32_ref.zig");
const eng_h = @import("glm_activation32_engine.zig");
const check = eng_h.check;

/// Bias rows `pos_tok` (+1) and `neg_tok` (-1) with zero elsewhere so argmax always picks one of those two.
fn forcePairWinner(q: tf.glm.weights.Affine, pos_tok: u32, neg_tok: u32) void {
    const rw: usize = @as(usize, q.k) * q.bits / 32;
    const rg: usize = q.k / q.group;
    const ws = @as([*]u32, @ptrCast(@alignCast(q.w.addr())));
    const ss = @as([*]u16, @ptrCast(@alignCast(q.s.addr())));
    const bs = @as([*]u16, @ptrCast(@alignCast(q.b.addr())));
    for (0..q.n) |r| {
        @memset(ws[r * rw ..][0..rw], 0);
        @memset(ss[r * rg ..][0..rg], 0);
        const bv: f32 = if (r == pos_tok) 1.0 else if (r == neg_tok) -1.0 else 0.0;
        @memset(bs[r * rg ..][0..rg], fix.toBf(bv));
    }
}

fn testMtpVariantsAndF64(rc: *eng_h.RunCtx) !void {
    const prompt = [_]u32{ 4, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 91, 99, 107, 115, 123, 131, 139, 147 };
    var c_no = fix.synthConfig(.f32);
    c_no.mtp = 0;
    var se_no = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c_no, 128, rc.seed + 500, .{});
    defer se_no.deinit();
    try check(!se_no.e.hasMtp() and se_no.e.w.mtp == null, "c.mtp=0 must have w.mtp=null", .{});
    var col_no = eng_h.Collect{ .a = rc.a };
    defer col_no.deinit();
    const r_no = try se_no.e.generate(&prompt, 6, &.{}, 3, col_no.out());
    try check(r_no.drafted == 0 and r_no.generated == 6, "absent MTP must decode plain", .{});
    const Variant = struct { eh_bf16: bool, draft_head: bool, dv: u32 };
    const vars = [_]Variant{
        .{ .eh_bf16 = false, .draft_head = false, .dv = 256 },
        .{ .eh_bf16 = true, .draft_head = false, .dv = 252 },
        .{ .eh_bf16 = false, .draft_head = true, .dv = 252 },
        .{ .eh_bf16 = true, .draft_head = true, .dv = 256 },
    };
    const c = fix.synthConfig(.f32);
    for (vars, 0..) |v, vi| {
        var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 128, rc.seed + 510 + vi, .{ .eh_bf16 = v.eh_bf16, .draft_head = v.draft_head, .draft_vocab = v.dv });
        defer se.deinit();
        var plain = eng_h.Collect{ .a = rc.a };
        defer plain.deinit();
        _ = try se.e.generate(&prompt, 8, &.{}, 0, plain.out());
        se.e.rank_log = true;
        for ([_]usize{ 1, 2, 3 }) |d| {
            var drafted = eng_h.Collect{ .a = rc.a };
            defer drafted.deinit();
            const r = try se.e.generate(&prompt, 8, &.{}, d, drafted.out());
            try check(std.mem.eql(u32, plain.toks.items, drafted.toks.items), "MTP variant {d} depth {d} differs from plain", .{ vi, d });
            try check(r.drafted > 0, "MTP variant {d} depth {d} drafted zero", .{ vi, d });
            rc.stats.drafted += r.drafted;
            rc.stats.accepted += r.accepted;
            rc.stats.rejected += r.drafted - r.accepted;
        }
        se.e.rank_log = false;
        se.e.sampling = .{ .seed = rc.seed + 900 + vi, .temperature = 0.75, .top_k = 16, .top_p = 0.95 };
        var sp0 = eng_h.Collect{ .a = rc.a };
        defer sp0.deinit();
        _ = try se.e.generate(&prompt, 8, &.{}, 0, sp0.out());
        var sp3 = eng_h.Collect{ .a = rc.a };
        defer sp3.deinit();
        const rs3 = try se.e.generate(&prompt, 8, &.{}, 3, sp3.out());
        try check(std.mem.eql(u32, sp0.toks.items, sp3.toks.items), "sampled MTP variant {d} differs from plain", .{vi});
        rc.stats.drafted += rs3.drafted;
        rc.stats.accepted += rs3.accepted;
        rc.stats.rejected += rs3.drafted - rs3.accepted;
        rc.stats.cases += 4;
    }
    var se_acc = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 128, rc.seed + 520, .{ .eh_bf16 = false, .draft_head = false, .draft_vocab = 252 });
    defer se_acc.deinit();
    forcePairWinner(se_acc.e.w.head, 42, 43);
    var acc_p = eng_h.Collect{ .a = rc.a };
    defer acc_p.deinit();
    _ = try se_acc.e.generate(prompt[0..8], 8, &.{}, 0, acc_p.out());
    var acc_d = eng_h.Collect{ .a = rc.a };
    defer acc_d.deinit();
    const r_acc = try se_acc.e.generate(prompt[0..8], 8, &.{}, 3, acc_d.out());
    try check(std.mem.eql(u32, acc_p.toks.items, acc_d.toks.items) and r_acc.accepted > 0, "forced-winner tied head must produce real acceptance", .{});
    rc.stats.accepted += r_acc.accepted;
    rc.stats.drafted += r_acc.drafted;
    var se_rej = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 128, rc.seed + 521, .{ .eh_bf16 = true, .draft_head = true, .draft_vocab = 252 });
    defer se_rej.deinit();
    forcePairWinner(se_rej.e.w.head, 42, 43);
    forcePairWinner(se_rej.e.w.draft_head.?, 98, 99);
    var rej_p = eng_h.Collect{ .a = rc.a };
    defer rej_p.deinit();
    _ = try se_rej.e.generate(prompt[0..8], 6, &.{}, 0, rej_p.out());
    var rej_d = eng_h.Collect{ .a = rc.a };
    defer rej_d.deinit();
    const r_rej = try se_rej.e.generate(prompt[0..8], 6, &.{}, 3, rej_d.out());
    try check(std.mem.eql(u32, rej_p.toks.items, rej_d.toks.items) and r_rej.accepted == 0 and r_rej.drafted > 0, "divergent draft head must reject cleanly", .{});
    rc.stats.rejected += r_rej.drafted;
    var se_ref = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 96, rc.seed + 530, .{ .eh_bf16 = true, .draft_head = true, .draft_vocab = 252 });
    defer se_ref.deinit();
    var rs = try ref.RefState.init(rc.a, &c, 96);
    defer rs.deinit();
    var hid64: [3][256]f64 = undefined;
    var log64: [256]f64 = undefined;
    for (0..3) |r| ref.stepBackboneAndHead(&c, se_ref.e.w, &rs, prompt[r], &hid64[r], &log64, false);
    @memcpy(eng_mod.Engine.u32s(se_ref.e.prompt_ids, 4), prompt[0..4]);
    var x = se_ref.e.ctx();
    var b = se_ref.e.begin();
    fwd.backbone(&x, &b, se_ref.e.prompt_ids, 3, 0);
    fwd.flipKda(&x);
    try se_ref.e.finish(b.cb, b.enc);
    for (0..3) |r| {
        eng_mod.Engine.u32s(se_ref.e.sc.next, 1)[0] = prompt[r + 1];
        var xm = se_ref.e.ctx();
        xm.draft_vocab = 252;
        var bm = se_ref.e.begin();
        mtp.run(&xm, &bm, se_ref.e.sc.hidden.at(r * c.hidden * 4), se_ref.e.sc.next, 1, @intCast(r), se_ref.e.sc.m_picks);
        try se_ref.e.finish(bm.cb, bm.enc);
        var mx64: [256]f64 = undefined;
        var ml64: [252]f64 = undefined;
        ref.stepMtp(&c, se_ref.e.w, &rs, &hid64[r], prompt[r + 1], 252, &mx64, &ml64);
        const mlg = @as([*]const f32, @ptrCast(@alignCast(se_ref.e.sc.m_logits.addr())))[0..252];
        var worst: f64 = 0;
        for (0..252) |j| worst = @max(worst, @abs(@as(f64, mlg[j]) - ml64[j]));
        try check(worst < 1e-3, "stepMtp row {d} f64 mismatch worst={e}", .{ r, worst });
    }
    rc.stats.cases += 6;
}

fn testSlotsDraftBranchesAndCancel(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    const seed = rc.seed + 540;
    const p = [4][10]u32{
        .{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 },
        .{ 5, 9, 13, 17, 21, 25, 29, 33, 37, 41 },
        .{ 6, 10, 14, 18, 22, 26, 30, 34, 38, 42 },
        .{ 8, 12, 16, 20, 24, 28, 32, 36, 40, 44 },
    };
    const depths = [4]u32{ 1, 3, 0, 2 };
    const samps = [4]?lanes.Sampling{
        null,
        .{ .seed = 0x551, .temperature = 0.8, .top_k = 12, .top_p = 0.9 },
        null,
        .{ .seed = 0x553, .temperature = 0.7, .top_k = 16, .top_p = 0.95 },
    };
    var solo_held: [4][3]u32 = @splat(@splat(0));
    var solo_mtp_pos: [4]u32 = @splat(0);
    for (0..4) |si| {
        for ([_]bool{ false, true }) |early| {
            var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 2048, seed, .{ .draft_vocab = 252 });
            defer se.deinit();
            se.e.early_draft = early;
            var sl = try slots_mod.Slots.init(rc.a, &se.e, 1);
            defer sl.deinit(rc.a);
            try sl.begin(0, &p[si], true);
            try sl.chunk(0, 0, 6, null);
            try check(sl.slots[0].s.mtp_pos == 6, "nonfinal chunk must absorb all 6 rows", .{});
            try sl.chunk(0, 6, 4, null);
            try check(sl.slots[0].s.mtp_pos == 9, "final chunk must leave mtp_pos=P-1", .{});
            const f0 = eng_mod.Engine.u32s(se.e.sc.picks, 1)[0];
            try sl.draftAll(&.{.{ .slot = 0, .prompt = true, .follow = &.{f0}, .depth = depths[si], .sampling = samps[si] }});
            try sl.window(&.{.{ .slot = 0, .pending = f0, .held = depths[si], .tokens = &.{101} }}, null);
            try check(sl.keep(0, 0) == error.KeepOutOfStep, "Slots.keep(0) must return KeepOutOfStep", .{});
            try sl.keep(0, 2);
            try sl.draftAll(&.{.{ .slot = 0, .prompt = false, .follow = &.{ 101, 102 }, .depth = depths[si], .sampling = samps[si] }});
            var hbuf: [3]u32 = @splat(0);
            if (depths[si] > 0) try sl.heldTokens(0, hbuf[0..depths[si]]);
            try sl.flush();
            if (!early) {
                solo_held[si] = hbuf;
                solo_mtp_pos[si] = sl.slots[0].s.mtp_pos;
            } else {
                try check(std.mem.eql(u32, hbuf[0..depths[si]], solo_held[si][0..depths[si]]), "early_draft=true direct last>0 differs for stream {d}", .{si});
                try check(sl.slots[0].s.mtp_pos == solo_mtp_pos[si], "early_draft=true mtp_pos differs", .{});
            }
            sl.release(0);
        }
    }
    var se4 = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 2048, seed, .{ .draft_vocab = 252 });
    defer se4.deinit();
    var sl4 = try slots_mod.Slots.init(rc.a, &se4.e, 4);
    defer sl4.deinit(rc.a);
    var firsts: [4]u32 = undefined;
    for (0..4) |si| {
        try sl4.begin(@intCast(si), &p[si], true);
        try sl4.chunk(@intCast(si), 0, 6, null);
        try sl4.chunk(@intCast(si), 6, 4, null);
        firsts[si] = eng_mod.Engine.u32s(se4.e.sc.picks, 1)[0];
    }
    try sl4.draftAll(&.{
        .{ .slot = 0, .prompt = true, .follow = &.{firsts[0]}, .depth = depths[0], .sampling = samps[0] },
        .{ .slot = 1, .prompt = true, .follow = &.{firsts[1]}, .depth = depths[1], .sampling = samps[1] },
        .{ .slot = 2, .prompt = true, .follow = &.{firsts[2]}, .depth = depths[2], .sampling = samps[2] },
        .{ .slot = 3, .prompt = true, .follow = &.{firsts[3]}, .depth = depths[3], .sampling = samps[3] },
    });
    try sl4.window(&.{
        .{ .slot = 0, .pending = firsts[0], .held = depths[0], .tokens = &.{101} },
        .{ .slot = 1, .pending = firsts[1], .held = depths[1], .tokens = &.{101} },
        .{ .slot = 2, .pending = firsts[2], .held = depths[2], .tokens = &.{101} },
        .{ .slot = 3, .pending = firsts[3], .held = depths[3], .tokens = &.{101} },
    }, null);
    for (0..4) |si| try sl4.keep(@intCast(si), 2);
    try sl4.draftAll(&.{
        .{ .slot = 0, .prompt = false, .follow = &.{ 101, 102 }, .depth = depths[0], .sampling = samps[0] },
        .{ .slot = 1, .prompt = false, .follow = &.{ 101, 102 }, .depth = depths[1], .sampling = samps[1] },
        .{ .slot = 2, .prompt = false, .follow = &.{ 101, 102 }, .depth = depths[2], .sampling = samps[2] },
        .{ .slot = 3, .prompt = false, .follow = &.{ 101, 102 }, .depth = depths[3], .sampling = samps[3] },
    });
    for (0..4) |si| {
        var hbuf: [3]u32 = @splat(0);
        if (depths[si] > 0) try sl4.heldTokens(@intCast(si), hbuf[0..depths[si]]);
        try check(std.mem.eql(u32, hbuf[0..depths[si]], solo_held[si][0..depths[si]]), "multi-stream [1,3,0,2] heldTokens differs slot {d}", .{si});
        try check(sl4.slots[si].s.mtp_pos == solo_mtp_pos[si], "multi-stream mtp_pos differs slot {d}", .{si});
    }
    try sl4.window(&.{
        .{ .slot = 2, .pending = 103, .held = 0, .tokens = &.{} },
        .{ .slot = 3, .pending = 104, .held = 0, .tokens = &.{105} },
    }, null);
    try sl4.keep(2, 1);
    try sl4.keep(3, 1);
    try sl4.draftAll(&.{
        .{ .slot = 2, .prompt = false, .follow = &.{103}, .depth = 0, .sampling = null },
        .{ .slot = 3, .prompt = false, .follow = &.{104}, .depth = 2, .sampling = samps[3] },
    });
    var h_one: [2]u32 = undefined;
    try sl4.heldTokens(3, &h_one);
    try sl4.flush();
    for (0..4) |si| sl4.release(@intCast(si));
    var se_k = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 512, seed, .{});
    defer se_k.deinit();
    var sl_k = try slots_mod.Slots.init(rc.a, &se_k.e, 2);
    defer sl_k.deinit(rc.a);
    try sl_k.begin(0, &p[0], false);
    try sl_k.chunk(0, 0, 6, null);
    try sl_k.begin(1, &p[1], false);
    try sl_k.chunk(1, 0, 6, null);
    const st_b = @as(usize, c.kda_heads) * c.kda_dim * c.kda_dim * 4;
    const before_st = try rc.a.dupe(u8, sl_k.slots[1].s.kda[0].st[sl_k.slots[1].s.kda[0].cur].addr()[0..st_b]);
    defer rc.a.free(before_st);
    try sl_k.window(&.{ .{ .slot = 0, .pending = 5, .held = 0, .tokens = &.{6} }, .{ .slot = 1, .pending = 7, .held = 0, .tokens = &.{8} } }, null);
    try check(sl_k.slots[1].row0 == 2, "slot 1 row0 must be > 0", .{});
    var xk = sl_k.ctx(&sl_k.slots[1]);
    const bk = se_k.e.begin();
    fwd.keepKdaAt(&xk, bk.enc, sl_k.slots[1].row0, sl_k.slots[1].rows, 0);
    fwd.flipKda(&xk);
    try se_k.e.finish(bk.cb, bk.enc);
    try check(std.mem.eql(u8, before_st, sl_k.slots[1].s.kda[0].st[sl_k.slots[1].s.kda[0].cur].addr()[0..st_b]), "keepKdaAt(row0>0, keep=0) + flip must preserve entry state", .{});
    sl_k.release(0);
    sl_k.release(1);
    var col_c0 = eng_h.Collect{ .a = rc.a, .cancel_after = 0 };
    defer col_c0.deinit();
    try check((try se_k.e.generate(&p[0], 4, &.{}, 0, col_c0.out())).reason == .cancelled, "cancel before prompt", .{});
    var col_c1 = eng_h.Collect{ .a = rc.a, .cancel_after = 1 };
    defer col_c1.deinit();
    var p20: [20]u32 = undefined;
    for (&p20, 0..) |*t, i| t.* = @intCast(i + 1);
    try check((try se_k.e.generate(&p20, 4, &.{}, 0, col_c1.out())).reason == .cancelled, "cancel mid-prefill", .{});
    var col_ok = eng_h.Collect{ .a = rc.a };
    defer col_ok.deinit();
    const r_eos = try se_k.e.generate(&p[0], 6, &.{}, 0, col_ok.out());
    try check(r_eos.generated == 6, "reuse after cancels must succeed", .{});
    var col_stop = eng_h.Collect{ .a = rc.a };
    defer col_stop.deinit();
    const r_st = try se_k.e.generate(&p[0], 6, &.{col_ok.toks.items[1]}, 0, col_stop.out());
    try check(r_st.reason == .stop and col_stop.toks.items.len == 2, "EOS stop must terminate at matching token", .{});
    rc.stats.cases += 10;
}

/// M1 + grammar masking: target masks apply beside free rows, and sampled mtp.drafts ignores inherited target masks.
fn testGrammarMasksAndM1(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 512, rc.seed + 560, .{ .draft_vocab = 252 });
    defer se.deinit();
    var sl = try slots_mod.Slots.init(rc.a, &se.e, 2);
    defer sl.deinit(rc.a);
    const p0 = [_]u32{ 2, 4, 6, 8, 10, 12 };
    const p1 = [_]u32{ 3, 5, 7, 9, 11, 13 };
    try sl.begin(0, &p0, true);
    try sl.chunk(0, 0, p0.len, null);
    const orig0 = eng_mod.Engine.u32s(se.e.sc.picks, 1)[0];
    const allow0: u32 = if (orig0 == 17) 18 else 17;
    var mask0: [8]u32 = @splat(0);
    mask0[allow0 / 32] = @as(u32, 1) << @intCast(allow0 % 32);
    const fm = try sl.firstMasked(0, &mask0, null);
    try check(fm == allow0, "firstMasked must pick singleton {d}, got {d}", .{ allow0, fm });
    try sl.begin(1, &p1, true);
    try sl.chunk(1, 0, p1.len, null);
    try sl.window(&.{.{ .slot = 1, .pending = 9, .held = 0, .tokens = &.{} }}, null);
    const free_solo = eng_mod.Engine.u32s(se.e.sc.picks, 1)[0];
    sl.release(1);
    try sl.begin(1, &p1, true);
    try sl.chunk(1, 0, p1.len, null);
    try sl.window(&.{
        .{ .slot = 0, .pending = fm, .held = 0, .tokens = &.{}, .masks = &mask0 },
        .{ .slot = 1, .pending = 9, .held = 0, .tokens = &.{} },
    }, null);
    const wp = eng_mod.Engine.u32s(se.e.sc.picks, 2);
    try check(wp[0] == allow0 and wp[1] == free_solo, "masked window must constrain slot 0 and leave free slot 1 unchanged", .{});
    const m = try tf.glm.slot_masks.grammarBits(&sl);
    const d_rule = draw_rule.promptDraws(.{ .seed = 0x112233, .temperature = 0.8, .top_k = 32, .top_p = 0.95 }, 7, 252);
    var x0 = sl.ctx(&sl.slots[0]);
    x0.draft_vocab = 252;
    x0.draft_draws = &d_rule;
    x0.masks = null;
    var b0 = se.e.begin();
    mtp.drafts(&x0, &b0, se.e.sc.hidden, 1, se.e.sc.m_picks);
    try se.e.finish(b0.cb, b0.enc);
    const clean_pick = eng_mod.Engine.u32s(se.e.sc.m_picks, 1)[0];
    const clean_logits = try rc.a.dupe(u8, se.e.sc.m_logits.addr()[0 .. 252 * 4]);
    defer rc.a.free(clean_logits);
    var forbid: [8]u32 = @splat(0xffff_ffff);
    forbid[clean_pick / 32] &= ~(@as(u32, 1) << @intCast(clean_pick % 32));
    try m.put(0, &forbid);
    var x1 = x0;
    x1.masks = .{ .bits = m, .row = 0 };
    var b1 = se.e.begin();
    mtp.drafts(&x1, &b1, se.e.sc.hidden, 1, se.e.sc.m_picks);
    try se.e.finish(b1.cb, b1.enc);
    const masked_pick = eng_mod.Engine.u32s(se.e.sc.m_picks, 1)[0];
    try check(masked_pick == clean_pick, "M1 regression: sampled mtp.drafts altered pick ({d} vs {d})", .{ masked_pick, clean_pick });
    try check(std.mem.eql(u8, clean_logits, se.e.sc.m_logits.addr()[0 .. 252 * 4]), "M1 regression: mtp.drafts mutated logits under target mask", .{});
    try check(x1.masks != null and x1.masks.?.row == 0, "mtp.drafts must preserve caller x.masks", .{});
    sl.release(0);
    sl.release(1);
    rc.stats.cases += 4;
}

pub fn run(rc: *eng_h.RunCtx) !void {
    try testMtpVariantsAndF64(rc);
    try testSlotsDraftBranchesAndCancel(rc);
    try testGrammarMasksAndM1(rc);
    std.debug.print("PASS mtp/draftAll/masks/M1 (drafted={d} accepted={d} rejected={d})\n", .{ rc.stats.drafted, rc.stats.accepted, rc.stats.rejected });
}
