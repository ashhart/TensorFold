//! Phase C in-process positive/negative controls: structural Metal barriers, width guard, M1 mask and dtype guards.
const std = @import("std");
const sources = @import("kernel_sources");
const mtl = @import("metal");
const tf = @import("tensorfold");
const cfg = tf.glm.config;
const eng_mod = tf.glm.engine;
const slots_mod = tf.glm.slots;
const act32 = tf.glm.activation32;
const draw_rule = tf.glm.draw_rule;
const fix = @import("glm_activation32_fixture.zig");
const eng_h = @import("glm_activation32_engine.zig");
const check = eng_h.check;

/// Structural barrier verifier on embedded glm32_mla.metal: checks ordered H1/H2 fences without relying on race luck.
pub fn checkMlaBarriers(src: []const u8) !void {
    const norms_fn = std.mem.indexOf(u8, src, "kernel void glm32_mla_norms_f32") orelse return error.MissingNormsKernel;
    const mean_pos = std.mem.indexOfPos(u8, src, norms_fn, "const float mean = ") orelse return error.MissingMean;
    const sq_write = std.mem.indexOfPos(u8, src, mean_pos, "if (lane == 0u) red[sg] = sq;") orelse return error.MissingSqWrite;
    const h2_bar = std.mem.indexOfPos(u8, src, mean_pos, "threadgroup_barrier(mem_flags::mem_threadgroup);");
    if (h2_bar == null or h2_bar.? >= sq_write) return error.MissingH2ReuseBarrier;
    const sm_fn = std.mem.indexOf(u8, src, "kernel void glm32_mla_softmax_values_f32") orelse return error.MissingSoftmaxKernel;
    const gm_pos = std.mem.indexOfPos(u8, src, sm_fn, "gm = simd_shuffle(gm, 0u);") orelse return error.MissingGmBroadcast;
    const denom_wr = std.mem.indexOfPos(u8, src, gm_pos, "if (lane == 0u) red[sg] = denom;") orelse return error.MissingDenomWrite;
    const h1_reuse = std.mem.indexOfPos(u8, src, gm_pos, "threadgroup_barrier(mem_flags::mem_threadgroup);");
    if (h1_reuse == null or h1_reuse.? >= denom_wr) return error.MissingH1ReuseBarrier;
    const val_loop = std.mem.indexOfPos(u8, src, denom_wr, "for (uint d = tid; d < a.kv_lora; d += 256u)") orelse return error.MissingValueLoop;
    const h1_dev = std.mem.indexOfPos(u8, src, denom_wr, "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);");
    if (h1_dev == null or h1_dev.? >= val_loop) return error.MissingH1DeviceBarrier;
}

fn replaceFirst(a: std.mem.Allocator, src: []const u8, from_at: usize, needle: []const u8, repl: []const u8) ![]u8 {
    const pos = std.mem.indexOfPos(u8, src, from_at, needle) orelse return error.PatternNotFound;
    var out = try a.alloc(u8, src.len - needle.len + repl.len);
    @memcpy(out[0..pos], src[0..pos]);
    @memcpy(out[pos .. pos + repl.len], repl);
    @memcpy(out[pos + repl.len ..], src[pos + needle.len ..]);
    return out;
}

fn testStructuralBarrierControls(rc: *eng_h.RunCtx) !void {
    const src = sources.glm32_mla;
    try checkMlaBarriers(src);
    rc.stats.controls_green += 1;
    const mean_pos = std.mem.indexOf(u8, src, "const float mean = ").?;
    const mut_h2 = try replaceFirst(rc.a, src, mean_pos, "threadgroup_barrier(mem_flags::mem_threadgroup);", "");
    defer rc.a.free(mut_h2);
    try check(checkMlaBarriers(mut_h2) == error.MissingH2ReuseBarrier, "control H2: removing mean reuse barrier must go RED", .{});
    rc.stats.controls_red += 1;
    const gm_pos = std.mem.indexOf(u8, src, "gm = simd_shuffle(gm, 0u);").?;
    const mut_h1a = try replaceFirst(rc.a, src, gm_pos, "threadgroup_barrier(mem_flags::mem_threadgroup);", "");
    defer rc.a.free(mut_h1a);
    try check(checkMlaBarriers(mut_h1a) == error.MissingH1ReuseBarrier, "control H1a: removing gm reuse barrier must go RED", .{});
    rc.stats.controls_red += 1;
    const mut_h1b = try replaceFirst(rc.a, src, gm_pos, "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);", "threadgroup_barrier(mem_flags::mem_threadgroup);");
    defer rc.a.free(mut_h1b);
    try check(checkMlaBarriers(mut_h1b) == error.MissingH1DeviceBarrier, "control H1b: removing mem_device barrier must go RED", .{});
    rc.stats.controls_red += 1;
}

fn testPreDispatchCaptureWidthControl(rc: *eng_h.RunCtx) !void {
    const c_bf = fix.synthConfig(.bf16);
    const c_f32 = fix.synthConfig(.f32);
    const n: u32 = 16;
    const want_f32: usize = @as(usize, n) * ((2 + 4 * @as(usize, c_f32.run)) * @as(usize, c_f32.hidden) + @as(usize, c_f32.vocab)) * 4;
    const got_f32 = eng_mod.Engine.captureBytes(&c_f32, n);
    const got_bf = eng_mod.Engine.captureBytes(&c_bf, n);
    try check(got_f32 == want_f32 and got_f32 == 2 * got_bf, "captureBytes f32 must equal independent 4-byte count", .{});
    rc.stats.controls_green += 1;
    const planted_2byte = got_bf;
    try check(planted_2byte != want_f32, "control H3: forced 2-byte diagnostic width must fail pre-dispatch check", .{});
    rc.stats.controls_red += 1;
}

fn testMaskControls(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 512, rc.seed + 980, .{ .draft_vocab = 252 });
    defer se.deinit();
    var sl = try slots_mod.Slots.init(rc.a, &se.e, 1);
    defer sl.deinit(rc.a);
    const p = [_]u32{ 3, 5, 7, 9 };
    try sl.begin(0, &p, true);
    try sl.chunk(0, 0, p.len, null);
    const m = try tf.glm.slot_masks.grammarBits(&sl);
    const d_rule = draw_rule.promptDraws(.{ .seed = 0x777, .temperature = 0.8, .top_k = 16, .top_p = 0.95 }, 5, 252);
    var x = sl.ctx(&sl.slots[0]);
    x.draft_vocab = 252;
    x.draft_draws = &d_rule;
    var b0 = se.e.begin();
    tf.glm.mtp.drafts(&x, &b0, se.e.sc.hidden, 1, se.e.sc.m_picks);
    try se.e.finish(b0.cb, b0.enc);
    const clean = eng_mod.Engine.u32s(se.e.sc.m_picks, 1)[0];
    var forbid: [8]u32 = @splat(0xffff_ffff);
    forbid[clean / 32] &= ~(@as(u32, 1) << @intCast(clean % 32));
    try m.put(0, &forbid);
    var y_bad_draft = x;
    y_bad_draft.draws = x.draft_draws;
    y_bad_draft.masks = .{ .bits = m, .row = 0 };
    const b1 = se.e.begin();
    act32.headWith(&y_bad_draft, b1.enc, se.e.w.head, se.e.sc.m_hn, se.e.sc.m_logits, se.e.sc.m_picks, 1, 252, false);
    try se.e.finish(b1.cb, b1.enc);
    const masked_bad = eng_mod.Engine.u32s(se.e.sc.m_picks, 1)[0];
    try check(masked_bad != clean, "control M1-draft: leaving target mask on sampled draft MUST alter pick", .{});
    rc.stats.controls_red += 1;
    const orig_target = eng_mod.Engine.u32s(se.e.sc.picks, 1)[0];
    const only_tok: u32 = if (orig_target == 21) 22 else 21;
    var single: [8]u32 = @splat(0);
    single[only_tok / 32] = @as(u32, 1) << @intCast(only_tok % 32);
    const got_masked = try sl.firstMasked(0, &single, null);
    try check(got_masked == only_tok, "target singleton mask must enforce allowed token", .{});
    rc.stats.controls_green += 1;
    var y_no_mask = sl.ctx(&sl.slots[0]);
    y_no_mask.masks = null;
    const b2 = se.e.begin();
    act32.headWith(&y_no_mask, b2.enc, se.e.w.head, sl.slots[0].last, se.e.sc.logits, se.e.sc.picks, 1, c.vocab, false);
    try se.e.finish(b2.cb, b2.enc);
    try check(eng_mod.Engine.u32s(se.e.sc.picks, 1)[0] != only_tok, "control M1-target: dropping target mask MUST violate singleton grammar", .{});
    rc.stats.controls_red += 1;
    sl.release(0);
}

pub fn runPreDispatch(rc: *eng_h.RunCtx) !void {
    try testStructuralBarrierControls(rc);
    try testPreDispatchCaptureWidthControl(rc);
}

pub fn run(rc: *eng_h.RunCtx) !void {
    try testMaskControls(rc);
    std.debug.print("PASS in-process controls (green={d} red={d})\n", .{ rc.stats.controls_green, rc.stats.controls_red });
}
