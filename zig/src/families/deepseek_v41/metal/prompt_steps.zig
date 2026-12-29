//! Piecewise prompt execution and the final draw shared with whole and scored prompts.
const std = @import("std");
const host = @import("dsv41");
const target_ = @import("target.zig");
const prompt = @import("prompt.zig");
const pooled = @import("target_pool.zig");
const logprob = @import("target_logprob.zig");
const pick_mask = @import("pick_mask.zig");

const iface = host.iface;
const lanes = host.lanes;
const Target = target_.Target;
const Slot = target_.Slot;

pub fn firstMask(ptr: *anyopaque, slot: u32, bits: []const u32) void {
    const t = Target.self(ptr);
    if (slot < t.slots.len) t.slots[slot].first_bits = bits;
}

/// Take the slot's borrowed bits once, even when prompt completion fails before the draw.
pub fn takeFirst(t: *Target, slot: u32) []const u32 {
    if (slot >= t.slots.len) return &.{};
    const s = &t.slots[slot];
    defer s.first_bits = &.{};
    return s.first_bits;
}

/// The slot cleared or a kept state restored, as `prefill` starts; rows from `at` follow in pieces, then `finish`.
pub fn begin(ptr: *anyopaque, slot: u32, ids: []const u32) anyerror!iface.Target.Begun {
    const t = Target.self(ptr);
    const st = try t.startPrompt(slot, ids);
    errdefer pooled.giveBackAll(t, slot);
    const s = st.s;
    if (st.hit) |e| if (e.ids.len == ids.len) {
        s.hit.clearRetainingCapacity();
        try s.hit.appendSlice(t.a, e.logits.?);
        s.hit_on = true;
    };
    // the profile (TF_DSV41_PROMPT_PROF) counts every prompt's encoder chunks from here to this one's `finish`
    const pr = &t.pr.?;
    pr.prof = prompt.Prof.begin(prompt.Prof.ozOf(t.promptEnv().p.x3));
    s.began = pr.prof.t0;
    s.mark = t.stats.launches;
    s.filling = true;
    return .{ .at = s.resumed };
}

/// Prompt rows [start, end) through the encoder (its chunks from the begun position); the cone waits for `finish`.
pub fn piece(ptr: *anyopaque, slot: u32, ids: []const u32, start: u64, end: u64, save: bool) anyerror!void {
    const t = Target.self(ptr);
    const s = try begun(t, slot, ids);
    errdefer abandon(t, s, slot);
    useImages(t, s);
    // a piece's end is never kept: a kept entry holds a state with the decoder's cone run (keepAt, `finish`)
    if (start == end and save and start == s.tail.end) return;
    if (start != s.tail.end or end <= start or end >= ids.len) return error.NotAChain;
    if (start > s.resumed) t.stats.most_between = @max(t.stats.most_between, t.stats.launches - s.mark);
    // the shorter states `prefill` keeps as the prompt passes them (Target.keepPoints), kept as the pieces pass them
    for (t.keepPoints(s.hist.items, s.resumed)) |k| if (k > s.tail.end and k <= end) try t.keepAt(s, k);
    updateChunk(t, slot);
    t.pr.?.encode(t.promptEnv(), &s.kv, &s.tail, s.hist.items, @intCast(end)) catch |e| return t.fail(e);
    t.stats.pieces += 1;
    s.mark = t.stats.launches;
}

/// The rows the pieces left, the decoder's cone once over the prompt's end, then `prefill`'s choice and keep.
pub fn finish(ptr: *anyopaque, slot: u32, ids: []const u32, smp: ?lanes.Sampling, draw: u64) anyerror!u32 {
    const t = Target.self(ptr);
    const bits = takeFirst(t, slot);
    const s = try begun(t, slot, ids);
    errdefer abandon(t, s, slot);
    useImages(t, s);
    const n: u32 = @intCast(ids.len);
    if (s.hit_on) {
        s.filling = false;
        return complete(t, s, s.hit.items, bits, smp, draw);
    }
    for (t.keepPoints(s.hist.items, s.resumed)) |k| if (k > s.tail.end) try t.keepAt(s, k);
    const env = t.promptEnv();
    updateChunk(t, slot);
    const pr = &t.pr.?;
    pr.encode(env, &s.kv, &s.tail, s.hist.items, n) catch |e| return t.fail(e);
    const td = prompt.now();
    pr.finish(env, &s.kv, &s.tail) catch |e| return t.fail(e);
    pr.prof.dec_ns = prompt.now() - td;
    pr.report(env.c, prompt.Prof.ozOf(env.p.x3), n - s.resumed, prompt.now() - s.began);
    s.filling = false;
    return complete(t, s, null, bits, smp, draw);
}

/// The prompt's rows are in (`hit`: a kept state's logits, else the prompt head's): taps, choice, the slot live.
pub fn complete(t: *Target, s: *Slot, hit: ?[]const f32, bits: []const u32, smp: ?lanes.Sampling, draw: u64) !u32 {
    const c = t.env.c;
    t.pr.?.images = null;
    if (s.image_rows) |*r| r.deinit();
    s.image_rows = null;
    const n: u32 = @intCast(s.hist.items.len);
    t.stats.prompt_rows += n - s.resumed;
    const V: usize = c.vocab;
    var logits: []const f32 = undefined;
    if (hit) |l| logits = l else {
        const p = &t.pr.?;
        const all = p.logits(c);
        logits = all[(p.head - 1) * V ..][0..V];
        t.ringTaps(s, n);
    }
    t.fillPromptTaps(s, n);
    const choice = try pick_mask.choose(t, logits, bits, draw, smp);
    try logprob.promptRow(t.prompt_row, t.prompt_k, logits, choice);
    s.base = n;
    s.live = true;
    s.whole = true;
    // a thinking prompt is kept short of its <think> instead (keepPoints)
    if (t.cache.on() and !s.prompt_rows_mode and s.resumed < n and t.keepPoints(s.hist.items, s.resumed)[1] == 0) t.cache.save(c, &s.kv, s.hist.items, s.ring, logits, t.opt.prompt.isReplay()) catch {};
    return choice;
}

/// The shared prompt runner on this slot's image rows (null: a text prompt); other slots' pieces run between ours.
fn useImages(t: *Target, s: *Slot) void {
    t.pr.?.images = if (s.image_rows) |*r| r else null;
}

/// The slot's begun prompt, refused unless `ids` are the ones it began with.
fn begun(t: *Target, slot: u32, ids: []const u32) !*Slot {
    if (slot >= t.slots.len) return error.NoSlot;
    const s = &t.slots[slot];
    if (!s.filling) return error.NotBegun;
    if (ids.len != s.hist.items.len) return error.NotAChain;
    return s;
}

/// A begun prompt ends unfinished (released, cancelled or failed): nothing of it is kept, the slot is free again.
pub fn abandon(t: *Target, s: *Slot, slot: u32) void {
    _ = takeFirst(t, slot);
    pooled.giveBackAll(t, slot);
    if (t.pr) |*pr| {
        pr.forget(&s.tail);
        pr.images = null;
    }
    if (s.image_rows) |*r| r.deinit();
    s.image_rows = null;
    s.filling = false;
    s.hit_on = false;
    s.whole = false;
    t.stats.abandoned += 1;
}

/// Widen active chunk rows to `solo_chunk` while `slot` runs alone; narrow back when any other slot is active.
pub fn updateChunk(t: *Target, slot: u32) void {
    const pr = &(t.pr orelse return);
    const o = t.opt.prompt;
    var solo = true;
    for (t.slots, 0..) |*s, i| if (i != slot and (s.live or s.filling)) {
        solo = false;
        break;
    };
    pr.active_chunk = if (solo and o.solo_chunk > o.chunk) o.solo_chunk else o.chunk;
}

test "dsv41 solo chunk: scheduler updates the owned runner for live and filling peers" {
    const testing = std.testing;
    var slots: [2]Slot = undefined;
    for (&slots) |*s| {
        s.live = false;
        s.filling = false;
    }
    slots[0].filling = true;
    var t: Target = undefined;
    t.slots = &slots;
    t.opt = .{ .slots = 2, .limit = 16384, .prompt = .{ .chunk = 4096, .solo_chunk = 8192 } };
    t.pr = .{ .o = t.opt.prompt, .max_chunk = 8192, .active_chunk = 4096, .d = 0, .s = undefined, .b = undefined };
    updateChunk(&t, 0);
    try testing.expectEqual(@as(u32, 8192), t.pr.?.active_chunk);
    slots[1].filling = true;
    updateChunk(&t, 0);
    try testing.expectEqual(@as(u32, 4096), t.pr.?.active_chunk);
    slots[1].filling = false;
    slots[1].live = true;
    updateChunk(&t, 0);
    try testing.expectEqual(@as(u32, 4096), t.pr.?.active_chunk);
    slots[1].live = false;
    updateChunk(&t, 0);
    try testing.expectEqual(@as(u32, 8192), t.pr.?.active_chunk);
    for ([_]u32{ 0, 4096 }) |solo| {
        t.opt.prompt.solo_chunk = solo;
        updateChunk(&t, 0);
        try testing.expectEqual(@as(u32, 4096), t.pr.?.active_chunk);
    }
    t.opt.prompt.chunk = 16384;
    t.opt.prompt.solo_chunk = 8192;
    updateChunk(&t, 0);
    try testing.expectEqual(@as(u32, 16384), t.pr.?.active_chunk);
    t.pr = null;
    updateChunk(&t, 0);
}
