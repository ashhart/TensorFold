//! Chunked all-prompt-row scoring on Metal: a pass from 0 that bypasses the prompt cache.
const std = @import("std");
const host = @import("dsv41");
const lanes = host.lanes;
const prompt = @import("prompt.zig");
const pooled = @import("target_pool.zig");
const logprob = @import("target_logprob.zig");

/// Score every prompt token after the first (ids[1..]), then the first reply token (`first`: its row, `first_k`).
pub fn run(t: anytype, slot: u32, ids: []const u32, smp: ?lanes.Sampling, draw: u64, k: u8, out: *std.ArrayList(lanes.logprob.Row), first: ?*lanes.logprob.Row, first_k: u8) !u32 {
    if (t.front != null) return error.LogprobsUnsupported;
    if (slot >= t.slots.len) return error.NoSlot;
    const sl = &t.slots[slot];
    if (sl.images.len > 0) {
        t.a.free(sl.images);
        sl.images = &.{};
        return error.LogprobsUnsupported;
    }
    const pr = if (t.pr) |*p| p else return error.LogprobsUnsupported;
    const c = t.env.c;
    const V: usize = c.vocab;
    sl.prompt_rows_mode = true;
    errdefer sl.prompt_rows_mode = false;
    const st = try t.startPrompt(slot, ids);
    errdefer pooled.giveBackAll(t, slot);
    const s = st.s;
    if (st.hit != null) return error.LogprobsUnsupported;
    out.clearRetainingCapacity();
    errdefer out.clearRetainingCapacity();
    const old_full = pr.o.full;
    const old_head = pr.o.head_rows;
    const old_expert_loop = pr.o.expert_loop;
    defer {
        pr.o.full = old_full;
        pr.o.head_rows = old_head;
        pr.o.expert_loop = old_expert_loop;
    }
    pr.o.full = true;
    pr.o.head_rows = prompt.score_rows;
    pr.o.expert_loop = true;
    const env = t.promptEnv();
    const hist = s.hist.items;
    const n: u32 = @intCast(hist.len);
    var end: u32 = 0;
    while (end < n) {
        const upto: u32 = @min(n, end + prompt.score_rows);
        pr.encode(env, &s.kv, &s.tail, hist, upto) catch |e| return t.fail(e);
        pr.finish(env, &s.kv, &s.tail) catch |e| return t.fail(e);
        t.ringTaps(s, upto);
        const lg = pr.logits(c);
        const base: usize = @intCast(upto - pr.head);
        const scored: usize = @min(@as(usize, pr.head), hist.len -| (base + 1));
        if (scored > 0) {
            const start_out = out.items.len;
            try out.resize(t.a, start_out + scored);
            logprob.rankedRowsPool(t.a, &t.lp_pool, lg, 0, V, hist[base + 1 ..][0..scored], k, out.items[start_out..][0..scored]);
        }
        end = upto;
    }
    t.prompt_row = first; // a request that also scores its reply: its first row from the same logits and choice
    t.prompt_k = first_k;
    defer t.prompt_row = null;
    return t.endPrompt(s, null, smp, draw);
}
