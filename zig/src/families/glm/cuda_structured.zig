//! Whole-vocabulary grammar draws and prompt redraws.
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const std = @import("std");
const sampler = @import("cuda_sampler.zig");
const projection = @import("cuda_proj.zig");
const prompt_lp = @import("cuda_prompt_logprobs.zig");
const Engine = @import("cuda_engine.zig").Engine;

/// Structured output's draw: the rows whole on every rank (Sampler.gather); rank 0 masks them by `bits` and draws.
pub fn drawWhole(e: anytype, logits: u64, rows: usize, first: u64, bits: u64, out: []u32) !void {
    if (e.local.len > 0) return error.SharesOneRankEach; // full GLM-5.3 at TP=1: one rank's pass (cuda_engine_shares)
    const processor = if (comptime @hasDecl(@TypeOf(e.*), "processor")) try e.processor(rows, first) else null;
    try e.smp.gather(e.stream, e.exchange(), e.spans, &.{.{ .rank = e.share.rank, .logits = logits }}, rows, e.smp.stage.ptr, e.smp.full.ptr);
    if (e.share.rank != 0) {
        try e.waiter.synchronize(e.stream);
        return e.checkGathers();
    }
    if (bits != 0) try e.smp.mask(e.stream, rows, bits, (e.c.vocab + 31) / 32);
    if (processor) |p| {
        try e.smp.drawProcessed(e.stream, rows, first, if (e.cur.sampling) |s| sampler.rule(s) else null, p, out);
        return e.checkGathers();
    }
    if (e.cur.sampling) |s| {
        try e.smp.drawFull(e.stream, rows, first, sampler.rule(s), out);
        return e.checkGathers();
    }
    for (0..rows) |r| { // greedy's rule on the whole row: the largest value, then the lowest id
        var a: cuda.Args = .{};
        a.add(e.smp.full.ptr + r * e.c.vocab * 2);
        a.add(@as(i64, @intCast(e.c.vocab)));
        a.add(@as(u32, 0));
        a.add(e.pairs.ptr);
        try cuda_pdl.launch(e.m.glue.top1, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, e.stream, &a);
        var pick: [2]u32 = undefined;
        try e.waiter.synchronize(e.stream);
        try e.checkGathers();
        try cuda.memory.download(e.d, e.pairs.ptr, std.mem.asBytes(&pick)[0..8]);
        out[r] = pick[1];
    }
}

/// The first token drawn again from the prompt's last row, among `bits`' tokens (cuda_follow's redraw step).
pub fn redrawFirst(e: anytype, len: usize, bits: u64) !u32 {
    try e.promptHead();
    var t: [1]u32 = .{0};
    try e.drawWhole(e.bd.logits, 1, len, bits, &t);
    return t[0];
}

/// Recompute only the bound sequence's prompt head, using the same projection policy as prompt finishing.
pub fn promptHead(e: *Engine) !void {
    const D = e.c.hidden;
    try projection.matmul(prompt_lp.projectionSet(e), e.stream, e.w.head, e.cur.st.prompt_hidden, D, e.bd.logits, e.bd.kda.mm_part, 1, e.share.vocab.len(), D, false);
}
