//! The engine's prompt-pass family: prefill, prefillStart and prefillChunk, in their file order.
const std = @import("std");
const cuda = @import("cuda");
const fw = @import("cuda_forward.zig");
const dflash = @import("dflash.zig");
const prompt_pair = @import("cuda_prompt_pair.zig");
const prompt_solo = @import("cuda_prompt_solo.zig");
const Engine = @import("cuda_engine.zig").Engine;
const prompt_cuts = @import("cuda_prompt_cuts.zig");
const prof_mod = @import("cuda_prof.zig");
const snapshots = @import("cuda_snapshots.zig");
const prompt_lp = @import("cuda_prompt_logprobs.zig");
const Resume = @import("cuda_engine.zig").Resume;
const Cancel = @import("cuda_engine.zig").Cancel;
const Marks = @import("cuda_engine.zig").Marks;

/// decode.prefill: `ids` chunk by chunk to each cut, then the first token from the last row; `from` resumes.
pub fn prefill(e: *Engine, ids: []const u32, from: ?Resume, cancel: ?Cancel, marks: ?Marks) !u32 {
    var start = try e.prefillStart(ids.len, from);
    while (true) {
        const end = prompt_cuts.nextCut(ids.len, e.cur.cuts.items, start);
        if (try e.prefillChunk(ids[start..@min(ids.len, end + 1)], start, ids.len, null, cancel, marks)) |first| return first;
        start = end;
    }
}

/// Where a prompt pass of `len` ids starts: 0, or `from`'s position with its kept state restored.
pub fn prefillStart(e: *Engine, len: usize, from: ?Resume) !usize {
    if (len == 0 or len + fw.window_rows >= e.cur.st.capacity) return error.PromptTooLong;
    const r = from orelse {
        snapshots.copyOut(e, e.slot, null);
        return 0;
    };
    if (r.at == 0 or r.at >= len or !prompt_cuts.coldCut(len, e.cur.cuts.items, r.at)) return error.BadResume;
    const ring = if (e.snaps.get(r.id)) |s| s.drafter_from != null else false; // DFlash2's context kept with it
    try e.restoreState(r.id);
    if (!ring) if (e.drafter) |dr| try dr.restart(e.slot, r.at); // the rows before it were never tapped
    return r.at;
}

/// One chunk of a `len`-id prompt pass: `part` from `start` plus the next id; first token at the end, else null.
pub fn prefillChunk(e: *Engine, part: []const u32, start: usize, len: usize, from: ?Resume, cancel: ?Cancel, marks: ?Marks) !?u32 {
    const split = e.index_split; // this step's alone
    e.index_split = false;
    e.pass_len = len;
    const capped = e.cap_rows;
    e.cap_rows = 0;
    if ((from != null or start == 0) and try e.prefillStart(len, from) != start) return error.BadChunk;
    const rows = if (capped == 0) try prompt_cuts.stepRows(len, e.cur.cuts.items, start, part.len) else if (e.c.dsa) try prompt_cuts.cappedRows(len, e.cur.cuts.items, start, capped) else return error.BadChunk;
    const ledger = @import("cuda_prefill_trace.zig").enter(e.prefill_trace, e.stream, e.slot, start, rows, len, from != null);
    defer ledger.end();
    errdefer ledger.fail();
    if (rows > fw.prefill_rows and e.pair != null) return prompt_pair.prefill(e, part, start, len, cancel, marks, split);
    if (part.len != @min(len - start, rows + 1)) return error.BadChunk;
    if (rows > fw.prefill_rows and !prompt_solo.allowed(e, start, rows)) return error.BadChunk;
    var one: [1]fw.Rank = undefined;
    var f = e.view(&e.bp, &one);
    f.index_split = split;
    if (start + rows <= len -| @as(usize, @intCast(dflash.WIN))) f.taps = null; // none read (dflash.promptRun)
    const as_i32: []const i32 = @ptrCast(part);
    if (marks) |m| if (start > 0 and std.mem.indexOfScalar(u32, m.at, @intCast(start)) != null) m.call(m.ctx, @intCast(start));
    f.prof = e.prompt_profs[if (rows <= 64) 0 else if (rows <= 256) 1 else if (rows <= 1024) 2 else 3];
    const labels = [_][]const u8{ "prompt chunk to 64 rows", "prompt chunk to 256 rows", "prompt chunk to 1024 rows", "prompt chunk to 2048 rows" };
    if (f.prof) |p| try p.beginPrompt(e.stream, labels[if (rows <= 64) 0 else if (rows <= 256) 1 else if (rows <= 1024) 2 else 3], .{ .rank = e.share.rank, .slot = e.slot, .start = start, .rows = rows }, e.c.run, e.pieces.count);
    if (f.prof) |p| e.profiling_prompt = p;
    defer if (f.prof != null) {
        e.profiling_prompt = null;
    };
    defer if (f.prof) |p| p.end();
    errdefer if (f.prof) |p| {
        p.prompt.?.invalid = true;
    };
    const gate_started: i96 = if (f.prof != null) std.Io.Clock.awake.now(e.io).toNanoseconds() else 0;
    const heat_before = if (f.prof != null) e.heat_gate.waited_s else 0;
    var stamp = prof_mod.span(f.prof, e.stream, .gate);
    e.gate(cancel) catch |err| {
        if (err == error.Cancelled) try snapshots.interrupted(e, if (prompt_cuts.coldCut(len, e.cur.cuts.items, start)) marks else null, @intCast(start)); // a resume reads cold cuts alone
        return err;
    };
    stamp.end();
    if (f.prof) |p| p.mark(e.stream, .gate);
    if (f.prof != null) std.log.info("glm prof gate rank={d} slot={d} start={d} rows={d} wall_ms={d:.4} heat_wait_s={d:.3}", .{ e.share.rank, e.slot, start, rows, prof_mod.Prof.elapsedMs(e.io, gate_started), e.heat_gate.waited_s - heat_before });
    const last = start + rows == len;
    try f.runMode(as_i32[0..rows], last);
    e.index_splits += @intFromBool(split);
    stamp = prof_mod.span(f.prof, e.stream, .prompt_score);
    if (e.prompt_logprobs) |p| if (part.len > 1) try prompt_lp.run(e, p, part[1..]);
    stamp.end();
    stamp = prof_mod.span(f.prof, e.stream, .drafter);
    if (e.drafter) |dr| try dr.prompt(e, e.slot, start, rows, len);
    stamp.end();
    stamp = prof_mod.span(f.prof, e.stream, .draw);
    const draw_started: i96 = if (f.prof != null) std.Io.Clock.awake.now(e.io).toNanoseconds() else 0;
    var first: ?u32 = null;
    if (last) {
        var t: [1]u32 = undefined;
        try e.draw(e.bp.logits, 1, len, 0, &t);
        first = t[0];
    }
    stamp.end();
    if (f.prof) |p| p.mark(e.stream, .draw);
    if (last and f.prof != null) std.log.info("glm prof draw rank={d} slot={d} start={d} rows={d} wall_ms={d:.4}", .{ e.share.rank, e.slot, start, rows, prof_mod.Prof.elapsedMs(e.io, draw_started) });
    if (last) try e.holdPrompt(e.bp.fnormed + (rows - 1) * e.c.hidden * 2);
    stamp = prof_mod.span(f.prof, e.stream, .mtp);
    if (e.mtpHead() and e.drafter == null) try prompt_solo.mtpRows(e, &f, as_i32);
    stamp.end();
    if (f.prof) |p| p.mark(e.stream, .mtp);
    stamp = prof_mod.span(f.prof, e.stream, .commit);
    try f.commit(rows);
    stamp.end();
    if (f.prof) |p| p.mark(e.stream, .commit);
    return first;
}
