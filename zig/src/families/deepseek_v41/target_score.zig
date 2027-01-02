//! An isolated text prefill and a single raw head row for decision labels.
const iface = @import("draft/iface.zig");
const GpuTarget = @import("target.zig").GpuTarget;
const raw = @import("logprob_gpu.zig");
const pipe = @import("logprob_pipe.zig");

pub fn table(comptime base: iface.Target.VTable, t: *const GpuTarget) *const iface.Target.VTable {
    const tables = struct {
        const plain = base;
        const scored = blk: {
            var result = base;
            result.score = score;
            break :blk result;
        };
    };
    return if (t.own_prefill and t.f.stage_rank == null and !t.f.front_stage) &tables.scored else &tables.plain;
}

fn score(ptr: *anyopaque, slot: u32, ids: []const u32, labels: []const u32, logits: []f64, mass: bool) anyerror!f64 {
    const t: *GpuTarget = @ptrCast(@alignCast(ptr));
    // Release must discard this slot even on failure. Ordinary chat may save its state on release.
    defer t.abandoning[slot] = true;
    if (ids.len == 0 or labels.len == 0 or labels.len != logits.len) return error.BadDecision;
    for (ids) |id| if (id >= t.f.cfg.vocab) return error.TokenOutsideVocabulary;
    for (labels) |id| if (id >= t.f.cfg.vocab) return error.TokenOutsideVocabulary;
    try t.onSlot(slot);
    if (t.sessions) |sessions| try @import("request_admission.zig").reserveDecision(sessions, ids);

    const row: u32 = if (t.prompt_tail == .verify) blk: {
        const last = ids.len - 1;
        try t.f.prefill(ids[0..last]);
        try t.f.finishPrompt();
        if (t.rows) |batch| {
            try batch.window(&.{.{ .slot = slot, .start = last, .rows = 1 }}, ids[last..], false);
        } else {
            try t.f.window(ids[last..]);
        }
        break :blk 0;
    } else blk: {
        try t.f.prefill(ids);
        const segment = @import("forward_prefill.zig").segmentRows(t.f);
        break :blk @intCast((ids.len - 1) % segment);
    };
    try raw.capture(t.f, row, 1);
    return pipe.labels(t.f.logprobs.captured.values.items, labels, logits, mass);
}
