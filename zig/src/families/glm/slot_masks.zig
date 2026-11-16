//! Structured-output mask staging and masked first-token draws for single-Mac GLM-5.3-Flash slots.
const std = @import("std");
const mtl = @import("metal");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const slots_mod = @import("slots.zig");
const Engine = @import("engine.zig").Engine;
const Masks = @import("../../core/grammar_mask.zig").Masks;

/// A head call's grammar bits: the call's row r takes bits row `row + r` (core/grammar_mask.zig).
pub const MaskRows = struct { bits: *const Masks, row: usize };

/// Whether structured output is enabled for this engine (one Mac only; a speed-up pair refuses grammars).
pub fn supported(is_pair: bool) bool {
    return !is_pair;
}

/// Pure host bit staging for `wins`: validates mask lengths and total rows before writing `out` (false if all free).
pub fn stageBits(words: usize, max_rows: usize, wins: []const slots_mod.Win, out: []u32) !bool {
    var any = false;
    var total: usize = 0;
    for (wins) |w| {
        const rows = 1 + @as(usize, w.held) + w.tokens.len;
        if (total + rows > max_rows) return error.InvalidGrammarMasks;
        if (w.masks.len > 0) {
            if (w.masks.len != rows * words) return error.InvalidGrammarMasks;
            any = true;
        }
        total += rows;
    }
    if (!any) return false;
    if (out.len < total * words) return error.InvalidGrammarMasks;
    var row: usize = 0;
    for (wins) |w| {
        const rows = 1 + @as(usize, w.held) + w.tokens.len;
        const dst = out[row * words ..][0 .. rows * words];
        if (w.masks.len == 0) { // a free stream beside a grammar's: every token allowed
            @memset(dst, 0xffff_ffff);
        } else {
            @memcpy(dst, w.masks);
        }
        row += rows;
    }
    return true;
}

/// The grammar bits, made at the first structured request: a row per window row, plus a first token row.
pub fn grammarBits(sl: *slots_mod.Slots) !*Masks {
    if (!supported(sl.e.ep != null)) return error.Unsupported; // a pair's rank 1 has no bits: its picks would differ
    if (sl.masks == null) sl.masks = try Masks.init(sl.e.device, st.max_rows, sl.e.c.vocab);
    return &sl.masks.?;
}

/// The windows' bits in row order for one head call (null: no grammar); nothing in flight reads them here.
pub fn stage(sl: *slots_mod.Slots, wins: []const slots_mod.Win) !?MaskRows {
    for (wins) |w| {
        if (w.masks.len > 0) break;
    } else return null;
    const m = try grammarBits(sl);
    _ = try stageBits(m.words, m.rows, wins, m.bits.slice(u32, (m.rows + 1) * m.words));
    return .{ .bits = m, .row = 0 };
}

/// Slot `i`'s first token drawn again from its prompt's last row, among `mask`'s allowed tokens; `draws` rules it.
pub fn firstMasked(sl: *slots_mod.Slots, i: u32, mask: []const u32, draws: ?*const fwd.Draws) !u32 {
    const e = sl.e;
    const slot = try sl.slotAt(i);
    const m = try grammarBits(sl);
    if (mask.len != m.words) return error.InvalidGrammarMasks;
    sl.settleAll(); // as a prompt chunk: the head below writes the scratch logits and picks a window's keep reads
    try sl.flush();
    try m.put(m.firstRow(), mask);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var x = sl.ctx(slot);
    if (draws) |d| x.draws = d;
    x.masks = .{ .bits = m, .row = m.firstRow() };
    const b = e.begin();
    fwd.head(&x, b.enc, slot.last, e.sc.logits, e.sc.picks, 1);
    try e.finish(b.cb, b.enc);
    return Engine.u32s(e.sc.picks, 1)[0];
}

/// Slot `i`'s first `out.len` held drafts as host tokens: the open buffer's drafts land first.
pub fn heldTokens(sl: *slots_mod.Slots, i: u32, out: []u32) !void {
    const slot = try sl.slotAt(i);
    if (out.len > slot.held_n) return error.WindowOutOfStep;
    try sl.flush();
    @memcpy(out, Engine.u32s(slot.held, out.len));
}
