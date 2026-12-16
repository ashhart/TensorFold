//! The engine's GLM_RANKS diagnostics: where a missed draft's target ranked among the head's choices.
const std = @import("std");
const wts = @import("weights.zig");
const cfg = @import("config.zig");

fn logitAt(c: *const cfg.Config, ptr: [*]const u8, idx: usize) f32 {
    if (c.isF32()) return @as([*]const f32, @ptrCast(@alignCast(ptr)))[idx];
    return @bitCast(@as(u32, @as([*]const u16, @ptrCast(@alignCast(ptr)))[idx]) << 16);
}

/// Where `t` falls among MTP depth m + 1's choices (its logits row m): 1 for the 2nd, 2 the 3rd, 3 later or none.
pub fn rankAt(c: *const cfg.Config, draft_vocab: u32, m_logits: wts.Ref, m: usize, t: u32) usize {
    if (t >= draft_vocab) return 3;
    const base = m * c.vocab;
    const ptr = m_logits.addr();
    const lt = logitAt(c, ptr, base + t);
    var above: usize = 0; // choices before t: higher logits, or equal ones at lower ids
    for (0..draft_vocab) |i| {
        const f = logitAt(c, ptr, base + i);
        if (i != t and (f > lt or (f == lt and i < t))) above += 1;
        if (above >= 3) return 3;
    }
    return @max(above, 1); // the draft holds the first place even when t ties it
}

/// The top two logits' difference in row `row` of the last head's logits (bf16 or f32).
pub fn margin(c: *const cfg.Config, logits: wts.Ref, row: u32) f32 {
    if (c.tp > 1) return std.math.nan(f32); // TP2: this Mac holds half of each row's logits
    const base = @as(usize, row) * c.vocab;
    const ptr = logits.addr();
    var top = [2]f32{ -std.math.inf(f32), -std.math.inf(f32) };
    for (0..c.vocab) |i| {
        const f = logitAt(c, ptr, base + i);
        if (f > top[0]) {
            top[1] = top[0];
            top[0] = f;
        } else if (f > top[1]) top[1] = f;
    }
    return top[0] - top[1];
}
