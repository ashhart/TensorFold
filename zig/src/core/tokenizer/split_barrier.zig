//! Exact tokenizer split-barrier proof: reuse cached prefix IDs only when masked encoding is provably composable.
const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const unicode = tok_mod.unicode;
const Allocator = std.mem.Allocator;
const Tokenizer = tok_mod.Tokenizer;
const Span = tok_mod.Span;
const AddedToken = tok_mod.AddedToken;

const Mode = union(enum) {
    tail_starts,
    prefix_ends: AddedToken,
};

/// Returns true iff `text` and `spans` can be split at byte `cut` with exact `encodeMasked` equivalence.
pub fn canSplitMasked(t: *const Tokenizer, text: []const u8, spans: []const Span, cut: usize, last_prefix_id: u32) bool {
    return classify(t, text, spans, cut, last_prefix_id) != null;
}

/// Encodes `text` with `spans` by reusing `prefix_ids` for `[0..cut)` when `cut` is a proven barrier, else null.
pub fn encodeMaskedSuffix(t: *const Tokenizer, a: Allocator, text: []const u8, spans: []const Span, cut: usize, prefix_ids: []const u32) tok_mod.Error!?[]u32 {
    if (prefix_ids.len == 0) return null;
    const mode = classify(t, text, spans, cut, prefix_ids[prefix_ids.len - 1]) orelse return null;
    var tail_spans: std.ArrayList(Span) = .empty;
    defer tail_spans.deinit(a);
    switch (mode) {
        .tail_starts => {
            for (spans) |p| if (p[0] >= cut) try tail_spans.append(a, .{ p[0] - cut, p[1] - cut });
            const tail = try t.encodeMasked(a, text[cut..], tail_spans.items);
            defer a.free(tail);
            return try std.mem.concat(a, u32, &.{ prefix_ids, tail });
        },
        .prefix_ends => |tok| {
            const lead = tok.content.len;
            for (spans) |p| if (p[0] >= cut) try tail_spans.append(a, .{ p[0] - cut + lead, p[1] - cut + lead });
            const seeded = try std.mem.concat(a, u8, &.{ tok.content, text[cut..] });
            defer a.free(seeded);
            const got = try t.encodeMasked(a, seeded, tail_spans.items);
            defer a.free(got);
            if (got.len == 0 or got[0] != tok.id) return null;
            return try std.mem.concat(a, u32, &.{ prefix_ids, got[1..] });
        },
    }
}

fn classify(t: *const Tokenizer, text: []const u8, spans: []const Span, cut: usize, last_prefix_id: u32) ?Mode {
    if (cut == 0 or cut >= text.len) return null;
    if (!std.unicode.utf8ValidateSlice(text) or (text[cut] & 0xC0) == 0x80) return null;
    var prev: usize = 0;
    for (spans) |p| {
        if (p[0] < prev or p[0] >= p[1] or p[1] > text.len) return null;
        if (p[0] < cut and p[1] > cut) return null;
        prev = p[1];
    }
    var max_raw_len: usize = 0;
    for (t.added) |tok| if (!tok.normalized) {
        max_raw_len = @max(max_raw_len, tok.content.len);
    };
    if (max_raw_len == 0) return null;
    if (tailStartsBarrier(t, text, spans, cut, max_raw_len)) return .tail_starts;
    if (prefixEndsBarrier(t, text, spans, cut, max_raw_len, last_prefix_id)) |tok| return .{ .prefix_ends = tok };
    return null;
}

fn tailStartsBarrier(t: *const Tokenizer, text: []const u8, spans: []const Span, cut: usize, max_raw_len: usize) bool {
    if (unicode.isSpace(unicode.decodeAt(text, cut).cp)) return false;
    const run_end = unmaskedEnd(text.len, spans, cut) orelse return false;
    const hit = t.raw.matchAt(text[0..run_end], cut, null) orelse return false;
    const tok = t.added[hit.token];
    if (tok.lstrip or tok.rstrip or tok.normalized) return false;
    return noCrossingBefore(t, text, spans, cut, max_raw_len);
}

fn prefixEndsBarrier(t: *const Tokenizer, text: []const u8, spans: []const Span, cut: usize, max_raw_len: usize, last_prefix_id: u32) ?AddedToken {
    for (t.added) |tok| {
        if (tok.id != last_prefix_id or tok.lstrip or tok.rstrip or tok.normalized) continue;
        if (tok.content.len == 0 or cut < tok.content.len) continue;
        const start = cut - tok.content.len;
        if (!std.mem.eql(u8, text[start..cut], tok.content)) continue;
        if (unicode.isSpace(unicode.decodeAt(text, start).cp)) continue;
        const run_end = unmaskedEnd(text.len, spans, start) orelse continue;
        if (run_end < cut) continue;
        const hit = t.raw.matchAt(text[0..run_end], start, null) orelse continue;
        if (hit.end != cut or t.added[hit.token].id != tok.id) continue;
        if (!noCrossingBefore(t, text, spans, start, max_raw_len)) continue;
        if (!noCrossingBefore(t, text, spans, cut, max_raw_len)) continue;
        return tok;
    }
    return null;
}

/// Returns the end byte of the non-span run containing `pos`, or null if `pos` lies inside a span.
fn unmaskedEnd(len: usize, spans: []const Span, pos: usize) ?usize {
    for (spans) |p| {
        if (p[1] <= pos) continue;
        if (p[0] <= pos) return null;
        return p[0];
    }
    return len;
}

/// Ensures no unmasked raw added-token match starting within `max_raw_len` before `cut` extends past `cut`.
fn noCrossingBefore(t: *const Tokenizer, text: []const u8, spans: []const Span, cut: usize, max_raw_len: usize) bool {
    const from = cut -| max_raw_len;
    var i = from;
    while (i < cut) : (i += 1) {
        const run_end = unmaskedEnd(text.len, spans, i) orelse continue;
        if (t.raw.matchAt(text[0..run_end], i, null)) |hit| {
            if (hit.end > cut) return false;
        }
    }
    return true;
}

test "split_barrier: Case A (tail starts with special) and Case B (prefix ends with special) match full encodeMasked" {
    const t = std.testing;
    const a = t.allocator;
    const json_src =
        \\{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2," ":3,"\n":4,"<|im_start|>":5,"<|im_end|>":6,"<|eot|>":7},"merges":[["a","b"]]},"added_tokens":[{"id":5,"content":"<|im_start|>","special":true,"lstrip":false,"rstrip":false,"normalized":false},{"id":6,"content":"<|im_end|>","special":true,"lstrip":false,"rstrip":false,"normalized":false},{"id":7,"content":"<|eot|>","special":true,"lstrip":false,"rstrip":false,"normalized":false}]}
    ;
    var tok = try tok_mod.parse(a, json_src);
    defer tok.deinit();
    const prefix_a = "<|im_start|>a b<|im_end|>\n";
    const full_a = prefix_a ++ "<|im_start|>ab<|im_end|>";
    const spans_a = [_]Span{ .{ 12, 15 }, .{ 38, 40 } };
    const pre_spans_a = [_]Span{.{ 12, 15 }};
    const p_ids_a = try tok.encodeMasked(a, prefix_a, &pre_spans_a);
    defer a.free(p_ids_a);
    const full_ids_a = try tok.encodeMasked(a, full_a, &spans_a);
    defer a.free(full_ids_a);
    const fast_a = (try encodeMaskedSuffix(&tok, a, full_a, &spans_a, prefix_a.len, p_ids_a)).?;
    defer a.free(fast_a);
    try t.expectEqualSlices(u32, full_ids_a, fast_a);

    const prefix_b = "<|im_start|>a<|eot|>";
    const full_b = prefix_b ++ "ab";
    const p_ids_b = try tok.encodeMasked(a, prefix_b, &.{});
    defer a.free(p_ids_b);
    const full_ids_b = try tok.encodeMasked(a, full_b, &.{});
    defer a.free(full_ids_b);
    const fast_b = (try encodeMaskedSuffix(&tok, a, full_b, &.{}, prefix_b.len, p_ids_b)).?;
    defer a.free(fast_b);
    try t.expectEqualSlices(u32, full_ids_b, fast_b);
}

test "split_barrier: refuses BPE cross-boundary merge, lstrip/rstrip, overlapping raw tokens and crossing spans" {
    const t = std.testing;
    const a = t.allocator;
    const json_src =
        \\{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2," ":3,"\n":4,"<|ls|>":5,"<|rs|>":6,"<|end|>":7,"<|end|>\n":8},"merges":[["a","b"]]},"added_tokens":[{"id":5,"content":"<|ls|>","special":true,"lstrip":true,"rstrip":false,"normalized":false},{"id":6,"content":"<|rs|>","special":true,"lstrip":false,"rstrip":true,"normalized":false},{"id":7,"content":"<|end|>","special":true,"lstrip":false,"rstrip":false,"normalized":false},{"id":8,"content":"<|end|>\n","special":true,"lstrip":false,"rstrip":false,"normalized":false}]}
    ;
    var tok = try tok_mod.parse(a, json_src);
    defer tok.deinit();
    const ids_a = try tok.encodeMasked(a, "a", &.{});
    defer a.free(ids_a);
    try t.expectEqual(@as(?[]u32, null), try encodeMaskedSuffix(&tok, a, "ab", &.{}, 1, ids_a));
    try t.expectEqual(@as(?[]u32, null), try encodeMaskedSuffix(&tok, a, "a <|ls|>b", &.{}, 2, ids_a));
    const ids_rs = try tok.encodeMasked(a, "a<|rs|>", &.{});
    defer a.free(ids_rs);
    try t.expectEqual(@as(?[]u32, null), try encodeMaskedSuffix(&tok, a, "a<|rs|> b", &.{}, 7, ids_rs));
    const ids_ov = try tok.encodeMasked(a, "a<|end|>", &.{});
    defer a.free(ids_ov);
    try t.expectEqual(@as(?[]u32, null), try encodeMaskedSuffix(&tok, a, "a<|end|>\nb", &.{}, 8, ids_ov));
    const ids_sp = try tok.encodeMasked(a, "a<|end|>", &.{.{ 0, 8 }});
    defer a.free(ids_sp);
    try t.expectEqual(@as(?[]u32, null), try encodeMaskedSuffix(&tok, a, "a<|end|>b", &.{.{ 0, 9 }}, 8, ids_sp));
}
