//! Exact request-span offset remapping across byte-shifting normalizer steps.
const std = @import("std");
const steps = @import("steps.zig");
const unicode = @import("unicode.zig");

pub const Span = [2]usize;

/// Whether `n` can remap request byte spans to exact normalized byte offsets.
pub fn mapsSpans(n: *const steps.Normalizer) bool {
    return switch (n.*) {
        .sequence => |items| for (items) |*item| {
            if (!mapsSpans(item)) break false;
        } else true,
        .replace, .prepend, .strip => true,
        else => false,
    };
}

/// Normalizes `text` when `added` and `spans` need remapping across a byte-shifting normalizer, else returns null.
pub fn normalize(norm: ?*const steps.Normalizer, ctx: *steps.Context, text: []const u8, first: bool, added: bool, zero: *usize, spans: *[]const Span) steps.Error!?[]const u8 {
    const n = norm orelse return null;
    if (!added or spans.*.len == 0 or n.preservesBytes() or !mapsSpans(n)) return null;
    zero.* = if (first) unicode.decodeAt(text, 0).len else 0;
    return try apply(n, ctx, text, zero, spans);
}

/// Normalizes `s` with `n` and remaps sorted, disjoint request byte `spans` into output offsets.
pub fn apply(n: *const steps.Normalizer, ctx: *steps.Context, s: []const u8, zero: *usize, spans: *[]const Span) steps.Error![]const u8 {
    switch (n.*) {
        .sequence => |items| {
            var text = s;
            for (items) |*item| text = try apply(item, ctx, text, zero, spans);
            return text;
        },
        .replace => |r| {
            var out: std.ArrayList(u8) = .empty;
            var mapped: std.ArrayList(Span) = .empty;
            var lead = true;
            var kept: usize = 0;
            var cursor: usize = 0;
            const in_spans = spans.*;
            for (try r.pattern.find(ctx, s)) |span| {
                const out_off = out.items.len;
                const piece = if (span.matched) r.content else s[span.start..span.end];
                try out.appendSlice(ctx.a, piece);
                if (piece.len > 0) {
                    while (cursor < in_spans.len and in_spans[cursor][1] <= span.start) cursor += 1;
                    var j = cursor;
                    while (j < in_spans.len and in_spans[j][0] < span.end) : (j += 1) {
                        const from = if (span.matched) out_off else out_off + @max(span.start, in_spans[j][0]) - span.start;
                        const to = if (span.matched) out.items.len else out_off + @min(span.end, in_spans[j][1]) - span.start;
                        if (mapped.items.len > 0 and mapped.items[mapped.items.len - 1][1] >= from)
                            mapped.items[mapped.items.len - 1][1] = @max(mapped.items[mapped.items.len - 1][1], to)
                        else if (from < to) try mapped.append(ctx.a, .{ from, to });
                    }
                }
                if (!lead) continue;
                const covered = if (span.matched) (if (span.start < zero.*) piece.len else 0) else @min(piece.len, zero.* -| span.start);
                kept += covered;
                lead = covered == piece.len;
            }
            spans.* = mapped.items;
            zero.* = kept;
            return out.items;
        },
        .prepend => |p| {
            if (s.len == 0) return s;
            if (zero.* > 0) zero.* += p.len;
            if (p.len > 0 and spans.*.len > 0) {
                const shifted = try ctx.a.alloc(Span, spans.*.len);
                for (spans.*, shifted) |a, *b| b.* = .{ a[0] + p.len, a[1] + p.len };
                spans.* = shifted;
            }
            return std.mem.concat(ctx.a, u8, &.{ p, s });
        },
        .strip => |st| {
            var start: usize = 0;
            var end = s.len;
            if (st.left) while (start < end) {
                const d = unicode.decodeAt(s, start);
                if (!unicode.isSpace(d.cp)) break;
                start += d.len;
            };
            if (st.right) while (end > start) {
                var at = end - 1;
                while (s[at] & 0xC0 == 0x80) at -= 1;
                if (!unicode.isSpace(unicode.decodeAt(s, at).cp)) break;
                end = at;
            };
            if (spans.*.len > 0) {
                var clipped: std.ArrayList(Span) = .empty;
                for (spans.*) |a| if (@max(a[0], start) < @min(a[1], end))
                    try clipped.append(ctx.a, .{ @max(a[0], start) - start, @min(a[1], end) - start });
                spans.* = clipped.items;
            }
            zero.* = @min(zero.* -| start, end - start);
            return s[start..end];
        },
        else => return n.apply(ctx, s, zero),
    }
}

/// Lossy UTF-8 replacement keeps unchanged byte offsets and marks replacements that consume request bytes.
pub fn validMasked(a: std.mem.Allocator, text: []const u8, spans: []const Span) std.mem.Allocator.Error!struct { text: []const u8, spans: []const Span } {
    if (std.unicode.utf8ValidateSlice(text)) return .{ .text = text, .spans = spans };
    var out: std.ArrayList(u8) = .empty;
    var mapped: std.ArrayList(Span) = .empty;
    var at: usize = 0;
    var cursor: usize = 0;
    while (at < text.len) {
        const step = unicode.scan(text, at);
        const offset = out.items.len;
        if (step.cp == null) try out.appendSlice(a, "\u{fffd}") else try out.appendSlice(a, text[at..][0..step.len]);
        while (cursor < spans.len and spans[cursor][1] <= at) cursor += 1;
        var j = cursor;
        while (j < spans.len and spans[j][0] < at + step.len) : (j += 1) {
            const p = spans[j];
            const from = if (step.cp == null) offset else offset + @max(at, p[0]) - at;
            const to = if (step.cp == null) out.items.len else offset + @min(at + step.len, p[1]) - at;
            if (mapped.items.len > 0 and mapped.items[mapped.items.len - 1][1] >= from) {
                mapped.items[mapped.items.len - 1][1] = @max(mapped.items[mapped.items.len - 1][1], to);
            } else try mapped.append(a, .{ from, to });
        }
        at += step.len;
    }
    return .{ .text = out.items, .spans = mapped.items };
}
