//! Semi-AR stream snapshots: which bytes of a stream's BF16 context a save copies out, and a restore copies back.
const std = @import("std");
const c = @import("../semiar_config.zig");
const storage = @import("semiar_storage.zig");

pub const Error = error{SemiARSnapshotWindow};

/// One contiguous copy between a stream's context buffer and its snapshot.
pub const Span = struct { context: usize, snapshot: usize, bytes: usize };

/// Copies one transfer runs at most: the BF16 window's ten planes in up to two spans each.
pub const max_spans: usize = 2 * c.layers_n * 2;

/// Context rows a stream holds at frontier `end` whose window reaches down to `from`.
pub fn rows(end: u32, from: u32) usize {
    return @min(@as(usize, end - from), c.window_size);
}

/// A stream's saved BF16 context: live rows up to `end`, plus one final tap when the frontier is a row ahead.
pub const Snap = struct {
    end: u32,
    from: u32,
    tail: bool,

    /// The snapshot of a stream at frontier `end` whose window reaches down to `from`.
    pub fn init(end: u32, from: u32, tail: bool) Error!Snap {
        if (from > end or end - from > c.window_size) return error.SemiARSnapshotWindow;
        return .{ .end = end, .from = from, .tail = tail };
    }

    /// The frontier the snapshot restores to: `end`, or the row its final tap then commits.
    pub fn frontier(s: Snap) usize {
        return @as(usize, s.end) + @intFromBool(s.tail);
    }

    /// Bytes of the snapshot's live BF16 rows across every layer's keys and values.
    pub fn contextBytes(s: Snap) usize {
        return storage.bf16ContextBytes(rows(s.end, s.from));
    }

    /// Bytes the snapshot holds: its BF16 context, then the final tap when there is one.
    pub fn bytes(s: Snap) usize {
        return s.contextBytes() + if (s.tail) storage.tap_bytes else 0;
    }

    /// Where the final tap starts in the snapshot, when the snapshot holds one.
    pub fn tailOffset(s: Snap) ?usize {
        return if (s.tail) s.contextBytes() else null;
    }

    /// The copies a save runs from the stream's context into the snapshot, and a restore the other way.
    pub fn spans(s: Snap, out: *[max_spans]Span) []Span {
        const row_bytes = c.kv_width * 2;
        const n = rows(s.end, s.from);
        const start = @as(usize, s.end) - n;
        const first = @min(n, c.window_size - start % c.window_size);
        var count: usize = 0;
        var at: usize = 0;
        for (0..c.layers_n * 2) |plane| {
            const base = plane * c.window_size * row_bytes;
            for ([_]usize{ first, n - first }, 0..) |live, part| {
                if (live == 0) continue;
                out[count] = .{
                    .context = base + (if (part == 0) (start % c.window_size) * row_bytes else 0),
                    .snapshot = at,
                    .bytes = live * row_bytes,
                };
                count += 1;
                at += live * row_bytes;
            }
        }
        return out[0..count];
    }
};
