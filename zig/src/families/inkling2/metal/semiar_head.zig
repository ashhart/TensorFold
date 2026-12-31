//! Semi-AR draft head: the target's whole output projection, or the hot BF16 rows a mapped vocabulary gathers from it.
const std = @import("std");
const c = @import("../semiar_config.zig");

pub const Error = error{SemiARHeadRange};

/// Scores a top-16 chunk reduces at once.
pub const chunk: usize = 2048;

/// The BF16 rows a drafted row's hidden state is scored against.
pub const Head = struct {
    /// Rows scored: the live vocabulary, or the hot rows a vocabulary file lists.
    rows: u32,
    /// The target token of each hot row, in the file's order; null when the head is the target's own.
    ids: ?[]const u32 = null,

    /// The target's own head: every live token, scored through the target's output projection.
    pub fn full() Head {
        return .{ .rows = c.valid_vocab };
    }

    /// The hot BF16 rows `ids` lists, in their file's order.
    pub fn hot(ids: []const u32) Error!Head {
        if (ids.len == 0 or ids.len > c.valid_vocab) return error.SemiARHeadRange;
        return .{ .rows = @intCast(ids.len), .ids = ids };
    }

    /// Whether the head is a buffer of the drafter's own; the target's whole head is read where it lies.
    pub fn gathered(h: Head) bool {
        return h.ids != null;
    }

    /// The target token row `row` scores: a hot row's listed id, and a row of the whole head its own number.
    pub fn token(h: Head, row: usize) u32 {
        return if (h.ids) |ids| ids[row] else @intCast(row);
    }

    /// Bytes of the head's own BF16 buffer of gathered rows; the target's whole head takes none.
    pub fn bytes(h: Head) usize {
        if (!h.gathered()) return 0;
        return @as(usize, h.rows) * c.hidden * 2;
    }

    /// Where hot row `row` starts in the target's BF16 output projection, [padded vocabulary, hidden].
    pub fn source(h: Head, row: usize) usize {
        return @as(usize, h.token(row)) * c.hidden * 2;
    }

    /// Chunks of `chunk` scores the top-16 step reduces a drafted row's head scores in.
    pub fn chunks(h: Head) usize {
        return (@as(usize, h.rows) + chunk - 1) / chunk;
    }
};
