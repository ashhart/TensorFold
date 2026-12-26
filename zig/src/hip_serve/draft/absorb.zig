//! The drafter's absorb pages: a span cut into pages of at most 64 rows, run on the prompt's tiles.
const hip = @import("hip");

/// Rows an absorb page holds at most: the most a gather takes by value.
pub const page_rows = hip.draft_ops.most_rows;

/// A page of an absorbed span: its first row in the span, and its rows.
pub const Page = struct { at: usize, n: usize };

/// The page of a span of `total` rows that starts at its row `at`; null once the span is done.
pub fn page(total: usize, at: usize) ?Page {
    if (at >= total) return null;
    return .{ .at = at, .n = @min(total - at, page_rows) };
}

/// An absorb's ops: the prompt's tiles keep one family at any rows, so a ring row's bytes ignore its page's size.
pub fn ops(o: hip.ops.Ops) hip.ops.Ops {
    var p = o;
    p.prefill = true;
    return p;
}
