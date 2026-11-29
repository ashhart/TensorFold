//! A chunk's input side, split out of cuda_batch.zig without changing launch arguments.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");

const dims = wt.dims;
const streams = wt.streams;

/// The chunk's n rows of token embedding, then the media rows injected over it.
pub fn embed(self: anytype, n: usize) !void {
    const s = self.s;
    if (self.m.table_dense) {
        try self.tri.embedDense(s.ids, self.m.table_w, s.h, dims, streams, n);
    } else {
        try self.tri.embed(s.ids, self.m.table_w, self.m.table_s, self.m.table_b, s.h, dims, streams, n);
    }
    try @import("cuda_media.zig").inject(self.seq.media, self.lanes, self.stream, s.h, self.pos0, n);
}

/// The host-gathered n-gram rows and their scales, uploaded unless stageWindow already queued them.
pub fn uploadNgrams(self: anytype, emb: anytype, xs: anytype) !void {
    if (self.staged) return;
    const s = self.s;
    try self.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
    try self.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
    if (!self.prepared) try s.uploaded();
}

/// A non-final prompt chunk on one rank that nothing taps: its last layer's MLP stream and experts go unread.
pub fn unreadTail(self: anytype) bool {
    const h = self.hooks;
    return self.m.collective == null and h.logits == .none and h.streams == 0 and h.keep == null and h.moe_add == null;
}
