//! TF_DSV41_L2PF_O_LATE: a search layer's O prefetch forked off the search's own branch, not beside its key reads.

const std = @import("std");
const cuda = @import("cuda");
const block = @import("block.zig");
const buffers = @import("buffers.zig");
const config = @import("config.zig");
const l2pf = @import("l2pf.zig");
const search = @import("search.zig");
const Emitter = block.Emitter;

/// full, reindex, all: behind the scores of layers with new keys, with older ones, of both;
pub const Late = enum(u8) { off, full, reindex, all };

/// Whether layer `L`'s O leaves with its search; false: behind wq_b, as ever (no search here, or no branch).
pub fn takes(e: *const Emitter, L: u32) bool {
    const md = e.cfg.mode(L);
    const here = switch (search.set.late) {
        .off => false,
        .full => md == .full,
        .reindex => md == .reindex,
        .all => md == .full or md == .reindex,
    };
    return here and e.branching() and e.o.format != .release_fp8;
}

pub fn after(e: *Emitter, L: u32) !void {
    if (takes(e, L)) try e.prefetchO(L);
}
