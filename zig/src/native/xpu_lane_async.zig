//! Batched async DFlash2 commit and propose helper for `native/xpu_lane.zig`.
const lanes = @import("lanes");
const xpu_lane = @import("xpu_lane.zig");
const be = lanes.backend;

/// Pipelines all streams' settle and DFlash2 proposals onto immediate lists behind one host sync.
pub fn draftAsyncBatch(comptime Self: type, self: *Self, requests: []const be.DraftRequest) !void {
    const batch_cap: usize = 32;
    var offset: usize = 0;
    while (offset < requests.len) {
        const batch = requests[offset..@min(offset + batch_cap, requests.len)];
        var lanes_out: [batch_cap]*Self.Lane = undefined;
        var nds: [batch_cap]usize = @splat(0);
        var any_submitted = false;
        errdefer self.e.dflashResetAllEvents();
        for (batch, 0..) |r, slot| {
            const l = try self.bound(r.stream);
            try self.settle(l, if (r.rows) |path| path.len else null);
            if (r.position != self.e.m.pos + 1) return error.PositionMismatch;
            const depth = @min(r.depth, xpu_lane.max_rows - 1);
            const nd = if (r.rows) |path| blk: {
                for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                break :blk try self.e.draftSubmitKept(r.follow[0..path.len], depth, slot);
            } else blk: {
                const first = r.first orelse return error.NoFirstToken;
                const t = switch (first) {
                    .handle => |h| self.drawn[h % xpu_lane.ring],
                    .value => |v| v,
                };
                break :blk try self.e.draftSubmitFirst(t, depth, slot);
            };
            lanes_out[slot] = l;
            nds[slot] = nd;
            if (nd > 0) any_submitted = true;
        }
        if (any_submitted) try self.e.draftFinish();
        for (batch, 0..) |_, slot| {
            const l = lanes_out[slot];
            l.held_n = if (nds[slot] > 0)
                self.e.draftCollect(slot, nds[slot], &l.held, &l.probs)
            else
                0;
        }
        offset += batch.len;
    }
}
