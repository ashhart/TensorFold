//! Observe and forward actual production dispatches; pipeline presence alone never qualifies a walk case.
pub fn Trace(comptime M: type) type {
    return struct {
        inner: M.ComputeEncoder,
        walk: ?M.Pipeline,
        split: M.Pipeline,
        reduce: M.Pipeline,
        n: usize,
        slices: u32,
        /// Threadgroup rows a walk dispatch must have: one, or a multi-row walk's row tiles.
        groups: usize = 1,
        /// The fused rotate_in walk, when the cell asks for it, and the rotate_in stage it replaces.
        fused: [2]?M.Pipeline = .{ null, null },
        rotate_in: ?M.Pipeline = null,
        fused_active: bool = false,
        fused_dispatches: usize = 0,
        rotations: usize = 0,
        active: enum { other, walk, split, reduce, rotate_in } = .other,
        seen: [3]usize = @splat(0),
        bad_shape: bool = false,
        pub fn setPipeline(e: *@This(), p: M.Pipeline) void {
            const is_fused = (e.fused[0] != null and p.id == e.fused[0].?.id) or
                (e.fused[1] != null and p.id == e.fused[1].?.id);
            const is_walk = is_fused or (e.walk != null and p.id == e.walk.?.id);
            e.fused_active = is_fused;
            e.active = if (is_walk) .walk else if (p.id == e.split.id) .split else if (p.id == e.reduce.id) .reduce else if (e.rotate_in != null and p.id == e.rotate_in.?.id) .rotate_in else .other;
            e.inner.setPipeline(p);
        }
        pub fn setBuffer(e: *@This(), b: M.Buffer, off: usize, index: usize) void {
            e.inner.setBuffer(b, off, index);
        }
        pub fn setValue(e: *@This(), value: anytype, index: usize) void {
            e.inner.setValue(value, index);
        }
        pub fn barrier(e: *@This()) void {
            e.inner.barrier();
        }
        pub fn dispatchGroups(e: *@This(), grid: M.Size, threads: M.Size) void {
            switch (e.active) {
                .other => {},
                .walk => {
                    e.seen[0] += 1;
                    if (e.fused_active) e.fused_dispatches += 1;
                    e.bad_shape = e.bad_shape or grid.width != e.n / 16 or grid.height != e.groups or grid.depth != 1 or threads.width != @as(usize, e.slices) * 32 or threads.height != 1 or threads.depth != 1;
                },
                .split, .reduce => {
                    const split = e.active == .split;
                    e.seen[if (split) 1 else 2] += 1;
                    e.bad_shape = e.bad_shape or grid.width != e.n / 32 or grid.height != (if (split) e.slices else @as(u32, 1)) or grid.depth != 1 or threads.width != 32 or threads.height != 1 or threads.depth != 1;
                },
                .rotate_in => e.rotations += 1,
            }
            e.inner.dispatchGroups(grid, threads);
        }
        pub fn dispatchIndirect(e: *@This(), b: M.Buffer, off: usize, threads: M.Size) void {
            if (e.active != .other) e.bad_shape = true;
            e.inner.dispatchIndirect(b, off, threads);
        }
        pub fn reset(e: *@This()) void {
            e.seen = @splat(0);
            e.bad_shape = false;
            e.fused_active = false;
            e.fused_dispatches = 0;
            e.rotations = 0;
            e.active = .other;
        }
        pub fn requireWalk(e: @This()) !void {
            if (e.bad_shape or e.seen[0] != 1 or e.seen[1] != 0 or e.seen[2] != 0) return error.WalkDispatchMissing;
        }
        /// One fused walk dispatch and no rotate_in stage at all: the fused launch replaced both.
        pub fn requireFused(e: @This()) !void {
            if (e.bad_shape or e.fused_dispatches != 1 or e.rotations != 0 or e.seen[1] != 0 or e.seen[2] != 0) return error.FusedDispatchMissing;
        }
        /// The pre-rotated path: exactly one rotate_in stage before the walk.
        pub fn requireRotated(e: @This()) !void {
            if (e.bad_shape or e.fused_dispatches != 0 or e.rotations != 1 or e.seen[0] != 1) return error.RotateInDispatchMissing;
        }
        pub fn requireFallback(e: @This()) !void {
            if (e.bad_shape or e.seen[0] != 0 or e.seen[1] != 1 or e.seen[2] != 1) return error.SplitFallbackDispatchMissing;
        }
    };
}
