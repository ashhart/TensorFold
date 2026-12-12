//! Observe and forward actual production dispatches; pipeline presence alone never qualifies a walk case.
pub fn Trace(comptime M: type) type {
    return struct {
        inner: M.ComputeEncoder,
        walk: ?M.Pipeline,
        split: M.Pipeline,
        reduce: M.Pipeline,
        n: usize,
        slices: u32,
        active: enum { other, walk, split, reduce } = .other,
        seen: [3]usize = @splat(0),
        bad_shape: bool = false,
        pub fn setPipeline(e: *@This(), p: M.Pipeline) void {
            e.active = if (e.walk != null and p.id == e.walk.?.id) .walk else if (p.id == e.split.id) .split else if (p.id == e.reduce.id) .reduce else .other;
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
                    e.bad_shape = e.bad_shape or grid.width != e.n / 16 or grid.height != 1 or grid.depth != 1 or threads.width != @as(usize, e.slices) * 32 or threads.height != 1 or threads.depth != 1;
                },
                .split, .reduce => {
                    const split = e.active == .split;
                    e.seen[if (split) 1 else 2] += 1;
                    e.bad_shape = e.bad_shape or grid.width != e.n / 32 or grid.height != (if (split) e.slices else @as(u32, 1)) or grid.depth != 1 or threads.width != 32 or threads.height != 1 or threads.depth != 1;
                },
            }
            e.inner.dispatchGroups(grid, threads);
        }
        pub fn dispatchIndirect(e: *@This(), b: M.Buffer, off: usize, threads: M.Size) void {
            if (e.active != .other) e.bad_shape = true;
            e.inner.dispatchIndirect(b, off, threads);
        }
        pub fn requireWalk(e: @This()) !void {
            if (e.bad_shape or e.seen[0] != 1 or e.seen[1] != 0 or e.seen[2] != 0) return error.WalkDispatchMissing;
        }
        pub fn requireFallback(e: @This()) !void {
            if (e.bad_shape or e.seen[0] != 0 or e.seen[1] != 1 or e.seen[2] != 1) return error.SplitFallbackDispatchMissing;
        }
    };
}
