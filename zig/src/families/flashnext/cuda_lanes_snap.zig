const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The prompt cache's copies of a Flash Next lane's state (cuda_snap.zig).
        const std = @import("std");
        const lanes = @import("lanes");
        const snap = @import("cuda_snap.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);

        /// Marks inside a chunk kept without cutting the pass, read once.
        pub fn keepInPass() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_KEEP_INPASS", true) catch true;
        }

        pub fn Snaps(comptime Cuda: type) type {
            return struct {
                /// The n-gram history (the last two tokens) at position `to` of a pass from `from` that began at `old`.
                pub fn historyAt(old: [2]i64, ids: []const u32, from: usize, to: usize) [2]i64 {
                    if (to - from >= 2) return .{ ids[to - 2], ids[to - 1] };
                    if (to - from == 1) return .{ old[1], ids[to - 1] };
                    return old;
                }

                /// The chunk's stop: the first cache mark it cannot keep on the way.
                pub fn cut(self: *Cuda, s: *lanes.Stream, l: anytype, ids: []const u32, at: usize, stop0: usize, marks: *[parts.max_marks]parts.Mark) struct { stop: usize, kept: usize } {
                    var n: usize = 0;
                    const forms = self.engine.batch_k.forms; // TF_FLASHNEXT_KEEP_INPASS and _GDN_FUSED as the load read them
                    // --loop-adapter and --drafter: in-pass marks hold model slots only; passes cut at marks instead
                    const inpass = forms.in_pass and self.ranks == null and l.seq.media == null and forms.gdn_fused and self.engine.loop == null and self.dflash == null;
                    for (s.reuse.marks) |m| if (m > at and m < stop0) {
                        if (inpass and n < parts.max_marks) {
                            if (snap.prepare(self.gpa, self.engine.driver, m, historyAt(l.seq.history, ids, at, m), self.head != null and l.draft != null, l.seq.heads)) |p| {
                                l.prepared[n] = p;
                                marks[n] = .{ .at = m, .base = p.buf.ptr };
                                n += 1;
                                continue;
                            } else |_| {} // no room for it now: the pass stops at the mark as before
                        }
                        return .{ .stop = m, .kept = n };
                    };
                    return .{ .stop = stop0, .kept = n };
                }

                /// After the pass: each kept state finished, then offered to the cache.
                pub fn handOver(self: *Cuda, s: *lanes.Stream, l: anytype, marks: []const parts.Mark) !void {
                    const mtp_d = if (self.head != null) (if (l.draft) |*d| d else null) else null;
                    for (l.prepared[0..marks.len]) |p| try snap.finish(self.stream, &l.seq, mtp_d, p.?);
                    try self.stream.synchronize();
                    if (s.reuse.hook) |k| for (marks) |m| k.at(k.ptr, s, @intCast(m.at));
                }

                /// The kept states a chunk prepared that the cache did not take.
                pub fn dropPrepared(self: *Cuda, l: anytype) void {
                    for (&l.prepared) |*p| if (p.*) |x| {
                        snap.drop(self.gpa, self.stream, x);
                        p.* = null;
                    };
                }

                fn of(ptr: *anyopaque) *Cuda {
                    return @ptrCast(@alignCast(ptr));
                }

                pub fn bytes(ptr: *anyopaque, at: u32) u64 {
                    const self = of(ptr);
                    const base = snap.bytesOf(at, self.head != null, self.engine.heads, @import("cuda_loop_state.zig").slotsOf(self.engine.loop));
                    return base + if (self.dflash != null) dflash2.ringBytes() else 0;
                }

                /// The owner stream's state, its prompt pass standing at `at`.
                pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
                    const self = of(ptr);
                    const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
                    const l = try self.lane(s);
                    // a state its chunk kept on the way (TF_FLASHNEXT_KEEP_INPASS): the cache takes it as it is
                    for (&l.prepared) |*p| if (p.*) |x| if (x.at == at) {
                        p.* = null;
                        return x;
                    };
                    if (l.seq.fed != at) return error.NotAtMark;
                    // pending DeltaNet rows into the states first: a snapshot holds them as they stand
                    if (l.draft) |*d| {
                        if (self.dflash != null) try dflash2.Drafter.flushLate(self.engine, self.stream, &l.seq, d) else try self.ops().flushLate(&l.seq, d);
                    }
                    const mtp_d = if (self.head != null) (if (l.draft) |*d| d else null) else null;
                    if (self.ranks) |r| return try r.save(&l.seq, mtp_d);
                    if (self.dflash != null) if (l.dflash) |*dl| {
                        if (dl.end != at) return error.NotAtMark;
                    };
                    const saved = try snap.save(self.gpa, self.engine.driver, self.stream, &l.seq, mtp_d);
                    errdefer snap.drop(self.gpa, self.stream, saved);
                    if (self.dflash != null) if (l.dflash) |*dl| {
                        var buf = try @import("cuda").DeviceBuffer.alloc(self.engine.driver, dflash2.ringBytes());
                        errdefer buf.free();
                        try dl.saveRings(self.stream, buf.ptr);
                        try self.stream.synchronize();
                        saved.dflash_buf = buf;
                        saved.dflash_from = dl.from;
                        saved.dflash_end = dl.end;
                    };
                    return saved;
                }

                /// The kept state the stream's reuse names, restored when it fits: the prompt pass starts there.
                pub fn resumeKept(self: *Cuda, s: *lanes.Stream, l: anytype, len: usize) !void {
                    const saved = s.reuse.saved orelse return;
                    const kept: *snap.Snap = @ptrCast(@alignCast(saved));
                    const mtp_d = if (self.head != null) (if (l.draft) |*d| d else null) else null;
                    if (kept.at != s.reuse.at or kept.at == 0 or kept.at >= len) {
                        s.reuse_failed = true;
                    } else if (l.dflash != null and (kept.dflash_buf == null or kept.dflash_end != kept.at)) {
                        s.reuse_failed = true;
                    } else if (if (self.ranks) |r| r.restore(&l.seq, mtp_d, kept) else snap.restore(self.stream, &l.seq, mtp_d, kept)) |_| {
                        if (l.dflash) |*dl| {
                            try dl.restoreRings(self.stream, kept.dflash_buf.?.ptr, kept.dflash_from, kept.dflash_end);
                            try self.stream.synchronize();
                        }
                        l.filled = kept.at;
                        s.cached = @intCast(kept.at);
                    } else |err| switch (err) {
                        error.SequenceTooShort, error.NoHeadState => s.reuse_failed = true,
                        else => return err,
                    }
                }

                pub fn restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
                    const self = of(ptr);
                    const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
                    const l = try self.lane(s);
                    const kept: *snap.Snap = @ptrCast(@alignCast(saved));
                    const mtp_d = if (self.head != null) (if (l.draft) |*d| d else null) else null;
                    if (l.dflash != null and (kept.dflash_buf == null or kept.dflash_end != kept.at)) return error.NoHeadState;
                    if (self.ranks) |r| return r.restore(&l.seq, mtp_d, kept);
                    try snap.restore(self.stream, &l.seq, mtp_d, kept);
                    if (l.dflash) |*dl| {
                        try dl.restoreRings(self.stream, kept.dflash_buf.?.ptr, kept.dflash_from, kept.dflash_end);
                        try self.stream.synchronize();
                    }
                }

                pub fn drop(ptr: *anyopaque, saved: *anyopaque) void {
                    const self = of(ptr);
                    if (self.ranks) |r| return r.dropSaved(@ptrCast(@alignCast(saved)));
                    snap.drop(self.gpa, self.stream, @ptrCast(@alignCast(saved)));
                }
            };
        }
    };
}
