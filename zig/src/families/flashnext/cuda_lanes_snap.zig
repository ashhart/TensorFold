const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The prompt cache's copies of a Flash Next lane's state (cuda_snap.zig).
        const std = @import("std");
        const lanes = @import("lanes");
        const snap = @import("cuda_snap.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        /// The snapshot representation is resolved once when the engine loads and then shared by every tier.
        pub const SnapshotPolicy = enum(u8) { full, selective };

        const full_drafter_prefix: u32 = 128 * 1024;
        const full_drafter_interval: u32 = 512 * 1024;

        pub fn policyFor(qwen4: bool, recompute_on_resume: bool, has_head: bool) SnapshotPolicy {
            return if (qwen4 and recompute_on_resume and has_head) .selective else .full;
        }

        pub fn activeRepresentationPolicy(policy: SnapshotPolicy, has_head: bool) bool {
            return policy == .selective and has_head;
        }

        /// Shared KV stores drafter rows in its page pool, outside this snapshot representation policy.
        pub fn supportsSharedPages(policy: SnapshotPolicy, shared: bool) bool {
            return !shared or policy == .full;
        }

        pub fn intermediateRequired(comptime Cuda: type) *const fn (*anyopaque) bool {
            return struct {
                fn call(ptr: *anyopaque) bool {
                    const self: *Cuda = @ptrCast(@alignCast(ptr));
                    return activeRepresentationPolicy(self.snapshot_policy, self.head != null);
                }
            }.call;
        }

        pub fn retainsHead(has_head: bool, policy: SnapshotPolicy, at: u32) bool {
            if (!has_head) return false;
            return switch (policy) {
                .full => true,
                // Keep short and periodic drafter images; replay larger gaps from the nearest full one.
                .selective => at <= full_drafter_prefix or at % full_drafter_interval == 0,
            };
        }

        fn keepDraftCache(s: anytype, at: u32) bool {
            return retainsHead(s.head != null, s.snapshot_policy, at);
        }

        fn chargeBytes(policy: SnapshotPolicy, has_head: bool, at: u32, allocated: u64, heads: Heads, extra: snap.Extra) u64 {
            return if (activeRepresentationPolicy(policy, has_head)) allocated else @intCast(snap.bytesOf(at, has_head, heads, extra));
        }

        fn ringCharge(policy: SnapshotPolicy, dflash_loaded: bool, rings_saved: bool, bytes: u64) u64 {
            return if (policy == .full) (if (dflash_loaded) bytes else 0) else (if (rings_saved) bytes else 0);
        }

        /// Marks inside a chunk kept without cutting the pass, read once.
        pub fn keepInPass() bool {
            return keepInPassSet() orelse true;
        }

        /// TF_FLASHNEXT_KEEP_INPASS as set (null: unset); the startup check refused every malformed value already.
        pub fn keepInPassSet() ?bool {
            return @import("sys").environment.read(?bool, "TF_FLASHNEXT_KEEP_INPASS", null) catch null;
        }

        pub fn Snaps(comptime Cuda: type) type {
            return struct {
                const share = @import("cuda_lanes_share.zig").NS(S).Share(Cuda);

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
                    const shared = self.kv.share; // TF_KV_SHARE: states keep in pool pages, never a pass's buffer
                    const inpass = forms.in_pass and self.ranks == null and l.seq.media == null and forms.gdn_fused and self.engine.loop == null and self.dflash == null and !shared;
                    for (if (shared) l.shared.marks else s.reuse.marks) |m| if (m > at and m < stop0) {
                        if (inpass and n < parts.max_marks) {
                            if (snap.prepare(self.gpa, self.engine.driver, m, historyAt(l.seq.history, ids, at, m), l.draft != null and keepDraftCache(self, m), l.seq.heads)) |p| {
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

                /// The pass stands at `stop`: TF_KV_SHARE's store keeps it at a mark; else the cache's hook does.
                pub fn reached(self: *Cuda, s: *lanes.Stream, l: anytype, stop: usize, last: bool) !void {
                    if (self.kv.share) return share.reached(self, s, l, stop, last);
                    if (!last and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(stop));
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
                    if (self.kv.share) return share.bytes(self);
                    const base = snap.bytesOf(at, keepDraftCache(self, at), self.engine.heads, @import("cuda_loop_state.zig").slotsOf(self.engine.loop));
                    return base + if (self.dflash != null) dflash2.ringBytes() else 0;
                }

                /// Whether this retained image has all state required to resume a drafted request.
                pub fn draftable(ptr: *anyopaque, saved: @import("engine_api").prompt_cache.Saved) bool {
                    const self = of(ptr);
                    if (self.snapshot_policy == .full) return true;
                    const kept: *snap.Snap = @ptrCast(@alignCast(saved));
                    return self.head == null or kept.head;
                }

                /// Selective representation rules apply only when the Qwen4 MTP head was actually loaded.
                pub fn representationAware(ptr: *anyopaque) bool {
                    const self = of(ptr);
                    return activeRepresentationPolicy(self.snapshot_policy, self.head != null);
                }

                /// The prospective representation uses live drafter state only for drafted marks kept by policy.
                pub fn draftableAt(ptr: *anyopaque, at: u32, drafted: bool) bool {
                    const self = of(ptr);
                    if (self.snapshot_policy == .full) return true;
                    return self.head == null or (drafted and keepDraftCache(self, at));
                }

                /// Preserve legacy conservative charging unless the opt-in representation policy is active.
                pub fn charged(ptr: *anyopaque, saved: @import("engine_api").prompt_cache.Saved) u64 {
                    const self = of(ptr);
                    // TF_KV_SHARE saves a `share.Held`, not a copied `snap.Snap`.
                    if (self.kv.share) return share.bytes(self);
                    const kept: *snap.Snap = @ptrCast(@alignCast(saved));
                    const base = chargeBytes(self.snapshot_policy, self.head != null, @intCast(kept.at), @intCast(kept.buf.len), self.engine.heads, kept.extra);
                    return base + ringCharge(self.snapshot_policy, self.dflash != null, kept.dflash_buf != null, dflash2.ringBytes());
                }

                /// The persistent tier publishes only whole states, all using the fixed full layout.
                pub fn diskDraftable(_: *anyopaque, _: u32) bool {
                    return true;
                }

                /// The owner stream's state, its prompt pass standing at `at`.
                pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
                    const self = of(ptr);
                    if (self.kv.share) return try share.save(self, owner orelse return error.NoStream, at);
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
                    const mtp_d = if (keepDraftCache(self, at)) (if (l.draft) |*d| d else null) else null;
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
                pub fn resumeKept(self: *Cuda, s: *lanes.Stream, l: anytype, len: usize, shared: *const @import("cuda_lanes_share.zig").NS(S).Begun) !void {
                    // TF_KV_SHARE: the store's state, not reuse's
                    if (self.kv.share) return share.resumeAt(self, s, l, shared);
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
                    if (self.kv.share) { // TF_KV_SHARE: put in once the lane holds the adopted pages (share.resumeAt)
                        const o: *@import("cuda_lanes_share.zig").NS(S).Owner = @ptrCast(@alignCast(owner orelse return error.NoStream));
                        o.pending = @ptrCast(@alignCast(saved));
                        return;
                    }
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
                    if (self.kv.share) return share.drop(self, @ptrCast(@alignCast(saved)));
                    snap.drop(self.gpa, self.stream, @ptrCast(@alignCast(saved)));
                }
            };
        }

        test "only Qwen4 drops cached drafter rows when resume recomputation is enabled" {
            try std.testing.expect(!retainsHead(false, .full, 1));
            try std.testing.expectEqual(SnapshotPolicy.full, policyFor(false, true, true));
            try std.testing.expectEqual(SnapshotPolicy.full, policyFor(true, false, true));
            try std.testing.expectEqual(SnapshotPolicy.full, policyFor(true, true, false));
            try std.testing.expectEqual(SnapshotPolicy.selective, policyFor(true, true, true));
            try std.testing.expect(supportsSharedPages(.full, true));
            try std.testing.expect(!supportsSharedPages(.selective, true));
            try std.testing.expect(supportsSharedPages(.selective, false));
            try std.testing.expect(!activeRepresentationPolicy(.full, true));
            try std.testing.expect(!activeRepresentationPolicy(.selective, false));
            try std.testing.expect(activeRepresentationPolicy(.selective, true));
            try std.testing.expect(retainsHead(true, .full, 262_144));
            try std.testing.expect(retainsHead(true, .selective, 65_536));
            try std.testing.expect(retainsHead(true, .selective, 131_072));
            try std.testing.expect(!retainsHead(true, .selective, 262_144));
            try std.testing.expect(retainsHead(true, .selective, 524_288));
            try std.testing.expect(retainsHead(true, .selective, 1_048_576));
            const boundaries = [_]struct { at: u32, full: bool }{
                .{ .at = 131_071, .full = true },
                .{ .at = 131_072, .full = true },
                .{ .at = 131_073, .full = false },
                .{ .at = 262_144, .full = false },
                .{ .at = 524_287, .full = false },
                .{ .at = 524_288, .full = true },
                .{ .at = 524_289, .full = false },
                .{ .at = 1_048_576, .full = true },
            };
            for (boundaries) |x| try std.testing.expectEqual(x.full, retainsHead(true, .selective, x.at));

            var omitted: usize = 0;
            var saved_bytes: usize = 0;
            var full_bytes: usize = 0;
            var selective_bytes: usize = 0;
            for ([_]u32{ 65_536, 131_072, 262_144, 524_288 }) |at| {
                const full = snap.bytes(at, true, .full);
                const selective = snap.bytes(at, retainsHead(true, .selective, at), .full);
                full_bytes += full;
                selective_bytes += selective;
                if (!retainsHead(true, .selective, at)) {
                    omitted += at;
                    saved_bytes += full - selective;
                }
            }
            try std.testing.expectEqual(@as(usize, 262_144), omitted);
            try std.testing.expectEqual(saved_bytes, full_bytes - selective_bytes);
            try std.testing.expect(saved_bytes > 0);
        }

        test "default-off snapshot charging keeps the legacy MTP estimate" {
            const at: u32 = 262_144;
            const target_only: u64 = @intCast(snap.bytes(at, false, .full));
            const legacy_full: u64 = @intCast(snap.bytes(at, true, .full));
            try std.testing.expect(legacy_full > target_only);
            try std.testing.expectEqual(legacy_full, chargeBytes(.full, true, at, target_only, .full, snap.no_extra));
            try std.testing.expectEqual(target_only, chargeBytes(.selective, true, at, target_only, .full, snap.no_extra));
            try std.testing.expectEqual(@as(u64, 4096), ringCharge(.full, true, false, 4096));
            try std.testing.expectEqual(@as(u64, 0), ringCharge(.selective, true, false, 4096));
            try std.testing.expectEqual(@as(u64, 4096), ringCharge(.selective, true, true, 4096));
        }
    };
}
