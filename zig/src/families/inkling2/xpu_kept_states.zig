//! The XPU lane backend's kept prompt states: a pool slot and its drafter rows, kept for a prompt cache.
const lanes = @import("lanes");
const state = @import("xpu_state.zig");

/// The saved state a prompt cache holds: a state slot at `snap.at` tokens.
pub const Saved = struct { snap: state.Snap };

/// The kept-state calls of a lane backend `B` (`xpu_backend.Backend`), which it serves as its own methods.
pub fn Kept(comptime B: type) type {
    return struct {
        fn slotOf(b: *B, s: *const lanes.Stream) !u32 {
            const slot = b.slotOfStream(s) orelse return error.UnknownStream;
            if (b.lane[slot] == null) return error.UnknownStream;
            return slot;
        }

        /// Where a stream's prompt starts: the reused state's position once restored, else 0.
        pub fn resumeSaved(b: *B, s: *lanes.Stream, slot: u32) !u32 {
            const saved = s.reuse.saved orelse return 0;
            const k: *const Saved = @ptrCast(@alignCast(saved));
            if (k.snap.at != s.reuse.at or k.snap.at == 0 or k.snap.at >= s.prompt().len) {
                s.reuse_failed = true;
                return 0;
            }
            b.p.pool.restore(k.snap, slot) catch {
                try b.p.pool.reset(slot);
                s.reuse_failed = true;
                return 0;
            };
            if (b.p.drafter) |d| d.copy(k.snap.slot, slot, k.snap.at) catch {
                try b.p.pool.reset(slot);
                d.reset(slot);
                s.reuse_failed = true;
                return 0;
            };
            s.cached = k.snap.at;
            return k.snap.at;
        }

        /// The stream's slot at `at` tokens, kept in a free slot for a later prompt.
        pub fn saveState(b: *B, owner: ?*anyopaque, at: u32) !*Saved {
            const s: *const lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
            const slot = try slotOf(b, s);
            const l = &b.lane[slot].?;
            if ((l.fill orelse l.len) != at) return error.NotAtMark;
            if (b.p.streams != 0 and keptStates(b) + b.p.streams + 1 >= b.p.pool.nslots) return error.Inkling2StateNoSlot;
            const saved = try b.gpa.create(Saved);
            errdefer b.gpa.destroy(saved);
            saved.* = .{ .snap = try b.p.pool.save(slot, at) };
            errdefer b.p.pool.drop(saved.snap);
            if (b.p.drafter) |d| try d.copy(slot, saved.snap.slot, at);
            return saved;
        }

        /// A kept state onto the owner's slot at its position (the prompt cache's restore before a prompt runs).
        pub fn restoreState(b: *B, owner: ?*anyopaque, saved: *const Saved) !void {
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
            const slot = try slotOf(b, s);
            const l = &b.lane[slot].?;
            try b.p.pool.restore(saved.snap, slot);
            if (b.p.drafter) |d| try d.copy(saved.snap.slot, slot, saved.snap.at);
            l.len = saved.snap.at;
            if (l.fill != null) {
                l.fill = saved.snap.at;
                s.fill_at.store(saved.snap.at, .monotonic);
            }
        }

        /// What a kept state takes on the card: a whole pool slot, whatever its position.
        pub fn snapBytes(b: *const B, _: u32) u64 {
            return b.p.pool.shape.slotBytes() + if (b.p.drafter) |d| d.g.slotBytes(d.st.cap) else 0;
        }

        /// Kept states the pool holds now: the slots no stream owns and no one has free.
        pub fn keptStates(b: *const B) u32 {
            var n: u32 = 0;
            for (b.p.pool.used[0..b.p.pool.nslots], 0..) |u, i| if (u and b.streams[i] == null) {
                n += 1;
            };
            return n;
        }

        pub fn dropState(b: *B, saved: *Saved) void {
            if (b.p.drafter) |d| d.reset(saved.snap.slot);
            b.p.pool.drop(saved.snap);
            b.gpa.destroy(saved);
        }
    };
}
