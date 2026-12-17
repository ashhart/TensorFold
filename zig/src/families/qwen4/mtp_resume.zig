//! The MTP head's rows in prompt states: kept at a prompt mark beside the target's, restored when a resumed slot opens.
const std = @import("std");
pub fn Hooks(comptime D: type, comptime A: type, comptime L: type, comptime E: type) type {
    return struct {
        const Part = A.Snap.Head;
        fn self(p: *anyopaque) *D {
            return @ptrCast(@alignCast(p));
        }
        fn laneOf(d: *D, slot: *E.Slot) *@TypeOf(d.lanes[0]) {
            return &d.lanes[(@intFromPtr(slot) - @intFromPtr(d.e.slots.ptr)) / @sizeOf(E.Slot)];
        }
        /// The most a kept state at `at` adds for the head: `at` rows at most.
        pub fn bytes(p: *anyopaque, at: u32) u64 {
            const d = self(p);
            const state = &d.lanes[0].state;
            if (at > state.layout.capacity) return std.math.maxInt(u64);
            return Part.charge(state.c, state.layout, at) catch std.math.maxInt(u64);
        }
        /// At a prompt mark the head catches up and saves rows; pre-mutation refusals skip, later errors propagate.
        pub fn capture(p: *anyopaque, s: *L.Stream, slot: *E.Slot, snap: *A.Snap) anyerror!void {
            const d = self(p);
            const lane = laneOf(d, slot);
            const at: u64 = snap.at;
            // The last prompt row's next token is not drawn yet: a full-prompt state keeps no head rows.
            if (!s.drafts or s.max_new <= 1 or lane.keep.owner != s or at >= s.prompt_len or snap.head != null) return;
            if (lane.state.phase != .ready or at < lane.shift) return;
            const covered = lane.shift + lane.state.pos;
            if (covered > at or (lane.pend.rows > 0 and lane.pend.at != covered)) return;
            if (covered < at) {
                preflightCatchUp(d, slot, covered, at) catch |err| return skipped(at, err);
                try catchUp(d, lane, slot, s, covered, at);
            }
            if (lane.shift + lane.state.pos != at or lane.state.pos == 0) return;
            var part = Part.open(d.a, &lane.state, lane.shift) catch |err| return skipped(at, err);
            snap.attachHead(part) catch |err| {
                part.deinitDrained(); // nothing was queued on it
                return skipped(at, err);
            };
            // The state owns the part now: a failure below retains both until a drain.
            try d.e.gpu.begin();
            errdefer d.e.gpu.discard();
            try snap.head.?.fill(&lane.state);
            try d.e.gpu.submit();
            try d.e.backend.drain();
        }
        fn skipped(at: u64, err: anyerror) void {
            std.log.debug("Qwen4: the prompt state at {d} keeps no MTP head rows ({s})", .{ at, @errorName(err) });
        }
        /// Verifies the feature ring still holds [from, to) before any head state or pending bookkeeping mutates.
        fn preflightCatchUp(d: *D, slot: *E.Slot, from: u64, to: u64) !void {
            _ = try d.e.featureRow(slot, @intCast(from));
            _ = try d.e.featureRow(slot, @intCast(to - 1));
        }
        /// Prompt rows [from, to) through the head as the stream's own absorb would pass them; failures propagate.
        fn catchUp(d: *D, lane: anytype, slot: *E.Slot, s: *L.Stream, from: u64, to: u64) !void {
            const ids = s.prompt();
            lane.pend.rows = 0; // the pending rows are the first of these
            var row = from;
            while (row < to) {
                const take: usize = @intCast(@min(to - row, d.absorb_rows));
                d.prompt_passes += 1;
                try d.pass(lane, .{ .ring = .{ .slot = slot, .start = @intCast(row) } }, ids[@intCast(row + 1)..][0..take], @intCast(row - lane.shift), d.finishes(row + take, s.prompt_len));
                row += take;
            }
            lane.keep.caught = to;
        }
        /// The slot's new stream gets the head rows its restored state kept, or an empty head; its open keeps either.
        pub fn acquired(p: *anyopaque, s: *L.Stream, slot: *E.Slot, snap: ?*A.Snap) void {
            const d = self(p);
            const lane = laneOf(d, slot);
            lane.keep = .{ .owner = s };
            lane.absorbed = false;
            lane.count = 0;
            lane.pend.rows = 0;
            if (snap) |k| if (k.head) |*part| if (usable(part, k.at, s)) {
                if (restore(d, part, &lane.state)) {
                    lane.shift = part.shift;
                    lane.keep.prepared = s;
                    return;
                } else |err| std.log.debug("Qwen4: MTP head rows not restored ({s}); the head starts empty", .{@errorName(err)});
            };
            lane.state.reset() catch return; // a poisoned lane is reset again by the stream's open
            lane.shift = 0;
            lane.keep.prepared = s;
        }
        /// The head's last kept row read the token after the state; this prompt must have the same one there.
        fn usable(part: *const Part, at: u64, s: *const L.Stream) bool {
            if (!s.drafts or part.shift + part.tokens.len != at or at >= s.prompt_len) return false;
            return std.mem.eql(u32, part.tokens, s.prompt()[@intCast(part.shift + 1)..][0..part.tokens.len]);
        }
        fn restore(d: *D, part: *Part, state: anytype) !void {
            try d.e.gpu.begin();
            errdefer d.e.gpu.discard();
            try part.restore(state);
            try d.e.gpu.submit();
        }
    };
}
