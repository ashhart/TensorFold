//! In-frame MTP for a fused DFlash2 round: one serial encode, or one barrier-free stage before each round barrier.
const std = @import("std");

/// What a draft round asks of the MTP head that shares its command frame.
pub fn Pending(comptime Buffer: type) type {
    return struct {
        ctx: *anyopaque,
        /// Encodes the whole MTP step, its hidden row landing at `dst_off` of `dst_buf`.
        encode: *const fn (ctx: *anyopaque, dst_buf: Buffer, dst_off: usize) anyerror!void,
        commit: *const fn (ctx: *anyopaque) anyerror!void,
        abort: *const fn (ctx: *anyopaque) void,
        /// Prepares the stages; false declines and leaves the serial `encode` to run after the round.
        start_interleaved: ?*const fn (ctx: *anyopaque, dst_buf: Buffer, dst_off: usize) anyerror!bool = null,
        /// Emits one barrier-free stage; true while stages remain.
        step_interleaved: ?*const fn (ctx: *anyopaque) anyerror!bool = null,
        out_ids: []u32,
        out_vals: []f32,
        succeeded: *bool,
    };
}

/// Drives one round's pending MTP: `start`, `barrier` in place of each round barrier, `finish`, `abortIfLive` on error.
pub fn Interleave(comptime Buffer: type) type {
    return struct {
        const Self = @This();
        pub const State = enum { none, serial, interleaving, encoded, aborted };
        pending: ?Pending(Buffer),
        dst_buf: Buffer = undefined,
        dst_off: usize = 0,
        state: State = .none,

        /// A failed start aborts the step: this round drafts without it and never encodes it serially.
        pub fn start(pending: ?Pending(Buffer), dst_buf: Buffer, dst_off: usize) Self {
            var s: Self = .{ .pending = pending, .dst_buf = dst_buf, .dst_off = dst_off };
            const pm = pending orelse return s;
            s.state = .serial;
            const begin = pm.start_interleaved orelse return s;
            if (pm.step_interleaved == null) return s;
            if (begin(pm.ctx, dst_buf, dst_off)) |ok| {
                if (ok) s.state = .interleaving;
            } else |_| {
                pm.abort(pm.ctx);
                s.state = .aborted;
            }
            return s;
        }

        /// One stage, then the round's barrier, so no two stages ever share a barrier interval.
        pub fn barrier(s: *Self, enc: anytype) !void {
            if (s.state == .interleaving) {
                const pm = s.pending.?;
                if (!try pm.step_interleaved.?(pm.ctx)) s.state = .encoded;
            }
            enc.barrier();
        }

        /// After the round: the stages left, each behind its own barrier, or the serial encode.
        pub fn finish(s: *Self, enc: anytype) !void {
            while (s.state == .interleaving) try s.barrier(enc);
            if (s.state != .serial) return;
            const pm = s.pending.?;
            if (pm.encode(pm.ctx, s.dst_buf, s.dst_off)) |_| {
                s.state = .encoded;
            } else |_| {
                pm.abort(pm.ctx);
                s.state = .aborted;
            }
        }

        /// For the round's errdefer: abort a step that began encoding, exactly once.
        pub fn abortIfLive(s: *Self) void {
            if (s.state != .interleaving and s.state != .encoded) return;
            const pm = s.pending.?;
            pm.abort(pm.ctx);
            s.state = .aborted;
        }

        pub fn encoded(s: Self) bool {
            return s.state == .encoded;
        }
    };
}

/// Where an armed in-frame step reads: its lane, the target rows it follows, and the tokens it drafts after.
pub fn InFrame(comptime Lane: type, comptime Slot: type) type {
    return struct {
        const Self = @This();
        pub const max_rows = 16;
        pub const max_follow = 128;
        lane: *Lane = undefined,
        slot: *Slot = undefined,
        start: u64 = 0,
        ring_base: u64 = 0,
        rows_buf: [max_rows]u32 = undefined,
        rows_len: usize = 0,
        use_rows: bool = false,
        follow_buf: [max_follow]u32 = undefined,
        follow_len: usize = 0,
        mtp_start: usize = 0,
        armed: bool = false,
        begun: bool = false,

        /// Refuses rows or follow tokens past the fixed buffers instead of arming a truncated step.
        pub fn arm(f: *Self, lane: *Lane, slot: *Slot, start: u64, ring_base: u64, rows: ?[]const u32, tokens: []const u32, mtp_start: usize) !void {
            f.* = .{};
            if (tokens.len == 0 or tokens.len > max_follow) return error.Qwen4InFrameFollow;
            if (rows) |r| if (r.len != tokens.len or r.len > max_rows) return error.Qwen4InFrameRows;
            f.lane = lane;
            f.slot = slot;
            f.start = start;
            f.ring_base = ring_base;
            if (rows) |r| @memcpy(f.rows_buf[0..r.len], r);
            f.rows_len = if (rows) |r| r.len else 0;
            f.use_rows = rows != null;
            @memcpy(f.follow_buf[0..tokens.len], tokens);
            f.follow_len = tokens.len;
            f.mtp_start = mtp_start;
            f.armed = true;
        }

        /// The target position of the i-th followed row: a ring row when rows were given, else contiguous from start.
        pub fn position(f: *const Self, i: usize) !u64 {
            if (!f.armed or i >= f.follow_len) return error.Qwen4InFrameRows;
            if (f.use_rows) return std.math.add(u64, f.ring_base, f.rows_buf[i]);
            return std.math.add(u64, f.start, i);
        }

        pub fn follow(f: *const Self) []const u32 {
            return f.follow_buf[0..f.follow_len];
        }

        pub fn disarm(f: *Self) void {
            f.armed = false;
            f.begun = false;
        }
    };
}
