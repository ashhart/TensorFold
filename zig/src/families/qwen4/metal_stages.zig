//! Shared staging buffers reused across host uploads (embedding and PLE rows, small writes) instead of one new.
const std = @import("std");

/// Larger stages (prompt-sized) are released after their blit as before, so they never stay resident.
pub const most_bytes: usize = 1 << 20;
/// Stages held at once, waiting and free together; at the cap a free stage goes first, else the oldest waiting one.
pub const most_held: usize = 64;
const least_bytes: usize = 256;

pub fn Stages(comptime metal: type) type {
    return struct {
        const Self = @This();
        // host mocks without command buffers only place weights; their stages never wait on a reader
        const Reader = if (@hasDecl(metal, "CommandBuffer")) metal.CommandBuffer else void;
        const Waiting = struct { buffer: metal.Buffer, reader: Reader };
        free: [most_held]metal.Buffer = undefined,
        free_n: usize = 0,
        waiting: [most_held]Waiting = undefined,
        waiting_n: usize = 0,
        /// Stages handed out again, and stages made new, for tests and profiles.
        reused: u64 = 0,
        made: u64 = 0,

        /// A stage of at least `n` bytes whose first `n` bytes are zero.
        pub fn take(s: *Self, device: metal.Device, n: usize) !metal.Buffer {
            const want = @max(n, 1);
            if (want > most_bytes) {
                s.made += 1;
                return device.buffer(want, metal.ResourceOptions.shared);
            }
            s.reclaim();
            if (s.fit(want)) |i| {
                const b = s.free[i];
                s.free_n -= 1;
                s.free[i] = s.free[s.free_n];
                @memset(b.contents()[0..want], 0);
                s.reused += 1;
                return b;
            }
            s.made += 1;
            const size = @max(least_bytes, std.math.ceilPowerOfTwoAssert(usize, want));
            const b = try device.buffer(size, metal.ResourceOptions.shared);
            @memset(b.contents()[0..want], 0);
            return b;
        }

        /// The stage after its blit went into `reader`; null when no blit reads it (an empty commit).
        pub fn put(s: *Self, b: metal.Buffer, reader: ?Reader) void {
            if (b.length() > most_bytes) return b.deinit();
            const r = reader orelse return s.keep(b);
            // a free stage has no reader, so it is released before any stage a blit may still read
            if (s.held() == most_held) {
                if (s.free_n > 0) s.dropFree() else s.dropOldest();
            }
            s.waiting[s.waiting_n] = .{ .buffer = b, .reader = r.retain() };
            s.waiting_n += 1;
        }

        /// Stages the pool owns now, waiting and free: never more than `most_held`.
        pub fn held(s: *const Self) usize {
            return s.free_n + s.waiting_n;
        }

        /// Bytes of the stages the pool owns now: never more than `most_held * most_bytes`.
        pub fn heldBytes(s: *const Self) usize {
            var n: usize = 0;
            for (s.free[0..s.free_n]) |b| n += b.length();
            for (s.waiting[0..s.waiting_n]) |w| n += w.buffer.length();
            return n;
        }

        pub fn deinit(s: *Self) void {
            for (s.free[0..s.free_n]) |b| b.deinit();
            for (s.waiting[0..s.waiting_n]) |w| {
                w.reader.release();
                w.buffer.deinit();
            }
            s.* = .{};
        }

        /// The smallest free stage of at least `want` bytes.
        fn fit(s: *const Self, want: usize) ?usize {
            var best: ?usize = null;
            for (s.free[0..s.free_n], 0..) |b, i| {
                if (b.length() < want) continue;
                if (best == null or b.length() < s.free[best.?].length()) best = i;
            }
            return best;
        }

        /// A stage no blit reads any more goes free, unless the pool already holds `most_held`.
        fn keep(s: *Self, b: metal.Buffer) void {
            if (s.held() == most_held) return b.deinit();
            s.free[s.free_n] = b;
            s.free_n += 1;
        }

        /// The smallest free stage is released; free stages have no reader, so this is always safe.
        fn dropFree(s: *Self) void {
            var least: usize = 0;
            for (s.free[1..s.free_n], 1..) |b, i| {
                if (b.length() < s.free[least].length()) least = i;
            }
            const b = s.free[least];
            s.free_n -= 1;
            s.free[least] = s.free[s.free_n];
            b.deinit();
        }

        fn dropOldest(s: *Self) void {
            const w = s.waiting[0];
            std.mem.copyForwards(Waiting, s.waiting[0 .. s.waiting_n - 1], s.waiting[1..s.waiting_n]);
            s.waiting_n -= 1;
            w.reader.release();
            w.buffer.deinit();
        }

        /// Oldest first, stages whose reader finished go free; the first unfinished reader stops the scan (FIFO order).
        fn reclaim(s: *Self) void {
            var done: usize = 0;
            while (done < s.waiting_n) : (done += 1) {
                switch (s.waiting[done].reader.status()) {
                    .completed, .@"error" => {},
                    else => break,
                }
            }
            // moving a stage from waiting to free keeps the held count, so the combined cap still holds
            for (s.waiting[0..done]) |w| {
                w.reader.release();
                s.free[s.free_n] = w.buffer;
                s.free_n += 1;
            }
            std.mem.copyForwards(Waiting, s.waiting[0 .. s.waiting_n - done], s.waiting[done..s.waiting_n]);
            s.waiting_n -= done;
        }
    };
}
