//! Ordered forward submissions and their retained completion set; kernels and their arguments stay unchanged.
const std = @import("std");

pub const env_name: [:0]const u8 = "TF_INKLING2_COMMIT_VISITS";
pub const default_visits: u8 = 8;
pub const max_pieces: usize = 12;

pub fn checkedVisits(raw: u8) !u8 {
    return switch (raw) {
        0, 4, 8, 16, 48 => raw,
        else => error.InvalidInkling2CommitVisits,
    };
}

pub fn visitsFromEnv() !u8 {
    return checkedVisits(try @import("sys").environment.read(u8, env_name, default_visits));
}

/// The final visit stays with the forward tail, so 48 visits at eight use six buffers.
pub fn pieceBoundary(index: usize, visits: usize, piece: u8) bool {
    return piece != 0 and index + 1 < visits and (index + 1) % @as(usize, piece) == 0;
}

pub fn pieceCount(visits: usize, piece: u8) usize {
    return if (piece == 0) 1 else (visits + @as(usize, piece) - 1) / @as(usize, piece);
}

pub fn Set(comptime M: type) type {
    return struct {
        const Self = @This();
        const Failure = @typeInfo(@TypeOf(M.CommandBuffer.failure)).@"fn".return_type.?;
        buffers: [max_pieces]M.CommandBuffer = undefined,
        len: usize = 0,

        pub fn append(s: *Self, cb: M.CommandBuffer) !void {
            if (s.len == max_pieces) return error.Inkling2CommitPieces;
            s.buffers[s.len] = cb.retain();
            s.len += 1;
        }

        /// Moves only live handles into flight ownership; the caller's set becomes empty.
        pub fn moveTo(s: *Self, out: *Self) void {
            std.debug.assert(out.len == 0);
            for (s.buffers[0..s.len], 0..) |cb, i| out.buffers[i] = cb;
            out.len = s.len;
            s.len = 0;
        }

        /// Waits in queue order, reports the first failure, and releases every retained piece once.
        pub fn wait(s: *Self) Failure {
            var failure: Failure = null;
            for (s.buffers[0..s.len]) |cb| {
                cb.wait();
                if (failure == null) failure = cb.failure();
            }
            for (s.buffers[0..s.len]) |cb| cb.release();
            s.len = 0;
            return failure;
        }

        /// An encode error after earlier submissions must not leave their GPU work or handles untracked.
        pub fn abort(s: *Self) void {
            _ = s.wait();
        }
    };
}

/// Ends and submits the current buffer, optionally opening the next serial encoder on the same queue.
pub fn submit(comptime M: type, committed: *Set(M), cb: *M.CommandBuffer, encoder: *M.ComputeEncoder, queue: M.Queue, comptime reopen: bool) !void {
    encoder.end();
    try committed.append(cb.*);
    cb.commit();
    if (reopen) {
        cb.* = queue.commandBuffer();
        encoder.* = cb.compute(.serial);
    }
}
