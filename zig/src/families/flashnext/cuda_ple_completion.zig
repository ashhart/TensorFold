//! Shared identity and join ownership for one scoped PLE read-ahead worker.
const std = @import("std");

pub const Completion = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    refs: std.atomic.Value(usize) = .init(1),
    mutex: std.Io.Mutex = .init,
    thread: ?std.Thread = null,
    joined: std.atomic.Value(bool) = .init(true),

    pub fn create(gpa: std.mem.Allocator, io: std.Io) !*Completion {
        const completion = try gpa.create(Completion);
        completion.* = .{ .gpa = gpa, .io = io };
        return completion;
    }

    pub fn retain(completion: *Completion) void {
        _ = completion.refs.fetchAdd(1, .monotonic);
    }

    pub fn release(completion: *Completion) void {
        if (completion.refs.fetchSub(1, .acq_rel) == 1) {
            std.debug.assert(completion.thread == null);
            completion.gpa.destroy(completion);
        }
    }

    /// Serializes joins so Ngram teardown and an Ahead handle can finish the same worker safely.
    pub fn join(completion: *Completion) void {
        completion.mutex.lockUncancelable(completion.io);
        defer completion.mutex.unlock(completion.io);
        if (completion.thread) |thread| {
            thread.join();
            completion.thread = null;
            completion.joined.store(true, .release);
        }
    }

    pub fn isJoined(completion: *Completion) bool {
        // Slot inspection must not wait for another handle's blocking join.
        return completion.joined.load(.acquire);
    }

    pub fn setThread(completion: *Completion, thread: std.Thread) void {
        std.debug.assert(completion.thread == null);
        completion.thread = thread;
        completion.joined.store(false, .release);
    }
};
