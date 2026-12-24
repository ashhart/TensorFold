//! Readers fill units in plan order, a bounded window ahead, while the loading thread commits and publishes each.
const std = @import("std");
const planning = @import("plan.zig");
const Barrier = @import("barrier.zig").Barrier;
const Chunk = planning.Chunk;
const Plan = planning.Plan;

pub const Buffer = []align(planning.alignment) u8;

/// Reads `chunk.len` bytes at `chunk.offset` of its file to the start of `dst` (`chunk.room()` long); any thread.
pub const Source = struct {
    ptr: *anyopaque,
    read: *const fn (ptr: *anyopaque, chunk: Chunk, dst: Buffer) anyerror!void,
};

/// The backend's half. Only the loading thread calls it and in unit order, so it needs no lock of its own.
pub const Sink = struct {
    ptr: *anyopaque,
    /// At least `len` bytes for `unit`'s reads, its own until its commit returns. Unit - window is committed.
    buffer: *const fn (ptr: *anyopaque, unit: u32, len: usize) anyerror!Buffer,
    /// `unit`'s bytes, read whole. Returns once its weights are in place and fenced: a forward may launch on them.
    commit: *const fn (ptr: *anyopaque, unit: u32, bytes: []const u8) anyerror!void,
};

pub const most_readers = 16;
pub const most_window = 8;

pub const Options = struct {
    readers: usize = 8, // threads beside the loading one, which reads too while it waits; 0 loads serially
    window: u32 = 2, // units with a buffer at once: the one being committed and those read ahead of it
};

/// One load. `run` blocks the thread that owns the device context; the forward waits on `barrier` from another.
pub const Pipeline = struct {
    io: std.Io,
    plan: *const Plan,
    source: Source,
    sink: Sink,
    barrier: *Barrier,
    readers: usize,
    window: u32,
    mutex: std.Io.Mutex = .init, // guards every field below
    room: std.Io.Condition = .init, // for readers: a unit was admitted, or the load stopped
    landed: std.Io.Condition = .init, // for the loading thread: a unit is read whole, or the load stopped
    next: usize = 0, // the first chunk no thread has claimed
    admitted: u32 = 0, // units that have a buffer to read into
    left: [most_window]usize = @splat(0), // an admitted unit's chunks yet to land, by unit % window
    buffers: [most_window]Buffer = undefined, // an admitted unit's buffer, by unit % window
    stopped: ?anyerror = null, // the first failure, set once

    pub fn init(plan: *const Plan, source: Source, sink: Sink, barrier: *Barrier, options: Options) !Pipeline {
        if (barrier.units != plan.units()) return error.BadBarrier;
        if (options.window == 0 or options.window > most_window) return error.BadWindow;
        return .{
            .io = barrier.io,
            .plan = plan,
            .source = source,
            .sink = sink,
            .barrier = barrier,
            .readers = @min(options.readers, most_readers),
            .window = options.window,
        };
    }

    /// Every unit read, committed and published, or the load's first error once its readers are done. Called once.
    pub fn run(p: *Pipeline) anyerror!void {
        var threads: [most_readers]?std.Thread = @splat(null);
        // a reader that does not start leaves its chunks to the others and to this thread
        for (threads[0..p.readers]) |*thread| thread.* = std.Thread.spawn(.{}, readAhead, .{p}) catch null;
        defer for (threads[0..p.readers]) |thread| if (thread) |started| started.join();
        p.commitAll() catch |err| {
            p.stop(err);
            return p.stopped.?;
        };
    }

    /// Stops a load that is not done, from any thread: `run` and every open wait end with error.LoadCancelled.
    pub fn cancel(p: *Pipeline) void {
        p.stop(error.LoadCancelled);
    }

    fn commitAll(p: *Pipeline) anyerror!void {
        const count = p.plan.units();
        for (0..count) |i| {
            const unit: u32 = @intCast(i);
            try p.admit(@min(count, unit +| p.window));
            while (p.claimOf(unit)) |chunk| try p.readChunk(chunk);
            try p.waitLanded(unit);
            try p.sink.commit(p.sink.ptr, unit, p.buffers[unit % p.window][0..p.plan.bytes[unit]]);
            try p.barrier.publish(unit);
        }
    }

    /// Buffers for the units before `limit` that have none; readers start on each as soon as it has its own.
    fn admit(p: *Pipeline, limit: u32) anyerror!void {
        for (p.admitted..limit) |i| {
            const unit: u32 = @intCast(i);
            const need = p.plan.bytes[unit];
            const buffer = try p.sink.buffer(p.sink.ptr, unit, need);
            if (buffer.len < need) return error.BufferTooSmall;
            p.mutex.lockUncancelable(p.io);
            defer p.mutex.unlock(p.io);
            p.buffers[unit % p.window] = buffer;
            p.left[unit % p.window] = p.plan.chunksOf(unit).len;
            p.admitted = unit + 1;
            p.room.broadcast(p.io);
        }
    }

    fn readAhead(p: *Pipeline) void {
        while (p.claim()) |chunk| p.readChunk(chunk) catch |err| return p.stop(err);
    }

    /// A reader's next chunk, waiting until its unit is admitted; null once all are claimed or the load stopped.
    fn claim(p: *Pipeline) ?Chunk {
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        while (p.stopped == null and p.next < p.plan.chunks.len) {
            const chunk = p.plan.chunks[p.next];
            if (chunk.unit < p.admitted) {
                p.next += 1;
                return chunk;
            }
            p.room.waitUncancelable(p.io, &p.mutex);
        }
        return null;
    }

    /// The loading thread's next chunk of `unit`, the one it would otherwise wait for; null once all are claimed.
    fn claimOf(p: *Pipeline, unit: u32) ?Chunk {
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        // earlier units are committed, so the first unclaimed chunk is this unit's or a later one's
        if (p.stopped != null or p.next >= p.plan.first[unit + 1]) return null;
        defer p.next += 1;
        return p.plan.chunks[p.next];
    }

    fn readChunk(p: *Pipeline, chunk: Chunk) anyerror!void {
        const slot = chunk.unit % p.window;
        // unlocked: the slot was set before this chunk could be claimed and is not set again before it lands
        const dst: Buffer = @alignCast(p.buffers[slot][chunk.at..][0..chunk.room()]);
        try p.source.read(p.source.ptr, chunk, dst);
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        p.left[slot] -= 1;
        if (p.left[slot] == 0) p.landed.signal(p.io);
    }

    fn waitLanded(p: *Pipeline, unit: u32) anyerror!void {
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        while (p.stopped == null and p.left[unit % p.window] != 0) p.landed.waitUncancelable(p.io, &p.mutex);
        if (p.stopped) |err| return err;
    }

    /// Ends the load with `err` unless it already failed, waking every reader, the loading thread and the forward.
    fn stop(p: *Pipeline, err: anyerror) void {
        p.mutex.lockUncancelable(p.io);
        if (p.stopped == null) p.stopped = err;
        const first = p.stopped.?;
        p.room.broadcast(p.io);
        p.landed.broadcast(p.io);
        p.mutex.unlock(p.io);
        p.barrier.fail(first);
    }
};
