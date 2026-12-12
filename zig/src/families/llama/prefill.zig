//! Whole and stepped prompt passes share the same cuts, forward calls and completed-state hooks.
const std = @import("std");
const lanes = @import("lanes");

pub fn Callbacks(comptime Backend: type) type {
    return struct {
        fn cast(ptr: *anyopaque) *Backend {
            return @ptrCast(@alignCast(ptr));
        }

        pub fn whole(ptr: *anyopaque, stream: *lanes.Stream) !void {
            const b = cast(ptr);
            const cache = try b.opening(stream);
            errdefer b.drop(stream);
            while (!try step(b, cache, stream)) {}
        }

        // Scheduler row hints cannot change this family's arithmetic: keep the whole pass's exact cuts.
        pub fn one(ptr: *anyopaque, stream: *lanes.Stream, _: u32) !bool {
            const b = cast(ptr);
            try b.drain();
            if (!b.fills.contains(stream)) {
                _ = try b.opening(stream);
                errdefer b.drop(stream);
                try b.fills.put(b.gpa, stream, {});
            }
            errdefer b.drop(stream);
            const done = try step(b, try b.cacheOf(stream), stream);
            if (done) _ = b.fills.remove(stream);
            return done;
        }

        pub fn cancel(ptr: *anyopaque, stream: *lanes.Stream) !void {
            const b = cast(ptr);
            if (b.fills.contains(stream)) stream.keepInterruptedPrefill(@intCast((try b.cacheOf(stream)).len));
        }
    };
}

fn step(b: anytype, cache: anytype, stream: *lanes.Stream) !bool {
    const ids = stream.prompt();
    const at = cache.len;
    if (at >= ids.len) return true;
    const cancelled = stream.isCancelled();
    if (cancelled or stream.yields()) {
        stream.keepInterruptedPrefill(@intCast(at));
        return if (cancelled) error.Cancelled else error.Yielded;
    }
    var end = @min(ids.len, at + b.promptRows());
    for (stream.chunks) |x| if (x > at and x < end) {
        end = x;
    };
    for (stream.reuse.marks) |x| if (x > at and x < end) {
        end = x;
    };
    try b.promptChunk(cache, ids[at..end], end == ids.len);
    cache.len = end;
    lanes.prefill_widths.completed(b.gpa, stream, end - at);
    stream.fill_at.store(@intCast(end), .monotonic);
    if (std.mem.indexOfScalar(u32, stream.reuse.marks, @intCast(end)) != null)
        if (stream.reuse.hook) |k| k.at(k.ptr, stream, @intCast(end));
    return end == ids.len;
}
