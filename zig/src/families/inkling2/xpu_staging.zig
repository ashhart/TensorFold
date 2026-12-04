//! Host memory a queued device copy writes: freed once the stream has drained, kept while it will not.
const std = @import("std");

/// Frees `buf` if `stream` has drained, so no queued copy can still write it; else keeps it.
pub fn retire(gpa: std.mem.Allocator, stream: anytype, buf: anytype) void {
    if (stream.drained()) return gpa.free(buf);
    std.log.warn("xpu: inkling2 stream did not drain: {d} bytes of host staging are kept", .{std.mem.sliceAsBytes(buf).len});
}
