//! Batched chunk reads for sessions/disk on one io_uring: every chunk in the device queue at once.
//! `readSpans` submits every (page-aligned buffer, file offset) pair to the ring — O_DIRECT staging buffers
//! registered as fixed buffers when the kernel takes them, plain ring reads otherwise — and reaps as completions
//! land, so the queue stays full instead of one pread-per-chunk on the caller thread. The sequential
//! `lanes.preadAll` loops in disk.zig stay the path when io_uring is unavailable or TF_SESSIONS_DISK_URING=0
//! (the engram_rows_linux convention). A span's buffer belongs to the caller and is untouched by anything else
//! until `readSpans` returns.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const posix = std.posix;
const lanes_mod = @import("lanes.zig");
const block = lanes_mod.block;

const DEPTH = 32; // in-flight chunks; 1 MiB staging slots put ~32 MiB in the device queue

var env_cache: ?bool = null;

/// TF_SESSIONS_DISK_URING=0 turns the ring off (an A/B on a container that allows it); default on.
pub fn enabled() bool {
    if (env_cache == null) env_cache = readFlag();
    return env_cache.?;
}

fn readFlag() bool {
    if (@import("builtin").os.tag != .linux) return false;
    const on = std.c.getenv("TF_SESSIONS_DISK_URING") orelse return true;
    return !std.mem.eql(u8, std.mem.span(on), "0");
}

/// One aligned read: `buf` must be page-aligned and whole its length is the read's span (the O_DIRECT contract).
pub const Span = struct { buf: []align(block) u8, off: u64 };

/// Reads every span through one io_uring; returns after the last byte lands. Raises ReadFailed like
/// lanes.preadAll; ShortRead when a span reaches the end of file with bytes still owed.
pub fn readSpans(gpa: std.mem.Allocator, fd: linux.fd_t, spans: []Span) !void {
    if (spans.len == 0) return;
    if (!enabled()) return error.RingDisabled;
    var ring = try linux.IoUring.init(@min(DEPTH, spans.len), 0);
    defer ring.deinit();

    // Register the spans as fixed buffers once: the kernel pins each page for every later read into it instead of
    // pin/unpin per chunk. A refusal (RLIMIT_MEMLOCK) falls back to plain ring reads, still batched.
    const iovecs = try gpa.alloc(posix.iovec, spans.len);
    defer gpa.free(iovecs);
    for (spans, 0..) |sp, i| iovecs[i] = .{ .base = sp.buf.ptr, .len = sp.buf.len };
    const fixed = if (ring.register_buffers(iovecs)) true else |_| false;

    const State = enum { pending, inflight, done };
    const states = try gpa.alloc(State, spans.len);
    defer gpa.free(states);
    for (states) |*st| st.* = .pending;
    const remaining = try gpa.alloc(usize, spans.len);
    defer gpa.free(remaining);
    for (remaining, spans) |*r, sp| r.* = sp.buf.len;

    var done_count: usize = 0;
    var in_flight: usize = 0;
    var cqes: [DEPTH]linux.io_uring_cqe = undefined;
    while (done_count < spans.len) {
        // Fill the queue: pending spans only — a span in flight is not resubmitted.
        var submitted: usize = 0;
        for (states, 0..) |*st, i| {
            if (in_flight + submitted >= DEPTH) break;
            if (st.* != .pending) continue;
            const sp = spans[i];
            const slice = sp.buf[(sp.buf.len - remaining[i])..];
            const off = sp.off + (sp.buf.len - remaining[i]);
            if (fixed) {
                var iov = posix.iovec{ .base = slice.ptr, .len = slice.len };
                _ = ring.read_fixed(@intCast(i), fd, &iov, off, @intCast(i)) catch return error.ReadFailed;
            } else {
                _ = ring.read(@intCast(i), fd, .{ .buffer = slice }, off) catch return error.ReadFailed;
            }
            st.* = .inflight;
            submitted += 1;
        }
        if (submitted == 0 and in_flight == 0) return error.ReadFailed; // submissions refused with nothing in flight
        // Count what the kernel actually took: a refused submit leaves its SQEs queued, never in flight.
        in_flight += ring.submit() catch return error.ReadFailed;
        // Wait for at least one completion, then drain everything ready.
        const n = ring.copy_cqes(cqes[0..], 1) catch return error.ReadFailed;
        for (cqes[0..n]) |c| {
            if (in_flight == 0) return error.ReadFailed; // completions must never outrun submissions
            in_flight -= 1;
            const idx: usize = @intCast(c.user_data);
            if (c.res < 0) return error.ReadFailed;
            if (c.res == 0) return error.ShortRead; // end of file with bytes still owed
            remaining[idx] -= @intCast(c.res);
            if (remaining[idx] == 0) {
                states[idx] = .done;
                done_count += 1;
            } else {
                states[idx] = .pending; // a short read: finish the rest in the next round
            }
        }
    }
}

test "readSpans matches preadAll on a temp file" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    if (!enabled()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const f = try tmp.dir.createFile(std.testing.io, "diskuring.bin", .{ .read = true });
    defer f.close(std.testing.io);
    const pattern = try gpa.alignedAlloc(u8, .fromByteUnits(block), 5 * block);
    defer gpa.free(pattern);
    for (pattern, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    _ = try f.writePositionalAll(std.testing.io, pattern, 0);
    const fd = f.handle;

    const b0 = try gpa.alignedAlloc(u8, .fromByteUnits(block), 2 * block);
    defer gpa.free(b0);
    const b1 = try gpa.alignedAlloc(u8, .fromByteUnits(block), block);
    defer gpa.free(b1);
    var spans = [_]Span{
        .{ .buf = b0, .off = 0 },
        .{ .buf = b1, .off = 4 * block },
    };
    try readSpans(gpa, fd, spans[0..]);
    try std.testing.expectEqualSlices(u8, pattern[0 .. 2 * block], b0);
    try std.testing.expectEqualSlices(u8, pattern[4 * block .. 5 * block], b1);

    // end of file: the span asks past the end
    var spans2 = [_]Span{.{ .buf = b0, .off = 4 * block }};
    try std.testing.expectError(error.ShortRead, readSpans(gpa, fd, spans2[0..]));
}
