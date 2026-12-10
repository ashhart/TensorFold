// Batched chunk reads for sessions/disk on one io_uring; TF_SESSIONS_DISK_URING=0 keeps the sequential preads.
const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const posix = std.posix;
const lanes_mod = @import("lanes.zig");
const format = @import("format.zig");
const block = lanes_mod.block;

const DEPTH = 32; // in-flight chunks; 1 MiB staging slots put ~32 MiB in the device queue

/// One aligned read: `buf` must be page-aligned and whole its length is the read's span (the O_DIRECT contract).
pub const Span = struct { buf: []align(block) u8, off: u64 };

/// Reads every span through one io_uring; returns after the last byte lands. ReadFailed/ShortRead like lanes.preadAll.
pub fn readSpans(gpa: std.mem.Allocator, fd: linux.fd_t, spans: []Span) !void {
    if (spans.len == 0) return;
    if (@import("builtin").os.tag != .linux) return error.RingDisabled;
    // Init failure is RingDisabled (readIds falls back); a non-pow2 batch is a valid ring, not a disabled one.
    const entries = std.math.ceilPowerOfTwo(u16, @intCast(@min(DEPTH, spans.len))) catch DEPTH;
    var ring = linux.IoUring.init(entries, 0) catch return error.RingDisabled;
    defer ring.deinit();

    // Fixed buffers: the kernel pins pages once for every later read; a refusal falls back to plain ring reads.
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
        // Fill the queue: pending spans only (a span in flight is not resubmitted).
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

/// Reads a restore file's ids chunks (batched when `uring`, preads otherwise), SHA-256 verified.
pub fn readIds(
    gpa: std.mem.Allocator,
    staging: *lanes_mod.Staging,
    fd: linux.fd_t,
    seg: *const format.Seg,
    digests: []const [32]u8,
    ids: []i32,
    uring: bool,
) !void {
    if (uring and seg.nchunks > 1) {
        const slots = try gpa.alloc(u32, @min(seg.nchunks, staging.count));
        defer gpa.free(slots);
        var got: usize = 0;
        defer for (slots[0..got]) |sidx| staging.put(sidx);
        for (slots) |*sidx| {
            sidx.* = try staging.get();
            got += 1;
        }
        var spans = try gpa.alloc(Span, slots.len);
        defer gpa.free(spans);
        var ci: u64 = 0;
        while (ci < seg.nchunks) {
            const batch = @min(spans.len, seg.nchunks - ci);
            for (0..batch) |i| {
                const c = seg.chunkAt(@intCast(ci + i));
                spans[i] = .{ .buf = staging.buf(slots[i])[0..c.span], .off = c.off };
            }
            readSpans(gpa, fd, spans[0..batch]) catch |e| {
                if (e != error.RingDisabled) return e;
                for (slots[0..got]) |sidx| staging.put(sidx);
                got = 0;
                return sequential(staging, fd, seg, digests, ids);
            };
            for (0..batch) |i| {
                try verifyCopy(spans[i].buf, seg, digests[ci + i], ids, ci + i);
            }
            ci += batch;
        }
        return;
    }
    return sequential(staging, fd, seg, digests, ids);
}

fn sequential(
    staging: *lanes_mod.Staging,
    fd: linux.fd_t,
    seg: *const format.Seg,
    digests: []const [32]u8,
    ids: []i32,
) !void {
    const sb = try staging.get();
    defer staging.put(sb);
    const buf = staging.buf(sb);
    for (0..seg.nchunks) |ci| {
        const c = seg.chunkAt(@intCast(ci));
        try lanes_mod.preadAll(fd, buf[0..c.span], c.off);
        try verifyCopy(buf, seg, digests[ci], ids, ci);
    }
}

fn verifyCopy(buf: []align(block) const u8, seg: *const format.Seg, digest: [32]u8, ids: []i32, ci: usize) !void {
    const c = seg.chunkAt(@intCast(ci));
    var dg: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf[0..c.data], &dg, .{});
    if (!std.mem.eql(u8, &dg, &digest)) return error.ChecksumMismatch;
    @memcpy(std.mem.sliceAsBytes(ids)[ci * seg.chunk ..][0..c.data], buf[0..c.data]);
}

test "readIds recovers a seg with more chunks than staging slots" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const chunk = 2 * block;
    const nchunks: u32 = 4; // staging.count (2) < nchunks: the batch loop and the fallback both must cope
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const f = try tmp.dir.createFile(std.testing.io, "ids.bin", .{ .read = true });
    defer f.close(std.testing.io);
    const payload = try gpa.alignedAlloc(u8, .fromByteUnits(block), nchunks * chunk);
    defer gpa.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    _ = try f.writePositionalAll(std.testing.io, payload, 0);
    const fd = f.handle;

    var seg: format.Seg = .{
        .name = format.segName("ids"),
        .kind = .ids,
        .family = 0,
        .nbytes = nchunks * chunk,
        .chunk = chunk,
        .stride = @intCast(lanes_mod.up(chunk)),
        .nchunks = nchunks,
    };
    var digests: [nchunks][32]u8 = undefined;
    for (0..nchunks) |ci| {
        const c = seg.chunkAt(@intCast(ci));
        std.crypto.hash.sha2.Sha256.hash(payload[c.off .. c.off + c.data], &digests[ci], .{});
    }

    for ([2]bool{ true, false }) |uring| {
        var staging = try lanes_mod.Staging.init(gpa, std.testing.io, 2, chunk);
        defer staging.deinit();
        const ids = try gpa.alloc(i32, seg.nbytes / 4);
        defer gpa.free(ids);
        try readIds(gpa, &staging, fd, &seg, digests[0..], ids, uring);
        try std.testing.expectEqualSlices(u8, payload, std.mem.sliceAsBytes(ids));
    }
}

test "readSpans matches preadAll on a temp file" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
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

    // Three spans round the ring's entries up to a power of two instead of falling back.
    var spans3 = [_]Span{
        .{ .buf = b0[0..block], .off = block },
        .{ .buf = b0[block .. 2 * block], .off = 2 * block },
        .{ .buf = b1, .off = 3 * block },
    };
    try readSpans(gpa, fd, spans3[0..]);
    try std.testing.expectEqualSlices(u8, pattern[1 * block .. 3 * block], b0);
    try std.testing.expectEqualSlices(u8, pattern[3 * block .. 4 * block], b1);

    // end of file: the span asks past the end
    var spans2 = [_]Span{.{ .buf = b0, .off = 4 * block }};
    try std.testing.expectError(error.ShortRead, readSpans(gpa, fd, spans2[0..]));
}
