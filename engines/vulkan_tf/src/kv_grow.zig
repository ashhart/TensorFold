//! The global KV ring grown one K/V pair at a time: the new ring plus one old pair at the peak, the same copies.
const std = @import("std");

/// A growth that could not allocate: the context it was growing to and the bytes one ring at that size takes.
pub const Failed = struct { context: u32, bytes: u64, device_local: u64 };

/// Re-strides each K/V pair of `bufs` into `new_bytes` buffers, freeing it before the next; `moved`: pairs done.
pub fn pairs(ctx: anytype, bufs: anytype, heads: u32, old_stride: u64, new_stride: u64, copy_len: u64, new_bytes: usize, moved: *usize) !void {
    moved.* = 0;
    var g: usize = 0;
    while (2 * g + 1 < bufs.len) : (g += 1) {
        const k = try ctx.allocDeviceBuffer(new_bytes);
        errdefer ctx.freeBuffer(k);
        const v = try ctx.allocDeviceBuffer(new_bytes);
        errdefer ctx.freeBuffer(v);
        if (copy_len > 0) {
            const cb = ctx.beginCommandBuffer();
            for (0..heads) |h| {
                const old_off = @as(u64, h) * old_stride;
                const new_off = @as(u64, h) * new_stride;
                cb.copyBuffer(k, new_off, bufs[2 * g], old_off, copy_len);
                cb.copyBuffer(v, new_off, bufs[2 * g + 1], old_off, copy_len);
            }
            try cb.commit();
            try ctx.waitIdle();
        }
        ctx.freeBuffer(bufs[2 * g]);
        ctx.freeBuffer(bufs[2 * g + 1]);
        bufs[2 * g] = k;
        bufs[2 * g + 1] = v;
        moved.* = g + 1;
    }
}

/// The most bytes a growth of `n` pairs adds at once: every new pair, less the old pairs freed before the last copy.
pub fn peakExtra(n: usize, old_bytes: usize, new_bytes: usize) u64 {
    return 2 * @as(u64, n) * new_bytes -| 2 * @as(u64, n -| 1) * old_bytes;
}

/// `pairs`, and on a failure the pairs already moved copied back to `old_bytes` buffers at the old stride, so the KV
/// and the old ring stand (#5836's retention at the pair-at-a-time peak); `lost`: even that could not allocate.
pub fn grow(ctx: anytype, bufs: anytype, heads: u32, old_stride: u64, new_stride: u64, copy_len: u64, old_bytes: usize, new_bytes: usize, lost: *bool) !void {
    lost.* = false;
    var moved: usize = 0;
    pairs(ctx, bufs, heads, old_stride, new_stride, copy_len, new_bytes, &moved) catch |err| {
        var back: usize = 0;
        if (moved > 0) pairs(ctx, bufs[0 .. 2 * moved], heads, new_stride, old_stride, copy_len, old_bytes, &back) catch {
            lost.* = true;
        };
        return err;
    };
}

/// What the server answers a request that failed with `err`.
pub const Reply = struct { status: u16, kind: []const u8, text: []const u8 };

/// The server backend's last failed growth (an Inkling 2 model's; null for others).
pub fn growthOf(backend: anytype) ?Failed {
    return switch (backend) {
        .inkling2 => |m| m.kv_growth,
        else => null,
    };
}

/// The 503 bytes for a device allocation the driver refused (`failure` recorded), else null: reply's answers stand.
pub fn oomResponse(err: anyerror, failure: ?@import("memory_status.zig").Failure, streaming: bool, buf: []u8) ?[]const u8 {
    if (err != error.AllocFailed and err != error.VramShortfall) return null; // KvGrowthFailed, ContextLength: 400s
    return @import("memory_status.zig").response(failure orelse return null, streaming, buf);
}

/// A growth or context refusal by name (`growth`: the model's last failed growth), else the generic 500 as before.
pub fn reply(err: anyerror, growth: ?Failed, max_context: u32, buf: []u8) Reply {
    const mib = 1 << 20;
    if (err == error.KvGrowthFailed) if (growth) |g| return .{ .status = 400, .kind = "insufficient_device_memory", .text = std.fmt.bufPrint(buf, "the KV cache could not grow to {d} tokens: its global ring at that size is {d} MiB and the GPU could not allocate it beside the weights ({d} MiB device-local); send a shorter prompt, lower --max-context, or set VULKAN_TF_INK2_PAGED_KV=1", .{ g.context, g.bytes / mib, g.device_local / mib }) catch "the KV cache could not grow" };
    if (err == error.ContextLengthExceeded) return .{ .status = 400, .kind = "invalid_request_error", .text = std.fmt.bufPrint(buf, "the prompt and reply exceed --max-context ({d} tokens)", .{max_context}) catch "the prompt and reply exceed --max-context" };
    if (err == error.AllocFailed or err == error.VramShortfall) return .{ .status = 500, .kind = "insufficient_device_memory", .text = "the GPU could not allocate device memory for this request" };
    return .{ .status = 500, .kind = "internal_error", .text = "internal server error" };
}

test "a failed growth answers with the context and bytes it needed, and other errors as before" {
    var buf: [384]u8 = undefined;
    const g: Failed = .{ .context = 65536, .bytes = 2 << 30, .device_local = 16304 << 20 };
    const r = reply(error.KvGrowthFailed, g, 65536, &buf);
    try std.testing.expectEqual(@as(u16, 400), r.status);
    try std.testing.expect(std.mem.indexOf(u8, r.text, "65536 tokens") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.text, "2048 MiB") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.text, "16304 MiB device-local") != null);
    try std.testing.expect(std.mem.indexOfScalar(u8, r.text, '"') == null); // sent unescaped in the JSON body
    try std.testing.expectEqualStrings("internal server error", reply(error.Unexpected, g, 65536, &buf).text);
    try std.testing.expectEqualStrings("insufficient_device_memory", reply(error.AllocFailed, null, 65536, &buf).kind);
}

/// A device that holds `limit` bytes: it records each copy and the most bytes ever allocated at once.
const Stub = struct {
    limit: u64,
    live: u64 = 0,
    peak: u64 = 0,
    next: u32 = 100,
    sizes: [64]u64 = @splat(0),
    copies: std.ArrayList([5]u64) = .empty,

    const Buffer = struct { id: u32 };
    const Commands = struct {
        stub: *Stub,
        fn copyBuffer(c: Commands, dst: Buffer, dst_off: u64, src: Buffer, src_off: u64, len: u64) void {
            c.stub.copies.append(std.testing.allocator, .{ dst.id, dst_off, src.id, src_off, len }) catch unreachable;
        }
        fn commit(_: Commands) !void {}
    };
    fn allocDeviceBuffer(s: *Stub, n: usize) !Buffer {
        if (s.live + n > s.limit) return error.AllocFailed;
        s.live += n;
        s.peak = @max(s.peak, s.live);
        s.next += 1;
        s.sizes[s.next % 64] = n;
        return .{ .id = s.next };
    }
    fn freeBuffer(s: *Stub, b: Buffer) void {
        s.live -= s.sizes[b.id % 64];
    }
    fn beginCommandBuffer(s: *Stub) Commands {
        return .{ .stub = s };
    }
    fn waitIdle(_: *Stub) !void {}
};

/// Inkling 2's ring: 8 KV heads of 128 dims in BF16, 8 global pairs.
const ring_bytes = struct {
    fn of(ring: u64) usize {
        return @intCast(8 * ring * 128 * 2);
    }
}.of;

test "the ring grows past 32,768 rows to 65,536 with the new ring and one old pair at the peak" {
    const old = ring_bytes(32768);
    const new = ring_bytes(65536);
    var stub: Stub = .{ .limit = 16 * new + 2 * old }; // the new ring and one old pair, not both rings
    defer stub.copies.deinit(std.testing.allocator);
    var bufs: [16]Stub.Buffer = undefined;
    for (&bufs) |*b| b.* = try stub.allocDeviceBuffer(old);
    var moved: usize = 0;
    try pairs(&stub, &bufs, 8, 32768 * 256, 65536 * 256, 32768 * 256, new, &moved);
    try std.testing.expectEqual(@as(usize, 8), moved);
    try std.testing.expectEqual(@as(u64, 16 * new + 2 * old), stub.peak);
    try std.testing.expectEqual(@as(u64, 16 * new), stub.live);
    try std.testing.expectEqual(@as(usize, 8 * 8 * 2), stub.copies.items.len);
    // the copies one whole-ring copy makes: head h's rows from h * old stride to h * new stride, K then V
    for (stub.copies.items, 0..) |c, i| {
        const h: u64 = (i / 2) % 8;
        try std.testing.expectEqual(h * 65536 * 256, c[1]);
        try std.testing.expectEqual(h * 32768 * 256, c[3]);
        try std.testing.expectEqual(@as(u64, 32768 * 256), c[4]);
    }
}

test "a growth that runs out of memory names how far it got, and leaves every pair at least the old size" {
    const old = ring_bytes(32768);
    var stub: Stub = .{ .limit = 16 * old + 3 * ring_bytes(65536) };
    defer stub.copies.deinit(std.testing.allocator);
    var bufs: [16]Stub.Buffer = undefined;
    for (&bufs) |*b| b.* = try stub.allocDeviceBuffer(old);
    stub.limit = stub.live + ring_bytes(65536); // half a new pair
    var moved: usize = 7;
    try std.testing.expectError(error.AllocFailed, pairs(&stub, &bufs, 8, 32768 * 256, 65536 * 256, 0, ring_bytes(65536), &moved));
    try std.testing.expectEqual(@as(usize, 0), moved);
    try std.testing.expectEqual(@as(u64, 16 * old), stub.live); // nothing leaked, nothing freed
}

test "a recorded out-of-memory answers 503 with its numbers; growth and context refusals keep their 400s" {
    const f: @import("memory_status.zig").Failure = .{ .operation = .buffer, .context = 8192, .needed = 1 << 30, .free = 512 << 20 };
    var buf: [1024]u8 = undefined;
    const http = oomResponse(error.AllocFailed, f, false, &buf).?;
    try std.testing.expect(std.mem.startsWith(u8, http, "HTTP/1.1 503 Service Unavailable"));
    try std.testing.expect(std.mem.startsWith(u8, oomResponse(error.VramShortfall, f, true, &buf).?, "data: {\"error\":"));
    try std.testing.expect(oomResponse(error.KvGrowthFailed, f, false, &buf) == null); // reply's 400 stands
    try std.testing.expect(oomResponse(error.ContextLengthExceeded, f, false, &buf) == null);
    try std.testing.expect(oomResponse(error.AllocFailed, null, false, &buf) == null); // nothing recorded: the old 500
}

/// A device with memory: each buffer holds bytes, a copy copies them; allocations past `limit` (or `allow`) fail.
const MemStub = struct {
    limit: u64,
    allow: ?usize = null, // allocations left before every further one fails
    live: u64 = 0,
    bufs: [32][]u8 = undefined,
    used: [32]bool = @splat(false),

    const Buffer = struct { id: usize };
    const Commands = struct {
        stub: *MemStub,
        fn copyBuffer(c: Commands, dst: Buffer, dst_off: u64, src: Buffer, src_off: u64, len: u64) void {
            @memcpy(c.stub.bufs[dst.id][dst_off..][0..len], c.stub.bufs[src.id][src_off..][0..len]);
        }
        fn commit(_: Commands) !void {}
    };
    fn allocDeviceBuffer(s: *MemStub, n: usize) !Buffer {
        if (s.live + n > s.limit) return error.AllocFailed;
        if (s.allow) |*left| {
            if (left.* == 0) return error.AllocFailed;
            left.* -= 1;
        }
        const id = std.mem.indexOfScalar(bool, &s.used, false).?;
        s.bufs[id] = try std.testing.allocator.alloc(u8, n);
        @memset(s.bufs[id], 0xEE);
        s.used[id] = true;
        s.live += n;
        return .{ .id = id };
    }
    fn freeBuffer(s: *MemStub, b: Buffer) void {
        s.live -= s.bufs[b.id].len;
        std.testing.allocator.free(s.bufs[b.id]);
        s.used[b.id] = false;
    }
    fn beginCommandBuffer(s: *MemStub) Commands {
        return .{ .stub = s };
    }
    fn waitIdle(_: *MemStub) !void {}
};

test "a growth that fails after moving some pairs copies them back: the old ring's rows byte-identical, no leak" {
    // 3 pairs of 2 heads, rows of 4 bytes, ring 4 -> 8, 3 rows in use: old buffers 32 bytes, new 64
    var stub: MemStub = .{ .limit = 1 << 20 };
    var bufs: [6]MemStub.Buffer = undefined;
    for (&bufs, 0..) |*b, i| {
        b.* = try stub.allocDeviceBuffer(32);
        for (stub.bufs[b.id], 0..) |*x, j| x.* = @intCast((i * 32 + j) % 251);
    }
    var before: [6][32]u8 = undefined;
    for (bufs, 0..) |b, i| @memcpy(&before[i], stub.bufs[b.id]);
    stub.limit = stub.live + 192; // pairs 0 and 1 move (peak +192), pair 2's second buffer cannot
    var lost = true;
    try std.testing.expectError(error.AllocFailed, grow(&stub, &bufs, 2, 16, 32, 12, 32, 64, &lost));
    try std.testing.expect(!lost);
    try std.testing.expectEqual(@as(u64, 6 * 32), stub.live); // every pair back at the old size, nothing leaked
    for (bufs, 0..) |b, i| {
        try std.testing.expectEqual(@as(usize, 32), stub.bufs[b.id].len);
        for (0..2) |h| try std.testing.expectEqualSlices(u8, before[i][h * 16 ..][0..12], stub.bufs[b.id][h * 16 ..][0..12]);
    }
    for (bufs) |b| stub.freeBuffer(b);
}

test "a growth whose copy back cannot allocate either says the KV is lost, and leaks nothing" {
    var stub: MemStub = .{ .limit = 1 << 20 };
    var bufs: [6]MemStub.Buffer = undefined;
    for (&bufs) |*b| b.* = try stub.allocDeviceBuffer(32);
    stub.allow = 3; // pair 0 moves, pair 1's second buffer fails, and so does every copy-back allocation
    var lost = false;
    try std.testing.expectError(error.AllocFailed, grow(&stub, &bufs, 2, 16, 32, 12, 32, 64, &lost));
    try std.testing.expect(lost);
    var held: u64 = 0;
    for (bufs) |b| held += stub.bufs[b.id].len;
    try std.testing.expectEqual(held, stub.live); // what the pairs hold is all that is allocated
    for (bufs) |b| stub.freeBuffer(b);
}

test "the growth pre-check's peak is the measured one: every new pair, one old pair still held" {
    const old = ring_bytes(32768);
    const new = ring_bytes(65536);
    try std.testing.expectEqual(@as(u64, 16 * new + 2 * old - 16 * old), peakExtra(8, old, new));
}
