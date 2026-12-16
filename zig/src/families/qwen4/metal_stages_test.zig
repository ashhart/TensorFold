//! Staging reuse against a modeled queue: a blit reads its stage only when its command buffer completes.
const std = @import("std");
const stages = @import("metal_stages.zig");
const t = std.testing;

const Fake = struct {
    const State = struct {
        a: std.mem.Allocator,
        live: usize = 0,
        releases: usize = 0,
        retains: isize = 0,
        status: [2048]u8 = @splat(0),
        /// A released buffer's bytes stay readable, as a command buffer keeps its blit's source alive.
        keep_released: bool = false,
    };
    pub const ResourceOptions = struct {
        pub const shared: u32 = 0;
    };
    pub const Buffer = struct {
        st: *State,
        bytes: []u8,
        pub fn deviceId(_: Buffer) usize {
            return 1;
        }
        pub fn contents(b: Buffer) [*]u8 {
            return b.bytes.ptr;
        }
        pub fn length(b: Buffer) usize {
            return b.bytes.len;
        }
        pub fn deinit(b: Buffer) void {
            b.st.releases += 1;
            b.st.live -= 1;
            if (!b.st.keep_released) b.st.a.free(b.bytes);
        }
    };
    pub const Device = struct {
        st: *State,
        id: usize = 1,
        pub fn buffer(d: Device, n: usize, _: u32) !Buffer {
            const bytes = try d.st.a.alloc(u8, n);
            @memset(bytes, 0xee); // not zeroed, so take() must clear what it hands out
            d.st.live += 1;
            return .{ .st = d.st, .bytes = bytes };
        }
    };
    pub const objc = struct {
        pub const Id = usize;
        pub fn msg(comptime T: type, id: Id, _: anytype, _: anytype) T {
            return id;
        }
        pub const Pool = struct {
            pub fn push() Pool {
                unreachable;
            }
            pub fn pop(_: Pool) void {}
        };
    };
    pub const Queue = struct {
        id: usize = 1,
        pub fn commandBuffer(_: Queue) Queue {
            unreachable;
        }
        pub fn blit(_: Queue) Queue {
            unreachable;
        }
        pub fn copy(_: Queue, _: Buffer, _: usize, _: Buffer, _: usize, _: usize) void {
            unreachable;
        }
        pub fn end(_: Queue) void {}
        pub fn commit(_: Queue) void {}
    };
    pub const CommandSession = struct {
        queue: Queue = .{},
        reader: CommandBuffer,
        fail_copy: bool = false,
        copies: usize = 0,
        pub fn copy(s: *CommandSession, _: Buffer, _: usize, _: Buffer, _: usize, _: usize) !void {
            s.copies += 1;
            if (s.fail_copy) return error.CopyFailed;
        }
        pub fn lastBuffer(s: *CommandSession) ?CommandBuffer {
            return s.reader;
        }
    };
    pub const CommandBuffer = struct {
        st: *State,
        id: usize,
        pub fn status(c: CommandBuffer) enum { not_enqueued, committed, completed, @"error" } {
            return @fromBackingInt(@intCast(c.st.status[c.id]));
        }
        pub fn retain(c: CommandBuffer) CommandBuffer {
            c.st.retains += 1;
            return c;
        }
        pub fn release(c: CommandBuffer) void {
            c.st.retains -= 1;
        }
    };
};
const S = stages.Stages(Fake);

test "Qwen4 Metal stages: failed uploads release once and a later patch failure preserves the blit" {
    const G = struct {
        pub const Storage = @import("metal_storage.zig").Backend(Fake);
    };
    const Weights = struct {
        input: struct { buffer: ?Fake.Buffer = null } = .{},
        pub fn lookupEmbedBatch(_: @This(), _: void, tokens: []const u32, _: usize, _: usize, rows: []u16, _: void) !void {
            if (tokens[0] != 0) return error.LookupFailed;
            @memset(rows, 0x1234);
        }
    };
    const Patch = struct { src: Fake.Buffer, src_row: usize, dst_row: usize, count: usize };
    const fill = @import("gpu_embed.zig").fill;
    var st: Fake.State = .{ .a = t.allocator };
    var session: Fake.CommandSession = .{ .reader = .{ .st = &st, .id = 1 } };
    var storage: G.Storage = .{ .device = .{ .st = &st }, .queue = .{}, .commands = &session };
    {
        const dst = .{ .buffer = try storage.allocate(8), .offset = @as(usize, 0) };
        defer storage.release(dst.buffer);
        defer storage.deinit();
        const patch = [_]Patch{.{ .src = dst.buffer, .src_row = 0, .dst_row = 1, .count = 1 }};
        var o = .{
            .model = .{ .weights = Weights{}, .embedding = {}, .c = .{ .vocab = 2 } },
            .scratch = .{ .backend = &storage },
            .problem = {},
            .embed_patches = @as([]const Patch, patch[0..0]),
        };
        try t.expectError(error.LookupFailed, fill(G, &o, &.{1}, 2, 2, dst));
        try t.expectEqual(0, session.copies);
        try t.expectEqual(1, st.releases);
        session.fail_copy = true;
        try t.expectError(error.CopyFailed, fill(G, &o, &.{0}, 2, 2, dst));
        try t.expectEqual(2, st.releases);
        try t.expectError(error.CopyFailed, storage.write(dst.buffer, 0, "abc"));
        try t.expectEqual(3, st.releases);
        try t.expectEqual(1, st.live);
        try t.expectEqual(0, storage.stages.held());
        try t.expectEqual(0, st.retains);

        session.fail_copy = false;
        try fill(G, &o, &.{0}, 2, 2, dst);
        try t.expectEqual(1, storage.stages.waiting_n);
        try t.expectEqual(3, st.releases);
        // The embedding blit succeeded before the out-of-range patch was rejected.
        o.embed_patches = &patch;
        try t.expectError(error.Qwen4StateRange, fill(G, &o, &.{0}, 2, 2, dst));
        try t.expectEqual(4, session.copies);
        try t.expectEqual(3, st.releases);
        try t.expectEqual(2, storage.stages.waiting_n);
        try t.expectEqual(2, st.retains);
        for (storage.stages.waiting[0..2]) |w| {
            for (std.mem.bytesAsSlice(u16, w.buffer.bytes[0..8])) |v| try t.expectEqual(0x1234, v);
        }
        st.status[1] = 2;
    }
    try t.expectEqual(6, st.releases);
    try t.expectEqual(0, st.retains);
    try t.expectEqual(0, st.live);
}

test "Qwen4 Metal stages: a stage is handed out again only after its reader completed or failed" {
    var st: Fake.State = .{ .a = t.allocator };
    const dev: Fake.Device = .{ .st = &st };
    var s: S = .{};
    defer s.deinit();
    const first = try s.take(dev, 100);
    for (first.bytes[0..100]) |b| try t.expectEqual(@as(u8, 0), b);
    @memset(first.bytes[0..100], 7);
    s.put(first, .{ .st = &st, .id = 1 });
    for ([_]u8{ 0, 1 }) |busy| { // not enqueued (still encoding), then committed
        st.status[1] = busy;
        const other = try s.take(dev, 100);
        try t.expect(other.bytes.ptr != first.bytes.ptr);
        s.put(other, null);
    }
    st.status[1] = 2;
    const a1 = try s.take(dev, 100);
    const a2 = try s.take(dev, 100);
    try t.expect(a1.bytes.ptr == first.bytes.ptr or a2.bytes.ptr == first.bytes.ptr);
    try t.expectEqual(@as(u64, 2), s.made);
    for (a1.bytes[0..100]) |b| try t.expectEqual(@as(u8, 0), b);
    for (a2.bytes[0..100]) |b| try t.expectEqual(@as(u8, 0), b);
    s.put(a1, .{ .st = &st, .id = 2 });
    s.put(a2, null);
    st.status[2] = 3; // a failed buffer runs nothing more
    s.put(try s.take(dev, 1), null);
    try t.expectEqual(@as(usize, 0), s.waiting_n);
    try t.expectEqual(@as(usize, 2), s.free_n);
    try t.expectEqual(@as(isize, 0), st.retains);
}

test "Qwen4 Metal stages: prompt-sized stages are not held, and holding is capped" {
    var st: Fake.State = .{ .a = t.allocator };
    const dev: Fake.Device = .{ .st = &st };
    var s: S = .{};
    const big = try s.take(dev, stages.most_bytes + 1);
    try t.expectEqual(stages.most_bytes + 1, big.length());
    s.put(big, .{ .st = &st, .id = 1 });
    try t.expectEqual(@as(usize, 0), st.live);
    try t.expectEqual(@as(isize, 0), st.retains);
    // a reader that never commits: the oldest waiting stage is released, the count stays bounded
    for (0..stages.most_held + 9) |_| s.put(try s.take(dev, 64), .{ .st = &st, .id = 5 });
    try t.expectEqual(stages.most_held, s.waiting_n);
    try t.expectEqual(stages.most_held, st.live);
    try t.expectEqual(@as(isize, stages.most_held), st.retains);
    s.deinit();
    try t.expectEqual(@as(usize, 0), st.live);
    try t.expectEqual(@as(isize, 0), st.retains);
}

fn expectBounded(s: *const S, st: *const Fake.State) !void {
    try t.expect(s.held() <= stages.most_held);
    try t.expect(s.heldBytes() <= stages.most_held * stages.most_bytes);
    try t.expectEqual(s.held(), st.live);
    try t.expectEqual(@as(isize, @intCast(s.waiting_n)), st.retains);
}

test "Qwen4 Metal stages: one cap covers free and waiting stages, and free stages are released first" {
    var st: Fake.State = .{ .a = t.allocator };
    const dev: Fake.Device = .{ .st = &st };
    var s: S = .{};
    defer s.deinit();
    const half = stages.most_bytes / 2;
    for (0..stages.most_held) |_| {
        s.put(try s.take(dev, half), .{ .st = &st, .id = 1 });
        try expectBounded(&s, &st);
    }
    try t.expectEqual(stages.most_held, s.waiting_n);
    st.status[1] = 2;
    // each 1 MiB upload finds no free stage that fits; its waiting stage displaces a free 512 KiB one, never a reader
    for (0..stages.most_held) |i| {
        const b = try s.take(dev, stages.most_bytes);
        try t.expectEqual(stages.most_held - i, s.free_n);
        s.put(b, .{ .st = &st, .id = 2 });
        try expectBounded(&s, &st);
        try t.expectEqual(i + 1, s.waiting_n);
        try t.expectEqual(stages.most_held - i - 1, s.free_n);
    }
    try t.expectEqual(stages.most_held * stages.most_bytes, s.heldBytes());
    try t.expectEqual(@as(u64, 2 * stages.most_held), s.made);
    // a reader-less stage at the cap is released at once; the waiting ones are still owned and not handed out
    const extra = try s.take(dev, 64);
    try t.expectEqual(@as(u64, 2 * stages.most_held + 1), s.made);
    s.put(extra, null);
    try expectBounded(&s, &st);
    try t.expectEqual(@as(usize, 0), s.free_n);
    // once their reader completes, the 1 MiB stages are reused, not made again
    st.status[2] = 2;
    const again = try s.take(dev, stages.most_bytes);
    try t.expectEqual(@as(u64, 2 * stages.most_held + 1), s.made);
    try t.expectEqual(stages.most_held - 1, s.free_n);
    s.put(again, null);
    try expectBounded(&s, &st);
}

test "Qwen4 Metal stages: under any completion order every blit copies the bytes written for its upload" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var st: Fake.State = .{ .a = arena.allocator(), .keep_released = true };
    const dev: Fake.Device = .{ .st = &st };
    var s: S = .{};
    var rng = std.Random.DefaultPrng.init(0x5ea9e);
    const r = rng.random();
    const Blit = struct { from: Fake.Buffer, n: usize, cb: usize, seed: u8 };
    var queued: [4096]Blit = undefined;
    var queued_n: usize = 0;
    var open: usize = 1;
    var checked: usize = 0;
    for (0..4000) |step| {
        // one upload: write a pattern into a stage and encode its blit into the open buffer
        const n = 1 + r.uintLessThan(usize, if (r.boolean()) 600 else 9000);
        const b = try s.take(dev, n);
        for (b.bytes[0..n]) |byte| try t.expectEqual(@as(u8, 0), byte);
        const seed: u8 = @truncate(step);
        for (b.bytes[0..n], 0..) |*byte, i| byte.* = seed +% @as(u8, @truncate(i *% 31));
        s.put(b, .{ .st = &st, .id = open });
        queued[queued_n] = .{ .from = b, .n = n, .cb = open, .seed = seed };
        queued_n += 1;
        if (r.uintLessThan(u8, 4) == 0 and open < st.status.len - 1) {
            st.status[open] = 1; // commit; a fresh buffer opens
            open += 1;
        }
        // the GPU finishes some committed buffers, newest or oldest first; their blits read their stages now
        if (r.boolean()) for (1..open) |cb| {
            if (st.status[cb] != 1 or r.boolean()) continue;
            var i: usize = 0;
            while (i < queued_n) {
                const q = queued[i];
                if (q.cb != cb) {
                    i += 1;
                    continue;
                }
                for (q.from.bytes[0..q.n], 0..) |byte, j| try t.expectEqual(q.seed +% @as(u8, @truncate(j *% 31)), byte);
                checked += 1;
                queued[i] = queued[queued_n - 1];
                queued_n -= 1;
            }
            st.status[cb] = if (r.uintLessThan(u8, 16) == 0) 3 else 2;
        };
    }
    try t.expect(checked > 2000);
    try t.expect(s.reused > 2000);
    s.deinit();
    try t.expectEqual(@as(usize, 0), st.live);
    try t.expectEqual(@as(isize, 0), st.retains);
}
