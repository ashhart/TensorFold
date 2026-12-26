//! Double-buffered async n-gram gather and H2D upload pipeline: overlaps host reads with GPU prefill compute.
const std = @import("std");
const hip = @import("hip");
const ngram = @import("ngram.zig");
const tables_mod = @import("tables.zig");

/// Identifies a prefetched prompt chunk by stream, position, length, and a 64-bit Wyhash over history and tokens.
pub const Key = struct {
    stream_id: u32 = 0,
    pos: usize = 0,
    rows: usize = 0,
    digest: u64 = 0,

    pub fn of(stream_id: u32, pos: usize, history: [ngram.context]i64, tokens: []const u32) Key {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.sliceAsBytes(&history));
        h.update(std.mem.sliceAsBytes(tokens));
        return .{ .stream_id = stream_id, .pos = pos, .rows = tokens.len, .digest = h.final() };
    }
};

/// A chunk's n-gram row slices on the device once H2D ordering is queued on the compute stream.
pub const View = struct {
    slot: usize,
    local: u64,
    words: u64,
    scales: u64,
    biases: u64,
};

/// Byte layout of `rows` tokens' packed words, scales and biases inside a slot buffer.
pub const Layout = struct {
    words: usize,
    scales: usize,
    biases: usize,
    total: usize,

    pub fn of(rows: usize, wb: usize, sb: usize, bb: usize) Layout {
        const n16 = rows * ngram.heads;
        const w_len = n16 * wb;
        const s_off = std.mem.alignForward(usize, w_len, 16);
        const s_len = n16 * sb;
        const b_off = std.mem.alignForward(usize, s_off + s_len, 16);
        const b_len = n16 * bb;
        const total = std.mem.alignForward(usize, b_off + b_len, 16);
        return .{ .words = 0, .scales = s_off, .biases = b_off, .total = total };
    }
};

const Slot = struct {
    host_buf: hip.HostBuffer = undefined,
    dev_buf: hip.DeviceBuffer = undefined,
    copied: hip.Event = undefined,
    consumed: hip.Event = undefined,
    tokens: []u32 = &.{},
    hashed: [][ngram.heads]u32 = &.{},
    history: [ngram.context]i64 = @splat(0),
    key: Key = .{},
    layout: Layout = .{ .words = 0, .scales = 0, .biases = 0, .total = 0 },
    valid: bool = false,
    uploaded: bool = false,
    consumed_recorded: bool = false,
    err: ?anyerror = null,
};

/// Two pinned host + device PLE staging slots fed by one parked coordinator thread (which fans out over Tables' pool).
pub const Pipe = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const hip.Runtime,
    tables: *tables_mod.Tables,
    copy_stream: hip.Stream,
    local_dev: hip.DeviceBuffer,
    max_rows: usize,
    slots: [2]Slot = .{ .{}, .{} },
    next_slot: usize = 0,
    active_slot: usize = 0,
    in_flight: bool = false,
    thread: ?std.Thread = null,
    go: std.atomic.Value(u32) = .init(0),
    done: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const hip.Runtime,
        t: *tables_mod.Tables,
        max_rows: usize,
    ) !*Pipe {
        const cap_rows = @max(@as(usize, 1), max_rows);
        const lay = Layout.of(cap_rows, t.wordBytes(), t.tableBytes(), t.tableBytes());
        const p = try gpa.create(Pipe);
        errdefer gpa.destroy(p);

        var copy_stream = try hip.Stream.init(d);
        errdefer copy_stream.deinit();

        const n16 = cap_rows * ngram.heads;
        const local_host = try gpa.alloc(i32, n16);
        defer gpa.free(local_host);
        for (local_host, 0..) |*x, i| x.* = @intCast(i);
        var local_dev = try hip.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(local_host));
        errdefer local_dev.free();

        p.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .tables = t,
            .copy_stream = copy_stream,
            .local_dev = local_dev,
            .max_rows = cap_rows,
        };
        var made: usize = 0;
        errdefer for (p.slots[0..made]) |*s| freeSlot(gpa, s);
        for (&p.slots) |*s| {
            s.host_buf = try hip.HostBuffer.alloc(d, @max(@as(usize, 16), lay.total));
            errdefer s.host_buf.free();
            s.dev_buf = try hip.DeviceBuffer.alloc(d, @max(@as(usize, 16), lay.total));
            errdefer s.dev_buf.free();
            s.copied = try hip.Event.init(d, false);
            errdefer s.copied.deinit();
            s.consumed = try hip.Event.init(d, false);
            errdefer s.consumed.deinit();
            s.tokens = try gpa.alloc(u32, cap_rows);
            errdefer gpa.free(s.tokens);
            s.hashed = try gpa.alloc([ngram.heads]u32, cap_rows);
            made += 1;
        }
        return p;
    }

    pub fn deinit(p: *Pipe) void {
        p.waitGather();
        if (p.thread) |th| {
            p.stopping.store(true, .release);
            _ = p.go.fetchAdd(1, .release);
            p.io.futexWake(u32, &p.go.raw, 1);
            th.join();
            p.thread = null;
        }
        p.copy_stream.synchronize() catch {};
        for (&p.slots) |*s| freeSlot(p.gpa, s);
        p.local_dev.free();
        p.copy_stream.deinit();
        p.gpa.destroy(p);
    }

    /// Starts an async host hash+gather for `tokens` into a free slot unless a matching one is already ready/in flight.
    pub fn prefetch(p: *Pipe, stream_id: u32, pos: usize, history: [ngram.context]i64, tokens: []const u32) !void {
        if (tokens.len == 0 or tokens.len > p.max_rows) return;
        const key = Key.of(stream_id, pos, history, tokens);
        if (p.find(key, history, tokens) != null) return;
        const slot = p.next_slot;
        p.next_slot ^= 1;
        try p.startSlot(slot, key, history, tokens);
    }

    /// Ensures `tokens`'s n-gram rows are gathered, uploads on `copy_stream`, and orders `compute_stream`.
    pub fn acquire(
        p: *Pipe,
        stream_id: u32,
        pos: usize,
        history: [ngram.context]i64,
        tokens: []const u32,
        compute_stream: hip.Stream,
    ) !View {
        if (tokens.len == 0 or tokens.len > p.max_rows) return error.Invalid;
        const key = Key.of(stream_id, pos, history, tokens);
        const slot = p.find(key, history, tokens) orelse blk: {
            const s_idx = p.next_slot;
            p.next_slot ^= 1;
            try p.startSlot(s_idx, key, history, tokens);
            break :blk s_idx;
        };
        if (p.in_flight and p.active_slot == slot) p.waitGather();
        const s = &p.slots[slot];
        if (s.err) |e| {
            s.valid = false;
            return e;
        }
        if (!s.uploaded) {
            if (s.consumed_recorded) {
                try p.copy_stream.wait(s.consumed);
                s.consumed_recorded = false;
            }
            if (s.layout.total > 0) {
                try hip.raw.upload(
                    s.dev_buf,
                    0,
                    s.host_buf.bytes[0..s.layout.total],
                    p.copy_stream.handle,
                );
            }
            try s.copied.record(p.copy_stream);
            s.uploaded = true;
        }
        try compute_stream.wait(s.copied);
        const base = @intFromPtr(s.dev_buf.ptr);
        return .{
            .slot = slot,
            .local = @intFromPtr(p.local_dev.ptr),
            .words = base + s.layout.words,
            .scales = base + s.layout.scales,
            .biases = base + s.layout.biases,
        };
    }

    /// Records that `compute_stream` has finished reading `slot`'s device buffer so `copy_stream` may reuse it later.
    pub fn markConsumed(p: *Pipe, slot: usize, compute_stream: hip.Stream) !void {
        const s = &p.slots[slot];
        try s.consumed.record(compute_stream);
        s.consumed_recorded = true;
    }

    /// Drops any prefetched slots after waiting for an active gather (e.g., before synchronous decode or release).
    pub fn invalidate(p: *Pipe) void {
        p.waitGather();
        for (&p.slots) |*s| s.valid = false;
    }

    fn find(p: *const Pipe, key: Key, history: [ngram.context]i64, tokens: []const u32) ?usize {
        for (&p.slots, 0..) |*s, i| if (s.valid and std.meta.eql(s.key, key) and
            std.mem.eql(i64, &s.history, &history) and std.mem.eql(u32, s.tokens[0..s.key.rows], tokens)) return i;
        return null;
    }

    fn startSlot(p: *Pipe, slot: usize, key: Key, history: [ngram.context]i64, tokens: []const u32) !void {
        p.waitGather();
        const s = &p.slots[slot];
        if (s.uploaded) {
            try s.copied.synchronize();
            s.uploaded = false;
        }
        @memcpy(s.tokens[0..tokens.len], tokens);
        s.history = history;
        s.key = key;
        s.layout = Layout.of(tokens.len, p.tables.wordBytes(), p.tables.tableBytes(), p.tables.tableBytes());
        s.err = null;
        s.valid = true;
        p.active_slot = slot;
        if (p.thread == null) {
            p.thread = std.Thread.spawn(.{}, workerMain, .{p}) catch null;
        }
        if (p.thread != null) {
            p.in_flight = true;
            _ = p.go.fetchAdd(1, .release);
            p.io.futexWake(u32, &p.go.raw, 1);
        } else {
            p.runSlot(slot);
        }
    }

    fn waitGather(p: *Pipe) void {
        if (!p.in_flight) return;
        const target = p.go.load(.acquire);
        while (true) {
            const d = p.done.load(.acquire);
            if (d == target) break;
            p.io.futexWaitUncancelable(u32, &p.done.raw, d);
        }
        p.in_flight = false;
    }

    fn workerMain(p: *Pipe) void {
        var seen: u32 = 0;
        while (true) {
            const now = p.go.load(.acquire);
            if (now == seen) {
                p.io.futexWaitUncancelable(u32, &p.go.raw, seen);
                continue;
            }
            seen = now;
            if (p.stopping.load(.acquire)) return;
            p.runSlot(p.active_slot);
            p.done.store(seen, .release);
            p.io.futexWake(u32, &p.done.raw, 1);
        }
    }

    fn runSlot(p: *Pipe, slot: usize) void {
        const s = &p.slots[slot];
        const rows = s.key.rows;
        const n16 = rows * ngram.heads;
        p.tables.hasher.ids(s.history, s.tokens[0..rows], s.hashed[0..rows]);
        const flat: []const u32 = @as([*]const u32, @ptrCast(s.hashed.ptr))[0..n16];
        const wb = p.tables.wordBytes();
        const sb = p.tables.tableBytes();
        const bytes = s.host_buf.bytes;
        p.tables.gather(
            flat,
            bytes[s.layout.words..][0 .. n16 * wb],
            bytes[s.layout.scales..][0 .. n16 * sb],
            bytes[s.layout.biases..][0 .. n16 * sb],
        ) catch |err| {
            s.err = err;
        };
    }
};

fn freeSlot(gpa: std.mem.Allocator, s: *Slot) void {
    gpa.free(s.hashed);
    gpa.free(s.tokens);
    s.consumed.deinit();
    s.copied.deinit();
    s.dev_buf.free();
    s.host_buf.free();
}

test "PLE pipe layout aligns words, scales and biases to 16 bytes" {
    const l = Layout.of(1024, 64, 4, 4);
    try std.testing.expectEqual(@as(usize, 0), l.words);
    try std.testing.expectEqual(@as(usize, 1024 * 16 * 64), l.scales);
    try std.testing.expectEqual(@as(usize, 1024 * 16 * 68), l.biases);
    try std.testing.expectEqual(@as(usize, 1024 * 16 * 72), l.total);
    try std.testing.expectEqual(@as(usize, 0), l.scales % 16);
    try std.testing.expectEqual(@as(usize, 0), l.biases % 16);
    try std.testing.expectEqual(@as(usize, 0), l.total % 16);
    const h0: [ngram.context]i64 = @splat(0);
    var h1 = h0;
    h1[0] = 7;
    const k1 = Key.of(0, 0, h0, &.{ 1, 2, 3 });
    const k2 = Key.of(0, 0, h0, &.{ 1, 9, 3 });
    const k3 = Key.of(0, 0, h1, &.{ 1, 2, 3 });
    try std.testing.expect(!std.meta.eql(k1, k2));
    try std.testing.expect(!std.meta.eql(k1, k3));
}
