//! Muse-Glimmer NVFP4 at --tp 2: rank 0 broadcasts each forward and snapshot step on NCCL; rank 1 replays it.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");

const DeviceBuffer = cuda.DeviceBuffer;

/// The --tp worlds this family serves.
pub const worlds = [_]u32{ 1, 2 };

pub const Op = enum(u32) { stop = 1, forward, snap_save, snap_restore, idle };

/// One step's header: the op and its numbers; `payload` bytes follow (chains, their ids, dropped snapshots).
pub const Header = extern struct {
    op: u32,
    prompt: u32 = 0,
    emit_from: u32 = 0,
    emit_count: u32 = 0,
    chains: u32 = 0,
    rows: u32 = 0,
    slot: u32 = 0,
    at: u32 = 0,
    id: u64 = 0,
    drops: u32 = 0,
    payload: u32 = 0,
    write_taps: u32 = 0,
    kv_only: u32 = 0,
    tap_mask: u64 = 0,
};

/// A chain on the wire: its KV slot, start position and token count (its ids follow every chain, in order).
pub const ChainWire = extern struct { slot: u32, len: u32, p0: u64 };

/// The bytes of the first broadcast; a step's longer payload follows in a second one.
pub const frame_bytes: usize = 8192;
/// The longest payload: a full prompt chunk's ids, a round's chains and every dropped snapshot id.
pub const max_payload: usize = 1 << 20;
/// How long rank 0 waits for the others to take its stop step before it ends without them (a rank is gone).
pub const stop_ms: usize = 3000;

/// Rank 0's steps to the others on NCCL, on the engine's stream; rank 0 also queues its dropped snapshots here.
pub const Link = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    group: *cuda.tp_group.Group,
    s: cuda.Stream,
    waiter: cuda.host_wait.Waiter = .{},
    dev: DeviceBuffer,
    host: []align(8) u8,
    next_id: u64 = 1,
    mutex: std.atomic.Mutex = .unlocked,
    dropped: std.ArrayList(u64) = .empty,
    asleep: bool = true, // rank 0: the others wait on their lines (tp_watch.sleep) until its next step

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, group: *cuda.tp_group.Group, s: cuda.Stream) !Link {
        var dev = try DeviceBuffer.alloc(d, frame_bytes + max_payload);
        errdefer dev.free();
        const host = try gpa.alignedAlloc(u8, .@"8", frame_bytes + max_payload);
        return .{ .gpa = gpa, .io = io, .d = d, .group = group, .s = s, .dev = dev, .host = host };
    }

    pub fn deinit(l: *Link) void {
        l.waiter.deinit();
        l.dropped.deinit(l.gpa);
        l.gpa.free(l.host);
        l.dev.free();
        l.* = undefined;
    }

    fn lock(l: *Link) void {
        while (!l.mutex.tryLock()) std.Thread.yield() catch {};
    }

    pub fn rank(l: *const Link) usize {
        return l.group.rank;
    }

    pub fn world(l: *const Link) usize {
        return l.group.world;
    }

    fn broadcast(l: *Link, at: usize, bytes: usize) !void {
        const g = l.group;
        try g.lib.check(g.lib.api.ncclBroadcast(l.dev.ptr + at, l.dev.ptr + at, bytes, .u8, 0, g.comm, l.s.handle), "ncclBroadcast");
    }

    /// Every rank's `width` bytes of each row, side by side in rank order in `out`, by way of `block`.
    pub fn join(l: *Link, mine: u64, block: u64, out: u64, width: usize, rows: usize) !void {
        if (rows == 0) return;
        const w = l.world();
        if (rows == 1) return l.group.allGather(l.s, mine, out, width);
        try l.group.allGather(l.s, mine, block, rows * width);
        for (0..w) |r| {
            const c: cuda.abi.Memcpy2D = .{ .src = block + r * rows * width, .src_pitch = width, .dst = out + r * width, .dst_pitch = w * width, .width = width, .height = rows };
            try l.d.check(l.d.api.cuMemcpy2DAsync_v2(&c, l.s.handle), "cuMemcpy2DAsync");
        }
    }

    /// Rank 0: `h` and `parts` (with snapshots dropped since the last step) to the other ranks, in step order.
    fn send(l: *Link, h0: Header, parts: []const []const u8) !void {
        var at: usize = @sizeOf(Header);
        for (parts) |p| at += p.len;
        if (at > frame_bytes + max_payload) return error.TpStepTooLarge;
        if (l.asleep) { // every op, stop and snapshot steps too, wakes the others first: their NCCL wait follows
            cuda.tp_watch.wake();
            l.asleep = false;
        }
        l.put(h0, parts, at) catch |err| {
            cuda.tp_watch.fatal(@errorName(err)); // a step half sent strands the others: every rank stops
            return err;
        };
    }

    fn put(l: *Link, h0: Header, parts: []const []const u8, at: usize) !void {
        try l.waiter.synchronize(l.s); // the frame's last broadcast has read it
        var off: usize = @sizeOf(Header);
        for (parts) |p| {
            @memcpy(l.host[off..][0..p.len], p);
            off += p.len;
        }
        l.lock();
        const drops = @min(l.dropped.items.len, (frame_bytes + max_payload - at) / 8);
        @memcpy(l.host[at..][0 .. drops * 8], std.mem.sliceAsBytes(l.dropped.items[0..drops]));
        l.dropped.replaceRangeAssumeCapacity(0, drops, &.{});
        l.mutex.unlock();
        var h = h0;
        const total = at + drops * 8;
        h.drops = @intCast(drops);
        h.payload = @intCast(total - @sizeOf(Header));
        @memcpy(l.host[0..@sizeOf(Header)], std.mem.asBytes(&h));
        try l.dev.upload(0, l.host[0..total]);
        try l.broadcast(0, frame_bytes);
        if (total > frame_bytes) try l.broadcast(frame_bytes, total - frame_bytes);
    }

    /// Another rank: rank 0's next step, its payload valid until the next receive.
    pub fn receive(l: *Link) !struct { h: Header, payload: []align(8) const u8 } {
        try l.broadcast(0, frame_bytes);
        try l.waiter.synchronize(l.s);
        try l.dev.download(0, l.host[0..frame_bytes]);
        var h: Header = undefined;
        @memcpy(std.mem.asBytes(&h), l.host[0..@sizeOf(Header)]);
        const total = @sizeOf(Header) + @as(usize, h.payload);
        if (total > frame_bytes + max_payload or @as(usize, h.drops) * 8 > h.payload) return error.TpBadStep;
        if (total > frame_bytes) {
            try l.broadcast(frame_bytes, total - frame_bytes);
            try l.waiter.synchronize(l.s);
            try l.dev.download(frame_bytes, l.host[frame_bytes..total]);
        }
        return .{ .h = h, .payload = @alignCast(l.host[@sizeOf(Header)..total]) };
    }

    /// Rank 0, before its forward: the chains, their ids and the pass's kind and emitted rows.
    pub fn forward(l: *Link, chains: anytype, emit_from: usize, emit_count: usize, prompt: bool, write_taps: bool, kv_only: bool, tap_mask: u64) !void {
        if (l.rank() != 0) return;
        var wire: [max_chains]ChainWire = undefined;
        if (chains.len > max_chains) return error.TpStepTooLarge;
        var rows: usize = 0;
        for (chains, wire[0..chains.len]) |c, *w| {
            w.* = .{ .slot = @intCast(c.slot), .len = @intCast(c.tokens.len), .p0 = c.p0 };
            rows += c.tokens.len;
        }
        var parts: [1 + max_chains][]const u8 = undefined;
        parts[0] = std.mem.sliceAsBytes(wire[0..chains.len]);
        for (chains, 0..) |c, i| parts[1 + i] = std.mem.sliceAsBytes(c.tokens);
        const h: Header = .{
            .op = @backingInt(Op.forward),
            .prompt = @intFromBool(prompt),
            .emit_from = @intCast(emit_from),
            .emit_count = @intCast(emit_count),
            .chains = @intCast(chains.len),
            .rows = @intCast(rows),
            .write_taps = @intFromBool(write_taps),
            .kv_only = @intFromBool(kv_only),
            .tap_mask = tap_mask,
        };
        try l.send(h, parts[0 .. 1 + chains.len]);
    }

    /// Rank 0, after it saved `slot` at `at`: the others save their shard under the returned id.
    pub fn saved(l: *Link, slot: usize, at: u32) !u64 {
        const id = l.next_id;
        l.next_id += 1;
        try l.send(.{ .op = @backingInt(Op.snap_save), .slot = @intCast(slot), .at = at, .id = id }, &.{});
        return id;
    }

    /// Rank 0, as it restores snapshot `id` into `slot`: the others restore their shard of it.
    pub fn restored(l: *Link, slot: usize, id: u64) !void {
        try l.send(.{ .op = @backingInt(Op.snap_restore), .slot = @intCast(slot), .id = id }, &.{});
    }

    /// Rank 0 dropped snapshot `id` (from any thread): its shards go with the next step.
    pub fn drop(l: *Link, id: u64) void {
        l.lock();
        defer l.mutex.unlock();
        l.dropped.append(l.gpa, id) catch {}; // a shard kept past its drop only costs the other ranks host memory
    }

    /// Rank 0 has no stream left: the others sleep on their lines until its next step wakes them.
    pub fn idle(l: *Link) void {
        if (l.rank() != 0 or l.asleep) return;
        l.send(.{ .op = @backingInt(Op.idle) }, &.{}) catch return; // send already stopped every rank
        l.asleep = true;
    }

    /// Rank 0 ends: the others leave their loops; if one does not take the stop within stop_ms, the process ends here.
    pub fn stop(l: *Link) !void {
        try l.send(.{ .op = @backingInt(Op.stop) }, &.{});
        try l.ack();
        if (l.settled()) return;
        std.log.err("--tp: a rank did not take rank 0's stop step within {d} ms: rank 0 ends without it", .{stop_ms});
        cuda.tp_watch.stop(); // captured graphs hold the communicator: its abort would wait on them for good
    }

    /// Every rank's byte after the stop step: once it completes, each rank took the step and nothing is in flight.
    pub fn ack(l: *Link) !void {
        const g = l.group;
        try g.allGather(l.s, l.dev.ptr + frame_bytes + g.rank, l.dev.ptr + frame_bytes, 1);
    }

    /// Whether the engine's stream drains within stop_ms (a step a gone rank never joins keeps it busy).
    fn settled(l: *Link) bool {
        for (0..stop_ms) |_| {
            if (l.s.done() catch return false) return true;
            std.Io.sleep(l.io, .fromMilliseconds(1), .awake) catch {};
        }
        return false;
    }
};

/// The streams every rank serves: the fewest any rank fits or asks for; a --parallel past that is refused.
pub fn served(asked: usize, fewest: u64, fixed: bool) !usize {
    if (fewest == 0) return if (fixed) error.ParallelPastMemory else error.NoStreamFits;
    if (fixed and fewest < asked) return error.ParallelPastMemory;
    return @intCast(@min(asked, fewest));
}

/// --vision at --tp is refused: rank 0 alone encodes images and places their rows; the other ranks would run text.
pub fn textOnly(world: u32, vision: bool) error{TpNeedsTextOnly}!void {
    if (world > 1 and vision) return error.TpNeedsTextOnly;
}

/// The most chains one forward carries (the backend's widest round).
pub const max_chains: usize = 128;

test "tp wire: header and chain layouts, and the step bound holds a full prompt chunk" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(Header));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(ChainWire));
    try std.testing.expect(@sizeOf(Header) + 1024 * 4 + max_chains * @sizeOf(ChainWire) <= frame_bytes);
}

test "muse_glimmer tp link put waits through host_wait.Waiter and propagates sync failure" {
    const Fake = struct {
        var syncs: usize = 0;
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            syncs += 1;
            return cuda.abi.error_not_ready;
        }
    };
    Fake.syncs = 0;
    var d: cuda.Driver = undefined;
    d.api.cuStreamSynchronize = Fake.sync;
    var l: Link = undefined;
    l.s = .{ .d = &d, .handle = null };
    l.waiter = .{};
    defer l.waiter.deinit();
    try std.testing.expectError(error.NotReady, l.put(.{ .op = @backingInt(Op.idle) }, &.{}, @sizeOf(Header)));
    try std.testing.expectEqual(@as(usize, 1), Fake.syncs);
}
