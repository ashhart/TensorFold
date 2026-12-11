//! EXL3 pipeline rows over the fabric packet windows. A failed transfer invalidates the current round.
const std = @import("std");
const fabric = @import("fabric");
const packet = fabric.packet;
const stage = @import("stage_range.zig");
const geometry = @import("handoff/geometry.zig");

pub const residual_words = 20480;
pub const premix_words = 4;
const residual_bytes = residual_words * 2;
const premix_bytes = premix_words * 4;
const base_bytes = 8 + residual_bytes + premix_bytes;
const tail_bytes = base_bytes + geometry.cuda_record_bytes + geometry.cuda_index_fp8_bytes;

fn Rows(comptime mutable: bool) type {
    return struct {
        tokens: if (mutable) []u32 else []const u32,
        residual: if (mutable) []u16 else []const u16,
        premix: if (mutable) []u32 else []const u32,
        pool: if (mutable) [][geometry.cuda_record_bytes]u8 else []const [geometry.cuda_record_bytes]u8 = &.{},
        keys: if (mutable) [][geometry.cuda_index_fp8_bytes]u8 else []const [geometry.cuda_index_fp8_bytes]u8 = &.{},

        fn count(x: @This(), first: u32, width: usize) !usize {
            const n = x.tokens.len;
            if (n == 0 or n > stage.max_window or first > stage.max_context or n > stage.max_context - first or
                x.residual.len != n * residual_words or x.premix.len != n * premix_words) return error.BadStageRows;
            const cache = if (width == tail_bytes) n else 0;
            if (x.pool.len != cache or x.keys.len != cache) return error.BadStageRows;
            return n;
        }
    };
}

pub const ReadRows = Rows(false);
pub const WriteRows = Rows(true);

fn rowBytes(from: u32, to: u32) !usize {
    if (from == 0 and to == 1) return base_bytes;
    if (from == 1 and to == 2) return tail_bytes;
    return error.BadStageRanks;
}

pub fn send(peer: *packet.Peer, round: u64, first: u32, rows: ReadRows, scratch: []u8) !void {
    const width = try rowBytes(peer.ep.rank(), peer.peer);
    const n = try rows.count(first, width);
    const capacity = @min(n, peer.layout.capacity / width);
    if (capacity == 0 or scratch.len < capacity * width) return error.StageWindowTooSmall;
    for (rows.tokens) |id| if (id >= 129280) return error.BadStageToken;
    var at: usize = 0;
    while (at < n) {
        const count = @min(capacity, n - at);
        const wire = scratch[0 .. count * width];
        for (0..count) |i| {
            const row = at + i;
            const dst = wire[i * width ..][0..width];
            std.mem.writeInt(u32, dst[0..4], first + @as(u32, @intCast(row)), .little);
            std.mem.writeInt(u32, dst[4..8], rows.tokens[row], .little);
            @memcpy(dst[8..][0..residual_bytes], std.mem.sliceAsBytes(rows.residual[row * residual_words ..][0..residual_words]));
            @memcpy(dst[8 + residual_bytes .. base_bytes], std.mem.sliceAsBytes(rows.premix[row * premix_words ..][0..premix_words]));
            if (width == tail_bytes) {
                @memcpy(dst[base_bytes..][0..geometry.cuda_record_bytes], &rows.pool[row]);
                @memcpy(dst[base_bytes + geometry.cuda_record_bytes ..], &rows.keys[row]);
            }
        }
        try peer.send(.{ .kind = .boot_stage_state, .dtype = .u8, .source = peer.ep.rank(), .destination = peer.peer, .round = round, .rows = @intCast(count), .columns = @intCast(width) }, wire);
        at += count;
    }
}

pub fn receive(peer: *packet.Peer, round: u64, first: u32, rows: WriteRows) !void {
    const width = try rowBytes(peer.peer, peer.ep.rank());
    const n = try rows.count(first, width);
    const capacity = @min(n, peer.layout.capacity / width);
    if (capacity == 0) return error.StageWindowTooSmall;
    var at: usize = 0;
    while (at < n) {
        const count = @min(capacity, n - at);
        const got = try peer.receive(peer.timeout_ns);
        const f = got.frame;
        const result = if (f.kind != .boot_stage_state or f.dtype != .u8 or f.round != round or f.rows != count or
            f.columns != width or f.planes != 1)
            error.BadStageFrame
        else
            unpack(got.payload, width, first, at, count, rows);
        try peer.release();
        try result;
        at += count;
    }
}

fn unpack(payload: []const u8, width: usize, first: u32, at: usize, count: usize, rows: WriteRows) !void {
    for (0..count) |i| {
        const src = payload[i * width ..][0..width];
        if (std.mem.readInt(u32, src[0..4], .little) != first + at + i) return error.BadStagePosition;
        if (std.mem.readInt(u32, src[4..8], .little) >= 129280) return error.BadStageToken;
    }
    for (0..count) |i| {
        const row = at + i;
        const src = payload[i * width ..][0..width];
        rows.tokens[row] = std.mem.readInt(u32, src[4..8], .little);
        @memcpy(std.mem.sliceAsBytes(rows.residual[row * residual_words ..][0..residual_words]), src[8..][0..residual_bytes]);
        @memcpy(std.mem.sliceAsBytes(rows.premix[row * premix_words ..][0..premix_words]), src[8 + residual_bytes .. base_bytes]);
        if (width == tail_bytes) {
            @memcpy(&rows.pool[row], src[base_bytes..][0..geometry.cuda_record_bytes]);
            @memcpy(&rows.keys[row], src[base_bytes + geometry.cuda_record_bytes ..]);
        }
    }
}

test "EXL3 stage refuses a stale position before it installs any row of the frame" {
    var wire: [2 * base_bytes]u8 = @splat(0);
    std.mem.writeInt(u32, wire[0..4], 15, .little);
    std.mem.writeInt(u32, wire[base_bytes..][0..4], 14, .little);
    var ids = [_]u32{ 99, 100 };
    var streams: [2 * residual_words]u16 = undefined;
    var mix: [2 * premix_words]u32 = undefined;
    try std.testing.expectError(error.BadStagePosition, unpack(&wire, base_bytes, 15, 0, 2, .{
        .tokens = &ids,
        .residual = &streams,
        .premix = &mix,
    }));
    try std.testing.expectEqualSlices(u32, &.{ 99, 100 }, &ids);
}

test "EXL3 stage wire sends tail cache and activations over simulated fabric credits" {
    const a = std.testing.allocator;
    const layout = try packet.Layout.init(3, tail_bytes);
    const links: [9]fabric.rdma.LinkKind = .{ .local, .nccl, .cx5, .nccl, .local, .cx5, .cx5, .cx5, .local };
    const cluster = try fabric.fake.Cluster.init(a, 3, layout.total, .queued, &links);
    defer cluster.deinit();
    const Progress = struct {
        fn run(c: *fabric.fake.Cluster, done: *const std.atomic.Value(bool)) void {
            while (!done.load(.acquire)) if (!c.deliverOne()) {
                std.Thread.yield() catch {};
            };
        }
    };
    var done: std.atomic.Value(bool) = .init(false);
    const worker = try std.Thread.spawn(.{}, Progress.run, .{ cluster, &done });
    defer {
        done.store(true, .release);
        worker.join();
    }
    var spark = try packet.Peer.init(cluster.endpoint(1), 2, layout);
    var studio = try packet.Peer.init(cluster.endpoint(2), 1, layout);
    const n = 3;
    const residual = try a.alloc(u16, n * residual_words);
    defer a.free(residual);
    for (residual, 0..) |*word, i| word.* = @truncate(i * 31);
    const output = try a.alloc(u16, residual.len);
    defer a.free(output);
    const mix: [n * premix_words]u32 = @splat(0x7fc01234);
    const pool: [n][geometry.cuda_record_bytes]u8 = @splat(@splat(42));
    const keys: [n][geometry.cuda_index_fp8_bytes]u8 = @splat(@splat(65));
    const ids = [n]u32{ 12, 34, 56 };
    var got_pool: @TypeOf(pool) = undefined;
    var got_keys: @TypeOf(keys) = undefined;
    var got_ids: @TypeOf(ids) = undefined;
    var got_mix: @TypeOf(mix) = undefined;
    const scratch = try a.alloc(u8, tail_bytes);
    defer a.free(scratch);
    const Sender = struct {
        fn run(peer: *packet.Peer, src: ReadRows, wire: []u8, result: *anyerror!void) void {
            result.* = send(peer, 9, 15, src, wire);
        }
    };
    var sent: anyerror!void = {};
    const input: ReadRows = .{ .tokens = &ids, .residual = residual, .premix = &mix, .pool = &pool, .keys = &keys };
    const writer = try std.Thread.spawn(.{}, Sender.run, .{ &spark, input, scratch, &sent });
    const got = receive(&studio, 9, 15, .{ .tokens = &got_ids, .residual = output, .premix = &got_mix, .pool = &got_pool, .keys = &got_keys });
    writer.join();
    try sent;
    try got;
    try std.testing.expectEqualSlices(u16, residual, output);
    try std.testing.expectEqualSlices(u32, &mix, &got_mix);
    try std.testing.expectEqualSlices(u32, &ids, &got_ids);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&pool), std.mem.sliceAsBytes(&got_pool));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&keys), std.mem.sliceAsBytes(&got_keys));
}
