//! PLE row batches on the parked host workers: macOS serves aio_read with only kern.aiothreads (4) kernel threads.
const std = @import("std");
const reader = @import("../../core/fsr/reader.zig");
const host_pool = @import("host_pool.zig");

/// Most pool parts one batch uses.
pub const parts_max = 32;

/// A source whose batches wider than reader.width run as blocking positional reads on `pool`.
pub fn Parallel(comptime Source: type) type {
    return struct {
        source: Source,
        pool: *host_pool.Pool,

        pub fn fileSize(p: @This(), which: usize) !u64 {
            return p.source.fileSize(which);
        }

        pub fn readAt(p: @This(), which: usize, out: []u8, offset: u64) !usize {
            return p.source.readAt(which, out, offset);
        }

        pub fn readMany(p: @This(), requests: []const reader.Request, stats: *reader.Stats) !void {
            if (requests.len <= reader.width) return p.source.readMany(requests, stats);
            const n = @min(parts_max, requests.len);
            var job: Job = .{ .source = p.source, .requests = requests, .step = n };
            const failed = p.pool.run(n, .{ .ctx = &job, .run = Job.run });
            for (job.stats[0..n]) |s| {
                stats.calls += s.calls;
                stats.bytes += s.bytes;
            }
            return failed;
        }

        const Job = struct {
            source: Source,
            requests: []const reader.Request,
            step: usize,
            stats: [parts_max]reader.Stats = @splat(.{}),

            fn run(ctx: *const anyopaque, part: usize) anyerror!void {
                const j: *@This() = @ptrCast(@alignCast(@constCast(ctx)));
                var i = part;
                while (i < j.requests.len) : (i += j.step) try readAll(j.source, j.requests[i], &j.stats[part]);
            }
        };
    };
}

fn readAll(source: anytype, request: reader.Request, stats: *reader.Stats) !void {
    if (request.span.length != request.destination.len) return error.InvalidTensorSpan;
    var at: usize = 0;
    while (at < request.destination.len) {
        const n = try source.readAt(request.span.file, request.destination[at..], request.span.offset + at);
        stats.calls += 1;
        if (n == 0) return error.ShortRead;
        if (n > request.destination.len - at) return error.InvalidReadCount;
        stats.bytes += n;
        at += n;
    }
}

const Fake = struct {
    data: []const u8,
    short_at: ?u64 = null, // a read at this offset returns 0 bytes
    chunk: usize = std.math.maxInt(usize), // most bytes a readAt returns
    many: *std.atomic.Value(u32),

    pub fn fileSize(f: Fake, _: usize) !u64 {
        return f.data.len;
    }
    pub fn readAt(f: Fake, _: usize, out: []u8, offset: u64) !usize {
        if (f.short_at) |at| if (at == offset) return 0;
        const n = @min(out.len, f.chunk);
        @memcpy(out[0..n], f.data[@intCast(offset)..][0..n]);
        return n;
    }
    pub fn readMany(f: Fake, requests: []const reader.Request, stats: *reader.Stats) !void {
        _ = f.many.fetchAdd(1, .monotonic);
        for (requests) |q| try readAll(f, q, stats);
    }
};

test "FSR PLE parallel reads: wide batches land every byte on the pool, narrow ones keep the source's readMany" {
    var data: [4096]u8 = undefined;
    for (&data, 0..) |*v, i| v.* = @truncate(i *% 13 +% 5);
    var many: std.atomic.Value(u32) = .init(0);
    const pool = try host_pool.Pool.create(std.testing.allocator, std.testing.io);
    defer pool.destroy();
    const p: Parallel(Fake) = .{ .source = .{ .data = &data, .chunk = 5, .many = &many }, .pool = pool };
    var out: [100][16]u8 = undefined;
    var requests: [100]reader.Request = undefined;
    for (&requests, &out, 0..) |*q, *o, k| q.* = .{ .span = .{ .file = 0, .offset = 37 * k, .length = 16 }, .destination = o };
    var stats: reader.Stats = .{};
    try p.readMany(&requests, &stats);
    try std.testing.expectEqual(@as(u32, 0), many.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 100 * 16), stats.bytes);
    try std.testing.expectEqual(@as(u64, 100 * 4), stats.calls); // 5 + 5 + 5 + 1 bytes a request
    for (out, 0..) |o, k| try std.testing.expectEqualSlices(u8, data[37 * k ..][0..16], &o);
    try p.readMany(requests[0..reader.width], &stats);
    try std.testing.expectEqual(@as(u32, 1), many.load(.monotonic));
}

test "FSR PLE parallel reads: a short read fails the batch" {
    var data: [1024]u8 = @splat(1);
    var many: std.atomic.Value(u32) = .init(0);
    const pool = try host_pool.Pool.create(std.testing.allocator, std.testing.io);
    defer pool.destroy();
    const p: Parallel(Fake) = .{ .source = .{ .data = &data, .short_at = 8 * 40, .many = &many }, .pool = pool };
    var out: [20][8]u8 = undefined;
    var requests: [20]reader.Request = undefined;
    for (&requests, &out, 0..) |*q, *o, k| q.* = .{ .span = .{ .file = 0, .offset = 8 * 4 * k, .length = 8 }, .destination = o };
    var stats: reader.Stats = .{};
    try std.testing.expectError(error.ShortRead, p.readMany(&requests, &stats));
}
