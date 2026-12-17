const std = @import("std");
pub const Digest = [32]u8;
const Sha256 = std.crypto.hash.sha2.Sha256;
pub const Shard = struct { size: u64, sha256: Digest };
pub const Config = struct {
    workers: u8,
    memory_ceiling: u64,
    alignment: u64 = 4096,
    max_chunk_bytes: u64 = 8 * 1024 * 1024,
};
pub const Chunk = struct {
    shard: usize,
    offset: u64,
    length: u64,
    buffer_bytes: u64,
    worker: u8,
    direct_io: bool,
};
pub const Error = error{ InvalidSize, InvalidWorkers, InvalidAlignment, Overflow, InsufficientMemory, InvalidCoverage, ContentMismatch, Incomplete, Finished };

fn add(a: u64, b: u64) Error!u64 {
    return std.math.add(u64, a, b) catch error.Overflow;
}

fn rounded(size: u64, alignment: u64) Error!u64 {
    return (try add(size, alignment - 1)) & ~(alignment - 1);
}

fn integer(hash: *Sha256, value: u64) void {
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, value, .little);
    hash.update(&bytes);
}

/// Identity commits to ordered shard sizes and expected content SHA-256, independent of the read schedule.
pub fn identity(shards: []const Shard) Error!Digest {
    if (shards.len == 0) return error.InvalidSize;
    var hash = Sha256.init(.{});
    hash.update("TFQ cold weights v1");
    integer(&hash, shards.len);
    var total: u64 = 0;
    for (shards) |shard| {
        if (shard.size == 0) return error.InvalidSize;
        total = try add(total, shard.size);
        integer(&hash, shard.size);
        hash.update(&shard.sha256);
    }
    return hash.finalResult();
}

pub const Plan = struct {
    chunks: []Chunk,
    workers: u8,
    chunk_bytes: u64,
    peak_buffer_bytes: u64,
    total_bytes: u64,
    alignment: u64,
    content_identity: Digest,

    pub fn deinit(self: *Plan, allocator: std.mem.Allocator) void {
        allocator.free(self.chunks);
        self.* = undefined;
    }

    /// Each worker owns one aligned buffer and executes its chunks serially; only tails use buffered reads.
    pub fn validate(self: Plan, shards: []const Shard) Error!void {
        if (self.workers == 0 or self.workers > 32) return error.InvalidWorkers;
        if (self.alignment == 0 or !std.math.isPowerOfTwo(self.alignment)) return error.InvalidAlignment;
        if (self.chunk_bytes == 0 or self.chunk_bytes % self.alignment != 0) return error.InvalidCoverage;
        const peak = std.math.mul(u64, self.workers, self.chunk_bytes) catch return error.Overflow;
        if (peak != self.peak_buffer_bytes or !std.mem.eql(u8, &self.content_identity, &(try identity(shards))))
            return error.InvalidCoverage;
        var index: usize = 0;
        var total: u64 = 0;
        for (shards, 0..) |shard, s| {
            var offset: u64 = 0;
            while (offset < shard.size) {
                if (index >= self.chunks.len) return error.InvalidCoverage;
                const chunk = self.chunks[index];
                const length = @min(self.chunk_bytes, shard.size - offset);
                if (chunk.shard != s or chunk.offset != offset or chunk.length != length or
                    chunk.buffer_bytes != try rounded(length, self.alignment) or
                    chunk.worker != index % self.workers or chunk.direct_io != (length % self.alignment == 0))
                    return error.InvalidCoverage;
                offset = try add(offset, length);
                total = try add(total, length);
                index += 1;
            }
        }
        if (index != self.chunks.len or total != self.total_bytes) return error.InvalidCoverage;
    }
};

pub fn plan(allocator: std.mem.Allocator, shards: []const Shard, config: Config) (Error || std.mem.Allocator.Error)!Plan {
    if (config.workers == 0 or config.workers > 32) return error.InvalidWorkers;
    if (config.alignment == 0 or !std.math.isPowerOfTwo(config.alignment)) return error.InvalidAlignment;
    if (config.max_chunk_bytes == 0 or config.memory_ceiling == 0) return error.InvalidSize;
    const receipt = try identity(shards);
    const per_worker = @min(config.max_chunk_bytes, config.memory_ceiling / config.workers);
    const chunk_bytes = per_worker - per_worker % config.alignment;
    if (chunk_bytes == 0) return error.InsufficientMemory;
    var count: u64 = 0;
    var total: u64 = 0;
    for (shards) |shard| {
        count = try add(count, shard.size / chunk_bytes + @intFromBool(shard.size % chunk_bytes != 0));
        total = try add(total, shard.size);
    }
    if (count > std.math.maxInt(usize) / @sizeOf(Chunk)) return error.Overflow;
    const workers: u8 = @intCast(@min(count, config.workers));
    const chunks = try allocator.alloc(Chunk, @intCast(count));
    errdefer allocator.free(chunks);
    var index: usize = 0;
    for (shards, 0..) |shard, s| {
        var offset: u64 = 0;
        while (offset < shard.size) {
            const length = @min(chunk_bytes, shard.size - offset);
            chunks[index] = .{
                .shard = s,
                .offset = offset,
                .length = length,
                .buffer_bytes = try rounded(length, config.alignment),
                .worker = @intCast(index % workers),
                .direct_io = length % config.alignment == 0,
            };
            index += 1;
            offset = try add(offset, length);
        }
    }
    const result: Plan = .{
        .chunks = chunks,
        .workers = workers,
        .chunk_bytes = chunk_bytes,
        .peak_buffer_bytes = std.math.mul(u64, workers, chunk_bytes) catch return error.Overflow,
        .total_bytes = total,
        .alignment = config.alignment,
        .content_identity = receipt,
    };
    try result.validate(shards);
    return result;
}

/// Feed actual bytes in shard-offset order after parallel completion; padding is never hashed.
pub const ShardReceipt = struct {
    expected: Shard,
    offset: u64 = 0,
    hash: Sha256 = Sha256.init(.{}),
    finished: bool = false,

    pub fn init(shard: Shard) Error!ShardReceipt {
        if (shard.size == 0) return error.InvalidSize;
        return .{ .expected = shard };
    }

    pub fn update(self: *ShardReceipt, offset: u64, bytes: []const u8) Error!void {
        if (self.finished) return error.Finished;
        if (bytes.len == 0) return error.InvalidSize;
        const end = try add(offset, bytes.len);
        if (offset != self.offset or end > self.expected.size) return error.InvalidCoverage;
        self.hash.update(bytes);
        self.offset = end;
    }

    pub fn finish(self: *ShardReceipt) Error!Digest {
        if (self.finished) return error.Finished;
        if (self.offset != self.expected.size) return error.Incomplete;
        const digest = self.hash.finalResult();
        self.finished = true;
        if (!std.mem.eql(u8, &digest, &self.expected.sha256)) return error.ContentMismatch;
        return digest;
    }
};
