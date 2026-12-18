const std = @import("std");
const testing = std.testing;
const probe = @import("storage_probe.zig");
const weights = @import("weight_pool.zig");
const streaming = weights.streaming;
const Sha256 = std.crypto.hash.sha2.Sha256;
const allocator = testing.allocator;

fn digest(bytes: []const u8) weights.Digest {
    var result: weights.Digest = undefined;
    Sha256.hash(bytes, &result, .{});
    return result;
}

fn id(model: u8, revision: u8) weights.Identity {
    return .{ .model = @splat(model), .revision = @splat(revision) };
}

const mounts = [_]probe.Mount{
    .{ .path = "/", .device = .sata },
    .{ .path = "/weights", .device = .nvme },
    .{ .path = "/weights/archive/", .device = .rotational },
    .{ .path = "/network", .filesystem = .network, .device = .nvme },
    .{ .path = "/memory", .filesystem = .tmpfs },
    .{ .path = "/usb", .device = .usb2 },
};
const fast: probe.Sample = .{ .bytes = 10_000_000, .elapsed_ms = 2, .seek_ms = 0.1 };
const slow: probe.Sample = .{ .bytes = 1_000_000, .elapsed_ms = 40, .seek_ms = 10 };

test "storage tiers use the longest mount boundary and filesystem precedence" {
    const cases = .{
        .{ "/weights/a", probe.Tier.nvme_local, probe.Mode.no_page_cache },
        .{ "/weights/archive/a", probe.Tier.rotational_hdd, probe.Mode.no_page_cache },
        .{ "/weights-other/a", probe.Tier.sata_ssd, probe.Mode.mmap_sequential },
        .{ "/network/a", probe.Tier.network_mount, probe.Mode.pread_parallel },
        .{ "/memory/a", probe.Tier.tmpfs_ram, probe.Mode.mmap_sequential },
    };
    inline for (cases) |case| {
        const result = try probe.probe(case[0], .checkpoint, 0, 1024, &mounts, fast, .{});
        try testing.expectEqual(case[1], result.tier);
        try testing.expectEqual(case[2], result.mode);
        try testing.expect(result.warning == null);
    }
    const inferred = [_]struct { sample: probe.Sample, tier: probe.Tier }{
        .{ .sample = fast, .tier = .nvme_local },
        .{ .sample = .{ .bytes = 1_000_000, .elapsed_ms = 5, .seek_ms = 1 }, .tier = .sata_ssd },
        .{ .sample = slow, .tier = .rotational_hdd },
        .{ .sample = .{ .bytes = 1_000_000, .elapsed_ms = 20, .seek_ms = 1 }, .tier = .unknown },
    };
    for (inferred) |case| {
        const result = try probe.probe("/unmapped/a", .checkpoint, 0, 1, &.{}, case.sample, .{});
        try testing.expectEqual(case.tier, result.tier);
    }
}

test "HDD NAS and slow USB traps recommend a fitting faster tier" {
    for ([_][]const u8{ "/weights/archive/a", "/network/a", "/usb/a" }) |path| {
        inline for (.{ probe.Role.checkpoint, probe.Role.embedding, probe.Role.engram }) |role| {
            const ram = try probe.probe(path, role, 0, 4096, &mounts, slow, .{ .ram_available = 4096 });
            try testing.expect(ram.slow and ram.warning != null);
            try testing.expectEqual(probe.Placement.ram, ram.placement);
            try testing.expect(std.mem.indexOf(u8, ram.warning.?, "RAM") != null);
            const nvme = try probe.probe(path, role, 0, 4096, &mounts, slow, .{ .ram_available = 4095, .nvme_available = 4096 });
            try testing.expectEqual(probe.Placement.nvme, nvme.placement);
            const full = try probe.probe(path, role, 0, 4096, &mounts, slow, .{ .nvme_available = 4095 });
            try testing.expectEqual(probe.Placement.unchanged, full.placement);
            try testing.expect(full.warning != null);
        }
    }
    const nvme = try probe.probe("/weights/a", .embedding, 0, 4096, &mounts, fast, .{ .ram_available = 4096 });
    try testing.expect(!nvme.slow and nvme.warning == null);
    const ram = try probe.probe("/memory/a", .engram, 0, 4096, &mounts, slow, .{});
    try testing.expect(!ram.slow);
}

test "storage thresholds are strict and timings sizes and paths fail closed" {
    var sample: probe.Sample = .{ .bytes = 1_000_000, .elapsed_ms = 10, .seek_ms = 5 };
    const boundary = try probe.probe("/usb/a", .embedding, 0, 1, &mounts, sample, .{});
    try testing.expectEqual(@as(f64, 100), boundary.mb_s);
    try testing.expect(!boundary.slow);
    sample.seek_ms = 5.001;
    try testing.expect((try probe.probe("/usb/a", .embedding, 0, 1, &mounts, sample, .{})).slow);
    sample.seek_ms = 0.1;
    sample.elapsed_ms = 10.001;
    try testing.expect((try probe.probe("/usb/a", .embedding, 0, 1, &mounts, sample, .{})).slow);
    for ([_]f64{ 0, -1, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |timing| {
        sample = fast;
        sample.elapsed_ms = timing;
        try testing.expectError(error.InvalidTiming, probe.probe("/a", .checkpoint, 0, 1, &.{}, sample, .{}));
    }
    for ([_]f64{ -1, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |timing| {
        sample = fast;
        sample.seek_ms = timing;
        try testing.expectError(error.InvalidTiming, probe.probe("/a", .checkpoint, 0, 1, &.{}, sample, .{}));
    }
    sample = fast;
    sample.elapsed_ms = @bitCast(@as(u64, 1));
    try testing.expectError(error.InvalidTiming, probe.probe("/a", .checkpoint, 0, 1, &.{}, sample, .{}));
    for ([_]f64{ 0, -1, std.math.nan(f64), std.math.inf(f64) }) |threshold| {
        try testing.expectError(error.InvalidThreshold, probe.probe("/a", .checkpoint, 0, 1, &.{}, fast, .{ .slow_mb_s = threshold }));
        try testing.expectError(error.InvalidThreshold, probe.probe("/a", .checkpoint, 0, 1, &.{}, fast, .{ .high_seek_ms = threshold }));
    }
    try testing.expectError(error.InvalidSize, probe.probe("/a", .checkpoint, 0, 0, &.{}, fast, .{}));
    sample = fast;
    sample.bytes = 0;
    try testing.expectError(error.InvalidSize, probe.probe("/a", .checkpoint, 0, 1, &.{}, sample, .{}));
    try testing.expectError(error.Overflow, probe.probe("/a", .checkpoint, std.math.maxInt(u64), 1, &.{}, fast, .{}));
    _ = try probe.probe("/a", .checkpoint, std.math.maxInt(u64) - 1, 1, &.{}, fast, .{});
    for ([_][]const u8{ "", "relative", "/a/../b", "/a/./b", "/a\x00b" }) |path| {
        try testing.expectError(error.InvalidPath, probe.probe(path, .checkpoint, 0, 1, &.{}, fast, .{}));
    }
    try testing.expectError(error.InvalidPath, probe.probe("/a", .checkpoint, 0, 1, &.{.{ .path = "relative" }}, fast, .{}));
    try testing.expectError(error.AmbiguousMount, probe.probe("/a", .checkpoint, 0, 1, &.{ .{ .path = "/" }, .{ .path = "/" } }, fast, .{}));
}

test "storage refuses positive zero seek latency" {
    const sample: probe.Sample = .{ .bytes = 1_000_000, .elapsed_ms = 10, .seek_ms = 0.0 };
    try testing.expectError(error.InvalidTiming, probe.probe("/a", .checkpoint, 0, 1, &.{}, sample, .{}));
}

test "storage refuses negative zero seek latency" {
    const sample: probe.Sample = .{ .bytes = 1_000_000, .elapsed_ms = 10, .seek_ms = -0.0 };
    try testing.expectError(error.InvalidTiming, probe.probe("/a", .checkpoint, 0, 1, &.{}, sample, .{}));
}

test "parallel plans cover every byte once for one through thirty-two workers" {
    for ([_]u64{ 1, 2, 64, 4096 }) |alignment| {
        const sizes = [_]u64{ 1, @max(1, alignment - 1), alignment, alignment + 1, alignment * 3 - 1, alignment * 3 + 1, 7, 113, 9001 };
        var shards: [sizes.len]streaming.Shard = undefined;
        var starts: [sizes.len]usize = undefined;
        var total: usize = 0;
        for (sizes, 0..) |size, i| {
            starts[i] = total;
            total += @intCast(size);
        }
        const data = try allocator.alloc(u8, total);
        defer allocator.free(data);
        for (data, 0..) |*byte, i| byte.* = @truncate(i *% 97 +% 13);
        for (sizes, 0..) |size, i| shards[i] = .{ .size = size, .sha256 = digest(data[starts[i]..][0..@intCast(size)]) };
        const expected = try streaming.identity(&shards);
        for (1..33) |worker_count| {
            var plan = try streaming.plan(allocator, &shards, .{
                .workers = @intCast(worker_count),
                .alignment = alignment,
                .max_chunk_bytes = alignment * 2,
                .memory_ceiling = alignment * worker_count * 2 + alignment - 1,
            });
            defer plan.deinit(allocator);
            try plan.validate(&shards);
            try testing.expectEqual(total, plan.total_bytes);
            try testing.expect(plan.peak_buffer_bytes <= alignment * worker_count * 2);
            try testing.expectEqualSlices(u8, &expected, &plan.content_identity);
            var receipts: [sizes.len]streaming.ShardReceipt = undefined;
            for (shards, 0..) |shard, i| receipts[i] = try streaming.ShardReceipt.init(shard);
            const seen = try allocator.alloc(u8, total);
            defer allocator.free(seen);
            @memset(seen, 0);
            for (plan.chunks, 0..) |chunk, i| {
                try testing.expect(chunk.worker < worker_count);
                try testing.expectEqual(i % plan.workers, chunk.worker);
                try testing.expectEqual(@as(u64, 0), chunk.offset % alignment);
                try testing.expectEqual(@as(u64, 0), chunk.buffer_bytes % alignment);
                try testing.expect(chunk.length <= chunk.buffer_bytes);
                try testing.expect(chunk.offset + chunk.length <= sizes[chunk.shard]);
                try testing.expectEqual(chunk.length % alignment == 0, chunk.direct_io);
                const start = starts[chunk.shard] + @as(usize, @intCast(chunk.offset));
                const end = start + @as(usize, @intCast(chunk.length));
                for (seen[start..end]) |*byte| {
                    try testing.expectEqual(@as(u8, 0), byte.*);
                    byte.* += 1;
                }
                try receipts[chunk.shard].update(chunk.offset, data[start..end]);
            }
            for (seen) |byte| try testing.expectEqual(@as(u8, 1), byte);
            for (&receipts) |*receipt| _ = try receipt.finish();
        }
    }
}

test "planner bounds refuse malformed geometry overflow and corrupted schedules" {
    const shards = [_]streaming.Shard{.{ .size = 8193, .sha256 = digest("weights") }};
    var config: streaming.Config = .{ .workers = 2, .memory_ceiling = 8192 };
    for ([_]u8{ 0, 33, 255 }) |workers| {
        config.workers = workers;
        try testing.expectError(error.InvalidWorkers, streaming.plan(allocator, &shards, config));
    }
    config.workers = 2;
    for ([_]u64{ 0, 3, 4095 }) |alignment| {
        config.alignment = alignment;
        try testing.expectError(error.InvalidAlignment, streaming.plan(allocator, &shards, config));
    }
    config.alignment = 4096;
    config.memory_ceiling = 8191;
    try testing.expectError(error.InsufficientMemory, streaming.plan(allocator, &shards, config));
    config.memory_ceiling = 0;
    try testing.expectError(error.InvalidSize, streaming.plan(allocator, &shards, config));
    config.memory_ceiling = 8192;
    config.max_chunk_bytes = 0;
    try testing.expectError(error.InvalidSize, streaming.plan(allocator, &shards, config));
    config.max_chunk_bytes = 8192;
    try testing.expectError(error.InvalidSize, streaming.plan(allocator, &.{}, config));
    try testing.expectError(error.InvalidSize, streaming.plan(allocator, &.{.{ .size = 0, .sha256 = digest("") }}, config));
    const huge: streaming.Shard = .{ .size = std.math.maxInt(u64), .sha256 = digest("large") };
    try testing.expectError(error.Overflow, streaming.plan(allocator, &.{ huge, huge }, config));
    try testing.expectError(error.Overflow, streaming.plan(allocator, &.{huge}, .{ .workers = 1, .memory_ceiling = 1, .alignment = 1 }));
    var plan = try streaming.plan(allocator, &shards, config);
    defer plan.deinit(allocator);
    const original = plan.chunks[1];
    plan.chunks[1].offset -= 1;
    try testing.expectError(error.InvalidCoverage, plan.validate(&shards));
    plan.chunks[1] = original;
    plan.chunks[1].offset += 1;
    try testing.expectError(error.InvalidCoverage, plan.validate(&shards));
    plan.chunks[1] = original;
    plan.chunks[1].worker = 2;
    try testing.expectError(error.InvalidCoverage, plan.validate(&shards));
    plan.chunks[1] = original;
    plan.chunks[2].direct_io = true;
    try testing.expectError(error.InvalidCoverage, plan.validate(&shards));
}

test "content receipts reject missing reordered altered and extra bytes" {
    const shard: streaming.Shard = .{ .size = 3, .sha256 = digest("abc") };
    try testing.expectEqualStrings("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", &std.fmt.bytesToHex(shard.sha256, .lower));
    try testing.expectEqualStrings("c3228b740a078ffc3005ab2531ee466f234478ea847105b00981d377711879c5", &std.fmt.bytesToHex(try streaming.identity(&.{shard}), .lower));
    var receipt = try streaming.ShardReceipt.init(shard);
    try testing.expectError(error.Incomplete, receipt.finish());
    try testing.expectError(error.InvalidCoverage, receipt.update(1, "b"));
    try testing.expectError(error.InvalidSize, receipt.update(0, ""));
    try testing.expectError(error.Overflow, receipt.update(std.math.maxInt(u64), "x"));
    try receipt.update(0, "a");
    try testing.expectError(error.InvalidCoverage, receipt.update(0, "a"));
    try testing.expectError(error.InvalidCoverage, receipt.update(1, "bcd"));
    try receipt.update(1, "bc");
    try testing.expectEqualSlices(u8, &shard.sha256, &(try receipt.finish()));
    try testing.expectError(error.Finished, receipt.update(3, "x"));
    try testing.expectError(error.Finished, receipt.finish());
    receipt = try streaming.ShardReceipt.init(shard);
    try receipt.update(0, "abd");
    try testing.expectError(error.ContentMismatch, receipt.finish());
    const changed: streaming.Shard = .{ .size = 3, .sha256 = digest("abd") };
    try testing.expect(!std.mem.eql(u8, &(try streaming.identity(&.{shard})), &(try streaming.identity(&.{changed}))));
    try testing.expect(!std.mem.eql(u8, &(try streaming.identity(&.{ shard, changed })), &(try streaming.identity(&.{ changed, shard }))));
}

test "sleep wake preserves host pointer GPU handle and exact revision" {
    var pool = weights.Pool.init(allocator, .{ .host = 128, .gpu = 256 }, .{});
    defer pool.deinit();
    var bytes: [128]u8 = @splat(42);
    try pool.install(id(1, 1), .{ .host = &bytes });
    try pool.sleep(id(1, 1));
    try testing.expectEqual(weights.State.sleeping_pinned, try pool.state(id(1, 1)));
    try testing.expectEqual(@as(u64, 128), pool.host_pinned);
    try testing.expectError(error.RevisionMismatch, pool.wake(id(1, 2)));
    try testing.expectError(error.RevisionMismatch, pool.sleep(id(1, 2)));
    try testing.expectError(error.RevisionMismatch, pool.install(id(1, 2), .{ .host = &bytes }));
    const hit = try pool.wake(id(1, 1));
    try testing.expectEqual(@intFromPtr(&bytes), @intFromPtr(hit.host.ptr));
    try testing.expectEqualSlices(u8, &bytes, hit.host);
    _ = try pool.wake(id(1, 1));
    try pool.sleep(id(1, 1));
    try testing.expectEqual(weights.State.active, try pool.state(id(1, 1)));
    try testing.expectError(error.InvalidTransition, pool.evict(id(1, 1)));
    try pool.sleep(id(1, 1));
    try testing.expectError(error.InvalidTransition, pool.sleep(id(1, 1)));
    try pool.evict(id(1, 1));
    try testing.expectError(error.Evicted, pool.wake(id(1, 1)));
    try testing.expectEqual(@as(u64, 0), pool.host_pinned);
    try pool.install(id(1, 2), .{ .host = &bytes });
    try testing.expectError(error.RevisionMismatch, pool.wake(id(1, 1)));
    try pool.install(id(2, 1), .{ .gpu = .{ .handle = 77, .bytes = 256 } });
    try pool.sleep(id(2, 1));
    try testing.expectEqual(@as(u64, 77), (try pool.wake(id(2, 1))).gpu.handle);
    try testing.expectEqual(@as(u64, 256), pool.gpu_pinned);
}

const Releases = struct {
    count: usize = 0,
    bytes: u64 = 0,
    fn call(context: ?*anyopaque, buffer: weights.Buffer) void {
        const self: *Releases = @ptrCast(@alignCast(context.?));
        self.count += 1;
        self.bytes += buffer.size();
    }
    fn hook(self: *Releases) weights.Release {
        return .{ .context = self, .call = call };
    }
};

test "LRU eviction respects separate budgets and protects every active lease" {
    var releases: Releases = .{};
    var pool = weights.Pool.init(allocator, .{ .host = 30, .gpu = 40 }, releases.hook());
    var bytes: [40]u8 = @splat(0);
    try pool.install(id(1, 1), .{ .host = bytes[0..10] });
    try pool.install(id(2, 1), .{ .host = bytes[10..20] });
    try pool.sleep(id(2, 1));
    try pool.install(id(3, 1), .{ .host = bytes[20..30] });
    try pool.sleep(id(3, 1));
    _ = try pool.wake(id(2, 1));
    try pool.sleep(id(2, 1));
    try pool.install(id(4, 1), .{ .host = bytes[30..40] });
    try testing.expectEqual(weights.State.evicted, try pool.state(id(3, 1)));
    try testing.expectEqual(weights.State.active, try pool.state(id(1, 1)));
    try testing.expectEqual(weights.State.sleeping_pinned, try pool.state(id(2, 1)));
    try testing.expectEqual(@as(usize, 1), releases.count);
    try pool.install(id(5, 1), .{ .gpu = .{ .handle = 5, .bytes = 40 } });
    try testing.expectError(error.BudgetExceeded, pool.setBudget(.{ .host = 20, .gpu = 39 }));
    try testing.expectEqual(@as(usize, 1), releases.count);
    try pool.setBudget(.{ .host = 20, .gpu = 40 });
    try testing.expectEqual(weights.State.evicted, try pool.state(id(2, 1)));
    try testing.expectError(error.BudgetExceeded, pool.setBudget(.{ .host = 19, .gpu = 40 }));
    try pool.sleep(id(1, 1));
    try pool.sleep(id(4, 1));
    try pool.sleep(id(5, 1));
    try pool.setBudget(.{ .host = 0, .gpu = 0 });
    try testing.expectEqual(@as(u64, 0), pool.host_pinned + pool.gpu_pinned);
    pool.deinit();
    try testing.expectEqual(@as(usize, 5), releases.count);
    try testing.expectEqual(@as(u64, 80), releases.bytes);
}

test "pool refuses invalid buffers aliasing overflow and impossible admissions atomically" {
    var pool = weights.Pool.init(allocator, .{ .host = 8, .gpu = std.math.maxInt(u64) }, .{});
    defer pool.deinit();
    var bytes: [9]u8 = @splat(0);
    try testing.expectError(error.InvalidSize, pool.install(id(1, 1), .{ .host = &.{} }));
    try testing.expectError(error.InvalidSize, pool.install(id(1, 1), .{ .gpu = .{ .handle = 1, .bytes = 0 } }));
    try testing.expectError(error.InvalidHandle, pool.install(id(1, 1), .{ .gpu = .{ .handle = 0, .bytes = 1 } }));
    try testing.expectError(error.BudgetExceeded, pool.install(id(1, 1), .{ .host = &bytes }));
    try pool.install(id(1, 1), .{ .host = bytes[0..4] });
    try testing.expectError(error.AlreadyResident, pool.install(id(1, 1), .{ .host = bytes[0..4] }));
    try testing.expectError(error.AliasedBuffer, pool.install(id(2, 1), .{ .host = bytes[3..5] }));
    try pool.install(id(2, 1), .{ .host = bytes[4..8] });
    try testing.expectError(error.BudgetExceeded, pool.install(id(3, 1), .{ .host = bytes[8..9] }));
    try pool.install(id(3, 1), .{ .gpu = .{ .handle = 1, .bytes = std.math.maxInt(u64) - 1 } });
    try testing.expectError(error.AliasedBuffer, pool.install(id(4, 1), .{ .gpu = .{ .handle = 1, .bytes = 1 } }));
    try pool.sleep(id(3, 1));
    try testing.expectError(error.Overflow, pool.install(id(4, 1), .{ .gpu = .{ .handle = 2, .bytes = 3 } }));
    try testing.expectEqual(weights.State.sleeping_pinned, try pool.state(id(3, 1)));
    try testing.expectError(error.NotFound, pool.wake(id(99, 1)));
    pool.clock = std.math.maxInt(u64);
    try testing.expectError(error.Overflow, pool.wake(id(1, 1)));
    try testing.expectError(error.Overflow, pool.sleep(id(1, 1)));
    try testing.expectError(error.Overflow, pool.install(id(4, 1), .{ .gpu = .{ .handle = 2, .bytes = 1 } }));
    try testing.expectEqual(@as(u64, 1), pool.entries.items[0].leases);
}

test "JSON telemetry is deterministic bounded and counts unique pins" {
    var pool = weights.Pool.init(allocator, .{ .host = 4, .gpu = 8 }, .{});
    defer pool.deinit();
    const bytes = [_]u8{ 1, 2, 3, 4 };
    try pool.install(id(1, 1), .{ .host = &bytes });
    _ = try pool.wake(id(1, 1));
    try pool.install(id(2, 1), .{ .gpu = .{ .handle = 1, .bytes = 8 } });
    try pool.sleep(id(2, 1));
    var out: [512]u8 = undefined;
    const json = try pool.telemetry(&out);
    try testing.expectEqualStrings(
        "{\"active\":1,\"sleeping_pinned\":1,\"evicted\":0,\"host_pinned_bytes\":4," ++
            "\"gpu_pinned_bytes\":8,\"host_budget_bytes\":4,\"gpu_budget_bytes\":8," ++
            "\"active_leases\":2,\"hits\":1,\"evictions\":0}",
        json,
    );
    var again: [512]u8 = undefined;
    try testing.expectEqualStrings(json, try pool.telemetry(&again));
    try testing.expectError(error.NoSpaceLeft, pool.telemetry(out[0 .. json.len - 1]));
}

fn allocationScenario(gpa: std.mem.Allocator) !void {
    const shards = [_]streaming.Shard{ .{ .size = 4097, .sha256 = digest("a") }, .{ .size = 33, .sha256 = digest("b") } };
    var plan = try streaming.plan(gpa, &shards, .{ .workers = 2, .memory_ceiling = 8192 });
    defer plan.deinit(gpa);
    var pool = weights.Pool.init(gpa, .{ .host = 0, .gpu = 32 }, .{});
    defer pool.deinit();
    for (1..33) |i| {
        try pool.install(id(@intCast(i), 1), .{ .gpu = .{ .handle = i, .bytes = 1 } });
        try pool.sleep(id(@intCast(i), 1));
    }
}

test "all planner and pool allocation failures clean up without leaks" {
    try testing.checkAllAllocationFailures(allocator, allocationScenario, .{});
    try testing.checkAllAllocationFailures(allocator, ownedBufferScenario, .{});
}

const OwnedBuffers = struct {
    gpa: std.mem.Allocator,
    fn release(context: ?*anyopaque, buffer: weights.Buffer) void {
        const self: *OwnedBuffers = @ptrCast(@alignCast(context.?));
        self.gpa.free(buffer.host);
    }
};

fn ownedBufferScenario(gpa: std.mem.Allocator) !void {
    var owner: OwnedBuffers = .{ .gpa = gpa };
    var pool = weights.Pool.init(gpa, .{ .host = 128, .gpu = 0 }, .{ .context = &owner, .call = OwnedBuffers.release });
    defer pool.deinit();
    for (1..21) |i| {
        {
            const bytes = try gpa.alloc(u8, 32);
            errdefer gpa.free(bytes);
            try pool.install(id(@intCast(i), 1), .{ .host = bytes });
        }
        try pool.sleep(id(@intCast(i), 1));
    }
}

test "metadata OOM leaves sleeping buffers revisions accounting and eviction hooks untouched" {
    var failing = testing.FailingAllocator.init(allocator, .{ .fail_index = 1, .resize_fail_index = 0 });
    var releases: Releases = .{};
    var pool = weights.Pool.init(failing.allocator(), .{ .host = 0, .gpu = 100 }, releases.hook());
    var deinitialized = false;
    defer if (!deinitialized) pool.deinit();
    try pool.install(id(1, 1), .{ .gpu = .{ .handle = 1, .bytes = 1 } });
    try pool.sleep(id(1, 1));
    const capacity = pool.entries.capacity;
    for (2..capacity + 1) |i| {
        try pool.install(id(@intCast(i), 1), .{ .gpu = .{ .handle = i, .bytes = 1 } });
        try pool.sleep(id(@intCast(i), 1));
    }
    const old_clock = pool.clock;
    try testing.expectError(error.OutOfMemory, pool.install(id(100, 1), .{ .gpu = .{ .handle = 100, .bytes = 100 } }));
    try testing.expectEqual(old_clock, pool.clock);
    try testing.expectEqual(capacity, pool.gpu_pinned);
    try testing.expectEqual(@as(usize, 0), releases.count);
    try testing.expectEqual(weights.State.sleeping_pinned, try pool.state(id(1, 1)));
    pool.deinit();
    deinitialized = true;
    try testing.expectEqual(capacity, releases.count);
    try testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
}
