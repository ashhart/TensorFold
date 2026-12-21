//! Unit and concurrent cache publication regression tests for `vkprobe.zig`.
const std = @import("std");
const vkprobe = @import("vkprobe.zig");
const t = std.testing;
const gib = vkprobe.gib;

const FakeHeap = struct {
    cap_bytes: u64,
    live_bytes: u64 = 0,
    peak_bytes: u64 = 0,
    alloc_calls: u32 = 0,
    free_calls: u32 = 0,
    next_handle: u64 = 1,
    active: [vkprobe.max_probe_chunks]struct { handle: u64 = 0, bytes: u64 = 0 } = @splat(.{}),

    fn hooks(self: *FakeHeap) vkprobe.AllocatorHooks {
        return .{ .ctx = self, .alloc_chunk = allocChunk, .free_chunk = freeChunk };
    }

    fn allocChunk(ctx: *anyopaque, bytes: u64) vkprobe.ProbeError!u64 {
        const self: *FakeHeap = @ptrCast(@alignCast(ctx));
        self.alloc_calls += 1;
        if (self.live_bytes +| bytes > self.cap_bytes) return error.AllocationRefused;
        const h = self.next_handle;
        self.next_handle += 1;
        for (&self.active) |*slot| {
            if (slot.handle == 0) {
                slot.* = .{ .handle = h, .bytes = bytes };
                self.live_bytes += bytes;
                self.peak_bytes = @max(self.peak_bytes, self.live_bytes);
                return h;
            }
        }
        return error.DeviceFailure;
    }

    fn freeChunk(ctx: *anyopaque, handle: u64) void {
        const self: *FakeHeap = @ptrCast(@alignCast(ctx));
        self.free_calls += 1;
        for (&self.active) |*slot| {
            if (slot.handle == handle) {
                self.live_bytes -= slot.bytes;
                slot.* = .{};
                return;
            }
        }
        unreachable;
    }
};

fn countTempFiles(io: std.Io, dir: std.Io.Dir) !usize {
    var count: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".tmp")) count += 1;
    }
    return count;
}

test "vkprobe: detects 80 GiB reported vs 63 GiB real heap cap and frees all chunks on refusal" {
    var heap: FakeHeap = .{ .cap_bytes = 63 * gib };
    const res = try vkprobe.probeHeapCap(heap.hooks(), .{
        .reported_heap_bytes = 80 * gib,
        .step_bytes = gib,
        .headroom_bytes = 2 * gib,
    });
    try t.expectEqual(@as(u64, 80 * gib), res.reported_bytes);
    try t.expectEqual(@as(u64, 63 * gib), res.probed_bytes);
    try t.expectEqual(@as(u64, 61 * gib), res.usable_bytes);
    try t.expectEqual(@as(u64, 17 * gib), res.overreportBytes());
    try t.expectEqual(@as(u32, 63), res.chunks_allocated);
    try t.expect(res.hit_refusal);
    try t.expect(res.hasDiscrepancy());
    try t.expect(!res.from_cache);
    try t.expectEqual(@as(u64, 0), heap.live_bytes);
    try t.expectEqual(@as(u64, 63 * gib), heap.peak_bytes);
    try t.expectEqual(@as(u32, 64), heap.alloc_calls);
    try t.expectEqual(@as(u32, 63), heap.free_calls);
}

test "vkprobe: full reported heap succeeds without discrepancy and rejects invalid config" {
    var heap: FakeHeap = .{ .cap_bytes = 32 * gib };
    const res = try vkprobe.probeHeapCap(heap.hooks(), .{
        .reported_heap_bytes = 24 * gib,
        .step_bytes = gib,
    });
    try t.expectEqual(@as(u64, 24 * gib), res.probed_bytes);
    try t.expectEqual(@as(u64, 0), res.overreportBytes());
    try t.expect(!res.hit_refusal);
    try t.expect(!res.hasDiscrepancy());
    try t.expectEqual(@as(u64, 0), heap.live_bytes);

    try t.expectError(error.InvalidConfig, vkprobe.probeHeapCap(heap.hooks(), .{ .reported_heap_bytes = 0 }));
    try t.expectError(error.InvalidConfig, vkprobe.probeHeapCap(heap.hooks(), .{
        .reported_heap_bytes = 8 * gib,
        .step_bytes = 0,
    }));
    try t.expectError(error.InvalidConfig, vkprobe.probeHeapCap(heap.hooks(), .{
        .reported_heap_bytes = 8 * gib,
        .max_chunks = vkprobe.max_probe_chunks + 1,
    }));
}

test "vkprobe: per-boot disk cache hits on matching boot_id and invalidates on reboot or device change" {
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    var heap: FakeHeap = .{ .cap_bytes = 63 * gib };
    const cfg: vkprobe.ProbeConfig = .{
        .reported_heap_bytes = 80 * gib,
        .step_bytes = gib,
        .headroom_bytes = gib,
    };

    const first = try vkprobe.probeHeapCapCached(
        t.allocator,
        t.io,
        tmp.dir,
        "vkprobe.cache",
        "boot-aaa-111",
        "dev-apple-m1max-0",
        heap.hooks(),
        cfg,
    );
    try t.expect(!first.from_cache);
    try t.expectEqual(@as(u64, 63 * gib), first.probed_bytes);
    try t.expectEqual(@as(u32, 64), heap.alloc_calls);

    const second = try vkprobe.probeHeapCapCached(
        t.allocator,
        t.io,
        tmp.dir,
        "vkprobe.cache",
        "boot-aaa-111",
        "dev-apple-m1max-0",
        heap.hooks(),
        cfg,
    );
    try t.expect(second.from_cache);
    try t.expectEqual(@as(u64, 63 * gib), second.probed_bytes);
    try t.expectEqual(@as(u64, 62 * gib), second.usable_bytes);
    try t.expectEqual(@as(u32, 64), heap.alloc_calls);

    // Reboot changes boot_id: cache must invalidate and re-probe.
    heap.cap_bytes = 64 * gib;
    const after_reboot = try vkprobe.probeHeapCapCached(
        t.allocator,
        t.io,
        tmp.dir,
        "vkprobe.cache",
        "boot-bbb-222",
        "dev-apple-m1max-0",
        heap.hooks(),
        cfg,
    );
    try t.expect(!after_reboot.from_cache);
    try t.expectEqual(@as(u64, 64 * gib), after_reboot.probed_bytes);
    try t.expectEqual(@as(u64, 0), heap.live_bytes);

    // Corrupt cache text falls back cleanly to a live probe.
    {
        var f = try tmp.dir.createFile(t.io, "vkprobe.cache", .{ .truncate = true });
        defer f.close(t.io);
        try f.writeStreamingAll(t.io, "schema=999\ngarbage=bad\n");
    }
    const recovered = try vkprobe.probeHeapCapCached(
        t.allocator,
        t.io,
        tmp.dir,
        "vkprobe.cache",
        "boot-bbb-222",
        "dev-apple-m1max-0",
        heap.hooks(),
        cfg,
    );
    try t.expect(!recovered.from_cache);
    try t.expectEqual(@as(u64, 64 * gib), recovered.probed_bytes);
    try t.expectEqual(@as(usize, 0), try countTempFiles(t.io, tmp.dir));
}

test "vkprobe: concurrent writers use exclusive staging files so paused writer A cannot corrupt writer B" {
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const rec_b: vkprobe.CacheRecord = .{
        .boot_id = "boot-conc-1",
        .device_key = "dev-apple-0",
        .reported_bytes = 80 * gib,
        .probed_bytes = 63 * gib,
        .step_bytes = gib,
        .hit_refusal = true,
    };
    const rec_a: vkprobe.CacheRecord = .{
        .boot_id = "boot-conc-1",
        .device_key = "dev-apple-0",
        .reported_bytes = 80 * gib,
        .probed_bytes = 62 * gib,
        .step_bytes = gib,
        .hit_refusal = true,
    };

    // Case 1: Writer A opens its private staging file and pauses; Writer B publishes 63 GiB; A corrupts & aborts.
    var writer_a = try vkprobe.StagedCacheWrite.openExclusive(t.allocator, t.io, tmp.dir, "vkprobe.cache");
    defer writer_a.deinit(t.allocator);
    vkprobe.writeCacheAtomic(t.allocator, t.io, tmp.dir, "vkprobe.cache", rec_b);
    try writer_a.file.writeStreamingAll(t.io, "schema=1\npartial-corrupt-from-writer-a");
    writer_a.abort(t.io, tmp.dir);
    try t.expectEqual(@as(usize, 0), try countTempFiles(t.io, tmp.dir));

    var read_buf: [512]u8 = undefined;
    {
        const f = try tmp.dir.openFile(t.io, "vkprobe.cache", .{});
        defer f.close(t.io);
        const n = try f.readPositionalAll(t.io, &read_buf, 0);
        const got = vkprobe.parseCacheRecord(read_buf[0..n], "boot-conc-1", "dev-apple-0", 0) orelse
            return error.Corrupt;
        try t.expectEqual(@as(u64, 63 * gib), got.probed_bytes);
    }

    // Case 2: Overlapping writers hold distinct private files; readers always observe a complete valid record.
    var stage_a = try vkprobe.StagedCacheWrite.openExclusive(t.allocator, t.io, tmp.dir, "vkprobe.cache");
    defer stage_a.deinit(t.allocator);
    var stage_b = try vkprobe.StagedCacheWrite.openExclusive(t.allocator, t.io, tmp.dir, "vkprobe.cache");
    defer stage_b.deinit(t.allocator);
    try t.expect(!std.mem.eql(u8, stage_a.tmp_name, stage_b.tmp_name));

    const body_b = try vkprobe.formatCacheRecordAlloc(t.allocator, rec_b);
    defer t.allocator.free(body_b);
    const body_a = try vkprobe.formatCacheRecordAlloc(t.allocator, rec_a);
    defer t.allocator.free(body_a);
    try stage_b.finishAndPublish(t.io, tmp.dir, "vkprobe.cache", body_b);
    try stage_a.finishAndPublish(t.io, tmp.dir, "vkprobe.cache", body_a);
    try t.expectEqual(@as(usize, 0), try countTempFiles(t.io, tmp.dir));

    const f2 = try tmp.dir.openFile(t.io, "vkprobe.cache", .{});
    defer f2.close(t.io);
    const n2 = try f2.readPositionalAll(t.io, &read_buf, 0);
    const got2 = vkprobe.parseCacheRecord(read_buf[0..n2], "boot-conc-1", "dev-apple-0", 0) orelse
        return error.Corrupt;
    try t.expectEqual(@as(u64, 62 * gib), got2.probed_bytes);
}

test "vkprobe: SessionFlagCache reads underlying source once per session and serves O(1) hot lookups" {
    const CountingReader = struct {
        calls: u32 = 0,
        sdpa: bool = true,
        qknorm: bool = false,
        swiglu: bool = true,

        pub fn read(self: *@This(), flag: vkprobe.VulkanHotFlag) bool {
            self.calls += 1;
            return switch (flag) {
                .online_decode_sdpa => self.sdpa,
                .fused_qknorm_rope => self.qknorm,
                .fused_gate_up_swiglu => self.swiglu,
                .mid_round_bf16 => false,
                .heap_probe_cache => true,
            };
        }
    };

    var reader: CountingReader = .{};
    var cache = vkprobe.SessionFlagCache(vkprobe.VulkanHotFlag).initFrom(&reader);
    try t.expectEqual(@as(u32, 5), reader.calls);
    try t.expectEqual(@as(u64, 1), cache.refreshCount());

    for (0..1000) |_| {
        try t.expect(cache.isEnabled(.online_decode_sdpa));
        try t.expect(!cache.isEnabled(.fused_qknorm_rope));
        try t.expect(cache.isEnabled(.fused_gate_up_swiglu));
        try t.expect(!cache.isEnabled(.mid_round_bf16));
        try t.expect(cache.isEnabled(.heap_probe_cache));
    }
    try t.expectEqual(@as(u32, 5), reader.calls);

    reader.qknorm = true;
    reader.swiglu = false;
    cache.refresh(&reader);
    try t.expectEqual(@as(u32, 10), reader.calls);
    try t.expectEqual(@as(u64, 2), cache.refreshCount());
    try t.expect(cache.isEnabled(.fused_qknorm_rope));
    try t.expect(!cache.isEnabled(.fused_gate_up_swiglu));
}
