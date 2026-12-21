//! Core host tests for TraCT cxl_shm pool: relocation, lease lifecycle, bounds, software flush, and XKV1.
const std = @import("std");
const pool_mod = @import("cxl_kv_pool.zig");
const xkv1 = @import("xkv1.zig");
const t = std.testing;

const TraceEvent = struct {
    kind: enum { flush, invalidate, fence },
    offset: u64,
    len: usize,
};

const TraceCache = struct {
    events: std.ArrayList(TraceEvent) = .empty,
    a: std.mem.Allocator,
    backing_shadow: []u8,
    skip_payload_flush: bool = false,
    payload_offset_min: u64 = 0,

    fn ops(self: *TraceCache) pool_mod.CacheOps {
        return .{
            .ctx = self,
            .flush_fn = onFlush,
            .invalidate_fn = onInvalidate,
            .fence_fn = onFence,
        };
    }

    fn onFlush(ctx: ?*anyopaque, region: []u8, offset: u64, len: usize) void {
        const self: *TraceCache = @ptrCast(@alignCast(ctx.?));
        self.events.append(self.a, .{ .kind = .flush, .offset = offset, .len = len }) catch unreachable;
        if (self.skip_payload_flush and offset >= self.payload_offset_min) return;
        const off: usize = @intCast(offset);
        @memcpy(self.backing_shadow[off..][0..len], region[off..][0..len]);
    }

    fn onInvalidate(ctx: ?*anyopaque, region: []u8, offset: u64, len: usize) void {
        const self: *TraceCache = @ptrCast(@alignCast(ctx.?));
        self.events.append(self.a, .{ .kind = .invalidate, .offset = offset, .len = len }) catch unreachable;
        const off: usize = @intCast(offset);
        @memcpy(region[off..][0..len], self.backing_shadow[off..][0..len]);
    }

    fn onFence(ctx: ?*anyopaque) void {
        const self: *TraceCache = @ptrCast(@alignCast(ctx.?));
        self.events.append(self.a, .{ .kind = .fence, .offset = 0, .len = 0 }) catch unreachable;
    }
};

fn makeKey(seed: u8) [32]u8 {
    var out: [32]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i *% 13 +% 7));
    return out;
}

test "cxl_shm: pointer-free base-relative directory survives relocation across distinct addresses" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(4, 2048));
    const buf_a = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(buf_a);
    const buf_b = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(buf_b);

    var writer = try pool_mod.Pool.format(buf_a, 4, 1, .{});
    const lease = try writer.acquireLease(5 * std.time.ns_per_s);
    const key = makeKey(0x11);
    const vocab = makeKey(0x44);
    const payload = "lossless-bf16-kv-block-for-relocation-proof";
    const slot_idx = try writer.publish(lease, .{
        .key_hash = key,
        .vocab_fingerprint = vocab,
        .dtype = .bf16,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .total_tokens = 32,
    }, payload);
    try t.expectEqual(@as(u32, 0), slot_idx);

    @memcpy(buf_b, buf_a);
    @memset(buf_a, 0xaa);

    var reader = try pool_mod.Pool.attach(buf_b, 2, .{});
    var got: [128]u8 = undefined;
    const res = try reader.lookupAndRead(key, vocab, .{}, &got);
    try t.expectEqual(@as(u32, 0), res.slot_index);
    try t.expectEqual(@as(u64, 1), res.publish_epoch);
    try t.expectEqual(@as(u64, 0), res.payload_offset % pool_mod.cache_line_bytes);
    try t.expectEqualStrings(payload, got[0..res.payload_len]);
}

test "cxl_shm: coarse fabric lease fences competing nodes, stale epochs, and expired tokens" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(4, 1024));
    const buf = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(buf);

    var clk = pool_mod.ManualClock.init(100);
    var node1 = try pool_mod.Pool.formatWith(buf, 4, 1, .{ .clock = clk.clock() });
    var node2 = try pool_mod.Pool.attachWith(buf, 2, .{ .clock = clk.clock() });

    const lease1 = try node1.acquireLease(500);
    try t.expectEqual(@as(u64, 1), lease1.lease_epoch);
    clk.set(200);
    try t.expectError(error.LeaseHeld, node2.acquireLease(500));

    clk.set(400);
    const renewed = try node1.renewLease(lease1, 500);
    try t.expectEqual(@as(u64, 900), renewed.expires_ns);
    clk.set(850);
    try t.expectError(error.LeaseHeld, node2.acquireLease(500));

    clk.set(900);
    const lease2 = try node2.acquireLease(500);
    try t.expectEqual(@as(u64, 2), lease2.lease_epoch);

    const spec: pool_mod.PublishSpec = .{
        .key_hash = makeKey(0x22),
        .vocab_fingerprint = makeKey(0x33),
        .dtype = .bf16,
        .state_kind = .gdn_recurrent,
        .rope_style = .neox,
        .head_order = .lhdt,
        .total_tokens = 16,
    };
    clk.set(950);
    try t.expectError(error.StaleEpoch, node1.publish(renewed, spec, "stale"));
    clk.set(1_400);
    try t.expectError(error.LeaseExpired, node2.publish(lease2, spec, "expired"));

    clk.set(1_000);
    const slot = try node2.publish(lease2, spec, "fresh");
    try t.expectEqual(@as(u32, 0), slot);
    clk.set(1_050);
    try node2.releaseLease(lease2);
    clk.set(1_060);
    try t.expectError(error.StaleEpoch, node2.publish(lease2, spec, "released"));
}

test "cxl_shm: checked geometry and cache-op arithmetic reject u64 overflow in Debug and ReleaseFast" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(2, 512));
    const buf = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(buf);
    _ = try pool_mod.Pool.format(buf, 2, 1, .{});

    try t.expectError(error.OutOfBounds, pool_mod.requiredRegionBytes(std.math.maxInt(u32), std.math.maxInt(u64)));
    try t.expectError(error.OutOfBounds, pool_mod.checkedAlignUp64(std.math.maxInt(u64) - 10));
    try t.expectError(error.OutOfBounds, pool_mod.checkedByteRange(buf.len, std.math.maxInt(u64) - 63, 64));

    const ops: pool_mod.CacheOps = .{};
    try t.expectError(error.OutOfBounds, ops.flush(buf, std.math.maxInt(u64) - 63, 64));
    try t.expectError(error.OutOfBounds, ops.invalidate(buf, std.math.maxInt(u64) - 16, 64));
    try t.expectError(error.OutOfBounds, ops.flush(buf, buf.len, 1));

    var base_sb: pool_mod.Superblock = undefined;
    @memcpy(std.mem.asBytes(&base_sb), buf[0..@sizeOf(pool_mod.Superblock)]);

    // Poison dir_offset = maxInt(u64) - 63 with valid CRC: must refuse without overflow or wrap-around.
    var bad_dir = base_sb;
    bad_dir.dir_offset = std.math.maxInt(u64) - 63;
    bad_dir.header_crc32 = bad_dir.computeCrc();
    @memcpy(buf[0..@sizeOf(pool_mod.Superblock)], std.mem.asBytes(&bad_dir));
    try t.expectError(error.OutOfBounds, pool_mod.Pool.attach(buf, 2, .{}));

    // Poison slot_count = maxInt(u32) with valid CRC.
    var bad_slots = base_sb;
    bad_slots.slot_count = std.math.maxInt(u32);
    bad_slots.header_crc32 = bad_slots.computeCrc();
    @memcpy(buf[0..@sizeOf(pool_mod.Superblock)], std.mem.asBytes(&bad_slots));
    try t.expectError(error.OutOfBounds, pool_mod.Pool.attach(buf, 2, .{}));

    // Poison slab_offset + slab_bytes overflow with valid CRC.
    var bad_slab = base_sb;
    bad_slab.slab_offset = std.math.maxInt(u64) - 63;
    bad_slab.slab_bytes = 128;
    bad_slab.header_crc32 = bad_slab.computeCrc();
    @memcpy(buf[0..@sizeOf(pool_mod.Superblock)], std.mem.asBytes(&bad_slab));
    try t.expectError(error.OutOfBounds, pool_mod.Pool.attach(buf, 2, .{}));

    // Poison overlapping dir_offset < lease_end with valid CRC.
    var overlap = base_sb;
    overlap.dir_offset = @sizeOf(pool_mod.Superblock);
    overlap.header_crc32 = overlap.computeCrc();
    @memcpy(buf[0..@sizeOf(pool_mod.Superblock)], std.mem.asBytes(&overlap));
    try t.expectError(error.CorruptHeader, pool_mod.Pool.attach(buf, 2, .{}));
}

test "cxl_shm: non-coherent software flush strictly precedes epoch publish and invalidate precedes read" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(2, 1024));
    const writer_view = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(writer_view);
    const reader_view = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(reader_view);
    const fabric_mem = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(fabric_mem);
    @memset(fabric_mem, 0);
    @memset(reader_view, 0x55);

    const dir_off: u64 = @sizeOf(pool_mod.Superblock) + @sizeOf(pool_mod.LeaseRecord);
    const slab_off: u64 = dir_off + 2 * @sizeOf(pool_mod.SlotEntry);

    var trace: TraceCache = .{ .a = a, .backing_shadow = fabric_mem, .payload_offset_min = slab_off };
    defer trace.events.deinit(a);
    var controller: pool_mod.FabricLeaseController = .{};
    var clk = pool_mod.ManualClock.init(10);

    var writer = try pool_mod.Pool.formatWith(writer_view, 2, 1, .{
        .cache = trace.ops(),
        .arbiter = controller.arbiter(),
        .clock = clk.clock(),
    });
    const lease = try writer.acquireLease(1_000);
    trace.events.clearRetainingCapacity();

    const key = makeKey(0x61);
    const vocab = makeKey(0x62);
    const payload = "coherent-via-explicit-software-clwb-and-invalidate";
    clk.set(20);
    _ = try writer.publish(lease, .{
        .key_hash = key,
        .vocab_fingerprint = vocab,
        .dtype = .f16,
        .state_kind = .mla_latent,
        .rope_style = .mla_decoupled,
        .head_order = .canonical,
        .total_tokens = 8,
    }, payload);

    var payload_flush_idx: ?usize = null;
    var last_slot_flush_idx: ?usize = null;
    for (trace.events.items, 0..) |ev, i| {
        if (ev.kind == .flush and ev.offset >= slab_off) payload_flush_idx = i;
        if (ev.kind == .flush and ev.offset == dir_off) last_slot_flush_idx = i;
    }
    try t.expect(payload_flush_idx != null);
    try t.expect(last_slot_flush_idx != null);
    try t.expect(payload_flush_idx.? < last_slot_flush_idx.?);

    trace.events.clearRetainingCapacity();
    var reader = try pool_mod.Pool.attachWith(reader_view, 2, .{
        .cache = trace.ops(),
        .arbiter = controller.arbiter(),
        .clock = clk.clock(),
    });
    var out: [128]u8 = undefined;
    const res = try reader.lookupAndRead(key, vocab, .{}, &out);
    try t.expectEqualStrings(payload, out[0..res.payload_len]);

    var saw_inv_sb = false;
    var saw_inv_slot = false;
    var saw_inv_payload = false;
    for (trace.events.items) |ev| {
        if (ev.kind == .invalidate and ev.offset == 0) saw_inv_sb = true;
        if (ev.kind == .invalidate and ev.offset == dir_off) saw_inv_slot = true;
        if (ev.kind == .invalidate and ev.offset >= slab_off) saw_inv_payload = true;
    }
    try t.expect(saw_inv_sb and saw_inv_slot and saw_inv_payload);

    // Planted non-coherent fault: skipping payload flush leaves stale fabric bytes, caught by CRC.
    trace.skip_payload_flush = true;
    const key2 = makeKey(0x71);
    clk.set(30);
    _ = try writer.publish(lease, .{
        .key_hash = key2,
        .vocab_fingerprint = vocab,
        .dtype = .bf16,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .total_tokens = 8,
    }, "unflushed-dirty-cache-line-data");
    try t.expectError(error.CorruptPayload, reader.lookupAndRead(key2, vocab, .{}, &out));
}

test "cxl_shm: rejects lossy dtypes by default, CRC corruption, and integrates with XKV1 streams" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(2, 2048));
    const buf = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(buf);

    var p = try pool_mod.Pool.format(buf, 2, 1, .{});
    const lease = try p.acquireLease(5 * std.time.ns_per_s);
    const key = makeKey(0x81);
    const vocab = makeKey(0x82);

    try t.expectError(error.LossyDtypeRejected, p.publish(lease, .{
        .key_hash = key,
        .vocab_fingerprint = vocab,
        .dtype = .f8e4m3,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .total_tokens = 4,
    }, "lossy"));
    try t.expectError(error.LossyDtypeRejected, p.publish(lease, .{
        .key_hash = key,
        .vocab_fingerprint = vocab,
        .dtype = .q8_0,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .total_tokens = 4,
    }, "lossy"));

    const raw_kv = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    const xkv_wire = (try xkv1.encodeStream(a, .{
        .dtype = .bf16,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .num_layers = 2,
        .kv_heads = 2,
        .head_dim = 64,
        .total_tokens = 16,
        .vocab_fingerprint = vocab,
    }, &.{.{
        .layer_index = 0,
        .part_kind = .kv_keys,
        .dtype = .bf16,
        .token_start = 0,
        .token_count = 16,
        .payload = &raw_kv,
    }}, .{})).ok;
    defer a.free(xkv_wire);

    const idx = try p.publish(lease, .{
        .key_hash = key,
        .vocab_fingerprint = vocab,
        .dtype = .bf16,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .total_tokens = 16,
    }, xkv_wire);
    var out: [512]u8 = undefined;
    const read = try p.readByIndex(idx, .{}, &out);
    var dec = (try xkv1.decodeStream(a, out[0..read.payload_len], .{
        .vocab_fingerprint = vocab,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .num_layers = 2,
        .kv_heads = 2,
        .head_dim = 64,
    }, .{})).ok;
    defer dec.deinit(a);
    try t.expectEqualSlices(u8, &raw_kv, dec.chunks[0].payload);

    // Flip one bit in payload and confirm CRC refusal.
    buf[@intCast(read.payload_offset)] ^= 0x01;
    try t.expectError(error.CorruptPayload, p.readByIndex(idx, .{}, &out));

    // Flip one bit in slot directory and confirm slot CRC refusal.
    const dir_off: usize = @sizeOf(pool_mod.Superblock) + @sizeOf(pool_mod.LeaseRecord);
    buf[dir_off + 4] ^= 0x01;
    try t.expectError(error.CorruptSlot, p.readByIndex(idx, .{}, &out));

    // Flip one bit in superblock and confirm superblock CRC refusal.
    buf[16] ^= 0x01;
    try t.expectError(error.CorruptHeader, pool_mod.Pool.attach(buf, 3, .{}));
}

test "cxl_shm: rejects uncommitted writing slot and future publish_epoch" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(2, 512));
    const buf = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(buf);

    var p = try pool_mod.Pool.format(buf, 2, 1, .{});
    const dir_off: usize = @sizeOf(pool_mod.Superblock) + @sizeOf(pool_mod.LeaseRecord);

    var uncommitted: pool_mod.SlotEntry = .{
        .key_hash = makeKey(0x91),
        .vocab_fingerprint = makeKey(0x92),
        .payload_offset = dir_off + 2 * @sizeOf(pool_mod.SlotEntry),
        .payload_len = 8,
        .publish_epoch = 0,
        .state = @backingInt(pool_mod.SlotState.writing),
    };
    uncommitted.entry_crc32 = uncommitted.computeCrc();
    @memcpy(buf[dir_off..][0..@sizeOf(pool_mod.SlotEntry)], std.mem.asBytes(&uncommitted));
    var out: [64]u8 = undefined;
    try t.expectError(error.UncommittedEpoch, p.readByIndex(0, .{}, &out));
    const miss = p.lookupAndRead(uncommitted.key_hash, uncommitted.vocab_fingerprint, .{}, &out);
    try t.expectError(error.SlotNotFound, miss);

    // A slot claiming a future epoch beyond superblock global_epoch is refused fail-closed.
    var future = uncommitted;
    future.state = @backingInt(pool_mod.SlotState.published);
    future.publish_epoch = 99;
    future.entry_crc32 = future.computeCrc();
    @memcpy(buf[dir_off..][0..@sizeOf(pool_mod.SlotEntry)], std.mem.asBytes(&future));
    try t.expectError(error.UncommittedEpoch, p.readByIndex(0, .{}, &out));
}
