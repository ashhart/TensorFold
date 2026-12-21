//! TraCT non-coherent shared-memory KV pool (cxl_shm): pointer-free offsets, fenced leases, software cache sync.
const std = @import("std");
const crc32 = @import("crc32.zig");
const xkv1 = @import("xkv1.zig");
const cache_ops = @import("cxl_cache_ops.zig");
const layout = @import("cxl_layout.zig");

pub const cache_line_bytes = cache_ops.cache_line_bytes;
pub const Clock = cache_ops.Clock;
pub const monotonicNowNs = cache_ops.monotonicNowNs;
pub const ManualClock = cache_ops.ManualClock;
pub const CacheOps = cache_ops.CacheOps;
pub const NodeLock = cache_ops.NodeLock;
pub const LeaseArbiter = cache_ops.LeaseArbiter;
pub const FabricLeaseController = cache_ops.FabricLeaseController;
pub const hwFlush = cache_ops.hwFlush;
pub const hwInvalidate = cache_ops.hwInvalidate;
pub const hwFence = cache_ops.hwFence;
pub const x86HasClwb = cache_ops.x86HasClwb;
pub const checkedAlignUp64 = cache_ops.checkedAlignUp64;
pub const checkedByteRange = cache_ops.checkedByteRange;

pub const pool_magic = layout.pool_magic;
pub const pool_version = layout.pool_version;
pub const invalid_offset = layout.invalid_offset;
pub const PoolError = layout.PoolError;
pub const LeaseState = layout.LeaseState;
pub const SlotState = layout.SlotState;
pub const Superblock = layout.Superblock;
pub const LeaseRecord = layout.LeaseRecord;
pub const SlotEntry = layout.SlotEntry;
pub const assertPointerFree = layout.assertPointerFree;
pub const LeaseToken = layout.LeaseToken;
pub const PublishHook = layout.PublishHook;
pub const PublishSpec = layout.PublishSpec;
pub const ReadResult = layout.ReadResult;
pub const PoolOptions = layout.PoolOptions;
pub const requiredRegionBytes = layout.requiredRegionBytes;

fn resolveArbiter(cache: CacheOps, arbiter: ?LeaseArbiter) PoolError!LeaseArbiter {
    if (arbiter) |arb| {
        if (!cache.isCoherentView() and !arb.is_fabric_wide) return error.ArbiterRequired;
        return arb;
    }
    if (!cache.isCoherentView()) return error.ArbiterRequired;
    return LeaseArbiter.in_region_cas;
}

/// Node-side handle over a flat 64-byte-aligned non-coherent shared-memory KV region.
pub const Pool = struct {
    region: []align(cache_line_bytes) u8,
    node_id: u32,
    local_lock_storage: NodeLock = .{},
    shared_local_lock: ?*NodeLock = null,
    cache: CacheOps = .{},
    arbiter: LeaseArbiter = LeaseArbiter.in_region_cas,
    clock: Clock = .{},

    fn localLock(self: *Pool) *NodeLock {
        return self.shared_local_lock orelse &self.local_lock_storage;
    }

    /// Formats a fresh coherent shared-memory region; non-coherent cache ops require formatWith + arbiter.
    pub fn format(
        region: []align(cache_line_bytes) u8,
        slot_count: u32,
        node_id: u32,
        cache: CacheOps,
    ) PoolError!Pool {
        return formatWith(region, slot_count, node_id, .{ .cache = cache });
    }

    /// Formats a fresh shared-memory region with explicit cache ops, fabric arbiter, local lock, and clock.
    pub fn formatWith(
        region: []align(cache_line_bytes) u8,
        slot_count: u32,
        node_id: u32,
        opts: PoolOptions,
    ) PoolError!Pool {
        if (node_id == 0) return error.InvalidNodeId;
        const arbiter = try resolveArbiter(opts.cache, opts.arbiter);
        const min_bytes = try requiredRegionBytes(slot_count, cache_line_bytes);
        if (region.len < min_bytes) return error.RegionTooSmall;
        const dir_off: u64 = @sizeOf(Superblock) + @sizeOf(LeaseRecord);
        const dir_bytes = std.math.mul(u64, slot_count, @sizeOf(SlotEntry)) catch return error.OutOfBounds;
        const dir_end = std.math.add(u64, dir_off, dir_bytes) catch return error.OutOfBounds;
        const slab_off = try checkedAlignUp64(dir_end);
        const slab_bytes = (@as(u64, region.len) - slab_off) & ~@as(u64, cache_line_bytes - 1);
        const slab_off_usize = std.math.cast(usize, slab_off) orelse return error.OutOfBounds;
        @memset(region[0..slab_off_usize], 0);

        var sb: Superblock = .{
            .region_bytes = region.len,
            .lease_offset = layout.default_lease_offset,
            .dir_offset = dir_off,
            .slab_offset = slab_off,
            .slab_bytes = slab_bytes,
            .slot_count = slot_count,
            .slab_cursor = 0,
            .global_epoch = 0,
        };
        sb.header_crc32 = sb.computeCrc();
        try layout.writeStruct(Superblock, region, 0, sb);

        var lease: LeaseRecord = .{};
        lease.record_crc32 = lease.computeCrc();
        try layout.writeStruct(LeaseRecord, region, sb.lease_offset, lease);

        var empty_slot: SlotEntry = .{};
        empty_slot.entry_crc32 = empty_slot.computeCrc();
        for (0..slot_count) |i| {
            const off = try layout.slotOffset(sb, @intCast(i));
            try layout.writeStruct(SlotEntry, region, off, empty_slot);
        }

        try opts.cache.flush(region, 0, slab_off_usize);
        opts.cache.fence();
        return .{
            .region = region,
            .node_id = node_id,
            .shared_local_lock = opts.shared_local_lock,
            .cache = opts.cache,
            .arbiter = arbiter,
            .clock = opts.clock,
        };
    }

    /// Attaches to an already formatted coherent region; non-coherent ops require attachWith + arbiter.
    pub fn attach(region: []align(cache_line_bytes) u8, node_id: u32, cache: CacheOps) PoolError!Pool {
        return attachWith(region, node_id, .{ .cache = cache });
    }

    /// Attaches to an already formatted cxl_shm region with explicit cache ops, arbiter, lock, and clock.
    pub fn attachWith(region: []align(cache_line_bytes) u8, node_id: u32, opts: PoolOptions) PoolError!Pool {
        if (node_id == 0) return error.InvalidNodeId;
        const arbiter = try resolveArbiter(opts.cache, opts.arbiter);
        if (region.len < @sizeOf(Superblock) + @sizeOf(LeaseRecord)) return error.RegionTooSmall;
        var p: Pool = .{
            .region = region,
            .node_id = node_id,
            .shared_local_lock = opts.shared_local_lock,
            .cache = opts.cache,
            .arbiter = arbiter,
            .clock = opts.clock,
        };
        _ = try p.readSuperblock();
        return p;
    }

    /// Atomically acquires the coarse fabric write lease if free or expired; refuses while any lease is active.
    pub fn acquireLease(self: *Pool, ttl_ns: u64) PoolError!LeaseToken {
        if (ttl_ns == 0) return error.InvalidLeaseTtl;
        self.localLock().lock();
        defer self.localLock().unlock();
        try self.arbiter.lock(self.region, layout.default_lease_gate_offset);
        defer self.arbiter.unlock(self.region, layout.default_lease_gate_offset);

        const now_ns = self.clock.nowNs();
        const sb = try self.readSuperblock();
        const cur = try self.readLease(sb.lease_offset);
        if (cur.state == @backingInt(LeaseState.active) and now_ns < cur.expires_ns) {
            return error.LeaseHeld;
        }
        const next_epoch = std.math.add(u64, cur.lease_epoch, 1) catch return error.OutOfBounds;
        const expires = std.math.add(u64, now_ns, ttl_ns) catch std.math.maxInt(u64);
        var updated: LeaseRecord = .{
            .owner_node_id = self.node_id,
            .state = @backingInt(LeaseState.active),
            .lease_epoch = next_epoch,
            .acquired_ns = now_ns,
            .expires_ns = expires,
        };
        updated.record_crc32 = updated.computeCrc();
        try layout.writeLeaseFields(self.region, sb.lease_offset, updated);
        try self.cache.flush(self.region, sb.lease_offset, @sizeOf(LeaseRecord));
        self.cache.fence();
        return .{ .owner_node_id = self.node_id, .lease_epoch = next_epoch, .expires_ns = expires };
    }

    /// Atomically renews an active lease held by this node and flushes the extended expiry.
    pub fn renewLease(self: *Pool, token: LeaseToken, ttl_ns: u64) PoolError!LeaseToken {
        if (ttl_ns == 0) return error.InvalidLeaseTtl;
        self.localLock().lock();
        defer self.localLock().unlock();
        try self.arbiter.lock(self.region, layout.default_lease_gate_offset);
        defer self.arbiter.unlock(self.region, layout.default_lease_gate_offset);

        const now_ns = self.clock.nowNs();
        const sb = try self.readSuperblock();
        _ = try self.verifyLeaseLocked(sb.lease_offset, token, now_ns);
        const expires = std.math.add(u64, now_ns, ttl_ns) catch std.math.maxInt(u64);
        var updated: LeaseRecord = .{
            .owner_node_id = self.node_id,
            .state = @backingInt(LeaseState.active),
            .lease_epoch = token.lease_epoch,
            .acquired_ns = now_ns,
            .expires_ns = expires,
        };
        updated.record_crc32 = updated.computeCrc();
        try layout.writeLeaseFields(self.region, sb.lease_offset, updated);
        try self.cache.flush(self.region, sb.lease_offset, @sizeOf(LeaseRecord));
        self.cache.fence();
        return .{ .owner_node_id = self.node_id, .lease_epoch = token.lease_epoch, .expires_ns = expires };
    }

    /// Atomically releases an active lease held by this node while preserving monotonic lease_epoch.
    pub fn releaseLease(self: *Pool, token: LeaseToken) PoolError!void {
        self.localLock().lock();
        defer self.localLock().unlock();
        try self.arbiter.lock(self.region, layout.default_lease_gate_offset);
        defer self.arbiter.unlock(self.region, layout.default_lease_gate_offset);

        const now_ns = self.clock.nowNs();
        const sb = try self.readSuperblock();
        _ = try self.verifyLeaseLocked(sb.lease_offset, token, now_ns);
        var released: LeaseRecord = .{
            .owner_node_id = 0,
            .state = @backingInt(LeaseState.free),
            .lease_epoch = token.lease_epoch,
            .acquired_ns = 0,
            .expires_ns = 0,
        };
        released.record_crc32 = released.computeCrc();
        try layout.writeLeaseFields(self.region, sb.lease_offset, released);
        try self.cache.flush(self.region, sb.lease_offset, @sizeOf(LeaseRecord));
        self.cache.fence();
    }

    /// Publishes payload into a 64B-aligned slab range with fresh Phase-B commit-time lease fencing.
    pub fn publish(
        self: *Pool,
        token: LeaseToken,
        spec: PublishSpec,
        payload: []const u8,
    ) PoolError!u32 {
        return self.publishFenced(token, spec, payload, null);
    }

    /// Two-phase fenced publish: reserves slot/slab, flushes payload, then samples fresh time inside Phase B.
    pub fn publishFenced(
        self: *Pool,
        token: LeaseToken,
        spec: PublishSpec,
        payload: []const u8,
        hook: ?PublishHook,
    ) PoolError!u32 {
        if (!spec.dtype.isLossless() and !spec.policy.allow_lossy) return error.LossyDtypeRejected;
        if (spec.tail_offset_tokens > spec.total_tokens) return error.InvalidSegment;
        const aligned_len = @max(@as(u64, cache_line_bytes), try checkedAlignUp64(payload.len));
        const p_aligned = std.math.cast(usize, aligned_len) orelse return error.OutOfBounds;

        // Phase A: reserve slot and disjoint slab range atomically under fabric lease arbiter.
        var slot_idx: u32 = 0;
        var slot_off: u64 = 0;
        var payload_off: u64 = 0;
        var staging: SlotEntry = undefined;
        {
            self.localLock().lock();
            defer self.localLock().unlock();
            try self.arbiter.lock(self.region, layout.default_lease_gate_offset);
            defer self.arbiter.unlock(self.region, layout.default_lease_gate_offset);

            const phase_a_ns = self.clock.nowNs();
            var sb = try self.readSuperblock();
            _ = try self.verifyLeaseLocked(sb.lease_offset, token, phase_a_ns);
            slot_idx = try self.findFreeSlotLocked(sb, token.lease_epoch);
            if (aligned_len > sb.slab_bytes - sb.slab_cursor) return error.SlabFull;
            payload_off = std.math.add(u64, sb.slab_offset, sb.slab_cursor) catch return error.OutOfBounds;
            _ = try checkedByteRange(self.region.len, payload_off, p_aligned);
            slot_off = try layout.slotOffset(sb, slot_idx);

            staging = .{
                .key_hash = spec.key_hash,
                .vocab_fingerprint = spec.vocab_fingerprint,
                .payload_offset = payload_off,
                .payload_len = payload.len,
                .publish_epoch = 0,
                .state = @backingInt(SlotState.writing),
                .owner_node_id = self.node_id,
                .lease_epoch = token.lease_epoch,
                .total_tokens = spec.total_tokens,
                .tail_offset_tokens = spec.tail_offset_tokens,
                .payload_crc32 = 0,
                .dtype = @backingInt(spec.dtype),
                .state_kind = @backingInt(spec.state_kind),
                .rope_style = @backingInt(spec.rope_style),
                .head_order = @backingInt(spec.head_order),
            };
            staging.entry_crc32 = staging.computeCrc();
            sb.slab_cursor = std.math.add(u64, sb.slab_cursor, aligned_len) catch return error.OutOfBounds;
            sb.header_crc32 = sb.computeCrc();

            try layout.writeStruct(SlotEntry, self.region, slot_off, staging);
            try self.cache.flush(self.region, slot_off, @sizeOf(SlotEntry));
            try layout.writeStruct(Superblock, self.region, 0, sb);
            try self.cache.flush(self.region, 0, @sizeOf(Superblock));
            self.cache.fence();
        }

        // Write and flush payload lines outside the coarse arbiter to avoid stalling peers.
        const pr = try checkedByteRange(self.region.len, payload_off, p_aligned);
        @memset(self.region[pr.start..pr.end], 0);
        if (payload.len > 0) @memcpy(self.region[pr.start..][0..payload.len], payload);
        try self.cache.flush(self.region, payload_off, p_aligned);
        self.cache.fence();

        if (hook) |h| h.after_payload_flush(h.ctx);

        // Phase B: acquire locks first, then sample fresh commit_ns inside the critical section.
        self.localLock().lock();
        defer self.localLock().unlock();
        try self.arbiter.lock(self.region, layout.default_lease_gate_offset);
        defer self.arbiter.unlock(self.region, layout.default_lease_gate_offset);

        const commit_ns = self.clock.nowNs();
        var sb = try self.readSuperblock();
        _ = self.verifyLeaseLocked(sb.lease_offset, token, commit_ns) catch |err| {
            self.abortWritingSlotLocked(slot_off, token.lease_epoch, payload_off);
            return err;
        };
        const cur_slot = try self.readSlot(slot_off);
        if (cur_slot.state != @backingInt(SlotState.writing) or
            cur_slot.owner_node_id != self.node_id or
            cur_slot.lease_epoch != token.lease_epoch or
            cur_slot.payload_offset != payload_off)
        {
            return error.StaleEpoch;
        }

        const next_epoch = std.math.add(u64, sb.global_epoch, 1) catch return error.OutOfBounds;
        sb.global_epoch = next_epoch;
        sb.header_crc32 = sb.computeCrc();

        var published = staging;
        published.state = @backingInt(SlotState.published);
        published.publish_epoch = next_epoch;
        published.payload_crc32 = crc32.hash(payload);
        published.entry_crc32 = published.computeCrc();

        try layout.writeStruct(Superblock, self.region, 0, sb);
        try self.cache.flush(self.region, 0, @sizeOf(Superblock));
        self.cache.fence();

        try layout.writeStruct(SlotEntry, self.region, slot_off, published);
        try self.cache.flush(self.region, slot_off, @sizeOf(SlotEntry));
        self.cache.fence();
        return slot_idx;
    }

    /// Invalidates directory and payload cache lines before reading and validates CRC, epoch, and dtype.
    pub fn lookupAndRead(
        self: *Pool,
        key_hash: [32]u8,
        vocab_fingerprint: [32]u8,
        policy: xkv1.Policy,
        out_buf: []u8,
    ) PoolError!ReadResult {
        const sb = try self.readSuperblock();
        var matched_idx: ?u32 = null;
        var matched_entry: SlotEntry = undefined;
        for (0..sb.slot_count) |i| {
            const off = try layout.slotOffset(sb, @intCast(i));
            const entry = try self.readSlot(off);
            if (entry.state != @backingInt(SlotState.published)) continue;
            if (std.mem.eql(u8, &entry.key_hash, &key_hash) and
                std.mem.eql(u8, &entry.vocab_fingerprint, &vocab_fingerprint))
            {
                matched_idx = @intCast(i);
                matched_entry = entry;
                break;
            }
        }
        const idx = matched_idx orelse return error.SlotNotFound;
        return self.readSlotPayload(sb, idx, matched_entry, policy, out_buf);
    }

    /// Reads an explicit slot index with pre-read cache invalidation and post-read epoch verification.
    pub fn readByIndex(
        self: *Pool,
        slot_index: u32,
        policy: xkv1.Policy,
        out_buf: []u8,
    ) PoolError!ReadResult {
        const sb = try self.readSuperblock();
        const off = try layout.slotOffset(sb, slot_index);
        const entry = try self.readSlot(off);
        if (entry.state != @backingInt(SlotState.published)) return error.UncommittedEpoch;
        return self.readSlotPayload(sb, slot_index, entry, policy, out_buf);
    }

    fn readSlotPayload(
        self: *Pool,
        sb: Superblock,
        slot_index: u32,
        entry: SlotEntry,
        policy: xkv1.Policy,
        out_buf: []u8,
    ) PoolError!ReadResult {
        if (entry.publish_epoch == 0 or entry.publish_epoch > sb.global_epoch) return error.UncommittedEpoch;
        const dtype = std.enums.fromInt(xkv1.Dtype, entry.dtype) orelse return error.CorruptSlot;
        if (!dtype.isLossless() and !policy.allow_lossy) return error.LossyDtypeRejected;
        const state_kind = std.enums.fromInt(xkv1.StateKind, entry.state_kind) orelse return error.CorruptSlot;
        const rope_style = std.enums.fromInt(xkv1.RopeStyle, entry.rope_style) orelse return error.CorruptSlot;
        const head_order = std.enums.fromInt(xkv1.HeadOrder, entry.head_order) orelse return error.CorruptSlot;

        const slab_end = std.math.add(u64, sb.slab_offset, sb.slab_bytes) catch return error.OutOfBounds;
        const payload_end = std.math.add(u64, entry.payload_offset, entry.payload_len) catch return error.OutOfBounds;
        const inv_u64 = @max(@as(u64, cache_line_bytes), try checkedAlignUp64(entry.payload_len));
        const inv_end = std.math.add(u64, entry.payload_offset, inv_u64) catch return error.OutOfBounds;
        if (entry.payload_offset < sb.slab_offset or
            (entry.payload_offset % cache_line_bytes) != 0 or
            payload_end > slab_end or inv_end > slab_end)
        {
            return error.OutOfBounds;
        }
        const plen = std.math.cast(usize, entry.payload_len) orelse return error.BufferTooSmall;
        const inv_len = std.math.cast(usize, inv_u64) orelse return error.OutOfBounds;
        if (out_buf.len < plen) return error.BufferTooSmall;

        try self.cache.invalidate(self.region, entry.payload_offset, inv_len);
        self.cache.fence();

        const pr = try checkedByteRange(self.region.len, entry.payload_offset, plen);
        if (plen > 0) @memcpy(out_buf[0..plen], self.region[pr.start..pr.end]);
        if (crc32.hash(out_buf[0..plen]) != entry.payload_crc32) return error.CorruptPayload;

        const recheck = try self.readSlot(try layout.slotOffset(sb, slot_index));
        if (recheck.state != @backingInt(SlotState.published) or recheck.publish_epoch != entry.publish_epoch) {
            return error.ConcurrentModification;
        }
        return .{
            .slot_index = slot_index,
            .publish_epoch = entry.publish_epoch,
            .payload_offset = entry.payload_offset,
            .payload_len = plen,
            .dtype = dtype,
            .state_kind = state_kind,
            .rope_style = rope_style,
            .head_order = head_order,
            .total_tokens = entry.total_tokens,
            .tail_offset_tokens = entry.tail_offset_tokens,
        };
    }

    fn readSuperblock(self: *Pool) PoolError!Superblock {
        try self.cache.invalidate(self.region, 0, @sizeOf(Superblock));
        self.cache.fence();
        const sb = try layout.readStruct(Superblock, self.region, 0);
        if (!std.mem.eql(u8, &sb.magic, &pool_magic)) return error.BadMagic;
        if (sb.version != pool_version) return error.UnsupportedVersion;
        if (sb.cache_line_size != cache_line_bytes) return error.CorruptHeader;
        if (sb.header_crc32 != sb.computeCrc()) return error.CorruptHeader;
        if (sb.slot_count == 0 or sb.region_bytes > self.region.len) return error.OutOfBounds;
        if (sb.lease_offset != layout.default_lease_offset) return error.CorruptHeader;
        const lease_end = std.math.add(u64, sb.lease_offset, @sizeOf(LeaseRecord)) catch return error.OutOfBounds;
        if (sb.dir_offset < lease_end or (sb.dir_offset % cache_line_bytes) != 0) return error.CorruptHeader;
        const dir_bytes = std.math.mul(u64, sb.slot_count, @sizeOf(SlotEntry)) catch return error.OutOfBounds;
        const dir_end = std.math.add(u64, sb.dir_offset, dir_bytes) catch return error.OutOfBounds;
        if (dir_end > sb.region_bytes) return error.OutOfBounds;
        const min_slab = try checkedAlignUp64(dir_end);
        if (sb.slab_offset < min_slab or (sb.slab_offset % cache_line_bytes) != 0) return error.CorruptHeader;
        const slab_end = std.math.add(u64, sb.slab_offset, sb.slab_bytes) catch return error.OutOfBounds;
        if (slab_end > sb.region_bytes) return error.OutOfBounds;
        if (sb.slab_cursor > sb.slab_bytes or (sb.slab_cursor % cache_line_bytes) != 0) return error.CorruptHeader;
        return sb;
    }

    fn readLease(self: *Pool, lease_offset: u64) PoolError!LeaseRecord {
        try self.cache.invalidate(self.region, lease_offset, @sizeOf(LeaseRecord));
        self.cache.fence();
        const lease = try layout.readLeaseFields(self.region, lease_offset);
        if (lease.record_crc32 != lease.computeCrc()) return error.CorruptLease;
        return lease;
    }

    fn readSlot(self: *Pool, slot_offset: u64) PoolError!SlotEntry {
        try self.cache.invalidate(self.region, slot_offset, @sizeOf(SlotEntry));
        self.cache.fence();
        const entry = try layout.readStruct(SlotEntry, self.region, slot_offset);
        if (entry.entry_crc32 != entry.computeCrc()) return error.CorruptSlot;
        return entry;
    }

    fn verifyLeaseLocked(self: *Pool, lease_offset: u64, token: LeaseToken, now_ns: u64) PoolError!LeaseRecord {
        const cur = try self.readLease(lease_offset);
        if (cur.state != @backingInt(LeaseState.active)) return error.StaleEpoch;
        if (cur.lease_epoch != token.lease_epoch) return error.StaleEpoch;
        if (cur.owner_node_id != self.node_id or cur.owner_node_id != token.owner_node_id) {
            return error.StaleEpoch;
        }
        if (now_ns >= cur.expires_ns or now_ns >= token.expires_ns) return error.LeaseExpired;
        return cur;
    }

    fn abortWritingSlotLocked(self: *Pool, slot_off: u64, lease_epoch: u64, payload_off: u64) void {
        const cur = self.readSlot(slot_off) catch return;
        if (cur.state != @backingInt(SlotState.writing) or
            cur.owner_node_id != self.node_id or
            cur.lease_epoch != lease_epoch or
            cur.payload_offset != payload_off)
        {
            return;
        }
        var evicted: SlotEntry = .{
            .state = @backingInt(SlotState.evicted),
            .owner_node_id = self.node_id,
            .lease_epoch = lease_epoch,
        };
        evicted.entry_crc32 = evicted.computeCrc();
        layout.writeStruct(SlotEntry, self.region, slot_off, evicted) catch return;
        self.cache.flush(self.region, slot_off, @sizeOf(SlotEntry)) catch return;
        self.cache.fence();
    }

    fn findFreeSlotLocked(self: *Pool, sb: Superblock, active_lease_epoch: u64) PoolError!u32 {
        var stale_writing: ?u32 = null;
        for (0..sb.slot_count) |i| {
            const off = try layout.slotOffset(sb, @intCast(i));
            const entry = try self.readSlot(off);
            if (entry.state == @backingInt(SlotState.empty) or entry.state == @backingInt(SlotState.evicted)) {
                return @intCast(i);
            }
            if (stale_writing == null and
                entry.state == @backingInt(SlotState.writing) and
                entry.lease_epoch < active_lease_epoch)
            {
                stale_writing = @intCast(i);
            }
        }
        return stale_writing orelse error.DirectoryFull;
    }
};
