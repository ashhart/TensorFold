//! Pointer-free shared-memory wire layout and checked offset helpers for TraCT cxl_shm KV pools.
const std = @import("std");
const crc32 = @import("crc32.zig");
const xkv1 = @import("xkv1.zig");
const cache_ops = @import("cxl_cache_ops.zig");

pub const cache_line_bytes = cache_ops.cache_line_bytes;
pub const pool_magic = [8]u8{ 'T', 'F', 'C', 'X', 'L', 'K', 'V', '1' };
pub const pool_version: u32 = 1;
pub const invalid_offset: u64 = std.math.maxInt(u64);

pub const PoolError = error{
    RegionTooSmall,
    BadAlignment,
    BadMagic,
    UnsupportedVersion,
    CorruptHeader,
    CorruptLease,
    CorruptSlot,
    CorruptPayload,
    OutOfBounds,
    ArbiterRequired,
    LeaseHeld,
    LeaseMismatch,
    LeaseExpired,
    StaleEpoch,
    InvalidNodeId,
    InvalidLeaseTtl,
    LossyDtypeRejected,
    InvalidOffset,
    DirectoryFull,
    SlabFull,
    SlotNotFound,
    BufferTooSmall,
    UncommittedEpoch,
    ConcurrentModification,
    InvalidSegment,
};

pub const LeaseState = enum(u32) { free = 0, active = 1 };
pub const SlotState = enum(u32) { empty = 0, writing = 1, published = 2, evicted = 3 };

/// Fixed 128-byte pointer-free superblock at base offset 0 of a cxl_shm region.
pub const Superblock = extern struct {
    magic: [8]u8 = pool_magic,
    version: u32 = pool_version,
    cache_line_size: u32 = cache_line_bytes,
    region_bytes: u64 = 0,
    lease_offset: u64 = 0,
    dir_offset: u64 = 0,
    slab_offset: u64 = 0,
    slab_bytes: u64 = 0,
    slot_count: u32 = 0,
    flags: u32 = 0,
    slab_cursor: u64 = 0,
    global_epoch: u64 = 0,
    reserved: [44]u8 = @splat(0),
    header_crc32: u32 = 0,

    pub fn computeCrc(self: *const Superblock) u32 {
        return crc32.hash(std.mem.asBytes(self)[0..124]);
    }
};

/// Fixed 64-byte coarse fabric lease record with an atomic CAS gate at offset 56.
pub const LeaseRecord = extern struct {
    owner_node_id: u32 = 0,
    state: u32 = @backingInt(LeaseState.free),
    lease_epoch: u64 = 0,
    acquired_ns: u64 = 0,
    expires_ns: u64 = 0,
    reserved: [24]u8 = @splat(0),
    arbiter_gate: u32 = 0,
    record_crc32: u32 = 0,

    pub fn computeCrc(self: *const LeaseRecord) u32 {
        return crc32.hash(std.mem.asBytes(self)[0..56]);
    }
};

/// Fixed 128-byte cache-line-isolated directory slot using base-relative 64-bit offsets only.
pub const SlotEntry = extern struct {
    key_hash: [32]u8 = @splat(0),
    vocab_fingerprint: [32]u8 = @splat(0),
    payload_offset: u64 = invalid_offset,
    payload_len: u64 = 0,
    publish_epoch: u64 = 0,
    state: u32 = @backingInt(SlotState.empty),
    owner_node_id: u32 = 0,
    lease_epoch: u64 = 0,
    total_tokens: u32 = 0,
    tail_offset_tokens: u32 = 0,
    payload_crc32: u32 = 0,
    dtype: u8 = @backingInt(xkv1.Dtype.bf16),
    state_kind: u8 = @backingInt(xkv1.StateKind.full_attn),
    rope_style: u8 = @backingInt(xkv1.RopeStyle.neox),
    head_order: u8 = @backingInt(xkv1.HeadOrder.canonical),
    flags: u32 = 0,
    entry_crc32: u32 = 0,

    pub fn computeCrc(self: *const SlotEntry) u32 {
        return crc32.hash(std.mem.asBytes(self)[0..124]);
    }
};

pub const default_lease_offset: u64 = @sizeOf(Superblock);
pub const default_lease_gate_offset: u64 = default_lease_offset + @offsetOf(LeaseRecord, "arbiter_gate");

/// Compile-time check proving a shared-memory layout contains zero raw pointer types.
pub fn assertPointerFree(comptime T: type) void {
    switch (@typeInfo(T)) {
        .pointer => @compileError("cxl_shm shared-memory struct must not contain pointers: " ++ @typeName(T)),
        .optional => |o| assertPointerFree(o.child),
        .array => |arr| assertPointerFree(arr.child),
        .@"struct" => |s| inline for (s.field_names) |name| assertPointerFree(@FieldType(T, name)),
        .@"union" => |u| inline for (u.field_names) |name| assertPointerFree(@FieldType(T, name)),
        else => {},
    }
}

comptime {
    assertPointerFree(Superblock);
    assertPointerFree(LeaseRecord);
    assertPointerFree(SlotEntry);
    if (@sizeOf(Superblock) != 128) @compileError("Superblock must be 128 bytes");
    if (@sizeOf(LeaseRecord) != 64) @compileError("LeaseRecord must be 64 bytes");
    if (@sizeOf(SlotEntry) != 128) @compileError("SlotEntry must be 128 bytes");
    if (@offsetOf(LeaseRecord, "arbiter_gate") != 56) @compileError("LeaseRecord gate offset");
    if (@sizeOf(Superblock) % cache_line_bytes != 0) @compileError("Superblock alignment");
    if (@sizeOf(LeaseRecord) % cache_line_bytes != 0) @compileError("LeaseRecord alignment");
    if (@sizeOf(SlotEntry) % cache_line_bytes != 0) @compileError("SlotEntry alignment");
}

/// Capabilities returned to a node holding an active coarse fabric write lease.
pub const LeaseToken = struct {
    owner_node_id: u32,
    lease_epoch: u64,
    expires_ns: u64,
};

/// Optional deterministic hook invoked between payload flush and Phase-B lock acquisition.
pub const PublishHook = struct {
    ctx: ?*anyopaque = null,
    after_payload_flush: *const fn (ctx: ?*anyopaque) void,
};

/// Metadata descriptor for publishing a KV or hybrid-state payload into the shared pool.
pub const PublishSpec = struct {
    key_hash: [32]u8,
    vocab_fingerprint: [32]u8,
    dtype: xkv1.Dtype,
    state_kind: xkv1.StateKind,
    rope_style: xkv1.RopeStyle,
    head_order: xkv1.HeadOrder,
    total_tokens: u32,
    tail_offset_tokens: u32 = 0,
    policy: xkv1.Policy = .{},
};

/// Result returned from a validated non-coherent slot read.
pub const ReadResult = struct {
    slot_index: u32,
    publish_epoch: u64,
    payload_offset: u64,
    payload_len: usize,
    dtype: xkv1.Dtype,
    state_kind: xkv1.StateKind,
    rope_style: xkv1.RopeStyle,
    head_order: xkv1.HeadOrder,
    total_tokens: u32,
    tail_offset_tokens: u32,
};

/// Configuration binding a Pool handle to cache ops, fabric arbiter, node lock, and clock.
pub const PoolOptions = struct {
    cache: cache_ops.CacheOps = .{},
    arbiter: ?cache_ops.LeaseArbiter = null,
    shared_local_lock: ?*cache_ops.NodeLock = null,
    clock: cache_ops.Clock = .{},
};

/// Checked minimum backing region size in bytes for `slot_count` slots and `slab_bytes` payload bytes.
pub fn requiredRegionBytes(slot_count: u32, slab_bytes: u64) PoolError!u64 {
    if (slot_count == 0) return error.RegionTooSmall;
    const dir_off: u64 = @sizeOf(Superblock) + @sizeOf(LeaseRecord);
    const dir_bytes = std.math.mul(u64, slot_count, @sizeOf(SlotEntry)) catch return error.OutOfBounds;
    const dir_end = std.math.add(u64, dir_off, dir_bytes) catch return error.OutOfBounds;
    const slab_off = try cache_ops.checkedAlignUp64(dir_end);
    const slab_aligned = try cache_ops.checkedAlignUp64(slab_bytes);
    return std.math.add(u64, slab_off, slab_aligned) catch error.OutOfBounds;
}

/// Checked byte offset of directory slot `slot_index` validated against `sb.region_bytes`.
pub fn slotOffset(sb: Superblock, slot_index: u32) PoolError!u64 {
    if (slot_index >= sb.slot_count) return error.SlotNotFound;
    const delta = std.math.mul(u64, slot_index, @sizeOf(SlotEntry)) catch return error.OutOfBounds;
    const off = std.math.add(u64, sb.dir_offset, delta) catch return error.OutOfBounds;
    const end = std.math.add(u64, off, @sizeOf(SlotEntry)) catch return error.OutOfBounds;
    if (end > sb.region_bytes) return error.OutOfBounds;
    return off;
}

pub fn readStruct(comptime T: type, region: []const u8, offset: u64) PoolError!T {
    const r = try cache_ops.checkedByteRange(region.len, offset, @sizeOf(T));
    var out: T = undefined;
    @memcpy(std.mem.asBytes(&out), region[r.start..r.end]);
    return out;
}

pub fn writeStruct(comptime T: type, region: []u8, offset: u64, value: T) PoolError!void {
    const r = try cache_ops.checkedByteRange(region.len, offset, @sizeOf(T));
    @memcpy(region[r.start..r.end], std.mem.asBytes(&value));
}

/// Reads LeaseRecord fields and CRC without touching the concurrent atomic arbiter_gate word.
pub fn readLeaseFields(region: []const u8, offset: u64) PoolError!LeaseRecord {
    const r = try cache_ops.checkedByteRange(region.len, offset, @sizeOf(LeaseRecord));
    var out: LeaseRecord = .{};
    const dst = std.mem.asBytes(&out);
    @memcpy(dst[0..56], region[r.start..][0..56]);
    @memcpy(dst[60..64], region[r.start + 60 ..][0..4]);
    return out;
}

/// Writes LeaseRecord fields and CRC while leaving the in-region atomic arbiter_gate word untouched.
pub fn writeLeaseFields(region: []u8, offset: u64, value: LeaseRecord) PoolError!void {
    const r = try cache_ops.checkedByteRange(region.len, offset, @sizeOf(LeaseRecord));
    const src = std.mem.asBytes(&value);
    @memcpy(region[r.start..][0..56], src[0..56]);
    @memcpy(region[r.start + 60 ..][0..4], src[60..64]);
}
