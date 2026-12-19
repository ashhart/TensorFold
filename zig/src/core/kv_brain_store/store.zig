//! Atomic checksummed NVMe KV block store with torn-file-as-miss recovery, LRU/pin eviction, and split telemetry.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const envelope = @import("envelope.zig");
const key_mod = @import("key.zig");
const Writer = @import("files.zig").Writer;

pub const BlockKey = key_mod.BlockKey;
pub const BlockSeal = key_mod.BlockSeal;

pub const file_magic = envelope.file_magic;
pub const header_version = envelope.header_version;
pub const header_size = envelope.header_size;
pub const file_extension = envelope.file_extension;
pub const file_name_len = envelope.file_name_len;

pub const Config = struct {
    max_bytes: u64 = 16 * 1024 * 1024 * 1024,
    max_block_payload_bytes: usize = 64 * 1024 * 1024,
    unlink_corrupt_on_read: bool = true,
    unlink_stray_tmp_on_open: bool = true,
};

pub const Telemetry = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    corrupt_misses: u64 = 0,
    writes: u64 = 0,
    budget_skips: u64 = 0,
    evictions: u64 = 0,
    pinned_evict_skips: u64 = 0,
    stray_tmp_cleaned: u64 = 0,
    bytes_restored: u64 = 0,
    bytes_written: u64 = 0,
    bytes_evicted: u64 = 0,
    restore_ns: u64 = 0,
    write_ns: u64 = 0,
    compute_ns: u64 = 0,
};

pub const MissReason = envelope.MissReason;

pub const Hit = struct {
    allocator: Allocator,
    key: BlockKey,
    payload: []u8,
    restore_ns: u64,

    pub fn deinit(self: *Hit) void {
        self.allocator.free(self.payload);
        self.* = undefined;
    }
};

pub const GetResult = union(enum) {
    hit: Hit,
    miss: MissReason,
};

pub const PutStatus = enum {
    stored,
    already_present,
    budget_exceeded,
};

pub const EnvelopeCheck = envelope.EnvelopeCheck;

pub const RestoredBlock = struct {
    block_index: usize,
    key: BlockKey,
    payload: []u8,
    restore_ns: u64,
};

pub const PrefixRestore = struct {
    allocator: Allocator,
    blocks: std.ArrayList(RestoredBlock) = .empty,
    preserved_blocks: usize = 0,
    preserved_tokens: usize = 0,
    total_complete_blocks: usize = 0,
    total_restore_ns: u64 = 0,
    miss_reason: ?MissReason = null,

    pub fn deinit(self: *PrefixRestore) void {
        for (self.blocks.items) |block| self.allocator.free(block.payload);
        self.blocks.deinit(self.allocator);
        self.* = undefined;
    }
};

pub const PinGuard = struct {
    store: *Store,
    key: BlockKey,
    active: bool = true,

    pub fn release(self: *PinGuard) void {
        if (!self.active) return;
        _ = self.store.unpin(self.key);
        self.active = false;
    }
};

const Entry = struct {
    disk_bytes: u64,
    last_access: u64,
    pin_count: u32 = 0,
    verified: bool = false,
    unknown_size: bool = false,
};

const ScannedBlock = struct {
    key: BlockKey,
    disk_bytes: u64,
    mtime_ns: i128,
};

pub fn blockFileName(key: BlockKey) [file_name_len]u8 {
    var out: [file_name_len]u8 = undefined;
    const hex = key_mod.formatHex(key);
    @memcpy(out[0..64], &hex);
    @memcpy(out[64..], file_extension);
    return out;
}

pub const encodeHeader = envelope.encodeHeader;
pub const decodeAndVerifyEnvelope = envelope.decodeAndVerifyEnvelope;

fn elapsedNs(start: Io.Timestamp, end: Io.Timestamp) u64 {
    const delta = end.toNanoseconds() - start.toNanoseconds();
    return if (delta > 0) @intCast(delta) else 0;
}

fn scannedLessThan(_: void, a: ScannedBlock, b: ScannedBlock) bool {
    if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
    return std.mem.order(u8, &a.key, &b.key) == .lt;
}

pub const Store = struct {
    allocator: Allocator,
    io: Io,
    dir: Io.Dir,
    config: Config,
    entries: std.AutoHashMapUnmanaged(BlockKey, Entry) = .empty,
    used_bytes: u128 = 0,
    unknown_size_entries: usize = 0,
    access_clock: u64 = 0,
    writer: Writer,
    telemetry: Telemetry = .{},

    pub fn open(allocator: Allocator, io: Io, path: []const u8, config: Config) !Store {
        try Io.Dir.cwd().createDirPath(io, path);
        var dir = try Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
        errdefer dir.close(io);
        return initOpened(allocator, io, dir, config);
    }

    pub fn openAt(allocator: Allocator, io: Io, parent: Io.Dir, sub_path: []const u8, config: Config) !Store {
        try parent.createDirPath(io, sub_path);
        var dir = try parent.openDir(io, sub_path, .{ .iterate = true });
        errdefer dir.close(io);
        return initOpened(allocator, io, dir, config);
    }

    fn initOpened(allocator: Allocator, io: Io, dir: Io.Dir, config: Config) !Store {
        var self = Store{
            .allocator = allocator,
            .io = io,
            .dir = dir,
            .config = config,
            .writer = try Writer.init(io, dir),
        };
        errdefer self.writer.deinit();
        errdefer self.entries.deinit(allocator);
        try self.scanExisting();
        return self;
    }

    pub fn deinit(self: *Store) void {
        self.entries.deinit(self.allocator);
        self.writer.deinit();
        self.dir.close(self.io);
        self.* = undefined;
    }

    fn totalBytes(self: *const Store) u128 {
        return self.used_bytes + self.writer.orphan_bytes;
    }

    fn otherBytes(self: *const Store, key: BlockKey) u128 {
        return (self.used_bytes - self.entryBytes(key)) + self.writer.orphan_bytes;
    }

    /// Reports saturated usage until every retained block has a confirmed size within `u64`.
    pub fn usedBytes(self: *const Store) u64 {
        if (self.unknown_size_entries > 0) return std.math.maxInt(u64);
        const total = self.totalBytes();
        return if (total > std.math.maxInt(u64)) std.math.maxInt(u64) else @intCast(total);
    }

    pub fn blockCount(self: *const Store) usize {
        return self.entries.count();
    }

    pub fn contains(self: *const Store, key: BlockKey) bool {
        return self.entries.contains(key);
    }

    pub fn recordComputeNs(self: *Store, ns: u64) void {
        self.telemetry.compute_ns +|= ns;
    }

    pub fn pin(self: *Store, key: BlockKey) bool {
        const entry = self.entries.getPtr(key) orelse return false;
        entry.pin_count = entry.pin_count +| 1;
        return true;
    }

    pub fn unpin(self: *Store, key: BlockKey) bool {
        const entry = self.entries.getPtr(key) orelse return false;
        if (entry.pin_count == 0) return false;
        entry.pin_count -= 1;
        return true;
    }

    pub fn pinCount(self: *const Store, key: BlockKey) u32 {
        const entry = self.entries.get(key) orelse return 0;
        return entry.pin_count;
    }

    pub fn acquirePin(self: *Store, key: BlockKey) ?PinGuard {
        if (!self.pin(key)) return null;
        return .{ .store = self, .key = key, .active = true };
    }

    fn nextTick(self: *Store) u64 {
        self.access_clock += 1;
        return self.access_clock;
    }

    fn maxEnvelopeBytes(self: *const Store) usize {
        return header_size +| self.config.max_block_payload_bytes;
    }

    fn scanExisting(self: *Store) !void {
        var scanned: std.ArrayList(ScannedBlock) = .empty;
        defer scanned.deinit(self.allocator);
        var stray_names: std.ArrayList([]u8) = .empty;
        defer {
            for (stray_names.items) |name| self.allocator.free(name);
            stray_names.deinit(self.allocator);
        }
        var it = self.dir.iterate();
        while (try it.next(self.io)) |entry| {
            if (entry.kind != .file) continue;
            if (std.mem.endsWith(u8, entry.name, ".tmp")) {
                if (self.config.unlink_stray_tmp_on_open) {
                    const copy = try self.allocator.dupe(u8, entry.name);
                    errdefer self.allocator.free(copy);
                    try stray_names.append(self.allocator, copy);
                } else {
                    const stat = self.dir.statFile(self.io, entry.name, .{ .follow_symlinks = false }) catch |err| switch (err) {
                        error.FileNotFound => continue,
                        else => return err,
                    };
                    if (stat.kind != .file) continue;
                    self.writer.orphan_bytes = try std.math.add(u64, self.writer.orphan_bytes, stat.size);
                }
                continue;
            }
            if (entry.name.len != file_name_len or !std.mem.endsWith(u8, entry.name, file_extension)) continue;
            const key = key_mod.parseHex(entry.name[0..64]) catch continue;
            const stat = self.dir.statFile(self.io, entry.name, .{ .follow_symlinks = false }) catch |err| switch (err) {
                error.FileNotFound => continue,
                else => return err,
            };
            if (stat.kind != .file) continue;
            try scanned.append(self.allocator, .{
                .key = key,
                .disk_bytes = stat.size,
                .mtime_ns = @as(i128, stat.mtime.toNanoseconds()),
            });
        }
        var scanned_total: u64 = self.writer.orphan_bytes;
        for (scanned.items) |item| {
            scanned_total = try std.math.add(u64, scanned_total, item.disk_bytes);
        }
        for (stray_names.items) |tmp_name| {
            self.dir.deleteFile(self.io, tmp_name) catch |err| switch (err) {
                error.FileNotFound => continue,
                else => return err,
            };
            self.telemetry.stray_tmp_cleaned += 1;
        }
        std.mem.sort(ScannedBlock, scanned.items, {}, scannedLessThan);
        for (scanned.items) |item| {
            const gop = try self.entries.getOrPut(self.allocator, item.key);
            if (gop.found_existing) self.used_bytes -= gop.value_ptr.disk_bytes;
            gop.value_ptr.* = .{
                .disk_bytes = item.disk_bytes,
                .last_access = self.nextTick(),
                .pin_count = 0,
                .verified = false,
            };
            self.used_bytes += item.disk_bytes;
        }
        _ = self.evictToBudget();
    }

    /// Evicts cold unpinned blocks until usage fits, unlink fails, or no eligible blocks remain.
    pub fn evictToBudget(self: *Store) usize {
        var evicted: usize = 0;
        while (self.unknown_size_entries > 0 or self.totalBytes() > self.config.max_bytes) {
            if (!self.evictOneColdest(null)) break;
            evicted += 1;
        }
        return evicted;
    }

    fn evictOneColdest(self: *Store, exclude: ?BlockKey) bool {
        var victim_key: ?BlockKey = null;
        var victim_tick: u64 = std.math.maxInt(u64);
        var victim_bytes: u64 = 0;
        var saw_pinned = false;
        var coldest_pinned_tick: u64 = std.math.maxInt(u64);
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            if (exclude) |skip| {
                if (std.mem.eql(u8, &kv.key_ptr.*, &skip)) continue;
            }
            const entry = kv.value_ptr.*;
            if (entry.pin_count > 0) {
                saw_pinned = true;
                if (entry.last_access < coldest_pinned_tick) coldest_pinned_tick = entry.last_access;
                continue;
            }
            if (victim_key == null or entry.last_access < victim_tick or
                (entry.last_access == victim_tick and std.mem.order(u8, &kv.key_ptr.*, &victim_key.?) == .lt))
            {
                victim_key = kv.key_ptr.*;
                victim_tick = entry.last_access;
                victim_bytes = entry.disk_bytes;
            }
        }
        const chosen = victim_key orelse {
            if (saw_pinned) self.telemetry.pinned_evict_skips += 1;
            return false;
        };
        if (saw_pinned and coldest_pinned_tick < victim_tick) {
            self.telemetry.pinned_evict_skips += 1;
        }
        const name = blockFileName(chosen);
        if (!self.unlink(&name)) return false;
        self.forgetEntry(chosen);
        self.telemetry.evictions += 1;
        self.telemetry.bytes_evicted +|= victim_bytes;
        return true;
    }

    fn unlink(self: *Store, name: []const u8) bool {
        self.dir.deleteFile(self.io, name) catch |err| switch (err) {
            error.FileNotFound => return true,
            else => return false,
        };
        return true;
    }

    fn clearUnknown(self: *Store, entry: *Entry) void {
        if (entry.unknown_size) self.unknown_size_entries -= 1;
        entry.unknown_size = false;
    }

    fn forgetEntry(self: *Store, key: BlockKey) void {
        if (self.entries.fetchRemove(key)) |removed| {
            self.used_bytes -= removed.value.disk_bytes;
            if (removed.value.unknown_size) self.unknown_size_entries -= 1;
        }
    }

    fn removeCorrupt(self: *Store, key: BlockKey, file_name: []const u8, observed_bytes: ?u64) void {
        if (self.config.unlink_corrupt_on_read and self.unlink(file_name)) {
            self.forgetEntry(key);
            return;
        }
        self.reconcileRetained(key, file_name, observed_bytes);
    }

    fn reconcileRetained(self: *Store, key: BlockKey, file_name: []const u8, observed_bytes: ?u64) void {
        var unknown_size = false;
        const disk_bytes = observed_bytes orelse blk: {
            const stat = self.dir.statFile(self.io, file_name, .{ .follow_symlinks = false }) catch |err| switch (err) {
                error.FileNotFound => {
                    self.forgetEntry(key);
                    return;
                },
                else => {
                    unknown_size = true;
                    break :blk self.entryBytes(key);
                },
            };
            if (stat.kind != .file) {
                unknown_size = true;
                break :blk self.entryBytes(key);
            }
            break :blk stat.size;
        };
        const indexed = self.entries.getOrPutAssumeCapacity(key);
        const entry = indexed.value_ptr;
        if (indexed.found_existing) {
            self.used_bytes -= entry.disk_bytes;
            self.clearUnknown(entry);
        } else entry.* = .{ .disk_bytes = 0, .last_access = self.nextTick() };
        entry.disk_bytes = disk_bytes;
        entry.verified = false;
        entry.unknown_size = unknown_size;
        self.used_bytes += disk_bytes;
        if (unknown_size) self.unknown_size_entries += 1;
    }

    fn entryBytes(self: *const Store, key: BlockKey) u64 {
        return if (self.entries.get(key)) |e| e.disk_bytes else 0;
    }

    /// Persists one content-addressed KV block via tmp write + fsync + close + atomic rename under `max_bytes`.
    pub fn put(self: *Store, key: BlockKey, payload: []const u8) !PutStatus {
        if (self.writer.cleanup_failed) return error.TempCleanupFailed;
        if (payload.len > self.config.max_block_payload_bytes) return error.PayloadTooLarge;
        const disk_bytes = std.math.add(u64, header_size, @as(u64, @intCast(payload.len))) catch return error.PayloadTooLarge;
        if (self.config.max_bytes == 0) {
            _ = self.evictToBudget();
            self.telemetry.budget_skips += 1;
            return .budget_exceeded;
        }
        const replacing_unknown = if (self.entries.get(key)) |e| e.unknown_size else false;
        if (self.unknown_size_entries > @intFromBool(replacing_unknown)) {
            self.telemetry.budget_skips += 1;
            return .budget_exceeded;
        }
        if (self.entries.getPtr(key)) |existing| {
            if (existing.verified and existing.disk_bytes == disk_bytes) {
                existing.last_access = self.nextTick();
                return .already_present;
            }
        }
        if (disk_bytes > self.config.max_bytes) {
            self.telemetry.budget_skips += 1;
            return .budget_exceeded;
        }
        while (self.otherBytes(key) + disk_bytes > self.config.max_bytes) {
            if (!self.evictOneColdest(key)) {
                self.telemetry.budget_skips += 1;
                return .budget_exceeded;
            }
        }
        if (!self.entries.contains(key)) try self.entries.ensureUnusedCapacity(self.allocator, 1);
        const start = Io.Clock.awake.now(self.io);
        const header = encodeHeader(key, payload);
        const final_name = blockFileName(key);
        const hex = key_mod.formatHex(key);
        try self.writer.write(&hex, &final_name, &header, payload);
        const tick = self.nextTick();
        const prev_bytes = self.entryBytes(key);
        const prev_pins: u32 = if (self.entries.get(key)) |e| e.pin_count else 0;
        if (self.entries.getPtr(key)) |entry| self.clearUnknown(entry);
        self.entries.putAssumeCapacity(key, .{
            .disk_bytes = disk_bytes,
            .last_access = tick,
            .pin_count = prev_pins,
            .verified = true,
        });
        self.used_bytes = (self.used_bytes - prev_bytes) + disk_bytes;
        const end = Io.Clock.awake.now(self.io);
        self.telemetry.writes += 1;
        self.telemetry.bytes_written +|= disk_bytes;
        self.telemetry.write_ns +|= elapsedNs(start, end);
        return .stored;
    }

    /// Loads and verifies one KV block; any truncated, torn, bad-magic, or checksum-bad file returns a clean miss.
    pub fn get(self: *Store, allocator: Allocator, key: BlockKey) Allocator.Error!GetResult {
        if (!self.entries.contains(key)) try self.entries.ensureUnusedCapacity(self.allocator, 1);
        const start = Io.Clock.awake.now(self.io);
        const final_name = blockFileName(key);
        const raw = self.dir.readFileAlloc(self.io, &final_name, allocator, .limited(self.maxEnvelopeBytes())) catch |err| {
            if (err == error.OutOfMemory) {
                self.reconcileRetained(key, &final_name, null);
                return error.OutOfMemory;
            }
            const reason: MissReason = switch (err) {
                error.FileNotFound => blk: {
                    self.forgetEntry(key);
                    break :blk .not_found;
                },
                error.StreamTooLong => blk: {
                    self.removeCorrupt(key, &final_name, null);
                    self.telemetry.corrupt_misses += 1;
                    break :blk .oversized_file;
                },
                else => blk: {
                    self.reconcileRetained(key, &final_name, null);
                    break :blk .io_error;
                },
            };
            self.telemetry.misses += 1;
            self.telemetry.restore_ns +|= elapsedNs(start, Io.Clock.awake.now(self.io));
            return .{ .miss = reason };
        };
        defer allocator.free(raw);
        switch (decodeAndVerifyEnvelope(raw, key)) {
            .ok => |verified_payload| {
                const owned = try allocator.dupe(u8, verified_payload);
                errdefer allocator.free(owned);
                const tick = self.nextTick();
                if (self.entries.getPtr(key)) |entry| {
                    const prev_bytes = entry.disk_bytes;
                    self.clearUnknown(entry);
                    entry.last_access = tick;
                    entry.disk_bytes = @intCast(raw.len);
                    entry.verified = true;
                    self.used_bytes = (self.used_bytes - prev_bytes) + entry.disk_bytes;
                } else {
                    self.entries.putAssumeCapacity(key, .{
                        .disk_bytes = @intCast(raw.len),
                        .last_access = tick,
                        .pin_count = 0,
                        .verified = true,
                    });
                    self.used_bytes += @as(u64, @intCast(raw.len));
                }
                const restore_ns = elapsedNs(start, Io.Clock.awake.now(self.io));
                self.telemetry.hits += 1;
                self.telemetry.bytes_restored +|= owned.len;
                self.telemetry.restore_ns +|= restore_ns;
                return .{ .hit = .{
                    .allocator = allocator,
                    .key = key,
                    .payload = owned,
                    .restore_ns = restore_ns,
                } };
            },
            .err => |reason| {
                self.removeCorrupt(key, &final_name, @intCast(raw.len));
                self.telemetry.misses += 1;
                self.telemetry.corrupt_misses += 1;
                self.telemetry.restore_ns +|= elapsedNs(start, Io.Clock.awake.now(self.io));
                return .{ .miss = reason };
            },
        }
    }

    /// Walks the chained keys for `tokens` and restores every contiguous valid prefix block until the first miss.
    pub fn restorePrefixChain(
        self: *Store,
        allocator: Allocator,
        seal: BlockSeal,
        tokens: []const u32,
    ) !PrefixRestore {
        try seal.validate();
        const stride: usize = seal.block_tokens;
        const total_complete = tokens.len / stride;
        var out = PrefixRestore{
            .allocator = allocator,
            .total_complete_blocks = total_complete,
        };
        errdefer out.deinit();
        var parent = key_mod.root_parent_key;
        for (0..total_complete) |block_idx| {
            const start = block_idx * stride;
            const block_key = try key_mod.deriveBlockKey(seal, parent, tokens[start .. start + stride]);
            switch (try self.get(allocator, block_key)) {
                .hit => |hit_val| {
                    errdefer allocator.free(hit_val.payload);
                    try out.blocks.append(allocator, .{
                        .block_index = block_idx,
                        .key = block_key,
                        .payload = hit_val.payload,
                        .restore_ns = hit_val.restore_ns,
                    });
                    out.preserved_blocks += 1;
                    out.preserved_tokens += stride;
                    out.total_restore_ns +|= hit_val.restore_ns;
                    parent = block_key;
                },
                .miss => |reason| {
                    out.miss_reason = reason;
                    break;
                },
            }
        }
        return out;
    }
};
