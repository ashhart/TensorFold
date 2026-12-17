//! Cross-restart persistent NVMe KV block store with atomic rename, bounded LRU/pin eviction and audit telemetry.
const std = @import("std");
const files = @import("files.zig");
const merkle = @import("merkle.zig");
const manifest = @import("manifest.zig");

const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const Digest = merkle.Digest;
pub const ModelSeal = merkle.ModelSeal;
pub const BlockKey = merkle.BlockKey;
pub const BlockHeader = manifest.BlockHeader;

pub const block_filename_len = files.block_filename_len;
pub const blockFileName = files.blockFileName;
pub const joinStorePath = files.joinStorePath;
const manifest_filename = "manifest.json";

pub const StoreConfig = struct {
    max_bytes: u64,
};

pub const RestoreOptions = struct {
    bypass_cache: bool = false,
};

pub const PutOutcome = enum {
    stored,
    present,
    disabled,
    too_large,
    no_room,
};

/// Separate counters for verified cache-restore throughput versus cold, corrupt, stale and bypassed misses.
pub const Telemetry = struct {
    restore_hits: u64 = 0,
    restore_bytes: u64 = 0,
    restore_ns: u64 = 0,
    cold_misses: u64 = 0,
    corrupt_misses: u64 = 0,
    stale_misses: u64 = 0,
    bypass_misses: u64 = 0,
    stored_blocks: u64 = 0,
    stored_bytes: u64 = 0,
    evicted_blocks: u64 = 0,
    evicted_bytes: u64 = 0,
    corrupt_unlinked: u64 = 0,
    cleanup_failures: u64 = 0,
};

/// Owned bit-exact KV and GDN/Mamba recurrent-state buffers; deinit zeroes both buffers before freeing.
pub const RestoredBlock = struct {
    header: BlockHeader,
    kv_bytes: []u8,
    recurrent_bytes: []u8,
    restore_ns: u64,

    pub fn deinit(self: *RestoredBlock, a: Allocator) void {
        if (self.kv_bytes.len > 0) {
            std.crypto.secureZero(u8, self.kv_bytes);
            a.free(self.kv_bytes);
        }
        if (self.recurrent_bytes.len > 0) {
            std.crypto.secureZero(u8, self.recurrent_bytes);
            a.free(self.recurrent_bytes);
        }
        self.* = undefined;
    }
};

pub const RestoreResult = union(enum) {
    hit: RestoredBlock,
    miss_cold,
    miss_corrupt,
    miss_stale,
    miss_bypass,
};

const Entry = struct {
    key: BlockKey,
    seal: ModelSeal,
    file_bytes: u64,
    kv_bytes: u64,
    recurrent_bytes: u64,
    pin_count: u32 = 0,
    newer: ?*Entry = null,
    older: ?*Entry = null,
};

/// Persistent content-addressed NVMe KV block store with LRU/pin eviction and cross-restart recovery.
pub const KvBrainStore = struct {
    a: Allocator,
    io: Io,
    root_path: []u8,
    dir: Io.Dir,
    max_bytes: u64,
    used_bytes: u64 = 0,
    write_seq: u64 = 0,
    index: std.AutoHashMapUnmanaged(Digest, *Entry) = .empty,
    newest: ?*Entry = null,
    oldest: ?*Entry = null,
    telemetry: Telemetry = .{},

    /// Creates `root_path` if needed, opens it and scans any existing verified blocks.
    pub fn init(a: Allocator, io: Io, root_path: []const u8, config: StoreConfig) !KvBrainStore {
        try Io.Dir.cwd().createDirPath(io, root_path);
        return openExisting(a, io, root_path, config);
    }

    /// Opens an existing store directory across restarts, indexing valid blocks and unlinking torn files.
    pub fn openExisting(a: Allocator, io: Io, root_path: []const u8, config: StoreConfig) !KvBrainStore {
        const owned_root = try a.dupe(u8, root_path);
        const dir = Io.Dir.cwd().openDir(io, root_path, .{ .iterate = true }) catch |err| {
            a.free(owned_root);
            return err;
        };
        var store = KvBrainStore{
            .a = a,
            .io = io,
            .root_path = owned_root,
            .dir = dir,
            .max_bytes = config.max_bytes,
        };
        errdefer store.deinit();
        try store.scanExisting();
        return store;
    }

    pub fn deinit(self: *KvBrainStore) void {
        var cur = self.newest;
        while (cur) |e| {
            cur = e.older;
            self.destroyEntry(e);
        }
        self.index.deinit(self.a);
        self.dir.close(self.io);
        std.crypto.secureZero(u8, self.root_path);
        self.a.free(self.root_path);
        self.* = undefined;
    }

    pub fn count(self: *const KvBrainStore) usize {
        return self.index.count();
    }

    pub fn pinnedCount(self: *const KvBrainStore) usize {
        var total: usize = 0;
        var cur = self.newest;
        while (cur) |e| : (cur = e.older) {
            if (e.pin_count > 0) total += 1;
        }
        return total;
    }

    /// Pins a stored block so bounded LRU eviction can never reclaim it until unpinned.
    pub fn pin(self: *KvBrainStore, digest: Digest) bool {
        const entry = self.index.get(digest) orelse return false;
        if (entry.pin_count == std.math.maxInt(u32)) return false;
        entry.pin_count += 1;
        self.touch(entry);
        return true;
    }

    /// Releases one pin reference on a stored block.
    pub fn unpin(self: *KvBrainStore, digest: Digest) bool {
        const entry = self.index.get(digest) orelse return false;
        if (entry.pin_count == 0) return false;
        entry.pin_count -= 1;
        return true;
    }

    /// Persists a sealed block after bounded eviction; CleanupFailed retains bytes for any failed deletion.
    pub fn put(
        self: *KvBrainStore,
        seal: ModelSeal,
        key: BlockKey,
        kv_bytes: []const u8,
        recurrent_bytes: []const u8,
    ) !PutOutcome {
        if (self.max_bytes == 0) return .disabled;
        const envelope = try manifest.encodeEnvelope(self.a, seal, key, kv_bytes, recurrent_bytes);
        defer {
            std.crypto.secureZero(u8, envelope);
            self.a.free(envelope);
        }
        const needed: u64 = envelope.len;
        if (needed > self.max_bytes) return .too_large;
        const fname = blockFileName(key.digest);
        if (self.index.get(key.digest)) |existing| {
            if (existing.seal.eql(seal) and existing.key.eql(key) and existing.file_bytes == needed) {
                if (files.inspectBlockFile(self.io, self.dir, &fname, key.digest)) |verified| {
                    if (verified.file_bytes == needed and verified.header.seal.eql(seal) and verified.header.key.eql(key)) {
                        self.touch(existing);
                        return .present;
                    }
                }
            }
            if (existing.pin_count > 0) return .no_room;
            try self.removeEntry(existing, false);
        }
        if (!self.canFitAfterEviction(needed)) return .no_room;
        try self.index.ensureUnusedCapacity(self.a, 1);
        const new_entry = try self.a.create(Entry);
        errdefer self.destroyEntry(new_entry);
        while (needed > self.max_bytes -| self.used_bytes) {
            const victim = self.findOldestUnpinned() orelse return error.NoEvictionCandidate;
            try self.removeEntry(victim, true);
        }
        try self.writeAtomic(&fname, envelope);
        new_entry.* = .{
            .key = key,
            .seal = seal,
            .file_bytes = needed,
            .kv_bytes = kv_bytes.len,
            .recurrent_bytes = recurrent_bytes.len,
        };
        self.linkNewest(new_entry);
        self.index.putAssumeCapacityNoClobber(key.digest, new_entry);
        self.used_bytes += needed;
        self.telemetry.stored_blocks += 1;
        self.telemetry.stored_bytes += needed;
        return .stored;
    }

    /// Restores a verified block; failed corrupt/stale cleanup returns CleanupFailed and retains accounting.
    pub fn restore(
        self: *KvBrainStore,
        a: Allocator,
        seal: ModelSeal,
        key: BlockKey,
        opts: RestoreOptions,
    ) !RestoreResult {
        if (opts.bypass_cache) {
            self.telemetry.bypass_misses += 1;
            return .miss_bypass;
        }
        const fname = blockFileName(key.digest);
        const maybe_entry = self.index.get(key.digest);
        if (maybe_entry) |entry| {
            if (!entry.seal.eql(seal) or !entry.key.eql(key)) {
                try self.unlinkAndDrop(entry, &fname);
                self.telemetry.stale_misses += 1;
                return .miss_stale;
            }
        }
        const start_ns = Io.Clock.awake.now(self.io).toNanoseconds();
        const file = files.openNoFollow(self.io, self.dir, &fname) catch |err| switch (err) {
            error.FileNotFound => {
                if (maybe_entry) |entry| {
                    try self.removeEntry(entry, false);
                    self.telemetry.corrupt_misses += 1;
                    return .miss_corrupt;
                }
                self.telemetry.cold_misses += 1;
                return .miss_cold;
            },
            else => {
                try self.unlinkAndDrop(maybe_entry, &fname);
                self.telemetry.corrupt_misses += 1;
                return .miss_corrupt;
            },
        };
        const raw = blk: {
            defer file.close(self.io);
            const st = file.stat(self.io) catch {
                try self.unlinkAndDrop(maybe_entry, &fname);
                self.telemetry.corrupt_misses += 1;
                return .miss_corrupt;
            };
            const max_file = manifest.header_size + manifest.max_payload_bytes;
            if (st.kind != .file or st.size < manifest.header_size or st.size > max_file) {
                try self.unlinkAndDrop(maybe_entry, &fname);
                self.telemetry.corrupt_misses += 1;
                return .miss_corrupt;
            }
            const len = std.math.cast(usize, st.size) orelse {
                try self.unlinkAndDrop(maybe_entry, &fname);
                self.telemetry.corrupt_misses += 1;
                return .miss_corrupt;
            };
            const buf = try a.alloc(u8, len);
            var transferred = false;
            defer if (!transferred) {
                std.crypto.secureZero(u8, buf);
                a.free(buf);
            };
            const got = file.readPositionalAll(self.io, buf, 0) catch {
                try self.unlinkAndDrop(maybe_entry, &fname);
                self.telemetry.corrupt_misses += 1;
                return .miss_corrupt;
            };
            if (got != len) {
                try self.unlinkAndDrop(maybe_entry, &fname);
                self.telemetry.corrupt_misses += 1;
                return .miss_corrupt;
            }
            transferred = true;
            break :blk buf;
        };
        defer {
            std.crypto.secureZero(u8, raw);
            a.free(raw);
        }
        const verified = switch (manifest.verifyEnvelope(raw, seal, key)) {
            .valid => |v| v,
            .miss_corrupt => {
                try self.unlinkAndDrop(maybe_entry, &fname);
                self.telemetry.corrupt_misses += 1;
                return .miss_corrupt;
            },
            .miss_stale => {
                try self.unlinkAndDrop(maybe_entry, &fname);
                self.telemetry.stale_misses += 1;
                return .miss_stale;
            },
        };
        if (maybe_entry == null) {
            self.telemetry.cold_misses += 1;
            return .miss_cold;
        }
        const kv_out: []u8 = if (verified.kv_bytes.len > 0) try a.dupe(u8, verified.kv_bytes) else &.{};
        errdefer if (kv_out.len > 0) {
            std.crypto.secureZero(u8, kv_out);
            a.free(kv_out);
        };
        const rec_out: []u8 = if (verified.recurrent_bytes.len > 0) try a.dupe(u8, verified.recurrent_bytes) else &.{};
        errdefer if (rec_out.len > 0) {
            std.crypto.secureZero(u8, rec_out);
            a.free(rec_out);
        };
        const end_ns = Io.Clock.awake.now(self.io).toNanoseconds();
        const elapsed_ns: u64 = if (end_ns >= start_ns) @intCast(end_ns - start_ns) else 0;
        self.touch(maybe_entry.?);
        self.telemetry.restore_hits += 1;
        self.telemetry.restore_bytes += @as(u64, kv_out.len) + @as(u64, rec_out.len);
        self.telemetry.restore_ns += elapsed_ns;
        return .{ .hit = .{
            .header = verified.header,
            .kv_bytes = kv_out,
            .recurrent_bytes = rec_out,
            .restore_ns = elapsed_ns,
        } };
    }

    /// Atomically writes a JSON manifest snapshot summarizing all indexed blocks and byte usage.
    pub fn writeManifestSnapshot(self: *KvBrainStore) !void {
        var list: std.ArrayList(manifest.ManifestEntry) = .empty;
        defer list.deinit(self.a);
        try list.ensureTotalCapacity(self.a, self.index.count());
        var cur = self.newest;
        while (cur) |e| : (cur = e.older) {
            list.appendAssumeCapacity(.{
                .digest = e.key.digest,
                .seal_digest = e.seal.canonicalDigest(),
                .block_index = e.key.block_index,
                .block_tokens = e.key.block_tokens,
                .token_count = e.key.token_count,
                .kv_bytes = e.kv_bytes,
                .recurrent_bytes = e.recurrent_bytes,
                .file_bytes = e.file_bytes,
                .pinned = e.pin_count > 0,
            });
        }
        const json = try manifest.formatManifestJson(self.a, self.max_bytes, self.used_bytes, list.items);
        defer self.a.free(json);
        try self.writeAtomic(manifest_filename, json);
    }

    fn scanExisting(self: *KvBrainStore) !void {
        var found: std.ArrayList(files.ScannedBlock) = .empty;
        defer found.deinit(self.a);
        var it = self.dir.iterate();
        while (try it.next(self.io)) |item| {
            if (std.mem.eql(u8, item.name, manifest_filename)) continue;
            if (std.mem.endsWith(u8, item.name, ".tmp")) {
                if (try self.deleteFile(item.name)) self.telemetry.corrupt_unlinked += 1;
                continue;
            }
            if (!std.mem.endsWith(u8, item.name, ".kvb")) continue;
            const name_digest = files.parseBlockFileName(item.name) orelse {
                if (try self.deleteFile(item.name)) self.telemetry.corrupt_unlinked += 1;
                continue;
            };
            const scanned = files.inspectBlockFile(self.io, self.dir, item.name, name_digest) orelse {
                if (try self.deleteFile(item.name)) self.telemetry.corrupt_unlinked += 1;
                continue;
            };
            try found.append(self.a, scanned);
        }
        std.mem.sort(files.ScannedBlock, found.items, {}, struct {
            fn lessThan(_: void, lhs: files.ScannedBlock, rhs: files.ScannedBlock) bool {
                if (lhs.mtime_ns != rhs.mtime_ns) return lhs.mtime_ns < rhs.mtime_ns;
                return std.mem.order(u8, &lhs.header.key.digest, &rhs.header.key.digest) == .lt;
            }
        }.lessThan);
        try self.index.ensureUnusedCapacity(self.a, @intCast(found.items.len));
        for (found.items) |item| {
            if (self.index.contains(item.header.key.digest)) continue;
            const entry = try self.a.create(Entry);
            entry.* = .{
                .key = item.header.key,
                .seal = item.header.seal,
                .file_bytes = item.file_bytes,
                .kv_bytes = item.header.kv_bytes_len,
                .recurrent_bytes = item.header.recurrent_bytes_len,
            };
            self.linkNewest(entry);
            self.index.putAssumeCapacityNoClobber(item.header.key.digest, entry);
            self.used_bytes += item.file_bytes;
        }
        while (self.used_bytes > self.max_bytes) {
            const victim = self.findOldestUnpinned() orelse break;
            try self.removeEntry(victim, true);
        }
    }

    fn writeAtomic(self: *KvBrainStore, final_name: []const u8, data: []const u8) !void {
        self.write_seq +%= 1;
        var tmp_buf: [96]u8 = undefined;
        const tmp_name = std.fmt.bufPrint(&tmp_buf, "kvb-{x:0>16}.tmp", .{self.write_seq}) catch unreachable;
        errdefer self.dir.deleteFile(self.io, tmp_name) catch {};
        {
            const temp = try self.dir.createFile(self.io, tmp_name, .{ .truncate = true });
            defer temp.close(self.io);
            try temp.writePositionalAll(self.io, data, 0);
            try temp.sync(self.io);
        }
        try self.dir.rename(tmp_name, self.dir, final_name, self.io);
    }

    fn canFitAfterEviction(self: *const KvBrainStore, needed: u64) bool {
        var evictable: u64 = 0;
        var cur = self.oldest;
        while (cur) |e| : (cur = e.newer) {
            if (e.pin_count == 0) evictable +|= e.file_bytes;
        }
        const free = self.max_bytes -| self.used_bytes;
        return (free +| evictable) >= needed;
    }

    fn findOldestUnpinned(self: *const KvBrainStore) ?*Entry {
        var cur = self.oldest;
        while (cur) |e| : (cur = e.newer) {
            if (e.pin_count == 0) return e;
        }
        return null;
    }

    fn deleteFile(self: *KvBrainStore, fname: []const u8) error{CleanupFailed}!bool {
        self.dir.deleteFile(self.io, fname) catch |err| switch (err) {
            error.FileNotFound => return false,
            else => {
                self.telemetry.cleanup_failures += 1;
                return error.CleanupFailed;
            },
        };
        return true;
    }

    fn unlinkAndDrop(self: *KvBrainStore, maybe_entry: ?*Entry, fname: []const u8) !void {
        if (try self.deleteFile(fname)) self.telemetry.corrupt_unlinked += 1;
        if (maybe_entry) |entry| self.dropEntry(entry);
    }

    fn removeEntry(self: *KvBrainStore, entry: *Entry, record_eviction: bool) !void {
        const fname = blockFileName(entry.key.digest);
        const deleted = try self.deleteFile(&fname);
        if (record_eviction and deleted) {
            self.telemetry.evicted_blocks += 1;
            self.telemetry.evicted_bytes += entry.file_bytes;
        }
        self.dropEntry(entry);
    }

    fn dropEntry(self: *KvBrainStore, entry: *Entry) void {
        self.unlinkLru(entry);
        _ = self.index.remove(entry.key.digest);
        self.used_bytes -= entry.file_bytes;
        self.destroyEntry(entry);
    }

    fn destroyEntry(self: *KvBrainStore, entry: *Entry) void {
        std.crypto.secureZero(u8, std.mem.asBytes(entry));
        self.a.destroy(entry);
    }

    fn touch(self: *KvBrainStore, entry: *Entry) void {
        if (self.newest == entry) return;
        self.unlinkLru(entry);
        self.linkNewest(entry);
    }

    fn linkNewest(self: *KvBrainStore, entry: *Entry) void {
        entry.newer = null;
        entry.older = self.newest;
        if (self.newest) |old_head| old_head.newer = entry else self.oldest = entry;
        self.newest = entry;
    }

    fn unlinkLru(self: *KvBrainStore, entry: *Entry) void {
        if (entry.newer) |n| n.older = entry.older else self.newest = entry.older;
        if (entry.older) |o| o.newer = entry.newer else self.oldest = entry.newer;
        entry.newer = null;
        entry.older = null;
    }
};
