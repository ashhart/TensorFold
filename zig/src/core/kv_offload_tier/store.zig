//! Torn-file-proof lossless KV offload store with atomic publish, SHA-256 verification, and leased eviction.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const key_mod = @import("key.zig");
const envelope = @import("envelope.zig");
const files_mod = @import("files.zig");
const reg_mod = @import("registry.zig");
const planner_mod = @import("planner.zig");

pub const SpillKey = key_mod.SpillKey;
pub const KvDtype = key_mod.KvDtype;
pub const MissReason = envelope.MissReason;
pub const Priority = reg_mod.Priority;
pub const TransferLease = reg_mod.TransferLease;
pub const EvictionDecision = reg_mod.EvictionDecision;
pub const EvictKeyResult = reg_mod.EvictKeyResult;
pub const EvictionRegistry = reg_mod.EvictionRegistry;
pub const SpillPlanner = planner_mod.SpillPlanner;
pub const Trigger = planner_mod.Trigger;
pub const lock_file_name = files_mod.lock_file_name;

pub const StoreConfig = struct {
    max_bytes: u64 = 16 * 1024 * 1024 * 1024,
    max_page_bytes: usize = 64 * 1024 * 1024,
    unlink_corrupt_on_read: bool = true,
    unlink_stray_tmp_on_open: bool = true,
};

pub const StoreTelemetry = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    corrupt_misses: u64 = 0,
    spills_written: u64 = 0,
    spills_skipped_present: u64 = 0,
    spills_refused_budget: u64 = 0,
    spills_refused_active_decode: u64 = 0,
    spills_refused_in_flight: u64 = 0,
    spills_refused_oversized: u64 = 0,
    spills_refused_not_eligible: u64 = 0,
    stray_tmp_cleaned: u64 = 0,
    corrupt_files_unlinked: u64 = 0,
    bytes_written: u64 = 0,
    bytes_restored: u64 = 0,
};

pub const SpillOutcome = enum {
    spilled,
    already_resident,
    refused_trigger_inactive,
    refused_active_decode,
    refused_not_eligible,
    refused_in_flight,
    refused_budget_exhausted,
    refused_oversized,
};

pub const RestoredPage = struct {
    allocator: Allocator,
    key: SpillKey,
    kv_dtype: KvDtype,
    payload: []u8,

    pub fn deinit(self: *RestoredPage) void {
        self.allocator.free(self.payload);
        self.* = undefined;
    }
};

pub const RestoreOutcome = union(enum) {
    hit: RestoredPage,
    miss: MissReason,
};

pub const ReaderError = error{
    OutOfMemory,
    FileNotFound,
    StreamTooLong,
    IoFailure,
};

pub const CustomReadFn = *const fn (ctx: *anyopaque, allocator: Allocator, max_bytes: usize) ReaderError![]u8;

/// Manages lossless atomic KV spill files under strict byte budgets with active-transfer lease safety.
pub const SpillStore = struct {
    allocator: Allocator,
    config: StoreConfig,
    files: files_mod.FilePool,
    registry: EvictionRegistry,
    telemetry: StoreTelemetry = .{},

    pub fn open(allocator: Allocator, io: Io, path: []const u8, config: StoreConfig) !SpillStore {
        try Io.Dir.cwd().createDirPath(io, path);
        var dir = try Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
        errdefer dir.close(io);
        return initOpened(allocator, io, dir, config);
    }

    pub fn openAt(
        allocator: Allocator,
        io: Io,
        parent: Io.Dir,
        sub_path: []const u8,
        config: StoreConfig,
    ) !SpillStore {
        try parent.createDirPath(io, sub_path);
        var dir = try parent.openDir(io, sub_path, .{ .iterate = true });
        errdefer dir.close(io);
        return initOpened(allocator, io, dir, config);
    }

    fn initOpened(allocator: Allocator, io: Io, dir: Io.Dir, config: StoreConfig) !SpillStore {
        var self = SpillStore{
            .allocator = allocator,
            .config = config,
            .files = try files_mod.FilePool.init(io, dir),
            .registry = EvictionRegistry.init(allocator, .{
                .max_bytes = config.max_bytes,
                .max_page_bytes = config.max_page_bytes,
            }),
        };
        errdefer {
            self.registry.deinit();
            self.files.deinit();
        }
        var report = try self.files.scanDirectory(allocator, config.unlink_stray_tmp_on_open);
        defer report.deinit(allocator);
        self.telemetry.stray_tmp_cleaned += report.stray_tmp_cleaned;
        for (report.pages.items) |item| {
            try self.registry.registerScannedResident(item.key, .bf16, item.disk_bytes, .idle_cold_prefix);
        }
        _ = try self.evictToBudget();
        return self;
    }

    pub fn deinit(self: *SpillStore) void {
        const io = self.files.io;
        var dir = self.files.dir;
        self.registry.deinit();
        self.files.deinit();
        dir.close(io);
        self.* = undefined;
    }

    pub fn residentBytes(self: *const SpillStore) u64 {
        return self.registry.resident_bytes;
    }

    pub fn reservedInflightBytes(self: *const SpillStore) u64 {
        return self.registry.reserved_inflight_bytes;
    }

    pub fn totalTrackedBytes(self: *const SpillStore) u64 {
        return self.registry.totalTrackedBytes();
    }

    pub fn entryCount(self: *const SpillStore) usize {
        return self.registry.entryCount();
    }

    fn maxEnvelopeBytes(self: *const SpillStore) usize {
        return envelope.header_size +| self.config.max_page_bytes;
    }

    /// Evicts coldest unleased entries from the registry and unlinks their files on disk.
    pub fn evictToBudget(self: *SpillStore) !usize {
        var victims: std.ArrayList(EvictionDecision) = .empty;
        defer victims.deinit(self.allocator);
        const count = try self.registry.evictToBudget(&victims, self.allocator);
        for (victims.items) |v| _ = self.files.unlinkKey(v.key);
        return count;
    }

    /// Evicts one key if unleased; returns `.refused_active_lease` when any spill or restore lease is active.
    pub fn tryEvictKey(self: *SpillStore, key: SpillKey) EvictKeyResult {
        const res = self.registry.tryEvictKey(key);
        if (res == .evicted) _ = self.files.unlinkKey(key);
        return res;
    }

    /// Acquires a spill lease after budget reservation and unlinks any displaced unleased victim files.
    pub fn beginSpill(
        self: *SpillStore,
        key: SpillKey,
        kv_dtype: KvDtype,
        payload_bytes: u64,
        priority: Priority,
    ) !reg_mod.BeginSpillOutcome {
        if (payload_bytes > self.config.max_page_bytes) {
            self.telemetry.spills_refused_oversized += 1;
            return .oversized_page;
        }
        const encoded_bytes = envelope.encodedSize(payload_bytes) catch {
            self.telemetry.spills_refused_oversized += 1;
            return .oversized_page;
        };
        var victims: std.ArrayList(EvictionDecision) = .empty;
        defer victims.deinit(self.allocator);
        const outcome = try self.registry.beginSpill(
            key,
            kv_dtype,
            encoded_bytes,
            priority,
            &victims,
            self.allocator,
        );
        for (victims.items) |v| _ = self.files.unlinkKey(v.key);
        switch (outcome) {
            .leased => {},
            .already_resident => self.telemetry.spills_skipped_present += 1,
            .spill_in_flight => self.telemetry.spills_refused_in_flight += 1,
            .budget_exhausted => self.telemetry.spills_refused_budget += 1,
            .oversized_page => self.telemetry.spills_refused_oversized += 1,
        }
        return outcome;
    }

    /// Atomically writes and seals a previously leased spill; aborts cleanly on preflight, I/O, or commit failure.
    pub fn completeSpill(
        self: *SpillStore,
        lease: TransferLease,
        kv_dtype: KvDtype,
        payload: []const u8,
    ) !void {
        const encoded_bytes = envelope.encodedSize(@intCast(payload.len)) catch {
            if (self.registry.isActiveSpillLease(lease)) self.abortSpill(lease) catch {};
            return error.PayloadTooLarge;
        };
        self.registry.preflightCommitSpill(lease, kv_dtype, encoded_bytes) catch |err| {
            if (err != error.InvalidOrReleasedLease) self.abortSpill(lease) catch {};
            return err;
        };
        self.files.writeAtomicEnvelope(lease.key, kv_dtype, payload) catch |err| {
            self.abortSpill(lease) catch {};
            return err;
        };
        self.registry.commitSpill(lease, encoded_bytes) catch |err| {
            self.abortSpill(lease) catch {};
            _ = self.files.unlinkKey(lease.key);
            return err;
        };
        self.telemetry.spills_written += 1;
        self.telemetry.bytes_written +|= encoded_bytes;
    }

    /// Aborts an in-flight spill lease, releasing its reserved budget and cleaning any stale target file.
    pub fn abortSpill(self: *SpillStore, lease: TransferLease) !void {
        try self.registry.abortSpill(lease);
        if (self.registry.getView(lease.key) == null) _ = self.files.unlinkKey(lease.key);
    }

    /// Performs a complete atomic spill for an already-admitted page under strict budget enforcement.
    pub fn spillAdmitted(
        self: *SpillStore,
        key: SpillKey,
        kv_dtype: KvDtype,
        payload: []const u8,
        priority: Priority,
    ) !SpillOutcome {
        const began = try self.beginSpill(key, kv_dtype, @intCast(payload.len), priority);
        return switch (began) {
            .leased => |lease| blk: {
                try self.completeSpill(lease, kv_dtype, payload);
                break :blk .spilled;
            },
            .already_resident => .already_resident,
            .spill_in_flight => .refused_in_flight,
            .budget_exhausted => .refused_budget_exhausted,
            .oversized_page => .refused_oversized,
        };
    }

    /// Enforces preemption-only planner admission before executing an atomic lossless spill.
    pub fn spillWithPolicy(
        self: *SpillStore,
        planner: *const SpillPlanner,
        trigger: Trigger,
        key: SpillKey,
        payload: []const u8,
    ) !SpillOutcome {
        switch (planner.evaluateAdmission(key, trigger, &self.registry)) {
            .admit => |priority| {
                const kv_dtype = planner.dtypeOf(key) orelse return .refused_not_eligible;
                if (planner.payloadBytesOf(key) != @as(u64, @intCast(payload.len))) {
                    return error.PayloadLengthMismatch;
                }
                return self.spillAdmitted(key, kv_dtype, payload, priority);
            },
            .refuse => |reason| switch (reason) {
                .trigger_inactive => return .refused_trigger_inactive,
                .active_decode_protected => {
                    self.telemetry.spills_refused_active_decode += 1;
                    return .refused_active_decode;
                },
                .already_resident_on_tier => {
                    self.telemetry.spills_skipped_present += 1;
                    return .already_resident;
                },
                .transfer_in_flight => {
                    self.telemetry.spills_refused_in_flight += 1;
                    return .refused_in_flight;
                },
                .oversized_page => {
                    self.telemetry.spills_refused_oversized += 1;
                    return .refused_oversized;
                },
                .zero_budget => {
                    self.telemetry.spills_refused_budget += 1;
                    return .refused_budget_exhausted;
                },
                .not_eligible, .unknown_page => {
                    self.telemetry.spills_refused_not_eligible += 1;
                    return .refused_not_eligible;
                },
            },
        }
    }

    /// Acquires a restore lease so eviction cannot unlink the spill file while it is being read.
    pub fn beginRestore(self: *SpillStore, key: SpillKey) !reg_mod.BeginRestoreOutcome {
        return self.registry.beginRestore(key);
    }

    /// Reads and verifies a page under a validated active restore lease; caller must finish or quarantine it.
    pub fn readWithLease(
        self: *SpillStore,
        allocator: Allocator,
        lease: TransferLease,
        expected_dtype: ?KvDtype,
    ) (Allocator.Error || error{InvalidOrReleasedLease})!RestoreOutcome {
        try self.registry.validateRestoreLease(lease);
        const final_name = envelope.fileNameForKey(lease.key);
        const raw = self.files.dir.readFileAlloc(
            self.files.io,
            &final_name,
            allocator,
            .limited(self.maxEnvelopeBytes()),
        ) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.FileNotFound => .{ .miss = .not_found },
                error.StreamTooLong => .{ .miss = .oversized_file },
                else => .{ .miss = .io_error },
            };
        };
        defer allocator.free(raw);
        return verifyAndDuplicate(allocator, lease.key, raw, expected_dtype);
    }

    /// Releases a restore lease after a hit or non-corrupt miss and unlinks any newly drained quarantine entry.
    pub fn endRestore(self: *SpillStore, lease: TransferLease, verified_dtype: ?KvDtype) !void {
        const should_unlink = try self.registry.endRestore(lease, verified_dtype);
        if (should_unlink and self.config.unlink_corrupt_on_read) {
            if (self.files.unlinkKey(lease.key)) self.telemetry.corrupt_files_unlinked += 1;
        }
    }

    /// Releases a restore lease after detecting a corrupt/missing file and unlinks once all leases drain.
    pub fn quarantineOnCorrupt(self: *SpillStore, lease: TransferLease) !void {
        const should_unlink = try self.registry.quarantineOnCorrupt(lease);
        if (should_unlink and self.config.unlink_corrupt_on_read) {
            if (self.files.unlinkKey(lease.key)) self.telemetry.corrupt_files_unlinked += 1;
        }
    }

    fn verifyAndDuplicate(
        allocator: Allocator,
        expected_key: SpillKey,
        raw: []const u8,
        expected_dtype: ?KvDtype,
    ) Allocator.Error!RestoreOutcome {
        return switch (envelope.verifyEnvelope(raw, expected_key, expected_dtype)) {
            .ok => |verified| blk: {
                const owned = try allocator.dupe(u8, verified.payload);
                break :blk .{ .hit = .{
                    .allocator = allocator,
                    .key = expected_key,
                    .kv_dtype = verified.kv_dtype,
                    .payload = owned,
                } };
            },
            .miss => |reason| .{ .miss = reason },
        };
    }

    /// Acquires a restore lease, verifies SHA-256 and envelope integrity, and cleans corrupt files as misses.
    pub fn restorePage(
        self: *SpillStore,
        allocator: Allocator,
        key: SpillKey,
        expected_dtype: ?KvDtype,
    ) !RestoreOutcome {
        const lease = switch (try self.beginRestore(key)) {
            .leased => |l| l,
            .miss => |reason| {
                self.telemetry.misses += 1;
                return .{ .miss = reason };
            },
        };
        var released = false;
        errdefer if (!released) {
            self.endRestore(lease, null) catch {};
        };
        var outcome = try self.readWithLease(allocator, lease, expected_dtype);
        errdefer switch (outcome) {
            .hit => |*page| page.deinit(),
            .miss => {},
        };
        try self.finalizeRestore(lease, &released, outcome);
        return outcome;
    }

    /// Restores through an injected reader callback under a real transfer lease for fault-injection testing.
    pub fn restoreFromReader(
        self: *SpillStore,
        allocator: Allocator,
        key: SpillKey,
        expected_dtype: ?KvDtype,
        ctx: *anyopaque,
        read_fn: CustomReadFn,
    ) !RestoreOutcome {
        const lease = switch (try self.beginRestore(key)) {
            .leased => |l| l,
            .miss => |reason| {
                self.telemetry.misses += 1;
                return .{ .miss = reason };
            },
        };
        var released = false;
        errdefer if (!released) {
            self.endRestore(lease, null) catch {};
        };
        const raw = read_fn(ctx, allocator, self.maxEnvelopeBytes()) catch |err| {
            const miss: MissReason = switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.FileNotFound => .not_found,
                error.StreamTooLong => .oversized_file,
                error.IoFailure => .io_error,
            };
            const outcome: RestoreOutcome = .{ .miss = miss };
            try self.finalizeRestore(lease, &released, outcome);
            return outcome;
        };
        defer allocator.free(raw);
        var outcome = try verifyAndDuplicate(allocator, key, raw, expected_dtype);
        errdefer switch (outcome) {
            .hit => |*page| page.deinit(),
            .miss => {},
        };
        try self.finalizeRestore(lease, &released, outcome);
        return outcome;
    }

    fn finalizeRestore(
        self: *SpillStore,
        lease: TransferLease,
        released: *bool,
        outcome: RestoreOutcome,
    ) !void {
        switch (outcome) {
            .hit => |page| {
                try self.endRestore(lease, page.kv_dtype);
                released.* = true;
                self.telemetry.hits += 1;
                self.telemetry.bytes_restored +|= page.payload.len;
            },
            .miss => |reason| {
                self.telemetry.misses += 1;
                if (reason.isCorrupt() or reason == .not_found) {
                    if (reason.isCorrupt()) self.telemetry.corrupt_misses += 1;
                    try self.quarantineOnCorrupt(lease);
                } else {
                    try self.endRestore(lease, null);
                }
                released.* = true;
            },
        }
    }
};
