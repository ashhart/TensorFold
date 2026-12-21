//! Ordered shedding registries (idle prefix snapshots, protected decode streams) and HTTP 503 backpressure.
const std = @import("std");
const Allocator = std.mem.Allocator;
const pressure = @import("pressure.zig");

pub const PressureStage = pressure.PressureStage;

pub const PolicyError = error{
    DuplicateSnapshotId,
    UnknownSnapshotId,
    RefCountUnderflow,
    DuplicateStreamId,
    UnknownStreamId,
    OutOfMemory,
    ReclamationPending,
};

pub const BackpressureReason = enum(u8) {
    pressure_shed,
    pressure_critical,
    projected_oom,
    prefill_paused,
    rapid_ram_drop_cooldown,

    pub fn code(self: BackpressureReason) []const u8 {
        return switch (self) {
            .pressure_shed => "memory_pressure_shed",
            .pressure_critical => "memory_pressure_critical",
            .projected_oom => "memory_pressure_projected_oom",
            .prefill_paused => "memory_pressure_prefill_paused",
            .rapid_ram_drop_cooldown => "memory_pressure_rapid_ram_drop_cooldown",
        };
    }
};

/// Structured retryable HTTP 503 response returned before hitting the OS or device OOM killer.
pub const BackpressureResponse = struct {
    http_status: u16 = 503,
    retry_after_seconds: u32,
    reason: BackpressureReason,
    stage: PressureStage,
    pressure_bps: u16,
    projected_pressure_bps: u16,

    /// Formats standard HTTP/1.1 503 headers including Retry-After into caller-supplied buffer.
    pub fn formatHttpHeaders(self: BackpressureResponse, buf: []u8) std.fmt.BufPrintError![]const u8 {
        return std.fmt.bufPrint(
            buf,
            "HTTP/1.1 {d} Service Unavailable\r\nRetry-After: {d}\r\nContent-Type: application/json\r\n\r\n",
            .{ self.http_status, self.retry_after_seconds },
        );
    }

    /// Formats a deterministic JSON error payload describing pressure stage and retry window.
    pub fn formatJsonBody(self: BackpressureResponse, buf: []u8) std.fmt.BufPrintError![]const u8 {
        return std.fmt.bufPrint(
            buf,
            "{{\"error\":{{\"code\":\"{s}\",\"status\":{d},\"retry_after\":{d},\"stage\":\"{s}\"," ++
                "\"pressure_bps\":{d},\"projected_pressure_bps\":{d}}}}}",
            .{
                self.reason.code(),
                self.http_status,
                self.retry_after_seconds,
                self.stage.name(),
                self.pressure_bps,
                self.projected_pressure_bps,
            },
        );
    }
};

pub const RequestKind = enum(u8) {
    prefill,
    decode_continuation,
};

pub const AdmissionRequest = struct {
    kind: RequestKind = .prefill,
    estimated_bytes: u64 = 0,
    priority: u8 = 128,
};

pub const AdmissionDecision = union(enum) {
    admit,
    reject: BackpressureResponse,

    pub fn isAdmitted(self: AdmissionDecision) bool {
        return self == .admit;
    }
};

/// Computes a deterministic monotonically increasing Retry-After interval clamped to [min_s, max_s].
pub fn computeRetryAfter(
    stage: PressureStage,
    effective_bps: u16,
    cfg: pressure.HysteresisConfig,
    min_retry_after_s: u32,
    max_retry_after_s: u32,
) u32 {
    const lo = @max(min_retry_after_s, 1);
    const hi = @max(max_retry_after_s, lo);
    const base: u32 = switch (stage) {
        .normal => lo,
        .warn => lo +| 1,
        .shed => lo +| 2,
        .critical => lo +| 5,
    };
    const excess_bps: u32 = if (effective_bps > cfg.shed_enter_bps)
        @as(u32, effective_bps - cfg.shed_enter_bps)
    else
        0;
    const scaled = base +| (excess_bps / 250);
    return @min(@max(scaled, lo), hi);
}

/// Prefix-cache snapshot tracked by the governor for phase-(a) unreferenced idle eviction.
pub const SnapshotEntry = struct {
    snapshot_id: u64,
    bytes: u64,
    ref_count: u32 = 0,
    pinned: bool = false,
    pending_reclaim: bool = false,
    last_used_seq: u64,

    pub fn isEvictable(self: SnapshotEntry) bool {
        return self.ref_count == 0 and !self.pinned and !self.pending_reclaim;
    }
};

/// Result of evicting one idle unreferenced prefix snapshot.
pub const EvictedSnapshot = struct {
    snapshot_id: u64,
    reclaimed_bytes: u64,
};

/// Deterministic registry of prefix-cache snapshots supporting ref-counting, pinning, and LRU eviction.
pub const SnapshotPool = struct {
    entries: std.AutoHashMapUnmanaged(u64, SnapshotEntry) = .empty,
    clock_seq: u64 = 1,

    pub fn deinit(self: *SnapshotPool, a: Allocator) void {
        self.entries.deinit(a);
        self.* = undefined;
    }

    pub fn register(
        self: *SnapshotPool,
        a: Allocator,
        snapshot_id: u64,
        bytes: u64,
        pinned: bool,
    ) PolicyError!void {
        if (self.entries.contains(snapshot_id)) return error.DuplicateSnapshotId;
        const seq = self.clock_seq;
        try self.entries.put(a, snapshot_id, .{
            .snapshot_id = snapshot_id,
            .bytes = bytes,
            .ref_count = 0,
            .pinned = pinned,
            .last_used_seq = seq,
        });
        self.clock_seq += 1;
    }

    pub fn acknowledge(self: *SnapshotPool, snapshot_id: u64) bool {
        const entry = self.entries.get(snapshot_id) orelse return false;
        if (!entry.pending_reclaim) return false;
        return self.entries.remove(snapshot_id);
    }

    pub fn acquireRef(self: *SnapshotPool, snapshot_id: u64) PolicyError!void {
        const entry = self.entries.getPtr(snapshot_id) orelse return error.UnknownSnapshotId;
        if (entry.pending_reclaim) return error.ReclamationPending;
        entry.ref_count +|= 1;
        entry.last_used_seq = self.clock_seq;
        self.clock_seq += 1;
    }

    pub fn releaseRef(self: *SnapshotPool, snapshot_id: u64) PolicyError!void {
        const entry = self.entries.getPtr(snapshot_id) orelse return error.UnknownSnapshotId;
        if (entry.ref_count == 0) return error.RefCountUnderflow;
        entry.ref_count -= 1;
        entry.last_used_seq = self.clock_seq;
        self.clock_seq += 1;
    }

    pub fn setPinned(self: *SnapshotPool, snapshot_id: u64, pinned: bool) PolicyError!void {
        const entry = self.entries.getPtr(snapshot_id) orelse return error.UnknownSnapshotId;
        entry.pinned = pinned;
    }

    pub fn touch(self: *SnapshotPool, snapshot_id: u64) PolicyError!void {
        const entry = self.entries.getPtr(snapshot_id) orelse return error.UnknownSnapshotId;
        entry.last_used_seq = self.clock_seq;
        self.clock_seq += 1;
    }

    pub fn contains(self: *const SnapshotPool, snapshot_id: u64) bool {
        return self.entries.contains(snapshot_id);
    }

    pub fn count(self: *const SnapshotPool) usize {
        return self.entries.count();
    }

    pub fn totalBytes(self: *const SnapshotPool) u64 {
        var sum: u64 = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |e| sum = sum +| e.bytes;
        return sum;
    }

    pub fn idleEvictableBytes(self: *const SnapshotPool) u64 {
        var sum: u64 = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |e| {
            if (e.isEvictable()) sum = sum +| e.bytes;
        }
        return sum;
    }

    /// Journals the oldest idle snapshot; bytes and ownership stay registered until acknowledgment.
    pub fn evictNextIdle(self: *SnapshotPool) ?EvictedSnapshot {
        var victim: ?SnapshotEntry = null;
        var it = self.entries.valueIterator();
        while (it.next()) |e| {
            if (!e.isEvictable()) continue;
            if (victim) |cur| {
                const older = e.last_used_seq < cur.last_used_seq;
                const tie = e.last_used_seq == cur.last_used_seq and e.snapshot_id < cur.snapshot_id;
                if (older or tie) victim = e.*;
            } else {
                victim = e.*;
            }
        }
        const chosen = victim orelse return null;
        self.entries.getPtr(chosen.snapshot_id).?.pending_reclaim = true;
        return .{ .snapshot_id = chosen.snapshot_id, .reclaimed_bytes = chosen.bytes };
    }
};

/// Active healthy decode stream tracked by the governor; decode streams are never shed or aborted.
pub const DecodeStream = struct {
    stream_id: u64,
    kv_bytes: u64,
    active_tokens: u32,
};

/// Registry of active healthy decode streams whose preservation is an absolute governor invariant.
pub const DecodeRegistry = struct {
    streams: std.AutoHashMapUnmanaged(u64, DecodeStream) = .empty,

    pub fn deinit(self: *DecodeRegistry, a: Allocator) void {
        self.streams.deinit(a);
        self.* = undefined;
    }

    pub fn register(self: *DecodeRegistry, a: Allocator, stream_id: u64, kv_bytes: u64, active_tokens: u32) PolicyError!void {
        if (self.streams.contains(stream_id)) return error.DuplicateStreamId;
        try self.streams.put(a, stream_id, .{
            .stream_id = stream_id,
            .kv_bytes = kv_bytes,
            .active_tokens = active_tokens,
        });
    }

    pub fn update(self: *DecodeRegistry, stream_id: u64, kv_bytes: u64, active_tokens: u32) PolicyError!void {
        const s = self.streams.getPtr(stream_id) orelse return error.UnknownStreamId;
        s.kv_bytes = kv_bytes;
        s.active_tokens = active_tokens;
    }

    pub fn complete(self: *DecodeRegistry, stream_id: u64) bool {
        return self.streams.remove(stream_id);
    }

    pub fn contains(self: *const DecodeRegistry, stream_id: u64) bool {
        return self.streams.contains(stream_id);
    }

    pub fn count(self: *const DecodeRegistry) usize {
        return self.streams.count();
    }

    pub fn totalKvBytes(self: *const DecodeRegistry) u64 {
        var sum: u64 = 0;
        var it = self.streams.valueIterator();
        while (it.next()) |s| sum = sum +| s.kv_bytes;
        return sum;
    }
};
