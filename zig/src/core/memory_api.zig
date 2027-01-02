//! Memory engine-API types: engine-thread teach/save/forget/stats ops and LaneHost's MemoryController hook.
const std = @import("std");

pub const SnapHandle = struct {
    saved: *anyopaque,
    at: u32,
};

/// Called once with the complete distinct revived parent IDs, before any bank mutation or persistence.
pub const BeforeCommit = struct {
    ctx: *anyopaque,
    persist: *const fn (ctx: *anyopaque, parent_id: u32, restored_ids: []const u32) anyerror!void,
};

/// Request-owned report for a detailed CPU-only forget. `ids` uses `gpa` and stays owned by the request.
pub const ForgetDetail = struct {
    gpa: std.mem.Allocator,
    ids: std.ArrayList(u32) = .empty,
    removed: u32 = 0,
    restored_total: u32 = 0, // distinct revived parents, equal to ids.items.len when consistent
    published: bool = false, // the state change reached the published store, even when err reports a sync failure
    err: ?[]const u8 = null,

    pub fn deinit(self: *ForgetDetail) void {
        self.ids.deinit(self.gpa);
        self.ids = .empty;
    }
};

pub const MemoryOp = union(enum) {
    /// Ensure calibration & shared prefix are compiled using tokenizer-encoded calibration texts and framing.
    init: struct {
        cal_ids: []const []const u32,
        prefix_ids: []const u32,
        suffix_ids: []const u32,
    },
    /// Compile one memory chunk (fact, document section, digest, or standing policy) into pure weights.
    teach_chunk: struct {
        parent_id: u32,
        body_ids: []const u32,
        gate_ids: []const u32,
        title_ids: []const u32 = &.{},
        cue_ids: []const u32 = &.{},
        is_small_fact: bool = false,
        is_standing: bool = false,
        is_digest: bool = false,
        staged: bool = false, // unseen by requests until its lesson's publish_parent
    },
    /// Atomically publish and persist `parent_id`'s staged lesson with replacement and supersession tombstones.
    publish_parent: struct {
        parent_id: u32,
        replace_ids: []const u32 = &.{},
        superseded_id: ?u32 = null,
    },
    /// Pure-vector (< 1 ms) search for active small-fact parent IDs overlapping `gate_ids` (belief revision).
    find_conflicts: struct {
        gate_ids: []const u32,
    },
    /// Mark all active units of `old_parent_id` as superseded by `new_parent_id` and persist a delta tombstone.
    supersede_parent: struct {
        old_parent_id: u32,
        new_parent_id: u32,
    },
    /// Sleep-time consolidation: prune superseded tombstones, spectrally fuse standing policies, compact delta journal.
    consolidate: struct {
        prune_superseded: bool = true,
        compact_policies: bool = true,
    },
    /// Fast incremental delta save (or atomic compaction when base is absent or >= 16 deltas pending).
    save,
    /// Remove all units belonging to `parent_id`, restore any unit superseded by it, and persist delta/compaction.
    forget_parent: u32,
    /// CPU-only detailed forget: prepares complete distinct revived parent IDs in request-owned `detail.ids` precommit.
    forget_parent_detailed: struct {
        parent_id: u32,
        detail: *ForgetDetail,
        before_commit: ?BeforeCommit = null,
    },
    /// Make published base and journal names durable before reconciling pending graph deletions.
    sync_bank_dir,
    /// CPU-only lookup: `parent_units` counts all bank units of `parent_id` (staged included); active units only.
    parent_active: u32,
    /// Remove all units and delete `<model_dir>/living-weights.safetensors` + `.delta`.
    clear_all,
    /// Query current unit count, cluster count, pending deltas, and saved bytes.
    stats,
};

pub const MemoryResult = struct {
    units: u32 = 0,
    affected: u32 = 0,
    tokens: u32 = 0,
    bytes: u64 = 0,
    pruned: u32 = 0,
    clusters: u32 = 0,
    deltas: u32 = 0,
    conflict_ids: [4]u32 = .{ 0, 0, 0, 0 },
    conflict_count: u8 = 0,
    parent_units: u32 = 0, // for parent_active: units of the parent still in the bank, staged included
    parent_active_units: u32 = 0, // for parent_active: units of the parent that are fully active
    version: u64 = 0, // the published memory version after the op
    err: ?[]const u8 = null,
};

/// Engine-thread controller owned by a native host (`qwen35`, `nemotron`, `qwen27`).
pub const MemoryController = struct {
    ctx: *anyopaque,
    hasUnits: *const fn (ctx: *anyopaque) bool,
    routeAndCompose: *const fn (ctx: *anyopaque, query_ids: []const u32) anyerror!?SnapHandle,
    dropSnap: *const fn (ctx: *anyopaque, snap: *anyopaque) void,
    exec: *const fn (ctx: *anyopaque, op: *const MemoryOp) MemoryResult,
    version: ?*const fn (ctx: *anyopaque) u64 = null, // the published memory version a request routes against
};

/// Engine-thread Mindfall MongrelKV hydration controller (two-phase atomic staging; fail-closed on error).
pub const MongrelKvController = struct {
    ctx: *anyopaque,
    arch: @import("mongrelkv").EngineArch = .none,
    stageAndBuild: *const fn (ctx: *anyopaque, staged: *const @import("mongrelkv").StagedPage) anyerror!SnapHandle,
    /// Optional Issue 4 partial-overlap slice-injection hook atop an isolated salted base snapshot.
    stageAndBuildSlice: ?*const fn (
        ctx: *anyopaque,
        staged: *const @import("mongrelkv").StagedPage,
        base_saved: *anyopaque,
        plan: @import("mongrelkv").MkkvOverlapPlan,
    ) anyerror!SnapHandle = null,
    dropSnap: *const fn (ctx: *anyopaque, snap: *anyopaque) void,
};
