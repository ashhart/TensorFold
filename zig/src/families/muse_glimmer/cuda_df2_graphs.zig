//! Bounded inline LRU CUDA Graph caches for Muse-Glimmer DFlash-2 draft and context updates.
const std = @import("std");
const cuda = @import("cuda");

pub const max_draft_graphs: usize = 64;
pub const max_ctx_graphs: usize = 64;

pub const DraftGraphKey = struct {
    slot: u32,
    verify_ids: u64,
    verify_pos: u64,
    use_tree: bool,
    beside: ?u32 = null, // a shared pass's second slot
};

pub const DraftGraphEntry = struct {
    valid: bool = false,
    key: DraftGraphKey = undefined,
    exec: cuda.graph.Exec = undefined,
    used: u64 = 0,
};

pub const DraftGraphCache = struct {
    entries: [max_draft_graphs]DraftGraphEntry = @splat(.{}),
    tick: u64 = 0,
    enabled: bool = true,
    captures: u64 = 0,
    replays: u64 = 0,

    pub fn deinit(c: *DraftGraphCache) void {
        for (&c.entries) |*e| {
            if (e.valid) {
                e.exec.deinit();
                e.valid = false;
            }
        }
    }

    pub fn find(c: *DraftGraphCache, key: DraftGraphKey) ?*DraftGraphEntry {
        for (&c.entries) |*e| {
            if (e.valid and std.meta.eql(e.key, key)) return e;
        }
        return null;
    }

    pub fn allocVictim(c: *DraftGraphCache) *DraftGraphEntry {
        var victim: *DraftGraphEntry = &c.entries[0];
        for (&c.entries) |*e| {
            if (!e.valid) return e;
            if (e.used < victim.used) victim = e;
        }
        if (victim.valid) {
            victim.exec.deinit();
            victim.valid = false;
        }
        return victim;
    }
};

pub const CtxGraphKey = struct {
    slot: u32,
    row_off: u32,
    rows: u32,
    pos_dev: u64,
};

pub const CtxGraphEntry = struct {
    valid: bool = false,
    key: CtxGraphKey = undefined,
    exec: cuda.graph.Exec = undefined,
    used: u64 = 0,
};

pub const CtxGraphCache = struct {
    entries: [max_ctx_graphs]CtxGraphEntry = @splat(.{}),
    seen_offset_keys: [16]?CtxGraphKey = @splat(null),
    seen_cursor: usize = 0,
    tick: u64 = 0,
    enabled: bool = true,
    captures: u64 = 0,
    replays: u64 = 0,

    pub fn deinit(c: *CtxGraphCache) void {
        for (&c.entries) |*e| {
            if (e.valid) {
                e.exec.deinit();
                e.valid = false;
            }
        }
    }

    pub fn find(c: *CtxGraphCache, key: CtxGraphKey) ?*CtxGraphEntry {
        for (&c.entries) |*e| {
            if (e.valid and std.meta.eql(e.key, key)) return e;
        }
        return null;
    }

    /// Two-hit promotion for non-zero `row_off`: steady multi-stream offsets promote while one-offs stay eager.
    pub fn shouldCapture(c: *CtxGraphCache, key: CtxGraphKey) bool {
        if (key.row_off == 0) return true;
        for (c.seen_offset_keys) |maybe| {
            if (maybe) |k| if (std.meta.eql(k, key)) return true;
        }
        c.seen_offset_keys[c.seen_cursor] = key;
        c.seen_cursor = (c.seen_cursor + 1) % c.seen_offset_keys.len;
        return false;
    }

    pub fn allocVictim(c: *CtxGraphCache) *CtxGraphEntry {
        var victim: *CtxGraphEntry = &c.entries[0];
        for (&c.entries) |*e| {
            if (!e.valid) return e;
            if (e.used < victim.used) victim = e;
        }
        if (victim.valid) {
            victim.exec.deinit();
            victim.valid = false;
        }
        return victim;
    }
};
