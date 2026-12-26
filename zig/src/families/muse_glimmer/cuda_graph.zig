//! Fixed-shape CUDA Graph capture and replay cache for Muse-Glimmer single-stream decode and verify rounds.
const std = @import("std");
const cuda = @import("cuda");

pub const max_entries: usize = 8;

pub const Key = struct {
    slot: u32,
    rows: u32,
    emit_from: u32,
    emit_count: u32,
    has_taps: bool,
    has_cvec: bool,
    combined_draft: bool = false,
    is_tree: bool = false,
    kv_only_final_layer: bool = false,
    prompt: bool = false,
};

const Entry = struct {
    valid: bool = false,
    key: Key = undefined,
    exec: cuda.graph.Exec = undefined,
    used: u64 = 0,
};

pub const GraphCache = struct {
    entries: [max_entries]Entry = @splat(.{}),
    tick: u64 = 0,
    enabled: bool = true,
    captures: u64 = 0,
    replays: u64 = 0,

    pub fn deinit(c: *GraphCache) void {
        for (&c.entries) |*e| {
            if (e.valid) {
                e.exec.deinit();
                e.valid = false;
            }
        }
    }

    pub fn find(c: *GraphCache, key: Key) ?*Entry {
        for (&c.entries) |*e| {
            if (e.valid and std.meta.eql(e.key, key)) return e;
        }
        return null;
    }

    /// Replay cached graph for `key`, or capture `record_fn(ctx)` and launch it once.
    pub fn run(c: *GraphCache, s: cuda.Stream, key: Key, ctx: anytype, comptime record_fn: anytype) !void {
        if (!c.enabled) {
            try record_fn(ctx);
            return;
        }
        c.tick += 1;
        if (c.find(key)) |hit| {
            hit.used = c.tick;
            c.replays += 1;
            try hit.exec.launchOn(s);
            return;
        }

        // Capture into an unused or LRU slot.
        var victim: *Entry = &c.entries[0];
        for (&c.entries) |*e| {
            if (!e.valid) {
                victim = e;
                break;
            }
            if (e.used < victim.used) victim = e;
        }
        if (victim.valid) {
            victim.exec.deinit();
            victim.valid = false;
        }

        // First warm up any lazy cuBLASLt plans eagerly on the stream before capturing.
        try record_fn(ctx);
        try s.synchronize();

        cuda.graph.beginCapture(s, .relaxed) catch |err| {
            if (err == error.GraphNotPermitted) {
                c.enabled = false;
                return;
            }
            return err;
        };
        record_fn(ctx) catch |err| {
            var aborted = cuda.graph.endCapture(s) catch null;
            if (aborted) |*g| g.deinit();
            return err;
        };
        var g = try cuda.graph.endCapture(s);
        defer g.deinit();
        const exec = g.instantiate() catch |err| {
            if (err == error.GraphNotPermitted) {
                c.enabled = false;
                return;
            }
            return err;
        };
        victim.* = .{ .valid = true, .key = key, .exec = exec, .used = c.tick };
        c.captures += 1;
    }
};
