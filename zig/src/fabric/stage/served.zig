//! A server's rank 0 on the ring (RFC #2005 v3 step 1, k = 1): `Lead` behind a lock, a keep-alive, a lost flag.
const std = @import("std");
const driver = @import("driver.zig");
const plan = @import("plan.zig");
const net = @import("net.zig");
const quiet = @import("builtin").is_test; // the tests plant lost rings on purpose

/// What a served ring is asked for at start: its streams, and the features step 1 refuses, each by name.
pub const Ask = struct {
    lanes: u32 = 1,
    prompt_cache: bool = false,
    kv_pages: bool = false,
    drafter: bool = false,
    vision: bool = false,
    readout: bool = false,
    learning: bool = false,
    prompt_int8: bool = false,
    rope_yarn: bool = false,
    loop_adapter: bool = false,

    /// The first feature asked for that a ring does not serve yet; null: none.
    pub fn refusal(a: Ask) ?Refusal {
        if (a.prompt_cache) return error.StagePromptCache;
        if (a.kv_pages) return error.StageKvPages;
        if (a.drafter) return error.StageDrafter;
        if (a.vision) return error.StageVision;
        if (a.readout) return error.StageReadout;
        if (a.learning) return error.StageLearning;
        if (a.prompt_int8) return error.StagePromptInt8;
        if (a.rope_yarn) return error.StageRopeYarn;
        if (a.loop_adapter) return error.StageLoopAdapter;
        return null;
    }
};

pub const Refusal = error{ StagePromptCache, StageKvPages, StageDrafter, StageVision, StageReadout, StageLearning, StagePromptInt8, StageRopeYarn, StageLoopAdapter };

/// A ring's refusals and its lost stage in words; null: not one of them.
pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.StagePromptCache => "a stage ring keeps no prompt cache yet (RFC #2005): serve every rank with --prompt-cache-gib 0",
        error.StageKvPages => "a stage ring keeps a window a stream, not KV pages: unset TF_QWEN_KV_PAGES, TF_QWEN_KV_PAGES_ALL, TF_QWEN_KV_SHARE, TF_QWEN_KV_HOST and TF_KV_SHARE",
        error.StageDrafter => "a stage ring serves no drafter yet (DFlash2 or MTP): serve every rank with --drafter none",
        error.StageVision => "a stage ring serves text only: serve every rank without --vision",
        error.StageReadout => "a stage ring serves no readout head: serve this checkpoint on one engine",
        error.StageLearning => "a stage ring does not learn: serve every rank without --slide, --learn, --learn-conversations, --spill-gib and --recall",
        error.StagePromptInt8 => "a stage ring runs prompts at the checkpoint's precision: serve every rank without --prompt-precision int8",
        error.StageRopeYarn => "a stage ring ropes at the checkpoint's own window: serve every rank without --rope-yarn",
        error.StageLoopAdapter => "a stage ring runs each layer once: serve every rank without --loop-adapter",
        error.StageLost => "a stage of the ring was lost: this server refuses requests until every rank restarts",
        error.StageWindowShape => "a stage ring runs a prompt chunk or a chain window a stream (no draft trees or images)",
        error.StageNeedsMlxCheckpoint => "a stage ring loads MLX 4-bit checkpoints so far: serve ModelOpt, EXL3, TFQ, BF16 and pocket checkpoints on one engine",
        error.StageRingUnsupported => "a stage ring needs POSIX sockets: serve without TF_STAGE_* on Windows",
        error.StageFollowerHasNoLanes => "TF_STAGE_RANK above 0 is a follower: it serves no HTTP and is started beside rank 0's server",
        else => null,
    };
}

/// A rank starting: each refusal by name, then `steps.load()` (weights), then `steps.join()` (the ring, its plans).
pub fn start(ask: Ask, steps: anytype) !void {
    if (ask.refusal()) |err| return err;
    try steps.load();
    try steps.join();
}

/// A rank's ring: open, boot, then a follower serves until rank 0 stops (null) or rank 0 leads; freed once a path.
pub fn join(comptime R: type, gpa: std.mem.Allocator, steps: anytype) !?*R {
    const r = try gpa.create(R);
    errdefer gpa.destroy(r);
    r.link = try steps.open();
    errdefer {
        r.link.stop();
        r.link.close();
    }
    const next = try steps.boot(&r.link);
    if (!steps.leads()) {
        try steps.serve(&r.link, next);
        r.link.stop();
        r.link.close();
        gpa.destroy(r);
        return null;
    }
    try steps.lead(r, next);
    return r;
}

/// Rank 0's `Lead` for the lane thread and the keep-alive thread; every call holds the lock.
pub fn Served(comptime B: type) type {
    const D = driver.Driver(B);
    return struct {
        const Self = @This();

        lead: *D.Lead,
        io: std.Io,
        mutex: std.Io.Mutex = .init,
        /// The next stream's id; ids are not reused while the ring runs.
        next: u32 = 1,
        /// Set once the ring is lost; HTTP threads read it and answer 503 engine_unavailable.
        lost: std.atomic.Value(bool) = .init(false),
        quit: std.atomic.Value(bool) = .init(false),
        beater: ?std.Thread = null,
        /// How often the keep-alive thread asks `Lead.beatIfDue`.
        poll_ns: u64 = 250 * std.time.ns_per_ms,

        /// The keep-alive thread, until `stop`.
        pub fn start(s: *Self) !void {
            s.beater = try std.Thread.spawn(.{}, beats, .{s});
        }

        pub fn stop(s: *Self) void {
            s.quit.store(true, .release);
            if (s.beater) |th| th.join();
            s.beater = null;
        }

        /// False once the ring is lost; any thread, no lock.
        pub fn healthy(s: *const Self) bool {
            return !s.lost.load(.acquire);
        }

        /// A new stream's cache on rank 0; the followers open it with the next plan.
        pub fn open(s: *Self) !*B.Cache {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            const id = s.next;
            s.next = if (s.next == std.math.maxInt(u32)) 1 else s.next + 1;
            return s.lead.open(id) catch |err| s.failed(err);
        }

        /// The stream of `c` closed on rank 0; the followers close it with the next plan. A failure is logged.
        pub fn close(s: *Self, c: *B.Cache) void {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            const id = s.idOf(c) orelse return;
            s.lead.end(id, .close) catch |err| {
                const why = s.failed(err);
                if (!quiet) std.log.warn("stage ring: stream {d} not closed ({s})", .{ id, @errorName(why) });
            };
        }

        /// The last window of `c` already kept to `accepted` rows on rank 0; the next plan sends the count.
        pub fn kept(s: *Self, c: *B.Cache, accepted: u32) !void {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            const id = s.idOf(c) orelse return error.UnknownStream;
            s.lead.kept(id, accepted) catch |err| return s.failed(err);
        }

        /// Each cache's stream id, for a caller that puts its parts in stream order.
        pub fn ids(s: *Self, caches: []const *B.Cache, out: []u32) !void {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            for (caches, out) |c, *id| id.* = s.idOf(c) orelse return error.UnknownStream;
        }

        /// One round: `rows[i]` rows of the stream of `caches[i]`, streams ascending, then `ids` on every stage.
        pub fn round(s: *Self, caches: []const *B.Cache, rows: []const u32, ids_: []const u32, mode: plan.Mode) !void {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            var entries: [B.most_streams]driver.Entry = undefined;
            if (caches.len > entries.len) return error.TooManyStreams;
            for (caches, rows, entries[0..caches.len]) |c, n, *en| { // unordered: the plan refuses it before it leaves
                en.* = .{ .id = s.idOf(c) orelse return error.UnknownStream, .op = .@"continue", .rows = n };
            }
            s.lead.step(entries[0..caches.len], ids_, mode) catch |err| return s.failed(err);
        }

        /// The stream whose cache is `c` (null: none); `Lead` refuses one whose end is queued.
        fn idOf(s: *Self, c: *const B.Cache) ?u32 {
            for (s.lead.slots.all) |*x| if (x.used and &x.cache == c) return x.id;
            return null;
        }

        /// A failed call: `StageLost` once the ring is lost (logged once, the flag set), else the error itself.
        fn failed(s: *Self, err: anyerror) anyerror {
            const why = s.lead.lost orelse return err;
            if (!s.lost.swap(true, .acq_rel) and !quiet) std.log.err("stage ring lost ({s}): live requests fail StageLost, new ones get 503 engine_unavailable until every rank restarts", .{@errorName(why)});
            return error.StageLost;
        }

        fn beats(s: *Self) void {
            while (!s.quit.load(.acquire)) {
                std.Io.sleep(s.io, .fromNanoseconds(s.poll_ns), .awake) catch {};
                s.mutex.lockUncancelable(s.io);
                defer s.mutex.unlock(s.io);
                if (s.lost.load(.acquire)) continue;
                _ = s.lead.beatIfDue(net.nowNs()) catch |err| {
                    const why = s.failed(err);
                    if (!quiet) std.log.warn("stage ring: keep-alive failed ({s})", .{@errorName(why)});
                };
            }
        }
    };
}

test {
    _ = @import("served_test.zig");
}
