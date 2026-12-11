//! Overlapped double-buffered async host PLE staging (`XPU_PLE_ASYNC=1`) with Wyhash chunk identity and lookahead.
const std = @import("std");
const ple = @import("xpu_ple.zig");
const st = @import("xpu_state.zig");

pub const SlotState = enum(u8) { idle = 0, pending = 1, ready = 2, failed = 3 };

pub const Job = struct {
    ids: []const i64 = &.{},
    out: []u16 = &.{},
    pos0: u64 = 0,
    content_hash: u64 = 0,
    seq_ptr: u64 = 0,
    gen: u64 = 0,
};

pub const Match = struct { slot: usize, gen: u64 };

/// Collision-free identity digest of `(history, tokens)` so stale or cross-prompt slabs never falsely match.
pub fn hashChunk(history: []const i64, tokens: []const u32) u64 {
    var hasher = std.hash.Wyhash.init(0x504c455f4153594e);
    hasher.update(std.mem.sliceAsBytes(history));
    hasher.update(std.mem.sliceAsBytes(tokens));
    return hasher.final();
}

/// Compute per-head n-gram row IDs into `out` without mutating `history`.
pub fn computeIds(h: ple.Hash, history: []const i64, tokens: []const u32, out: []i64) !void {
    if (history.len != h.n - 1 or out.len != tokens.len * h.heads) return error.UnexpectedTensor;
    var hist: [ple.max_n]i64 = undefined;
    @memcpy(hist[0..history.len], history);
    for (tokens, 0..) |token, t| {
        try ple.lastIds(h, hist[0..history.len], @intCast(token), out[t * h.heads ..][0..h.heads]);
        for (0..history.len - 1) |i| hist[i] = hist[i + 1];
        hist[history.len - 1] = token;
    }
}

/// Advance the 2-token n-gram history window by `tokens`.
pub fn advanceHistory(history: *[2]i64, tokens: []const u32) void {
    if (tokens.len >= 2) {
        history[0] = @intCast(tokens[tokens.len - 2]);
        history[1] = @intCast(tokens[tokens.len - 1]);
    } else if (tokens.len == 1) {
        history[0] = history[1];
        history[1] = @intCast(tokens[0]);
    }
}

pub const PleAsync = struct {
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    work_cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    ngram: *const ple.Ngram,
    slots: [2]Slot = .{ .{}, .{} },
    slabs: [2][]u16 = .{ &.{}, &.{} },
    scratch: [2][]i64 = .{ &.{}, &.{} },
    busy_slot: ?usize = null,
    thread: ?std.Thread = null,
    stopping: std.atomic.Value(bool) = .{ .raw = false },
    generation: u64 = 0,

    const Slot = struct {
        state: SlotState = .idle,
        job: Job = .{},
        err: ?anyerror = null,
        gen: u64 = 0,
    };

    pub fn init(gpa: std.mem.Allocator, io: std.Io, ngram: *const ple.Ngram, ids_len: usize) !PleAsync {
        var pa: PleAsync = .{ .io = io, .ngram = ngram };
        pa.scratch[0] = try gpa.alloc(i64, ids_len);
        errdefer gpa.free(pa.scratch[0]);
        pa.scratch[1] = try gpa.alloc(i64, ids_len);
        return pa;
    }

    pub fn deinit(self: *PleAsync, gpa: std.mem.Allocator) void {
        self.stopWorker();
        for (self.scratch) |sc| if (sc.len > 0) gpa.free(sc);
    }

    /// Compute n-gram IDs directly into `scratch[slot_idx]` under lock without advancing `history` and start worker.
    pub fn startFromTokens(self: *PleAsync, slot_idx: usize, h: ple.Hash, history: []const i64, tokens: []const u32, out: []u16, pos0: u64, seq_ptr: u64) !u64 {
        if (slot_idx > 1) return error.InvalidSlot;
        const ids_n = tokens.len * h.heads;
        if (ids_n > self.scratch[slot_idx].len) return error.UnexpectedTensor;
        const ch = hashChunk(history, tokens);
        const s = &self.slots[slot_idx];
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (s.state == .pending or self.busy_slot == slot_idx) self.done_cond.waitUncancelable(self.io, &self.mutex);
        const dst = self.scratch[slot_idx][0..ids_n];
        try computeIds(h, history, tokens, dst);
        self.generation += 1;
        s.job = .{ .ids = dst, .out = out, .pos0 = pos0, .content_hash = ch, .seq_ptr = seq_ptr, .gen = self.generation };
        s.err = null;
        s.state = .pending;
        s.gen = self.generation;
        self.work_cond.signal(self.io);
        return s.gen;
    }

    /// Non-blocking check returning `(slot, gen)` if a pending or ready slot matches this chunk's full identity.
    pub fn findPrefetched(self: *PleAsync, seq_ptr: u64, pos0: u64, content_hash: u64, rows_dim: usize) ?Match {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (&self.slots, 0..) |*s, i| {
            if (s.state != .pending and s.state != .ready) continue;
            const j = s.job;
            if (j.seq_ptr == seq_ptr and j.pos0 == pos0 and j.content_hash == content_hash and j.out.len == rows_dim) {
                return .{ .slot = i, .gen = s.gen };
            }
        }
        return null;
    }

    /// Block until `(slot_idx, gen)` completes, mark it `.idle`, and return the filled slab.
    pub fn awaitAndConsume(self: *PleAsync, slot_idx: usize, gen: u64) ![]u16 {
        if (slot_idx > 1) return error.InvalidSlot;
        const s = &self.slots[slot_idx];
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while ((s.state == .pending and s.gen == gen) or self.busy_slot == slot_idx) self.done_cond.waitUncancelable(self.io, &self.mutex);
        if (s.gen != gen) return error.NotStarted;
        if (s.state == .failed) {
            const err = s.err orelse error.PleFillFailed;
            s.state = .idle;
            return err;
        }
        if (s.state != .ready) return error.NotStarted;
        const buf = s.job.out;
        s.state = .idle;
        return buf;
    }

    pub fn spawnWorker(self: *PleAsync) !void {
        self.mutex.lockUncancelable(self.io);
        self.stopping.store(false, .release);
        self.mutex.unlock(self.io);
        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});
    }

    pub fn stopWorker(self: *PleAsync) void {
        if (self.thread) |t| {
            self.mutex.lockUncancelable(self.io);
            self.stopping.store(true, .release);
            self.work_cond.signal(self.io);
            self.done_cond.broadcast(self.io);
            self.mutex.unlock(self.io);
            t.join();
            self.thread = null;
        }
        self.discardPending();
    }

    /// Invalidate queued/ready prefetches and drain any in-flight `fillIds` before returning.
    pub fn discardPending(self: *PleAsync) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.generation += 1;
        for (&self.slots) |*s| {
            s.state = .idle;
            s.job = .{};
            s.err = null;
            s.gen = self.generation;
        }
        while (self.busy_slot != null) self.done_cond.waitUncancelable(self.io, &self.mutex);
        self.done_cond.broadcast(self.io);
    }

    fn workerMain(self: *PleAsync) void {
        self.mutex.lockUncancelable(self.io);
        while (true) {
            if (self.stopping.load(.acquire)) break;
            var idx: ?usize = null;
            for (&self.slots, 0..) |*s, i| {
                if (s.state == .pending) {
                    idx = i;
                    break;
                }
            }
            const i = idx orelse {
                self.work_cond.waitUncancelable(self.io, &self.mutex);
                continue;
            };
            const s = &self.slots[i];
            const j = s.job;
            const job_gen = s.gen;
            const ngram = self.ngram;
            self.busy_slot = i;
            self.mutex.unlock(self.io);
            const res = ngram.fillIds(j.ids, j.out);
            self.mutex.lockUncancelable(self.io);
            self.busy_slot = null;
            if (self.stopping.load(.acquire)) {
                s.state = .idle;
                self.done_cond.broadcast(self.io);
                self.mutex.unlock(self.io);
                return;
            }
            if (s.state == .pending and s.gen == job_gen) {
                if (res) |_| s.state = .ready else |e| {
                    s.state = .failed;
                    s.err = e;
                }
            }
            self.done_cond.broadcast(self.io);
        }
        self.mutex.unlock(self.io);
    }
};

/// Slice the next prefill chunk within `[next_pos, limit)` when it qualifies for async prefetch (`> 16` rows).
pub fn nextLookahead(tokens: []const u32, next_pos: usize, limit: usize, step: usize) ?[]const u32 {
    if (next_pos >= limit) return null;
    const next_n = @min(step, limit - next_pos);
    return if (next_n > 16) tokens[next_pos .. next_pos + next_n] else null;
}

/// Initialize the double-buffered async PLE worker and its dedicated pinned host slabs on `r`.
pub fn load(r: anytype) !void {
    if (r.ple_async != null) return;
    const count = r.chunk_cap * r.shp.model.hidden;
    const slab0 = try st.allocHostSlice(u16, &r.devs[0], r.gpus[0..r.tp], count);
    errdefer r.devs[0].g.free(@ptrCast(slab0.ptr));
    const slab1 = try st.allocHostSlice(u16, &r.devs[0], r.gpus[0..r.tp], count);
    errdefer r.devs[0].g.free(@ptrCast(slab1.ptr));
    const pa = try r.gpa.create(PleAsync);
    errdefer r.gpa.destroy(pa);
    pa.* = try PleAsync.init(r.gpa, r.io, &r.ngram, r.chunk_cap * ple.max_heads);
    errdefer pa.deinit(r.gpa);
    try pa.spawnWorker();
    pa.slabs = .{ slab0, slab1 };
    r.gpus[0] = r.devs[0].g;
    r.ple_async = pa;
}

/// Stop the async PLE worker and release its dedicated pinned slabs on `r`.
pub fn deinitRunner(r: anytype) void {
    if (r.ple_async) |pa| {
        const slabs = pa.slabs;
        pa.deinit(r.gpa);
        r.gpa.destroy(pa);
        r.ple_async = null;
        for (slabs) |slab| if (slab.len > 0) r.devs[0].g.free(@ptrCast(slab.ptr));
        r.gpus[0] = r.devs[0].g;
    }
}

/// Before Embed + Layer 0: hit an already-prefetched slab or kick off slot 0 for prefill chunks (rows > 16).
pub fn beginChunk(r: anytype, s: anytype, ids: []const u32, pos0: usize) !?Match {
    if (ids.len <= 16) return null;
    const pa = r.ple_async orelse return null;
    const ple_dims = r.shp.model.hidden;
    if (pa.findPrefetched(@intFromPtr(s), pos0, hashChunk(&s.history, ids), ids.len * ple_dims)) |m| return m;
    const gen = try pa.startFromTokens(0, r.ngram.hash, &s.history, ids, pa.slabs[0][0 .. ids.len * ple_dims], pos0, @intFromPtr(s));
    return .{ .slot = 0, .gen = gen };
}

/// At Layer 1: consume the async slab (or run synchronous gather), upload H2D + pleRank, and prefetch next chunk.
pub fn finishChunk(r: anytype, s: anytype, ple_slot: ?Match, ids: []const u32, pos0: usize, inplace: bool) !void {
    const rows = ids.len;
    const ple_dims = r.shp.model.hidden;
    if (ple_slot) |m| {
        const pa = r.ple_async.?;
        const slab = try pa.awaitAndConsume(m.slot, m.gen);
        advanceHistory(&s.history, ids);
        for (0..r.tp) |rk| {
            try r.devs[rk].copy(r.acts[rk].ple_emb, slab.ptr, rows * ple_dims * 2);
            try r.pleRank(rk, &r.weights[rk].layers[1], &s.ranks[rk], rows, inplace);
        }
        if (r.ple_next_tokens) |next_toks| if (next_toks.len > 16) {
            const alt: usize = 1 - m.slot;
            _ = try pa.startFromTokens(alt, r.ngram.hash, &s.history, next_toks, pa.slabs[alt][0 .. next_toks.len * ple_dims], pos0 + rows, @intFromPtr(s));
        };
    } else {
        if (r.ple_async) |pa| pa.discardPending();
        try r.ngram.rows(&s.history, ids, r.host_ple[0 .. rows * ple_dims]);
        for (0..r.tp) |rk| {
            try r.devs[rk].copy(r.acts[rk].ple_emb, r.host_ple.ptr, rows * ple_dims * 2);
            try r.pleRank(rk, &r.weights[rk].layers[1], &s.ranks[rk], rows, inplace);
        }
    }
}
