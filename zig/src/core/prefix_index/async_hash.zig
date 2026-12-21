//! Off-loop chained SHA-256 prefix hasher, chunked binary-search lookup, and RLE null-block codec.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const block_hash = @import("block_hash.zig");
const radix = @import("radix.zig");

pub const Digest = block_hash.Digest;
pub const PrefixScope = block_hash.PrefixScope;
pub const HashError = block_hash.HashError;
pub const PrefixIndex = radix.PrefixIndex;

/// Default stride in blocks for chunked binary-search prefix matching.
pub const default_lookup_chunk: u32 = 16;

/// Maximum bounded ring capacity for the async prefix hashing worker.
pub const max_queue_capacity: u32 = 1024;

/// Errors returned by async prefix hashing, chunked lookup, and RLE codec helpers.
pub const AsyncHashError = HashError || Allocator.Error || error{
    InvalidQueueCapacity,
    InvalidChunkSize,
    QueueFull,
    WorkerStopped,
    InvalidRleStream,
    BufferTooSmall,
    ThreadSpawnFailed,
};

/// Configuration for the dedicated background prefix hashing worker thread.
pub const WorkerConfig = struct {
    queue_capacity: u32 = 64,

    pub fn validate(self: WorkerConfig) AsyncHashError!void {
        if (self.queue_capacity == 0 or self.queue_capacity > max_queue_capacity) {
            return error.InvalidQueueCapacity;
        }
        if (!std.math.isPowerOfTwo(self.queue_capacity)) return error.InvalidQueueCapacity;
    }
};

/// Owned hash result produced off the scheduler critical path; free with `deinit`.
pub const HashResult = struct {
    job_id: u64,
    scope: PrefixScope,
    block_count: u32,
    chain_digests: []Digest,
    slice_digests: ?[]Digest,
    err: ?HashError = null,

    pub fn deinit(self: *HashResult, allocator: Allocator) void {
        if (self.chain_digests.len > 0) allocator.free(self.chain_digests);
        if (self.slice_digests) |s| {
            if (s.len > 0) allocator.free(s);
        }
        self.* = undefined;
    }
};

const JobSlot = struct {
    job_id: u64 = 0,
    scope: PrefixScope = undefined,
    tokens: ?[]u32 = null,
    want_slice_digests: bool = false,
};

const RingSlotState = enum(u32) { empty = 0, ready = 1 };

/// Dedicated worker hashing chained SHA-256 prefix blocks off the scheduler loop via futex doorbell.
pub const AsyncPrefixHasher = struct {
    allocator: Allocator,
    io: Io,
    cap: u32,
    mask: u32,
    req_slots: []JobSlot,
    req_states: []std.atomic.Value(u32),
    res_slots: []HashResult,
    res_states: []std.atomic.Value(u32),
    req_head: std.atomic.Value(u32) = .init(0),
    req_tail: std.atomic.Value(u32) = .init(0),
    res_head: std.atomic.Value(u32) = .init(0),
    res_tail: std.atomic.Value(u32) = .init(0),
    in_flight: std.atomic.Value(u32) = .init(0),
    doorbell: std.atomic.Value(u32) = .init(0),
    done_doorbell: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    jobs_submitted: std.atomic.Value(u64) = .init(0),
    jobs_completed: std.atomic.Value(u64) = .init(0),
    blocks_hashed: std.atomic.Value(u64) = .init(0),
    worker_thread_id: std.atomic.Value(u64) = .init(0),
    thread: ?std.Thread = null,

    /// Allocates bounded request/response rings and spawns one background hashing thread.
    pub fn init(allocator: Allocator, io: Io, cfg: WorkerConfig) AsyncHashError!*AsyncPrefixHasher {
        try cfg.validate();
        const self = try allocator.create(AsyncPrefixHasher);
        errdefer allocator.destroy(self);

        const cap: usize = @as(usize, cfg.queue_capacity);
        const req_slots = try allocator.alloc(JobSlot, cap);
        errdefer allocator.free(req_slots);
        const req_states = try allocator.alloc(std.atomic.Value(u32), cap);
        errdefer allocator.free(req_states);
        const res_slots = try allocator.alloc(HashResult, cap);
        errdefer allocator.free(res_slots);
        const res_states = try allocator.alloc(std.atomic.Value(u32), cap);
        errdefer allocator.free(res_states);

        @memset(req_slots, JobSlot{});
        for (req_states) |*s| s.* = .init(@backingInt(RingSlotState.empty));
        for (res_states) |*s| s.* = .init(@backingInt(RingSlotState.empty));

        self.* = .{
            .allocator = allocator,
            .io = io,
            .cap = cfg.queue_capacity,
            .mask = cfg.queue_capacity - 1,
            .req_slots = req_slots,
            .req_states = req_states,
            .res_slots = res_slots,
            .res_states = res_states,
        };
        self.thread = std.Thread.spawn(.{}, workerMain, .{self}) catch return error.ThreadSpawnFailed;
        return self;
    }

    /// Signals shutdown via the futex doorbell, joins the worker thread, and frees all rings.
    pub fn deinit(self: *AsyncPrefixHasher) void {
        self.stop.store(true, .release);
        _ = self.doorbell.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.doorbell.raw, std.math.maxInt(u32));
        _ = self.done_doorbell.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.done_doorbell.raw, std.math.maxInt(u32));
        if (self.thread) |t| t.join();

        for (self.req_slots, self.req_states) |*slot, *st| {
            if (st.load(.acquire) == @backingInt(RingSlotState.ready)) {
                if (slot.tokens) |toks| self.allocator.free(toks);
            }
        }
        for (self.res_slots, self.res_states) |*slot, *st| {
            if (st.load(.acquire) == @backingInt(RingSlotState.ready)) slot.deinit(self.allocator);
        }
        const a = self.allocator;
        a.free(self.res_states);
        a.free(self.res_slots);
        a.free(self.req_states);
        a.free(self.req_slots);
        a.destroy(self);
    }

    /// Non-blocking submission cloning `tokens` into the bounded ring and ringing the futex doorbell.
    pub fn submit(
        self: *AsyncPrefixHasher,
        job_id: u64,
        scope: PrefixScope,
        tokens: []const u32,
        want_slice_digests: bool,
    ) AsyncHashError!void {
        if (self.stop.load(.acquire)) return error.WorkerStopped;
        try scope.validate();
        _ = try block_hash.fullBlockCount(tokens.len, scope.block_tokens);

        const cur_in_flight = self.in_flight.load(.acquire);
        if (cur_in_flight >= self.cap) return error.QueueFull;
        const tail = self.req_tail.load(.monotonic);
        const idx: usize = @intCast(tail & self.mask);
        if (self.req_states[idx].load(.acquire) != @backingInt(RingSlotState.empty)) {
            return error.QueueFull;
        }

        const owned_tokens: ?[]u32 = if (tokens.len > 0) try self.allocator.dupe(u32, tokens) else null;
        self.req_slots[idx] = .{
            .job_id = job_id,
            .scope = scope,
            .tokens = owned_tokens,
            .want_slice_digests = want_slice_digests,
        };
        _ = self.in_flight.fetchAdd(1, .release);
        self.req_tail.store(tail +% 1, .monotonic);
        self.req_states[idx].store(@backingInt(RingSlotState.ready), .release);
        _ = self.jobs_submitted.fetchAdd(1, .monotonic);
        _ = self.doorbell.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.doorbell.raw, 1);
    }

    /// Non-blocking poll returning the next completed `HashResult` if available.
    pub fn tryPoll(self: *AsyncPrefixHasher) ?HashResult {
        const head = self.res_head.load(.monotonic);
        const idx: usize = @intCast(head & self.mask);
        if (self.res_states[idx].load(.acquire) != @backingInt(RingSlotState.ready)) return null;
        const res = self.res_slots[idx];
        self.res_head.store(head +% 1, .monotonic);
        self.res_states[idx].store(@backingInt(RingSlotState.empty), .release);
        _ = self.in_flight.fetchSub(1, .release);
        _ = self.done_doorbell.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.done_doorbell.raw, 1);
        return res;
    }

    /// Blocks on the completion futex until the next `HashResult` is ready or the worker stops.
    pub fn waitNext(self: *AsyncPrefixHasher) ?HashResult {
        while (true) {
            if (self.tryPoll()) |res| return res;
            if (self.stop.load(.acquire) and self.in_flight.load(.acquire) == 0) return null;
            const seq = self.done_doorbell.load(.acquire);
            if (self.tryPoll()) |res| return res;
            if (self.stop.load(.acquire) and self.in_flight.load(.acquire) == 0) return null;
            self.io.futexWaitUncancelable(u32, &self.done_doorbell.raw, seq);
        }
    }

    /// Returns the OS thread ID of the background worker once started.
    pub fn workerThreadId(self: *const AsyncPrefixHasher) u64 {
        return self.worker_thread_id.load(.acquire);
    }

    fn workerMain(self: *AsyncPrefixHasher) void {
        self.worker_thread_id.store(@intCast(std.Thread.getCurrentId()), .release);
        while (true) {
            const head = self.req_head.load(.monotonic);
            const idx: usize = @intCast(head & self.mask);
            if (self.req_states[idx].load(.acquire) == @backingInt(RingSlotState.ready)) {
                const job = self.req_slots[idx];
                self.req_slots[idx] = .{};
                self.req_head.store(head +% 1, .monotonic);
                self.req_states[idx].store(@backingInt(RingSlotState.empty), .release);
                const result = self.executeJob(job);
                if (job.tokens) |toks| self.allocator.free(toks);
                self.pushResult(result);
                continue;
            }
            if (self.stop.load(.acquire)) return;
            const seq = self.doorbell.load(.acquire);
            if (self.req_states[idx].load(.acquire) == @backingInt(RingSlotState.ready)) continue;
            if (self.stop.load(.acquire)) return;
            self.io.futexWaitUncancelable(u32, &self.doorbell.raw, seq);
        }
    }

    fn executeJob(self: *AsyncPrefixHasher, job: JobSlot) HashResult {
        const toks: []const u32 = job.tokens orelse &.{};
        const blocks = block_hash.fullBlockCount(toks.len, job.scope.block_tokens) catch |e| {
            return .{
                .job_id = job.job_id,
                .scope = job.scope,
                .block_count = 0,
                .chain_digests = &.{},
                .slice_digests = null,
                .err = e,
            };
        };
        if (blocks == 0) {
            return .{
                .job_id = job.job_id,
                .scope = job.scope,
                .block_count = 0,
                .chain_digests = &.{},
                .slice_digests = if (job.want_slice_digests) &.{} else null,
                .err = null,
            };
        }
        const chain_buf = self.allocator.alloc(Digest, blocks) catch {
            return .{
                .job_id = job.job_id,
                .scope = job.scope,
                .block_count = 0,
                .chain_digests = &.{},
                .slice_digests = null,
                .err = error.PrefixLengthOverflow,
            };
        };
        const slice_buf: ?[]Digest = if (job.want_slice_digests)
            self.allocator.alloc(Digest, blocks) catch {
                self.allocator.free(chain_buf);
                return .{
                    .job_id = job.job_id,
                    .scope = job.scope,
                    .block_count = 0,
                    .chain_digests = &.{},
                    .slice_digests = null,
                    .err = error.PrefixLengthOverflow,
                };
            }
        else
            null;
        const written = block_hash.chainPrefixDigests(toks, job.scope, chain_buf, slice_buf) catch |e| {
            self.allocator.free(chain_buf);
            if (slice_buf) |s| self.allocator.free(s);
            return .{
                .job_id = job.job_id,
                .scope = job.scope,
                .block_count = 0,
                .chain_digests = &.{},
                .slice_digests = null,
                .err = e,
            };
        };
        _ = self.blocks_hashed.fetchAdd(written, .monotonic);
        return .{
            .job_id = job.job_id,
            .scope = job.scope,
            .block_count = written,
            .chain_digests = chain_buf,
            .slice_digests = slice_buf,
            .err = null,
        };
    }

    fn pushResult(self: *AsyncPrefixHasher, result: HashResult) void {
        const tail = self.res_tail.load(.monotonic);
        const idx: usize = @intCast(tail & self.mask);
        while (self.res_states[idx].load(.acquire) != @backingInt(RingSlotState.empty)) {
            if (self.stop.load(.acquire)) {
                var dropped = result;
                dropped.deinit(self.allocator);
                return;
            }
            const seq = self.done_doorbell.load(.acquire);
            if (self.res_states[idx].load(.acquire) == @backingInt(RingSlotState.empty)) break;
            if (self.stop.load(.acquire)) {
                var dropped = result;
                dropped.deinit(self.allocator);
                return;
            }
            self.io.futexWaitUncancelable(u32, &self.done_doorbell.raw, seq);
        }
        self.res_slots[idx] = result;
        self.res_tail.store(tail +% 1, .monotonic);
        self.res_states[idx].store(@backingInt(RingSlotState.ready), .release);
        _ = self.jobs_completed.fetchAdd(1, .monotonic);
        _ = self.done_doorbell.fetchAdd(1, .release);
        self.io.futexWake(u32, &self.done_doorbell.raw, 1);
    }
};

/// Accounting and matched prefix summary returned by `chunkedPrefixLookup`.
pub const ChunkedLookupResult = struct {
    matched_blocks: u32 = 0,
    matched_tokens: usize = 0,
    physical_block_ids_written: u32 = 0,
    binary_search_probes: u32 = 0,
    chunk_probes: u32 = 0,
    hole_truncated: bool = false,
    collision_detected: bool = false,
    truncated_by_output_cap: bool = false,
};

fn entryMatchesAt(
    index: *const PrefixIndex,
    chain_digests: []const Digest,
    slice_digests: ?[]const Digest,
    scope: PrefixScope,
    block_idx: u32,
) ?radix.BlockEntry {
    const entry = index.getEntry(chain_digests[block_idx]) orelse return null;
    const prev = if (block_idx == 0) block_hash.zero_digest else chain_digests[block_idx - 1];
    if (entry.kv_format_id != scope.kv_format_id) return null;
    if (entry.depth_blocks != block_idx + 1) return null;
    if (!std.mem.eql(u8, &entry.weight_revision_sha, &scope.weight_revision_sha)) return null;
    if (!std.mem.eql(u8, &entry.parent_digest, &prev)) return null;
    if (slice_digests) |sd| {
        if (!std.mem.eql(u8, &entry.token_slice_digest, &sd[block_idx])) return null;
    }
    return entry;
}

/// Binary-searches pre-hashed prefix blocks in strides of `chunk` (default 16), failing closed on holes.
pub fn chunkedPrefixLookup(
    index: *const PrefixIndex,
    chain_digests: []const Digest,
    slice_digests: ?[]const Digest,
    scope: PrefixScope,
    chunk_size: u32,
    out_physical_block_ids: ?[]u64,
) AsyncHashError!ChunkedLookupResult {
    try scope.validate();
    if (chunk_size == 0) return error.InvalidChunkSize;
    if (scope.block_tokens != index.block_tokens) return error.InvalidBlockSize;
    if (slice_digests) |sd| {
        if (sd.len < chain_digests.len) return error.InvalidBlockLength;
    }
    const n_u32 = std.math.cast(u32, chain_digests.len) orelse return error.PrefixLengthOverflow;
    if (n_u32 == 0) return .{};

    var res = ChunkedLookupResult{};
    // Fast check block 0 so total misses cost a single hash lookup.
    res.chunk_probes += 1;
    if (entryMatchesAt(index, chain_digests, slice_digests, scope, 0) == null) return res;

    // Clamp chunk size to n_u32 so extreme values (including maxInt(u32)) never overflow.
    const eff_chunk: u32 = @min(chunk_size, n_u32);
    const num_chunks: u32 = std.math.divCeil(u32, n_u32, eff_chunk) catch unreachable;
    var lo_chunk: u32 = 0;
    var hi_chunk: u32 = num_chunks;
    while (lo_chunk < hi_chunk) {
        const mid_chunk = lo_chunk + (hi_chunk - lo_chunk) / 2;
        const end_u64 = @min(
            (@as(u64, mid_chunk) + 1) * @as(u64, eff_chunk) - 1,
            @as(u64, n_u32 - 1),
        );
        const end_block: u32 = @intCast(end_u64);
        res.chunk_probes += 1;
        res.binary_search_probes += 1;
        if (entryMatchesAt(index, chain_digests, slice_digests, scope, end_block) != null) {
            lo_chunk = mid_chunk + 1;
        } else {
            hi_chunk = mid_chunk;
        }
    }

    // Refine exact transition block inside [lo_block .. hi_block), strictly bounded by n_u32.
    var lo_block: u32 = @intCast(@min(@as(u64, lo_chunk) * @as(u64, eff_chunk), @as(u64, n_u32)));
    var hi_block: u32 = @intCast(@min(@as(u64, lo_block) + @as(u64, eff_chunk), @as(u64, n_u32)));
    while (lo_block < hi_block) {
        const mid = lo_block + (hi_block - lo_block) / 2;
        res.binary_search_probes += 1;
        if (entryMatchesAt(index, chain_digests, slice_digests, scope, mid) != null) {
            lo_block = mid + 1;
        } else {
            hi_block = mid;
        }
    }
    const candidate_blocks: u32 = @min(lo_block, n_u32);

    // Collect physical IDs and verify zero interior eviction holes or scope collisions.
    var verified: u32 = 0;
    while (verified < candidate_blocks) : (verified += 1) {
        const entry = entryMatchesAt(index, chain_digests, slice_digests, scope, verified) orelse {
            if (index.getEntry(chain_digests[verified]) != null) {
                res.collision_detected = true;
            } else {
                res.hole_truncated = true;
            }
            break;
        };
        if (out_physical_block_ids) |out_ids| {
            if (@as(usize, verified) < out_ids.len) {
                out_ids[verified] = entry.physical_block_id;
                res.physical_block_ids_written += 1;
            } else {
                res.truncated_by_output_cap = true;
            }
        }
    }
    res.matched_blocks = verified;
    res.matched_tokens = @as(usize, verified) * @as(usize, scope.block_tokens);
    return res;
}

/// RLE segment representing either a present physical block ID or a compressed run of null blocks.
pub const RleSegment = union(enum) {
    block_id: u64,
    null_run: u32,
};

/// Compresses nullable block-ID arrays by run-length encoding contiguous `null` spans losslessly.
pub fn encodeRleNullBlocks(
    allocator: Allocator,
    blocks: []const ?u64,
) AsyncHashError![]RleSegment {
    var list: std.ArrayListUnmanaged(RleSegment) = .empty;
    errdefer list.deinit(allocator);

    var null_count: u32 = 0;
    for (blocks) |maybe_id| {
        if (maybe_id) |id| {
            if (null_count > 0) {
                try list.append(allocator, .{ .null_run = null_count });
                null_count = 0;
            }
            try list.append(allocator, .{ .block_id = id });
        } else {
            if (null_count == std.math.maxInt(u32)) {
                try list.append(allocator, .{ .null_run = null_count });
                null_count = 0;
            }
            null_count += 1;
        }
    }
    if (null_count > 0) {
        try list.append(allocator, .{ .null_run = null_count });
    }
    return list.toOwnedSlice(allocator);
}

/// Computes the exact expanded block count represented by an RLE null-block segment slice.
pub fn decodedRleLength(segments: []const RleSegment) AsyncHashError!usize {
    var total: usize = 0;
    for (segments) |seg| {
        switch (seg) {
            .block_id => total = std.math.add(usize, total, 1) catch return error.PrefixLengthOverflow,
            .null_run => |run| {
                if (run == 0) return error.InvalidRleStream;
                total = std.math.add(usize, total, @as(usize, run)) catch return error.PrefixLengthOverflow;
            },
        }
    }
    return total;
}

/// Reconstructs the exact nullable physical block-ID slice from RLE segments into `out`.
pub fn decodeRleNullBlocks(segments: []const RleSegment, out: []?u64) AsyncHashError!usize {
    const needed = try decodedRleLength(segments);
    if (out.len < needed) return error.BufferTooSmall;
    var pos: usize = 0;
    for (segments) |seg| {
        switch (seg) {
            .block_id => |id| {
                out[pos] = id;
                pos += 1;
            },
            .null_run => |run| {
                const count: usize = @as(usize, run);
                @memset(out[pos .. pos + count], null);
                pos += count;
            },
        }
    }
    return pos;
}
