//! Per-request DFlash2 acceptance, rewind planning, isolated per-slot readback pool, and fail-closed drain.
const std = @import("std");
const packer = @import("packer.zig");

pub const VerifyError = error{
    NonFiniteLogit,
    EmptyLogits,
    BadSamplingParams,
    InvalidSlot,
    SlotBusy,
    StaleGeneration,
    SlotAliasDetected,
    PoolQuarantined,
    LogitsShapeMismatch,
    MetalCommandFailed,
    DeviceLost,
    SyncTimeout,
    OutOfMemory,
};

pub const DrainError = error{
    MetalCommandFailed,
    DeviceLost,
    SyncTimeout,
};

pub const AcceptResult = struct {
    request_id: u64,
    slot: u8,
    committed_tokens: [packer.max_block_rows]u32 = @splat(0),
    committed_count: u8 = 0,
    accepted_drafts: u8 = 0,
    rewind_tokens: u8 = 0,
    new_kv_len: u32 = 0,
    pages_to_keep: u32 = 0,
    pages_to_release: u32 = 0,

    pub fn committedSlice(self: *const AcceptResult) []const u32 {
        return self.committed_tokens[0..self.committed_count];
    }
};

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Deterministic unit uniform in (0, 1) keyed solely on (seed, stream_salt, abs_pos, vocab_index).
pub fn keyedUniform(seed: u64, stream_salt: u64, abs_pos: u32, vocab_index: u32) f32 {
    const h0 = splitMix64(seed ^ (stream_salt *% 0xd6e8feb86659fd93));
    const h1 = splitMix64(h0 ^ (@as(u64, abs_pos) << 32) ^ @as(u64, vocab_index));
    const mantissa: u32 = @intCast((h1 >> 40) & 0x00ff_ffff);
    const u = (@as(f32, @floatFromInt(mantissa)) + 0.5) / 16777216.0;
    return @min(@max(u, 1e-7), 1.0 - 1e-7);
}

/// Fixed-order FP32 token selector: greedy argmax at T=0, or keyed Gumbel-max with top-k / top-p at T>0.
pub fn selectToken(
    a: std.mem.Allocator,
    logits: []const f32,
    params: packer.SamplingParams,
    abs_pos: u32,
) VerifyError!u32 {
    if (logits.len == 0) return error.EmptyLogits;
    if (!std.math.isFinite(params.temperature) or params.temperature < 0.0) return error.BadSamplingParams;
    if (!std.math.isFinite(params.top_p) or params.top_p <= 0.0 or params.top_p > 1.0) return error.BadSamplingParams;

    if (params.temperature == 0.0) {
        var best_idx: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (logits, 0..) |val, idx| {
            if (!std.math.isFinite(val)) return error.NonFiniteLogit;
            if (idx == 0 or val > best_val) {
                best_val = val;
                best_idx = @intCast(idx);
            }
        }
        return best_idx;
    }

    const Cand = struct { id: u32, scaled: f32 };
    const cands = try a.alloc(Cand, logits.len);
    defer a.free(cands);

    var max_scaled: f32 = -std.math.inf(f32);
    for (logits, 0..) |val, idx| {
        if (!std.math.isFinite(val)) return error.NonFiniteLogit;
        const scaled = val / params.temperature;
        cands[idx] = .{ .id = @intCast(idx), .scaled = scaled };
        if (scaled > max_scaled) max_scaled = scaled;
    }

    std.sort.pdq(Cand, cands, {}, struct {
        fn less(_: void, lhs: Cand, rhs: Cand) bool {
            if (lhs.scaled != rhs.scaled) return lhs.scaled > rhs.scaled;
            return lhs.id < rhs.id;
        }
    }.less);

    var active_len: usize = cands.len;
    if (params.top_k > 0 and params.top_k < active_len) active_len = params.top_k;

    if (params.top_p < 1.0) {
        var prob_sum: f32 = 0.0;
        for (cands[0..active_len]) |c| prob_sum += @exp(c.scaled - max_scaled);
        const inv = 1.0 / prob_sum;
        var cum: f32 = 0.0;
        var cut: usize = active_len;
        for (cands[0..active_len], 0..) |c, i| {
            cum += @exp(c.scaled - max_scaled) * inv;
            if (cum >= params.top_p) {
                cut = i + 1;
                break;
            }
        }
        active_len = @max(@as(usize, 1), cut);
    }

    var best_id: u32 = cands[0].id;
    var best_score: f32 = -std.math.inf(f32);
    for (cands[0..active_len], 0..) |c, i| {
        const u = keyedUniform(params.seed, params.stream_salt, abs_pos, c.id);
        const gumbel = -@log(-@log(u));
        const score = c.scaled + gumbel;
        if (i == 0 or score > best_score or (score == best_score and c.id < best_id)) {
            best_score = score;
            best_id = c.id;
        }
    }
    return best_id;
}

/// Computes exact per-request speculative acceptance, bonus token emission, and KV page rewind counts.
pub fn planAcceptance(
    a: std.mem.Allocator,
    span: packer.RequestSpan,
    draft_tokens: []const u32,
    row_logits: []const f32,
    vocab: u32,
    page_tokens: u32,
) VerifyError!AcceptResult {
    const expected_rows: usize = 1 + draft_tokens.len;
    if (span.row_count != expected_rows) return error.LogitsShapeMismatch;
    const vocab_usize: usize = vocab;
    if (row_logits.len != expected_rows * vocab_usize) return error.LogitsShapeMismatch;

    var res: AcceptResult = .{
        .request_id = span.request_id,
        .slot = span.slot,
    };

    const anchor_tok = try selectToken(a, row_logits[0..vocab_usize], span.sampling, span.kv_len);
    res.committed_tokens[0] = anchor_tok;
    var committed: u8 = 1;
    var accepted: u8 = 0;

    for (draft_tokens, 0..) |draft, i| {
        if (res.committed_tokens[i] != draft) break;
        accepted += 1;
        const row_off = (i + 1) * vocab_usize;
        const next_pos = span.kv_len + @as(u32, @intCast(i + 1));
        const next_tok = try selectToken(a, row_logits[row_off .. row_off + vocab_usize], span.sampling, next_pos);
        res.committed_tokens[committed] = next_tok;
        committed += 1;
    }

    res.committed_count = committed;
    res.accepted_drafts = accepted;
    res.rewind_tokens = @intCast(draft_tokens.len - accepted);
    res.new_kv_len = span.kv_len + committed;
    res.pages_to_keep = packer.pagesNeeded(res.new_kv_len, page_tokens) catch return error.LogitsShapeMismatch;
    res.pages_to_release = if (span.page_count > res.pages_to_keep) span.page_count - res.pages_to_keep else 0;
    return res;
}

pub const DrainSync = struct {
    ctx: *anyopaque,
    waitFn: *const fn (ctx: *anyopaque, flight_id: u64) DrainError!void,
};

pub const SlotHandle = struct {
    slot: u8,
    generation: u64,
    flight_id: u64,
};

const SlotBuffer = struct {
    storage: ?[]f32 = null,
    in_flight: bool = false,
    retained: bool = false,
    generation: u64 = 0,
    flight_id: u64 = 0,
    owner_request_id: u64 = 0,
    active_rows: u32 = 0,
};

/// Isolated per-slot async readback pool with strict non-aliasing and fail-closed drain retention.
pub const ReadbackPool = struct {
    a: std.mem.Allocator,
    vocab: u32,
    slot_capacity: usize,
    slots: [packer.max_streams]SlotBuffer = @splat(.{}),
    next_flight_id: u64 = 1,
    quarantined: bool = false,
    last_failed_flight: ?u64 = null,
    retained_count: u32 = 0,

    pub fn init(a: std.mem.Allocator, vocab: u32) VerifyError!ReadbackPool {
        const cap = std.math.mul(usize, packer.max_block_rows, vocab) catch return error.OutOfMemory;
        var pool: ReadbackPool = .{
            .a = a,
            .vocab = vocab,
            .slot_capacity = cap,
        };
        var count: usize = 0;
        errdefer {
            for (0..count) |i| {
                if (pool.slots[i].storage) |buf| a.free(buf);
            }
        }
        for (0..packer.max_streams) |i| {
            pool.slots[i].storage = try a.alloc(f32, cap);
            count += 1;
        }
        return pool;
    }

    pub fn acquireSlot(self: *ReadbackPool, slot: u8, request_id: u64, row_count: u32) VerifyError!SlotHandle {
        if (self.quarantined) return error.PoolQuarantined;
        if (slot >= packer.max_streams) return error.InvalidSlot;
        if (row_count == 0 or row_count > packer.max_block_rows) return error.LogitsShapeMismatch;
        var s = &self.slots[slot];
        if (s.in_flight or s.retained or s.storage == null) return error.SlotBusy;
        s.in_flight = true;
        s.generation += 1;
        s.flight_id = self.next_flight_id;
        self.next_flight_id += 1;
        s.owner_request_id = request_id;
        s.active_rows = row_count;
        return .{ .slot = slot, .generation = s.generation, .flight_id = s.flight_id };
    }

    pub fn writeSlotLogits(
        self: *ReadbackPool,
        handle: SlotHandle,
        logits: []const f32,
        planted_alias_to_zero: bool,
    ) VerifyError!void {
        if (self.quarantined) return error.PoolQuarantined;
        if (handle.slot >= packer.max_streams) return error.InvalidSlot;
        const target_slot: u8 = if (planted_alias_to_zero) 0 else handle.slot;
        if (planted_alias_to_zero and handle.slot != 0) {
            if (self.slots[0].in_flight and self.slots[0].owner_request_id != self.slots[handle.slot].owner_request_id) {
                const victim = self.slots[0].storage.?;
                @memcpy(victim[0..logits.len], logits);
                return error.SlotAliasDetected;
            }
        }
        const s = &self.slots[target_slot];
        if (!s.in_flight or s.generation != handle.generation) return error.StaleGeneration;
        const expected = @as(usize, s.active_rows) * self.vocab;
        if (logits.len != expected) return error.LogitsShapeMismatch;
        @memcpy(s.storage.?[0..logits.len], logits);
    }

    pub fn readSlotLogits(self: *const ReadbackPool, handle: SlotHandle) VerifyError![]const f32 {
        if (handle.slot >= packer.max_streams) return error.InvalidSlot;
        const s = &self.slots[handle.slot];
        if (s.generation != handle.generation or s.storage == null) return error.StaleGeneration;
        const len = @as(usize, s.active_rows) * self.vocab;
        return s.storage.?[0..len];
    }

    pub fn completeSlot(self: *ReadbackPool, handle: SlotHandle, sync: DrainSync) VerifyError!void {
        if (handle.slot >= packer.max_streams) return error.InvalidSlot;
        var s = &self.slots[handle.slot];
        if (!s.in_flight or s.generation != handle.generation) return error.StaleGeneration;
        sync.waitFn(sync.ctx, handle.flight_id) catch |err| {
            self.quarantineActive(handle.flight_id);
            return err;
        };
        s.in_flight = false;
    }

    fn quarantineActive(self: *ReadbackPool, failed_flight: u64) void {
        self.quarantined = true;
        self.last_failed_flight = failed_flight;
        for (&self.slots) |*s| {
            if (s.in_flight and !s.retained) {
                s.retained = true;
                self.retained_count += 1;
            }
        }
    }

    /// Fail-closed teardown drain: retains active GPU-referenced buffers on any sync error.
    pub fn teardownDrain(self: *ReadbackPool, sync: DrainSync) DrainError!void {
        var first_err: ?DrainError = null;
        for (&self.slots) |*s| {
            if (!s.in_flight) continue;
            if (sync.waitFn(sync.ctx, s.flight_id)) |_| {
                s.in_flight = false;
            } else |err| {
                if (first_err == null) first_err = err;
                self.quarantineActive(s.flight_id);
            }
        }
        if (first_err) |err| return err;
        for (&self.slots) |*s| {
            if (s.storage) |buf| {
                if (!s.retained) {
                    self.a.free(buf);
                    s.storage = null;
                }
            }
        }
    }

    /// Test-only post-device-reset reclamation of retained buffers to prevent test allocator leaks.
    pub fn releaseRetainedAfterDeviceReset(self: *ReadbackPool) void {
        for (&self.slots) |*s| {
            if (s.storage) |buf| {
                self.a.free(buf);
                s.storage = null;
            }
            s.in_flight = false;
            s.retained = false;
        }
        self.retained_count = 0;
    }
};
