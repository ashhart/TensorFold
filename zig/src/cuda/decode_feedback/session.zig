//! Pipelined decode feedback controller with lagged async D2H token collection and deterministic overrun rollback.
const std = @import("std");
const ring_mod = @import("ring.zig");

pub const LaneSpec = struct {
    initial_token: u32,
    initial_seq_len: u32,
    initial_kv_pos: u32,
    max_tokens: u32,
    stop_token: u32,
    seed: u64,
    temperature: f32,
};

pub const LaneState = struct {
    seq_len: u32 = 0,
    kv_pos: u32 = 0,
    rng_pos: u32 = 0,
    emitted: u32 = 0,
    max_tokens: u32 = 0,
    stop_token: u32 = 0,
    seed: u64 = 0,
    temperature: f32 = 0.0,
    active: bool = false,
    last_token: u32 = 0,
};

pub const Mutations = struct {
    skip_consumed_fence: bool = false,
    skip_overrun_rollback: bool = false,
    corrupt_slot_index: bool = false,
};

pub const Stats = struct {
    steps_launched: u64 = 0,
    overrun_rollbacks: u64 = 0,
    critical_path_syncs: u64 = 0,
    tokens_emitted: u64 = 0,
};

pub const CommittedStep = struct {
    lane: usize,
    token: u32,
    logprob: f32,
};

pub fn Session(comptime Ops: type, comptime Model: type) type {
    const RingT = ring_mod.Ring(Ops);
    return struct {
        const Self = @This();

        const Checkpoint = struct {
            seq_len: u32,
            kv_pos: u32,
            rng_pos: u32,
            last_token: u32,
            active: bool,
        };

        gpa: std.mem.Allocator,
        ring: RingT,
        lanes: []LaneState,
        checkpoints: []Checkpoint,
        positions_scratch: []u32,
        seq_lens_scratch: []u32,
        block_table_scratch: []u32,
        seed_tokens_scratch: []u32,
        lagged_tokens_scratch: []u32,
        emitted: std.ArrayList(CommittedStep) = .empty,
        mutations: Mutations = .{},
        stats: Stats = .{},

        pub fn init(
            gpa: std.mem.Allocator,
            ops: *Ops,
            cfg: ring_mod.Config,
            compute_stream: Ops.Stream,
            copy_stream: Ops.Stream,
        ) !Self {
            var ring = try RingT.init(ops, cfg, compute_stream, copy_stream);
            errdefer ring.deinit();
            const lanes = try gpa.alloc(LaneState, cfg.max_batch);
            errdefer gpa.free(lanes);
            @memset(lanes, .{});
            const checkpoints = try gpa.alloc(Checkpoint, cfg.max_batch);
            errdefer gpa.free(checkpoints);
            const positions_scratch = try gpa.alloc(u32, cfg.max_batch);
            errdefer gpa.free(positions_scratch);
            const seq_lens_scratch = try gpa.alloc(u32, cfg.max_batch);
            errdefer gpa.free(seq_lens_scratch);
            const block_elems = try std.math.mul(usize, cfg.max_batch, cfg.max_blocks_per_seq);
            const block_table_scratch = try gpa.alloc(u32, block_elems);
            errdefer gpa.free(block_table_scratch);
            for (block_table_scratch, 0..) |*slot_id, idx| slot_id.* = @intCast(idx);
            const seed_tokens_scratch = try gpa.alloc(u32, cfg.max_batch);
            errdefer gpa.free(seed_tokens_scratch);
            const lagged_tokens_scratch = try gpa.alloc(u32, cfg.max_batch);
            errdefer gpa.free(lagged_tokens_scratch);
            return .{
                .gpa = gpa,
                .ring = ring,
                .lanes = lanes,
                .checkpoints = checkpoints,
                .positions_scratch = positions_scratch,
                .seq_lens_scratch = seq_lens_scratch,
                .block_table_scratch = block_table_scratch,
                .seed_tokens_scratch = seed_tokens_scratch,
                .lagged_tokens_scratch = lagged_tokens_scratch,
            };
        }

        pub fn deinit(self: *Self) void {
            self.emitted.deinit(self.gpa);
            self.gpa.free(self.lagged_tokens_scratch);
            self.gpa.free(self.seed_tokens_scratch);
            self.gpa.free(self.block_table_scratch);
            self.gpa.free(self.seq_lens_scratch);
            self.gpa.free(self.positions_scratch);
            self.gpa.free(self.checkpoints);
            self.gpa.free(self.lanes);
            self.ring.deinit();
        }

        /// Room for `steps` tokens plus the one speculative step launched before a lane's stop is read back.
        pub fn headroom(start: u32, steps: u32) bool {
            const end = std.math.add(u32, start, steps) catch return false;
            return end < std.math.maxInt(u32);
        }

        const turn_emitted_prealloc_cap: usize = 4096;

        pub fn configureTurn(self: *Self, specs: []const LaneSpec) !void {
            if (specs.len == 0 or specs.len > self.ring.layout.max_batch) return error.InvalidBatchSize;
            var expected_emitted: usize = 0;
            for (specs) |sp| {
                if (!headroom(sp.initial_kv_pos, sp.max_tokens) or !headroom(sp.initial_seq_len, sp.max_tokens))
                    return error.PositionOverflow;
                expected_emitted = @min(expected_emitted +| @as(usize, sp.max_tokens), turn_emitted_prealloc_cap);
            }
            try self.emitted.ensureTotalCapacity(self.gpa, expected_emitted);
            self.emitted.clearRetainingCapacity();
            for (specs, 0..) |sp, i| {
                self.lanes[i] = .{
                    .seq_len = sp.initial_seq_len,
                    .kv_pos = sp.initial_kv_pos,
                    .rng_pos = sp.initial_seq_len,
                    .emitted = 0,
                    .max_tokens = sp.max_tokens,
                    .stop_token = sp.stop_token,
                    .seed = sp.seed,
                    .temperature = sp.temperature,
                    .active = sp.max_tokens > 0,
                    .last_token = sp.initial_token,
                };
                self.seed_tokens_scratch[i] = sp.initial_token;
            }
        }

        fn anyActive(self: *const Self, batch: usize) bool {
            for (self.lanes[0..batch]) |lane| if (lane.active) return true;
            return false;
        }

        fn buildInputs(self: *Self, batch: usize) void {
            for (0..batch) |i| {
                const lane = self.lanes[i];
                self.positions_scratch[i] = lane.kv_pos;
                self.seq_lens_scratch[i] = lane.seq_len;
            }
        }

        fn snapshotLanes(self: *Self, batch: usize) void {
            for (0..batch) |i| {
                const l = self.lanes[i];
                self.checkpoints[i] = .{
                    .seq_len = l.seq_len,
                    .kv_pos = l.kv_pos,
                    .rng_pos = l.rng_pos,
                    .last_token = l.last_token,
                    .active = l.active,
                };
            }
        }

        fn slotFor(self: *const Self, step: u64) usize {
            if (self.mutations.corrupt_slot_index) return 0;
            return RingT.slotIndex(step);
        }

        fn launchOneStep(self: *Self, model: *Model, step: u64, batch: usize) !usize {
            for (self.lanes[0..batch]) |lane| {
                if (lane.active and !(headroom(lane.kv_pos, 0) and headroom(lane.seq_len, 0) and headroom(lane.rng_pos, 0)))
                    return error.PositionOverflow;
            }
            const idx = self.slotFor(step);
            self.buildInputs(batch);
            const blocks = batch * self.ring.layout.max_blocks_per_seq;
            try self.ring.stageSlotInputs(
                idx,
                step,
                self.positions_scratch[0..batch],
                self.seq_lens_scratch[0..batch],
                self.block_table_scratch[0..blocks],
                self.mutations.skip_consumed_fence,
            );
            const addrs = self.ring.addresses(idx);
            try model.enqueueDecodeStep(
                self.ring.compute_stream,
                addrs,
                self.lanes[0..batch],
                idx,
            );
            try self.ring.markStepQueuedAndCopyD2H(idx, batch);
            for (self.lanes[0..batch]) |*lane| {
                if (!lane.active) continue;
                lane.kv_pos += 1;
                lane.seq_len += 1;
                lane.rng_pos += 1;
            }
            self.stats.steps_launched += 1;
            return idx;
        }

        pub fn runTurnPipelined(self: *Self, model: *Model, batch: usize) !void {
            if (!self.anyActive(batch)) return;
            try self.ring.seedFeedbackTokens(0, self.seed_tokens_scratch[0..batch]);

            var step: u64 = 0;
            var prev_slot: ?usize = null;
            var prev_active_mask: [64]bool = @splat(false);
            if (batch > prev_active_mask.len) return error.InvalidBatchSize;

            while (self.anyActive(batch)) {
                self.snapshotLanes(batch);
                var cur_active: [64]bool = @splat(false);
                for (0..batch) |i| cur_active[i] = self.lanes[i].active;

                const cur_slot = try self.launchOneStep(model, step, batch);

                if (prev_slot) |ps| {
                    try self.ring.collectLaggedTokens(ps, self.lagged_tokens_scratch[0..batch]);
                    var need_rollback = false;
                    var rollback_mask: [64]bool = @splat(false);
                    for (0..batch) |i| {
                        if (!prev_active_mask[i]) continue;
                        const tok = self.lagged_tokens_scratch[i];
                        const lp = model.lastLogprob(ps, i);
                        try self.emitted.append(self.gpa, .{ .lane = i, .token = tok, .logprob = lp });
                        self.stats.tokens_emitted += 1;
                        self.lanes[i].emitted += 1;
                        self.lanes[i].last_token = tok;
                        if (tok == self.lanes[i].stop_token or self.lanes[i].emitted >= self.lanes[i].max_tokens) {
                            self.lanes[i].active = false;
                            if (cur_active[i]) {
                                need_rollback = true;
                                rollback_mask[i] = true;
                            }
                        }
                    }
                    if (need_rollback) {
                        try self.ring.syncComputeSlot(cur_slot);
                        if (!self.mutations.skip_overrun_rollback) {
                            for (0..batch) |i| {
                                if (!rollback_mask[i]) continue;
                                const cp = self.checkpoints[i];
                                self.lanes[i].seq_len = cp.seq_len;
                                self.lanes[i].kv_pos = cp.kv_pos;
                                self.lanes[i].rng_pos = cp.rng_pos;
                                model.rollbackOverrun(i, cp.kv_pos);
                                self.stats.overrun_rollbacks += 1;
                            }
                        }
                        if (!self.anyActive(batch)) {
                            // Drain the discarded overrun D2H copy cleanly so the ring slot is idle.
                            try self.ring.collectLaggedTokens(cur_slot, self.lagged_tokens_scratch[0..batch]);
                            prev_slot = null;
                            break;
                        }
                        for (0..batch) |i| {
                            if (rollback_mask[i]) cur_active[i] = false;
                        }
                    }
                }
                prev_slot = cur_slot;
                prev_active_mask = cur_active;
                step += 1;
            }

            if (prev_slot) |ps| {
                try self.ring.collectLaggedTokens(ps, self.lagged_tokens_scratch[0..batch]);
                for (0..batch) |i| {
                    if (!prev_active_mask[i]) continue;
                    const tok = self.lagged_tokens_scratch[i];
                    const lp = model.lastLogprob(ps, i);
                    try self.emitted.append(self.gpa, .{ .lane = i, .token = tok, .logprob = lp });
                    self.stats.tokens_emitted += 1;
                    self.lanes[i].emitted += 1;
                    self.lanes[i].last_token = tok;
                    if (tok == self.lanes[i].stop_token or self.lanes[i].emitted >= self.lanes[i].max_tokens) {
                        self.lanes[i].active = false;
                    }
                }
            }
            try self.ring.syncComputeSlot(self.slotFor(step -| 1));
        }
    };
}
