//! 2-slot double-buffered decode input ring: fixed device addresses, per-slot token words and per-slot event fences.
const std = @import("std");

pub const slot_count: usize = 2;

pub const Config = struct {
    max_batch: usize,
    max_blocks_per_seq: usize,
};

pub const Layout = struct {
    max_batch: usize,
    max_blocks_per_seq: usize,
    tokens_bytes: usize,
    positions_bytes: usize,
    seq_lens_bytes: usize,
    block_table_bytes: usize,
    slot_input_bytes: usize,
    total_device_bytes: usize,
    total_pinned_bytes: usize,

    pub fn compute(cfg: Config) error{ InvalidConfig, Overflow }!Layout {
        if (cfg.max_batch == 0 or cfg.max_blocks_per_seq == 0) return error.InvalidConfig;
        const tokens_bytes = std.math.mul(usize, cfg.max_batch, @sizeOf(u32)) catch return error.Overflow;
        const positions_bytes = tokens_bytes;
        const seq_lens_bytes = tokens_bytes;
        const block_elems = std.math.mul(usize, cfg.max_batch, cfg.max_blocks_per_seq) catch return error.Overflow;
        const block_table_bytes = std.math.mul(usize, block_elems, @sizeOf(u32)) catch return error.Overflow;
        const pos_seq = std.math.add(usize, positions_bytes, seq_lens_bytes) catch return error.Overflow;
        const slot_input_bytes = std.math.add(usize, pos_seq, block_table_bytes) catch return error.Overflow;
        const slot_dev_each = std.math.add(usize, slot_input_bytes, tokens_bytes) catch return error.Overflow;
        const total_device_bytes = std.math.mul(usize, slot_dev_each, slot_count) catch return error.Overflow;
        const slot_pin_each = std.math.add(usize, slot_input_bytes, tokens_bytes) catch return error.Overflow;
        const total_pinned_bytes = std.math.mul(usize, slot_pin_each, slot_count) catch return error.Overflow;
        return .{
            .max_batch = cfg.max_batch,
            .max_blocks_per_seq = cfg.max_blocks_per_seq,
            .tokens_bytes = tokens_bytes,
            .positions_bytes = positions_bytes,
            .seq_lens_bytes = seq_lens_bytes,
            .block_table_bytes = block_table_bytes,
            .slot_input_bytes = slot_input_bytes,
            .total_device_bytes = total_device_bytes,
            .total_pinned_bytes = total_pinned_bytes,
        };
    }
};

pub const SlotAddresses = struct {
    /// The step's input tokens: the other slot's word, which the previous step sampled into.
    feedback_tokens_addr: u64,
    /// Where the step samples: this slot's own word, read back to the host while the next step runs.
    sampled_tokens_addr: u64,
    positions_addr: u64,
    seq_lens_addr: u64,
    block_table_addr: u64,
};

pub fn Ring(comptime Ops: type) type {
    return struct {
        const Self = @This();
        pub const Slot = struct {
            positions_pin: ?Ops.PinnedBuf = null,
            seq_lens_pin: ?Ops.PinnedBuf = null,
            block_table_pin: ?Ops.PinnedBuf = null,
            d2h_tokens_pin: ?Ops.PinnedBuf = null,
            tokens_dev: ?Ops.DeviceBuf = null,
            positions_dev: ?Ops.DeviceBuf = null,
            seq_lens_dev: ?Ops.DeviceBuf = null,
            block_table_dev: ?Ops.DeviceBuf = null,
            consumed_ev: ?Ops.Event = null,
            d2h_ready_ev: ?Ops.Event = null,
            in_flight: bool = false,
            d2h_pending: bool = false,
            step_id: u64 = 0,
            batch_len: usize = 0,
        };

        ops: *Ops,
        layout: Layout,
        compute_stream: Ops.Stream,
        copy_stream: Ops.Stream,
        sample_done_ev: ?Ops.Event = null,
        slots: [slot_count]Slot = .{ .{}, .{} },
        failed: bool = false,
        /// Set when a stream would not drain at teardown: every buffer and event stays allocated for queued work.
        retained: bool = false,
        /// Negative control only: both slots share one token word, so step n+1 overwrites the word step n copies out.
        shared_token_word: bool = false,
        fence_waits: u64 = 0,
        d2h_waits: u64 = 0,

        pub fn init(ops: *Ops, cfg: Config, compute_stream: Ops.Stream, copy_stream: Ops.Stream) !Self {
            const layout = try Layout.compute(cfg);
            var self: Self = .{
                .ops = ops,
                .layout = layout,
                .compute_stream = compute_stream,
                .copy_stream = copy_stream,
            };
            errdefer self.deinit();
            self.sample_done_ev = try ops.createEvent();
            for (&self.slots) |*slot| {
                slot.positions_pin = try ops.allocPinned(layout.positions_bytes);
                slot.seq_lens_pin = try ops.allocPinned(layout.seq_lens_bytes);
                slot.block_table_pin = try ops.allocPinned(layout.block_table_bytes);
                slot.d2h_tokens_pin = try ops.allocPinned(layout.tokens_bytes);
                slot.tokens_dev = try ops.allocDevice(layout.tokens_bytes);
                slot.positions_dev = try ops.allocDevice(layout.positions_bytes);
                slot.seq_lens_dev = try ops.allocDevice(layout.seq_lens_bytes);
                slot.block_table_dev = try ops.allocDevice(layout.block_table_bytes);
                slot.consumed_ev = try ops.createEvent();
                slot.d2h_ready_ev = try ops.createEvent();
            }
            return self;
        }

        /// Frees only after both borrowed streams drain; otherwise keeps everything, so a later deinit may free it.
        pub fn deinit(self: *Self) void {
            self.ops.syncStream(self.compute_stream) catch return self.retain();
            self.ops.syncStream(self.copy_stream) catch return self.retain();
            self.retained = false;
            for (&self.slots) |*slot| {
                if (slot.d2h_ready_ev) |ev| self.ops.destroyEvent(ev);
                if (slot.consumed_ev) |ev| self.ops.destroyEvent(ev);
                if (slot.tokens_dev) |b| self.ops.freeDevice(b);
                if (slot.block_table_dev) |b| self.ops.freeDevice(b);
                if (slot.seq_lens_dev) |b| self.ops.freeDevice(b);
                if (slot.positions_dev) |b| self.ops.freeDevice(b);
                if (slot.d2h_tokens_pin) |b| self.ops.freePinned(b);
                if (slot.block_table_pin) |b| self.ops.freePinned(b);
                if (slot.seq_lens_pin) |b| self.ops.freePinned(b);
                if (slot.positions_pin) |b| self.ops.freePinned(b);
                slot.* = .{};
            }
            if (self.sample_done_ev) |ev| self.ops.destroyEvent(ev);
            self.sample_done_ev = null;
        }

        fn retain(self: *Self) void {
            self.failed = true;
            self.retained = true;
        }

        pub fn slotIndex(step_id: u64) usize {
            return @intCast(step_id % slot_count);
        }

        fn otherSlot(idx: usize) usize {
            return (idx + 1) % slot_count;
        }

        fn tokensDev(self: *const Self, idx: usize) Ops.DeviceBuf {
            return self.slots[if (self.shared_token_word) 0 else idx].tokens_dev.?;
        }

        pub fn addresses(self: *const Self, idx: usize) SlotAddresses {
            const slot = &self.slots[idx];
            return .{
                .feedback_tokens_addr = self.ops.deviceAddr(self.tokensDev(otherSlot(idx))),
                .sampled_tokens_addr = self.ops.deviceAddr(self.tokensDev(idx)),
                .positions_addr = self.ops.deviceAddr(slot.positions_dev.?),
                .seq_lens_addr = self.ops.deviceAddr(slot.seq_lens_dev.?),
                .block_table_addr = self.ops.deviceAddr(slot.block_table_dev.?),
            };
        }

        /// Seeds the input of the step that runs in slot `idx`: the other slot's token word.
        pub fn seedFeedbackTokens(self: *Self, idx: usize, tokens: []const u32) !void {
            if (self.failed) return error.DecodeFeedbackFailed;
            if (idx >= slot_count) return error.InvalidSlotIndex;
            if (tokens.len == 0 or tokens.len > self.layout.max_batch) return error.InvalidBatchSize;
            const source = otherSlot(idx);
            const slot = &self.slots[source];
            if (slot.d2h_pending) {
                self.ops.syncEvent(slot.d2h_ready_ev.?) catch |err| {
                    self.failed = true;
                    return err;
                };
                slot.d2h_pending = false;
            }
            const dst_bytes = self.ops.pinnedSlice(slot.d2h_tokens_pin.?)[0 .. tokens.len * 4];
            @memcpy(dst_bytes, std.mem.sliceAsBytes(tokens));
            self.ops.memcpyH2DAsync(self.tokensDev(source), slot.d2h_tokens_pin.?, tokens.len * 4, self.compute_stream) catch |err| {
                self.failed = true;
                return err;
            };
        }

        pub fn stageSlotInputs(
            self: *Self,
            idx: usize,
            step_id: u64,
            positions: []const u32,
            seq_lens: []const u32,
            block_table: []const u32,
            skip_fence: bool,
        ) !void {
            if (self.failed) return error.DecodeFeedbackFailed;
            if (idx >= slot_count) return error.InvalidSlotIndex;
            const batch = positions.len;
            if (batch == 0 or batch > self.layout.max_batch or seq_lens.len != batch) return error.InvalidBatchSize;
            const expected_blocks = std.math.mul(usize, batch, self.layout.max_blocks_per_seq) catch return error.Overflow;
            if (block_table.len != expected_blocks) return error.InvalidBlockTable;
            const slot = &self.slots[idx];
            if (slot.d2h_pending) {
                self.failed = true;
                return error.RingSlotCollision;
            }
            if (slot.in_flight and !skip_fence) {
                self.ops.syncEvent(slot.consumed_ev.?) catch |err| {
                    self.failed = true;
                    return err;
                };
                slot.in_flight = false;
                self.fence_waits += 1;
            }
            const pos_bytes = batch * @sizeOf(u32);
            const blk_bytes = expected_blocks * @sizeOf(u32);
            @memcpy(self.ops.pinnedSlice(slot.positions_pin.?)[0..pos_bytes], std.mem.sliceAsBytes(positions));
            @memcpy(self.ops.pinnedSlice(slot.seq_lens_pin.?)[0..pos_bytes], std.mem.sliceAsBytes(seq_lens));
            @memcpy(self.ops.pinnedSlice(slot.block_table_pin.?)[0..blk_bytes], std.mem.sliceAsBytes(block_table));
            self.ops.memcpyH2DAsync(slot.positions_dev.?, slot.positions_pin.?, pos_bytes, self.compute_stream) catch |err| {
                self.failed = true;
                return err;
            };
            self.ops.memcpyH2DAsync(slot.seq_lens_dev.?, slot.seq_lens_pin.?, pos_bytes, self.compute_stream) catch |err| {
                self.failed = true;
                return err;
            };
            self.ops.memcpyH2DAsync(slot.block_table_dev.?, slot.block_table_pin.?, blk_bytes, self.compute_stream) catch |err| {
                self.failed = true;
                return err;
            };
            slot.step_id = step_id;
            slot.batch_len = batch;
            slot.in_flight = true;
        }

        pub fn markStepQueuedAndCopyD2H(self: *Self, idx: usize, batch: usize) !void {
            if (self.failed) return error.DecodeFeedbackFailed;
            const slot = &self.slots[idx];
            self.ops.recordEvent(slot.consumed_ev.?, self.compute_stream) catch |err| {
                self.failed = true;
                return err;
            };
            self.ops.recordEvent(self.sample_done_ev.?, self.compute_stream) catch |err| {
                self.failed = true;
                return err;
            };
            self.ops.waitEvent(self.copy_stream, self.sample_done_ev.?) catch |err| {
                self.failed = true;
                return err;
            };
            self.ops.memcpyD2HAsync(slot.d2h_tokens_pin.?, self.tokensDev(idx), batch * @sizeOf(u32), self.copy_stream) catch |err| {
                self.failed = true;
                return err;
            };
            self.ops.recordEvent(slot.d2h_ready_ev.?, self.copy_stream) catch |err| {
                self.failed = true;
                return err;
            };
            slot.d2h_pending = true;
        }

        pub fn collectLaggedTokens(self: *Self, idx: usize, out: []u32) !void {
            if (self.failed) return error.DecodeFeedbackFailed;
            const slot = &self.slots[idx];
            if (!slot.d2h_pending or out.len != slot.batch_len) return error.InvalidBatchSize;
            self.ops.syncEvent(slot.d2h_ready_ev.?) catch |err| {
                self.failed = true;
                return err;
            };
            slot.d2h_pending = false;
            self.d2h_waits += 1;
            const src = self.ops.pinnedSlice(slot.d2h_tokens_pin.?)[0 .. out.len * @sizeOf(u32)];
            @memcpy(std.mem.sliceAsBytes(out), src);
        }

        pub fn syncComputeSlot(self: *Self, idx: usize) !void {
            if (self.failed) return error.DecodeFeedbackFailed;
            const slot = &self.slots[idx];
            if (!slot.in_flight) return;
            self.ops.syncEvent(slot.consumed_ev.?) catch |err| {
                self.failed = true;
                return err;
            };
            slot.in_flight = false;
            self.fence_waits += 1;
        }
    };
}
