//! Metal 4 staging-error latch, drain-before-error waitIdle, and explicit recovery state machine.
const encode_cache = @import("metal_encode_cache.zig");

pub const StageError = encode_cache.EncoderCache.StageError;
pub const WaitError = StageError || error{GpuTimeout};

/// Shared Metal 4 context lifecycle state: drains committed ticks before surfacing or clearing stage errors.
pub fn State(comptime Buf: type) type {
    return struct {
        const Self = @This();

        constants: encode_cache.ConstPages(Buf) = .{},
        stage_error: ?StageError = null,
        tick: u64 = 0,
        waited_tick: u64 = 0,
        cmd_used: usize = 0,

        pub fn hasPendingWork(self: *const Self) bool {
            return self.waited_tick != self.tick;
        }

        pub fn isPoisoned(self: *const Self) bool {
            return self.stage_error != null;
        }

        /// True iff GPU completion is proven (distinguishes drained sticky stage_error from live GpuTimeout).
        pub fn ensureDrained(self: *Self, hooks: anytype, timeout_ms: u64) bool {
            if (self.waited_tick != self.tick) {
                if (!hooks.waitForTick(self.tick, timeout_ms)) return false;
                self.waited_tick = self.tick;
            }
            return true;
        }

        /// True only when no committed GPU work is pending and no stage error remains latched.
        pub fn canReset(self: *const Self) bool {
            return self.waited_tick == self.tick and self.stage_error == null;
        }

        /// Recycles allocator and constant pages only when GPU is idle and no stage error is latched.
        pub fn prepareCommandBuffer(self: *Self, hooks: anytype) void {
            if (self.waited_tick == self.tick and self.stage_error == null) {
                hooks.resetAllocator();
                self.cmd_used = 0;
                self.constants.recycle();
            }
        }

        /// Stages a constant payload into the constants ring, latching the first failure without losing prior error.
        pub fn stageConstant(
            self: *Self,
            cache: *encode_cache.EncoderCache,
            owner: anytype,
            index: usize,
            bytes: []const u8,
        ) ?encode_cache.EncoderCache.StagedConstant {
            if (self.stage_error != null) {
                cache.invalidateSlot(index);
                return null;
            }
            return cache.stageConstant(&self.constants, owner, bytes) catch |err| {
                cache.invalidateSlot(index);
                self.stage_error = err;
                return null;
            };
        }

        pub fn allowsDispatch(self: *const Self) bool {
            return self.stage_error == null;
        }

        pub fn recordCommit(self: *Self) u64 {
            self.tick += 1;
            return self.tick;
        }

        /// Drains committed GPU work within `timeout_ms` first, then returns any latched error while keeping it sticky.
        pub fn waitIdleWithin(self: *Self, hooks: anytype, timeout_ms: u64) WaitError!void {
            if (self.waited_tick != self.tick) {
                if (!hooks.waitForTick(self.tick, timeout_ms)) return error.GpuTimeout;
                self.waited_tick = self.tick;
            }
            if (self.stage_error) |err| return err;
        }

        /// Explicit safe recovery after a stage failure: drains GPU first, then recycles constants and clears latch.
        pub fn recover(self: *Self, hooks: anytype, timeout_ms: u64) error{GpuTimeout}!void {
            if (self.waited_tick != self.tick) {
                if (!hooks.waitForTick(self.tick, timeout_ms)) return error.GpuTimeout;
                self.waited_tick = self.tick;
            }
            hooks.resetAllocator();
            self.cmd_used = 0;
            self.constants.recycle();
            self.stage_error = null;
        }

        /// Drains pending ticks before teardown frees constant pages; skips freeing pages if GPU timed out live.
        pub fn teardownConstants(self: *Self, hooks: anytype, timeout_ms: u64) bool {
            if (self.waited_tick != self.tick) {
                if (!hooks.waitForTick(self.tick, timeout_ms)) return false;
                self.waited_tick = self.tick;
            }
            self.constants.deinit();
            return true;
        }
    };
}
