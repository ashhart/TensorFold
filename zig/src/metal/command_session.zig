//! Queue compute/blit order, retained command buffers, nonblocking retirement, faults and epoch recovery.
const std = @import("std");
const queue_epoch = @import("queue_epoch.zig");

pub fn Session(comptime M: type) type {
    return struct {
        const Self = @This();
        const has_res = @hasDecl(M.ComputeEncoder, "useResources") and @hasField(M.ComputeEncoder, "id") and @hasDecl(M.objc, "Id");
        const res_table_len = 512;
        /// Kernel encodes a command buffer admits before the session commits and reopens on a fresh one.
        pub const encode_cap = 512;
        const ResEntry = struct {
            id: usize = 0,
            gen: u32 = 0,
            usage: u32 = 0,
        };

        pub const Pending = struct {
            cb: M.CommandBuffer,
            epoch: u64,
        };

        /// Caller-held submission token bound to the command-queue epoch active when opened.
        pub const Submission = struct {
            epoch: u64,
            seq: u64,
        };

        /// Callback pair detaching residency sets from a faulted queue and attaching them to its replacement.
        pub const RebindHook = struct {
            ctx: *anyopaque,
            detach: *const fn (ctx: *anyopaque, old_queue: M.Queue) void,
            attach: *const fn (ctx: *anyopaque, new_queue: M.Queue) void,
        };

        a: std.mem.Allocator,
        queue: M.Queue,
        active: ?M.CommandBuffer = null,
        encoding: ?M.ComputeEncoder = null,
        pool: ?M.objc.Pool = null,
        pending: std.ArrayList(Pending) = .empty,
        failed: bool = false,
        stopped: bool = false,
        epochs: queue_epoch.EpochTracker = .{},
        active_epoch: u64 = 0,
        next_seq: u64 = 0,
        label: []const u8 = "metal-queue",
        encoder_gen: u32 = 0,
        encodes: usize = 0,
        overlap_open: bool = false,
        res_table: if (has_res) [res_table_len]ResEntry else void = if (has_res) @splat(.{}) else {},

        pub fn init(a: std.mem.Allocator, queue: M.Queue) Self {
            return .{ .a = a, .queue = queue };
        }

        pub fn initWithConfig(a: std.mem.Allocator, queue: M.Queue, config: queue_epoch.Config, label: []const u8) Self {
            return .{ .a = a, .queue = queue, .epochs = queue_epoch.EpochTracker.init(config), .label = label };
        }

        pub fn currentEpoch(s: *const Self) u64 {
            return s.epochs.currentEpoch();
        }

        pub fn epochState(s: *const Self) queue_epoch.State {
            return s.epochs.state;
        }

        pub fn lastFault(s: *const Self) ?queue_epoch.FaultRecord {
            return s.epochs.lastFault();
        }

        pub fn checkEpoch(s: *const Self, epoch: u64) !void {
            try s.epochs.requireEpoch(epoch);
            try s.ensureHealthy();
        }

        fn ensureHealthy(s: *const Self) !void {
            if (s.epochs.isQuarantined()) return error.MetalQueueQuarantined;
            if (s.failed or s.epochs.state == .faulted) return error.MetalDeviceFailed;
            if (s.stopped) return error.MetalSessionStopped;
        }

        pub fn begin(s: *Self) !void {
            if (s.active != null) return error.MetalCommandActive;
            try s.poll();
            try s.ensureHealthy();
            s.pool = M.objc.Pool.push();
            s.active = s.queue.commandBuffer().retain();
            s.active_epoch = s.epochs.currentEpoch();
        }

        /// Open a command buffer and return an epoch-tagged submission handle for stale-epoch checks.
        pub fn beginTagged(s: *Self) !Submission {
            try s.begin();
            const seq = s.next_seq;
            s.next_seq += 1;
            return .{ .epoch = s.active_epoch, .seq = seq };
        }

        fn endCompute(s: *Self) void {
            if (s.encoding) |e| {
                e.end();
                s.encoding = null;
            }
            s.overlap_open = false;
        }

        fn nextEncoderGen(s: *Self) void {
            if (comptime !has_res) return;
            if (s.encoder_gen == std.math.maxInt(u32)) {
                @memset(&s.res_table, .{});
                s.encoder_gen = 1;
            } else {
                s.encoder_gen += 1;
            }
        }

        pub fn encoder(s: *Self) !M.ComputeEncoder {
            try s.ensureHealthy();
            if (s.encodes >= encode_cap) {
                try s.submit();
                try s.begin();
            }
            const cb = s.active orelse return error.MetalCommandMissing;
            try s.checkEpoch(s.active_epoch);
            if (s.encoding == null) {
                s.encoding = cb.compute(.serial);
                s.nextEncoderGen();
            }
            s.encodes += 1;
            return s.encoding.?;
        }

        /// Begin an overlap span on the currently open compute encoder.
        pub fn beginOverlap(s: *Self) void {
            const e = s.encoding orelse return;
            e.overlap(true);
            s.overlap_open = true;
        }

        /// Close an open overlap span on the active compute encoder; no-op once ended or rolled over.
        pub fn endOverlap(s: *Self) bool {
            if (!s.overlap_open) return false;
            s.overlap_open = false;
            const e = s.encoding orelse return false;
            e.overlap(false);
            return true;
        }

        /// Declare indirect buffers once per active compute encoder, falling back directly for external encoders.
        pub fn declareResources(s: *Self, e: M.ComputeEncoder, ids: anytype, usage: usize) void {
            if (comptime !has_res) return;
            if (ids.len == 0) return;
            const active_enc = s.encoding orelse {
                e.useResources(ids, usage);
                return;
            };
            if (active_enc.id != e.id or s.encoder_gen == 0 or usage > std.math.maxInt(u32)) {
                e.useResources(ids, usage);
                return;
            }
            const mask = res_table_len - 1;
            const u: u32 = @intCast(usage);
            var missing: [128]M.objc.Id = undefined;
            var n_missing: usize = 0;
            for (ids) |id| {
                const key = @intFromPtr(id);
                const k64: u64 = @intCast(key);
                var slot_idx: usize = @intCast(((k64 >> 4) *% 0x9e3779b97f4a7c15) >> (64 - 9));
                var need = true;
                var probes: usize = 0;
                while (probes < 16) : (probes += 1) {
                    const ent = &s.res_table[slot_idx & mask];
                    if (ent.gen != s.encoder_gen) {
                        ent.* = .{ .id = key, .gen = s.encoder_gen, .usage = u };
                        break;
                    }
                    if (ent.id == key) {
                        if ((ent.usage & u) == u) {
                            need = false;
                        } else {
                            ent.usage |= u;
                        }
                        break;
                    }
                    slot_idx += 1;
                }
                if (need) {
                    if (n_missing == missing.len) {
                        e.useResources(missing[0..n_missing], usage);
                        n_missing = 0;
                    }
                    missing[n_missing] = id;
                    n_missing += 1;
                }
            }
            if (n_missing != 0) e.useResources(missing[0..n_missing], usage);
        }

        pub fn encoderFor(s: *Self, handle: Submission) !M.ComputeEncoder {
            try s.checkEpoch(handle.epoch);
            if (s.active != null and s.active_epoch != handle.epoch) return error.MetalQueueEpochStale;
            return s.encoder();
        }

        /// The pass's retained buffer; a device-share handoff commits it and adopts a fresh one.
        pub fn commandBuffer(s: *Self) ?M.CommandBuffer {
            return s.active;
        }
        /// The handoff's reopened pair replaces the handed-out one; the committed buffer's owner released it.
        pub fn adopt(s: *Self, cb: M.CommandBuffer, enc: M.ComputeEncoder) void {
            if (s.active) |old| old.release();
            s.active = cb.retain();
            s.encoding = enc;
            s.overlap_open = false;
            s.nextEncoderGen();
            s.encodes = 0;
        }

        /// Transfer the retained command buffer after list admission; failures remain owned.
        pub fn submit(s: *Self) !void {
            try s.ensureHealthy();
            const cb = s.active orelse return error.MetalCommandMissing;
            try s.checkEpoch(s.active_epoch);
            s.endCompute();
            try s.pending.ensureUnusedCapacity(s.a, 1);
            s.pending.appendAssumeCapacity(.{ .cb = cb, .epoch = s.active_epoch });
            cb.commit();
            s.active = null;
            s.pool.?.pop();
            s.pool = null;
            s.encodes = 0;
        }

        pub fn submitFor(s: *Self, handle: Submission) !void {
            try s.checkEpoch(handle.epoch);
            if (s.active != null and s.active_epoch != handle.epoch) return error.MetalQueueEpochStale;
            return s.submit();
        }

        /// Wait for a specific previously-submitted command buffer without waiting for later queued buffers.
        pub fn waitOnly(s: *Self, target: M.CommandBuffer) !void {
            try s.ensureHealthy();
            try target.waitWithin(@import("command.zig").wait_ms);
        }

        /// Diagnostic split: commit the open buffer, wait for every pending one, reopen, and return its GPU seconds.
        pub fn cut(s: *Self) !f64 {
            const cb = (s.active orelse return error.MetalCommandMissing).retain();
            defer cb.release();
            try s.submit();
            try s.drain();
            const seconds = cb.gpuSeconds();
            try s.begin();
            return seconds;
        }

        /// The buffer the last copy or zero went into: the open one, else the newest committed one.
        pub fn lastBuffer(s: *const Self) ?M.CommandBuffer {
            if (s.active) |cb| return cb;
            if (s.pending.items.len == 0) return null;
            return s.pending.items[s.pending.items.len - 1].cb;
        }

        pub fn discard(s: *Self) void {
            s.endCompute();
            if (s.active) |cb| {
                if (comptime @hasDecl(M.CommandBuffer, "discard")) cb.discard() else cb.release();
            }
            s.active = null;
            if (s.pool) |pool| pool.pop();
            s.pool = null;
            s.encodes = 0;
        }

        pub fn copy(s: *Self, to: M.Buffer, to_offset: usize, from: M.Buffer, from_offset: usize, n: usize) !void {
            try s.ensureHealthy();
            if (n == 0) return;
            const own = s.active == null;
            if (own) try s.begin();
            errdefer if (own) s.discard();
            s.endCompute();
            const e = s.active.?.blit();
            e.copy(from, from_offset, to, to_offset, n);
            e.end();
            if (own) try s.submit();
        }

        pub fn copyFor(s: *Self, handle: Submission, to: M.Buffer, to_offset: usize, from: M.Buffer, from_offset: usize, n: usize) !void {
            try s.checkEpoch(handle.epoch);
            return s.copy(to, to_offset, from, from_offset, n);
        }

        pub fn zero(s: *Self, b: M.Buffer, offset: usize, n: usize) !void {
            try s.ensureHealthy();
            if (n == 0) return;
            const own = s.active == null;
            if (own) try s.begin();
            errdefer if (own) s.discard();
            s.endCompute();
            const e = s.active.?.blit();
            e.fill(b, offset, n, 0);
            e.end();
            if (own) try s.submit();
        }

        pub fn zeroFor(s: *Self, handle: Submission, b: M.Buffer, offset: usize, n: usize) !void {
            try s.checkEpoch(handle.epoch);
            return s.zero(b, offset, n);
        }

        fn retire(s: *Self, wait: bool) !void {
            var bad = false;
            while (s.pending.items.len > 0) {
                const entry = s.pending.items[0];
                if (wait) entry.cb.waitWithin(@import("command.zig").wait_ms) catch |err| {
                    s.failed = true;
                    s.epochs.recordFault(entry.epoch, queue_epoch.monotonicNs(), @errorName(err), s.label);
                    return err;
                };
                const status = entry.cb.status();
                if (status != .completed and status != .@"error") break;
                const reason = entry.cb.failure();
                if (status == .@"error" or reason != null) {
                    if (!bad) {
                        const text = if (reason) |msg| std.mem.span(msg) else "Metal command buffer failed";
                        s.epochs.recordFault(entry.epoch, queue_epoch.monotonicNs(), text, s.label);
                    }
                    bad = true;
                }
                entry.cb.release();
                _ = s.pending.orderedRemove(0);
            }
            if (bad) {
                s.failed = true;
                return error.MetalDeviceFailed;
            }
        }

        /// A failed completion poisons later submissions. Poll never waits.
        pub fn poll(s: *Self) !void {
            return s.retire(false);
        }

        pub fn drain(s: *Self) !void {
            try s.drainRetained();
            try s.ensureHealthy();
        }

        /// After the owner joins: forbid further encoding and prove retirement without clearing a reported fault.
        pub fn drainForTeardown(s: *Self) !void {
            s.stopped = true;
            return s.drainRetained();
        }

        fn drainRetained(s: *Self) !void {
            if (s.active != null) return error.MetalCommandUnsubmitted;
            try s.retire(true);
            if (s.pending.items.len != 0) return error.MetalCommandIncomplete;
        }

        /// Drain faulted-epoch buffers, rebind residency to `new_queue`, bump epoch and clear sticky poison.
        pub fn recover(s: *Self, new_queue: M.Queue, residency_rebind_hook: ?RebindHook) !u64 {
            return s.recoverAt(new_queue, residency_rebind_hook, queue_epoch.monotonicNs());
        }

        /// As recover, with an explicit monotonic timestamp for deterministic circuit-breaker testing.
        pub fn recoverAt(s: *Self, new_queue: M.Queue, residency_rebind_hook: ?RebindHook, now_ns: u64) !u64 {
            if (s.stopped) return error.MetalSessionStopped;
            if (s.epochs.state == .active) return error.MetalQueueNotFaulted;
            try s.epochs.checkRecoveryAllowed(now_ns);
            s.discard();
            s.retire(true) catch |err| switch (err) {
                error.MetalDeviceFailed => {},
                else => {
                    s.epochs.recordRecoveryAttempt(now_ns);
                    return err;
                },
            };
            if (s.pending.items.len != 0) {
                s.epochs.recordRecoveryAttempt(now_ns);
                return error.MetalCommandIncomplete;
            }
            const old_queue = s.queue;
            if (residency_rebind_hook) |hook| hook.detach(hook.ctx, old_queue);
            s.queue = new_queue;
            if (residency_rebind_hook) |hook| hook.attach(hook.ctx, new_queue);
            const next_epoch = try s.epochs.completeRecovery(now_ns);
            s.failed = false;
            s.active_epoch = next_epoch;
            return next_epoch;
        }

        /// A reported completed fault permits teardown on retry; failed completion retains every owner.
        pub fn deinit(s: *Self) !void {
            try s.drainRetained();
            s.pending.deinit(s.a);
            s.* = undefined;
        }
    };
}
